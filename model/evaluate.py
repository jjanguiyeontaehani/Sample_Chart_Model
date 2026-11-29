"""Reusable evaluation, chronological splitting, baselines, backtest, and JSONL logging.

Usable both during training (via `train.py`) and for standalone evaluation of a
saved checkpoint (`evaluate_checkpoint` / CLI).
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime
import json
import logging
import math
import os
import subprocess
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support
from torch.utils.data import ConcatDataset

from model import FocalLoss, ModelConfig, TransformerModel, model_context_kwargs, precompute_freqs_cis
from preprocessing import Preprocessor

# Checkpoint layout version. v2 = log-return targets + Preprocessor (scaler) embedded.
# 3: causal attention + causal conv/patch embedding, symbol vocab + calendar embeddings
# (config.symbol_vocab / use_* flags). Format 2 (bidirectional attention, symmetric conv) is
# rejected: same tensor shapes but different function, so its weights cannot be reused.
CHECKPOINT_FORMAT_VERSION = 3
log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Chronological split with purge / embargo gap
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SplitSpec:
    """Raw-bar slices and leakage-guard metadata for one symbol's time series."""

    train_slice: slice
    val_slice: slice
    test_slice: slice
    purge_gap: int
    effective_horizon: int
    window_size: int
    n_bars: int
    mode: str  # "ratios" or "date_cutoffs"

    def as_dict(self) -> Dict[str, Any]:
        return {
            "train_range": [self.train_slice.start, self.train_slice.stop],
            "val_range": [self.val_slice.start, self.val_slice.stop],
            "test_range": [self.test_slice.start, self.test_slice.stop],
            "purge_gap": self.purge_gap,
            "effective_horizon": self.effective_horizon,
            "window_size": self.window_size,
            "n_bars": self.n_bars,
            "mode": self.mode,
        }


def _to_unix_seconds(values: Any) -> np.ndarray:
    """Convert timestamps (datetime-like, strings, or numeric unix seconds) to float64 seconds."""
    arr = np.asarray(values)
    if np.issubdtype(arr.dtype, np.number):
        return arr.astype(np.float64)
    dt = pd.to_datetime(arr)
    return ((dt - pd.Timestamp("1970-01-01")) / pd.Timedelta("1s")).to_numpy(dtype=np.float64)


def _scalar_to_unix_seconds(value: Any) -> float:
    if isinstance(value, (int, float, np.integer, np.floating)):
        return float(value)
    ts = pd.Timestamp(value)
    return float((ts - pd.Timestamp("1970-01-01")) / pd.Timedelta("1s"))


def sample_bar_footprint(
    h_start: int,
    window_size: int,
    future_offset: Sequence[int],
    barrier_horizon: int = 0,
) -> Tuple[int, int]:
    """Return inclusive ``(min_bar_idx, max_bar_idx)`` touched by a sample starting at ``h_start``.

    A sample uses:
      - input window bars: ``[h_start, h_start + window_size - 1]``
      - price target bars: ``[d + 1, d + max(future_offset)]`` where ``d = h_start + window_size - 1``
      - triple-barrier label at ``d``: depends on ``[d + 1, d + barrier_horizon]``
    """
    max_offset = max(future_offset)
    effective_horizon = max(max_offset, int(barrier_horizon))
    decision_bar = h_start + window_size - 1
    return h_start, decision_bar + effective_horizon


def compute_chronological_splits(
    n_bars: int,
    window_size: int,
    future_offset: Sequence[int],
    barrier_horizon: int = 15,
    embargo_bars: int = 0,
    split_ratios: Tuple[float, float, float] = (0.7, 0.15, 0.15),
    timestamps: Optional[Sequence[Any]] = None,
    date_cutoffs: Optional[Tuple[Any, Any]] = None,
) -> SplitSpec:
    """Split a single symbol's chronologically ordered series into train / val / test.

    Between adjacent raw-bar slices we insert a purge/embargo gap of
    ``purge_gap = max(max(future_offset), barrier_horizon) + embargo_bars`` bars.
    Because each split's dataset builds input windows strictly inside its own raw-bar
    slice, no input window straddles a split boundary (creating a decision-bar gap of
    at least ``purge_gap + window_size + max(future_offset)``), and no price target or
    triple-barrier label from an earlier split can reach any bar in a later split.
    """
    if not future_offset or max(future_offset) <= 0:
        raise ValueError("future_offset must contain at least one positive integer")
    if window_size <= 0:
        raise ValueError(f"window_size must be positive, got {window_size}")
    if barrier_horizon < 0:
        raise ValueError(f"barrier_horizon must be >= 0, got {barrier_horizon}")
    if embargo_bars < 0:
        raise ValueError(f"embargo_bars must be >= 0, got {embargo_bars}")

    max_offset = int(max(future_offset))
    effective_horizon = max(max_offset, int(barrier_horizon))
    purge_gap = effective_horizon + int(embargo_bars)
    min_bars_per_split = window_size + max_offset + 1

    if date_cutoffs is not None:
        if len(date_cutoffs) != 2:
            raise ValueError("date_cutoffs must be a 2-tuple (val_start_date, test_start_date)")
        if timestamps is None or len(timestamps) != n_bars:
            raise ValueError("timestamps of length n_bars must be provided when using date_cutoffs")

        ts_sec = _to_unix_seconds(timestamps)
        if np.any(np.diff(ts_sec) < 0):
            raise ValueError("timestamps must be sorted in non-decreasing chronological order")

        val_cut = _scalar_to_unix_seconds(date_cutoffs[0])
        test_cut = _scalar_to_unix_seconds(date_cutoffs[1])
        if val_cut >= test_cut:
            raise ValueError("val_start_date must be strictly earlier than test_start_date")

        b1 = int(np.searchsorted(ts_sec, val_cut, side="left"))
        b2 = int(np.searchsorted(ts_sec, test_cut, side="left"))

        train_slice = slice(0, b1 - purge_gap)
        val_slice = slice(b1, b2 - purge_gap)
        test_slice = slice(b2, n_bars)
        mode = "date_cutoffs"
    else:
        if len(split_ratios) != 3 or any(r <= 0 for r in split_ratios):
            raise ValueError(f"split_ratios must be 3 positive numbers, got {split_ratios}")
        total_ratio = float(sum(split_ratios))
        r_train, r_val, _ = (r / total_ratio for r in split_ratios)

        usable = n_bars - 2 * purge_gap
        if usable < 3 * min_bars_per_split:
            min_required = 2 * purge_gap + 3 * min_bars_per_split
            raise ValueError(
                f"Not enough bars ({n_bars}) for chronological split with purge_gap={purge_gap}, "
                f"window_size={window_size}, max_offset={max_offset}; need at least {min_required} bars."
            )

        n_train = int(round(usable * r_train))
        n_val = int(round(usable * r_val))

        train_slice = slice(0, n_train)
        val_start = n_train + purge_gap
        val_end = val_start + n_val
        val_slice = slice(val_start, val_end)
        test_start = val_end + purge_gap
        test_slice = slice(test_start, n_bars)
        mode = "ratios"

    for name, slc in (("train", train_slice), ("val", val_slice), ("test", test_slice)):
        length = slc.stop - slc.start
        if slc.start < 0 or slc.stop > n_bars or length < min_bars_per_split:
            raise ValueError(
                f"Split '{name}' slice [{slc.start}, {slc.stop}) has {length} bars, "
                f"which is fewer than the minimum {min_bars_per_split} bars needed for "
                f"window_size={window_size}, max_offset={max_offset}."
            )

    spec = SplitSpec(
        train_slice=train_slice,
        val_slice=val_slice,
        test_slice=test_slice,
        purge_gap=purge_gap,
        effective_horizon=effective_horizon,
        window_size=window_size,
        n_bars=n_bars,
        mode=mode,
    )
    verify_split_no_leakage(spec, future_offset=future_offset, barrier_horizon=barrier_horizon)
    return spec


def verify_split_no_leakage(
    spec: SplitSpec,
    future_offset: Sequence[int],
    barrier_horizon: int = 0,
) -> None:
    """Assert zero index/target/window/barrier overlap and mandatory gap enforcement."""
    max_offset = int(max(future_offset))
    effective_horizon = max(max_offset, int(barrier_horizon))

    if spec.val_slice.start - spec.train_slice.stop < effective_horizon:
        raise ValueError("Train/val gap is smaller than effective horizon")
    if spec.test_slice.start - spec.val_slice.stop < effective_horizon:
        raise ValueError("Val/test gap is smaller than effective horizon")

    def _slice_sample_footprints(slc: slice) -> Tuple[int, int]:
        n_local = slc.stop - slc.start
        n_samples = n_local - spec.window_size - max_offset
        if n_samples <= 0:
            raise ValueError(f"Slice {slc} yields no samples")
        first_min, _ = sample_bar_footprint(slc.start, spec.window_size, future_offset, barrier_horizon)
        _, last_max = sample_bar_footprint(
            slc.start + n_samples - 1, spec.window_size, future_offset, barrier_horizon
        )
        return first_min, last_max

    tr_min, tr_max = _slice_sample_footprints(spec.train_slice)
    va_min, va_max = _slice_sample_footprints(spec.val_slice)
    te_min, te_max = _slice_sample_footprints(spec.test_slice)

    if tr_max >= va_min:
        raise ValueError(f"Train footprint [{tr_min}, {tr_max}] overlaps val start {va_min}")
    if va_max >= te_min:
        raise ValueError(f"Val footprint [{va_min}, {va_max}] overlaps test start {te_min}")


# ---------------------------------------------------------------------------
# Naive baselines & per-offset regression / directional metrics
# ---------------------------------------------------------------------------


def _safe_skill_score(mse_model: float, mse_naive: float) -> Optional[float]:
    if mse_naive > 0.0:
        return float(1.0 - mse_model / mse_naive)
    if mse_model == 0.0:
        return 0.0
    return None


def compute_window_drift_predictions(
    close_windows: np.ndarray,
    offsets: Sequence[int],
) -> np.ndarray:
    """Compute leak-free drift baseline from each sample's input close window.

    Extrapolates the in-window mean 1-bar log-return ``r_bar = ln(C_t / C_{t-W+1}) / (W - 1)``
    to normalized future price ratio ``exp(h * r_bar)`` for ``h = 1 .. max(offsets)``.
    """
    windows = np.asarray(close_windows, dtype=np.float64)
    if windows.ndim != 2:
        raise ValueError(f"close_windows must be 2D (N, W), got shape {windows.shape}")
    n_samples, window_size = windows.shape
    max_offset = int(max(offsets))
    if window_size < 2 or n_samples == 0:
        return np.ones((n_samples, max_offset), dtype=np.float64)

    first_close = windows[:, 0]
    last_close = windows[:, -1]
    valid = (first_close > 0.0) & (last_close > 0.0) & np.isfinite(first_close) & np.isfinite(last_close)

    mean_log_ret = np.zeros(n_samples, dtype=np.float64)
    mean_log_ret[valid] = np.log(last_close[valid] / first_close[valid]) / float(window_size - 1)

    steps = np.arange(1, max_offset + 1, dtype=np.float64)[None, :]
    # Clip exponent to avoid overflow on degenerate synthetic windows
    return np.exp(np.clip(mean_log_ret[:, None] * steps, -20.0, 20.0))


def compute_train_mean_drift(train_targets: np.ndarray) -> np.ndarray:
    """Compute per-step mean normalized target ratio from training targets."""
    arr = np.asarray(train_targets, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]
    return np.mean(arr, axis=0)


def _offset_columns(offsets: Sequence[int], width: int) -> Dict[int, int]:
    """Map each offset to its column in a ``(N, width)`` target array.

    Preferred layout (P3): one column per configured offset, in sorted order
    (``width == len(offsets)``). Legacy layout (P1): column ``h - 1`` for horizon ``h``
    (``width >= max(offsets)``). Both coincide when offsets are ``[1..width]``.
    """
    sorted_offsets = sorted(int(h) for h in offsets)
    if width == len(sorted_offsets):
        return {h: i for i, h in enumerate(sorted_offsets)}
    if sorted_offsets and max(sorted_offsets) <= width:
        return {h: h - 1 for h in sorted_offsets}
    raise ValueError(f"offsets {sorted_offsets} incompatible with target width {width}")


def compute_regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    offsets: Sequence[int],
    error_threshold: float = 0.02,
    drift_pred: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Compute per-offset and aggregate regression, naive baseline, and directional metrics.

    ``y_true`` and ``y_pred`` are future close ratios ``close[t+h] / close[t]`` (i.e.
    ``exp(log_return)``) of shape ``(N, len(offsets))`` with columns in sorted-offset order,
    or legacy ``(N, max_offset)`` with column ``h - 1`` (see ``_offset_columns``).
    Persistence baseline predicts ``1.0`` (future close == last close).
    Directional accuracy compares ``(y_pred > 1.0)`` against ``(y_true > 1.0)``.
    """
    true_arr = np.asarray(y_true, dtype=np.float64)
    pred_arr = np.asarray(y_pred, dtype=np.float64)
    if true_arr.ndim == 1:
        true_arr = true_arr[:, None]
    if pred_arr.ndim == 1:
        pred_arr = pred_arr[:, None]
    if true_arr.shape != pred_arr.shape:
        raise ValueError(f"y_true shape {true_arr.shape} != y_pred shape {pred_arr.shape}")

    sorted_offsets = sorted(int(h) for h in offsets)
    if not sorted_offsets:
        raise ValueError("offsets must not be empty")
    col_of = _offset_columns(sorted_offsets, true_arr.shape[1])

    drift_arr: Optional[np.ndarray] = None
    if drift_pred is not None:
        drift_arr = np.asarray(drift_pred, dtype=np.float64)
        if drift_arr.ndim == 1:
            if drift_arr.shape[0] == true_arr.shape[1]:
                drift_arr = np.broadcast_to(drift_arr[None, :], true_arr.shape)
            else:
                drift_arr = drift_arr[:, None]
        if drift_arr.shape != true_arr.shape:
            raise ValueError(f"drift_pred shape {drift_arr.shape} != y_true shape {true_arr.shape}")

    n_samples = int(true_arr.shape[0])
    per_offset: Dict[str, Dict[str, Any]] = {}

    for h in sorted_offsets:
        col = col_of[h]
        t = true_arr[:, col]
        p = pred_arr[:, col]

        mse = float(np.mean((p - t) ** 2))
        mae = float(np.mean(np.abs(p - t)))
        rmse = float(math.sqrt(mse))

        persist_mse = float(np.mean((1.0 - t) ** 2))
        persist_mae = float(np.mean(np.abs(1.0 - t)))
        skill = _safe_skill_score(mse, persist_mse)

        true_up = t > 1.0
        pred_up = p > 1.0
        dir_acc = float(np.mean(pred_up == true_up))
        always_up_acc = float(np.mean(true_up))
        majority_acc = float(max(always_up_acc, 1.0 - always_up_acc))
        majority_class = "up" if always_up_acc >= 0.5 else "down_or_flat"

        signed_err_ratio = (p - t) / (t + 1e-6)
        abs_err_ratio = np.abs(signed_err_ratio)

        entry: Dict[str, Any] = {
            "offset": h,
            "mse": mse,
            "mae": mae,
            "rmse": rmse,
            "persistence_mse": persist_mse,
            "persistence_mae": persist_mae,
            "skill_score": skill,
            "directional_accuracy": dir_acc,
            "always_up_accuracy": always_up_acc,
            "majority_class_accuracy": majority_acc,
            "majority_class": majority_class,
            "directional_lift_vs_always_up": float(dir_acc - always_up_acc),
            "directional_lift_vs_majority": float(dir_acc - majority_acc),
            "threshold_accuracy": float(np.mean(abs_err_ratio < error_threshold)),
            "mean_abs_error_ratio": float(np.mean(abs_err_ratio)),
            "mean_signed_error_ratio": float(np.mean(signed_err_ratio)),
        }

        if drift_arr is not None:
            d = drift_arr[:, col]
            drift_mse = float(np.mean((d - t) ** 2))
            drift_mae = float(np.mean(np.abs(d - t)))
            entry["drift_mse"] = drift_mse
            entry["drift_mae"] = drift_mae
            entry["skill_score_vs_drift"] = _safe_skill_score(mse, drift_mse)

        per_offset[str(h)] = entry

    # Aggregate across configured offsets
    sel_cols = [col_of[h] for h in sorted_offsets]
    t_sel = true_arr[:, sel_cols]
    p_sel = pred_arr[:, sel_cols]

    agg_mse = float(np.mean((p_sel - t_sel) ** 2))
    agg_mae = float(np.mean(np.abs(p_sel - t_sel)))
    agg_persist_mse = float(np.mean((1.0 - t_sel) ** 2))
    agg_persist_mae = float(np.mean(np.abs(1.0 - t_sel)))
    agg_skill = _safe_skill_score(agg_mse, agg_persist_mse)

    per_offset_skills = [v["skill_score"] for v in per_offset.values() if v["skill_score"] is not None]
    mean_offset_skill = float(np.mean(per_offset_skills)) if per_offset_skills else None

    all_steps_mse = float(np.mean((pred_arr - true_arr) ** 2))
    all_steps_mae = float(np.mean(np.abs(pred_arr - true_arr)))
    all_steps_persist_mse = float(np.mean((1.0 - true_arr) ** 2))

    aggregate: Dict[str, Any] = {
        "n_samples": n_samples,
        "offsets": sorted_offsets,
        "mse": agg_mse,
        "mae": agg_mae,
        "rmse": float(math.sqrt(agg_mse)),
        "persistence_mse": agg_persist_mse,
        "persistence_mae": agg_persist_mae,
        "skill_score": agg_skill,
        "mean_per_offset_skill_score": mean_offset_skill,
        "directional_accuracy": float(np.mean([v["directional_accuracy"] for v in per_offset.values()])),
        "always_up_accuracy": float(np.mean([v["always_up_accuracy"] for v in per_offset.values()])),
        "majority_class_accuracy": float(np.mean([v["majority_class_accuracy"] for v in per_offset.values()])),
        "directional_lift_vs_always_up": float(
            np.mean([v["directional_lift_vs_always_up"] for v in per_offset.values()])
        ),
        "directional_lift_vs_majority": float(
            np.mean([v["directional_lift_vs_majority"] for v in per_offset.values()])
        ),
        "threshold_accuracy": float(np.mean([v["threshold_accuracy"] for v in per_offset.values()])),
        "mean_abs_error_ratio": float(np.mean([v["mean_abs_error_ratio"] for v in per_offset.values()])),
        "mean_signed_error_ratio": float(np.mean([v["mean_signed_error_ratio"] for v in per_offset.values()])),
        "all_steps_mse": all_steps_mse,
        "all_steps_mae": all_steps_mae,
        "all_steps_persistence_mse": all_steps_persist_mse,
        "all_steps_skill_score": _safe_skill_score(all_steps_mse, all_steps_persist_mse),
    }

    if drift_arr is not None:
        d_sel = drift_arr[:, sel_cols]
        agg_drift_mse = float(np.mean((d_sel - t_sel) ** 2))
        agg_drift_mae = float(np.mean(np.abs(d_sel - t_sel)))
        aggregate["drift_mse"] = agg_drift_mse
        aggregate["drift_mae"] = agg_drift_mae
        aggregate["skill_score_vs_drift"] = _safe_skill_score(agg_mse, agg_drift_mse)

    return {
        "per_offset": per_offset,
        "aggregate": aggregate,
    }


# ---------------------------------------------------------------------------
# 3-class (including hold) + non-hold-only classification metrics
# ---------------------------------------------------------------------------


def compute_classification_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
) -> Dict[str, Any]:
    """Compute full 3-class (-1, 0, 1) metrics and clearly labelled non-hold-only metrics."""
    true_arr = np.asarray(y_true, dtype=np.int64).reshape(-1)
    pred_arr = np.asarray(y_pred, dtype=np.int64).reshape(-1)
    if true_arr.shape != pred_arr.shape:
        raise ValueError(f"y_true shape {true_arr.shape} != y_pred shape {pred_arr.shape}")

    labels_3 = [-1, 0, 1]
    names_3 = ["sell", "hold", "buy"]

    if len(true_arr) > 0:
        macro_f1_3 = float(f1_score(true_arr, pred_arr, labels=labels_3, average="macro", zero_division=0))
        weighted_f1_3 = float(f1_score(true_arr, pred_arr, labels=labels_3, average="weighted", zero_division=0))
        acc_3 = float(np.mean(true_arr == pred_arr))
        cm_3 = confusion_matrix(true_arr, pred_arr, labels=labels_3).tolist()
        p3, r3, f3, s3 = precision_recall_fscore_support(
            true_arr, pred_arr, labels=labels_3, zero_division=0
        )
    else:
        macro_f1_3 = 0.0
        weighted_f1_3 = 0.0
        acc_3 = 0.0
        cm_3 = [[0, 0, 0], [0, 0, 0], [0, 0, 0]]
        p3 = r3 = f3 = np.zeros(3)
        s3 = np.zeros(3, dtype=np.int64)

    per_class_3 = {
        name: {
            "label": lbl,
            "precision": float(p3[i]),
            "recall": float(r3[i]),
            "f1": float(f3[i]),
            "support": int(s3[i]),
        }
        for i, (lbl, name) in enumerate(zip(labels_3, names_3))
    }

    true_counts = {name: int(np.sum(true_arr == lbl)) for lbl, name in zip(labels_3, names_3)}
    pred_counts = {name: int(np.sum(pred_arr == lbl)) for lbl, name in zip(labels_3, names_3)}

    # Non-hold-only variant (kept for comparison with legacy evaluation, clearly labelled)
    non_hold_mask = true_arr != 0
    true_nh = true_arr[non_hold_mask]
    pred_nh = pred_arr[non_hold_mask]
    labels_2 = [-1, 1]
    names_2 = ["sell", "buy"]

    if len(true_nh) > 0:
        macro_f1_nh = float(f1_score(true_nh, pred_nh, labels=labels_2, average="macro", zero_division=0))
        cm_nh = confusion_matrix(true_nh, pred_nh, labels=labels_2).tolist()
        p2, r2, f2, s2 = precision_recall_fscore_support(
            true_nh, pred_nh, labels=labels_2, zero_division=0
        )
        predicted_hold_on_nh = int(np.sum(pred_nh == 0))
    else:
        macro_f1_nh = 0.0
        cm_nh = [[0, 0], [0, 0]]
        p2 = r2 = f2 = np.zeros(2)
        s2 = np.zeros(2, dtype=np.int64)
        predicted_hold_on_nh = 0

    per_class_nh = {
        name: {
            "label": lbl,
            "precision": float(p2[i]),
            "recall": float(r2[i]),
            "f1": float(f2[i]),
            "support": int(s2[i]),
        }
        for i, (lbl, name) in enumerate(zip(labels_2, names_2))
    }

    return {
        "all_classes": {
            "labels": labels_3,
            "class_names": names_3,
            "accuracy": acc_3,
            "macro_f1": macro_f1_3,
            "weighted_f1": weighted_f1_3,
            "per_class": per_class_3,
            "confusion_matrix": cm_3,
            "true_counts": true_counts,
            "pred_counts": pred_counts,
        },
        "non_hold_only": {
            "description": "Restricted to samples with ground-truth label != 0 (excludes hold true labels)",
            "labels": labels_2,
            "class_names": names_2,
            "n_samples": int(len(true_nh)),
            "macro_f1": macro_f1_nh,
            "per_class": per_class_nh,
            "confusion_matrix": cm_nh,
            "predicted_hold_on_non_hold": predicted_hold_on_nh,
        },
    }


# ---------------------------------------------------------------------------
# Backtest vs buy-and-hold with transaction cost
# ---------------------------------------------------------------------------


def compute_backtest_metrics(
    close: Sequence[float],
    signals: Sequence[int],
    transaction_cost: float = 0.0005,
    slippage: float = 0.0,
    commission: float = 0.0,
) -> Dict[str, Any]:
    """Simulate long-only position backtest alongside buy-and-hold on the same period.

    ``transaction_cost`` is applied per trade leg (default 0.0005 = 0.05% per trade,
    i.e. on entry and on exit). ``slippage`` and ``commission`` remain supported for
    compatibility with earlier experiments.
    """
    closes = [float(c) for c in close]
    sigs = [int(s) for s in signals]
    n = len(closes)
    if n != len(sigs):
        raise ValueError(f"close length {n} != signals length {len(sigs)}")

    if n == 0:
        return {
            "strategy_return": 0.0,
            "buy_and_hold_return": 0.0,
            "buy_and_hold_gross_return": 0.0,
            "excess_return_vs_buy_and_hold": 0.0,
            "num_trades": 0,
            "transaction_cost": float(transaction_cost),
            "slippage": float(slippage),
            "commission": float(commission),
            "n_bars": 0,
        }

    leg_cost = float(slippage) + float(transaction_cost)
    cumulative = 1.0
    in_position = False
    entry_price = 0.0
    num_trades = 0

    for i in range(n):
        sig = sigs[i]
        if not in_position and sig == 1:
            in_position = True
            entry_price = closes[i] * (1.0 + leg_cost)
        elif in_position and sig == -1:
            exit_price = closes[i] * (1.0 - leg_cost)
            ret = (exit_price - entry_price) / entry_price - float(commission)
            cumulative *= 1.0 + ret
            in_position = False
            num_trades += 1

    if in_position:
        exit_price = closes[-1] * (1.0 - leg_cost)
        ret = (exit_price - entry_price) / entry_price - float(commission)
        cumulative *= 1.0 + ret
        num_trades += 1

    strategy_return = float(cumulative - 1.0)

    if n >= 2 and closes[0] > 0.0:
        bh_gross = float(closes[-1] / closes[0] - 1.0)
        bh_entry = closes[0] * (1.0 + leg_cost)
        bh_exit = closes[-1] * (1.0 - leg_cost)
        bh_net = float((bh_exit - bh_entry) / bh_entry - float(commission))
    else:
        bh_gross = 0.0
        bh_net = 0.0

    return {
        "strategy_return": strategy_return,
        "buy_and_hold_return": bh_net,
        "buy_and_hold_gross_return": bh_gross,
        "excess_return_vs_buy_and_hold": float(strategy_return - bh_net),
        "num_trades": int(num_trades),
        "transaction_cost": float(transaction_cost),
        "slippage": float(slippage),
        "commission": float(commission),
        "n_bars": int(n),
    }


# ---------------------------------------------------------------------------
# Reusable model evaluation
# ---------------------------------------------------------------------------


def resolve_preprocessor(dataloader: Any) -> Optional[Preprocessor]:
    """The Preprocessor attached to a loader's dataset (first sub-dataset of a ConcatDataset); None if absent."""
    ds = getattr(dataloader, "dataset", None)
    if isinstance(ds, ConcatDataset):
        ds = ds.datasets[0] if ds.datasets else None
    return getattr(ds, "preprocessor", None)


def build_signal_loss(config: ModelConfig, preprocessor: Preprocessor) -> FocalLoss:
    """Signal-head loss: class weights fit on the train split only (``Preprocessor.fit``), ``config.focal_gamma``."""
    return FocalLoss(
        alpha=torch.tensor(preprocessor.signal_class_weights, dtype=torch.float32, device=config.device),
        gamma=getattr(config, "focal_gamma", 0.0),
    )


def last_position_losses(out_prices, out_signal, out_change, y_price, y_signal, y_change, loss_weights,
                         signal_loss_fn) -> torch.Tensor:
    """``stack([total, price, signal, change])`` (fp32) for last-position targets; shared by
    ``train.compute_losses`` (training objective) and ``evaluate_model`` (reported loss). All regression targets
    are normalized log returns (train-split std per offset), so MSE weighs every horizon and the change head on
    a comparable scale."""
    price_loss = F.mse_loss(out_prices.float().reshape(-1), y_price.reshape(-1))
    signal_loss = signal_loss_fn(out_signal.float(), (y_signal.reshape(-1) + 1).long())
    change_loss = F.mse_loss(out_change.float().reshape(-1), y_change.reshape(-1))
    w = loss_weights
    total = w[0] * price_loss + w[1] * signal_loss + w[2] * change_loss
    return torch.stack([total, price_loss, signal_loss, change_loss])


def _extract_symbol_segments(dataloader: Any, total_samples: int) -> Optional[List[Tuple[str, int, int]]]:
    """If dataloader iterates sequentially over a ConcatDataset of named symbols, return slice spans."""
    dataset = getattr(dataloader, "dataset", None)
    if not isinstance(dataset, ConcatDataset):
        return None

    segments: List[Tuple[str, int, int]] = []
    offset = 0
    for idx, sub in enumerate(dataset.datasets):
        n = len(sub)
        sym = getattr(sub, "symbol", None) or f"symbol_{idx}"
        segments.append((str(sym), offset, offset + n))
        offset += n

    if offset != total_samples:
        return None
    return segments


def apply_signal_thresholds(probs: np.ndarray, thresholds: Optional[Sequence[float]] = None) -> np.ndarray:
    """Map softmax probs ``(N, 3)`` [sell, hold, buy] to signals in {-1, 0, 1}.

    ``thresholds=None``: argmax. ``[t_sell, t_buy]``: buy if ``p_buy >= t_buy`` and
    ``p_buy >= p_sell``; else sell if ``p_sell >= t_sell``; else hold.
    """
    probs = np.asarray(probs, dtype=np.float64).reshape(-1, 3)
    if thresholds is None:
        return np.argmax(probs, axis=1).astype(np.int64) - 1
    t_sell, t_buy = (float(t) for t in thresholds)
    p_sell, p_buy = probs[:, 0], probs[:, 2]
    buy = (p_buy >= t_buy) & (p_buy >= p_sell)
    sell = ~buy & (p_sell >= t_sell)
    out = np.zeros(len(probs), dtype=np.int64)
    out[buy] = 1
    out[sell] = -1
    return out


def _macro_f1_3(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Macro F1 over labels (-1, 0, 1) (same as sklearn with zero_division=0), numpy only."""
    f1s = []
    for c in (-1, 0, 1):
        tp = float(np.sum((y_pred == c) & (y_true == c)))
        fp = float(np.sum((y_pred == c) & (y_true != c)))
        fn = float(np.sum((y_pred != c) & (y_true == c)))
        denom = 2 * tp + fp + fn
        f1s.append(2 * tp / denom if denom > 0 else 0.0)
    return float(np.mean(f1s))


def _backtest_over_segments(
    last_closes: np.ndarray,
    signals: np.ndarray,
    segments: Optional[List[Tuple[str, int, int]]],
    transaction_cost: float,
) -> Dict[str, Any]:
    """Backtest per symbol segment (equal-weight mean) or over the whole sequence."""
    if segments is not None and len(segments) > 1:
        per_symbol_bt: Dict[str, Dict[str, Any]] = {}
        for sym, start, end in segments:
            per_symbol_bt[sym] = compute_backtest_metrics(
                close=last_closes[start:end],
                signals=signals[start:end],
                transaction_cost=transaction_cost,
            )
        bt_vals = list(per_symbol_bt.values())
        return {
            "strategy_return": float(np.mean([b["strategy_return"] for b in bt_vals])),
            "buy_and_hold_return": float(np.mean([b["buy_and_hold_return"] for b in bt_vals])),
            "buy_and_hold_gross_return": float(
                np.mean([b["buy_and_hold_gross_return"] for b in bt_vals])
            ),
            "excess_return_vs_buy_and_hold": float(
                np.mean([b["excess_return_vs_buy_and_hold"] for b in bt_vals])
            ),
            "num_trades": int(sum(b["num_trades"] for b in bt_vals)),
            "transaction_cost": transaction_cost,
            "n_bars": int(len(signals)),
            "aggregation": "equal_weight_mean_across_symbols",
            "per_symbol": per_symbol_bt,
        }
    return compute_backtest_metrics(close=last_closes, signals=signals, transaction_cost=transaction_cost)


# ---------------------------------------------------------------------------
# Realistic signal backtest (t+1 open execution, risk metrics, barrier holding)
# ---------------------------------------------------------------------------

BARS_PER_YEAR = 252 * 7  # hourly bars (7 per NY session)
BACKTEST_EXECUTIONS = ("next_open", "same_close")
BACKTEST_HOLDS = ("signal", "barrier")


def signal_positions(signals: Sequence[int], hold: str = "signal", horizon: Optional[int] = None) -> np.ndarray:
    """Long-only exposure in {0, 1} decided at each signal bar (held over the *next* bar).

    ``hold="signal"``: buy (+1) enters, sell (-1) exits, hold (0) keeps the position (same state machine as
    ``compute_backtest_metrics``). ``hold="barrier"``: a buy holds for ``horizon`` bars and then exits (the
    vertical barrier of the triple-barrier label the signal head is trained on); a new buy while long restarts
    the clock; sells are ignored.
    """
    sig = np.asarray(signals, dtype=np.int64).reshape(-1)
    pos = np.zeros(len(sig), dtype=np.float64)
    if hold == "signal":
        p = 0.0
        for i, s in enumerate(sig):
            if s == 1:
                p = 1.0
            elif s == -1:
                p = 0.0
            pos[i] = p
    elif hold == "barrier":
        if horizon is None or int(horizon) < 1:
            raise ValueError("hold='barrier' needs horizon >= 1")
        left = 0
        for i, s in enumerate(sig):
            if s == 1:
                left = int(horizon)
            pos[i] = 1.0 if left > 0 else 0.0
            left = max(left - 1, 0)
    else:
        raise ValueError(f"hold must be one of {BACKTEST_HOLDS}, got {hold!r}")
    return pos


def position_bar_returns(close, next_open, next_close, pos, execution: str = "next_open",
                         transaction_cost: float = 0.0005) -> np.ndarray:
    """Net simple return of bar t+1 for exposure ``pos[t]`` decided at the close of bar t.

    ``next_open``: the gap close[t] -> open[t+1] is earned with the previous exposure, the trade happens at
    open[t+1] (cost ``transaction_cost`` per unit traded), then open[t+1] -> close[t+1] with the new exposure.
    ``same_close`` (legacy, optimistic): trade at close[t]. Starts flat and closes the final position at the
    end (exit cost on the last bar), like ``compute_backtest_metrics``.
    """
    close = np.asarray(close, np.float64)
    nc = np.asarray(next_close, np.float64)
    pos = np.asarray(pos, np.float64)
    prev = np.r_[0.0, pos[:-1]]
    trade = np.abs(pos - prev)
    c = float(transaction_cost)
    if execution == "same_close":
        r = (1 - c * trade) * (1 + pos * (nc / close - 1)) - 1
    elif execution == "next_open":
        no = np.asarray(next_open, np.float64)
        r = (1 + prev * (no / close - 1)) * (1 - c * trade) * (1 + pos * (nc / no - 1)) - 1
    else:
        raise ValueError(f"execution must be one of {BACKTEST_EXECUTIONS}, got {execution!r}")
    if len(r):
        r[-1] = (1 + r[-1]) * (1 - c * pos[-1]) - 1
    return r


def return_metrics(ret, pos=None, periods_per_year: int = BARS_PER_YEAR) -> Dict[str, float]:
    """Total return, annualized Sharpe / Sortino (rf = 0), max drawdown and, with ``pos``, mean exposure and
    annual one-way turnover (initial entry included) of a per-bar return series."""
    ret = np.asarray(ret, np.float64)
    n = len(ret)
    if n == 0:
        return {"total_return": 0.0, "sharpe": 0.0, "sortino": 0.0, "mdd": 0.0, "exposure": 0.0, "turnover": 0.0}
    eq = np.cumprod(1 + ret)
    peak = np.maximum.accumulate(np.r_[1.0, eq])[1:]
    sd = float(np.std(ret, ddof=1)) if n > 1 else 0.0
    down = float(np.sqrt(np.mean(np.minimum(ret, 0.0) ** 2)))
    ann = math.sqrt(periods_per_year)
    out = {
        "total_return": float(eq[-1] - 1),
        "sharpe": float(np.mean(ret) / sd * ann) if sd > 0 else 0.0,
        "sortino": float(np.mean(ret) / down * ann) if down > 0 else 0.0,
        "mdd": float(np.max(1 - eq / peak)),
    }
    if pos is not None:
        pos = np.asarray(pos, np.float64)
        out["exposure"] = float(np.mean(pos))
        out["turnover"] = float(np.sum(np.abs(np.diff(np.r_[0.0, pos]))) / (n / periods_per_year))
    return out


def signal_backtest(close, next_open, next_close, signals, execution: str = "next_open", hold: str = "signal",
                    horizon: Optional[int] = None, transaction_cost: float = 0.0005,
                    periods_per_year: int = BARS_PER_YEAR) -> Dict[str, Any]:
    """Long-only signal backtest on consecutive decision bars vs buy-and-hold under the same execution.

    ``close[i]`` = close of decision bar t_i, ``next_open[i]`` / ``next_close[i]`` = open / close of bar t_i + 1
    (decision bars must be consecutive bars of one symbol). Returns the legacy keys (``strategy_return``,
    ``buy_and_hold_return``, ``excess_return_vs_buy_and_hold``, ``num_trades`` = entries) plus Sharpe, Sortino,
    MDD, exposure, turnover for the strategy and B&H (``bh_*``); ``_returns`` = per-bar net returns.
    """
    pos = signal_positions(signals, hold, horizon)
    ret = position_bar_returns(close, next_open, next_close, pos, execution, transaction_cost)
    bh_pos = np.ones(len(pos))
    bh = position_bar_returns(close, next_open, next_close, bh_pos, execution, transaction_cost)
    m = return_metrics(ret, pos, periods_per_year)
    b = return_metrics(bh, bh_pos, periods_per_year)
    return {
        "execution": execution,
        "hold": hold,
        "horizon": int(horizon) if hold == "barrier" else None,
        "strategy_return": m["total_return"],
        "buy_and_hold_return": b["total_return"],
        "excess_return_vs_buy_and_hold": float(m["total_return"] - b["total_return"]),
        "num_trades": int(np.sum(np.diff(np.r_[0.0, pos]) > 0)),
        "sharpe": m["sharpe"], "sortino": m["sortino"], "mdd": m["mdd"],
        "exposure": m["exposure"], "turnover": m["turnover"],
        "bh_sharpe": b["sharpe"], "bh_sortino": b["sortino"], "bh_mdd": b["mdd"],
        "transaction_cost": float(transaction_cost),
        "n_bars": int(len(pos)),
        "_returns": ret,
    }


SIGNAL_BT_MEAN_KEYS = ("strategy_return", "buy_and_hold_return", "excess_return_vs_buy_and_hold", "sharpe",
                       "sortino", "mdd", "exposure", "turnover", "bh_sharpe", "bh_sortino", "bh_mdd")


def signal_backtest_over_segments(close, next_open, next_close, signals, segments=None, **kw) -> Dict[str, Any]:
    """``signal_backtest`` per symbol segment; metrics are equal-weight means over symbols (``per_symbol`` kept)."""
    if not segments:
        segments = [("all", 0, len(signals))]
    per = {sym: signal_backtest(close[a:b], next_open[a:b], next_close[a:b], signals[a:b], **kw)
           for sym, a, b in segments}
    vals = list(per.values())
    out = {k: float(np.mean([v[k] for v in vals])) for k in SIGNAL_BT_MEAN_KEYS}
    first = vals[0]
    out.update({"execution": first["execution"], "hold": first["hold"], "horizon": first["horizon"],
                "num_trades": int(sum(v["num_trades"] for v in vals)), "transaction_cost": first["transaction_cost"],
                "n_bars": int(len(signals))})
    if len(per) > 1:
        out["aggregation"] = "equal_weight_mean_across_symbols"
        out["per_symbol"] = {s: {k: v for k, v in d.items() if not k.startswith("_")} for s, d in per.items()}
    return out


def _block_segments(segments, n_total: int, n_blocks: int):
    """Split every symbol segment into ``n_blocks`` contiguous time blocks -> list (per block) of segments."""
    segs = segments or [("all", 0, n_total)]
    out = [[] for _ in range(n_blocks)]
    for sym, a, b in segs:
        edges = np.linspace(a, b, n_blocks + 1).round().astype(int)
        for j in range(n_blocks):
            if edges[j + 1] > edges[j]:
                out[j].append((sym, int(edges[j]), int(edges[j + 1])))
    return out


SIGNAL_THRESHOLD_GRID = tuple(round(float(t), 2) for t in np.arange(0.20, 0.951, 0.05))


def _subset_segments(segs):
    """Concatenated row indices of ``segs`` and the same segments re-based onto that subset."""
    idx, rel, off = [], [], 0
    for sym, a, b in segs:
        idx.append(np.arange(a, b))
        rel.append((sym, off, off + b - a))
        off += b - a
    return (np.concatenate(idx) if idx else np.zeros(0, dtype=np.int64)), rel


def select_signal_thresholds(
    eval_result: Dict[str, Any],
    mode: str = "val_f1",
    transaction_cost: float = 0.0005,
    grid: Sequence[float] = SIGNAL_THRESHOLD_GRID,
    n_blocks: int = 1,
    execution: str = "next_open",
    hold: str = "signal",
    horizon: Optional[int] = None,
) -> Dict[str, Any]:
    """Pick ``[t_sell, t_buy]`` on a (validation) ``evaluate_model`` result.

    ``val_f1`` maximizes 3-class macro F1; ``val_return`` maximizes the legacy same-close backtest net return
    (after ``transaction_cost``); ``val_sharpe`` maximizes the Sharpe of ``signal_backtest`` with
    ``execution`` / ``hold`` / ``horizon``. Ties -> higher thresholds (fewer trades).

    ``n_blocks > 1``: every symbol segment is cut into ``n_blocks`` contiguous time blocks, the optimum is found
    per block and the thresholds are the per-coordinate median of the block optima (more robust to one lucky
    stretch than a single optimum). Returns ``{"thresholds", "score" (on the whole input), "argmax_score",
    "mode", "n_blocks", "block_thresholds"}``.
    """
    probs = eval_result["_signal_probs"]
    y_true = eval_result["_true_signals"]
    last_closes = eval_result["_last_closes"]
    segments = eval_result.get("_segments")
    next_open = eval_result.get("_next_open")
    next_close = eval_result.get("_next_close")
    if mode == "val_sharpe" and next_close is None:
        raise ValueError("val_sharpe needs _next_open/_next_close in the eval result")
    if mode not in ("val_f1", "val_return", "val_sharpe"):
        raise ValueError(f"unknown signal_threshold_mode {mode!r}")

    def score(sig: np.ndarray, idx, segs) -> float:
        if mode == "val_f1":
            return _macro_f1_3(y_true[idx], sig)
        if mode == "val_return":
            return float(_backtest_over_segments(last_closes[idx], sig, segs, transaction_cost)["strategy_return"])
        return float(signal_backtest_over_segments(
            last_closes[idx], next_open[idx], next_close[idx], sig, segs, execution=execution, hold=hold,
            horizon=horizon, transaction_cost=transaction_cost)["sharpe"])

    def best_on(idx, segs):
        p = probs[idx]
        best_key, best = None, None
        for t_sell in grid:
            for t_buy in grid:
                sc = score(apply_signal_thresholds(p, (t_sell, t_buy)), idx, segs)
                key = (sc, t_sell + t_buy, t_buy)
                if best_key is None or key > best_key:
                    best_key, best = key, [float(t_sell), float(t_buy)]
        return best, float(best_key[0])

    n = len(y_true)
    all_idx = np.arange(n)
    if int(n_blocks) <= 1:
        thresholds, sc = best_on(all_idx, segments)
        blocks = None
    else:
        blocks = []
        for segs in _block_segments(segments, n, int(n_blocks)):
            idx, rel = _subset_segments(segs)
            if len(idx):
                blocks.append(best_on(idx, rel)[0])
        thresholds = [float(np.median([b[0] for b in blocks])), float(np.median([b[1] for b in blocks]))]
        sc = score(apply_signal_thresholds(probs, thresholds), all_idx, segments)
    return {
        "mode": mode,
        "thresholds": thresholds,
        "score": sc,
        "argmax_score": score(apply_signal_thresholds(probs, None), all_idx, segments),
        "n_blocks": int(n_blocks),
        "block_thresholds": blocks,
    }


def evaluate_model(
    model: torch.nn.Module,
    dataloader: Any,
    config: ModelConfig,
    freqs_cis: Optional[torch.Tensor] = None,
    split_name: str = "eval",
    train_mean_returns: Optional[np.ndarray] = None,
    print_report: bool = True,
    preprocessor: Optional[Preprocessor] = None,
    signal_thresholds: Any = "config",
) -> Dict[str, Any]:
    """Run full evaluation of ``model`` on ``dataloader``.

    Signals for classification / backtest come from ``apply_signal_thresholds`` with
    ``signal_thresholds`` (default: ``config.signal_thresholds``; ``None`` = argmax).

    Computes loss, per-offset & aggregate regression metrics vs persistence & drift
    baselines, directional accuracy vs always-up & majority-class baselines, full
    3-class & non-hold classification metrics, and backtest vs buy-and-hold.

    The model predicts normalized log returns; losses are reported in that (training)
    space, while regression metrics are computed on price ratios
    ``exp(z * train_std_k)`` so persistence (= log return 0 = ratio 1), skill score and
    directional accuracy keep their P1 meaning. ``preprocessor`` defaults to the one
    attached to ``dataloader.dataset``; without one, unit scaling is assumed.
    """
    model.eval()
    device = config.device
    if freqs_cis is None:
        freqs_cis = precompute_freqs_cis(config.window_size, config.dim_head, device=device)

    if preprocessor is None:
        preprocessor = resolve_preprocessor(dataloader)
    if preprocessor is None:
        preprocessor = Preprocessor.identity(config)
    offsets = [int(k) for k in config.future_offset]
    signal_loss_fn = build_signal_loss(config, preprocessor)

    pred_prices_list: List[np.ndarray] = []
    true_prices_list: List[np.ndarray] = []
    signal_probs_list: List[np.ndarray] = []
    true_signals_list: List[np.ndarray] = []
    pred_changes_list: List[np.ndarray] = []
    true_changes_list: List[np.ndarray] = []
    close_windows_list: List[np.ndarray] = []
    next_open_list: List[np.ndarray] = []
    next_close_list: List[np.ndarray] = []

    weighted_total_loss = 0.0
    weighted_price_loss = 0.0
    weighted_signal_loss = 0.0
    weighted_change_loss = 0.0
    total_samples = 0

    with torch.no_grad():
        for batch in dataloader:
            inputs = [x.to(device, dtype=torch.float32) for x in batch["input"]]
            labels = batch["labels"]
            y_price = labels["price"].to(device, dtype=torch.float32)
            y_signal = labels["signal"].to(device, dtype=torch.float32)
            y_change = labels["change"].to(device, dtype=torch.float32)

            out_prices, out_signal, out_changes = model(
                inputs, freqs_cis=freqs_cis, **model_context_kwargs(model, batch, device))

            if out_prices.ndim == 1:
                out_prices = out_prices.unsqueeze(-1)
            if y_price.ndim == 1:
                y_price = y_price.unsqueeze(-1)

            bsz = int(y_price.shape[0])
            losses = last_position_losses(out_prices, out_signal, out_changes, y_price, y_signal, y_change,
                                          config.loss_weights, signal_loss_fn).tolist()
            weighted_total_loss += losses[0] * bsz
            weighted_price_loss += losses[1] * bsz
            weighted_signal_loss += losses[2] * bsz
            weighted_change_loss += losses[3] * bsz
            total_samples += bsz

            pred_prices_list.append(out_prices.detach().float().cpu().numpy())
            true_prices_list.append(y_price.detach().cpu().numpy())
            signal_probs_list.append(torch.softmax(out_signal.float(), dim=-1).cpu().numpy())
            true_signals_list.append(y_signal.reshape(-1).detach().cpu().numpy())
            pred_changes_list.append(out_changes.reshape(-1).detach().cpu().numpy())
            true_changes_list.append(y_change.reshape(-1).detach().cpu().numpy())
            if "close_window" in batch:
                close_windows_list.append(batch["close_window"].detach().cpu().numpy().astype(np.float64))
            else:
                # synthetic batches without raw closes: flat price -> drift == persistence, no trades
                close_windows_list.append(np.ones((bsz, inputs[0].shape[1]), dtype=np.float64))
            nan = np.full(bsz, np.nan)
            next_open_list.append(batch["next_open"].cpu().numpy().astype(np.float64) if "next_open" in batch else nan)
            next_close_list.append(batch["next_close"].cpu().numpy().astype(np.float64) if "next_close" in batch else nan)

    if total_samples == 0:
        raise ValueError(f"Evaluation dataloader for split '{split_name}' yielded 0 samples")

    # normalized log returns -> log returns -> price ratios close[t+k]/close[t]
    pred_log = preprocessor.denormalize_price(np.concatenate(pred_prices_list, axis=0).astype(np.float64))
    true_log = preprocessor.denormalize_price(np.concatenate(true_prices_list, axis=0).astype(np.float64))
    pred_prices = np.exp(pred_log)
    true_prices = np.exp(true_log)
    if isinstance(signal_thresholds, str) and signal_thresholds == "config":
        signal_thresholds = getattr(config, "signal_thresholds", None)
    signal_probs = np.concatenate(signal_probs_list, axis=0).astype(np.float64)
    pred_signals = apply_signal_thresholds(signal_probs, signal_thresholds)
    true_signals = np.concatenate(true_signals_list, axis=0).astype(np.int64)
    pred_changes_log = preprocessor.denormalize_change(np.concatenate(pred_changes_list, axis=0).astype(np.float64))
    true_changes_log = preprocessor.denormalize_change(np.concatenate(true_changes_list, axis=0).astype(np.float64))
    close_windows = np.concatenate(close_windows_list, axis=0)

    if train_mean_returns is not None:
        drift_pred = np.broadcast_to(
            np.asarray(train_mean_returns, dtype=np.float64)[None, :], true_prices.shape
        )
        drift_source = "train_mean"
    else:
        full = compute_window_drift_predictions(close_windows, offsets)
        drift_pred = full[:, [k - 1 for k in offsets]]
        drift_source = "window_drift"

    regression = compute_regression_metrics(
        y_true=true_prices,
        y_pred=pred_prices,
        offsets=offsets,
        error_threshold=config.error_threshold,
        drift_pred=drift_pred,
    )
    classification = compute_classification_metrics(true_signals, pred_signals)

    last_closes = close_windows[:, -1]
    tc = float(getattr(config, "transaction_cost", 0.0005))
    segments = _extract_symbol_segments(dataloader, total_samples)
    legacy_backtest = _backtest_over_segments(last_closes, pred_signals, segments, tc)
    next_open = np.concatenate(next_open_list)
    next_close = np.concatenate(next_close_list)
    if not np.isfinite(next_close).all():
        # batches without bar t+1 prices (synthetic loaders): next close = following sample's close
        # (segment end: flat), and no open -> same-close execution
        nxt = np.r_[last_closes[1:], last_closes[-1:]]
        for _, a, b in (segments or [("all", 0, total_samples)]):
            nxt[b - 1] = last_closes[b - 1]
        next_close = np.where(np.isfinite(next_close), next_close, nxt)
    execution = getattr(config, "backtest_execution", "next_open")
    open_missing = not np.isfinite(next_open).all()
    if open_missing:
        next_open = next_close.copy()
        if execution == "next_open":
            execution = "same_close"
    backtest = signal_backtest_over_segments(
        last_closes, next_open, next_close, pred_signals, segments, execution=execution,
        hold=getattr(config, "backtest_hold", "signal"), horizon=getattr(config, "barrier_horizon", None),
        transaction_cost=tc)
    backtest["buy_and_hold_gross_return"] = legacy_backtest["buy_and_hold_gross_return"]
    backtest["execution_fallback_no_open"] = bool(open_missing)

    # change head = triple-barrier outcome: metrics on the tb_return ratio and on its log
    pred_change_ratio = np.exp(pred_changes_log)
    true_change_ratio = np.exp(true_changes_log)
    change_mse = float(np.mean((pred_change_ratio - true_change_ratio) ** 2))
    change_mae = float(np.mean(np.abs(pred_change_ratio - true_change_ratio)))
    change_log_mse = float(np.mean((pred_changes_log - true_changes_log) ** 2))
    change_persist_log_mse = float(np.mean(true_changes_log ** 2))

    # log-return-space skill per offset (persistence = 0 log return), the space the loss lives in
    for i, k in enumerate(offsets):
        mse_log = float(np.mean((pred_log[:, i] - true_log[:, i]) ** 2))
        persist_log = float(np.mean(true_log[:, i] ** 2))
        entry = regression["per_offset"][str(k)]
        entry["log_mse"] = mse_log
        entry["log_persistence_mse"] = persist_log
        entry["log_skill_score"] = _safe_skill_score(mse_log, persist_log)

    loss_summary = {
        "total": float(weighted_total_loss / total_samples),
        "price": float(weighted_price_loss / total_samples),
        "signal": float(weighted_signal_loss / total_samples),
        "change": float(weighted_change_loss / total_samples),
        "change_mse": change_mse,
        "change_mae": change_mae,
        "change_log_mse": change_log_mse,
        "change_skill_score_vs_zero": _safe_skill_score(change_log_mse, change_persist_log_mse),
        "space": "normalized_log_return",
    }

    agg = regression["aggregate"]
    baselines = {
        "persistence": {
            "aggregate_mse": agg["persistence_mse"],
            "aggregate_mae": agg["persistence_mae"],
            "aggregate_skill_score": agg["skill_score"],
            "per_offset": {
                k: {
                    "mse": v["persistence_mse"],
                    "mae": v["persistence_mae"],
                    "skill_score": v["skill_score"],
                }
                for k, v in regression["per_offset"].items()
            },
        },
        "drift": {
            "source": drift_source,
            "aggregate_mse": agg.get("drift_mse"),
            "aggregate_mae": agg.get("drift_mae"),
            "aggregate_skill_score": agg.get("skill_score_vs_drift"),
            "per_offset": {
                k: {
                    "mse": v.get("drift_mse"),
                    "mae": v.get("drift_mae"),
                    "skill_score": v.get("skill_score_vs_drift"),
                }
                for k, v in regression["per_offset"].items()
            },
        },
        "directional": {
            "always_up_accuracy": agg["always_up_accuracy"],
            "majority_class_accuracy": agg["majority_class_accuracy"],
            "per_offset": {
                k: {
                    "always_up_accuracy": v["always_up_accuracy"],
                    "majority_class_accuracy": v["majority_class_accuracy"],
                    "majority_class": v["majority_class"],
                }
                for k, v in regression["per_offset"].items()
            },
        },
        "buy_and_hold": {
            "net_return": backtest["buy_and_hold_return"],
            "gross_return": backtest["buy_and_hold_gross_return"],
            "excess_return": backtest["excess_return_vs_buy_and_hold"],
        },
    }

    # Per-offset arrays (one column per config.future_offset) for validate_model / TensorBoard
    signed_ratio_all = (pred_prices - true_prices) / (true_prices + 1e-6)
    abs_ratio_all = np.abs(signed_ratio_all)
    legacy_arrays = {
        "accuracies_pct": np.mean(abs_ratio_all < config.error_threshold, axis=0) * 100.0,
        "error_ratios_pct": np.mean(abs_ratio_all, axis=0) * 100.0,
        "error_trends_pct": np.mean(signed_ratio_all, axis=0) * 100.0,
        "ud_accuracies_pct": np.mean((true_prices > 1.0) == (pred_prices > 1.0), axis=0) * 100.0,
    }

    result: Dict[str, Any] = {
        "split_name": split_name,
        "n_samples": int(total_samples),
        "loss": loss_summary,
        "per_offset": regression["per_offset"],
        "aggregate": agg,
        "baselines": baselines,
        "classification": classification,
        "backtest": backtest,
        # legacy optimistic mode (trade at the signal bar's close), kept for comparison with older reports
        "backtest_same_close_legacy": legacy_backtest,
        "signal_decision": {
            "rule": "argmax" if signal_thresholds is None else "thresholds",
            "thresholds": None if signal_thresholds is None else [float(t) for t in signal_thresholds],
        },
        "_legacy_arrays": legacy_arrays,
        # raw arrays for threshold selection (keys starting with "_" are not JSON-logged)
        "_signal_probs": signal_probs,
        "_true_signals": true_signals,
        "_last_closes": last_closes,
        "_segments": segments,
        "_next_open": next_open,
        "_next_close": next_close,
    }

    if print_report:
        log.info(format_evaluation_report(result))

    return result


def format_evaluation_report(result: Dict[str, Any]) -> str:
    """Format a readable multi-line console summary for an evaluation result."""
    lines: List[str] = []
    split_name = result.get("split_name", "eval")
    n_samples = result.get("n_samples", 0)
    loss = result["loss"]
    lines.append(
        f"=== Evaluation [{split_name}] (n={n_samples}, total_loss={loss['total']:.6f}, "
        f"price_mse={loss['price']:.6f}, signal_loss={loss['signal']:.6f}, change_mse={loss['change']:.6f}) ==="
    )
    lines.append(
        f"{'Offset':>6} | {'MSE':>10} | {'PersistMSE':>10} | {'Skill':>8} | {'MAE':>9} | "
        f"{'DirAcc':>7} | {'AlwUp':>7} | {'DriftSkill':>10}"
    )
    lines.append("-" * 86)
    for key in sorted(result["per_offset"].keys(), key=lambda x: int(x)):
        m = result["per_offset"][key]
        skill_str = f"{m['skill_score']:+8.4f}" if m["skill_score"] is not None else "     N/A"
        dskill = m.get("skill_score_vs_drift")
        dskill_str = f"{dskill:+10.4f}" if dskill is not None else "       N/A"
        lines.append(
            f"{m['offset']:>6} | {m['mse']:>10.6f} | {m['persistence_mse']:>10.6f} | {skill_str} | "
            f"{m['mae']:>9.6f} | {m['directional_accuracy']*100:>6.2f}% | "
            f"{m['always_up_accuracy']*100:>6.2f}% | {dskill_str}"
        )

    agg = result["aggregate"]
    agg_skill = f"{agg['skill_score']:+8.4f}" if agg["skill_score"] is not None else "     N/A"
    agg_dskill = agg.get("skill_score_vs_drift")
    agg_dskill_str = f"{agg_dskill:+10.4f}" if agg_dskill is not None else "       N/A"
    lines.append("-" * 86)
    lines.append(
        f"{'AGG':>6} | {agg['mse']:>10.6f} | {agg['persistence_mse']:>10.6f} | {agg_skill} | "
        f"{agg['mae']:>9.6f} | {agg['directional_accuracy']*100:>6.2f}% | "
        f"{agg['always_up_accuracy']*100:>6.2f}% | {agg_dskill_str}"
    )

    cls3 = result["classification"]["all_classes"]
    cls_nh = result["classification"]["non_hold_only"]
    lines.append(
        f"3-Class Signal Metrics (sell=-1, hold=0, buy=1): "
        f"Macro F1={cls3['macro_f1']:.4f}, Weighted F1={cls3['weighted_f1']:.4f}, Acc={cls3['accuracy']:.4f}"
    )
    for name in ("sell", "hold", "buy"):
        c = cls3["per_class"][name]
        lines.append(
            f"  {name:>4} ({c['label']:+d}): P={c['precision']:.4f}, R={c['recall']:.4f}, "
            f"F1={c['f1']:.4f}, Support={c['support']}"
        )
    lines.append(f"  3x3 Confusion Matrix (rows=true [-1,0,1], cols=pred [-1,0,1]): {cls3['confusion_matrix']}")
    lines.append(
        f"  Pred counts: sell={cls3['pred_counts']['sell']}, hold={cls3['pred_counts']['hold']}, "
        f"buy={cls3['pred_counts']['buy']}"
    )
    lines.append(
        f"Non-Hold-Only Signal Metrics (true != 0, n={cls_nh['n_samples']}): "
        f"Macro F1={cls_nh['macro_f1']:.4f}, 2x2 CM={cls_nh['confusion_matrix']}, "
        f"pred_hold_on_non_hold={cls_nh['predicted_hold_on_non_hold']}"
    )

    bt = result["backtest"]
    lines.append(
        f"Backtest [{bt.get('execution', 'same_close')}, hold={bt.get('hold', 'signal')}] "
        f"(tc={bt['transaction_cost']*100:.3f}%/trade, entries={bt['num_trades']}): "
        f"Strategy={bt['strategy_return']*100:+.2f}% vs Buy&Hold(net)={bt['buy_and_hold_return']*100:+.2f}% "
        f"(gross={bt['buy_and_hold_gross_return']*100:+.2f}%, excess={bt['excess_return_vs_buy_and_hold']*100:+.2f}%)"
    )
    if "sharpe" in bt:
        lines.append(
            f"  Sharpe={bt['sharpe']:+.2f} (B&H {bt['bh_sharpe']:+.2f}), Sortino={bt['sortino']:+.2f}, "
            f"MDD={bt['mdd']*100:.1f}% (B&H {bt['bh_mdd']*100:.1f}%), exposure={bt['exposure']:.2f}, "
            f"turnover={bt['turnover']:.1f}/yr")
    leg = result.get("backtest_same_close_legacy")
    if leg is not None:
        lines.append(f"  legacy same-close backtest: Strategy={leg['strategy_return']*100:+.2f}% vs "
                     f"Buy&Hold(net)={leg['buy_and_hold_return']*100:+.2f}%")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Structured JSONL run logging
# ---------------------------------------------------------------------------


def get_git_commit(repo_dir: Optional[str] = None) -> str:
    """Return current HEAD commit hash, or 'unknown' if git is unavailable."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_dir,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or "unknown"
    except Exception:
        return "unknown"


def _to_json_safe(obj: Any) -> Any:
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, (np.floating,)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return [_to_json_safe(x) for x in obj.tolist()]
    if isinstance(obj, torch.Tensor):
        return _to_json_safe(obj.detach().cpu().numpy())
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return _to_json_safe(dataclasses.asdict(obj))
    if isinstance(obj, dict):
        return {str(k): _to_json_safe(v) for k, v in obj.items() if not str(k).startswith("_")}
    if isinstance(obj, (list, tuple)):
        return [_to_json_safe(x) for x in obj]
    return str(obj)


def serialize_config(config: ModelConfig) -> Dict[str, Any]:
    """Serialize all ModelConfig fields (including derived post-init fields) to JSON-safe dict."""
    cfg_dict = dataclasses.asdict(config)
    for extra_attr in ("all_cols", "dim_head"):
        if hasattr(config, extra_attr):
            cfg_dict[extra_attr] = getattr(config, extra_attr)
    return _to_json_safe(cfg_dict)


def build_run_log_record(
    eval_result: Dict[str, Any],
    config: ModelConfig,
    split_name: Optional[str] = None,
    metadata: Optional[Dict[str, Any]] = None,
    repo_dir: Optional[str] = None,
) -> Dict[str, Any]:
    """Build a structured JSON-serializable run log record."""
    record: Dict[str, Any] = {
        "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "git_commit": get_git_commit(repo_dir=repo_dir),
        "seed": config.seed,
        "split_mode": getattr(config, "split_mode", "chronological"),
        "split_name": split_name or eval_result.get("split_name", "eval"),
        "config": serialize_config(config),
        "n_samples": eval_result.get("n_samples"),
        "loss": eval_result.get("loss"),
        "per_offset": eval_result.get("per_offset"),
        "aggregate": eval_result.get("aggregate"),
        "baselines": eval_result.get("baselines"),
        "classification": eval_result.get("classification"),
        "backtest": eval_result.get("backtest"),
        "backtest_same_close_legacy": eval_result.get("backtest_same_close_legacy"),
        "signal_decision": eval_result.get("signal_decision"),
    }
    if metadata is not None:
        record["metadata"] = metadata
    return _to_json_safe(record)


def append_metrics_log(
    record: Dict[str, Any],
    log_path: str = "runs/metrics.jsonl",
) -> str:
    """Append one strict JSON line to ``log_path`` (creating parent directories if needed)."""
    parent = os.path.dirname(log_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    safe_record = _to_json_safe(record)
    line = json.dumps(safe_record, ensure_ascii=False, allow_nan=False)
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(line + "\n")
    return log_path


# ---------------------------------------------------------------------------
# Checkpoint save / load & standalone evaluation
# ---------------------------------------------------------------------------


def save_checkpoint(
    model: torch.nn.Module,
    config: ModelConfig,
    checkpoint_path: str,
    preprocessor: Optional[Preprocessor] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> str:
    """Save a self-describing checkpoint: weights + config + fitted preprocessor + feature list.

    ``preprocessor`` is required unless the model's dataloader carried none (it then must be
    passed explicitly); a checkpoint without the train-fitted scaler could not be evaluated
    or used for prediction correctly.
    """
    if preprocessor is None:
        raise ValueError("save_checkpoint requires the train-fitted preprocessor (scaler)")
    preprocessor.check_compatible(config)
    parent = os.path.dirname(checkpoint_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    payload: Dict[str, Any] = {
        "format_version": CHECKPOINT_FORMAT_VERSION,
        "model_state_dict": model.state_dict(),
        "config": dataclasses.asdict(config),
        "feature_cols": list(config.feature_cols),
        "future_offset": list(config.future_offset),
        "preprocessor": preprocessor.to_dict(),
        # also inside "config"; duplicated here so a checkpoint is easy to inspect
        "symbol_vocab": list(getattr(config, "symbol_vocab", None) or []),
        "model_flags": {k: getattr(config, k, None) for k in (
            "use_symbol_embedding", "use_time_features", "patch_len", "dense_loss", "min_context")},
    }
    if extra:
        payload["extra"] = extra
    torch.save(payload, checkpoint_path)
    return checkpoint_path


def _config_from_dict(cfg_dict: Dict[str, Any], device: Optional[str] = None) -> ModelConfig:
    valid_fields = {f.name for f in dataclasses.fields(ModelConfig)}
    filtered = {k: v for k, v in cfg_dict.items() if k in valid_fields}
    # Checkpoints saved before these fields existed were trained with the old behaviour:
    # fixed-ratio barriers and attention dropout == dropout. Don't apply the new defaults.
    filtered.setdefault("barrier_mode", "fixed")
    if "dropout" in filtered:
        filtered.setdefault("attention_dropout", filtered["dropout"])
    if device is not None:
        filtered["device"] = device
    return ModelConfig(**filtered)


def load_checkpoint(
    checkpoint_path: str,
    device: Optional[str] = None,
) -> Tuple[TransformerModel, ModelConfig, Preprocessor]:
    """Load a v3 checkpoint -> ``(model, config, preprocessor)``.

    Older checkpoints are rejected: v2 used bidirectional attention and a symmetric
    (next-bar-peeking) conv embedding without symbol/calendar embeddings; raw state_dicts / P1
    dicts without ``format_version`` predicted clamped price ratios from raw-price inputs.
    """
    target_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    payload = torch.load(checkpoint_path, map_location=target_device, weights_only=False)

    version = payload.get("format_version") if isinstance(payload, dict) else None
    if version == 2:
        raise ValueError(
            f"Checkpoint {checkpoint_path!r} has format_version=2 (bidirectional attention, symmetric "
            f"conv embedding, no symbol/calendar embeddings); format {CHECKPOINT_FORMAT_VERSION} models are "
            "causal and its weights compute a different function. Retrain to create a new checkpoint."
        )
    if version != CHECKPOINT_FORMAT_VERSION:
        raise ValueError(
            f"Unsupported checkpoint {checkpoint_path!r} (format_version={version!r}, expected "
            f"{CHECKPOINT_FORMAT_VERSION}). Checkpoints from before the P2/P3 change used raw-price "
            "inputs and clamped price-ratio outputs and are incompatible; retrain to create a new one."
        )
    for key in ("model_state_dict", "config", "preprocessor", "feature_cols"):
        if key not in payload:
            raise ValueError(f"Checkpoint {checkpoint_path!r} is missing {key!r}")

    config = _config_from_dict(payload["config"], device=target_device)
    preprocessor = Preprocessor.from_dict(payload["preprocessor"])
    if list(payload["feature_cols"]) != list(config.feature_cols):
        raise ValueError("Checkpoint feature_cols disagree with its embedded config")
    preprocessor.check_compatible(config)

    model = TransformerModel(config)
    model.load_state_dict(payload["model_state_dict"])
    model.to(target_device)
    model.eval()
    return model, config, preprocessor


def evaluate_checkpoint(
    checkpoint_path: str,
    dataloader: Any,
    device: Optional[str] = None,
    split_name: str = "test",
    train_mean_returns: Optional[np.ndarray] = None,
    log_path: Optional[str] = None,
    print_report: bool = True,
    metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Load a saved checkpoint and run full evaluation (+ optional JSONL logging)."""
    model, resolved_config, preprocessor = load_checkpoint(checkpoint_path, device=device)
    result = evaluate_model(
        model=model,
        dataloader=dataloader,
        config=resolved_config,
        split_name=split_name,
        train_mean_returns=train_mean_returns,
        print_report=print_report,
        preprocessor=preprocessor,  # always the checkpoint's train-fitted scaler
    )
    if log_path:
        meta = dict(metadata or {})
        meta["checkpoint_path"] = checkpoint_path
        record = build_run_log_record(result, resolved_config, split_name=split_name, metadata=meta)
        append_metrics_log(record, log_path=log_path)
    return result


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Standalone evaluation of a saved Sample_Chart_Model checkpoint.")
    parser.add_argument("--checkpoint", required=True, help="Path to saved model checkpoint (.pt/.pth)")
    parser.add_argument("--data", nargs="+", required=True, help="Hourly CSV file path(s)")
    parser.add_argument("--split-mode", choices=["chronological", "cross_symbol"], default=None)
    parser.add_argument("--split", choices=["train", "val", "test"], default="test")
    parser.add_argument("--device", default=None)
    parser.add_argument("--log-path", default="runs/metrics.jsonl")
    parser.add_argument("--no-log", action="store_true")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    from train import load_multiscale_stock_data

    args = _parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    model, cfg, preprocessor = load_checkpoint(args.checkpoint, device=args.device)
    if args.split_mode is not None:
        cfg.split_mode = args.split_mode

    # Reuse the checkpoint's scaler: nothing is refit on the evaluation data.
    train_dl, val_dl, test_dl = load_multiscale_stock_data(
        hourly_paths=args.data,
        daily_paths=[None] * len(args.data),
        config=cfg,
        preprocessed_dir=None,
        preprocessor=preprocessor,
    )
    split_map = {"train": train_dl, "val": val_dl, "test": test_dl}
    result = evaluate_model(
        model=model,
        dataloader=split_map[args.split],
        config=cfg,
        split_name=args.split,
        train_mean_returns=np.asarray(preprocessor.train_mean_ratio, dtype=np.float64),
        preprocessor=preprocessor,
    )
    if not args.no_log and args.log_path:
        record = build_run_log_record(
            result, cfg, split_name=args.split, metadata={"checkpoint_path": args.checkpoint}
        )
        append_metrics_log(record, log_path=args.log_path)
    return result


if __name__ == "__main__":
    main()
