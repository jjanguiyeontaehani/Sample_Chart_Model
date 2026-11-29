"""Shared preprocessing for train / evaluate / predict (single source of feature order).

Pipeline per symbol (``prepare_series``):

1. read raw OHLCV from CSV (``read_price_csv``); indicator columns stored in the CSV are
   ignored, because the notebook back-filled their warm-up NaNs (lookahead);
2. recompute indicators from past bars only and derive *stationary* features
   (log returns / ratios to close / rescaled RSI / rolling log-volume z-score);
3. drop the leading warm-up rows (NaN indicators, at least ``config.min_warmup_bars``)
   instead of back-filling them; ``warmup_dropped`` keeps the raw-row offset;
4. compute targets: triple-barrier label + ``log(tb_return)`` (``labels.py``) and the
   per-offset log returns ``log(close[t+k] / close[t])`` built inside each split.

``Preprocessor`` holds everything that is *fitted on the train split only*: per-feature
mean/std (global across symbols), per-offset target std, change-target std, signal class
weights and the train mean price ratio (drift baseline). It serializes to a plain dict that
is stored inside the checkpoint.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Sequence

import numpy as np
import pandas as pd

from labels import triple_barrier_labels, volatility_barriers

PREPROCESSOR_VERSION = 1

# ---------------------------------------------------------------------------
# Indicators (same formulas as parse_chart.ipynb, but no back-fill)
# ---------------------------------------------------------------------------


def compute_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Return a frame of raw indicators computed from past bars only (NaN during warm-up)."""
    close = df["close"].astype(np.float64)
    out = pd.DataFrame(index=df.index)
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    out["macd"] = ema12 - ema26
    out["signal_line"] = out["macd"].ewm(span=9, adjust=False).mean()
    out["macd_hist"] = out["macd"] - out["signal_line"]
    for w in (10, 20, 50):
        out[f"sma_{w}"] = close.rolling(window=w).mean()
    std20 = close.rolling(window=20).std()
    out["upper_band"] = out["sma_20"] + 2.0 * std20
    out["lower_band"] = out["sma_20"] - 2.0 * std20
    out["bollinger_width"] = out["upper_band"] - out["lower_band"]
    delta = close.diff()
    gain = delta.clip(lower=0.0).rolling(window=14).mean()
    loss = (-delta.clip(upper=0.0)).rolling(window=14).mean()
    denom = gain + loss
    # 100 - 100/(1+gain/loss) == 100*gain/(gain+loss); flat window -> neutral 50.
    rsi = 100.0 * gain / denom.where(denom > 0.0)
    out["rsi"] = rsi.where(~(denom == 0.0), 50.0)
    return out


def _rolling_log_volume_z(volume: pd.Series, window: int) -> pd.Series:
    lv = np.log1p(volume.astype(np.float64).clip(lower=0.0))
    mean = lv.rolling(window=window).mean()
    std = lv.rolling(window=window).std()
    z = (lv - mean) / std.where(std > 0.0)
    return z.where(~(std == 0.0), 0.0)


def _feature_registry(window_vol: int) -> Dict[str, Callable[[pd.DataFrame, pd.DataFrame], pd.Series]]:
    def ratio(col):
        return lambda raw, ind: ind[col] / raw["close"] - 1.0

    def by_close(col):
        return lambda raw, ind: ind[col] / raw["close"]

    return {
        "log_return": lambda raw, ind: np.log(raw["close"] / raw["close"].shift(1)),
        "open_close": lambda raw, ind: raw["open"] / raw["close"] - 1.0,
        "high_close": lambda raw, ind: raw["high"] / raw["close"] - 1.0,
        "low_close": lambda raw, ind: raw["low"] / raw["close"] - 1.0,
        "sma_10_close": ratio("sma_10"),
        "sma_20_close": ratio("sma_20"),
        "sma_50_close": ratio("sma_50"),
        "upper_band_close": ratio("upper_band"),
        "lower_band_close": ratio("lower_band"),
        "bollinger_width_close": by_close("bollinger_width"),
        "rsi_centered": lambda raw, ind: ind["rsi"] / 100.0 - 0.5,
        "macd_close": by_close("macd"),
        "macd_signal_close": by_close("signal_line"),
        "macd_hist_close": by_close("macd_hist"),
        "log_volume_z": lambda raw, ind: _rolling_log_volume_z(raw["volume"], window_vol),
    }


AVAILABLE_FEATURES = tuple(_feature_registry(50).keys())

_FEATURE_RAW_DEPS = {"open_close": ("open",), "high_close": ("high",), "low_close": ("low",),
                     "log_volume_z": ("volume",)}


def required_raw_columns(feature_cols: Sequence[str]) -> List[str]:
    cols = ["close"]
    for name in feature_cols:
        if name not in AVAILABLE_FEATURES:
            raise ValueError(f"Unknown feature {name!r}; available: {list(AVAILABLE_FEATURES)}")
        for dep in _FEATURE_RAW_DEPS.get(name, ()):
            if dep not in cols:
                cols.append(dep)
    return cols


def compute_features(raw: pd.DataFrame, feature_cols: Sequence[str], volume_z_window: int = 50) -> np.ndarray:
    """Return ``(N, F)`` float64 features in exactly ``feature_cols`` order (NaN during warm-up)."""
    registry = _feature_registry(int(volume_z_window))
    ind = compute_indicators(raw)
    cols = []
    for name in feature_cols:
        if name not in registry:
            raise ValueError(f"Unknown feature {name!r}; available: {list(registry)}")
        cols.append(np.asarray(registry[name](raw, ind), dtype=np.float64))
    if not cols:
        raise ValueError("feature_cols must not be empty")
    feats = np.stack(cols, axis=1)
    feats[~np.isfinite(feats)] = np.nan
    return feats


# ---------------------------------------------------------------------------
# Calendar features and symbol keys (model context, known in advance -> no leakage)
# ---------------------------------------------------------------------------


def calendar_features(timestamps) -> np.ndarray:
    """``(N, 3)`` float32 ``[session_index, weekday, log_gap]`` per bar from unix seconds.

    - ``session_index``: number of earlier bars on the same calendar date (0 = first bar of
      the day), clipped to 23. Robust to timezone / DST shifts, unlike the wall-clock hour.
    - ``weekday``: Monday = 0 .. Sunday = 6 (date of the bar timestamp as stored in the CSV).
    - ``log_gap``: ``log1p(hours since the previous bar)``; 0 for the first bar. Overnight and
      weekend gaps stand out (hourly bars: 1h -> 0.69, overnight ~17.5h -> 2.9, weekend -> ~4.2).

    Each value at bar t uses timestamps t and t-1 only.
    """
    ts = np.asarray(timestamps, dtype=np.float64)
    n = len(ts)
    out = np.zeros((n, 3), dtype=np.float32)
    if n == 0:
        return out
    day = np.floor(ts / 86400.0).astype(np.int64)
    idx = np.arange(n)
    new_day = np.ones(n, dtype=bool)
    new_day[1:] = day[1:] != day[:-1]
    day_start = np.maximum.accumulate(np.where(new_day, idx, 0))
    out[:, 0] = np.minimum(idx - day_start, 23)
    out[:, 1] = (day + 3) % 7  # 1970-01-01 was a Thursday
    gap_h = np.zeros(n)
    gap_h[1:] = np.maximum(np.diff(ts), 0.0) / 3600.0
    out[:, 2] = np.log1p(gap_h)
    return out


def symbol_key(name: str) -> str:
    """Ticker key used by the symbol embedding: ``"data/AAPL_1h_2023-...csv"`` -> ``"AAPL"``."""
    import os

    base = os.path.splitext(os.path.basename(str(name)))[0]
    return base.split("_")[0].strip().upper() or "UNK"


def build_symbol_vocab(symbols: Sequence[str]) -> List[str]:
    """Sorted unique ticker keys (vocab id = position + 1; id 0 is UNK)."""
    return sorted({symbol_key(s) for s in symbols})


def symbol_index(vocab, name: str) -> int:
    """Vocab id of ``name`` (0 = UNK when absent or no vocab)."""
    key = symbol_key(name)
    vocab = list(vocab or [])
    return vocab.index(key) + 1 if key in vocab else 0


# ---------------------------------------------------------------------------
# Raw CSV reading and per-symbol series preparation
# ---------------------------------------------------------------------------


def read_price_csv(path: str, config: Any) -> pd.DataFrame:
    """Read Date + raw OHLCV (+ labels/tb_return when present) from a chart CSV, sorted by time."""
    needed = required_raw_columns(config.feature_cols)
    with open(path, "r", encoding="utf-8") as f:
        header = next(csv.reader(f))
    optional = [c for c in ("labels", "tb_return") if c in header]
    if "open" in header and "open" not in needed:  # raw open for the t+1-open backtest (not a feature)
        optional.append("open")
    missing = [c for c in ["Date"] + needed if c not in header]
    if missing:
        raise ValueError(f"{path}: missing columns {missing} required by feature_cols")
    df = pd.read_csv(path, usecols=["Date"] + needed + optional)
    df = df.dropna(subset=needed)
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values("Date").reset_index(drop=True)
    return df


@dataclass
class SeriesData:
    """One symbol's preprocessed (but not yet scaled) series after warm-up removal."""

    symbol: str
    timestamps: np.ndarray  # (N,) unix seconds
    close: np.ndarray  # (N,) raw close (for targets, baselines, backtest; never a feature)
    features: np.ndarray  # (N, F) unscaled stationary features, no NaN
    labels: np.ndarray  # (N,) float in {-1, 0, 1}, NaN when the barrier outcome is unknown
    tb_log_return: np.ndarray  # (N,) log(tb_return), NaN when unknown
    warmup_dropped: int  # raw rows removed at the start (raw index = local index + this)
    # (N, 3) float32 [session bar index, day of week, log1p(gap hours)] from calendar_features;
    # None -> derived from ``timestamps`` (the first row then has gap 0).
    calendar: np.ndarray = None
    # (N,) raw open (backtest execution at the next bar's open; never a feature). None when the CSV has none.
    open: np.ndarray = None

    def __post_init__(self):
        if self.calendar is None:
            self.calendar = calendar_features(self.timestamps)

    def __len__(self) -> int:
        return len(self.close)

    def slice(self, slc: slice) -> "SeriesData":
        start = 0 if slc.start is None else slc.start
        return SeriesData(
            symbol=self.symbol,
            timestamps=self.timestamps[slc],
            close=self.close[slc],
            features=self.features[slc],
            labels=self.labels[slc],
            tb_log_return=self.tb_log_return[slc],
            warmup_dropped=self.warmup_dropped + start,
            calendar=self.calendar[slc],
            open=None if self.open is None else self.open[slc],
        )


def barrier_fractions(close: np.ndarray, config: Any):
    """Triple-barrier ``(pt, sl)`` for ``config.barrier_mode`` (scalars or per-row arrays)."""
    mode = getattr(config, "barrier_mode", "fixed")
    if mode == "fixed":
        return float(config.tb_profit_take), float(config.tb_stop_loss)
    if mode == "volatility":
        return volatility_barriers(
            close,
            horizon=config.barrier_horizon,
            window=getattr(config, "tb_vol_window", 50),
            k_pt=getattr(config, "tb_vol_k_pt", 1.0),
            k_sl=getattr(config, "tb_vol_k_sl", 1.0),
        )
    raise ValueError(f"unknown barrier_mode {mode!r}")


def class_weights_from_labels(labels: np.ndarray, mode: str = "sqrt_inv_freq") -> List[float]:
    """[sell, hold, buy] weights from label counts; absent classes get 0.

    ``inv_freq``: n / (3 * n_c). ``sqrt_inv_freq``: proportional to 1/sqrt(n_c). Both are
    normalized so the sample-weighted mean weight over ``labels`` is 1. ``none``: all 1.
    """
    if mode == "none":
        return [1.0, 1.0, 1.0]
    lab = np.asarray(labels).astype(np.int64)
    counts = np.array([np.sum(lab == c) for c in (-1, 0, 1)], dtype=np.float64)
    n = counts.sum()
    if mode == "inv_freq":
        return [float(n / (3.0 * c)) if c > 0 else 0.0 for c in counts]
    if mode == "sqrt_inv_freq":
        norm = n / np.sum(np.sqrt(counts))  # sum_c n_c * w_c == n
        return [float(norm / np.sqrt(c)) if c > 0 else 0.0 for c in counts]
    raise ValueError(f"unknown class_weight_mode {mode!r}")


def prepare_series(df: pd.DataFrame, config: Any, symbol: str = "symbol") -> SeriesData:
    """Shared train/evaluate/predict preprocessing for one symbol (see module docstring)."""
    if not df["Date"].is_monotonic_increasing:
        df = df.sort_values("Date").reset_index(drop=True)
    feats = compute_features(df, config.feature_cols, getattr(config, "volume_z_window", 50))
    close = df["close"].to_numpy(dtype=np.float64)
    if np.any(close <= 0.0):
        raise ValueError(f"{symbol}: close must be strictly positive")

    if getattr(config, "recompute_labels", True):
        pt, sl = barrier_fractions(close, config)
        labels, tb_ratio = triple_barrier_labels(
            close, pt=pt, sl=sl, horizon=config.barrier_horizon, mark_incomplete=True,
        )
    else:
        if "labels" not in df or "tb_return" not in df:
            raise ValueError(f"{symbol}: recompute_labels=False needs 'labels' and 'tb_return' columns")
        labels = df["labels"].to_numpy(dtype=np.float64)
        tb_ratio = df["tb_return"].to_numpy(dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        tb_log = np.where(tb_ratio > 0.0, np.log(tb_ratio), np.nan)

    # Warm-up: drop leading rows with NaN indicators (never back-fill), and at least
    # min_warmup_bars so the EMA-based MACD has burned in.
    finite_rows = np.isfinite(feats).all(axis=1)
    leading_bad = int(np.argmax(finite_rows)) if finite_rows.any() else len(feats)
    warmup = max(int(getattr(config, "min_warmup_bars", 0)), leading_bad)
    rest = feats[warmup:]
    if len(rest) and not np.isfinite(rest).all():
        idx = int(np.where(~np.isfinite(rest).all(axis=1))[0][0]) + warmup
        raise ValueError(
            f"{symbol}: non-finite feature after warm-up at row {idx} (date {df['Date'].iloc[idx]}); "
            "check the raw data (zero/negative prices or volume gaps)."
        )

    ts = df["Date"].to_numpy(dtype="datetime64[ns]").astype("int64") / 1e9
    calendar = calendar_features(ts)  # on the full series, so the first kept bar has a real gap
    return SeriesData(
        symbol=symbol,
        timestamps=ts[warmup:].astype(np.float64),
        close=close[warmup:],
        features=rest,
        labels=labels[warmup:],
        tb_log_return=tb_log[warmup:],
        warmup_dropped=warmup,
        calendar=calendar[warmup:],
        open=df["open"].to_numpy(dtype=np.float64)[warmup:] if "open" in df else None,
    )


# ---------------------------------------------------------------------------
# Samples and targets
# ---------------------------------------------------------------------------


def sample_decision_bars(n_local: int, window_size: int, future_offset: Sequence[int]) -> np.ndarray:
    """Local decision-bar indices ``t`` (last bar of each input window) for a split slice.

    Same count as P1: ``n_local - window_size - max(future_offset)`` samples, so every
    price target ``t + k`` lies inside the slice.
    """
    n_samples = n_local - window_size - int(max(future_offset))
    if n_samples <= 0:
        return np.zeros(0, dtype=np.int64)
    return np.arange(n_samples, dtype=np.int64) + window_size - 1


def price_log_returns(close: np.ndarray, decision_bars: np.ndarray, future_offset: Sequence[int]) -> np.ndarray:
    """``(len(decision_bars), K)`` array of ``log(close[t+k] / close[t])``."""
    close = np.asarray(close, dtype=np.float64)
    offs = np.asarray(list(future_offset), dtype=np.int64)
    base = close[decision_bars]
    fut = close[decision_bars[:, None] + offs[None, :]]
    return np.log(fut / base[:, None])


def valid_sample_mask(series: SeriesData, decision_bars: np.ndarray) -> np.ndarray:
    return np.isfinite(series.labels[decision_bars]) & np.isfinite(series.tb_log_return[decision_bars])


def dense_targets(series: SeriesData, future_offset: Sequence[int], barrier_horizon: int) -> Dict[str, np.ndarray]:
    """Per-row targets + validity masks for the dense (every-position) loss of one split slice.

    Row t: ``price[t, i] = log(close[t+k_i] / close[t])`` valid iff ``t + k_i < len(series)``;
    ``signal[t]`` / ``change[t]`` (triple-barrier label / log tb_return) valid iff finite and
    ``t + barrier_horizon < len(series)``, i.e. the barrier window stays inside the slice (the
    labels were computed on the full series and would otherwise peek into the purge gap or the
    next split). Invalid entries are 0 and must be masked out. Unnormalized (raw log returns).
    """
    n = len(series)
    offs = [int(k) for k in future_offset]
    close = np.asarray(series.close, dtype=np.float64)
    price = np.zeros((n, len(offs)), dtype=np.float64)
    price_mask = np.zeros((n, len(offs)), dtype=bool)
    for i, k in enumerate(offs):
        if n > k:
            price[: n - k, i] = np.log(close[k:] / close[: n - k])
            price_mask[: n - k, i] = True
    inside = np.arange(n) + int(barrier_horizon) < n
    signal_mask = inside & np.isfinite(series.labels)
    change_mask = inside & np.isfinite(series.tb_log_return)
    return {
        "price": price,
        "price_mask": price_mask,
        "signal": np.where(signal_mask, series.labels, 0.0),
        "signal_mask": signal_mask,
        "change": np.where(change_mask, series.tb_log_return, 0.0),
        "change_mask": change_mask,
    }


def dense_window_ends(n_local: int, window_size: int, future_offset: Sequence[int]) -> np.ndarray:
    """Last-bar indices of the dense-loss training windows: every window inside the slice
    whose last bar still has its shortest-horizon target in the slice (targets that do not
    fit are masked by ``dense_targets``)."""
    last = n_local - 1 - int(min(future_offset))
    if last < window_size - 1:
        return np.zeros(0, dtype=np.int64)
    return np.arange(window_size - 1, last + 1, dtype=np.int64)


# ---------------------------------------------------------------------------
# Train-only fitted preprocessor
# ---------------------------------------------------------------------------


@dataclass
class Preprocessor:
    feature_cols: List[str]
    future_offset: List[int]
    feature_mean: List[float]
    feature_std: List[float]
    price_target_std: List[float]
    change_target_std: float
    signal_class_weights: List[float]  # [sell, hold, buy]
    train_mean_ratio: List[float]  # mean close[t+k]/close[t] over train samples (drift baseline)
    feature_clip: float = 10.0
    fit_scope: str = "global_train_split"
    n_train_rows: int = 0
    n_train_samples: int = 0
    version: int = PREPROCESSOR_VERSION
    extra: Dict[str, Any] = field(default_factory=dict)

    # -- fitting ---------------------------------------------------------
    @classmethod
    def fit(cls, train_series: Sequence[SeriesData], config: Any) -> "Preprocessor":
        """Fit on train-split series only (caller guarantees nothing from val/test is passed)."""
        if not train_series:
            raise ValueError("Preprocessor.fit needs at least one train series")
        feats = np.concatenate([s.features for s in train_series], axis=0)
        mean = feats.mean(axis=0)
        std = feats.std(axis=0)
        std = np.where(std > 1e-12, std, 1.0)

        logrets, tb_logs, labels = [], [], []
        for s in train_series:
            bars = sample_decision_bars(len(s), config.window_size, config.future_offset)
            bars = bars[valid_sample_mask(s, bars)]
            if len(bars) == 0:
                continue
            logrets.append(price_log_returns(s.close, bars, config.future_offset))
            tb_logs.append(s.tb_log_return[bars])
            labels.append(s.labels[bars])
        if not logrets:
            raise ValueError("No valid train samples to fit target statistics")
        logrets_arr = np.concatenate(logrets, axis=0)
        tb_arr = np.concatenate(tb_logs)
        lab_arr = np.concatenate(labels).astype(np.int64)

        if getattr(config, "normalize_targets", True):
            p_std = logrets_arr.std(axis=0)
            p_std = np.where(p_std > 1e-12, p_std, 1.0)
            c_std = float(tb_arr.std()) if tb_arr.std() > 1e-12 else 1.0
        else:
            p_std = np.ones(logrets_arr.shape[1])
            c_std = 1.0

        user_w = getattr(config, "signal_loss_weights", None)
        if user_w is not None:
            class_w = [float(w) for w in user_w]
            if len(class_w) != 3:
                raise ValueError("signal_loss_weights must have 3 entries [sell, hold, buy]")
        else:
            class_w = class_weights_from_labels(lab_arr, getattr(config, "class_weight_mode", "inv_freq"))

        return cls(
            feature_cols=list(config.feature_cols),
            future_offset=[int(k) for k in config.future_offset],
            feature_mean=mean.tolist(),
            feature_std=std.tolist(),
            price_target_std=p_std.tolist(),
            change_target_std=c_std,
            signal_class_weights=class_w,
            train_mean_ratio=np.exp(logrets_arr).mean(axis=0).tolist(),
            feature_clip=float(getattr(config, "feature_clip", 10.0)),
            n_train_rows=int(feats.shape[0]),
            n_train_samples=int(logrets_arr.shape[0]),
        )

    @classmethod
    def identity(cls, config: Any) -> "Preprocessor":
        """No-op preprocessor (unit scaling) for synthetic batches without a fitted scaler."""
        k = len(config.future_offset)
        f = len(config.feature_cols)
        return cls(
            feature_cols=list(config.feature_cols),
            future_offset=[int(x) for x in config.future_offset],
            feature_mean=[0.0] * f,
            feature_std=[1.0] * f,
            price_target_std=[1.0] * k,
            change_target_std=1.0,
            signal_class_weights=[1.0, 1.0, 1.0],
            train_mean_ratio=[1.0] * k,
            feature_clip=0.0,
            fit_scope="identity",
        )

    # -- transforms ------------------------------------------------------
    def check_compatible(self, config: Any) -> None:
        if list(config.feature_cols) != list(self.feature_cols):
            raise ValueError(
                f"config.feature_cols {list(config.feature_cols)} != preprocessor feature_cols {self.feature_cols}"
            )
        if [int(k) for k in config.future_offset] != list(self.future_offset):
            raise ValueError(
                f"config.future_offset {list(config.future_offset)} != preprocessor future_offset {self.future_offset}"
            )

    def transform_features(self, feats: np.ndarray) -> np.ndarray:
        x = (np.asarray(feats, dtype=np.float64) - np.asarray(self.feature_mean)) / np.asarray(self.feature_std)
        if self.feature_clip and self.feature_clip > 0:
            x = np.clip(x, -self.feature_clip, self.feature_clip)
        return x.astype(np.float32)

    def normalize_price(self, log_returns: np.ndarray) -> np.ndarray:
        return np.asarray(log_returns, dtype=np.float64) / np.asarray(self.price_target_std)

    def denormalize_price(self, z):
        """Model price output (normalized log return) -> log return. Works on numpy or torch."""
        std = np.asarray(self.price_target_std, dtype=np.float64)
        if hasattr(z, "detach"):
            import torch

            return z * torch.as_tensor(std, dtype=z.dtype, device=z.device)
        return np.asarray(z, dtype=np.float64) * std

    def normalize_change(self, tb_log: np.ndarray) -> np.ndarray:
        return np.asarray(tb_log, dtype=np.float64) / self.change_target_std

    def denormalize_change(self, z):
        return z * self.change_target_std

    # -- serialization ---------------------------------------------------
    def to_dict(self) -> Dict[str, Any]:
        return {
            "version": self.version,
            "feature_cols": list(self.feature_cols),
            "future_offset": list(self.future_offset),
            "feature_mean": [float(v) for v in self.feature_mean],
            "feature_std": [float(v) for v in self.feature_std],
            "price_target_std": [float(v) for v in self.price_target_std],
            "change_target_std": float(self.change_target_std),
            "signal_class_weights": [float(v) for v in self.signal_class_weights],
            "train_mean_ratio": [float(v) for v in self.train_mean_ratio],
            "feature_clip": float(self.feature_clip),
            "fit_scope": self.fit_scope,
            "n_train_rows": int(self.n_train_rows),
            "n_train_samples": int(self.n_train_samples),
            "extra": dict(self.extra),
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Preprocessor":
        if int(d.get("version", -1)) != PREPROCESSOR_VERSION:
            raise ValueError(
                f"Unsupported preprocessor version {d.get('version')!r} (expected {PREPROCESSOR_VERSION})"
            )
        kwargs = {k: d[k] for k in (
            "feature_cols", "future_offset", "feature_mean", "feature_std", "price_target_std",
            "change_target_std", "signal_class_weights", "train_mean_ratio",
        )}
        for k in ("feature_clip", "fit_scope", "n_train_rows", "n_train_samples", "extra"):
            if k in d:
                kwargs[k] = d[k]
        return cls(**kwargs)


def most_volatile_window_start(close: np.ndarray, period: int) -> int:
    """Start index of the ``period``-return window with the largest log-return std (close only)."""
    close = np.asarray(close, dtype=np.float64)
    log_rets = np.log(close[1:] / close[:-1])
    best_std, best_start = -1.0, 0
    for start in range(len(log_rets) - period + 1):
        std = float(np.std(log_rets[start:start + period]))
        if std > best_std:
            best_std, best_start = std, start
    return best_start
