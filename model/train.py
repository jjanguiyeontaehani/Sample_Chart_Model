import contextlib
import dataclasses
import json
import logging
import math
import os
import time

import numpy as np
import torch
import torch.optim as optim
from torch.optim.lr_scheduler import LambdaLR, ReduceLROnPlateau
from torch.utils.data import ConcatDataset, Dataset
from torch.utils.tensorboard import SummaryWriter

from model import TransformerModel, precompute_freqs_cis, ModelConfig, load_config, model_context_kwargs
from evaluate import (  # noqa: F401  (resolve_preprocessor / build_signal_loss re-exported for callers)
    append_metrics_log,
    build_run_log_record,
    build_signal_loss,
    last_position_losses,
    resolve_preprocessor,
    compute_chronological_splits,
    evaluate_model,
    get_git_commit,
    save_checkpoint,
    select_signal_thresholds,
    serialize_config,
)
from preprocessing import (
    Preprocessor,
    SeriesData,
    build_symbol_vocab,
    dense_targets,
    dense_window_ends,
    most_volatile_window_start,
    prepare_series,
    price_log_returns,
    read_price_csv,
    sample_decision_bars,
    symbol_index,
    valid_sample_mask,
)

log = logging.getLogger(__name__)

TASKS = ("total", "price", "signal", "change")


def collate_fn_global(batch, config=None):
    """Stack dataset items ``(h, y_price, y_signal, y_change[, close_window])`` into a batch dict.

    Windows have a fixed length, so items are stacked (no padding, no attention mask). Kept for
    ad-hoc batching (tests); training uses ``DeviceWindowLoader``.
    """
    columns = list(zip(*batch))
    h, y_price, y_signal, y_change = (torch.stack(c) for c in columns[:4])
    out = {
        'input': [h],
        'labels': {'price': y_price, 'signal': y_signal.reshape(-1), 'change': y_change.reshape(-1)},
    }
    if len(columns) > 4:
        # raw close of each input window (not a model input): drift baseline + backtest
        out['close_window'] = torch.stack(columns[4])
    return out


class PreprocessedMultiScaleStockDataset(Dataset):
    """Windows over one symbol's split slice.

    Inputs are train-fitted, scaled stationary features (``Preprocessor.transform_features``);
    targets are normalized log returns per offset, the triple-barrier label and normalized
    ``log(tb_return)``. Samples whose barrier outcome is unknown (series tail) are skipped.
    Daily data is not supported (the model only consumes the hourly window).
    """

    def __init__(self, series: SeriesData, config, preprocessor: Preprocessor, symbol=None, bar_offset=None):
        preprocessor.check_compatible(config)
        self.config = config
        self.preprocessor = preprocessor
        self.window_size = config.window_size
        self.future_offset = list(config.future_offset)
        self.symbol = symbol or series.symbol
        # raw CSV row index of local row 0 (warm-up rows + split start [+ val clip start])
        self.bar_offset = int(series.warmup_dropped if bar_offset is None else bar_offset)
        self.series = series

        bars = sample_decision_bars(len(series), self.window_size, self.future_offset)
        bars = bars[valid_sample_mask(series, bars)]
        self.decision_bars = bars

        self.features = preprocessor.transform_features(series.features)  # (N, F) float32
        self.close = series.close.astype(np.float32)
        log_ret = price_log_returns(series.close, bars, self.future_offset)
        self.price_targets = preprocessor.normalize_price(log_ret).astype(np.float32)  # (S, K)
        self.signal_targets = series.labels[bars].astype(np.float32)  # (S,)
        self.change_targets = preprocessor.normalize_change(series.tb_log_return[bars]).astype(np.float32)
        # bar t+1 close / open per sample (backtest only; bars + 1 is inside the slice since max offset >= 1).
        # No raw open -> NaN, and the evaluation falls back to same-close execution.
        self.next_close = series.close[bars + 1].astype(np.float64)
        self.next_open = (series.open[bars + 1].astype(np.float64) if series.open is not None
                          else np.full(len(bars), np.nan))
        # model context: symbol vocab id (0 = UNK) and per-row calendar features
        self.symbol_id = symbol_index(getattr(config, "symbol_vocab", None), self.symbol)
        self.calendar = np.asarray(series.calendar, dtype=np.float32)  # (N, 3)
        self._dense = None

    def dense_arrays(self):
        """Per-row dense targets (normalized like the last-position targets, same train std)
        + masks, and the dense training window ends. Built once, lazily (train loader only)."""
        if self._dense is None:
            d = dense_targets(self.series, self.future_offset, getattr(self.config, "barrier_horizon", 0))
            self._dense = {
                "price": self.preprocessor.normalize_price(d["price"]).astype(np.float32),
                "price_mask": d["price_mask"],
                "signal": d["signal"].astype(np.float32),
                "signal_mask": d["signal_mask"],
                "change": self.preprocessor.normalize_change(d["change"]).astype(np.float32),
                "change_mask": d["change_mask"],
                "window_ends": dense_window_ends(len(self.series), self.window_size, self.future_offset),
            }
        return self._dense

    def get_sample_bar_indices(self, idx):
        """Return global raw-bar index arrays (input_window_indices, future_target_indices)."""
        t = int(self.decision_bars[idx])
        h_indices = np.arange(t - self.window_size + 1, t + 1)
        future_indices = np.arange(t + 1, t + 1 + max(self.future_offset))
        return h_indices + self.bar_offset, future_indices + self.bar_offset

    def __len__(self):
        return len(self.decision_bars)

    def __getitem__(self, idx):
        t = int(self.decision_bars[idx])
        lo = t - self.window_size + 1
        return (
            torch.from_numpy(self.features[lo:t + 1]),
            torch.from_numpy(self.price_targets[idx]),
            torch.tensor(self.signal_targets[idx], dtype=torch.float32),
            torch.tensor(self.change_targets[idx], dtype=torch.float32),
            torch.from_numpy(self.close[lo:t + 1]),
        )


class DeviceWindowLoader:
    """DataLoader replacement for the (small) window datasets.

    All per-symbol features / targets are concatenated and moved to ``device`` once; each
    batch gathers its windows by index on the device (no per-sample Python work, no
    host-to-device copy per batch). Sample order equals ``ConcatDataset`` order, so the
    per-symbol backtest segments of ``evaluate._extract_symbol_segments`` still apply.
    ``shuffle`` draws a new ``torch.randperm`` (global CPU RNG -> seedable) every epoch.

    Every batch also carries ``symbol`` (B,) vocab ids and ``calendar`` (B, W, 3).
    ``dense=True`` (train loader with ``config.dense_loss``): windows are
    ``dataset.dense_arrays()["window_ends"]`` (all windows whose last bar has at least the
    shortest target inside the slice) and each batch has ``dense`` targets + masks per token
    (patch-end bars when ``patch_len > 1``); ``labels`` then holds the last-token targets
    (masked entries are 0 there -- use ``dense`` masks).
    """

    def __init__(self, dataset, batch_size, shuffle=False, device="cpu", with_close=True, dense=False,
                 patch_len=1):
        self.dataset = dataset
        self.batch_size = int(batch_size)
        self.shuffle = bool(shuffle)
        self.device = torch.device(device)
        self.with_close = bool(with_close)
        self.dense = bool(dense)
        self.patch_len = int(patch_len)
        subs = dataset.datasets if isinstance(dataset, ConcatDataset) else [dataset]
        feats, closes, cals, starts, sym = [], [], [], [], []
        next_open, next_close = [], []
        prices, signals, changes = [], [], []
        dense_cols = {k: [] for k in ("price", "price_mask", "signal", "signal_mask", "change", "change_mask")}
        offset = 0
        window = None
        for ds in subs:
            window = ds.window_size
            feats.append(ds.features)
            closes.append(ds.close)
            cals.append(ds.calendar)
            if self.dense:
                d = ds.dense_arrays()
                ends = d["window_ends"]
                for k in dense_cols:
                    dense_cols[k].append(d[k])
            else:
                ends = ds.decision_bars
                next_open.append(getattr(ds, "next_open", np.full(len(ends), np.nan)))
                next_close.append(getattr(ds, "next_close", np.full(len(ends), np.nan)))
                prices.append(ds.price_targets)
                signals.append(ds.signal_targets)
                changes.append(ds.change_targets)
            starts.append(ends.astype(np.int64) - ds.window_size + 1 + offset)
            sym.append(np.full(len(ends), int(getattr(ds, "symbol_id", 0)), dtype=np.int64))
            offset += len(ds.features)
        dev = self.device
        self.features = torch.from_numpy(np.concatenate(feats).astype(np.float32)).to(dev)
        self.close = torch.from_numpy(np.concatenate(closes).astype(np.float32)).to(dev)
        self.calendar = torch.from_numpy(np.concatenate(cals).astype(np.float32)).to(dev)
        self.starts = torch.from_numpy(np.concatenate(starts)).to(dev)
        self.symbol = torch.from_numpy(np.concatenate(sym)).to(dev)
        if self.dense:
            self.dense_rows = {k: torch.from_numpy(np.concatenate(v)).to(dev) for k, v in dense_cols.items()}
        else:
            self.price = torch.from_numpy(np.concatenate(prices).astype(np.float32)).to(dev)
            self.signal = torch.from_numpy(np.concatenate(signals).astype(np.float32)).to(dev)
            self.change = torch.from_numpy(np.concatenate(changes).astype(np.float32)).to(dev)
            # float64 on the host: only gathered for evaluation batches (with_close)
            self.next_open = np.concatenate(next_open) if next_open else np.zeros(0)
            self.next_close = np.concatenate(next_close) if next_close else np.zeros(0)
        self.window_offsets = torch.arange(int(window), device=dev)
        # window positions (bar index) of the tokens: patch ends, last token = decision bar
        self.token_offsets = self.window_offsets[self.patch_len - 1::self.patch_len]
        self.n_samples = int(self.starts.shape[0])

    def __len__(self):
        return math.ceil(self.n_samples / self.batch_size) if self.n_samples else 0

    def __iter__(self):
        order = torch.randperm(self.n_samples).to(self.device) if self.shuffle else None
        for b in range(len(self)):
            lo, hi = b * self.batch_size, min((b + 1) * self.batch_size, self.n_samples)
            idx = order[lo:hi] if order is not None else slice(lo, hi)
            starts = self.starts[idx]
            win = starts[:, None] + self.window_offsets  # (B, W) row indices
            batch = {
                'input': [self.features[win]],  # (B, W, F)
                'symbol': self.symbol[idx],
                'calendar': self.calendar[win],
            }
            if self.dense:
                rows = starts[:, None] + self.token_offsets  # (B, T') token-end rows
                dense = {k: v[rows] for k, v in self.dense_rows.items()}
                batch['dense'] = dense
                batch['labels'] = {'price': dense['price'][:, -1], 'signal': dense['signal'][:, -1],
                                   'change': dense['change'][:, -1]}
            else:
                batch['labels'] = {'price': self.price[idx], 'signal': self.signal[idx], 'change': self.change[idx]}
            if self.with_close:
                batch['close_window'] = self.close[win]
                if not self.dense:
                    host_idx = np.arange(lo, hi) if order is None else order[lo:hi].cpu().numpy()
                    batch['next_open'] = torch.from_numpy(self.next_open[host_idx])
                    batch['next_close'] = torch.from_numpy(self.next_close[host_idx])
            yield batch


def _clip_most_volatile(series: SeriesData, period: int) -> SeriesData:
    """Keep the ``period``-bar window with the largest close log-return std (val/test clip)."""
    if period <= 0 or len(series) <= period + 1:
        return series
    start = most_volatile_window_start(series.close, period)
    log.info(f"  clipping to most volatile {period} bars starting at local row {start}")
    return series.slice(slice(start, start + period + 1))


def walk_forward_length(n_bars, fold, n_folds, split_ratios):
    """Rows kept for expanding walk-forward ``fold`` (0-based) of ``n_folds``.

    The last fold uses the whole series; each earlier fold drops one test-split length
    (``test_ratio * n_bars``) more from the end, so train grows and val/test move forward.
    """
    ratios = np.asarray(split_ratios, dtype=np.float64)
    test_frac = float(ratios[2] / ratios.sum())
    return int(round(n_bars * (1.0 - (n_folds - 1 - fold) * test_frac)))


def load_multiscale_stock_data(hourly_paths, daily_paths=None, config=None, preprocessed_dir='preprocessed_data',
                               preprocessor=None, fold=None, n_folds=1):
    """Build (train, valid, test) loaders (``DeviceWindowLoader``).

    Every CSV goes through ``preprocessing.prepare_series`` (shared with evaluate/predict),
    warm-up rows are dropped *before* splitting, then the split is computed on the
    remaining rows. The ``Preprocessor`` (feature scaler, target std, class weights) is fit
    on train-split rows only -- or taken as given (``preprocessor=``, e.g. from a checkpoint)
    without refitting. It is attached to every dataset (``ds.preprocessor``) and written to
    ``preprocessed_dir/preprocessor.json`` for inspection.

    ``fold`` / ``n_folds`` (chronological mode only): expanding walk-forward fold, see
    ``walk_forward_length``.
    """
    if config is None:
        config = ModelConfig()
    if daily_paths is not None and any(p is not None for p in daily_paths):
        log.warning("daily_paths are ignored (the model only consumes hourly windows).")

    def load_series(path, sym_name):
        return prepare_series(read_price_csv(path, config), config, symbol=sym_name)

    split_mode = getattr(config, 'split_mode', 'chronological')
    names = ('train', 'valid', 'test')
    split_series = {name: [] for name in names}  # list of SeriesData per split
    if fold is not None and n_folds > 1:
        if split_mode != 'chronological':
            raise ValueError("walk-forward folds need split_mode='chronological'")
        if getattr(config, 'split_date_cutoffs', None):
            raise ValueError("walk-forward folds are ratio based; unset split_date_cutoffs")

    if split_mode == 'chronological':
        for sym_idx, h_path in enumerate(hourly_paths):
            sym_name = os.path.splitext(os.path.basename(h_path))[0] if h_path is not None else f"symbol_{sym_idx}"
            log.info(f"Preprocessing {sym_name} (chronological split)...")
            series = load_series(h_path, sym_name)
            if fold is not None and n_folds > 1:
                n_keep = walk_forward_length(len(series), fold, n_folds, config.split_ratios)
                series = series.slice(slice(0, n_keep))
            spec = compute_chronological_splits(
                n_bars=len(series),
                window_size=config.window_size,
                future_offset=config.future_offset,
                barrier_horizon=getattr(config, 'barrier_horizon', 15),
                embargo_bars=getattr(config, 'embargo_bars', 0),
                split_ratios=getattr(config, 'split_ratios', (0.7, 0.15, 0.15)),
                timestamps=series.timestamps,
                date_cutoffs=getattr(config, 'split_date_cutoffs', None),
            )
            for name, slc in zip(names, (spec.train_slice, spec.val_slice, spec.test_slice)):
                part = series.slice(slc)
                if name != 'train':
                    part = _clip_most_volatile(part, config.val_clip_range)
                split_series[name].append(part)

    elif split_mode == 'cross_symbol':
        if len(hourly_paths) != 3:
            raise ValueError(
                f"cross_symbol split_mode expects 3 hourly_paths [train, valid, test], got {len(hourly_paths)}"
            )
        for name, h_path in zip(names, hourly_paths):
            sym_name = os.path.splitext(os.path.basename(h_path))[0] if h_path is not None else name
            log.info(f"Preprocessing {name} data (cross-symbol generalization mode: {sym_name})...")
            part = load_series(h_path, sym_name)
            if name != 'train':
                part = _clip_most_volatile(part, config.val_clip_range)
            split_series[name].append(part)
    else:
        raise ValueError(f"Unsupported split_mode: {split_mode!r}")

    if getattr(config, 'symbol_vocab', None) is None:
        # symbol vocab from the train split only (val/test-only symbols -> UNK); kept in the
        # config, hence in the checkpoint. A given vocab (e.g. from a checkpoint) is reused.
        config.symbol_vocab = build_symbol_vocab([s.symbol for s in split_series['train']])

    if preprocessor is None:
        # Fit ONLY on train-split rows (one global scaler across symbols; see README).
        preprocessor = Preprocessor.fit(split_series['train'], config)
    else:
        preprocessor.check_compatible(config)

    if preprocessed_dir:
        os.makedirs(preprocessed_dir, exist_ok=True)
        with open(os.path.join(preprocessed_dir, 'preprocessor.json'), 'w', encoding='utf-8') as f:
            json.dump(preprocessor.to_dict(), f, indent=2)

    loaders = []
    for name in names:
        ds_list = [PreprocessedMultiScaleStockDataset(s, config, preprocessor) for s in split_series[name]]
        combined = ds_list[0] if len(ds_list) == 1 else ConcatDataset(ds_list)
        loaders.append(DeviceWindowLoader(
            combined,
            batch_size=config.batch_size,
            # windows are independent samples -> shuffle train only; val/test stay in time
            # order (the per-symbol backtest relies on it)
            shuffle=(name == 'train'),
            device=config.device,
            with_close=(name != 'train'),  # raw closes are only needed for evaluation
            # dense (every-position) targets for the training loss only; val/test keep the
            # last-position samples so the val objective and all metrics keep their meaning
            dense=(name == 'train' and bool(getattr(config, 'dense_loss', False))),
            patch_len=int(getattr(config, 'patch_len', 1)),
        ))

    train_dl, valid_dl, test_dl = loaders
    return train_dl, valid_dl, test_dl


# ---------------------------------------------------------------------------
# Optimizer / schedule / precision
# ---------------------------------------------------------------------------


def build_param_groups(model, weight_decay):
    """AdamW groups: weight decay on matrices / conv kernels only; none on biases and norm
    weights (every parameter with ``ndim < 2``) or embedding tables."""
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim < 2 or "embedding" in name.lower() or name.endswith(".bias"):
            no_decay.append(p)
        else:
            decay.append(p)
    return [
        {"params": decay, "weight_decay": float(weight_decay)},
        {"params": no_decay, "weight_decay": 0.0},
    ]


def lr_multiplier(step, total_steps, warmup_steps, min_ratio):
    """Linear warmup to 1 over ``warmup_steps`` (step 0 -> 1/warmup), then cosine to
    ``min_ratio`` at ``total_steps``; constant ``min_ratio`` afterwards."""
    if warmup_steps > 0 and step < warmup_steps:
        return (step + 1) / warmup_steps
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    progress = min(max(progress, 0.0), 1.0)
    return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))


def resolve_grad_accum(value, n_batches):
    """Batches per optimizer step: ``1`` (default, per-batch updates), an int ``K``, or ``"epoch"``
    (accumulate the whole epoch, one update per epoch). Clamped to ``[1, n_batches]``."""
    if isinstance(value, str):
        if value.strip().lower() == "epoch":
            return max(1, int(n_batches))
        value = int(value)
    return max(1, min(int(value), max(1, int(n_batches))))


def optimizer_steps_per_epoch(n_batches, accum):
    """Optimizer steps per epoch for ``n_batches`` batches and ``accum`` batches per step (last group may be short)."""
    return max(1, -(-int(n_batches) // int(accum)))


def build_scheduler(optimizer, config, steps_per_epoch):
    """``steps_per_epoch`` = optimizer steps (not batches) per epoch, so warmup/cosine count updates.
    Returns ``(scheduler, kind)``; kind "step" = call every optimizer step, "epoch" =
    ``step(val_objective)`` once per epoch, None = constant LR."""
    mode = getattr(config, "lr_schedule", "cosine")
    if mode == "constant":
        return None, None
    if mode == "plateau":
        return ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5,
                                 min_lr=config.min_learning_rate), "epoch"
    total = max(1, int(config.epoch) * int(steps_per_epoch))
    warmup = int(round(float(config.warmup_ratio) * total))
    min_ratio = min(1.0, float(config.min_learning_rate) / float(config.learning_rate))
    return LambdaLR(optimizer, lambda s: lr_multiplier(s, total, warmup, min_ratio)), "step"


def autocast_context(config):
    """bf16 autocast on CUDA for ``amp="auto"`` (if supported) or ``amp="bf16"``; else no-op."""
    amp = getattr(config, "amp", "off")
    device_type = torch.device(config.device).type
    use = amp == "bf16" or (
        amp == "auto" and device_type == "cuda" and torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    )
    if not use:
        return contextlib.nullcontext()
    return torch.autocast(device_type=device_type, dtype=torch.bfloat16)


def dense_position_weights(n_tokens, config, device):
    """(T',) loss weight per token: 0 before ``min_context`` (bar index of the token end),
    uniform or linear (~ bar index + 1) after; the last token always counts."""
    patch = int(getattr(config, "patch_len", 1))
    bar_idx = torch.arange(n_tokens, device=device, dtype=torch.float32) * patch + (patch - 1)
    keep = bar_idx >= float(getattr(config, "min_context", 0))
    keep[-1] = True
    w = keep.float()
    if getattr(config, "dense_weighting", "uniform") == "linear":
        w = w * (bar_idx + 1.0) / float(config.window_size)
    return w


def _masked_mean(values, weights):
    return (values * weights).sum() / weights.sum().clamp_min(1e-12)


def compute_losses(model, batch, freqs_cis, config, signal_loss_fn):
    """Return the 4 task losses ``(total, price, signal, change)`` (fp32) and the batch size.

    Attention is causal (model default). Batches with ``dense`` targets (train loader with
    ``config.dense_loss``) are scored at every token: masked (and position-weighted) mean over
    valid (sample, position[, offset]) entries. Other batches use the last position only.
    """
    dev = config.device
    x = batch['input'][0].to(dev, dtype=torch.float32, non_blocking=True)
    ctx = model_context_kwargs(model, batch, dev)
    dense = batch.get('dense')
    w = config.loss_weights
    if dense is not None:
        with autocast_context(config):
            out_prices, out_signal, out_change = model([x], freqs_cis=freqs_cis, all_positions=True, **ctx)
        pos_w = dense_position_weights(out_prices.shape[1], config, out_prices.device)  # (T',)
        pm = dense['price_mask'].to(dev).float() * pos_w[None, :, None]
        price_loss = _masked_mean((out_prices.float() - dense['price'].to(dev)) ** 2, pm)
        sm = dense['signal_mask'].to(dev).float() * pos_w[None, :]
        sig_t = (dense['signal'].to(dev) + 1).long().reshape(-1)
        signal_loss = signal_loss_fn(out_signal.float().reshape(-1, 3), sig_t, sample_weight=sm.reshape(-1))
        cm = dense['change_mask'].to(dev).float() * pos_w[None, :]
        change_loss = _masked_mean((out_change.float() - dense['change'].to(dev)) ** 2, cm)
        total = w[0] * price_loss + w[1] * signal_loss + w[2] * change_loss
        return torch.stack([total, price_loss, signal_loss, change_loss]), int(x.shape[0])

    labels = batch['labels']
    y_price = labels['price'].to(dev, dtype=torch.float32, non_blocking=True)
    y_signal = labels['signal'].to(dev, dtype=torch.float32, non_blocking=True).reshape(-1)
    y_change = labels['change'].to(dev, dtype=torch.float32, non_blocking=True).reshape(-1)
    with autocast_context(config):
        out_prices, out_signal, out_change = model([x], freqs_cis=freqs_cis, **ctx)
    losses = last_position_losses(out_prices, out_signal, out_change, y_price, y_signal, y_change, w, signal_loss_fn)
    return losses, int(y_price.shape[0])


def evaluate_objective(model, dataloader, freqs_cis, config, signal_loss_fn):
    """Sample-weighted mean of the training objective on ``dataloader`` -> dict of floats.

    This (``["total"]``) is the metric used for best-checkpoint selection, early stopping and
    the plateau scheduler. One host sync per call.
    """
    was_training = model.training
    model.eval()
    sums = torch.zeros(4, device=config.device)
    n = 0
    with torch.no_grad():
        for batch in dataloader:
            losses, bsz = compute_losses(model, batch, freqs_cis, config, signal_loss_fn)
            sums += losses * bsz
            n += bsz
    if was_training:
        model.train()
    if n == 0:
        raise ValueError("validation loader yielded 0 samples")
    return dict(zip(TASKS, (sums / n).tolist()))


def train_model(model, train_dataloader, validation_dataloader, test_dataloader, config, writer=None,
                preprocessor=None, run_meta=None):
    """Train (optimizer step every ``config.grad_accum`` batches: 1 = per batch, K, or "epoch" = one
    accumulated full-epoch step), keep the best val-objective weights, stop early.

    Per epoch only the training objective is computed on val (``evaluate_objective``); the
    full evaluation report is printed once at the end, for the best weights: val (after
    choosing signal thresholds on it, ``config.signal_threshold_mode``) and test, each once.

    Returns ``(model, train_loss_history, val_loss_history, history, elapsed, info)`` with
    ``history = {"train": [...], "val": [...], "lr": [...]}`` (per-task losses per epoch) and
    ``info`` holding ``best_epoch``, ``epochs_run``, ``stopped_early``, ``val_eval``,
    ``test_eval``, ``signal_threshold_selection``. ``model`` ends with the best weights.
    ``preprocessor`` defaults to the one attached to ``train_dataloader.dataset``; plain
    lists of batches (tests) fall back to ``Preprocessor.identity``.
    """
    if preprocessor is None:
        preprocessor = resolve_preprocessor(train_dataloader) or Preprocessor.identity(config)
    start_time = time.time()

    optimizer = optim.AdamW(build_param_groups(model, getattr(config, "weight_decay", 0.0)),
                            lr=config.learning_rate, betas=(0.9, 0.98), eps=1e-9)
    n_batches = len(train_dataloader)
    accum = resolve_grad_accum(getattr(config, "grad_accum", 1), n_batches)
    steps_per_epoch = optimizer_steps_per_epoch(n_batches, accum)
    scheduler, sched_kind = build_scheduler(optimizer, config, steps_per_epoch)
    freqs_cis = precompute_freqs_cis(config.window_size, config.dim_head, device=config.device)
    signal_loss_fn = build_signal_loss(config, preprocessor)
    clip = float(getattr(config, "grad_clip_norm", 1.0) or 0.0)
    patience = int(getattr(config, "early_stopping_patience", 0) or 0)
    min_delta = float(getattr(config, "early_stopping_min_delta", 0.0))

    train_hist, val_hist = [], []
    history = {"train": [], "val": [], "lr": []}
    best_val, best_epoch, best_state = math.inf, 0, None
    stopped_early = False
    epochs_run = 0
    n_steps, best_steps = 0, 0

    model.train()
    for epoch in range(config.epoch):
        epoch_start = time.time()
        sums = torch.zeros(4, device=config.device)  # detached per-task loss sums (no per-step sync)
        n_seen = 0
        for bi, batch in enumerate(train_dataloader):
            losses, bsz = compute_losses(model, batch, freqs_cis, config, signal_loss_fn)
            # grad_accum K: each batch's mean loss / (batches in its group) -> the group's mean gradient
            # (exactly the full-group gradient for equal-size batches). K=1: one update per batch.
            gsize = min(accum, n_batches - (bi // accum) * accum)
            (losses[0] if gsize == 1 else losses[0] / gsize).backward()
            sums += losses.detach() * bsz
            n_seen += bsz
            if (bi + 1) % accum and bi + 1 != n_batches:
                continue
            if clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=clip)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            n_steps += 1
            if sched_kind == "step":
                scheduler.step()
        epochs_run = epoch + 1
        train_losses = dict(zip(TASKS, (sums / max(n_seen, 1)).tolist()))
        val_losses = evaluate_objective(model, validation_dataloader, freqs_cis, config, signal_loss_fn)
        val_obj = val_losses["total"]
        if sched_kind == "epoch":
            scheduler.step(val_obj)

        train_hist.append(train_losses["total"])
        val_hist.append(val_obj)
        history["train"].append(train_losses)
        history["val"].append(val_losses)
        history["lr"].append(optimizer.param_groups[0]["lr"])

        improved = val_obj < best_val - min_delta
        if improved:
            best_val, best_epoch, best_steps = val_obj, epochs_run, n_steps
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

        log.info(
            f"Epoch {epochs_run}/{config.epoch} ({time.time() - epoch_start:.2f}s) lr={history['lr'][-1]:.2e} "
            + "train " + " ".join(f"{k}={v:.4f}" for k, v in train_losses.items())
            + " | val " + " ".join(f"{k}={v:.4f}" for k, v in val_losses.items())
            + (" *" if improved else "")
        )
        if writer:
            for k in TASKS:
                writer.add_scalar(f'Loss/train_{k}', train_losses[k], epochs_run)
                writer.add_scalar(f'Loss/validation_{k}', val_losses[k], epochs_run)
            writer.add_scalar('Learning Rate', history["lr"][-1], epochs_run)

        if patience > 0 and epochs_run - best_epoch >= patience:
            stopped_early = True
            log.info(f"Early stopping at epoch {epochs_run}: best val objective {best_val:.6f} at epoch {best_epoch}")
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    elapsed = time.time() - start_time
    log.info(f"Training completed in {elapsed:.2f} seconds; using best epoch {best_epoch} (val objective {best_val:.6f})")

    # drift baseline: mean close[t+k]/close[t] over train samples (computed at fit time)
    train_mean_returns = (
        np.asarray(preprocessor.train_mean_ratio, dtype=np.float64)
        if preprocessor.fit_scope != "identity"
        else None
    )
    eval_kw = dict(config=config, freqs_cis=freqs_cis, train_mean_returns=train_mean_returns,
                   preprocessor=preprocessor)

    # Signal -> position thresholds chosen on val only, then applied to val/test/predict.
    threshold_mode = getattr(config, "signal_threshold_mode", "none")
    selection = None
    if threshold_mode != "none":
        val_argmax = evaluate_model(model, validation_dataloader, split_name="val", print_report=False,
                                    signal_thresholds=None, **eval_kw)
        selection = select_signal_thresholds(
            val_argmax, mode=threshold_mode, transaction_cost=float(config.transaction_cost),
            n_blocks=int(getattr(config, "signal_threshold_blocks", 1)),
            execution=val_argmax["backtest"]["execution"], hold=getattr(config, "backtest_hold", "signal"),
            horizon=getattr(config, "barrier_horizon", None))
        config.signal_thresholds = selection["thresholds"]
        log.info(f"Signal thresholds [sell, buy] chosen on val ({threshold_mode}): {selection['thresholds']} "
              f"(score {selection['score']:.4f} vs argmax {selection['argmax_score']:.4f})")
    val_eval = evaluate_model(model, validation_dataloader, split_name="val", print_report=True, **eval_kw)
    test_eval = evaluate_model(model, test_dataloader, split_name="test", print_report=True, **eval_kw)

    if writer:
        step = best_epoch
        writer.add_scalar('Loss/test', test_eval["loss"]["total"], step)
        legacy = test_eval["_legacy_arrays"]
        # one tag per offset (the step is the evaluated epoch, not the offset index)
        for name, arr in (("Accuracy/test_offset", legacy["accuracies_pct"]),
                          ("Accuracy/test_ud_offset", legacy["ud_accuracies_pct"]),
                          ("Error Ratio/test_offset", legacy["error_ratios_pct"]),
                          ("Error Trend/test_offset", legacy["error_trends_pct"])):
            for k, v in zip(config.future_offset, arr):
                writer.add_scalar(f'{name}_{k}', float(v), step)
        writer.add_scalar('Earning Rate/test', test_eval["backtest"]["strategy_return"], step)
        writer.add_scalar('Backtest/test_buy_and_hold', test_eval["backtest"]["buy_and_hold_return"], step)
        writer.add_scalar('F1 Score/test', test_eval["classification"]["all_classes"]["macro_f1"], step)
        writer.add_scalar('F1 Score/test_non_hold', test_eval["classification"]["non_hold_only"]["macro_f1"], step)
        for k, m in test_eval["per_offset"].items():
            if m["skill_score"] is not None:
                writer.add_scalar(f'Skill Score/test_offset_{k}', m["skill_score"], step)

    info = {
        "best_epoch": best_epoch,
        "best_val_objective": best_val,
        "epochs_run": epochs_run,
        "stopped_early": stopped_early,
        "optimizer_steps": n_steps,
        "best_optimizer_steps": best_steps,
        "steps_per_epoch": steps_per_epoch,
        "signal_threshold_selection": selection,
        "val_eval": val_eval,
        "test_eval": test_eval,
    }
    log_path = getattr(config, "metrics_log_path", None)
    if log_path:
        run_meta_full = {
            **(run_meta or {}),
            "elapsed_seconds": elapsed,
            "best_epoch": best_epoch,
            "epochs_run": epochs_run,
            "stopped_early": stopped_early,
            "optimizer_steps": n_steps,
            "best_val_objective": best_val,
            "final_train_losses": history["train"][-1] if history["train"] else None,
            "signal_threshold_selection": selection,
        }
        for split_name, res in (("val", val_eval), ("test", test_eval)):
            append_metrics_log(build_run_log_record(res, config, split_name=split_name, metadata=run_meta_full),
                               log_path=log_path)

    ckpt_path = getattr(config, "checkpoint_path", None)
    if ckpt_path:
        save_checkpoint(model, config, ckpt_path, preprocessor=preprocessor,
                        extra={"train_loss_history": train_hist, "val_loss_history": val_hist,
                               "best_epoch": best_epoch, "epochs_run": epochs_run})
        log.info(f"Best checkpoint (epoch {best_epoch}) saved to {ckpt_path}")

    return model, train_hist, val_hist, history, elapsed, info


def set_seed(seed):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ---------------------------------------------------------------------------
# Repeated runs (seeds x walk-forward folds) and their mean/std summary
# ---------------------------------------------------------------------------

AGGREGATE_METRICS = {
    "loss.total": ("loss", "total"),
    "loss.price": ("loss", "price"),
    "loss.signal": ("loss", "signal"),
    "loss.change": ("loss", "change"),
    "aggregate.skill_score": ("aggregate", "skill_score"),
    "aggregate.skill_score_vs_drift": ("aggregate", "skill_score_vs_drift"),
    "aggregate.directional_accuracy": ("aggregate", "directional_accuracy"),
    "classification.accuracy": ("classification", "all_classes", "accuracy"),
    "classification.macro_f1": ("classification", "all_classes", "macro_f1"),
    "classification.non_hold_macro_f1": ("classification", "non_hold_only", "macro_f1"),
    "backtest.strategy_return": ("backtest", "strategy_return"),
    "backtest.buy_and_hold_return": ("backtest", "buy_and_hold_return"),
    "backtest.excess_return_vs_buy_and_hold": ("backtest", "excess_return_vs_buy_and_hold"),
    "backtest.num_trades": ("backtest", "num_trades"),
}


def aggregate_run_metrics(eval_results):
    """``{metric: {"mean", "std", "n", "values"}}`` over runs (std = sample std, 0 for n=1)."""
    out = {}
    for name, path in AGGREGATE_METRICS.items():
        vals = []
        for res in eval_results:
            v = res
            for key in path:
                v = v.get(key) if isinstance(v, dict) else None
            if v is not None and np.isfinite(float(v)):
                vals.append(float(v))
        if vals:
            arr = np.asarray(vals)
            out[name] = {"mean": float(arr.mean()), "std": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
                         "n": len(vals), "values": vals}
    return out


def _run_suffix_path(path, seed, fold):
    root, ext = os.path.splitext(path)
    return f"{root}_seed{seed}" + (f"_fold{fold}" if fold is not None else "") + ext


def run_experiments(config, data_paths, log_dir=None, performance_file=None, preprocessed_dir='preprocessed_data'):
    """Train ``num_seeds`` x ``walk_forward_folds`` runs; return ``(runs, aggregates)``.

    Each run gets a config copy with its own seed (and suffixed checkpoint path when there is
    more than one run) and logs its own val/test records. With more than one run, one extra
    ``record_type="aggregate"`` record per split (mean/std per metric) is appended to
    ``metrics_log_path``.
    """
    seeds = [int(config.seed) + i for i in range(int(config.num_seeds))]
    n_folds = int(config.walk_forward_folds)
    folds = list(range(n_folds)) if n_folds > 1 else [None]
    multi = len(seeds) * len(folds) > 1
    runs = []
    for fold in folds:
        loaders = load_multiscale_stock_data(hourly_paths=data_paths, config=config,
                                             preprocessed_dir=preprocessed_dir, fold=fold, n_folds=n_folds)
        for seed in seeds:
            cfg = dataclasses.replace(config, seed=seed)
            if multi and cfg.checkpoint_path:
                cfg.checkpoint_path = _run_suffix_path(cfg.checkpoint_path, seed, fold)
            if seed:
                set_seed(seed)
            tag = f"seed {seed}" + (f", fold {fold + 1}/{n_folds}" if fold is not None else "")
            log.info(f"=== Run: {tag} ===")
            model = TransformerModel(cfg).to(cfg.device)
            writer = None
            if log_dir:
                sub = f"seed_{seed}" + (f"_fold_{fold}" if fold is not None else "") if multi else ""
                writer = SummaryWriter(log_dir=os.path.join(log_dir, sub) if sub else log_dir)
            try:
                _, train_hist, val_hist, history, elapsed, info = train_model(
                    model, *loaders, cfg, writer, run_meta={"fold": fold, "n_folds": n_folds})
            finally:
                if writer:
                    writer.close()
            runs.append({"seed": seed, "fold": fold, "config": cfg, "info": info})
            if performance_file:
                os.makedirs(os.path.dirname(performance_file) or ".", exist_ok=True)
                with open(performance_file, "a", encoding="utf-8") as f:
                    f.write(f"run: {tag}\nmodel config: {cfg}\n")
                    f.write(f"train loss history: {train_hist}\n")
                    f.write(f"validation loss history: {val_hist}\n")
                    f.write(f"best epoch: {info['best_epoch']} / epochs run: {info['epochs_run']}\n")
                    f.write(f"training time: {elapsed:.2f} seconds\n")

    aggregates = {}
    if multi:
        for split in ("val", "test"):
            aggregates[split] = aggregate_run_metrics([r["info"][f"{split}_eval"] for r in runs])
            log.info(f"=== {split} mean +- std over {len(runs)} runs ===")
            for name, m in aggregates[split].items():
                log.info(f"  {name}: {m['mean']:.6f} +- {m['std']:.6f}")
        log_path = getattr(config, "metrics_log_path", None)
        if log_path:
            import datetime
            for split, metrics in aggregates.items():
                append_metrics_log({
                    "record_type": "aggregate",
                    "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                    "git_commit": get_git_commit(),
                    "split_name": split,
                    "split_mode": config.split_mode,
                    "n_runs": len(runs),
                    "runs": [{"seed": r["seed"], "fold": r["fold"],
                              "best_epoch": r["info"]["best_epoch"]} for r in runs],
                    "metrics": metrics,
                    "config": serialize_config(config),
                }, log_path=log_path)
    return runs, aggregates


def parse_args(argv=None):
    import argparse
    parser = argparse.ArgumentParser(
        description="Train the chart Transformer. Defaults: ModelConfig; overrides: --config file, then flags.")
    parser.add_argument("--data", nargs="+", required=True,
                        help="hourly CSV path(s). chronological mode: each file is split by time; "
                             "cross_symbol mode: exactly 3 files [train, valid, test]")
    parser.add_argument("--config", default=None, help="config file (.toml/.json), e.g. configs/default.toml")
    parser.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE",
                        help="override any ModelConfig field (VALUE parsed as JSON, else string); repeatable")
    parser.add_argument("--epoch", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--checkpoint-path", default=None)
    parser.add_argument("--log-dir", default=None, help="TensorBoard dir (default logs/seed_<seed>/window_<W>/)")
    parser.add_argument("--performance-file", default="runs/performance.txt")
    return parser.parse_args(argv)


def config_from_args(args):
    """Priority: ModelConfig defaults < --config file < --set < dedicated flags."""
    overrides = {}
    for item in args.overrides:
        key, sep, raw = item.partition("=")
        if not sep:
            raise ValueError(f"--set expects KEY=VALUE, got {item!r}")
        try:
            overrides[key.strip()] = json.loads(raw)
        except json.JSONDecodeError:
            overrides[key.strip()] = raw
    for key in ("epoch", "device", "seed", "checkpoint_path"):
        if getattr(args, key) is not None:
            overrides[key] = getattr(args, key)
    return load_config(args.config, overrides)


def main(argv=None):
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    config = config_from_args(args)
    print(f"Config: {config}")
    if config.checkpoint_path is None:
        config.checkpoint_path = f"checkpoints/seed_{config.seed}_window_{config.window_size}.pt"
    log_dir = args.log_dir or f"logs/seed_{config.seed}/window_{config.window_size}/"
    return run_experiments(config, args.data, log_dir=log_dir, performance_file=args.performance_file)


if __name__ == "__main__":
    main()
