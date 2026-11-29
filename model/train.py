import os
import json
import time
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import ConcatDataset, Dataset, DataLoader
from functools import partial
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.nn.utils.rnn import pad_sequence
from torch.utils.tensorboard import SummaryWriter


from model import TransformerModel, precompute_freqs_cis, create_attention_mask, ModelConfig, FocalLoss, load_config
from evaluate import (
    append_metrics_log,
    build_run_log_record,
    compute_chronological_splits,
    compute_cumulative_return_with_position,
    evaluate_model,
    save_checkpoint,
)
from preprocessing import (
    Preprocessor,
    SeriesData,
    most_volatile_window_start,
    prepare_series,
    price_log_returns,
    read_price_csv,
    sample_decision_bars,
    valid_sample_mask,
)
def collate_fn_global(batch, config):
    """Stack dataset items. Items are (h, d, y_price, y_signal, y_change[, close_window])."""
    columns = list(zip(*batch))
    h, d, y_price, y_signal, y_change = columns[:5]

    h = pad_sequence(h, batch_first=True, padding_value=float(config.pad_token_id))
    d = pad_sequence(d, batch_first=True, padding_value=float(config.pad_token_id))
    y_price = torch.stack(y_price)
    y_signal = torch.stack(y_signal)
    y_change = torch.stack(y_change)

    input_tensors = [h, d]

    attention_mask = create_attention_mask(h, float(config.pad_token_id))

    out = {
        'input': input_tensors,
        'labels': {
            'price': y_price,
            'signal': y_signal,
            'change': y_change
        },
        'attention_mask': attention_mask
    }
    if len(columns) > 5:
        # raw close of each input window (not a model input): drift baseline + backtest
        out['close_window'] = torch.stack(columns[5])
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
        h = torch.from_numpy(self.features[lo:t + 1])
        d = torch.empty((0, self.features.shape[1]), dtype=torch.float32)
        return (
            h,
            d,
            torch.from_numpy(self.price_targets[idx]),
            torch.tensor([self.signal_targets[idx]], dtype=torch.float32),
            torch.tensor([self.change_targets[idx]], dtype=torch.float32),
            torch.from_numpy(self.close[lo:t + 1]),
        )


def _clip_most_volatile(series: SeriesData, period: int) -> SeriesData:
    """Keep the ``period``-bar window with the largest close log-return std (val/test clip)."""
    if period <= 0 or len(series) <= period + 1:
        return series
    start = most_volatile_window_start(series.close, period)
    print(f"  clipping to most volatile {period} bars starting at local row {start}")
    return series.slice(slice(start, start + period + 1))


def resolve_preprocessor(dataloader):
    """Find the Preprocessor attached to a DataLoader's dataset (None if absent)."""
    ds = getattr(dataloader, "dataset", None)
    if isinstance(ds, ConcatDataset):
        ds = ds.datasets[0] if ds.datasets else None
    return getattr(ds, "preprocessor", None)


def load_multiscale_stock_data(hourly_paths, daily_paths=None, config=None, preprocessed_dir='preprocessed_data',
                               preprocessor=None):
    """Build (train, valid, test) DataLoaders.

    Every CSV goes through ``preprocessing.prepare_series`` (shared with evaluate/predict),
    warm-up rows are dropped *before* splitting, then the split is computed on the
    remaining rows. The ``Preprocessor`` (feature scaler, target std, class weights) is fit
    on train-split rows only -- or taken as given (``preprocessor=``, e.g. from a checkpoint)
    without refitting. It is attached to every dataset (``ds.preprocessor``) and written to
    ``preprocessed_dir/preprocessor.json`` for inspection.
    """
    if config is None:
        config = ModelConfig()
    if daily_paths is not None and any(p is not None for p in daily_paths):
        print("WARNING: daily_paths are ignored (the model only consumes hourly windows).")

    def load_series(path, sym_name):
        return prepare_series(read_price_csv(path, config), config, symbol=sym_name)

    split_mode = getattr(config, 'split_mode', 'chronological')
    names = ('train', 'valid', 'test')
    split_series = {name: [] for name in names}  # list of SeriesData per split

    if split_mode == 'chronological':
        for sym_idx, h_path in enumerate(hourly_paths):
            sym_name = os.path.splitext(os.path.basename(h_path))[0] if h_path is not None else f"symbol_{sym_idx}"
            print(f"Preprocessing {sym_name} (chronological split)...")
            series = load_series(h_path, sym_name)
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
            print(f"Preprocessing {name} data (cross-symbol generalization mode: {sym_name})...")
            part = load_series(h_path, sym_name)
            if name != 'train':
                part = _clip_most_volatile(part, config.val_clip_range)
            split_series[name].append(part)
    else:
        raise ValueError(f"Unsupported split_mode: {split_mode!r}")

    if preprocessor is None:
        # Fit ONLY on train-split rows (one global scaler across symbols; see README).
        preprocessor = Preprocessor.fit(split_series['train'], config)
    else:
        preprocessor.check_compatible(config)

    if preprocessed_dir:
        os.makedirs(preprocessed_dir, exist_ok=True)
        with open(os.path.join(preprocessed_dir, 'preprocessor.json'), 'w', encoding='utf-8') as f:
            json.dump(preprocessor.to_dict(), f, indent=2)

    collator = partial(collate_fn_global, config=config)
    pin_mem = config.device != 'cpu'
    dataloaders = []
    for name in names:
        ds_list = [PreprocessedMultiScaleStockDataset(s, config, preprocessor) for s in split_series[name]]
        combined = ds_list[0] if len(ds_list) == 1 else ConcatDataset(ds_list)
        dataloaders.append(DataLoader(
            combined,
            batch_size=config.batch_size,
            # windows are independent samples -> shuffle train only; val/test stay in time
            # order (the per-symbol backtest relies on it)
            shuffle=(name == 'train'),
            collate_fn=collator,
            pin_memory=pin_mem,
        ))

    train_dl, valid_dl, test_dl = dataloaders
    return train_dl, valid_dl, test_dl

def train_model(model, train_dataloader, validation_dataloader, test_dataloader, config, writer=None,
                preprocessor=None):
    """Train with per-batch optimizer steps; evaluate val/test; optionally save a checkpoint.

    ``preprocessor`` defaults to the one attached to ``train_dataloader.dataset``; plain
    lists of batches (tests) fall back to ``Preprocessor.identity``.
    """
    if preprocessor is None:
        preprocessor = resolve_preprocessor(train_dataloader) or Preprocessor.identity(config)
    startTime = time.time()
    avg_loss = 0.0
    trainLossHistory = []
    validationLossHistory = []
    validationAccuracyHistory = []
    validationAccuracyHistory_ud = []
    
    optimizer = optim.AdamW(model.parameters(), lr=config.learning_rate, betas=(0.9, 0.98), eps=1e-9)
    scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.7, patience=15, min_lr= config.min_learning_rate)
    freqs_cis = precompute_freqs_cis(config.window_size, config.dim_head, device=config.device)

    # class weights were fit on the train split only (Preprocessor.fit)
    signal_loss_fn = FocalLoss(
        alpha=torch.tensor(preprocessor.signal_class_weights, dtype=torch.float32, device=config.device),
        gamma=getattr(config, 'focal_gamma', 2.0),
    )

    for epoch in range(config.epoch):
        epochStartTime = time.time()
        epoch_loss = 0.0
        batch_count = 0

        for i, batch in enumerate(train_dataloader):
            input = [x.to(config.device, dtype=torch.float32) for x in batch['input']]
            labels = batch['labels']
            labels['price'] = labels['price'].to(config.device, dtype=torch.float32)
            labels['signal'] = labels['signal'].to(config.device, dtype=torch.float32)
            labels['change'] = labels['change'].to(config.device, dtype=torch.float32)
            attention_mask = batch['attention_mask'].to(config.device, dtype=torch.bool)

            # attention_mask is intentionally NOT passed (same as validate_model): every window
            # is a fixed-length slice of past bars (no padding) and targets lie strictly after
            # the window, so bidirectional attention inside the window leaks no future data.
            # If you enable it, pass it in validate_model too to keep train/eval consistent.
            out_prices, out_signal, out_change = model(input, freqs_cis=freqs_cis)
            # All regression targets are normalized log returns (train-split std per offset),
            # so MSE weighs every horizon and the change head on a comparable scale.
            price_loss = F.mse_loss(
                out_prices.view(-1),
                labels['price'].view(-1),
                reduction='mean'
            )

            mapped_signals = labels['signal'] + 1
            signal_loss = signal_loss_fn(out_signal, mapped_signals.view(-1).long())
            change_loss = F.mse_loss(
                out_change.view(-1),
                labels['change'].view(-1),
                reduction='mean'
            )

            loss = config.loss_weights[0] * price_loss + config.loss_weights[1] * signal_loss + config.loss_weights[2] * change_loss
            loss.backward()
            epoch_loss += loss.item()
            batch_count += 1

            # One optimizer update per batch (must stay inside the batch loop).
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            optimizer.zero_grad()

        avg_loss = epoch_loss / batch_count
        trainLossHistory.append(avg_loss)

        val_loss, val_acc, val_acc_ud, val_accuracies, error_ratios, error_trends, earning_rate, f1_value = validate_model(
            model, validation_dataloader, freqs_cis, config, preprocessor=preprocessor)
        scheduler.step(val_loss)
        print(f"Validation Loss after Epoch {epoch+1}: {val_loss:.6f}, Validation Accuracy: {val_acc:.2f}")
        model.train()
        validationLossHistory.append(val_loss)
        validationAccuracyHistory.append(val_acc)
        validationAccuracyHistory_ud.append(val_acc_ud)

        if writer:
            writer.add_scalar('Loss/train', avg_loss, epoch)
            writer.add_scalar('Learning Rate', optimizer.param_groups[0]['lr'], epoch)
            if val_loss is not None:
                writer.add_scalar('Loss/validation', val_loss, epoch+1)
            if val_acc is not None:
                writer.add_scalar('Accuracy/validation', val_acc, epoch+1)
            if val_acc_ud is not None:
                writer.add_scalar('Accuracy/validation_ud', torch.tensor(val_acc_ud).mean(), epoch+1)
            # legacy arrays have one column per configured offset (same order as future_offset)
            if val_accuracies is not None:
                for k, v in zip(config.future_offset, val_accuracies):
                    writer.add_scalar(f'Accuracy/validation_offset_{k}', v, epoch+1)
            if error_ratios is not None:
                for k, v in zip(config.future_offset, error_ratios):
                    writer.add_scalar(f'Error Ratio/validation_offset_{k}', v, epoch+1)
            if error_trends is not None:
                for k, v in zip(config.future_offset, error_trends):
                    writer.add_scalar(f'Error Trend/validation_offset_{k}', v, epoch+1)
            if earning_rate is not None:
                writer.add_scalar('Earning Rate/validation', earning_rate, epoch+1)
                writer.add_scalar('F1 Score/validation', f1_value, epoch+1)

        epochEndTime = time.time()
        print(f"Epoch {epoch+1}/{config.epoch}, train Loss: {avg_loss:.6f} completed in {epochEndTime - epochStartTime:.2f} seconds")

    elapsedTime = time.time() - startTime
    print(f"Training completed in {elapsedTime:.2f} seconds")

    # drift baseline: mean close[t+k]/close[t] over train samples (computed at fit time)
    train_mean_returns = (
        np.asarray(preprocessor.train_mean_ratio, dtype=np.float64)
        if preprocessor.fit_scope != "identity"
        else None
    )

    val_eval = evaluate_model(
        model,
        validation_dataloader,
        config,
        freqs_cis=freqs_cis,
        split_name="val",
        train_mean_returns=train_mean_returns,
        print_report=True,
        preprocessor=preprocessor,
    )
    test_eval = evaluate_model(
        model,
        test_dataloader,
        config,
        freqs_cis=freqs_cis,
        split_name="test",
        train_mean_returns=train_mean_returns,
        print_report=True,
        preprocessor=preprocessor,
    )

    test_loss = test_eval["loss"]["total"]
    test_legacy = test_eval["_legacy_arrays"]
    test_accuracies = test_legacy["accuracies_pct"]
    test_accuracy = float(test_accuracies.mean())
    test_accuracy_ud = test_legacy["ud_accuracies_pct"]
    error_ratios = test_legacy["error_ratios_pct"]
    error_trends = test_legacy["error_trends_pct"]
    earning_rate = test_eval["backtest"]["strategy_return"]
    f1_value = test_eval["classification"]["all_classes"]["macro_f1"]

    print(f"Test Loss: {test_loss:.6f}, Test Accuracy: {test_accuracy:.2f}, Test Accuracy (UD): {torch.tensor(test_accuracy_ud).mean():.2f}")
    if writer:
        writer.add_scalar('Loss/test', test_loss, config.epoch)
        writer.add_scalar('Accuracy/test', test_accuracy, config.epoch)
        if test_accuracy_ud is not None:
            for i, test_acc in enumerate(test_accuracy_ud):
                writer.add_scalar(f'Accuracy/test_ud', test_acc, i+1)
        if test_accuracies is not None:
            for i, test_acc in enumerate(test_accuracies):
                writer.add_scalar(f'Accuracy/test_offset', test_acc, i+1)
        if error_ratios is not None:
            for i, error_ratio in enumerate(error_ratios):
                writer.add_scalar(f'Error Ratio/test_offset', error_ratio, i+1)
        if error_trends is not None:
            for i, error_trend in enumerate(error_trends):
                writer.add_scalar(f'Error Trend/test_offset', error_trend, i+1)
        if earning_rate is not None:
            writer.add_scalar('Earning Rate/test', earning_rate, config.epoch)
            writer.add_scalar('F1 Score/test', f1_value, config.epoch)
            writer.add_scalar(
                'F1 Score/test_non_hold',
                test_eval["classification"]["non_hold_only"]["macro_f1"],
                config.epoch,
            )
            writer.add_scalar(
                'Backtest/test_buy_and_hold',
                test_eval["backtest"]["buy_and_hold_return"],
                config.epoch,
            )
            for k, m in test_eval["per_offset"].items():
                if m["skill_score"] is not None:
                    writer.add_scalar(f'Skill Score/test_offset_{k}', m["skill_score"], config.epoch)

    log_path = getattr(config, "metrics_log_path", None)
    if log_path:
        run_meta = {
            "elapsed_seconds": elapsedTime,
            "final_train_loss": avg_loss,
            "best_val_loss": min(validationLossHistory) if validationLossHistory else None,
        }
        append_metrics_log(
            build_run_log_record(val_eval, config, split_name="val", metadata=run_meta),
            log_path=log_path,
        )
        append_metrics_log(
            build_run_log_record(test_eval, config, split_name="test", metadata=run_meta),
            log_path=log_path,
        )

    ckpt_path = getattr(config, "checkpoint_path", None)
    if ckpt_path:
        save_checkpoint(model, config, ckpt_path, preprocessor=preprocessor,
                        extra={"train_loss_history": trainLossHistory, "val_loss_history": validationLossHistory})
        print(f"Checkpoint saved to {ckpt_path}")

    return model, trainLossHistory, validationLossHistory, validationAccuracyHistory, elapsedTime

def validate_model(model, dataloader, freqs_cis, config, split_name="val", train_mean_returns=None, return_details=False,
                   preprocessor=None):
    result = evaluate_model(
        model=model,
        dataloader=dataloader,
        config=config,
        freqs_cis=freqs_cis,
        split_name=split_name,
        train_mean_returns=train_mean_returns,
        print_report=True,
        preprocessor=preprocessor,
    )
    if return_details:
        return result

    legacy = result["_legacy_arrays"]
    accuracies = legacy["accuracies_pct"]
    error_ratios = legacy["error_ratios_pct"]
    error_trends = legacy["error_trends_pct"]
    running_accuracy_ud = legacy["ud_accuracies_pct"]
    running_accuracy = float(accuracies.mean())
    running_loss = result["loss"]["total"]
    earning_rate = result["backtest"]["strategy_return"]
    f1_value = result["classification"]["all_classes"]["macro_f1"]

    return running_loss, running_accuracy, running_accuracy_ud, accuracies, error_ratios, error_trends, earning_rate, f1_value

def set_seed(seed):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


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
    config = config_from_args(args)
    print(f"Config: {config}")

    writer = SummaryWriter(log_dir=args.log_dir or f"logs/seed_{config.seed}/window_{config.window_size}/")
    if config.seed:
        set_seed(config.seed)
    if config.checkpoint_path is None:
        config.checkpoint_path = f"checkpoints/seed_{config.seed}_window_{config.window_size}.pt"

    print("Start reading data")
    train_dataloader, validation_dataloader, test_dataloader = load_multiscale_stock_data(
        hourly_paths=args.data, config=config)
    print("Data loaded successfully")

    model = TransformerModel(config)
    model.to(config.device)
    model.train()
    _, train_hist, val_hist, val_acc_hist, elapsed = train_model(
        model, train_dataloader, validation_dataloader, test_dataloader, config, writer)
    writer.close()

    if args.performance_file:
        os.makedirs(os.path.dirname(args.performance_file) or ".", exist_ok=True)
        with open(args.performance_file, "a", encoding="utf-8") as f:
            f.write(f"model config: {config}\n")
            f.write(f"train loss history: {train_hist}\n")
            f.write(f"validation loss history: {val_hist}\n")
            f.write(f"validation accuracy history: {val_acc_hist}\n")
            f.write(f"training time: {elapsed:.2f} seconds\n")


if __name__ == "__main__":
    main()
