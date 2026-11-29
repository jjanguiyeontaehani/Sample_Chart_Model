import os
import time
import math
import csv
from math import floor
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


from model import TransformerModel, precompute_freqs_cis, create_attention_mask, ModelConfig, FocalLoss
from evaluate import (
    append_metrics_log,
    build_run_log_record,
    compute_chronological_splits,
    compute_cumulative_return_with_position,
    evaluate_model,
)
config = ModelConfig()

def collate_fn_global(batch, config):
    h, d, y_price, y_signal, y_change = zip(*batch)


    h = pad_sequence(h, batch_first=True, padding_value=float(config.pad_token_id))
    d = pad_sequence(d, batch_first=True, padding_value=float(config.pad_token_id))
    y_price = pad_sequence(y_price, batch_first=True, padding_value=float(config.pad_token_id))
    y_signal = pad_sequence(y_signal, batch_first=True, padding_value=float(config.pad_token_id))
    y_change = pad_sequence(y_change, batch_first=True, padding_value=float(config.pad_token_id))

    is_positive = (y_price > 1).float()
    input_tensors = [h, d]
    
    attention_mask = create_attention_mask(h, float(config.pad_token_id))

    return {
        'input': input_tensors,
        'labels': {
            'price': y_price,
            'signal': y_signal,
            'change': y_change
        },
        'is_positive': is_positive,
        'attention_mask': attention_mask
    }

class PreprocessedMultiScaleStockDataset(Dataset):
    def __init__(self, hourly_path, daily_path, config, symbol=None, bar_offset=0):
        self.config = config
        self.all_cols = config.all_cols
        self.feature_cols = config.feature_cols
        self.target_cols = config.target_cols
        self.target_val_idx = config.all_cols.index(config.target_cols[0])
        self.window_size = config.window_size
        self.future_offset = config.future_offset
        self.hourly_path = hourly_path
        self.daily_path = daily_path
        self.symbol = symbol
        self.bar_offset = int(bar_offset)

        self.hourly_np = np.load(hourly_path, mmap_mode='r')
        if daily_path and os.path.exists(daily_path):
            self.daily_np = np.load(daily_path, mmap_mode='r')
        else:
            self.daily_np = None

        self.hourly_index = pd.to_datetime(self.hourly_np[:, 0], unit='s')
        
        if self.daily_np is not None:
             self.daily_index = pd.to_datetime(self.daily_np[:, 0], unit='s')
        else:
             self.daily_index = None

        self.samples = self._build_samples()

    def get_sample_bar_indices(self, idx):
        """Return global raw-bar index arrays (input_window_indices, future_target_indices)."""
        h_indices, _, future_indices = self.samples[idx]
        return h_indices + self.bar_offset, future_indices + self.bar_offset

    def _build_samples(self):
        samples = []
        if self.daily_np is not None:
            daily_index_map = {date.normalize(): i for i, date in enumerate(self.daily_index)}
        else:
            daily_index_map = None

        for h_start in range(len(self.hourly_np) - self.window_size - max(self.future_offset)):
            h_range = np.arange(h_start, h_start + self.window_size)
            
            date_only = pd.to_datetime(self.hourly_np[h_start + self.window_size - 1, 0], unit='s').normalize()
            d_range = None
            
            if daily_index_map is not None and date_only in daily_index_map:
                d_end_idx = daily_index_map[date_only]
                d_range = np.arange(d_end_idx - self.window_size, d_end_idx)

                if not all(pd.to_datetime(self.daily_np[i, 0], unit='s').normalize() in daily_index_map for i in d_range):
                    continue
            
            future_indices = np.arange(h_start + self.window_size, h_start + self.window_size + max(self.future_offset))
            samples.append((h_range, d_range, future_indices))
        return samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        h_indices, d_indices, future_indices = self.samples[idx]

        exclude_indices = []
        for i, col in enumerate(self.target_cols):
            if i != 0:
                exclude_indices.append(self.all_cols.index(col))

        h_data = self.hourly_np[h_indices, 1:]
        h_data = np.delete(h_data, exclude_indices, axis=1)
        
        if d_indices is not None and self.daily_np is not None:
            d_data = self.daily_np[d_indices, 1:]
            d_data = np.delete(d_data, exclude_indices, axis=1)
        else:
            d_data = np.empty((0, len(self.feature_cols)), dtype=np.float32)

        h_data_tensor = torch.from_numpy(np.asarray(h_data, dtype=np.float32))
        d_data_tensor = torch.from_numpy(np.asarray(d_data, dtype=np.float32))
        
        norm_val = h_data_tensor[-1, self.target_val_idx].item()
        
        h_data_tensor = torch.cat([h_data_tensor, h_data_tensor[:, self.target_val_idx].unsqueeze(1) / norm_val], dim=1)
        if d_data_tensor.numel() > 0:
            d_data_tensor = torch.cat([d_data_tensor, d_data_tensor[:, self.target_val_idx].unsqueeze(1) / norm_val], dim=1)

        targets = []
        for i, col in enumerate(self.all_cols):
            if col in self.target_cols:
                if i == self.target_val_idx:
                    target_vals = self.hourly_np[future_indices, i + 1] / norm_val # +1 for exclude date
                    targets.append(target_vals)
                else:
                    targets.append([self.hourly_np[h_indices[-1], i + 1]]) # +1 for exclude date
        
        targets = [torch.tensor(t, dtype=torch.float32) for t in targets]
        target_price = targets[0]
        target_signal = targets[1]
        target_change = targets[2]

        return h_data_tensor, d_data_tensor, target_price, target_signal, target_change
    
def load_multiscale_stock_data(hourly_paths, daily_paths=None, config=None, preprocessed_dir='preprocessed_data'):
    if config is None:
        config = ModelConfig()
    if daily_paths is None:
        daily_paths = [None] * len(hourly_paths)

    def read_file(path):
        if path is None:
            return []
        with open(path, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            all_cols = config.all_cols
            return [
                [row['Date']] + [float(row[col]) for col in all_cols]
                for row in reader if all(row[col] != '' for col in all_cols)
            ]

    def get_stock_area(hourly_data, period, split):
        # row[0] is 'Date', so feature/target columns are offset by +1.
        close_col_idx = config.all_cols.index(config.target_cols[0]) + 1
        closes = [row[close_col_idx] for row in hourly_data]
        returns = [math.log(closes[i] / closes[i - 1]) for i in range(1, len(closes))]
        max_vol = -1.0
        max_start = 0
        for start in range(len(returns) - period + 1):
            window = returns[start:start + period]
            mean = sum(window) / period
            variance = sum((x - mean) ** 2 for x in window) / period
            std = math.sqrt(variance)
            if std > max_vol:
                max_vol = std
                max_start = start
        print(f"extracting {split} data from {hourly_data[max_start][0]} to {hourly_data[max_start + period][0]}")
        return hourly_data[max_start:max_start + period + 1], max_start

    def rows_to_sorted_np(rows, all_cols_manual):
        if not rows:
            return np.empty((0, len(all_cols_manual) + 1), dtype=np.float64)
        df = pd.DataFrame(rows, columns=['Date'] + all_cols_manual)
        dt = pd.to_datetime(df['Date'])
        df['Date'] = ((dt - pd.Timestamp("1970-01-01")) / pd.Timedelta("1s")).to_numpy(dtype=np.float64)
        return df.sort_values(by='Date').to_numpy(dtype=np.float64)

    os.makedirs(preprocessed_dir, exist_ok=True)
    all_cols_manual = config.feature_cols.copy()
    for col in config.target_cols:
        if col not in all_cols_manual:
            all_cols_manual.append(col)

    collator = partial(collate_fn_global, config=config)
    pin_mem = config.device != 'cpu'
    split_mode = getattr(config, 'split_mode', 'chronological')

    if split_mode == 'chronological':
        split_datasets = {'train': [], 'valid': [], 'test': []}
        for sym_idx, (h_path, d_path) in enumerate(zip(hourly_paths, daily_paths)):
            sym_name = (
                os.path.splitext(os.path.basename(h_path))[0]
                if h_path is not None
                else f"symbol_{sym_idx}"
            )
            print(f"Preprocessing {sym_name} (chronological split)...")
            hourly_rows = read_file(h_path)
            daily_rows = read_file(d_path)

            hourly_np = rows_to_sorted_np(hourly_rows, all_cols_manual)
            daily_np = rows_to_sorted_np(daily_rows, all_cols_manual) if daily_rows else None

            spec = compute_chronological_splits(
                n_bars=len(hourly_np),
                window_size=config.window_size,
                future_offset=config.future_offset,
                barrier_horizon=getattr(config, 'barrier_horizon', 15),
                embargo_bars=getattr(config, 'embargo_bars', 0),
                split_ratios=getattr(config, 'split_ratios', (0.7, 0.15, 0.15)),
                timestamps=hourly_np[:, 0],
                date_cutoffs=getattr(config, 'split_date_cutoffs', None),
            )

            slices = {
                'train': spec.train_slice,
                'valid': spec.val_slice,
                'test': spec.test_slice,
            }

            for split, slc in slices.items():
                split_hourly = hourly_np[slc]
                bar_offset = slc.start
                if split != 'train' and config.val_clip_range > 0 and len(split_hourly) > config.val_clip_range + 1:
                    close_idx_np = config.all_cols.index(config.target_cols[0]) + 1
                    closes = split_hourly[:, close_idx_np]
                    log_rets = np.log(closes[1:] / closes[:-1])
                    period = config.val_clip_range
                    best_std = -1.0
                    best_start = 0
                    for start in range(len(log_rets) - period + 1):
                        std = float(np.std(log_rets[start:start + period]))
                        if std > best_std:
                            best_std = std
                            best_start = start
                    split_hourly = split_hourly[best_start:best_start + period + 1]
                    bar_offset = slc.start + best_start

                hourly_npy_path = os.path.join(preprocessed_dir, f'{sym_name}_{split}_hourly.npy')
                np.save(hourly_npy_path, split_hourly)

                daily_npy_path = None
                if daily_np is not None and len(split_hourly) > 0:
                    max_ts = split_hourly[-1, 0]
                    split_daily = daily_np[daily_np[:, 0] <= max_ts]
                    daily_npy_path = os.path.join(preprocessed_dir, f'{sym_name}_{split}_daily.npy')
                    np.save(daily_npy_path, split_daily)

                ds = PreprocessedMultiScaleStockDataset(
                    hourly_npy_path, daily_npy_path, config, symbol=sym_name, bar_offset=bar_offset
                )
                split_datasets[split].append(ds)

        dataloaders = []
        for split in ('train', 'valid', 'test'):
            ds_list = split_datasets[split]
            combined = ds_list[0] if len(ds_list) == 1 else ConcatDataset(ds_list)
            dl = DataLoader(
                combined,
                batch_size=config.batch_size,
                shuffle=False,
                collate_fn=collator,
                pin_memory=pin_mem,
            )
            dataloaders.append(dl)

        train_dl, valid_dl, test_dl = dataloaders
        return train_dl, valid_dl, test_dl

    elif split_mode == 'cross_symbol':
        if len(hourly_paths) != 3:
            raise ValueError(
                f"cross_symbol split_mode expects 3 hourly_paths [train, valid, test], got {len(hourly_paths)}"
            )
        dataloaders = []
        for i, (h_path, d_path) in enumerate(zip(hourly_paths, daily_paths)):
            split = ['train', 'valid', 'test'][i]
            sym_name = (
                os.path.splitext(os.path.basename(h_path))[0]
                if h_path is not None
                else split
            )
            hourly_npy_path = os.path.join(preprocessed_dir, f'{split}_hourly.npy')
            daily_npy_path = os.path.join(preprocessed_dir, f'{split}_daily.npy')

            print(f"Preprocessing {split} data (cross-symbol generalization mode: {sym_name})...")
            hourly_data_list = read_file(h_path)
            daily_data_list = read_file(d_path)

            bar_offset = 0
            if i > 0 and config.val_clip_range > 0:
                hourly_data_list, bar_offset = get_stock_area(hourly_data_list, config.val_clip_range, split)

            hourly_np = rows_to_sorted_np(hourly_data_list, all_cols_manual)
            daily_np = rows_to_sorted_np(daily_data_list, all_cols_manual) if daily_data_list else None

            np.save(hourly_npy_path, hourly_np)
            if daily_np is not None:
                np.save(daily_npy_path, daily_np)
            else:
                daily_npy_path = None

            dataset = PreprocessedMultiScaleStockDataset(
                hourly_npy_path, daily_npy_path, config, symbol=sym_name, bar_offset=bar_offset
            )
            dl = DataLoader(
                dataset,
                batch_size=config.batch_size,
                shuffle=False,
                collate_fn=collator,
                pin_memory=pin_mem,
            )
            dataloaders.append(dl)

        train_dl, valid_dl, test_dl = dataloaders
        return train_dl, valid_dl, test_dl

    else:
        raise ValueError(f"Unsupported split_mode: {split_mode!r}")

def train_model(model, train_dataloader, validation_dataloader, test_dataloader, config, writer=None):
    startTime = time.time()
    avg_loss = 0.0
    trainLossHistory = []
    validationLossHistory = []
    validationAccuracyHistory = []
    validationAccuracyHistory_ud = []
    
    optimizer = optim.AdamW(model.parameters(), lr=config.learning_rate, betas=(0.9, 0.98), eps=1e-9)
    scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.7, patience=15, min_lr= config.min_learning_rate)
    freqs_cis = precompute_freqs_cis(config.window_size, config.dim_head, device=config.device)

    signal_loss_fn = FocalLoss(alpha=torch.tensor(config.signal_loss_weights, dtype=torch.float32).to(config.device))


    train_price_sum = None
    train_price_count = 0

    for epoch in range(config.epoch):
        epochStartTime = time.time()
        epoch_loss = 0.0
        batch_count = 0
        collect_train_mean = (epoch == config.epoch - 1)

        for i, batch in enumerate(train_dataloader):
            input = [x.to(config.device, dtype=torch.float32) for x in batch['input']]
            labels = batch['labels']
            labels['price'] = labels['price'].to(config.device, dtype=torch.float32)
            labels['signal'] = labels['signal'].to(config.device, dtype=torch.float32)
            labels['change'] = labels['change'].to(config.device, dtype=torch.float32)
            attention_mask = batch['attention_mask'].to(config.device, dtype=torch.bool)

            if collect_train_mean:
                y_p_cpu = labels['price'].detach().cpu().numpy().astype(np.float64)
                if y_p_cpu.ndim == 1:
                    y_p_cpu = y_p_cpu[:, None]
                if train_price_sum is None:
                    train_price_sum = y_p_cpu.sum(axis=0)
                else:
                    train_price_sum += y_p_cpu.sum(axis=0)
                train_price_count += y_p_cpu.shape[0]

            # attention_mask is intentionally NOT passed (same as validate_model): every window
            # is a fixed-length slice of past bars (no padding) and targets lie strictly after
            # the window, so bidirectional attention inside the window leaks no future data.
            # If you enable it, pass it in validate_model too to keep train/eval consistent.
            out_prices, out_signal, out_change = model(input, freqs_cis=freqs_cis)
            price_loss = F.mse_loss(
                out_prices.view(-1),
                labels['price'].view(-1),
                reduction='mean'
            )

            class_weights = torch.tensor(config.signal_loss_weights, dtype=torch.float32).to(config.device)
            mapped_signals = labels['signal'] + 1
            # signal_loss = F.cross_entropy(
            #     out_signal,
            #     mapped_signals.view(-1).long(),
            #     reduction='mean',
            #     weight=class_weights
            # )
            signal_loss = signal_loss_fn(out_signal, mapped_signals.view(-1).long())
            change_loss = F.mse_loss(
                out_change.view(-1),
                labels['change'].view(-1),
                reduction='mean'
            )

            # print(f"Batch {i+1}/{len(train_dataloader)}, Price Loss: {price_loss.item():.6f}, Signal Loss: {signal_loss.item():.6f}, Change Loss: {change_loss.item():.6f}")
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

        val_loss, val_acc, val_acc_ud, val_accuracies, error_ratios, error_trends, earning_rate, f1_value = validate_model(model, validation_dataloader, freqs_cis, config)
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
            if val_accuracies is not None:
                for i, val_acc in enumerate(val_accuracies):
                    if i+1 in config.future_offset:
                        writer.add_scalar(f'Accuracy/validation_offset_{i+1}', val_acc, epoch+1)
            if error_ratios is not None:
                for i, error_ratio in enumerate(error_ratios):
                    if i+1 in config.future_offset:
                        writer.add_scalar(f'Error Ratio/validation_offset_{i+1}', error_ratio, epoch+1)
            if error_trends is not None:
                for i, error_trend in enumerate(error_trends):
                    if i+1 in config.future_offset:
                        writer.add_scalar(f'Error Trend/validation_offset_{i+1}', error_trend, epoch+1)
            if earning_rate is not None:
                writer.add_scalar('Earning Rate/validation', earning_rate, epoch+1)
                writer.add_scalar('F1 Score/validation', f1_value, epoch+1)

        # if config.learning_rate / 50 > optimizer.param_groups[0]['lr']:
        #     print("Learning rate is too low, stopping training.")
        #     break

        epochEndTime = time.time()
        print(f"Epoch {epoch+1}/{config.epoch}, train Loss: {avg_loss:.6f} completed in {epochEndTime - epochStartTime:.2f} seconds")

    elapsedTime = time.time() - startTime
    print(f"Training completed in {elapsedTime:.2f} seconds")

    train_mean_returns = (
        train_price_sum / float(train_price_count)
        if train_price_sum is not None and train_price_count > 0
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
    )
    test_eval = evaluate_model(
        model,
        test_dataloader,
        config,
        freqs_cis=freqs_cis,
        split_name="test",
        train_mean_returns=train_mean_returns,
        print_report=True,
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

    return model, trainLossHistory, validationLossHistory, validationAccuracyHistory, elapsedTime

def validate_model(model, dataloader, freqs_cis, config, split_name="val", train_mean_returns=None, return_details=False):
    result = evaluate_model(
        model=model,
        dataloader=dataloader,
        config=config,
        freqs_cis=freqs_cis,
        split_name=split_name,
        train_mean_returns=train_mean_returns,
        print_report=True,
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

if __name__ == "__main__":
    start = time.time()
    trainfilenames = [
        # "data/testh.csv",
        "data/QQQ_1h_2023-08-03_2025-08-01.csv",
        # "data/test.csv",
        "data/QQQ_1d_2020-01-01_2025-08-01.csv"
    ]

    datafiles = [
        "data/GOOGL_1h_2023-08-15_2025-08-14.csv",
        "data/AAPL_1h_2023-08-15_2025-08-14.csv",
        "data/TQQQ_1h_2023-08-15_2025-08-14.csv",
    ]

    print("Start reading data")

    writer = SummaryWriter(log_dir="logs/seed_" + str(config.seed) + "/window_" + str(config.window_size) + "/")

    if config.seed:
        def setSeed(seed):
            import random
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
        setSeed(config.seed)

    # train_dataloader, validation_dataloader, test_dataloader = load_multiscale_stock_data(
    #     hourly_path=trainfilenames[0],
    #     daily_path=trainfilenames[1],
    #     config=config
    # )

    train_dataloader, validation_dataloader, test_dataloader = load_multiscale_stock_data(
        hourly_paths=datafiles,
        daily_paths=[None, None, None],  # daily data can be None
        config=config
    )

    print("Data loaded successfully")

    model = TransformerModel(config)
    model.to(config.device)
    model.train()
    trained_model, trainLossHistory, validationLossHistory, validationAccuracyHistory, elapsedTime = train_model(
        model, train_dataloader, validation_dataloader, test_dataloader, config, writer
    )

    writer.close()

    with open("performance.txt", "a") as f:
        f.write("model config: ")
        f.write(str(config) + "\n")
        f.write("train loss history: " + str(trainLossHistory) + "\n")
        f.write("validation loss history: " + str(validationLossHistory) + "\n")
        f.write("best validation loss: " + str(min([loss for loss in validationLossHistory if loss is not None])) + "\n")
        f.write("validation accuracy history: " + str(validationAccuracyHistory) + "\n")
        f.write("best validation accuracy: " + str(max([acc for acc in validationAccuracyHistory if acc is not None])) + "\n")
        f.write(f"training time: {elapsedTime:.2f} seconds\n")

    print("Performance saved to performance.txt")