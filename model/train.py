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
from torch.utils.data import Dataset, DataLoader
from functools import partial
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.nn.utils.rnn import pad_sequence
from torch.utils.tensorboard import SummaryWriter
from sklearn.metrics import precision_recall_fscore_support, f1_score, confusion_matrix


from model import TransformerModel, precompute_freqs_cis, create_attention_mask, ModelConfig, FocalLoss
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
    def __init__(self, hourly_path, daily_path, config):
        self.config = config
        self.all_cols = config.all_cols
        self.feature_cols = config.feature_cols
        self.target_cols = config.target_cols
        self.target_val_idx = config.all_cols.index(config.target_cols[0])
        self.window_size = config.window_size
        self.future_offset = config.future_offset
        self.hourly_path = hourly_path
        self.daily_path = daily_path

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

        h_data_tensor = torch.from_numpy(h_data)
        d_data_tensor = torch.from_numpy(d_data)
        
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
    
def load_multiscale_stock_data(hourly_paths, daily_paths, config):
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

    def process_fn(hourly_data, daily_data, split):
        def get_stock_area(hourly_data, period):
            closes = [row[config.feature_cols.index(config.target_cols[0])] for row in hourly_data]
            returns = [math.log(closes[i] / closes[i-1]) for i in range(1, len(closes))]
            max_vol = -1
            max_start = 0
            for start in range(len(returns) - period + 1):
                window = returns[start:start+period]
                mean = sum(window) / period
                variance = sum((x - mean) ** 2 for x in window) / period
                std = math.sqrt(variance)
                if std > max_vol:
                    max_vol = std
                    max_start = start
            print(f"extracting {split} data from {hourly_data[max_start][0]} to {hourly_data[max_start+period][0]}")
            return hourly_data[max_start:max_start+period+1]
        
        if config.val_clip_range > 0:
            hourly_data = get_stock_area(hourly_data, config.val_clip_range)
        return hourly_data, daily_data

    preprocessed_dir = 'preprocessed_data'
    os.makedirs(preprocessed_dir, exist_ok=True)
    
    dataloaders = []
    all_cols_manual = config.feature_cols.copy()
    for col in config.target_cols:
        if col not in all_cols_manual:
            all_cols_manual.append(col)


    for i, (h_path, d_path) in enumerate(zip(hourly_paths, daily_paths)):
        split = ['train', 'valid', 'test'][i]
        
        hourly_npy_path = os.path.join(preprocessed_dir, f'{split}_hourly.npy')
        daily_npy_path = os.path.join(preprocessed_dir, f'{split}_daily.npy')


        print(f"Preprocessing {split} data...")
        
        hourly_data_list = read_file(h_path)
        daily_data_list = read_file(d_path)

        if i > 0: # i=0 is training data, no clip needed
            hourly_data_list, daily_data_list = process_fn(hourly_data_list, daily_data_list, split)
            
        if hourly_data_list:
            hourly_df = pd.DataFrame(hourly_data_list, columns=['Date'] + all_cols_manual)
            hourly_df['Date'] = pd.to_datetime(hourly_df['Date']).astype(int) / 10**9 # Convert to UNIX timestamp (float)
            hourly_np = hourly_df.sort_values(by='Date').to_numpy(dtype=np.float32)
        else:
            hourly_np = np.empty((0, len(all_cols_manual)), dtype=np.float32)

        if daily_data_list:
            daily_df = pd.DataFrame(daily_data_list, columns=['Date'] + all_cols_manual)
            daily_df['Date'] = pd.to_datetime(daily_df['Date']).astype(int) / 10**9
            daily_np = daily_df.sort_values(by='Date').to_numpy(dtype=np.float32)
        else:
            daily_np = None
        
        np.save(hourly_npy_path, hourly_np)
        if daily_np is not None:
            np.save(daily_npy_path, daily_np)
        
        dataset = PreprocessedMultiScaleStockDataset(hourly_npy_path, daily_npy_path, config)
        
        collator = partial(collate_fn_global, config=config)
        
        dl = DataLoader(
            dataset,
            batch_size=config.batch_size,
            shuffle=False,
            collate_fn=collator,
            pin_memory=True,
            # num_workers=4
        )
        dataloaders.append(dl)

    train_dl, valid_dl, test_dl = dataloaders
    return train_dl, valid_dl, test_dl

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

    test_loss, test_accuracy, test_accuracy_ud, test_accuracies, error_ratios, error_trends, earning_rate, f1_value = validate_model(model, test_dataloader, freqs_cis, config)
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

    return model, trainLossHistory, validationLossHistory, validationAccuracyHistory, elapsedTime

def validate_model(model, dataloader, freqs_cis, config):
    model.eval()
    total_loss = 0.0
    total_accuracies = torch.zeros(max(config.future_offset), device=config.device)
    total_error_ratios = torch.zeros(max(config.future_offset), device=config.device)
    total_error_trends = torch.zeros(max(config.future_offset), device=config.device)
    total_ud_accuracies = torch.zeros(max(config.future_offset), device=config.device)
    batch_count = 0
    earning_rate = 1
    input_target_idx = config.all_cols.index(config.target_cols[0])

    inputs = []
    all_labels = []
    all_pred_signals = []

    signal_loss_fn = FocalLoss(alpha=torch.tensor(config.signal_loss_weights, dtype=torch.float32).to(config.device))

    with torch.no_grad():
        for batch in dataloader:
            input = [x.to(config.device) for x in batch['input']]
            labels = batch['labels']
            labels['price'] = labels['price'].to(config.device, dtype=torch.float32)
            labels['signal'] = labels['signal'].to(config.device, dtype=torch.float32)
            labels['change'] = labels['change'].to(config.device, dtype=torch.float32)

            attention_mask = batch['attention_mask'].to(config.device)
            is_positive = batch['is_positive'].to(config.device)

            out_prices, out_signal, out_changes = model(input, freqs_cis=freqs_cis)

            pred_signals = torch.argmax(out_signal, dim=-1).squeeze(-1) - 1
            all_pred_signals.append(pred_signals.cpu())
            all_labels.append(labels['signal'].cpu())
            
            inputs.append(input[0][:,-1,input_target_idx])

            price_loss = F.mse_loss(
                out_prices.view(-1),
                labels['price'].view(-1),
                reduction='mean'
            )

            mapped_signals = labels['signal'] + 1
            signal_loss = signal_loss_fn(out_signal, mapped_signals.view(-1).long())
            
            change_loss = F.mse_loss(
                out_changes.view(-1),
                labels['change'].view(-1),
                reduction='mean'
            )

            predicted = out_prices.squeeze(-1)
            target = labels['price'].squeeze(-1)

            error_ratio = torch.abs(predicted - target) / (target + 1e-6)
            total_error_ratios += error_ratio.mean(dim=0)
            
            total_error_trends += ((predicted - target) / (target + 1e-6)).mean(dim=0)

            batch_accuracies = (error_ratio < config.error_threshold).float().mean(dim=0)
            total_accuracies += batch_accuracies

            if is_positive is not None:
                batch_ud_accuracies = (is_positive == (predicted > 1)).float().mean(dim=0)
                total_ud_accuracies += batch_ud_accuracies

            total_loss += (config.loss_weights[0] * price_loss + config.loss_weights[1] * signal_loss + config.loss_weights[2] * change_loss).item()
            batch_count += 1
            
    all_labels_tensor = torch.cat(all_labels)
    all_pred_signals_tensor = torch.cat(all_pred_signals)
    
    all_labels = all_labels_tensor.flatten().numpy()
    all_pred_signals = all_pred_signals_tensor.flatten().numpy()

    non_hold_mask = (all_labels != 0)

    labels_for_f1 = all_labels[non_hold_mask]
    pred_signals_for_f1 = all_pred_signals[non_hold_mask]

    if len(labels_for_f1) > 0 and len(pred_signals_for_f1) > 0:
        f1_value = f1_score(labels_for_f1, pred_signals_for_f1, average='macro', zero_division=0)
        cm = confusion_matrix(labels_for_f1, pred_signals_for_f1, labels=[-1, 1])
        precision, recall, f1, support = precision_recall_fscore_support(
            labels_for_f1, pred_signals_for_f1, labels=[-1, 1], zero_division=0)

    else:
        f1_value = 0.0
        cm = np.array([[0, 0], [0, 0]])
        precision, recall, f1, support = np.zeros(2), np.zeros(2), np.zeros(2), np.zeros(2)

    running_loss = total_loss / batch_count
    
    accuracies = (total_accuracies / batch_count).cpu().numpy() * 100
    error_ratios = (total_error_ratios / batch_count).cpu().numpy() * 100
    error_trends = (total_error_trends / batch_count).cpu().numpy() * 100
    
    running_accuracy_ud = (total_ud_accuracies / batch_count).cpu().numpy() * 100
    running_accuracy = accuracies.mean()

    inputs_concatenated = torch.cat(inputs)
    out_signals_concatenated = all_pred_signals_tensor
    
    inputs_concatenated_list = [x.item() for x in inputs_concatenated.flatten()]
    out_signals_concatenated_list = [x.item() for x in out_signals_concatenated.flatten()]

    earning_rate = compute_cumulative_return_with_position(
        close=inputs_concatenated_list,
        labels=out_signals_concatenated_list,
        horizon=config.window_size
    )

    print("Confusion Matrix for 'Buy' and 'Sell':")
    print(cm)
    print(f" Sell (-1): Precision={precision[0]:.4f}, Recall={recall[0]:.4f}, F1-Score={f1[0]:.4f}, Support={support[0]}")
    print(f" Buy (1):   Precision={precision[1]:.4f}, Recall={recall[1]:.4f}, F1-Score={f1[1]:.4f}, Support={support[1]}")
    print(f"sell: {sum(1 for x in out_signals_concatenated_list if x == -1)} "
          f"hold: {sum(1 for x in out_signals_concatenated_list if x == 0)} "
          f"buy: {sum(1 for x in out_signals_concatenated_list if x == 1)}")
    print(f"Overall F1-Score: {f1_value:.4f}")

    return running_loss, running_accuracy, running_accuracy_ud, accuracies, error_ratios, error_trends, earning_rate, f1_value

def compute_cumulative_return_with_position(close, labels, horizon, slippage=0.0015, commission=0.0015):
    n = len(close)
    cumulative = 1.0
    in_position = False
    entry_price = 0
    
    for i in range(n):
        label = labels[i]
        
        if not in_position and label == 1:
            in_position = True
            entry_price = close[i] * (1 + slippage)
        
        elif in_position and label == -1:
            exit_price = close[i] * (1 - slippage)
            ret = (exit_price - entry_price) / entry_price - commission
            cumulative *= (1 + ret)
            in_position = False
            
    if in_position:
        exit_price = close[-1] * (1 - slippage)
        ret = (exit_price - entry_price) / entry_price - commission
        cumulative *= (1 + ret)
        
    return cumulative - 1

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