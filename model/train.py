import time
import csv
import functools
from math import floor
import pandas as pd
from datetime import timedelta
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.init as init
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torch.optim.lr_scheduler import ReduceLROnPlateau
# from torch.amp import autocast, GradScaler
from torch.nn.utils.rnn import pad_sequence
from torch.utils.tensorboard import SummaryWriter


from model import TransformerModel, precompute_freqs_cis, create_attention_mask, ModelConfig
config = ModelConfig()

class MultiScaleStockDataset(Dataset):
    def __init__(self, hourly_data, daily_data, config):
        self.config = config
        self.feature_cols = config.feature_cols
        self.target_idx = self.feature_cols.index(config.target_col)
        self.window_size = config.window_size
        self.future_offset = config.future_offset

        self.hourly_df = self._load_df(hourly_data, hourly=True)
        self.daily_df = self._load_df(daily_data, hourly=False)

        self.samples = self._build_samples()

    def _load_df(self, rows, hourly=True):
        df = pd.DataFrame(rows, columns=['Date'] + self.feature_cols)
        df['Date'] = pd.to_datetime(df['Date'])
        df = df.set_index('Date')
        df = df.sort_index()
        return df

    def _build_samples(self):
        hourly_index = self.hourly_df.index
        daily_index = self.daily_df.index

        hourly_index_set = set(hourly_index)
        daily_index_set = set(daily_index)

        samples = []
        for h_start in range(len(hourly_index) - self.window_size - max(self.future_offset)):
            h_range = hourly_index[h_start:h_start + self.window_size]
            if not all(date in hourly_index_set for date in h_range):
                continue

            date_only = h_range[-1].normalize()

            idx_arr = daily_index.get_indexer([date_only], method='backfill')
            if daily_index[idx_arr[0]] > date_only:
                continue
            if idx_arr[0] < self.window_size:
                continue

            d_end = idx_arr[0]
            d_range = daily_index[d_end - self.window_size:d_end]

            if not all(date in daily_index_set for date in d_range):
                continue

            future_times = hourly_index[h_start + self.window_size : h_start + self.window_size + max(self.future_offset)]

            samples.append((h_range, d_range, future_times))
        return samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        h_range, d_range, future_times = self.samples[idx]

        h_data = torch.tensor(self.hourly_df.loc[h_range].values, dtype=torch.float32)
        d_data = torch.tensor(self.daily_df.loc[d_range].values, dtype=torch.float32)

        norm_val = h_data[-1, self.target_idx].item()
        target_h_feature = h_data[:, self.target_idx].unsqueeze(1)
        target_h_feature = target_h_feature / norm_val
        h_data = torch.cat([h_data, target_h_feature], dim=1)
        target_d_feature = d_data[:, self.target_idx].unsqueeze(1)
        target_d_feature = target_d_feature / norm_val
        d_data = torch.cat([d_data, target_d_feature], dim=1)

        targets = torch.tensor(
            [
                self.hourly_df.loc[t].iloc[self.target_idx] if t in self.hourly_df.index else self.daily_df.loc[t].iloc[self.target_idx] 
                for t in future_times
            ],
            dtype=torch.float32
        )
        targets /= norm_val

        return h_data, d_data, targets

def load_multiscale_stock_data(hourly_path, daily_path, config):
    def read_file(path):
        with open(path, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            return [
                [row['Date']] + [float(row[col]) for col in config.feature_cols]
                for row in reader if all(row[col] != '' for col in config.feature_cols)
            ]

    hourly_data = read_file(hourly_path)
    daily_data = read_file(daily_path)

    total_len = len(hourly_data)
    usable_len = total_len - config.window_size - max(config.future_offset)
    train_end = floor(usable_len * 0.7)
    valid_end = floor(usable_len * 0.85)

    train_data_h = hourly_data[:train_end + config.window_size + max(config.future_offset)]
    valid_data_h = hourly_data[train_end:valid_end + config.window_size + max(config.future_offset)]
    test_data_h = hourly_data[valid_end:]

    print("total data length:", total_len)
    print("train data length:", len(train_data_h))
    print("valid data length:", len(valid_data_h))
    print("test data length:", len(test_data_h))

    def collate_fn(batch):
        h, d, y = zip(*batch)
        h = pad_sequence(h, batch_first=True, padding_value=float(config.pad_token_id))
        d = pad_sequence(d, batch_first=True, padding_value=float(config.pad_token_id))
        y = pad_sequence(y, batch_first=True, padding_value=float(config.pad_token_id))
        is_positive = (y > 0).float()
        input = [h, d]

        return {
            'input': input,
            'labels': y,
            'is_positive': is_positive,
            'attention_mask': create_attention_mask(h)
        }

    train_dl = DataLoader(
        MultiScaleStockDataset(train_data_h, daily_data, config), 
        batch_size=config.batch_size, 
        shuffle=False, 
        collate_fn=collate_fn,
        pin_memory=True
    )
    valid_dl = DataLoader(
        MultiScaleStockDataset(valid_data_h, daily_data, config), 
        batch_size=config.batch_size, 
        shuffle=False, 
        collate_fn=collate_fn, 
        pin_memory=True
    )
    test_dl = DataLoader(
        MultiScaleStockDataset(test_data_h, daily_data, config), 
        batch_size=config.batch_size, 
        shuffle=False, 
        collate_fn=collate_fn,
        pin_memory=True
    )

    return train_dl, valid_dl, test_dl

def train_model(model, train_dataloader, validation_dataloader, test_dataloader, config, writer=None):
    startTime = time.time()
    avg_loss = config.reinit_percent
    trainLossHistory = []
    validationLossHistory = []
    validationAccuracyHistory = []
    validationAccuracyHistory_ud = []
    
    optimizer = optim.AdamW(model.parameters(), lr=config.learning_rate, betas=(0.9, 0.98), eps=1e-9)
    scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.7, patience=7, min_lr= config.min_learning_rate)
    # scaler = GradScaler()
    freqs_cis = precompute_freqs_cis(config.window_size, config.dim_head, device=config.device)

    for epoch in range(config.epoch):
        epochStartTime = time.time()
        epoch_loss = 0.0
        batch_count = 0
        optimizer.zero_grad()

        if 'cuda' in str(config.device):
            device_type = 'cuda'
        else:
            device_type = 'cpu'

        # with autocast(device_type=device_type):
        for i, batch in enumerate(train_dataloader):
            # batch['input'] is a list of tensors for each feature variant
            input = [x.to(config.device, dtype=torch.float32) for x in batch['input']]
            labels = batch['labels'].to(config.device, dtype=torch.float32)
            attention_mask = batch['attention_mask'].to(config.device, dtype=torch.bool)

            # outputs = model(input, freqs_cis=freqs_cis, attention_mask=attention_mask)
            outputs = model(input, freqs_cis=freqs_cis)
            loss = F.mse_loss(
                outputs.view(-1),
                labels.view(-1),
                reduction='mean'
            )

            # scaler.scale(loss).backward()
            loss.backward()
            epoch_loss += loss.item()
            batch_count += 1

            # scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            # scaler.step(optimizer)
            # scaler.update()
            # optimizer.zero_grad()
            optimizer.step()
            optimizer.zero_grad()


        avg_loss = epoch_loss / batch_count
        trainLossHistory.append(avg_loss)

        val_loss, val_acc, val_acc_ud, val_accuracies, error_ratios, error_trends = validate_model(model, validation_dataloader, freqs_cis, config)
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

        # if config.learning_rate / 50 > optimizer.param_groups[0]['lr']:
        #     print("Learning rate is too low, stopping training.")
        #     break

        epochEndTime = time.time()
        print(f"Epoch {epoch+1}/{config.epoch}, train Loss: {avg_loss:.6f} completed in {epochEndTime - epochStartTime:.2f} seconds")

    elapsedTime = time.time() - startTime
    print(f"Training completed in {elapsedTime:.2f} seconds")

    test_loss, test_accuracy, test_accuracy_ud, test_accuracies, error_ratios, error_trends = validate_model(model, test_dataloader, freqs_cis, config)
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

    return model, trainLossHistory, validationLossHistory, validationAccuracyHistory, elapsedTime

def validate_model(model, dataloader, freqs_cis, config):
    model.eval()
    total_loss = 0.0
    total_accuracies = torch.zeros(max(config.future_offset), device=config.device)
    total_error_ratios = torch.zeros(max(config.future_offset), device=config.device)
    total_error_trends = torch.zeros(max(config.future_offset), device=config.device)
    total_ud_accuracies = torch.zeros(max(config.future_offset), device=config.device)
    batch_count = 0
    
    with torch.no_grad():
        if 'cuda' in str(config.device):
            device_type = 'cuda'
        else:
            device_type = 'cpu'

        # with autocast(device_type=device_type):
        for batch in dataloader:
            input = [x.to(config.device) for x in batch['input']]
            labels = batch['labels'].to(config.device)
            attention_mask = batch['attention_mask'].to(config.device)
            is_positive = batch['is_positive'].to(config.device)

            outputs = model(input, freqs_cis=freqs_cis)
            loss = F.mse_loss(
                outputs.view(-1),
                labels.view(-1),
                reduction='mean'
            )

            predicted = outputs.squeeze(-1)
            target = labels.squeeze(-1)

            error_ratio = torch.abs(predicted - target) / (target + 1e-6)
            total_error_ratios += error_ratio.mean(dim=0)
            
            total_error_trends += ((predicted - target) / (target + 1e-6)).mean(dim=0)

            batch_accuracies = (error_ratio < config.error_threshold).float().mean(dim=0)
            total_accuracies += batch_accuracies

            if is_positive is not None:
                batch_ud_accuracies = (is_positive == (predicted > 1)).float().mean(dim=0)
                total_ud_accuracies += batch_ud_accuracies

            total_loss += loss.item()
            batch_count += 1

    running_loss = total_loss / batch_count
    
    accuracies = (total_accuracies / batch_count).cpu().numpy() * 100
    error_ratios = (total_error_ratios / batch_count).cpu().numpy() * 100
    error_trends = (total_error_trends / batch_count).cpu().numpy() * 100
    
    running_accuracy_ud = (total_ud_accuracies / batch_count).cpu().numpy() * 100
    running_accuracy = accuracies.mean()
    
    return running_loss, running_accuracy, running_accuracy_ud, accuracies, error_ratios, error_trends

if __name__ == "__main__":
    start = time.time()
    trainfilenames = [
        # "data/testh.csv",
        "data/QQQ_1h_2023-08-02_2025-07-01.csv",
        # "data/test.csv",
        "data/QQQ_1d_2020-01-01_2025-08-01.csv"
    ]


    print("Start reading data")
    config.dim_head = config.dim_model // config.num_heads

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

    train_dataloader, validation_dataloader, test_dataloader = load_multiscale_stock_data(
        hourly_path=trainfilenames[0],
        daily_path=trainfilenames[1],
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