import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass, field

DEFAULT_FEATURE_COLS = [
    'log_return',            # log(close / prev_close)
    'open_close',            # open / close - 1
    'macd_close', 'macd_signal_close', 'macd_hist_close',   # MACD lines / close
    'sma_10_close', 'sma_20_close', 'sma_50_close',         # sma_k / close - 1
    'upper_band_close', 'lower_band_close',                 # band / close - 1
    'bollinger_width_close',                                # (upper - lower) / close
    'rsi_centered',          # rsi / 100 - 0.5
    'log_volume_z',          # rolling z-score of log(1 + volume)
]  # see preprocessing.AVAILABLE_FEATURES ('high_close', 'low_close' also available)


# daily price prediction model configuration
@dataclass
class ModelConfig:
    input_size: int = 13  # derived: len(feature_cols)
    input_feature_variants: int = 1
    window_size: int = 100
    # Sized to the data (~2-7k train windows per symbol): ~0.27M params instead of ~6.3M.
    dim_model: int = 128
    dim_ff: int = 256
    num_layers: int = 2
    num_heads: int = 4
    dropout: float = 0.2  # embedding + residual-branch dropout
    # Dropout on the (B, H, T, T) attention probabilities. 0 by default: on CPU it cost more
    # than the attention matmuls (RNG over T*T per head) and residual dropout still regularizes.
    attention_dropout: float = 0.0
    batch_size: int = 64
    reinit_percent: int = 0
    epoch: int = 100  # max epochs; early stopping usually ends training earlier
    # Prediction horizons (bars). The price head outputs one value per offset, in this order.
    future_offset: list = field(default_factory=lambda: [1, 3, 7, 14, 30])
    # Keep only the N-bar window with the largest volatility in val/test (0 = use the whole split)
    val_clip_range: int = 0
    # Stationary input features (names from preprocessing.AVAILABLE_FEATURES). Order = input column order.
    feature_cols: list = field(default_factory=lambda: list(DEFAULT_FEATURE_COLS))
    min_warmup_bars: int = 50  # leading rows dropped (indicator warm-up, never back-filled)
    volume_z_window: int = 50  # rolling window for log-volume z-score
    feature_clip: float = 10.0  # clip scaled features to +-this many train std (0 disables)
    normalize_targets: bool = True  # divide log-return targets by train-split std per offset
    # Triple-barrier labels (targets only). recompute_labels=True rebuilds them from close
    # via labels.py (ignores the CSV 'labels'/'tb_return' columns).
    recompute_labels: bool = True
    # "volatility": pt/sl = k * sigma_t * sqrt(barrier_horizon), sigma_t = rolling std of past
    # log returns (tb_vol_window bars ending at t). "fixed": tb_profit_take / tb_stop_loss.
    barrier_mode: str = "volatility"
    tb_vol_k_pt: float = 1.0
    tb_vol_k_sl: float = 1.0
    tb_vol_window: int = 50
    tb_profit_take: float = 0.05  # fixed mode only
    tb_stop_loss: float = 0.07  # fixed mode only
    error_threshold: float = 0.02
    # Optimizer: AdamW (no weight decay on norm weights / biases), step-based schedule.
    learning_rate: float = 3e-4
    min_learning_rate: float = 1e-5  # cosine floor / ReduceLROnPlateau min_lr
    weight_decay: float = 0.05
    lr_schedule: str = "cosine"  # "cosine" (linear warmup + cosine) | "plateau" | "constant"
    warmup_ratio: float = 0.05  # fraction of the planned optimizer steps used for linear warmup
    grad_clip_norm: float = 1.0  # 0 disables
    # Early stopping on the validation training objective (weighted multitask loss).
    early_stopping_patience: int = 15  # epochs without improvement; 0 disables
    early_stopping_min_delta: float = 0.0
    loss_weights: list = field(default_factory=lambda: [1.0, 1.0, 1.0])  # price, signal, change (all targets ~unit scale)
    # Signal-head class imbalance: ONE mechanism by default -> class-weighted CE
    # (focal_gamma=0) with sqrt inverse-frequency weights from the train split.
    # class_weight_mode: "sqrt_inv_freq" | "inv_freq" | "none"; signal_loss_weights overrides it.
    class_weight_mode: str = "sqrt_inv_freq"
    signal_loss_weights: list = None  # explicit [sell, hold, buy] weights
    focal_gamma: float = 0.0  # >0 turns the CE into a focal loss
    # Signal -> position. "val_f1": pick [sell, buy] probability thresholds on the val split
    # (macro F1); "val_return": maximize the val backtest net return; "none": keep
    # signal_thresholds as given (None = argmax). train.py writes the chosen values here.
    signal_threshold_mode: str = "val_f1"
    signal_thresholds: list = None
    pad_token_id: float = 0.0
    device: str = 'cuda' if torch.cuda.is_available() else 'cpu'
    seed: int = 218
    # Repeated runs: seeds seed, seed+1, ... and expanding walk-forward folds. Each run logs
    # val/test records; train.main also logs mean/std per metric (record_type="aggregate").
    num_seeds: int = 1
    walk_forward_folds: int = 1
    # Speed / debugging
    amp: str = "auto"  # "auto" = bf16 autocast on CUDA (if supported), off on CPU | "bf16" | "off"
    debug_checks: bool = False  # assert finite model outputs every forward (forces a GPU sync)
    # P1 evaluation & chronological split settings
    split_mode: str = "chronological"  # "chronological" (default) or "cross_symbol"
    split_ratios: tuple = (0.7, 0.15, 0.15)  # (train, val, test) for chronological split
    split_date_cutoffs: tuple = None  # optional (val_start_date, test_start_date); overrides split_ratios
    barrier_horizon: int = 15  # triple-barrier label horizon (bars); also part of the purge gap
    embargo_bars: int = 0  # extra embargo bars on top of mandatory purge gap
    transaction_cost: float = 0.0005  # per-trade (one-way) transaction cost for backtest (0.05%)
    metrics_log_path: str = "runs/metrics.jsonl"  # structured JSONL run log (None to disable)
    checkpoint_path: str = None  # if set, train_model saves a self-describing checkpoint here

    def __post_init__(self):
        if self.split_mode not in ("chronological", "cross_symbol"):
            raise ValueError(
                f"split_mode must be 'chronological' or 'cross_symbol', got {self.split_mode!r}"
            )
        self.future_offset = [int(k) for k in self.future_offset]
        if not self.future_offset or min(self.future_offset) <= 0:
            raise ValueError(f"future_offset must be positive integers, got {self.future_offset}")
        if self.future_offset != sorted(set(self.future_offset)):
            raise ValueError(f"future_offset must be strictly increasing, got {self.future_offset}")
        self.feature_cols = list(self.feature_cols)
        self.input_size = len(self.feature_cols)
        self.dim_head = self.dim_model // self.num_heads
        choices = {
            "barrier_mode": ("volatility", "fixed"),
            "lr_schedule": ("cosine", "plateau", "constant"),
            "class_weight_mode": ("sqrt_inv_freq", "inv_freq", "none"),
            "signal_threshold_mode": ("val_f1", "val_return", "none"),
            "amp": ("auto", "bf16", "off"),
        }
        for name, allowed in choices.items():
            if getattr(self, name) not in allowed:
                raise ValueError(f"{name} must be one of {allowed}, got {getattr(self, name)!r}")
        if self.signal_thresholds is not None:
            self.signal_thresholds = [float(t) for t in self.signal_thresholds]
            if len(self.signal_thresholds) != 2:
                raise ValueError("signal_thresholds must be [sell_threshold, buy_threshold]")
        if int(self.num_seeds) < 1 or int(self.walk_forward_folds) < 1:
            raise ValueError("num_seeds and walk_forward_folds must be >= 1")

class Conv1d(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0):
        super().__init__()
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)

    def forward(self, x):
        return self.conv(x.transpose(1, 2)).transpose(1, 2)
    
def precompute_freqs_cis(max_len: int, dim_head: int, device: str = 'cpu') -> torch.Tensor:
    freqs = torch.arange(0, dim_head // 2, dtype=torch.float32, device=device)
    freqs = 1.0 / (10000 ** (freqs / (dim_head // 2)))
    freqs = freqs.unsqueeze(0).unsqueeze(0)

    positions = torch.arange(max_len, dtype=torch.float32, device=device).unsqueeze(1)
    theta = positions * freqs

    freqs_cis = torch.polar(torch.ones_like(theta), theta)

    return freqs_cis


def apply_rotary_emb(x: torch.Tensor, freqs_cis: torch.Tensor) -> torch.Tensor:
    # x: (B, H, T, D) -- the layout produced by MultiHeadAttention (after transpose(1, 2)).
    # freqs_cis: (1, max_len, D/2). Rotation must be applied along the time axis T,
    # identically for every head.
    batch_size, num_heads, seq_len, dim_head = x.size()
    assert seq_len <= freqs_cis.size(1), (
        f"sequence length {seq_len} exceeds precomputed RoPE length {freqs_cis.size(1)}"
    )

    freqs_cis_reshaped = freqs_cis[:, :seq_len, :].unsqueeze(1)  # (1, 1, T, D/2), broadcast over B and H

    real = x[..., :dim_head // 2]
    imag = x[..., dim_head // 2:]

    x_complex = torch.view_as_complex(torch.stack((real, imag), dim=-1))

    x_rotated_complex = x_complex * freqs_cis_reshaped

    x_rotated_real = x_rotated_complex.real
    x_rotated_imag = x_rotated_complex.imag

    return torch.cat((x_rotated_real, x_rotated_imag), dim=-1)
    
class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor):
        return F.rms_norm(x, (self.dim,), self.weight, self.eps)

class MultiHeadAttention(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        assert config.dim_model % config.num_heads == 0, "dim_model must be divisible by num_heads"
        
        self.num_heads = config.num_heads
        self.dim_model = config.dim_model
        self.dim_head = config.dim_head

        self.qkv_proj = nn.Linear(config.dim_model, config.dim_model * 3)
        self.out_proj = nn.Linear(config.dim_model, config.dim_model)
        self.dropout = nn.Dropout(getattr(config, "attention_dropout", config.dropout))

    def forward(self, x, freqs_cis, mask=None):
        """``mask``: optional bool tensor broadcastable to (B, H, T, T); True = masked out
        (same convention as ``create_attention_mask``)."""
        batch_size, seq_len, _ = x.size()

        xqkv = self.qkv_proj(x).chunk(3, dim=-1)
        xq, xk, xv = map(lambda t: t.view(batch_size, seq_len, self.num_heads, self.dim_head).transpose(1, 2), xqkv)

        q = apply_rotary_emb(xq, freqs_cis)
        k = apply_rotary_emb(xk, freqs_cis)

        # SDPA: scale defaults to dim_head ** -0.5; a bool attn_mask means True = attend,
        # hence the inversion. Dropout is applied to the attention probabilities as before.
        out = F.scaled_dot_product_attention(
            q, k, xv,
            attn_mask=None if mask is None else ~mask,
            dropout_p=self.dropout.p if self.training else 0.0,
        )
        out = out.transpose(1, 2).contiguous().view(batch_size, seq_len, self.dim_model)

        return self.out_proj(out)

# class MultiLayerPerceptron(nn.Module):
#     def __init__(self, config):
#         super().__init__()
#         self.config = config
#         self.gate_proj = nn.Linear(config.dim_model, config.dim_ff, bias=True)
#         self.up_proj = nn.Linear(config.dim_model, config.dim_ff, bias=True)
#         self.down_proj = nn.Linear(config.dim_ff, config.dim_model, bias=True)
#         self.silu = nn.SiLU()

#     def forward(self, x):
#         down_proj = self.down_proj(self.silu(self.gate_proj(x)) * self.up_proj(x))
#         return down_proj
    
class TransformerLayer(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.attention = MultiHeadAttention(config)
        self.feed_forward = nn.Sequential(
            nn.Linear(config.dim_model, config.dim_ff),
            nn.GELU(),
            nn.Linear(config.dim_ff, config.dim_model)
        )

        self.input_layernorm = RMSNorm(config.dim_model, eps=1e-6)
        self.post_attention_layernorm = RMSNorm(config.dim_model, eps=1e-6)

        self.peri_norm1 = RMSNorm(config.dim_model, eps=1e-6)
        self.peri_norm2 = RMSNorm(config.dim_model, eps=1e-6)
        
        self.residual_multiplier = 1.0

        self.dropout1 = nn.Dropout(config.dropout)
        self.dropout2 = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor, freqs_cis: torch.Tensor, mask: torch.Tensor = None):
        residual = x
        norm_x_for_attention = self.input_layernorm(x)

        attn_out = self.attention(norm_x_for_attention, freqs_cis=freqs_cis, mask=mask)
        attn_out = self.peri_norm1(attn_out)
        
        x = residual + self.dropout1(attn_out) * self.residual_multiplier
        residual = x
        
        norm_x_for_mlp = self.post_attention_layernorm(x)
        ff_out = self.feed_forward(norm_x_for_mlp)
        ff_out = self.peri_norm2(ff_out)
            
        x = residual + self.dropout2(ff_out) * self.residual_multiplier
        
        return x
    

class TransformerModel(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.max_len = config.window_size * config.input_feature_variants
        self.dim_head = config.dim_head
        self.input_size = config.input_size
        self.layer_count = config.num_layers
        self.debug_checks = bool(getattr(config, "debug_checks", False))

        self.conv1d = Conv1d(config.input_size, config.dim_model, kernel_size=3, padding=1)
        self.embedding_dropout = nn.Dropout(config.dropout)

        # Independent weights per layer. NOTE: this renames state_dict keys from
        # "layer.*" (one shared layer) to "layers.{i}.*", so checkpoints saved before
        # this change cannot be loaded with load_state_dict (and the RoPE fix changes
        # the function anyway) -- retrain instead.
        self.layers = nn.ModuleList([TransformerLayer(config) for _ in range(config.num_layers)])

        self.norm = RMSNorm(config.dim_model, eps=1e-6)
        # price head: normalized log return log(close[t+k]/close[t]) / std_k for k in future_offset
        self.output_projection = nn.Linear(config.dim_model, len(config.future_offset))
        self.output_signal = nn.Linear(config.dim_model, 3)
        # change head: normalized log(tb_return) (triple-barrier outcome); plain linear, unclamped
        self.output_change = nn.Linear(config.dim_model, 1)

        self._init_parameters()

    def _init_parameters(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_normal_(p)
        
        nn.init.xavier_uniform_(self.output_projection.weight)
        if self.output_projection.bias is not None:
            nn.init.zeros_(self.output_projection.bias)
        
    def forward(self, x, freqs_cis=None, attention_mask=None):
        # x: (B, T, F) hourly window, or a list whose first element is that tensor (legacy
        # [hourly, daily] input; anything after the first element is ignored).
        if isinstance(x, (list, tuple)):
            x = x[0]
        if freqs_cis is None:
            freqs_cis = precompute_freqs_cis(self.max_len, self.dim_head, device=x.device)

        x = self.conv1d(x)

        x = self.embedding_dropout(x)

        for layer in self.layers:
            x = layer(x, freqs_cis=freqs_cis, mask=attention_mask)

        x = self.norm(x)
        last_hidden = x[:, -1, :]            # (B, D)
        # Plain linear heads (no exp / clamp): outputs live in normalized log-return space.
        # Use Preprocessor.denormalize_price / denormalize_change and exp() for price ratios.
        predicted_prices = self.output_projection(last_hidden)  # (B, K)

        predicted_signals = self.output_signal(last_hidden)

        predicted_changes = self.output_change(last_hidden).squeeze(-1)  # (B,)

        if self.debug_checks:  # off by default: each check is a host-device sync
            for name, t in (("price", predicted_prices), ("signal", predicted_signals), ("change", predicted_changes)):
                assert torch.isfinite(t).all(), f"non-finite {name} head output"

        return predicted_prices, predicted_signals, predicted_changes

def create_attention_mask(input, pad_token_id=0):
    B, T, D = input.shape

    is_pad = (input == pad_token_id).all(dim=-1)
    padding_mask = is_pad.unsqueeze(1).unsqueeze(2)

    causal_mask = torch.triu(
        torch.ones((T, T), dtype=torch.bool, device=input.device),
        diagonal=1
    ).unsqueeze(0).unsqueeze(0)

    combined_mask = torch.logical_or(padding_mask, causal_mask)

    return combined_mask

class FocalLoss(nn.Module):
    """Multi-class focal loss. ``alpha``: optional per-class weight tensor (None = unweighted)."""

    def __init__(self, alpha=None, gamma=2.0, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = float(gamma)
        self.reduction = reduction

    def forward(self, input, target):
        ce_loss = F.cross_entropy(input, target, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = ((1 - pt) ** self.gamma) * ce_loss

        if self.alpha is not None:
            alpha = torch.as_tensor(self.alpha, dtype=focal_loss.dtype, device=focal_loss.device)
            focal_loss = alpha[target] * focal_loss

        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss


# ---------------------------------------------------------------------------
# Config files: defaults live in ModelConfig; experiments override them from a file
# (configs/*.toml or *.json) and/or CLI `--set key=value`. See configs/default.toml.
# ---------------------------------------------------------------------------
def load_config(path=None, overrides=None) -> ModelConfig:
    """Build a ModelConfig: dataclass defaults < config file < ``overrides`` dict.

    ``path`` is a .toml or .json file with a flat table of ModelConfig fields (a
    ``[model]`` table is also accepted). Unknown keys raise ValueError (typo guard).
    """
    import dataclasses
    import json
    import os

    values = {}
    if path:
        ext = os.path.splitext(str(path))[1].lower()
        if ext == ".toml":
            import tomllib
            with open(path, "rb") as f:
                values = tomllib.load(f)
        elif ext == ".json":
            with open(path, "r", encoding="utf-8") as f:
                values = json.load(f)
        else:
            raise ValueError(f"config file must be .toml or .json, got {path!r}")
        if isinstance(values.get("model"), dict):
            values = values["model"]
    values = {**values, **(overrides or {})}
    valid = {f.name for f in dataclasses.fields(ModelConfig) if f.init}
    unknown = sorted(set(values) - valid)
    if unknown:
        raise ValueError(f"unknown config field(s) {unknown}; valid fields: {sorted(valid)}")
    for key in ("split_ratios", "split_date_cutoffs"):
        if isinstance(values.get(key), list):
            values[key] = tuple(values[key])
    return ModelConfig(**values)
