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
    # Batches per optimizer step: 1 = per batch (default); K = accumulate K batches (mean grad);
    # "epoch" = one accumulated full-epoch step per epoch. The LR schedule counts optimizer steps.
    grad_accum: object = 1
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
    # (macro F1); "val_return": maximize the val backtest net return; "val_sharpe": maximize the val
    # backtest Sharpe (config.backtest_execution / backtest_hold); "none": keep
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
    # Signal backtest (evaluate.signal_backtest). "next_open": decide at the close of bar t, trade at the
    # open of bar t+1 (realistic, default); "same_close": legacy, trade at the close of the signal bar.
    # backtest_hold "signal": buy enters / sell exits / hold keeps; "barrier": a buy holds for
    # barrier_horizon bars then exits (the triple-barrier label's vertical barrier), sells ignored.
    backtest_execution: str = "next_open"
    backtest_hold: str = "signal"
    # Threshold selection robustness: split the val split into this many contiguous blocks, pick the
    # best [sell, buy] per block and use the per-coordinate median (1 = one optimum on the whole val).
    signal_threshold_blocks: int = 1
    metrics_log_path: str = "runs/metrics.jsonl"  # structured JSONL run log (None to disable)
    checkpoint_path: str = None  # if set, train_model saves a self-describing checkpoint here
    # Causal architecture (checkpoint format 3). Attention is always causal and the input
    # embedding only looks back, so the output at position t depends on bars <= t only.
    # dense_loss: train every head at every window position t (targets t -> t+k inside the
    # split slice, masked otherwise); evaluation / predict / val objective use the last position.
    dense_loss: bool = True
    min_context: int = 16  # dense loss skips window positions (bar index) < this; last position always kept
    dense_weighting: str = "uniform"  # "uniform" | "linear" (weight ~ position + 1: later positions count more)
    # Patch tokens: groups of patch_len consecutive bars -> one token (Linear), aligned so the
    # last token ends at the decision bar. 1 = one token per bar with a causal Conv1d(k=3).
    patch_len: int = 1
    # Symbol embedding: vocab (ticker keys, preprocessing.symbol_key) is built from the train
    # split by train.load_multiscale_stock_data and stored here / in the checkpoint.
    # Index 0 = UNK (unknown symbol); symbol_dropout = prob. of replacing the id by UNK in
    # training so UNK learns a generic embedding.
    use_symbol_embedding: bool = True
    symbol_vocab: list = None
    symbol_dropout: float = 0.1
    # Calendar embeddings from bar timestamps (known in advance): session bar index
    # (bar number within the day, clipped to 23), day of week, log1p(hours since previous bar).
    use_time_features: bool = True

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
            "signal_threshold_mode": ("val_f1", "val_return", "val_sharpe", "none"),
            "backtest_execution": ("next_open", "same_close"),
            "backtest_hold": ("signal", "barrier"),
            "amp": ("auto", "bf16", "off"),
            "dense_weighting": ("uniform", "linear"),
        }
        for name, allowed in choices.items():
            if getattr(self, name) not in allowed:
                raise ValueError(f"{name} must be one of {allowed}, got {getattr(self, name)!r}")
        if self.signal_thresholds is not None:
            self.signal_thresholds = [float(t) for t in self.signal_thresholds]
            if len(self.signal_thresholds) != 2:
                raise ValueError("signal_thresholds must be [sell_threshold, buy_threshold]")
        if int(self.signal_threshold_blocks) < 1:
            raise ValueError("signal_threshold_blocks must be >= 1")
        if int(self.num_seeds) < 1 or int(self.walk_forward_folds) < 1:
            raise ValueError("num_seeds and walk_forward_folds must be >= 1")
        self.patch_len = int(self.patch_len)
        if self.patch_len < 1 or self.window_size % self.patch_len != 0:
            raise ValueError(f"patch_len must be >= 1 and divide window_size={self.window_size}, got {self.patch_len}")
        self.min_context = max(0, int(self.min_context))
        if self.symbol_vocab is not None:
            self.symbol_vocab = [str(s) for s in self.symbol_vocab]
            if len(set(self.symbol_vocab)) != len(self.symbol_vocab):
                raise ValueError(f"symbol_vocab has duplicates: {self.symbol_vocab}")

class Conv1d(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0):
        super().__init__()
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)

    def forward(self, x):
        return self.conv(x.transpose(1, 2)).transpose(1, 2)


class CausalConv1d(nn.Module):
    """Conv1d over time with left padding only: output t sees inputs t-k+1 .. t (never t+1..)."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3):
        super().__init__()
        self.left_pad = int(kernel_size) - 1
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size, padding=0)

    def forward(self, x):  # (B, T, C_in) -> (B, T, C_out)
        x = F.pad(x.transpose(1, 2), (self.left_pad, 0))
        return self.conv(x).transpose(1, 2)


# calendar tensor layout (B, T, CALENDAR_DIM): [session bar index, day of week, log1p(gap hours)]
CALENDAR_DIM = 3
NUM_SESSION_SLOTS = 24
NUM_WEEKDAYS = 7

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

    orig_dtype = x.dtype
    x = x.float()  # view_as_complex rejects bf16 (autocast); rotate in fp32 and cast back
    real = x[..., :dim_head // 2]
    imag = x[..., dim_head // 2:]

    x_complex = torch.view_as_complex(torch.stack((real, imag), dim=-1))

    x_rotated_complex = x_complex * freqs_cis_reshaped

    x_rotated_real = x_rotated_complex.real
    x_rotated_imag = x_rotated_complex.imag

    return torch.cat((x_rotated_real, x_rotated_imag), dim=-1).to(orig_dtype)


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
        (same convention as ``create_attention_mask``, which already includes the causal part).
        Without a mask attention is causal (``is_causal=True``): position t attends to <= t."""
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
            is_causal=mask is None,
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
    """Causal Transformer over a window of bars.

    Position t only sees bars <= t (left-padded causal conv or causal patches + causal
    attention), so the heads can be trained at every position (``all_positions=True``,
    dense loss) while evaluation / predict read the last position (default).
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.max_len = config.window_size * config.input_feature_variants
        self.dim_head = config.dim_head
        self.input_size = config.input_size
        self.layer_count = config.num_layers
        self.debug_checks = bool(getattr(config, "debug_checks", False))
        self.patch_len = int(getattr(config, "patch_len", 1))

        if self.patch_len == 1:
            # attribute name kept ("conv1d.conv.weight"): weight decay groups key on it
            self.conv1d = CausalConv1d(config.input_size, config.dim_model, kernel_size=3)
        else:
            # non-overlapping patches of patch_len bars, last patch ends at the decision bar
            self.patch_proj = nn.Linear(config.input_size * self.patch_len, config.dim_model)
        # symbol vocab: index 0 = UNK, i + 1 = config.symbol_vocab[i]
        self.num_symbols = len(getattr(config, "symbol_vocab", None) or []) + 1
        self.symbol_dropout = float(getattr(config, "symbol_dropout", 0.0))
        self.symbol_embedding = (
            nn.Embedding(self.num_symbols, config.dim_model)
            if getattr(config, "use_symbol_embedding", False) else None
        )
        self.use_time_features = bool(getattr(config, "use_time_features", False))
        if self.use_time_features:
            self.session_embedding = nn.Embedding(NUM_SESSION_SLOTS, config.dim_model)
            self.weekday_embedding = nn.Embedding(NUM_WEEKDAYS, config.dim_model)
            self.gap_proj = nn.Linear(1, config.dim_model)
        self.embedding_dropout = nn.Dropout(config.dropout)

        # Independent weights per layer ("layers.{i}.*").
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
        # additive context embeddings start small so they do not swamp the feature embedding
        tables = [self.symbol_embedding] if self.symbol_embedding is not None else []
        if self.use_time_features:
            tables += [self.session_embedding, self.weekday_embedding]
            nn.init.normal_(self.gap_proj.weight, std=0.02)
            nn.init.zeros_(self.gap_proj.bias)
        for emb in tables:
            nn.init.normal_(emb.weight, std=0.02)

    def embed(self, x, symbol_ids=None, calendar=None):
        """(B, T, F) bars -> (B, T', D) tokens, T' = T / patch_len (before dropout / layers)."""
        b, t, f = x.shape
        if self.patch_len == 1:
            h = self.conv1d(x)
        else:
            if t % self.patch_len:
                raise ValueError(f"window length {t} is not a multiple of patch_len={self.patch_len}")
            h = self.patch_proj(x.reshape(b, t // self.patch_len, self.patch_len * f))
            if calendar is not None:
                calendar = calendar[:, self.patch_len - 1::self.patch_len]  # patch-end bar
        if self.symbol_embedding is not None:
            if symbol_ids is None:
                ids = torch.zeros(b, dtype=torch.long, device=x.device)
            else:
                ids = symbol_ids.to(device=x.device, dtype=torch.long).reshape(b)
                # ids outside this model's vocab (e.g. model built before the vocab) -> UNK
                ids = torch.where((ids >= 0) & (ids < self.num_symbols), ids, torch.zeros_like(ids))
            if self.training and self.symbol_dropout > 0:
                drop = torch.rand(b, device=x.device) < self.symbol_dropout
                ids = ids.masked_fill(drop, 0)
            h = h + self.symbol_embedding(ids)[:, None, :]
        if self.use_time_features:
            if calendar is None:  # synthetic batches without timestamps: slot 0, Monday, no gap
                calendar = torch.zeros(b, h.shape[1], CALENDAR_DIM, device=x.device, dtype=h.dtype)
            calendar = calendar.to(device=x.device)
            session = calendar[..., 0].long().clamp(0, NUM_SESSION_SLOTS - 1)
            weekday = calendar[..., 1].long().clamp(0, NUM_WEEKDAYS - 1)
            gap = calendar[..., 2:3].to(h.dtype)
            h = h + self.session_embedding(session) + self.weekday_embedding(weekday) + self.gap_proj(gap)
        return h

    def forward(self, x, freqs_cis=None, attention_mask=None, symbol_ids=None, calendar=None,
                all_positions=False):
        """``x``: (B, T, F) window, or a list whose first element is that tensor (legacy
        [hourly, daily] input; anything after the first element is ignored).
        ``symbol_ids``: (B,) vocab ids (None = UNK). ``calendar``: (B, T, 3) from
        ``preprocessing.calendar_features`` (None = zeros).
        Returns ``(price (B, K), signal (B, 3), change (B,))`` for the last position, or with
        ``all_positions=True`` ``(B, T', K), (B, T', 3), (B, T')`` for every token.
        """
        if isinstance(x, (list, tuple)):
            x = x[0]
        if freqs_cis is None:
            freqs_cis = precompute_freqs_cis(self.max_len, self.dim_head, device=x.device)

        x = self.embed(x, symbol_ids=symbol_ids, calendar=calendar)
        x = self.embedding_dropout(x)

        for layer in self.layers:
            x = layer(x, freqs_cis=freqs_cis, mask=attention_mask)

        x = self.norm(x)
        h = x if all_positions else x[:, -1, :]  # (B, T', D) or (B, D)
        # Plain linear heads (no exp / clamp): outputs live in normalized log-return space.
        # Use Preprocessor.denormalize_price / denormalize_change and exp() for price ratios.
        predicted_prices = self.output_projection(h)
        predicted_signals = self.output_signal(h)
        predicted_changes = self.output_change(h).squeeze(-1)

        if self.debug_checks:  # off by default: each check is a host-device sync
            for name, t in (("price", predicted_prices), ("signal", predicted_signals), ("change", predicted_changes)):
                assert torch.isfinite(t).all(), f"non-finite {name} head output"

        return predicted_prices, predicted_signals, predicted_changes


_ACCEPTS_CONTEXT = {}


def model_context_kwargs(model, batch, device):
    """Extra forward kwargs (``symbol_ids``, ``calendar``) found in ``batch``.

    Passed only to models whose ``forward`` accepts them (test doubles with the old
    ``forward(x, freqs_cis, attention_mask)`` signature keep working).
    """
    import inspect

    key = type(model)
    if key not in _ACCEPTS_CONTEXT:
        params = inspect.signature(model.forward).parameters
        var_kw = any(p.kind == p.VAR_KEYWORD for p in params.values())
        _ACCEPTS_CONTEXT[key] = {n for n in ("symbol_ids", "calendar") if var_kw or n in params}
    accepted = _ACCEPTS_CONTEXT[key]
    kwargs = {}
    if "symbol_ids" in accepted and batch.get("symbol") is not None:
        kwargs["symbol_ids"] = batch["symbol"].to(device, non_blocking=True)
    if "calendar" in accepted and batch.get("calendar") is not None:
        kwargs["calendar"] = batch["calendar"].to(device, dtype=torch.float32, non_blocking=True)
    return kwargs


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

    def forward(self, input, target, sample_weight=None):
        """``sample_weight``: optional (N,) non-negative weights (0 = masked out); the result
        is then ``sum(w * loss) / sum(w)`` (equals the plain mean for all-ones weights)."""
        ce_loss = F.cross_entropy(input, target, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = ((1 - pt) ** self.gamma) * ce_loss

        if self.alpha is not None:
            alpha = torch.as_tensor(self.alpha, dtype=focal_loss.dtype, device=focal_loss.device)
            focal_loss = alpha[target] * focal_loss

        if sample_weight is not None:
            sample_weight = sample_weight.to(focal_loss.dtype)
            return (focal_loss * sample_weight).sum() / sample_weight.sum().clamp_min(1e-12)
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
