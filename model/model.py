import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass, field

# daily price prediction model configuration
@dataclass
class ModelConfig:
    input_size: int = 14
    input_feature_variants: int = 1
    window_size: int = 100
    dim_model: int = 512
    dim_ff: int = 1024
    num_layers: int = 3 # 6
    num_heads: int = 4 # 8
    dropout: float = 0.15
    batch_size: int = 64
    reinit_percent: int = 0
    epoch: int = 200
    # future_offset: list = field(default_factory=lambda: [1])  # [1, 7, 14, 30]
    # future_offset: list = field(default_factory=lambda: [1, 2, 3, 4,5,6,7,8,9,10])
    future_offset: list = field(default_factory=lambda: [1, 7, 14, 30, 60, 90, 120, 150, 180])
    # val_clip_range: int = 400
    val_clip_range: int = 0
    feature_cols: list = field(default_factory=lambda: [
        'open', 'close',
        'volume',
        'macd', 'signal_line', 'macd_hist',
        'sma_10', 'sma_20', 'sma_50',
        'upper_band', 'lower_band', 'bollinger_width',
        'rsi'
        ])
    target_cols: list = field(default_factory=lambda: [
        'close',
        'labels', 'tb_return'
    ])
    error_threshold: float = 0.02
    learning_rate: float = 0.002
    # best for lr : [0.002, ]
    min_learning_rate: float = 0.0000000001
    loss_weights: list = field(default_factory=lambda: [1, 0.00000001, 1])  # weights for price, signal, change losses
    signal_loss_weights: list = field(default_factory=lambda: [35,1,19]) # weights for sell, hold, buy signals
    pad_token_id: float = 0.0
    device: str = 'cuda' if torch.cuda.is_available() else 'cpu'
    seed: int = 218
    # P1 evaluation & chronological split settings
    split_mode: str = "chronological"  # "chronological" (default) or "cross_symbol"
    split_ratios: tuple = (0.7, 0.15, 0.15)  # (train, val, test) for chronological split
    split_date_cutoffs: tuple = None  # optional (val_start_date, test_start_date); overrides split_ratios
    barrier_horizon: int = 15  # triple-barrier label horizon (bars) included in purge gap
    embargo_bars: int = 0  # extra embargo bars on top of mandatory purge gap
    transaction_cost: float = 0.0005  # per-trade (one-way) transaction cost for backtest (0.05%)
    metrics_log_path: str = "runs/metrics.jsonl"  # structured JSONL run log (None to disable)

    def __post_init__(self):
        if self.split_mode not in ("chronological", "cross_symbol"):
            raise ValueError(
                f"split_mode must be 'chronological' or 'cross_symbol', got {self.split_mode!r}"
            )
        self.all_cols = self.feature_cols.copy()
        for col in self.target_cols:
            if col not in self.all_cols:
                self.all_cols.append(col)

        total_weight = sum(self.signal_loss_weights)
        self.signal_loss_weights = [w / total_weight / 10 for w in self.signal_loss_weights]

        self.input_size = len(self.feature_cols) + 1
        self.dim_head = self.dim_model // self.num_heads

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
        self.scale = self.dim_head ** -0.5

        self.qkv_proj = nn.Linear(config.dim_model, config.dim_model * 3)
        self.out_proj = nn.Linear(config.dim_model, config.dim_model)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x, freqs_cis, mask=None):
        batch_size, seq_len, _ = x.size()
        
        xqkv = self.qkv_proj(x).chunk(3, dim=-1)
        xq, xk, xv = map(lambda t: t.view(batch_size, seq_len, self.num_heads, self.dim_head).transpose(1, 2), xqkv)

        q = apply_rotary_emb(xq, freqs_cis)
        k = apply_rotary_emb(xk, freqs_cis)

        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale

        if mask is not None:
            scores = scores.masked_fill(mask, float('-inf'))

        scores = F.softmax(scores, dim=-1)

        assert not torch.isnan(scores).any(), "scores has NaN"
        assert not torch.isinf(scores).any(), "scores has Inf"

        scores = self.dropout(scores)
        
        out = torch.matmul(scores, xv)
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

        self.conv1d = Conv1d(config.input_size, config.dim_model, kernel_size=3, padding=1)
        # self.conv1ds = nn.ModuleList([
        #     Conv1d(config.input_size, config.dim_model, kernel_size=3, padding=1) for _ in range(config.input_feature_variants)
        # ])
        # self.concat_projection = nn.Sequential(
        #     nn.Linear(config.dim_model * config.input_feature_variants, config.dim_model),
        #     nn.GELU(),
        #     nn.Dropout(config.dropout)
        # )
        self.embedding_dropout = nn.Dropout(config.dropout)

        # Independent weights per layer. NOTE: this renames state_dict keys from
        # "layer.*" (one shared layer) to "layers.{i}.*", so checkpoints saved before
        # this change cannot be loaded with load_state_dict (and the RoPE fix changes
        # the function anyway) -- retrain instead.
        self.layers = nn.ModuleList([TransformerLayer(config) for _ in range(config.num_layers)])

        self.norm = RMSNorm(config.dim_model, eps=1e-6)
        self.output_projection = nn.Linear(config.dim_model, max(config.future_offset))
        self.output_signal = nn.Linear(config.dim_model, 3)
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
        if freqs_cis is None:
            freqs_cis = precompute_freqs_cis(self.max_len, self.dim_head, device=x[0].device)

        x = self.conv1d(x[0])

        # x_all = []
        # # x is list of tensors for each feature variant
        # for i, sub_x in enumerate(x):
        #     x_all.append(self.conv1ds[i](sub_x))
        # x = torch.cat(x_all, dim=-1)
        # x = self.concat_projection(x)
        
        x = self.embedding_dropout(x)

        for layer in self.layers:
            x = layer(x, freqs_cis=freqs_cis, mask=attention_mask)

        x = self.norm(x)
        last_hidden = x[:, -1, :]            # (B, D)
        log_return = self.output_projection(last_hidden).squeeze(-1)  # (B,)

        predicted_prices = torch.exp(log_return)
        predicted_prices = torch.clamp(predicted_prices, min=0.3, max=2.0)

        predicted_signals = self.output_signal(last_hidden)

        predicted_changes = self.output_change(last_hidden).squeeze(-1)
        predicted_changes = torch.clamp(predicted_changes, min=-1.0, max=1.0)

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
    def __init__(self, alpha=None, gamma=10, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, input, target):
        if self.alpha is not None:
            weights = self.alpha[target]

        ce_loss = F.cross_entropy(input, target, reduction='none')
        
        pt = torch.exp(-ce_loss)
        
        focal_loss = weights * ((1 - pt) ** self.gamma) * ce_loss

        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss