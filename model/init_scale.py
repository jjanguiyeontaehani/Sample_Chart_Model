"""Opt-in initialisation rescaling for the small Transformer heads (``scripts/vol_exp.TF``, ``scripts/grokking.TinyTF``).

Applied after the module's own default init; with the defaults (scale 1, no flags) nothing is touched, so existing runs
stay bit-identical. Expected attribute names: ``inp`` (input Linear / Embedding), ``pos`` (positional table),
``head`` (output Linear); encoder layers are found as ``nn.TransformerEncoderLayer`` modules.
"""
from __future__ import annotations

import math


def rescale_init(net, scale: float = 1.0, head_zero: bool = False, res_scale: bool = False, emb_std=None):
    """scale     : multiply every >=2-D weight except ``pos`` by ``scale`` (alpha; Omnigrok-style init scale).
    head_zero : zero the output head (weight and bias), so the initial forecast is the target mean / uniform.
    res_scale : multiply the residual-branch output projections (attention out_proj, FFN linear2) by
                1/sqrt(2 * n_layers) (GPT-2 style), n_layers = encoder-layer modules applied.
    emb_std   : re-draw the input projection / embedding weight and ``pos`` from N(0, emb_std)."""
    import torch
    import torch.nn as nn
    layers = [m for m in net.modules() if isinstance(m, nn.TransformerEncoderLayer)]
    with torch.no_grad():
        if scale != 1.0:
            for n, p in net.named_parameters():
                if p.dim() >= 2 and not n.split('.')[-1] == 'pos':
                    p.mul_(scale)
        if emb_std:
            nn.init.normal_(net.inp.weight, 0.0, emb_std)
            nn.init.normal_(net.pos, 0.0, emb_std)
        if res_scale and layers:
            f = 1.0 / math.sqrt(2 * len(layers))
            for m in layers:
                m.self_attn.out_proj.weight.mul_(f); m.linear2.weight.mul_(f)
        if head_zero:
            nn.init.zeros_(net.head.weight)
            if net.head.bias is not None:
                nn.init.zeros_(net.head.bias)
    return net


def weight_norm(net) -> float:
    """L2 norm of all parameters."""
    return float(sum((p.detach().float() ** 2).sum() for p in net.parameters()) ** 0.5)
