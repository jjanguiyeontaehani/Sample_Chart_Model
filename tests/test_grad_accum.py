"""grad_accum (1 | K | "epoch"): accumulated gradient = full-batch mean gradient, optimizer steps per epoch, and the
LR schedule counted per optimizer step -- for model/train.train_model and scripts/vol_exp.TF (CPU, tiny models)."""
import copy
import importlib.util
import math
import os
import sys

import numpy as np
import pytest
import torch
from torch.optim.optimizer import register_optimizer_step_post_hook, register_optimizer_step_pre_hook

import train
from model import TransformerModel, precompute_freqs_cis
from test_train_step import make_batches

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(ROOT, 'model'))
from window_gather import WindowGather  # noqa: E402


def _hooked(fn, pre=None, post=None):
    hs = []
    if pre:
        hs.append(register_optimizer_step_pre_hook(pre))
    if post:
        hs.append(register_optimizer_step_post_hook(post))
    try:
        return fn()
    finally:
        for h in hs:
            h.remove()


# ----------------------------------------------------------------------------- model/train.py

def test_resolve_grad_accum_and_steps():
    assert train.resolve_grad_accum(1, 10) == 1
    assert train.resolve_grad_accum("epoch", 10) == 10
    assert train.resolve_grad_accum("4", 10) == 4
    assert train.resolve_grad_accum(64, 10) == 10
    assert train.optimizer_steps_per_epoch(10, 4) == 3
    assert train.optimizer_steps_per_epoch(10, 10) == 1
    assert train.optimizer_steps_per_epoch(10, 1) == 10


@pytest.mark.parametrize("accum,expected_per_epoch", [(1, 5), (2, 3), ("epoch", 1)])
def test_train_model_step_count(tiny_config, accum, expected_per_epoch):
    cfg = copy.copy(tiny_config); cfg.epoch = 2; cfg.grad_accum = accum; cfg.early_stopping_patience = 0
    model = TransformerModel(cfg)
    batches = make_batches(cfg, n_batches=5)
    steps = []
    out = _hooked(lambda: train.train_model(model, batches, batches[:1], batches[:1], cfg, writer=None),
                  post=lambda o, a, k: steps.append(1))
    info = out[-1]
    assert len(steps) == expected_per_epoch * cfg.epoch
    assert info["optimizer_steps"] == len(steps) and info["steps_per_epoch"] == expected_per_epoch


def _items(cfg, n):
    n_out = len(cfg.future_offset)
    return [(torch.rand(cfg.window_size, cfg.input_size) + 0.5, torch.randn(n_out),
             torch.tensor([-1.0, 0.0, 1.0][k % 3]), torch.randn(())) for k in range(n)]


def test_train_model_epoch_accum_grad_equals_full_batch_grad(tiny_config):
    cfg = copy.copy(tiny_config)
    cfg.grad_accum = "epoch"; cfg.grad_clip_norm = 0.0; cfg.class_weight_mode = "none"; cfg.epoch = 1
    torch.manual_seed(0)
    model = TransformerModel(cfg)
    ref = copy.deepcopy(model)
    items = _items(cfg, 16)
    batches = [train.collate_fn_global(items[i:i + 4], cfg) for i in range(0, 16, 4)]   # 4 equal batches
    full = train.collate_fn_global(items, cfg)
    grads = {}

    def pre(opt, a, k):
        if not grads:
            grads.update({n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None})

    _hooked(lambda: train.train_model(model, batches, batches[:1], batches[:1], cfg, writer=None), pre=pre)
    ref.train()
    freqs = precompute_freqs_cis(cfg.window_size, cfg.dim_head, device=cfg.device)
    loss_fn = train.build_signal_loss(cfg, train.Preprocessor.identity(cfg))
    losses, _ = train.compute_losses(ref, full, freqs, cfg, loss_fn)
    losses[0].backward()
    ref_g = {n: p.grad for n, p in ref.named_parameters() if p.grad is not None}
    assert ref_g and grads.keys() == ref_g.keys()
    for n, g in ref_g.items():
        torch.testing.assert_close(grads[n], g, rtol=1e-4, atol=1e-6)


def test_train_model_lr_schedule_counts_optimizer_steps(tiny_config):
    cfg = copy.copy(tiny_config)
    cfg.epoch = 4; cfg.grad_accum = 2; cfg.lr_schedule = "cosine"; cfg.warmup_ratio = 0.25
    cfg.early_stopping_patience = 0
    model = TransformerModel(cfg)
    batches = make_batches(cfg, n_batches=3)   # 2 steps / epoch -> 8 planned steps, warmup 2
    lrs = []
    _hooked(lambda: train.train_model(model, batches, batches[:1], batches[:1], cfg, writer=None),
            pre=lambda o, a, k: lrs.append(o.param_groups[0]["lr"]))
    total, wu = 8, 2
    mr = cfg.min_learning_rate / cfg.learning_rate
    want = [cfg.learning_rate * train.lr_multiplier(s, total, wu, mr) for s in range(total)]
    np.testing.assert_allclose(lrs, want, rtol=1e-9)


# ----------------------------------------------------------------------------- scripts/vol_exp.TF

def _vol_exp():
    spec = importlib.util.spec_from_file_location('vol_exp', os.path.join(ROOT, 'scripts', 'vol_exp.py'))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


V = _vol_exp()
W = 8


def _setup():
    rng = np.random.default_rng(0)
    X = [rng.normal(size=(60, 5)).astype(np.float32) for _ in range(3)]
    G = WindowGather(X, W)
    st_tr = G.starts([(i, W, 40) for i in range(3)]); st_va = G.starts([(i, 40, 60) for i in range(3)])
    return G, st_tr, rng.normal(size=(len(st_tr), 2)), st_va, rng.normal(size=(len(st_va), 2))


def _tf():
    return V.TF(5, 2, 'vol', W=W, d=16, layers=1, heads=2, drop=0.0, seed=0, dev='cpu')


def _first_step_grads(accum, bs):
    G, st_tr, ytr, st_va, yva = _setup()
    m = _tf(); grads = {}

    def pre(opt, a, k):
        if not grads:
            grads.update({n: p.grad.detach().clone() for n, p in m.net.named_parameters() if p.grad is not None})
    _hooked(lambda: m.fit(G, st_tr, ytr, st_va, yva, epochs=1, patience=5, lr=1e-3, bs=bs, grad_accum=accum),
            pre=pre)
    return grads, m


def test_tf_epoch_accum_grad_equals_full_batch_grad():
    # 96 train samples; bs 20 -> 5 unequal batches (20,20,20,20,16): sample weighting keeps it exact
    g_acc, m = _first_step_grads('epoch', 20)
    assert m.steps_per_epoch == 1 and m.n_steps == 1
    g_full, m1 = _first_step_grads(1, 10_000)   # one batch holding every sample, same init
    assert m1.steps_per_epoch == 1
    assert g_acc and g_acc.keys() == g_full.keys()
    for n in g_full:
        torch.testing.assert_close(g_acc[n], g_full[n], rtol=1e-4, atol=1e-6)


def test_tf_k_accum_grad_equals_group_grad():
    # K=2, bs 20: first step = samples of batches 0-1 (40 samples); compare with bs 40, K=1, same permutation
    g_acc, m = _first_step_grads(2, 20)
    g_ref, _ = _first_step_grads(1, 40)
    for n in g_ref:
        torch.testing.assert_close(g_acc[n], g_ref[n], rtol=1e-4, atol=1e-6)


@pytest.mark.parametrize("accum,per_epoch", [(1, 5), (2, 3), (4, 2), ('epoch', 1), (64, 1)])
def test_tf_step_count(accum, per_epoch):
    G, st_tr, ytr, st_va, yva = _setup()
    m = _tf(); steps = []
    _hooked(lambda: m.fit(G, st_tr, ytr, st_va, yva, epochs=3, patience=99, lr=1e-3, bs=20, grad_accum=accum),
            post=lambda o, a, k: steps.append(1))
    assert m.steps_per_epoch == per_epoch
    assert len(steps) == m.n_steps == 3 * per_epoch
    assert len(m.hist) == 3   # eval_every=1: one evaluation per epoch, on a step boundary


def test_tf_eval_points_on_step_boundaries():
    G, st_tr, ytr, st_va, yva = _setup()
    m = _tf()
    m.fit(G, st_tr, ytr, st_va, yva, epochs=2, patience=99, lr=1e-3, bs=20, grad_accum=2, eval_every=4)
    assert m.steps_per_epoch == 3 and m.evals_per_epoch == 3 and len(m.hist) == 6   # at most one eval per step


def test_tf_cosine_schedule_per_step():
    G, st_tr, ytr, st_va, yva = _setup()
    m = _tf(); lrs = []
    _hooked(lambda: m.fit(G, st_tr, ytr, st_va, yva, epochs=4, patience=99, lr=1e-3, bs=20, grad_accum=2,
                          sched='cosine', warmup=0.25, min_lr_ratio=0.1),
            pre=lambda o, a, k: lrs.append(o.param_groups[0]['lr']))
    total, wu = 4 * 3, 3
    want = []
    for s in range(total):
        if s < wu:
            want.append(1e-3 * (s + 1) / wu)
        else:
            pr = (s - wu) / (total - wu); want.append(1e-3 * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * pr))))
    np.testing.assert_allclose(lrs, want, rtol=1e-9)
    assert len(m.lr_hist) == m.n_steps == total


def test_tf_default_unchanged_vs_explicit_k1():
    G, st_tr, ytr, st_va, yva = _setup()
    a = _tf().fit(G, st_tr, ytr, st_va, yva, epochs=3, patience=2, lr=1e-3, bs=20)
    b = _tf().fit(G, st_tr, ytr, st_va, yva, epochs=3, patience=2, lr=1e-3, bs=20, grad_accum=1, sched='const')
    assert a.hist == b.hist
    for k, v in a.net.state_dict().items():
        assert torch.equal(v, b.net.state_dict()[k])
