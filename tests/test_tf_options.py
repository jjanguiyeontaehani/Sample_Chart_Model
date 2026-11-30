"""Opt-in vol_exp.TF options for the parameter sweeps: explicit default betas/eps/clip/loss are bit-identical to the
defaults; ff / attn_drop / heads shapes; huber / qlike losses (value and early-stopping criterion); linear schedule;
clip off."""
import numpy as np
import pytest
import torch

from test_tf_generalization import V, W, _setup


def _tf(**kw):
    return V.TF(5, 2, 'vol', W=W, d=16, layers=1, heads=kw.pop('heads', 2), drop=0.1, seed=0, dev='cpu', **kw)


def test_explicit_defaults_identical():
    G, st, y, sv, yv = _setup()
    a = _tf().fit(G, st, y, sv, yv, epochs=2, patience=9, lr=1e-3, bs=16)
    b = _tf(ff=2, attn_drop=None).fit(G, st, y, sv, yv, epochs=2, patience=9, lr=1e-3, bs=16, betas=(0.9, 0.999),
                                       eps=1e-8, clip=1.0, loss='mse')
    assert a.hist == b.hist and np.array_equal(a.predict(G, sv), b.predict(G, sv))


def test_ff_heads_attn_drop():
    m = _tf(ff=4, heads=4, attn_drop=0.0)
    layer = m.net.enc.layers[0]
    assert layer.linear1.out_features == 64 and layer.self_attn.num_heads == 4 and layer.self_attn.dropout == 0.0
    assert layer.dropout.p == 0.1


def test_losses_and_es_criterion():
    G, st, y, sv, yv = _setup()
    h = _tf().fit(G, st, y, sv, yv, epochs=2, patience=9, lr=1e-3, bs=16, loss='huber', huber_delta=0.5)
    pv = h.predict(G, sv, raw=True); e = np.abs(pv - yv)
    assert h._val_loss(G, sv, yv) == pytest.approx(np.mean(np.where(e < 0.5, 0.5 * e ** 2, 0.5 * (e - 0.25))), rel=1e-6)
    q = _tf().fit(G, st, y, sv, yv, epochs=2, patience=9, lr=1e-3, bs=16, loss='qlike', qlike_scale=[0.3, 0.2])
    pv = q.predict(G, sv, raw=True); d = 2 * np.array([0.3, 0.2]) * (yv - pv)
    assert q._val_loss(G, sv, yv) == pytest.approx(np.mean(np.exp(d) - d - 1), rel=1e-5)
    assert all(np.isfinite(q.hist))


def test_linear_schedule_and_no_clip():
    G, st, y, sv, yv = _setup()
    m = _tf().fit(G, st, y, sv, yv, epochs=3, patience=99, lr=1e-3, bs=16, sched='linear', warmup=0.0,
                  min_lr_ratio=0.1, clip=0)
    lr = np.array(m.lr_hist)
    assert lr[0] < 1e-3 and lr[-1] == pytest.approx(1e-4, rel=1e-6) and np.all(np.diff(lr) <= 1e-12)
