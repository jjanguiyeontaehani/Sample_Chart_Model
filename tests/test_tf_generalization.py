"""scripts/vol_exp.TF generalization options (CPU, random tensors): defaults unchanged, looped depth, Muon grouping,
EMA, train-only augmentation, sub-epoch evaluation."""
import importlib.util
import os
import sys

import numpy as np
import pytest
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(ROOT, 'model'))
from window_gather import WindowGather  # noqa: E402

W = 8


def _vol_exp():
    spec = importlib.util.spec_from_file_location('vol_exp', os.path.join(ROOT, 'scripts', 'vol_exp.py'))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


V = _vol_exp()


def _setup(nf=5):
    rng = np.random.default_rng(0)
    X = [rng.normal(size=(60, nf)).astype(np.float32) for _ in range(3)]
    G = WindowGather(X, W)
    st_tr = G.starts([(i, W, 40) for i in range(3)]); st_va = G.starts([(i, 40, 60) for i in range(3)])
    ytr = rng.normal(size=(len(st_tr), 2)); yva = rng.normal(size=(len(st_va), 2))
    return G, st_tr, ytr, st_va, yva


def _tf(**kw):
    return V.TF(5, 2, 'vol', W=W, d=16, layers=kw.pop('layers', 1), heads=2, drop=0.1, seed=0, dev='cpu', **kw)


def _reference_fit(m, X, idx_tr, y_tr, idx_va, y_va, epochs, patience, lr, bs):
    """The pre-change TF.fit loop (AdamW wd 0.05, one val evaluation per epoch), kept verbatim as a reference."""
    F = torch.nn.functional
    opt = torch.optim.AdamW(m.net.parameters(), lr=lr, weight_decay=0.05)
    ytr = torch.as_tensor(y_tr, dtype=torch.float32)
    best, bad, state, hist = np.inf, 0, None, []
    for ep in range(epochs):
        m.net.train()
        for o, xb in m._batches(X, idx_tr, bs, True):
            out = m.net(xb); yb = ytr[torch.as_tensor(o)]; k = ~torch.isnan(yb)
            loss = F.mse_loss(out[k], yb[k])
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.net.parameters(), 1.0); opt.step()
        pv = m.predict(X, idx_va, raw=True); k = ~np.isnan(y_va); vl = np.mean((pv[k] - y_va[k]) ** 2); hist.append(vl)
        if vl < best - 1e-5:
            best, bad, state = vl, 0, {a: v.detach().clone() for a, v in m.net.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    m.net.load_state_dict(state)
    return hist


def test_defaults_match_reference_loop():
    G, st, y, sv, yv = _setup()
    a = _tf(layers=2).fit(G, st, y, sv, yv, epochs=3, patience=9, lr=1e-3, bs=16)
    b = _tf(layers=2); hb = _reference_fit(b, G, st, y, sv, yv, 3, 9, 1e-3, 16)
    assert a.hist == hb
    assert np.array_equal(a.predict(G, sv), b.predict(G, sv))
    assert a.evals_per_epoch == 1 and a.best_epoch_frac == a.best_eval


def test_looped_param_count_and_depth():
    n1 = sum(p.numel() for p in _tf(layers=1).net.parameters())
    for loops in (2, 3):
        m = _tf(layers=1, share=True, loops=loops)
        assert sum(p.numel() for p in m.net.parameters()) == n1
        calls = []
        h = m.net.blocks[0].register_forward_hook(lambda *_: calls.append(1))
        m.net(torch.zeros(2, W, 5)); h.remove()
        assert len(calls) == loops
    n2 = sum(p.numel() for p in _tf(layers=2).net.parameters())
    assert sum(p.numel() for p in _tf(layers=2, share=True, loops=2).net.parameters()) == n2


def test_muon_groups_and_step():
    m = _tf(layers=2)
    mu, rest = m.param_groups()
    names = {id(p): n for n, p in m.net.named_parameters()}
    mun = sorted(names[id(p)] for p in mu)
    assert all(p.ndim == 2 for p in mu) and len(mu) == 8   # 2 layers x (in_proj, out_proj, linear1, linear2)
    assert all(n.endswith(('in_proj_weight', 'out_proj.weight', 'linear1.weight', 'linear2.weight')) for n in mun)
    assert not any(n.startswith(('inp', 'head', 'pos')) or 'norm' in n or 'bias' in n for n in mun)
    assert len(mu) + len(rest) == len(list(m.net.parameters()))
    G, st, y, sv, yv = _setup()
    before = {n: p.detach().clone() for n, p in m.net.named_parameters()}
    m.fit(G, st, y, sv, yv, epochs=1, patience=9, lr=1e-3, bs=16, opt='muon', muon_lr=1e-2)
    assert all(np.isfinite(m.hist))
    m2 = _tf(layers=2); m2.fit(G, st, y, sv, yv, epochs=1, patience=9, lr=1e-3, bs=16, opt='muon', muon_lr=1e-2)
    assert m.hist == m2.hist   # deterministic
    assert any(not torch.equal(before[n], p) for n, p in m.net.named_parameters() if 'linear1.weight' in n)


def test_ema_predicts_with_averaged_weights():
    G, st, y, sv, yv = _setup()
    m = _tf().fit(G, st, y, sv, yv, epochs=2, patience=9, lr=1e-3, bs=16, ema=0.9)
    assert m.pnet is not m.net
    p_ema = m.predict(G, sv)
    m.pnet = m.net; p_raw = m.predict(G, sv)
    assert not np.allclose(p_ema, p_raw)


@pytest.mark.parametrize('kw', [dict(noise=0.1), dict(crop=0.5), dict(symdrop=0.5, sym_cols=[3, 4])])
def test_augmentation_train_only(kw):
    G, st, y, sv, yv = _setup()
    base = _tf().fit(G, st, y, sv, yv, epochs=2, patience=9, lr=1e-3, bs=16)
    a = _tf().fit(G, st, y, sv, yv, epochs=2, patience=9, lr=1e-3, bs=16, **kw)
    b = _tf().fit(G, st, y, sv, yv, epochs=2, patience=9, lr=1e-3, bs=16, **kw)
    assert a.hist == b.hist and a.hist != base.hist   # deterministic, and it changes training
    a.net.eval()   # eval path: no augmentation -> two predictions identical
    assert np.array_equal(a.predict(G, sv), a.predict(G, sv))


def test_crop_uses_last_bars_and_pos_tail():
    m = _tf(); m.net.eval()
    x = torch.randn(3, W, 5)
    full = m.net(x)
    with torch.no_grad():
        m.net.pos.normal_()
    a = m.net(x[:, 3:]); h = m.net.drop(m.net.inp(x[:, 3:]) + m.net.pos[:, 3:])
    b = m.net.head(m.net.norm(m.net.enc(h)[:, -1]))
    assert torch.allclose(a, b) and full.shape == a.shape


def test_sub_epoch_eval():
    G, st, y, sv, yv = _setup()
    m = _tf().fit(G, st, y, sv, yv, epochs=2, patience=99, lr=1e-3, bs=16, eval_every=4)
    assert m.evals_per_epoch == 4 and len(m.hist) == 8
    assert 0 < m.best_epoch_frac <= 2
