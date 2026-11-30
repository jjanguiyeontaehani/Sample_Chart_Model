"""model/window_gather.py: device window gather == materialized windows, index validity, determinism (CPU)."""
import importlib.util
import os
import sys

import numpy as np
import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'model'))
from window_gather import MaterializedWindows, WindowGather, materialize  # noqa: E402

W = 8


def _data(seed=0):
    """3 symbols of different lengths; feature 0 = symbol id, feature 1 = local row (to detect crossings)."""
    rng = np.random.default_rng(seed)
    out = []
    for i, n in enumerate((50, 37, 64)):
        x = rng.normal(size=(n, 4)).astype(np.float32)
        x[:, 0] = i; x[:, 1] = np.arange(n)
        out.append(x)
    return out


SPLITS = {'train': [(0, 0, 30), (1, 0, 20), (2, 0, 40)],
          'val': [(0, 30, 40), (1, 20, 28), (2, 40, 52)],
          'test': [(0, 40, 50), (1, 28, 37), (2, 52, 64)]}


@pytest.mark.parametrize('strict', [False, True])
@pytest.mark.parametrize('split', list(SPLITS))
def test_gather_equals_materialized(split, strict):
    X = _data(); G = WindowGather(X, W)
    st = G.starts(SPLITS[split], strict=strict)
    ref = materialize(X, W, SPLITS[split], strict=strict)
    got = torch.cat([x for _, x, _ in G.batches(st, 7)]).numpy()
    assert got.shape == ref.shape and np.array_equal(got, ref)
    assert G.check(st)
    # every window: one symbol, consecutive rows, decision row inside [lo, hi); strict -> start >= lo
    sym, t = G.locate(st)
    for w, s, tt in zip(got, sym, t):
        assert np.all(w[:, 0] == s) and np.array_equal(w[:, 1], np.arange(tt - W + 1, tt + 1))
        lo, hi = [(lo, hi) for k, lo, hi in SPLITS[split] if k == s][0]
        assert lo <= tt < hi and (not strict or tt - W + 1 >= lo)


def test_no_window_before_symbol_start_or_past_end():
    X = _data(); G = WindowGather(X, W)
    st = G.starts([(1, 0, 10 ** 6)]); sym, t = G.locate(st)
    assert t.min() == W - 1 and t.max() == len(X[1]) - 1 and np.all(sym == 1)
    assert G.check(st) and not G.check(np.array([G.offsets[1] - 2]))   # crosses symbols 0 -> 1


def test_targets_gathered_at_decision_row():
    X = _data(); Y = [x[:, 1:2] * 10 for x in X]
    G = WindowGather(X, W, targets=Y)
    st = G.starts(SPLITS['val'])
    _, x, y = next(G.batches(st, 1000))
    assert torch.equal(y[:, 0], x[:, -1, 1] * 10)


def test_materialized_and_bf16():
    X = _data(); G = WindowGather(X, W)
    st = G.starts(SPLITS['train'])
    M = MaterializedWindows(G.windows(st))
    a = torch.cat([x for _, x, _ in M.batches(torch.arange(len(st)), 5)])
    assert torch.equal(a, G.windows(st))
    Gb = WindowGather(X, W, dtype='bf16')
    xb = Gb.windows(st)
    assert xb.dtype == torch.float32 and torch.allclose(xb, G.windows(st), rtol=1e-2, atol=1e-2)


def test_device_permutation_deterministic():
    X = _data(); G = WindowGather(X, W); st = G.starts(SPLITS['train'])
    o = [G.permutation(len(st), torch.Generator().manual_seed(3)) for _ in range(2)]
    assert torch.equal(o[0], o[1]) and sorted(o[0].tolist()) == list(range(len(st)))
    b = [torch.cat([x for _, x, _ in G.batches(st, 16, k)]) for k in o]
    assert torch.equal(b[0], b[1])


def _vol_exp():
    spec = importlib.util.spec_from_file_location('vol_exp', os.path.join(ROOT, 'scripts', 'vol_exp.py'))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


def test_vol_exp_tf_index_vs_gather_identical():
    """Same seed + numpy epoch order: the index path and the gather path train identically."""
    V = _vol_exp(); X = _data(); n = 37
    Xs = [x[:n] for x in X]
    idx = np.array([(i, t) for i in range(3) for t in range(W, 30)])
    idv = np.array([(i, t) for i in range(3) for t in range(30, n)])
    rng = np.random.default_rng(1); ytr = rng.normal(size=(len(idx), 2)); yva = rng.normal(size=(len(idv), 2))
    G = WindowGather(Xs, W)
    to_st = lambda ix: torch.as_tensor(G.offsets[ix[:, 0]] + ix[:, 1] - W + 1)
    res = []
    for src, itr, iva in ((torch.as_tensor(np.stack(Xs)), idx, idv), (G, to_st(idx), to_st(idv))):
        m = V.TF(4, 2, 'vol', W=W, d=16, layers=1, heads=2, drop=0.1, seed=0, dev='cpu')
        m.fit(src, itr, ytr, iva, yva, epochs=2, patience=9, bs=16)
        res.append((m.hist, m.train_loss, m.predict(src, iva)))
    assert res[0][0] == res[1][0] and res[0][1] == res[1][1]
    assert np.array_equal(res[0][2], res[1][2])
