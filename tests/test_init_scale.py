"""model/init_scale.rescale_init (opt-in init rescaling) and its wiring into scripts/vol_exp.TF and grokking.TinyTF."""
import importlib.util
import math
import os

import pytest
import torch

from init_scale import rescale_init, weight_norm

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))


def _load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, 'scripts', f'{name}.py'))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


G = _load('grokking')


def _net(seed=0):
    torch.manual_seed(seed)
    return G.TinyTF(nin=6, nout=1, seq=8, d=16, layers=2, heads=4)


def _same(a, b):
    sa, sb = a.state_dict(), b.state_dict()
    return sa.keys() == sb.keys() and all(torch.equal(sa[k], sb[k]) for k in sa)


def test_defaults_are_noop():
    a, b = _net(), _net()
    rescale_init(b)
    assert _same(a, b)


def test_scale_multiplies_2d_weights_except_pos():
    a, b = _net(), _net()
    rescale_init(b, scale=0.25)
    pa, pb = dict(a.named_parameters()), dict(b.named_parameters())
    for n, p in pa.items():
        if p.dim() >= 2 and n != 'pos':
            assert torch.allclose(pb[n], 0.25 * p)
        else:
            assert torch.equal(pb[n], p)
    assert weight_norm(b) < weight_norm(a)


def test_head_zero_and_res_scale():
    a, b = _net(), _net()
    rescale_init(b, head_zero=True, res_scale=True)
    assert float(b.head.weight.abs().sum()) == 0 and float(b.head.bias.abs().sum()) == 0
    f = 1 / math.sqrt(2 * 2)
    for la, lb in zip(a.enc.layers, b.enc.layers):
        assert torch.allclose(lb.linear2.weight, f * la.linear2.weight)
        assert torch.allclose(lb.self_attn.out_proj.weight, f * la.self_attn.out_proj.weight)
        assert torch.equal(lb.linear1.weight, la.linear1.weight)


def test_emb_std():
    b = _net()
    rescale_init(b, emb_std=0.02)
    assert abs(float(b.inp.weight.std()) - 0.02) < 0.01 and abs(float(b.pos.std()) - 0.02) < 0.01


def test_vol_exp_tf_defaults_unchanged_and_scaled():
    V = _load('vol_exp')
    a = V.TF(6, 2, 'vol', W=8, d=16, layers=2, drop=0.0, seed=3, dev='cpu')
    b = V.TF(6, 2, 'vol', W=8, d=16, layers=2, drop=0.0, seed=3, dev='cpu', init_scale=1.0)
    assert _same(a.net, b.net)
    c = V.TF(6, 2, 'vol', W=8, d=16, layers=2, drop=0.0, seed=3, dev='cpu', init_scale=0.5, head_zero=True)
    assert torch.allclose(c.net.inp.weight, 0.5 * a.net.inp.weight)
    assert float(c.net.head.weight.abs().sum()) == 0


def test_cosine_schedule():
    assert G.lr_at(50, 1e-3, 100, 'cosine', 1000) == pytest.approx(5e-4)
    assert G.lr_at(100, 1e-3, 100, 'cosine', 1000) == pytest.approx(1e-3)
    assert G.lr_at(1000, 1e-3, 100, 'cosine', 1000, 0.1) == pytest.approx(1e-4)
    assert G.lr_at(550, 1e-3, 100, 'cosine', 1000) == pytest.approx(5e-4)
    assert G.lr_at(5000, 1e-3, 100) == 1e-3
