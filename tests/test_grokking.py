"""scripts/grokking.py helpers: log-spaced steps, warmup schedule, memorization / curve summary, modadd data and a few
CPU training steps of the modadd run (loss must drop)."""
import importlib.util
import json
import os

import numpy as np
import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
spec = importlib.util.spec_from_file_location('grokking', os.path.join(ROOT, 'scripts', 'grokking.py'))
G = importlib.util.module_from_spec(spec); spec.loader.exec_module(G)


def test_log_steps():
    s = G.log_steps(100000, 50)
    assert s[0] == 1 and s[-1] == 100000 and s == sorted(set(s))
    assert G.log_steps(1) == [1]


def test_lr_warmup_then_constant():
    assert G.lr_at(1, 1e-3, 100) == 1e-5
    assert G.lr_at(100, 1e-3, 100) == 1e-3 and G.lr_at(5000, 1e-3, 100) == 1e-3
    assert G.lr_at(1, 1e-3, 0) == 1e-3


def test_memorization_and_curve_summary():
    hist = [{'step': 1, 'train_acc': 0.1, 'val_loss': 2.0}, {'step': 10, 'train_acc': 0.5, 'val_loss': 1.5},
            {'step': 100, 'train_acc': 0.99, 'val_loss': 1.8}, {'step': 1000, 'train_acc': 1.0, 'val_loss': 1.2},
            {'step': 10000, 'train_acc': 1.0, 'val_loss': 1.3}]
    mem = G.memorization_step(hist, 'train_acc', 0.95)
    assert mem == 100
    s = G.curve_summary(hist, 'val_loss', mem)
    assert s['early_best'] == 1.5 and s['early_best_step'] == 10
    assert s['late_best'] == 1.2 and s['late_best_step'] == 1000 and s['late_beats_early']
    assert s['steps_mem_to_late_best'] == 900 and s['best_step'] == 1000 and s['final'] == 1.3
    assert G.memorization_step(hist, 'train_acc', 2.0) is None
    s2 = G.curve_summary(hist, 'val_loss', None)          # never memorized: no late part
    assert 'late_best' not in s2 and s2['early_best'] == 1.2


def test_modadd_data_split():
    Xtr, ytr, Xva, yva = G.modadd_data(7, 0.4, 0)
    assert len(ytr) + len(yva) == 49 and len(ytr) == round(0.4 * 49)
    X = np.r_[Xtr, Xva]
    assert len({(a, b) for a, b, _ in X}) == 49 and (X[:, 2] == 7).all()
    assert ((Xtr[:, 0] + Xtr[:, 1]) % 7 == ytr).all()


def test_modadd_cpu_run(tmp_path, monkeypatch):
    monkeypatch.setattr(G, 'OUT', str(tmp_path))
    G.main(['modadd', '--name', 't', '--p', '11', '--frac', '0.5', '--steps', '200', '--dim', '32', '--wd', '0.1',
            '--warmup', '10', '--device', 'cpu'])
    r = json.load(open(tmp_path / 't.json'))
    h = r['hist']
    assert h[0]['step'] == 1 and h[-1]['step'] == 200
    assert h[-1]['train_loss'] < 0.5 * h[0]['train_loss']


# ------------------------------------------------------------------------------------ stock: resume / ret (synthetic)
def _fake_stock_data(a):
    """Tiny synthetic stand-in for ``stock_data``: 2 symbols, 120 bars, 5 features."""
    rng = np.random.default_rng(0)
    S, T, F = 2, 120, 5
    base = rng.normal(size=(S, T, F)).astype(np.float32)
    if a.target == 'sig':
        Y = rng.integers(0, 3, size=(S, T)).astype(float)
    else:
        Y = rng.normal(size=(S, T)) * (0.01 if a.target == 'ret' else 1.0)

    def rows(lo, hi):
        return np.concatenate([np.stack([np.full(hi - lo, i), np.arange(lo, hi)], 1) for i in range(S)])
    return {'syms': ['A', 'B'], 'bounds': (80, 100, 120), 'ranges': {}, 'Y': Y, 'base': base, 'n_feat': F, 'cols': [],
            'idx': {'train': rows(a.window, 80), 'val': rows(80, 100), 'test': rows(100, 120)}}


def _stock(tmp_path, name, steps, *extra, target='vol'):
    G.main(['stock', '--target', target, '--name', name, '--steps', str(steps), '--device', 'cpu', '--window', '8',
            '--dim', '16', '--layers', '1', '--bs', '32', '--warmup', '10', '--n-log', '20', *extra])
    return json.load(open(tmp_path / f'{name}.json'))


def _patch(monkeypatch, tmp_path):
    monkeypatch.setattr(G, 'OUT', str(tmp_path)); monkeypatch.setattr(G, 'CKPT', str(tmp_path / 'ckpt'))
    monkeypatch.setattr(G, 'stock_data', _fake_stock_data)


def test_resume_equals_uninterrupted(tmp_path, monkeypatch):
    """200 steps + checkpoint + resume to 400 == 400 uninterrupted steps (minibatch, so the permutation/RNG state
    must be restored too)."""
    _patch(monkeypatch, tmp_path)
    full = _stock(tmp_path, 'full', 400)
    _stock(tmp_path, 'part', 200, '--ckpt-every', '100')
    assert (tmp_path / 'ckpt' / 'part' / 'last.pt').exists() and (tmp_path / 'ckpt' / 'part' / 'best.pt').exists()
    res = _stock(tmp_path, 'part', 400, '--ckpt-every', '100', '--resume', 'part')
    a, b = full['hist'][-1], res['hist'][-1]
    assert a['step'] == b['step'] == 400 and res['summary']['resumed_from'] == 200
    for k in ('train_loss', 'val_loss'):
        assert abs(a[k] - b[k]) < 1e-5, (k, a[k], b[k])
    assert abs(full['summary']['test_final']['test_loss'] - res['summary']['test_final']['test_loss']) < 1e-5
    steps = [r['step'] for r in res['hist']]
    assert steps == sorted(set(steps)) and steps[0] == 1      # history appended, no duplicates


def test_resume_rejects_changed_args(tmp_path, monkeypatch):
    _patch(monkeypatch, tmp_path)
    _stock(tmp_path, 'r', 50, '--ckpt-every', '50')
    with pytest.raises(SystemExit, match='wd'):
        _stock(tmp_path, 'r', 100, '--resume', 'r', '--wd', '0.5')
    with pytest.raises(SystemExit, match='must exceed'):
        _stock(tmp_path, 'r', 50, '--resume', 'r')


def test_ret_target_metrics(tmp_path, monkeypatch):
    _patch(monkeypatch, tmp_path)
    r = _stock(tmp_path, 'ret', 60, target='ret')
    h = r['hist'][-1]
    assert {'train_r2', 'val_r2', 'val_dacc'} <= set(h) and 0 <= h['val_dacc'] <= 1
    assert 'val_dacc' in r['summary'] and 'test_dacc' in r['summary']['test_best']


def test_no_test_then_test_only(tmp_path, monkeypatch):
    """--no-test leaves test untouched; --test-only later evaluates it from the checkpoint, equal to a normal run."""
    _patch(monkeypatch, tmp_path)
    ref = _stock(tmp_path, 'ref', 120)
    r = _stock(tmp_path, 'nt', 120, '--no-test', '--ckpt-every', '120')
    assert 'test_best' not in r['summary']
    t = _stock(tmp_path, 'nt', 120, '--ckpt-every', '120', '--test-only')
    for k in ('test_best', 'test_final'):
        assert abs(t['summary'][k]['test_loss'] - ref['summary'][k]['test_loss']) < 1e-6
    assert t['hist'] == r['hist']
