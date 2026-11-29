"""Regenerate ``tests/data/risk_snapshot.npz`` + ``tests/data/legacy_har.pkl`` from the *pre-HARNet* risk layer.

The snapshot was produced from master f7fde87 (before the opt-in HARNet / pooled additions) and is compared in
``tests/test_additivity.py``: existing forecasters, overlay backtest CLI outputs and the saved checkpoint format must
not change. Only rerun this on a commit whose existing behaviour is known-good:

    python tests/_make_risk_snapshot.py
"""
import json
import os
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'model'))
sys.path.insert(0, HERE)
import risk  # noqa: E402
from test_risk import SYMS, HGB_FAST, _frame, _frames  # noqa: E402

LEGACY_METHODS = ('ewma', 'har', 'harx', 'harx_lvl', 'hgb', 'ens')


def snapshot_values():
    """Deterministic outputs of the existing code paths on a fixed synthetic dataset (no exog files needed)."""
    out = {}
    fr = _frames()
    for m in LEGACY_METHODS:
        fc = risk.VolForecaster(m, symbols=SYMS, use_exog=False, hgb_params=HGB_FAST).fit(fr, 7 * 100)
        pr = fc.predict(fr)
        for s in SYMS:
            out[f'pred|{m}|{s}'] = pr[s]
            out[f'stats|{m}|{s}'] = np.array([[fc.stats[s][h][k] for k in ('median', 'q33', 'q67', 'var_scale')]
                                              for h in fc.horizons])
    with tempfile.TemporaryDirectory() as tmp:
        d = os.path.join(tmp, 'data'); os.makedirs(d)
        for i, s in enumerate(SYMS):
            f = _frame(days=300, seed=i)
            f['Date'] = f['Date'].dt.strftime('%Y-%m-%d %H:%M:%S')
            f.to_csv(os.path.join(d, f'{s}_1h_alpaca_2021-01-01_2022-12-31.csv'), index=False)
        bt = os.path.join(tmp, 'bt')
        risk.main(['backtest', '--data-dir', d, '--symbols', *SYMS, '--forecasters', 'ewma', 'har', 'harx',
                   '--boot', '50', '--out', bt])
        recs = [json.loads(l) for l in open(os.path.join(bt, 'records.jsonl'))]
        out['cli|records'] = np.array([[r['fold'], r['sharpe'], r['mdd'], r['cagr'], r['expo']] for r in recs])
        acc = [json.loads(l) for l in open(os.path.join(bt, 'forecast_accuracy.jsonl'))]
        out['cli|acc'] = np.array([[r['fold'], r['h'], r['mse'], r['mse_dec'], r['qlike']] for r in acc])
        tests = json.load(open(os.path.join(bt, 'sharpe_tests.json')))
        out['cli|tests'] = np.array([[t['dsharpe'], t['ci_lo'], t['ci_hi'], t['p']] for t in tests])
        out['cli|default_policy'] = np.array([json.dumps(json.load(open(os.path.join(bt, 'default_policy.json'))),
                                                         sort_keys=True)])
        mdir = os.path.join(tmp, 'model')
        risk.main(['fit', '--data-dir', d, '--symbols', *SYMS, '--method', 'har', '--out', mdir])
        res = risk.main(['predict', '--model', mdir, '--data-dir', d])['results']
        out['cli|predict'] = np.array([[r['recommended_exposure'], r['raw_target'], r['forecast_logrv']['h7'],
                                        r['forecast_logrv']['h30']] for r in res])
    return out


if __name__ == '__main__':
    dst = os.path.join(HERE, 'data'); os.makedirs(dst, exist_ok=True)
    np.savez_compressed(os.path.join(dst, 'risk_snapshot.npz'), **snapshot_values())
    fc = risk.VolForecaster('har', symbols=SYMS, use_exog=False).fit(_frames(), 7 * 100)
    fc.save(os.path.join(dst, 'legacy_har.pkl'))
    print('snapshot written to', dst)
