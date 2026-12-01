"""Paired stationary-bootstrap test (pooled_exp.loss_test) on test-day losses: seed-ensemble forecasts of the finalists
vs the default 5-seed ensemble (g_base) and vs pooled HGB / HAR-X. Run once after the final selection.
    python runs/initpeak/sigtest.py"""
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
import pooled_exp as P  # noqa: E402

frames, _, _ = P.universe_frames()
syms = P.symbol_set('universe', frames)


def ens(prefix, seeds):
    runs = [P.load_run(f'{prefix}_s{k}__tf') for k in seeds]
    out = []
    for f in range(3):
        meta = dict(runs[0][f]); meta['preds'] = {s: np.mean([r[f]['preds'][s] for r in runs], 0) for s in syms}
        out.append(meta)
    return out


S = range(5)
models = {'default ens': ens('g_base', S), 'D ens': ens('D_W147_h8_ev8', S), 'A ens': ens('F_A', S),
          'B ens': ens('c_W100_b95_h8', S), 'C ens': ens('c_W100_b95', S),
          'D s0 (single)': P.load_run('D_W147_h8_ev8_s0__tf'), 'default s0 (single)': P.load_run('g_base_s0__tf'),
          'HGB': P.load_run('uni_earn__hgb'), 'HAR-X': P.load_run('uni_earn__harx')}
L = {k: {h: P.accuracy(v, frames, syms, h)['daily'] for h in (7, 30)} for k, v in models.items()}
pairs = [('D ens', 'default ens'), ('A ens', 'default ens'), ('B ens', 'default ens'), ('C ens', 'default ens'),
         ('D s0 (single)', 'default s0 (single)'), ('D ens', 'HGB'), ('D ens', 'HAR-X'), ('default ens', 'HGB')]
print('| A vs B | h | dMSE % (p) | dQLIKE % (p) |\n|---|---|---|---|')
for a, b in pairs:
    for h in (7, 30):
        r = [P.loss_test(L[a][h], L[b][h], key) for key in ('mse', 'qlike')]
        print(f'| {a} vs {b} | {h} | ' + ' | '.join(f"{100 * x['rel']:+.1f} ({x['p']:.3f})" for x in r) + ' |')
