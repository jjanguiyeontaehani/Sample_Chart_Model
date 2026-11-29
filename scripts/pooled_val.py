"""Validation-split accuracy of stored pooled_exp runs (hyper-parameter selection; test is not looked at).

    python scripts/pooled_val.py --set orig sw_mlp__harnet_x sw_lr3__harnet_x base__harx
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pooled_exp as E  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--set', default='orig', choices=['orig', 'universe'])
ap.add_argument('--split', default='val', choices=['val', 'test'])
ap.add_argument('tags', nargs='+')
a = ap.parse_args()
frames, _, _ = E.universe_frames(only_orig=a.set == 'orig')
syms = E.symbol_set(a.set, frames)
print(f'{a.split} accuracy on {a.set} ({len(syms)} symbols): mean over folds [per fold]')
for t in a.tags:
    run = E.load_run(t)
    if run is None:
        print(t, 'missing'); continue
    cells = []
    for h in (7, 30):
        acc = E.accuracy(run, frames, syms, h, a.split)
        cells.append(f"h{h} MSE {np.mean(acc['mse']):.4f} QLIKE {np.mean(acc['qlike']):.4f} "
                     f"[{' '.join(f'{x:.3f}' for x in acc['qlike'])}]")
    eps = [m['info'] for m in run]
    be = [v[0].get('best_epoch') for e in eps for v in e.values()] if eps[0] else []
    print(f'{t:28s} ' + ' | '.join(cells) + (f'  best_ep {be}' if be else ''))
