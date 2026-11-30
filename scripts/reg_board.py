"""Leaderboard of regular-protocol pooled TF runs (``pooled_exp.py run --methods tf``): validation log-RV MSE and
QLIKE (h7, h30; mean over the 3 folds) per seed, then mean +- std over seeds, plus the seed-ensemble MSE, early-stopping
step and seconds. Test is computed only with ``--test`` (final top settings).

    python scripts/reg_board.py --spec runs/initpeak/reg_spec.txt [--test] [--out runs/initpeak/leaderboard_reg.md]

Spec lines: ``label | tag prefix | seeds`` -> runs ``runs/pooled/runs/<prefix>_s<k>__tf``. Runs with missing folds are
listed as incomplete. Rows are sorted by mean val MSE h7 + h30.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
OUT = os.path.join(ROOT, 'runs', 'initpeak')


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--spec', required=True)
    ap.add_argument('--test', action='store_true')
    ap.add_argument('--out', default=os.path.join(OUT, 'leaderboard_reg.md'))
    a = ap.parse_args(argv)
    import pooled_exp as P
    frames, _, _ = P.universe_frames()
    syms = P.symbol_set('universe', frames)
    rows = []
    for line in open(a.spec, encoding='utf-8'):
        line = line.split('#', 1)[0].strip()
        if not line:
            continue
        label, prefix, seeds = (x.strip() for x in line.split('|'))
        per, preds, info = [], [], []
        for k in seeds.split():
            run = P.load_run(f'{prefix}_s{k}__tf')
            if run is None:
                continue
            m = {}
            for split in (['val', 'test'] if a.test else ['val']):
                for h in (7, 30):
                    acc = P.accuracy(run, frames, syms, h, split)
                    m[f'{split}_mse{h}'] = float(np.mean(acc['mse'])); m[f'{split}_qlike{h}'] = float(np.mean(acc['qlike']))
            per.append(m); preds.append(run)
            info.append([(x['info']['tf'].get('best_step'), x['secs']) for x in run])
        if not per:
            rows.append({'label': label, 'n': 0}); continue
        r = {'label': label, 'n': len(per)}
        for key in per[0]:
            v = np.array([p[key] for p in per]); r[key] = (float(v.mean()), float(v.std()))
        if len(preds) > 1:   # seed-ensemble MSE (mean forecast); QLIKE needs per-run train stats -> MSE only
            ens = []
            for f in range(3):
                meta = dict(preds[0][f]); meta['preds'] = {s: np.mean([p[f]['preds'][s] for p in preds], 0) for s in syms}
                ens.append(meta)
            for split in (['val', 'test'] if a.test else ['val']):
                r[f'ens_{split}_mse'] = tuple(float(np.mean(P.accuracy(ens, frames, syms, h, split)['mse'])) for h in (7, 30))
        st = [s for i in info for s, _ in i if s is not None]
        r['best_step'] = float(np.mean(st)) if st else None
        r['secs'] = float(np.mean([t for i in info for _, t in i]))
        rows.append(r)
    done = sorted([r for r in rows if r['n']], key=lambda r: r['val_mse7'][0] + r['val_mse30'][0])
    pm = lambda t: f'{t[0]:.4f}±{t[1]:.4f}'
    hdr = '| setting | seeds | val MSE h7 | val MSE h30 | val QLIKE h7 | val QLIKE h30 | ens val MSE h7/h30 |'
    sep = '|---|---|---|---|---|---|---|'
    if a.test:
        hdr += ' test MSE h7 | test MSE h30 | test QLIKE h7 | test QLIKE h30 | ens test MSE h7/h30 |'
        sep += '---|---|---|---|---|'
    hdr += ' ES step | s/fold |'; sep += '---|---|'
    lines = ['# Regular 64-symbol vol TF protocol: leaderboard (sorted by val MSE h7+h30)', '',
             'Per seed: mean over the 3 folds; then mean±std over seeds. ens = seed-mean forecast.', '', hdr, sep]
    for r in done:
        ens = lambda sp: '/'.join(f'{v:.4f}' for v in r[f'ens_{sp}_mse']) if f'ens_{sp}_mse' in r else '-'
        line = (f"| {r['label']} | {r['n']} | {pm(r['val_mse7'])} | {pm(r['val_mse30'])} | {pm(r['val_qlike7'])} | "
                f"{pm(r['val_qlike30'])} | {ens('val')} |")
        if a.test:
            line += (f" {pm(r['test_mse7'])} | {pm(r['test_mse30'])} | {pm(r['test_qlike7'])} | {pm(r['test_qlike30'])}"
                     f" | {ens('test')} |")
        line += f" {r['best_step']:.0f} | {r['secs']:.0f} |" if r['best_step'] else f" - | {r['secs']:.0f} |"
        lines.append(line)
    miss = [r['label'] for r in rows if not r['n']]
    if miss:
        lines += ['', 'not run yet / incomplete: ' + ', '.join(miss)]
    open(a.out, 'w', encoding='utf-8').write('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
