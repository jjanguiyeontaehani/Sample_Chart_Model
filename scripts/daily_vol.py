"""Daily-horizon realized-vol forecasts (next 1 / 5 / 20 NY trading days, built from 1h bars).

Same walk-forward folds as ``model.risk backtest`` / scripts/pooled_exp.py (expanding 70/15/15 on the shared bar
grid, snapped to day starts; val only used for HARNet early stopping), but targets in trading days
(``VolForecaster(target_unit='day')``): one sample per day at its last bar, purged by h*7 bars. Baseline = classic
daily HAR (``har_d``: log RV of today / mean of 5 / mean of 22 days + symbol dummies, OLS).

    python scripts/daily_vol.py run --set orig --methods har_d har harx hgb harnet harnet_x --tag d4
    python scripts/daily_vol.py run --set universe --methods har_d hgb --tag d64
    python scripts/daily_vol.py report --runs d4 d64 --out runs/daily_vol/report.md

Forecasts are saved per fold under runs/daily_vol/<tag>__<method>/f<k>.npz (decision bars only) + json (stats).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'model'))
sys.path.insert(0, os.path.dirname(__file__))
import pooled  # noqa: E402
import risk  # noqa: E402
from pooled_exp import features, fold_bounds, symbol_set, universe_frames  # noqa: E402
from risk import VolForecaster  # noqa: E402

OUT = os.path.join(ROOT, 'runs', 'daily_vol')
HORIZONS = (1, 5, 20)


def run_main(a):
    frames, _, _ = universe_frames(only_orig=(a.set == 'orig'))
    syms = symbol_set(a.set, frames)
    fr = {s: frames[s] for s in syms}
    feats = features(frames, syms, False)
    feats = {s: pd.concat([feats[s], risk.daily_har_features(fr[s])], axis=1) for s in syms}
    bounds = fold_bounds(frames, 3)
    for meth in a.methods:
        d = os.path.join(OUT, f'{a.tag}__{meth}'); os.makedirs(d, exist_ok=True)
        for f, (tr, va, L) in enumerate(bounds):
            if os.path.exists(os.path.join(d, f'f{f}.json')) and not a.force:
                continue
            t0 = time.time()
            fc = VolForecaster(meth, horizons=HORIZONS, symbols=syms, use_exog=meth in risk.EXOG_METHODS,
                               target_unit='day').fit(fr, tr, feats, val_end=va)
            preds = {}
            for s in syms:
                last = np.flatnonzero(feats[s]['last'].values > 0)
                keep = last[(last >= tr) & (last < L)]
                preds[s] = np.column_stack([keep, fc.predict_one(s, fr[s], feats[s])[keep]]).astype(np.float64)
            np.savez_compressed(os.path.join(d, f'f{f}.npz'), **preds)
            json.dump({'method': meth, 'set': a.set, 'fold': f, 'bounds': [tr, va, L],
                       'stats': {s: {str(h): v for h, v in fc.stats[s].items()} for s in syms},
                       'secs': time.time() - t0}, open(os.path.join(d, f'f{f}.json'), 'w'))
            print(f'[{a.tag}__{meth}] fold {f} {time.time() - t0:.0f}s', flush=True)


def load(tag):
    d = os.path.join(OUT, tag); out = []
    for f in range(3):
        j = os.path.join(d, f'f{f}.json')
        if not os.path.exists(j):
            return None
        m = json.load(open(j)); P = np.load(os.path.join(d, f'f{f}.npz'))
        m['preds'] = {s: P[s] for s in P.files}; out.append(m)
    return out


def day_losses(run, frames, syms, j, h):
    """Per fold: (days x symbols) squared log-RV error and QLIKE on test decision bars."""
    out = []
    for m in run:
        tr, va, L = m['bounds']; se, ql = {}, {}
        for s in syms:
            y, rv2 = risk.future_logvol_days(frames[s]['Date'], frames[s]['close'].values, h)
            P = m['preds'][s]; idx = P[:, 0].astype(int); p = P[:, 1 + j]
            # test window: the decision bar is in [va, L) and its target ends before L (no look past the fold)
            ok = (idx >= va) & (idx + h * risk.BARS_PER_DAY < L) & np.isfinite(y[idx]) & np.isfinite(p)
            idx, p = idx[ok], p[ok]
            vs = m['stats'][s][str(h)]['var_scale']
            f2 = vs * np.exp(2 * p); r2 = rv2[idx] + risk.EPS
            se[s] = pd.Series((y[idx] - p) ** 2, index=idx)
            ql[s] = pd.Series(r2 / f2 - np.log(r2 / f2) - 1, index=idx)
        out.append((pd.DataFrame(se), pd.DataFrame(ql)))
    return out


def rel_test(A, B, i, B_=4000, block=10):
    a = np.concatenate([x[i].mean(1).values for x in A]); b = np.concatenate([x[i].mean(1).values for x in B])
    d0 = a.mean() / b.mean() - 1
    idx = risk.stationary_bootstrap_idx(len(a), B_, block, np.random.default_rng(0))
    d = a[idx].mean(1) / b[idx].mean(1) - 1
    return d0, np.quantile(d, 0.025), np.quantile(d, 0.975), float(np.mean(np.abs(d - d0) >= abs(d0)))


def fmt(v, d=4):
    v = np.asarray(v, float); return f'{v.mean():.{d}f}±{v.std():.{d}f}'


def report_main(a):
    frames, _, _ = universe_frames()
    runs = {}
    for t in sorted(os.listdir(OUT)):
        if any(t.startswith(r + '__') for r in a.runs):
            r = load(t)
            if r is not None:
                runs[t] = r
    lines = ['# Daily-horizon realized vol (test decision bars, mean±std over 3 folds)', '']
    uni = [s for s in pooled.UNIVERSE if s in frames]
    for ev_name, ev in (('orig', pooled.ORIG), ('universe', uni)):
        lab = [k for k, v in runs.items() if all(s in v[0]['preds'] for s in ev)]
        if not lab:
            continue
        base = next((k for k in lab if k.endswith('__har_d') and len(runs[k][0]['preds']) == len(ev)), None) or \
            next((k for k in lab if k.endswith('__har_d')), None)
        lines += [f'## {ev_name} ({len(ev)} symbols); reference {base}', '',
                  '| model | trained on | ' + ' | '.join(f'd{h} MSE | d{h} QLIKE' for h in HORIZONS) + ' | '
                  + ' | '.join(f'd{h} ΔMSE % [95% CI] p' for h in HORIZONS) + ' |',
                  '|---|---|' + '---|' * (3 * len(HORIZONS))]
        L = {k: [day_losses(runs[k], frames, ev, j, h) for j, h in enumerate(HORIZONS)] for k in lab}
        for k in lab:
            cells = []
            for j in range(len(HORIZONS)):
                cells.append(fmt([x[0].values.mean() for x in L[k][j]]))
                cells.append(fmt([x[1].values.mean() for x in L[k][j]]))
            tests = []
            for j in range(len(HORIZONS)):
                if base is None or k == base:
                    tests.append('-'); continue
                d0, lo, hi, p = rel_test(L[k][j], L[base][j], 0, a.boot)
                tests.append(f'{d0 * 100:+.1f} [{lo * 100:+.1f}, {hi * 100:+.1f}] {p:.3f}')
            n_tr = len(runs[k][0]['preds'])
            lines.append(f'| {k} | {n_tr} syms | ' + ' | '.join(cells) + ' | ' + ' | '.join(tests) + ' |')
        lines.append('')
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    open(a.out, 'w', encoding='utf-8').write('\n'.join(lines) + '\n')
    print('\n'.join(lines))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    r = sub.add_parser('run')
    r.add_argument('--set', choices=['orig', 'universe'], default='orig')
    r.add_argument('--methods', nargs='+', default=['har_d', 'har', 'harx', 'hgb'])
    r.add_argument('--tag', required=True)
    r.add_argument('--force', action='store_true')
    p = sub.add_parser('report')
    p.add_argument('--runs', nargs='+', required=True)
    p.add_argument('--boot', type=int, default=4000)
    p.add_argument('--out', default=os.path.join(OUT, 'report.md'))
    a = ap.parse_args()
    {'run': run_main, 'report': report_main}[a.cmd](a)


if __name__ == '__main__':
    main()
