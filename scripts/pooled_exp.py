"""HARNet + pooled multi-symbol experiments for the risk layer (walk-forward, same protocol as ``model.risk backtest``).

    python scripts/pooled_exp.py quality                                   # universe data-quality table
    python scripts/pooled_exp.py run --set orig --train pooled --methods har harx hgb ens harnet harnet_x ens2 --tag base
    python scripts/pooled_exp.py run --set universe --train pooled --methods harx hgb harnet_x --commonality \
        --target-norm symbol --feat-norm symbol --tag uni_cm_ss
    python scripts/pooled_exp.py report --out runs/pooled/report.md

``--set orig`` = AAPL/GOOGL/QQQ/TQQQ (the original 4); ``--set universe`` = model/pooled.UNIVERSE. ``--train pooled``
fits one model on all symbols of the set (symbol dummies), ``per_symbol`` fits one model per symbol. Every run
stores, per fold, the val+test forecasts of all symbols of the set plus the train-only overlay statistics in
``runs/pooled/runs/<tag>/f<k>.npz|json``; ``report`` computes test accuracy (log-RV MSE, QLIKE with the train
variance scale), paired stationary-bootstrap tests on daily loss differences, the overlay with the recommended
default policy (vt cap 1, h30, k 0.6, band 0.2, smooth 0.5; 5bp; t+1 open) and the label ablations.
Folds and splits are those of ``VolForecaster.walk_forward`` on the shared bar grid (val = early stopping for
harnet, test reported once).
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'model'))
import risk  # noqa: E402
import pooled  # noqa: E402
from risk import VolForecaster, OverlayConfig, RiskOverlay  # noqa: E402

OUT = os.path.join(ROOT, 'runs', 'pooled')
DATA = os.path.join(ROOT, 'data', 'alpaca')
N_BARS = 19128          # common grid length of the original 4-symbol files (2016-01-04 .. 2026-11-27)


# =========================================================================================== data / features
def universe_frames(only_orig=False):
    cache = os.path.join(OUT, 'cache', 'frames_orig.pkl' if only_orig else 'frames.pkl')
    if os.path.exists(cache):
        return pickle.load(open(cache, 'rb'))
    syms = pooled.ORIG if only_orig else pooled.UNIVERSE
    frames, q, dropped = pooled.align_universe(syms, DATA, ref='AAPL', n_bars=N_BARS)
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    pickle.dump((frames, q, dropped), open(cache, 'wb'))
    return frames, q, dropped


def symbol_set(name, frames):
    return pooled.ORIG if name == 'orig' else [s for s in pooled.UNIVERSE if s in frames]


def features(frames, syms, commonality, earnings='proxy'):
    """Per-symbol features (exog on) with symbol dummies for ``syms``; commonality columns always span the whole
    (aligned) universe, so the 4-symbol and universe runs see the same market features."""
    key = os.path.join(OUT, 'cache', f'feats_{len(syms)}_{int(commonality)}'
                       + ('' if earnings == 'proxy' else f'_earn{earnings}') + '.pkl')
    if os.path.exists(key):
        return pickle.load(open(key, 'rb'))
    t0 = time.time()
    base = {s: risk.feature_frame(frames[s], s, syms, True, earnings=earnings) for s in syms}
    if commonality:
        allb = {s: risk.base_features(frames[s]) for s in frames}
        C = risk.commonality_features(frames, allb)
        base = {s: pd.concat([F, C], axis=1) for s, F in base.items()}
    pickle.dump(base, open(key, 'wb'))
    print(f'features {len(syms)} syms commonality={commonality}: {time.time() - t0:.0f}s', flush=True)
    return base


def fold_bounds(frames, n_folds=3):
    ref = {'AAPL': frames['AAPL']}
    return [b for _, b, _, _ in VolForecaster.walk_forward(ref, n_folds, method='ewma', symbols=['AAPL'],
                                                            use_exog=False)]


# ================================================================================================= run
def run_main(a):
    frames, _, _ = universe_frames(only_orig=(a.set == 'orig' and not a.commonality))
    syms = symbol_set(a.set, frames)
    fr = {s: frames[s] for s in syms}
    feats = features(frames, syms, a.commonality, a.earnings)
    bounds = fold_bounds(frames, a.folds)
    hp = json.loads(a.harnet_params) if a.harnet_params else {}
    for meth in a.methods:
        tag = f'{a.tag}__{meth}'
        d = os.path.join(OUT, 'runs', tag); os.makedirs(d, exist_ok=True)
        for f, (tr, va, L) in enumerate(bounds):
            if a.only_folds and f not in a.only_folds:
                continue
            if os.path.exists(os.path.join(d, f'f{f}.json')) and not a.force:
                continue
            t0 = time.time()
            kw = dict(method=meth, symbols=syms, harnet_params=hp, target_norm=a.target_norm,
                      feat_norm=a.feat_norm, use_exog=meth in risk.EXOG_METHODS)
            if a.ens_members:
                kw['ens_members'] = a.ens_members
            preds, stats, info = {}, {}, {}
            groups = [[s] for s in syms] if a.train == 'per_symbol' else [syms]
            for g in groups:
                kwg = dict(kw, symbols=g)
                fc = VolForecaster(**kwg).fit({s: fr[s] for s in g}, tr, {s: feats[s] for s in g}, val_end=va)
                for s in g:
                    preds[s] = fc.predict_one(s, fr[s], feats[s])[tr:L].astype(np.float32)
                    stats[s] = {str(h): v for h, v in fc.stats[s].items()}
                for h, parts in fc.models.items():
                    for p, m in parts.items():
                        if hasattr(m, 'info') and m.info:
                            info.setdefault(f'{p}_h{h}', []).append({k: v for k, v in m.info.items()
                                                                     if k != 'val_hist'})
            np.savez_compressed(os.path.join(d, f'f{f}.npz'), **preds)
            json.dump({'tag': a.tag, 'method': meth, 'set': a.set, 'train': a.train, 'fold': f,
                       'bounds': [tr, va, L], 'target_norm': a.target_norm, 'feat_norm': a.feat_norm,
                       'commonality': a.commonality, 'earnings': a.earnings, 'harnet_params': hp, 'stats': stats, 'info': info,
                       'secs': time.time() - t0}, open(os.path.join(d, f'f{f}.json'), 'w'))
            print(f'[{tag}] fold {f} done {time.time() - t0:.0f}s', flush=True)


# ============================================================================================== report
def load_run(tag):
    d = os.path.join(OUT, 'runs', tag); out = []
    for f in range(3):
        j = os.path.join(d, f'f{f}.json')
        if not os.path.exists(j):
            return None
        meta = json.load(open(j)); P = np.load(os.path.join(d, f'f{f}.npz'))
        meta['preds'] = {s: P[s] for s in P.files}
        out.append(meta)
    return out


def full_pred(meta, s, n):
    tr, va, L = meta['bounds']; p = np.full((n, 2), np.nan); p[tr:L] = meta['preds'][s]; return p


def day_losses(run, frames, syms, h, split='test'):
    """Per fold: DataFrame (days x symbols) of mean squared log-RV error and QLIKE on the split's bars."""
    j = risk.HORIZONS.index(h); out = []
    for meta in run:
        tr, va, L = meta['bounds']; lo, hi = (va, L) if split == 'test' else (tr, va)
        se, ql = {}, {}
        for s in syms:
            df = frames[s]; y, rv2 = risk.future_logvol(df['close'].values, h)
            t = np.arange(lo, hi - h); p = full_pred(meta, s, len(df))[t, j]
            vs = meta['stats'][s][str(h)]['var_scale']
            f2 = vs * np.exp(2 * p); r2 = rv2[t] + risk.EPS
            day = risk.day_index(df['Date'])[t]
            se[s] = pd.Series((y[t] - p) ** 2).groupby(day).mean()
            ql[s] = pd.Series(r2 / f2 - np.log(r2 / f2) - 1).groupby(day).mean()
        out.append((pd.DataFrame(se), pd.DataFrame(ql)))
    return out


def accuracy(run, frames, syms, h, split='test'):
    L = day_losses(run, frames, syms, h, split)
    return {'mse': [float(np.nanmean(a.values)) for a, _ in L], 'qlike': [float(np.nanmean(b.values)) for _, b in L],
            'daily': L}


def loss_test(A, B, key, B_=4000, block=10):
    """Paired stationary bootstrap of the relative difference of mean loss (A vs B) on concatenated test days."""
    i = 0 if key == 'mse' else 1
    a = np.concatenate([x[i].mean(1).values for x in A]); b = np.concatenate([x[i].mean(1).values for x in B])
    d0 = a.mean() / b.mean() - 1
    idx = risk.stationary_bootstrap_idx(len(a), B_, block, np.random.default_rng(0))
    d = a[idx].mean(1) / b[idx].mean(1) - 1
    p = float(np.mean(np.abs(d - d0) >= abs(d0)))
    per_fold = [float(x[i].values.mean() / y[i].values.mean() - 1) for x, y in zip(A, B)]
    return {'rel': float(d0), 'lo': float(np.quantile(d, 0.025)), 'hi': float(np.quantile(d, 0.975)), 'p': p,
            'per_fold': per_fold}


def overlay(run, frames, syms, cfg=risk.DEFAULT_POLICY, cost=5.0):
    """Per fold, per symbol: daily net returns of the overlay on the test window (decide at close, t+1 open)."""
    out = []
    for meta in run:
        tr, va, L = meta['bounds']; res = {}
        for s in syms:
            df = frames[s]; P = risk.periods(df); last = P['last'].values
            k_va, k_L = int(np.searchsorted(last, va)), int(np.searchsorted(last, L))
            if cfg.policy == 'bh':
                raw = np.ones(len(P)); ov = RiskOverlay(cfg, {})
            else:
                st = {int(h): v for h, v in meta['stats'][s].items()}
                ov = RiskOverlay(cfg, st)
                raw = ov.raw_target(full_pred(meta, s, len(df))[last, risk.HORIZONS.index(cfg.horizon)])
            res[s] = risk.simulate(P['gap'].values, P['intra'].values, raw, ov, cost, k_va, k_L)
        out.append(res)
    return out


def fmt(v, d=4, pct=False):
    v = np.asarray(v, float) * (100 if pct else 1)
    return f'{np.mean(v):.{d}f}±{np.std(v):.{d}f}'


def report_main(a):
    frames, q, dropped = universe_frames(only_orig=a.orig_only)
    uni = [s for s in pooled.UNIVERSE if s in frames]
    lines = ['# HARNet + pooled universe (walk-forward test, mean±std over 3 folds)', '']
    rows = [l.strip() for l in open(a.spec, encoding='utf-8') if l.strip() and not l.startswith('#')]
    runs = {}
    for r in rows:
        label, tag = [x.strip() for x in r.split('|')[:2]]
        run = load_run(tag)
        if run is None:
            print('missing', tag); continue
        runs[label] = run
    bh = overlay(next(iter(runs.values())), frames, uni, OverlayConfig('bh'))
    evals = [('orig', pooled.ORIG)] + ([('universe', uni)] if len(uni) > len(pooled.ORIG) else [])
    pairs = [tuple(x.split(':')) for x in a.pairs]
    for eval_name, ev in evals:
        lab = [k for k, v in runs.items() if all(s in v[0]['preds'] for s in ev)]
        if not lab:
            continue
        lines += [f'## Forecast accuracy on {eval_name} ({len(ev)} symbols, pooled bars)', '',
                  '| model | h7 MSE | h7 QLIKE | h30 MSE | h30 QLIKE |', '|---|---|---|---|---|']
        acc = {}
        for k in lab:
            acc[k] = {h: accuracy(runs[k], frames, ev, h) for h in risk.HORIZONS}
            lines.append(f'| {k} | ' + ' | '.join(f"{fmt(acc[k][h]['mse'])} | {fmt(acc[k][h]['qlike'])}"
                                                  for h in risk.HORIZONS) + ' |')
        lines.append('')
        refs = [x for x in a.ref if x in acc]
        pp = [(x, y) for x, y in pairs if x in acc and y in acc]
        if pp:
            lines += [f'### Relative loss vs reference ({eval_name}; paired stationary bootstrap over test days, block 10)',
                      '', '| model | ref | h | ΔMSE % [95% CI] p | ΔQLIKE % [95% CI] p | per-fold ΔQLIKE % |',
                      '|---|---|---|---|---|---|']
            for k, ref in pp:
                if True:
                    for h in risk.HORIZONS:
                        A, B = acc[k][h]['daily'], acc[ref][h]['daily']
                        tm, tq = loss_test(A, B, 'mse'), loss_test(A, B, 'qlike')
                        lines.append(f"| {k} | {ref} | {h} | {tm['rel'] * 100:+.1f} [{tm['lo'] * 100:+.1f}, "
                                     f"{tm['hi'] * 100:+.1f}] {tm['p']:.3f} | {tq['rel'] * 100:+.1f} [{tq['lo'] * 100:+.1f},"
                                     f" {tq['hi'] * 100:+.1f}] {tq['p']:.3f} | "
                                     + ' '.join(f'{x * 100:+.1f}' for x in tq['per_fold']) + ' |')
            lines.append('')
        # overlay with the recommended default policy
        lines += [f'### Overlay, recommended default policy (vt cap1 h30 k0.6 band0.2 smooth0.5, 5bp) on {eval_name}',
                  '', '| model | PORT Sharpe | PORT MDD % | PORT expo | mean per-symbol Sharpe | mean per-symbol MDD % | '
                  + ' | '.join(f'ΔSharpe PORT vs {r} [95% CI] p' for r in refs) + ' |',
                  '|---|---|---|---|---|---|' + '---|' * len(refs)]
        ovs = {k: overlay(runs[k], frames, ev) for k in lab}
        O = {k: ([{s: f[s] for s in ev} for f in bh] if k == 'B&H' else ovs[k]) for k in ['B&H'] + lab}
        ports = {k: [np.mean([f[s]['ret'] for s in ev], 0) for f in o] for k, o in O.items()}
        for k, o in O.items():
            port = ports[k]
            expo = [np.mean([f[s]['pos'] for s in ev]) for f in o]
            ms = [risk.metrics(p) for p in port]
            per_sh = [np.mean([risk.sharpe(f[s]['ret']) for s in ev]) for f in o]
            per_mdd = [np.mean([risk.metrics(f[s]['ret'])['mdd'] for s in ev]) for f in o]
            cells = []
            for r in refs:
                if k in (r, 'B&H'):
                    cells.append('-'); continue
                t = risk.sharpe_diff_test(np.concatenate(port), np.concatenate(ports[r]), B=a.boot)
                cells.append(f"{t['dsharpe']:+.3f} [{t['ci_lo']:+.2f}, {t['ci_hi']:+.2f}] {t['p']:.3f}")
            lines.append(f"| {k} | {fmt([m['sharpe'] for m in ms], 2)} | {fmt([m['mdd'] for m in ms], 1, True)} | "
                         f"{np.mean(expo):.2f} | {fmt(per_sh, 2)} | {fmt(per_mdd, 1, True)} | " + ' | '.join(cells) + ' |')
        lines.append('')
    if a.labels:
        lines += label_ablation(frames, uni, runs.get(a.labels))
    open(a.out, 'w', encoding='utf-8').write('\n'.join(lines) + '\n')
    print('\n'.join(lines))


def label_ablation(frames, uni, run):
    """Global vs per-symbol label definitions (train-split statistics only), test split, h=7."""
    from sklearn.metrics import f1_score, roc_auc_score
    h, j, K = 7, 0, 1.5
    out = ['## Label ablation: global vs per-symbol thresholds (test, h=7)', '',
           '| label | mode | eval | positive/hi-class rate per symbol: mean [min, max] | metric (forecast as score) |',
           '|---|---|---|---|---|']
    for ev_name, ev in (('orig', pooled.ORIG), ('universe', uni)):
        for mode in ('global', 'symbol'):
            f1s, rates, aucs, hrate = [], [], [], []
            for meta in run:
                tr, va, L = meta['bounds']
                y = {s: risk.future_logvol(frames[s]['close'].values, h)[0] for s in ev}
                thr = pooled.regime_thresholds(y, tr, h, mode)
                p = {s: full_pred(meta, s, len(frames[s]))[:, j] for s in ev}
                pthr = pooled.regime_thresholds(p, tr + (va - tr), h, mode, warm=tr)   # forecast terciles on val
                sig = pooled.barrier_sigma({s: frames[s]['close'].values for s in ev}, tr, mode)
                yt, yp, sc, hb = [], [], [], []
                for s in ev:
                    t = np.arange(va, L - h)
                    rt = pooled.regime_labels(y[s][t], thr[s]); rp = pooled.regime_labels(p[s][t], pthr[s])
                    m = np.isfinite(rt) & np.isfinite(rp); yt.append(rt[m]); yp.append(rp[m])
                    rates.append(np.mean(rt[m] == 2))
                    _, hit = pooled.barrier_labels(frames[s]['close'].values, h, K, sig[s])
                    hh = hit[t]; mm = np.isfinite(hh)
                    hrate.append(np.mean(hh[mm])); hb.append(hh[mm]); sc.append((p[s][t] - np.log(sig[s]))[mm])
                f1s.append(f1_score(np.concatenate(yt), np.concatenate(yp), average='macro'))
                aucs.append(roc_auc_score(np.concatenate(hb), np.concatenate(sc)))
            out.append(f'| regime tercile | {mode} | {ev_name} | high-tercile rate {np.mean(rates):.2f} '
                       f'[{np.min(rates):.2f}, {np.max(rates):.2f}] | macro-F1 {fmt(f1s, 3)} |')
            out.append(f'| barrier k={K}·σ·√h | {mode} | {ev_name} | hit rate {np.mean(hrate):.2f} '
                       f'[{np.min(hrate):.2f}, {np.max(hrate):.2f}] | AUC {fmt(aucs, 3)} |')
    out.append('')
    return out


def quality_main(a):
    frames, q, dropped = universe_frames()
    os.makedirs(OUT, exist_ok=True)
    q.to_csv(os.path.join(OUT, 'quality.csv'))
    print(q.to_string())
    print('kept', len(frames), 'dropped', dropped)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    sub.add_parser('quality')
    r = sub.add_parser('run')
    r.add_argument('--set', choices=['orig', 'universe'], default='orig')
    r.add_argument('--train', choices=['pooled', 'per_symbol'], default='pooled')
    r.add_argument('--methods', nargs='+', default=['harx'])
    r.add_argument('--target-norm', default='none')
    r.add_argument('--feat-norm', default='global')
    r.add_argument('--commonality', action='store_true')
    r.add_argument('--earnings', choices=['proxy', 'own'], default='proxy',
                   help="earnings dates: AAPL+GOOGL proxy for every other symbol (default) or each stock's own")
    r.add_argument('--harnet-params', default=None)
    r.add_argument('--ens-members', nargs='*', default=None)
    r.add_argument('--folds', type=int, default=3)
    r.add_argument('--only-folds', nargs='*', type=int, default=None)
    r.add_argument('--force', action='store_true')
    r.add_argument('--tag', required=True)
    p = sub.add_parser('report')
    p.add_argument('--spec', required=True, help='lines "label | run_tag__method"')
    p.add_argument('--ref', nargs='*', default=['harx'], help='overlay Sharpe-test references')
    p.add_argument('--pairs', nargs='*', default=[], help='loss tests "model:ref" (labels)')
    p.add_argument('--labels', default=None, help='label of the run used for the label ablation')
    p.add_argument('--boot', type=int, default=4000)
    p.add_argument('--orig-only', action='store_true', help='only the original 4 symbols are needed')
    p.add_argument('--out', default=os.path.join(OUT, 'report.md'))
    a = ap.parse_args()
    {'run': run_main, 'report': report_main, 'quality': quality_main}[a.cmd](a)


if __name__ == '__main__':
    main()
