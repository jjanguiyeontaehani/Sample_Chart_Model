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


# ========================================================================================== transformer
def _vol_exp():
    import importlib.util
    spec = importlib.util.spec_from_file_location('vol_exp', os.path.join(ROOT, 'scripts', 'vol_exp.py'))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


def tf_stats(P, close, last, tr):
    """Train-only statistics of a forecast, same definition as ``VolForecaster.fit`` (target_unit='bar')."""
    out = {}
    for j, h in enumerate(risk.HORIZONS):
        t = np.arange(risk.WARM, max(tr - h, risk.WARM)); _, rv2 = risk.future_logvol(close, h)
        p = P[t, j]; dm = (last[t] > 0) & np.isfinite(p); cm = np.isfinite(rv2[t]) & np.isfinite(p)
        out[str(h)] = {'median': float(np.median(p[dm])), 'q33': float(np.quantile(p[dm], 1 / 3)),
                       'q67': float(np.quantile(p[dm], 2 / 3)),
                       'var_scale': float(np.mean(rv2[t][cm] / np.exp(2 * p[cm])))}
    return out


TF_HP = ('tf_window', 'tf_dim', 'tf_layers', 'tf_drop', 'tf_lr', 'tf_bs', 'tf_epochs', 'tf_patience', 'gather_dtype',
         'tf_shuffle', 'tf_share', 'tf_loops', 'tf_opt', 'tf_muon_lr', 'tf_wd', 'tf_ema', 'tf_noise', 'tf_crop',
         'tf_symdrop', 'tf_eval_every', 'tf_grad_accum', 'tf_sched', 'tf_warmup', 'tf_min_lr_ratio',
         'tf_init_scale', 'tf_head_zero', 'tf_res_scale', 'tf_heads', 'tf_ff', 'tf_attn_drop', 'tf_beta1',
         'tf_beta2', 'tf_eps', 'tf_clip', 'tf_loss', 'tf_huber_delta')


def _accum(v):
    """``--tf-grad-accum`` value: 'epoch' or a positive int."""
    if v == 'epoch':
        return v
    k = int(v)
    if k < 1:
        raise argparse.ArgumentTypeError('grad accum must be >= 1 or "epoch"')
    return k


def run_tf(a, fr, syms, feats, bounds):
    """Transformer vol head (``scripts/vol_exp.TF``) pooled over ``syms`` with the GPU window gather
    (``model/window_gather.py``): one fp32/bf16 device tensor of all symbols' scaled features, windows gathered per
    minibatch. Same folds / purging as the other methods (train t in [WARM, tr - h), early stopping on
    [tr, va - h), forecasts for every bar of [WARM, L)). Feature scaling = train-row mean/std of all symbols
    (symbol dummies unscaled), clip +-8, NaN -> 0; targets standardised with the train mean/std per horizon.
    One run tag per seed (``<tag>_s<k>__tf``) plus the seed mean (``<tag>_sens__tf``)."""
    import torch
    from window_gather import WindowGather, peak_rss_mb
    V = _vol_exp(); W = a.tf_window; Hs = risk.HORIZONS
    cols = list(feats[syms[0]].columns); symc = np.array([c.startswith('sym_') for c in cols])
    raw = [feats[s].values.astype(np.float32) for s in syms]
    Ys = [np.stack([risk.future_logvol(fr[s]['close'].values, h)[0] for h in Hs], 1) for s in syms]
    for f, (tr, va, L) in enumerate(bounds):
        if a.only_folds and f not in a.only_folds:
            continue
        tags = [f'{a.tag}_s{k}__tf' for k in a.tf_seeds] + ([f'{a.tag}_sens__tf'] if len(a.tf_seeds) > 1 else [])
        if all(os.path.exists(os.path.join(OUT, 'runs', t, f'f{f}.json')) for t in tags) and not a.force:
            continue
        t0 = time.time()
        Xt = np.concatenate([x[risk.WARM:tr] for x in raw])
        mu = np.nanmean(Xt, 0); sd = np.nanstd(Xt, 0) + 1e-6; mu[symc] = 0; sd[symc] = 1; del Xt
        G = WindowGather([np.nan_to_num(np.clip((x - mu) / sd, -8, 8)) for x in raw], W, 'cuda', a.gather_dtype)

        def split(lo, end):   # per-sample targets, each horizon purged at the split end
            st = G.starts([(i, lo, end - min(Hs)) for i in range(len(syms))]); sym, t = G.locate(st)
            y = np.concatenate([Ys[i][t[sym == i]] for i in range(len(syms))])
            for j, h in enumerate(Hs):
                y[t >= end - h, j] = np.nan
            return st, y
        st_tr, y_tr = split(risk.WARM, tr); st_va, y_va = split(tr, va)
        ym, ys = np.nanmean(y_tr, 0), np.nanstd(y_tr, 0)
        st_all = G.starts([(i, risk.WARM, L) for i in range(len(syms))]); sym_all, t_all = G.locate(st_all)
        prep_s = time.time() - t0
        print(f'[tf] fold {f}: {len(st_tr)} train / {len(st_va)} val samples, base {G.nbytes() / 2 ** 20:.0f} MB '
              f'({a.gather_dtype}), prep {prep_s:.0f}s, cpu peak {peak_rss_mb():.0f} MB', flush=True)
        fulls = []
        for k, tag in zip(a.tf_seeds, tags):
            rd = os.path.join(OUT, 'runs', tag)
            if (os.path.exists(os.path.join(rd, f'f{f}.npz')) and os.path.exists(os.path.join(rd, f'f{f}_train.npz'))
                    and not a.force):   # resume (the seed-mean's train-only stats need the train-range forecasts)
                full, trp = dict(np.load(os.path.join(rd, f'f{f}.npz'))), dict(np.load(os.path.join(rd, f'f{f}_train.npz')))
                fulls.append({s: np.r_[trp[s], full[s], np.full((len(fr[s]) - L, len(Hs)), np.nan)] for s in syms})
                continue
            t1 = time.time(); torch.cuda.reset_peak_memory_stats()
            m = V.TF(len(cols), len(Hs), 'vol', W=W, d=a.tf_dim, layers=a.tf_layers, drop=a.tf_drop, seed=k,
                     share=a.tf_share, loops=a.tf_loops, init_scale=a.tf_init_scale, head_zero=a.tf_head_zero,
                     res_scale=a.tf_res_scale, heads=a.tf_heads, ff=a.tf_ff, attn_drop=a.tf_attn_drop)
            m.shuffle_mode = a.tf_shuffle
            m.fit(G, st_tr, (y_tr - ym) / ys, st_va, (y_va - ym) / ys, epochs=a.tf_epochs, patience=a.tf_patience,
                  lr=a.tf_lr, bs=a.tf_bs, wd=a.tf_wd, opt=a.tf_opt, muon_lr=a.tf_muon_lr, ema=a.tf_ema,
                  noise=a.tf_noise, crop=a.tf_crop, symdrop=a.tf_symdrop, sym_cols=np.flatnonzero(symc),
                  eval_every=a.tf_eval_every, grad_accum=a.tf_grad_accum, sched=a.tf_sched, warmup=a.tf_warmup,
                  min_lr_ratio=a.tf_min_lr_ratio, betas=(a.tf_beta1, a.tf_beta2), eps=a.tf_eps, clip=a.tf_clip,
                  loss=a.tf_loss, huber_delta=a.tf_huber_delta, qlike_scale=ys)
            o = m.predict(G, st_all) * ys + ym
            full = {s: np.full((len(fr[s]), len(Hs)), np.nan) for s in syms}
            for i, s in enumerate(syms):
                q = sym_all == i; full[s][t_all[q]] = o[q]
            fulls.append(full)
            info = {'best_ep': m.best_ep, 'best_epoch_frac': m.best_epoch_frac, 'evals_per_epoch': m.evals_per_epoch,
                    'steps_per_epoch': m.steps_per_epoch, 'best_step': m.best_step, 'n_steps': m.n_steps,
                    'n_params': int(sum(p.numel() for p in m.net.parameters())), 'val_hist': m.hist, 'train_loss': m.train_loss, 'epoch_secs': m.epoch_secs,
                    'train_secs': m.train_secs, 'n_train': int(len(st_tr)),
                    'samples_per_s': float(len(st_tr) * len(m.train_secs) / sum(m.train_secs)),
                    'gpu_peak_mb': torch.cuda.max_memory_allocated() / 2 ** 20, 'cpu_peak_mb': peak_rss_mb(),
                    'base_mb': G.nbytes() / 2 ** 20, 'prep_secs': prep_s}
            _save_tf(a, tag, f, (tr, va, L), full, fr, feats, syms, info, time.time() - t1)
            print(f'[{tag}] fold {f}: best_ep {m.best_ep} epochs {len(m.hist)} {np.mean(m.train_secs):.1f}s/epoch '
                  f'{info["samples_per_s"]:.0f} samples/s gpu peak {info["gpu_peak_mb"]:.0f} MB '
                  f'{time.time() - t1:.0f}s', flush=True)
            del m; torch.cuda.empty_cache()
        if len(fulls) > 1:
            ens = {s: np.mean([x[s] for x in fulls], 0) for s in syms}
            _save_tf(a, tags[-1], f, (tr, va, L), ens, fr, feats, syms, {'seeds': list(a.tf_seeds)}, time.time() - t0)
        del G; torch.cuda.empty_cache()


def _save_tf(a, tag, f, b, full, fr, feats, syms, info, secs):
    tr, va, L = b; d = os.path.join(OUT, 'runs', tag); os.makedirs(d, exist_ok=True)
    np.savez_compressed(os.path.join(d, f'f{f}.npz'), **{s: full[s][tr:L].astype(np.float32) for s in syms})
    np.savez_compressed(os.path.join(d, f'f{f}_train.npz'), **{s: full[s][:tr].astype(np.float32) for s in syms})
    stats = {s: tf_stats(full[s], fr[s]['close'].values, feats[s]['last'].values, tr) for s in syms}
    json.dump({'tag': a.tag, 'method': 'tf', 'set': a.set, 'train': 'pooled', 'fold': f, 'bounds': [tr, va, L],
               'target_norm': 'global', 'feat_norm': 'global', 'commonality': a.commonality, 'earnings': a.earnings,
               'tf_params': {k: getattr(a, k) for k in TF_HP}, 'stats': stats, 'info': {'tf': info}, 'secs': secs},
              open(os.path.join(d, f'f{f}.json'), 'w'), default=float)


# ================================================================================================= run
def run_main(a):
    frames, _, _ = universe_frames(only_orig=(a.set == 'orig' and not a.commonality))
    syms = symbol_set(a.set, frames)
    fr = {s: frames[s] for s in syms}
    feats = features(frames, syms, a.commonality, a.earnings)
    bounds = fold_bounds(frames, a.folds)
    hp = json.loads(a.harnet_params) if a.harnet_params else {}
    if 'tf' in a.methods:
        if a.train != 'pooled' or a.target_norm != 'none' or a.feat_norm != 'global':
            raise SystemExit('tf: only --train pooled with the default (global) normalisation')
        run_tf(a, fr, syms, feats, bounds)
    for meth in [m for m in a.methods if m != 'tf']:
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
    t = r.add_argument_group('tf (method "tf": Transformer vol head, GPU window gather)')
    t.add_argument('--tf-seeds', nargs='+', type=int, default=[0, 1, 2])
    t.add_argument('--tf-window', type=int, default=64)
    t.add_argument('--tf-dim', type=int, default=64)
    t.add_argument('--tf-layers', type=int, default=2)
    t.add_argument('--tf-drop', type=float, default=0.1)
    t.add_argument('--tf-lr', type=float, default=5e-4)
    t.add_argument('--tf-bs', type=int, default=512)
    t.add_argument('--tf-epochs', type=int, default=30)
    t.add_argument('--tf-patience', type=int, default=4)
    t.add_argument('--tf-shuffle', choices=['numpy', 'device'], default='numpy')
    t.add_argument('--gather-dtype', choices=['fp32', 'bf16'], default='fp32')
    t.add_argument('--tf-share', action='store_true', help='weight-tied looped depth (the --tf-layers unique layers)')
    t.add_argument('--tf-loops', type=int, default=1, help='with --tf-share: times the shared layers are applied')
    t.add_argument('--tf-opt', choices=['adamw', 'muon'], default='adamw',
                   help='muon = torch.optim.Muon on 2D hidden matrices (qkv/out/FFN), AdamW for the rest')
    t.add_argument('--tf-muon-lr', type=float, default=None, help='Muon lr (match_rms_adamw scaling); default --tf-lr')
    t.add_argument('--tf-wd', type=float, default=0.05)
    t.add_argument('--tf-ema', type=float, default=0.0, help='EMA-of-weights decay (0 = off), e.g. 0.999')
    t.add_argument('--tf-noise', type=float, default=0.0, help='train-only Gaussian input noise (train-std units)')
    t.add_argument('--tf-crop', type=float, default=1.0, help='train-only random context crop, min fraction of W')
    t.add_argument('--tf-symdrop', type=float, default=0.0, help='train-only prob. of zeroing the symbol dummies')
    t.add_argument('--tf-eval-every', type=int, default=1, help='val evaluations per epoch (patience counts evals)')
    t.add_argument('--tf-grad-accum', type=_accum, default=1,
                   help='batches per optimizer step: 1 (default) | K | "epoch" (one step per epoch, full-epoch mean grad)')
    t.add_argument('--tf-sched', choices=['const', 'cosine', 'linear'], default='const',
                   help='LR schedule per optimizer step (cosine: linear warmup + cosine over epochs x steps/epoch)')
    t.add_argument('--tf-warmup', type=float, default=0.0, help='warmup fraction of the planned optimizer steps')
    t.add_argument('--tf-min-lr-ratio', type=float, default=0.0, help='cosine floor as a fraction of the lr')
    t.add_argument('--tf-init-scale', type=float, default=1.0, help='init alpha: x all >=2-D weights except pos')
    t.add_argument('--tf-head-zero', action='store_true', help='zero-init the output head')
    t.add_argument('--tf-res-scale', action='store_true', help='residual out-projections x 1/sqrt(2 layers) at init')
    t.add_argument('--tf-heads', type=int, default=4)
    t.add_argument('--tf-ff', type=int, default=2, help='FFN width as a multiple of --tf-dim')
    t.add_argument('--tf-attn-drop', type=float, default=None, help='attention-weight dropout (default = --tf-drop)')
    t.add_argument('--tf-beta1', type=float, default=0.9)
    t.add_argument('--tf-beta2', type=float, default=0.999)
    t.add_argument('--tf-eps', type=float, default=1e-8)
    t.add_argument('--tf-clip', type=float, default=1.0, help='grad-norm clip (<= 0: off)')
    t.add_argument('--tf-loss', choices=['mse', 'huber', 'qlike'], default='mse',
                   help='vol loss on the standardised log-RV targets (early stopping uses the same loss)')
    t.add_argument('--tf-huber-delta', type=float, default=1.0)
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
