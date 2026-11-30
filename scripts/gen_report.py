"""Generalization comparison report for the 64-symbol pooled Transformer vol head (runs of scripts/pooled_exp.py).

Spec lines ``label | rows`` where rows is one of
    tag                       one run (e.g. uni_earn__harx, g_d32_s0__tf)
    seeds:tagA,tagB,...       independent seeds of one config: metrics mean±std over all fold x seed runs;
                              Δ vs the reference is paired by fold *and* seed when the reference is a seeds: row
Seed ensembles are the ``<tag>_sens__tf`` runs written by ``pooled_exp.py run --methods tf`` (prediction mean;
the train-only var_scale needs train-range forecasts, which the saved npz files do not hold).

    python scripts/gen_report.py --spec runs/gen/spec.txt --ref "TF base (P4)" --out runs/gen/report.md

Columns: val = min early-stopping val loss (standardised MSE over both horizons, mean over folds; the selection
criterion), test MSE/QLIKE h7/h30 (day-averaged, as in pooled_exp report), epochs-to-best (epochs of training at
the selected weights), steps-to-best (optimizer steps at the selected weights), wall time per fold (training + prediction), Δ test MSE/QLIKE vs --ref with per-fold signs.
"""
import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
sys.path.insert(0, os.path.join(ROOT, 'model'))
import pooled_exp as PE  # noqa: E402
import risk  # noqa: E402


def tf_info(meta):
    i = meta.get('info', {}).get('tf', {})
    if 'val_hist' not in i:
        return None
    frac = i.get('best_epoch_frac', i['best_ep'] + 1)
    steps = i.get('best_step')
    if steps is None and 'n_train' in i:   # runs before grad_accum: one optimizer step per batch
        bs = meta.get('tf_params', {}).get('tf_bs') or 512
        steps = frac * -(-int(i['n_train']) // int(bs))
    return {'val': float(np.min(i['val_hist'])), 'ep': float(frac), 'secs': float(meta['secs']),
            'n_params': i.get('n_params'), 'steps': None if steps is None else float(steps)}


def fmt(v, d=4):
    v = np.asarray(v, float)
    return f'{np.mean(v):.{d}f}±{np.std(v):.{d}f}' if len(v) > 1 else f'{v[0]:.{d}f}'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--spec', required=True)
    ap.add_argument('--ref', required=True, help='label of the reference row for Δ')
    ap.add_argument('--extra-refs', nargs='*', default=[], help='labels: also print paired bootstrap Δ vs these')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    frames, _, _ = PE.universe_frames()
    syms = PE.symbol_set('universe', frames);     rows = []
    for line in open(a.spec, encoding='utf-8'):
        if not line.strip() or line.startswith('#'):
            continue
        label, spec = [x.strip() for x in line.split('|')[:2]]
        if spec.startswith('seeds:'):
            tags = spec[6:].split(','); runs = [PE.load_run(t) for t in tags]; kind = 'seeds'
        else:
            runs = [PE.load_run(spec)]; kind = 'one'
        if any(r is None for r in runs):
            print('missing', label, spec); continue
        acc = [{h: PE.accuracy(r, frames, syms, h) for h in risk.HORIZONS} for r in runs]
        infos = [[tf_info(m) for m in r] for r in runs]
        rows.append(dict(label=label, kind=kind, runs=runs, acc=acc, infos=infos))
        print('loaded', label, flush=True)
    R = {r['label']: r for r in rows}
    ref = R[a.ref]
    head = ('| variant | n | val loss | h7 MSE | h7 QLIKE | h30 MSE | h30 QLIKE | Δh7 MSE % | Δh30 MSE % | '
            'Δh7 QLIKE % | Δh30 QLIKE % | improved (fold×seed) | epochs-to-best | steps-to-best | wall s/fold |')
    lines = ['# 64-symbol pooled TF vol head: generalization levers (test, walk-forward 3 folds)', '',
             f'Δ = relative test loss vs `{a.ref}`, paired by fold (and seed for seeds rows); improved = share of '
             'paired fold(×seed) cells with lower h7+h30 MSE.', '', head, '|' + '---|' * 15]
    js = []
    for r in rows:
        n = len(r['runs']) * 3
        cell = lambda h, k: fmt([x for ac in r['acc'] for x in ac[h][k]])
        vals = [i['val'] for inf in r['infos'] for i in inf if i]
        eps = [i['ep'] for inf in r['infos'] for i in inf if i]
        secs = [i['secs'] for inf in r['infos'] for i in inf if i]
        stp = [i['steps'] for inf in r['infos'] for i in inf if i and i.get('steps') is not None]
        # paired deltas
        if r['kind'] == 'seeds' and ref['kind'] == 'seeds' and len(ref['acc']) >= len(r['acc']):
            pairs = list(zip(r['acc'], ref['acc'][:len(r['acc'])]))
        else:
            pairs = [(ac, ref['acc'][0]) for ac in r['acc']]
        d = {}
        for h in risk.HORIZONS:
            for k in ('mse', 'qlike'):
                d[(h, k)] = [x / y - 1 for A, B in pairs for x, y in zip(A[h][k], B[h][k])]
        imp = [((A[7]['mse'][f] + A[30]['mse'][f]) < (B[7]['mse'][f] + B[30]['mse'][f])) for A, B in pairs for f in range(3)]
        dd = lambda h, k: f"{np.mean(d[(h, k)]) * 100:+.1f}"
        wall = f"{np.mean(secs):.0f}" if secs else '-'
        ep_s = fmt(eps, 2) if eps else '-'
        if r is ref:
            dcells = '- | - | - | - | -'
        else:
            dcells = ' | '.join(dd(h, k) for h, k in ((7, 'mse'), (30, 'mse'), (7, 'qlike'), (30, 'qlike'))) + f' | {sum(imp)}/{len(imp)}'
        lines.append(f"| {r['label']} | {n} | {fmt(vals) if vals else '-'} | {cell(7, 'mse')} | {cell(7, 'qlike')} | "
                     f"{cell(30, 'mse')} | {cell(30, 'qlike')} | {dcells} | {ep_s} | {fmt(stp, 0) if stp else '-'} | {wall} |")
        js.append({'label': r['label'], 'n': n, 'val': vals, 'eps': eps, 'secs': secs, 'steps': stp,
                   'test': {h: {k: [x for ac in r['acc'] for x in ac[h][k]] for k in ('mse', 'qlike')} for h in risk.HORIZONS},
                   'delta': {f'{h}_{k}': v for (h, k), v in d.items()}})
    for er in a.extra_refs + [a.ref]:
        if er not in R:
            continue
        lines += ['', f'## Paired stationary bootstrap vs `{er}` (concatenated test days, block 10; seeds rows use the '
                  'first run)', '', '| variant | h | ΔMSE % [95% CI] p | ΔQLIKE % [95% CI] p |', '|---|---|---|---|']
        for r in rows:
            if r['label'] == er:
                continue
            for h in risk.HORIZONS:
                A, B = r['acc'][0][h]['daily'], R[er]['acc'][0][h]['daily']
                tm, tq = PE.loss_test(A, B, 'mse', 2000), PE.loss_test(A, B, 'qlike', 2000)
                lines.append(f"| {r['label']} | {h} | {tm['rel'] * 100:+.1f} [{tm['lo'] * 100:+.1f}, {tm['hi'] * 100:+.1f}] "
                             f"{tm['p']:.3f} | {tq['rel'] * 100:+.1f} [{tq['lo'] * 100:+.1f}, {tq['hi'] * 100:+.1f}] {tq['p']:.3f} |")
    open(a.out, 'w', encoding='utf-8').write('\n'.join(lines) + '\n')
    json.dump(js, open(a.out.replace('.md', '.json'), 'w'), default=float)
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
