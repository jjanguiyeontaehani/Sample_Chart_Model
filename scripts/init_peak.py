"""Init / lr peak sweep driver for ``scripts/grokking.py stock`` runs (branch exp/init-peak).

    python scripts/init_peak.py run --spec runs/initpeak/spec_stage1.txt --jobs 3     # resumable parallel queue
    python scripts/init_peak.py analyze                                                # leaderboard + overlay PNGs

Spec file: one run per line, ``<name> | <grokking.py stock arguments>`` (``#`` comments). ``run`` starts up to
``--jobs`` processes at a time and skips runs whose ``runs/initpeak/<name>.json`` exists, so a stopped queue can be
restarted with the same command. Each run writes its JSON to ``runs/initpeak`` (``--out``) and its log to
``runs/initpeak/logs/<name>.log``.

``analyze`` (validation only): early-best val (min val loss up to the memorization step, or over the whole run if the
train set is never memorized), peak height = max val after memorization - early best (0 if never memorized),
memorization step, final val, weight norm at the start / at memorization / at the end. Rank within each
(target, set) by early-best val, ties by peak height. Test columns appear only for runs evaluated with
``grokking.py stock --test-only`` (top settings, once).
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
import time

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
OUT = os.path.join(ROOT, 'runs', 'initpeak')
PY = sys.executable


def read_spec(path):
    runs = []
    for line in open(path, encoding='utf-8'):
        line = line.split('#', 1)[0].strip()
        if line:
            name, args = (x.strip() for x in line.split('|', 1))
            runs.append((name, args))
    return runs


def run_main(a):
    runs = [r for r in read_spec(a.spec) if not os.path.exists(os.path.join(OUT, f'{r[0]}.json'))]
    os.makedirs(os.path.join(OUT, 'logs'), exist_ok=True)
    print(f'{len(runs)} runs to do, {a.jobs} at a time', flush=True)
    active = []
    while runs or active:
        while runs and len(active) < a.jobs:
            name, args = runs.pop(0)
            cmd = [PY, '-X', 'utf8', os.path.join(ROOT, 'scripts', 'grokking.py'), 'stock', '--name', name,
                   '--out', OUT] + shlex.split(args)
            log = open(os.path.join(OUT, 'logs', f'{name}.log'), 'w', encoding='utf-8')
            active.append((name, subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=ROOT), log, time.time()))
            print(f'start {name}', flush=True)
        time.sleep(2)
        for item in list(active):
            name, p, log, t0 = item
            if p.poll() is not None:
                log.close(); active.remove(item)
                print(f'done {name} rc={p.returncode} {time.time() - t0:.0f}s', flush=True)


# ============================================================================================== analyze
def metrics(r):
    h = r['hist']; s = r['summary']; mem = s.get('mem_step')
    vals = [(x['step'], x['val_loss']) for x in h]
    upto = [v for v in vals if mem is None or v[0] <= mem]
    eb = min(upto, key=lambda v: v[1])
    post = [v for v in vals if mem is not None and v[0] > mem]
    peak = max(post, key=lambda v: v[1]) if post else None
    wn = {x['step']: x['wnorm'] for x in h}
    steps = [x['step'] for x in h]
    w_mem = wn[min((st for st in steps if mem is not None and st >= mem), default=steps[-1])]
    out = {'early_best': eb[1], 'early_best_step': eb[0], 'mem_step': mem,
           'peak': peak[1] if peak else None, 'peak_step': peak[0] if peak else None,
           'peak_height': max(0.0, peak[1] - eb[1]) if peak else 0.0,
           'rise': max([v[1] for v in vals if v[0] > eb[0]], default=eb[1]) - eb[1],
           'final': vals[-1][1], 'steps': steps[-1], 'w0': wn[steps[0]], 'w_mem': w_mem, 'w_end': wn[steps[-1]],
           'secs': s.get('secs')}
    for k in ('test_best', 'test_final'):
        if k in s:
            out[k] = s[k]
    return out


def setting(args):
    keys = ('init_scale', 'lr', 'warmup', 'wd', 'sched', 'head_zero', 'res_scale', 'emb_std', 'dim', 'layers',
            'window', 'bs')
    d = {k: args.get(k) for k in keys}
    parts = [f"a{d['init_scale']:g}", f"lr{d['lr']:g}", f"wu{d['warmup']}", f"wd{d['wd']:g}"]
    if d['sched'] and d['sched'] != 'const':
        parts.append(d['sched'])
    if d['head_zero']:
        parts.append('hz')
    if d['res_scale']:
        parts.append('rs')
    if d['emb_std']:
        parts.append(f"emb{d['emb_std']:g}")
    if (d['dim'], d['layers'], d['window']) != (32, 2, 16):
        parts.append(f"d{d['dim']}L{d['layers']}W{d['window']}")
    if d['bs']:
        parts.append(f"bs{d['bs']}")
    if args.get('seed'):
        parts.append(f"seed{args['seed']}")
    return ' '.join(parts)


def load_runs():
    out = []
    for f in sorted(os.listdir(OUT)):
        if f.endswith('.json'):
            r = json.load(open(os.path.join(OUT, f)))
            if isinstance(r, dict) and r.get('kind') == 'stock':
                out.append(r)
    return out


def fmt(v, d=4):
    return '-' if v is None else f'{v:.{d}f}' if isinstance(v, float) else str(v)


def analyze_main(a):
    runs = load_runs()
    groups = {}
    for r in runs:
        ar = r['args']; groups.setdefault((ar['target'], ar['set']), []).append((r, metrics(r)))
    lines = ['# init / lr peak sweep: leaderboard (validation only; test only where marked)', '',
             'early best = min val loss up to memorization; peak height = max val after memorization - early best '
             '(0 = never memorized in the run); rise after best = max val after the early-best step - early best (also when '
             'never memorized); w = weight norm at start / memorization / end.', '']
    for (tgt, st), rows in sorted(groups.items()):
        rows.sort(key=lambda x: (x[1]['early_best'], x[1]['peak_height']))
        lines += [f'## {tgt} / {st} ({len(rows)} runs)', '',
                  '| # | setting | early best (step) | mem step | peak (step) | peak height | rise after best | final | '
                  'w0 / w_mem / w_end | steps | secs | test@best |', '|---|---|---|---|---|---|---|---|---|---|---|---|']
        for i, (r, m) in enumerate(rows, 1):
            tb = m.get('test_best')
            tbs = '-' if not tb else ' / '.join(f'{k[5:]} {v:.4f}' for k, v in tb.items())
            lines.append(f"| {i} | {setting(r['args'])} | {m['early_best']:.4f} ({m['early_best_step']}) | "
                         f"{fmt(m['mem_step'])} | {fmt(m['peak'])} ({fmt(m['peak_step'])}) | {m['peak_height']:.4f} | {m['rise']:.4f} | "
                         f"{m['final']:.4f} | {m['w0']:.1f} / {m['w_mem']:.1f} / {m['w_end']:.1f} | {m['steps']} | "
                         f"{fmt(m['secs'], 0)} | {tbs} |")
        lines.append('')
    # settings run with several seeds: mean +- std over seeds
    agg = {}
    for (tgt, st), rows in groups.items():
        for r, m in rows:
            key = (tgt, st, setting({**r['args'], 'seed': 0}))
            agg.setdefault(key, []).append(m)
    multi = sorted((k, v) for k, v in agg.items() if len(v) > 1)
    if multi:
        lines += ['## settings with several seeds (mean ± std)', '',
                  '| target / set | setting | seeds | early best | rise after best | final |', '|---|---|---|---|---|---|']
        for (tgt, st, lab), v in multi:
            ms = lambda k: f"{np.mean([x[k] for x in v]):.4f}±{np.std([x[k] for x in v]):.4f}"
            lines.append(f'| {tgt} / {st} | {lab} | {len(v)} | {ms("early_best")} | {ms("rise")} | {ms("final")} |')
        lines.append('')
    open(os.path.join(OUT, 'leaderboard_sweep.md'), 'w', encoding='utf-8').write('\n'.join(lines) + '\n')
    print('\n'.join(lines))
    if a.plots:
        overlays(groups)


def overlays(groups):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    os.makedirs(os.path.join(OUT, 'plots'), exist_ok=True)
    for (tgt, st), rows in groups.items():
        for axis, fixed in (('init_scale', {'lr': 1e-3}), ('lr', {'init_scale': 1.0})):
            sel = [(r, m) for r, m in rows if all(r['args'].get(k) == v for k, v in fixed.items())
                   and r['args'].get('warmup') == 100 and r['args'].get('wd') == 1.0
                   and not r['args'].get('head_zero') and not r['args'].get('res_scale')
                   and r['args'].get('sched', 'const') == 'const' and not r['args'].get('emb_std')]
            if len(sel) < 2:
                continue
            sel.sort(key=lambda x: x[0]['args'][axis])
            fig, ax = plt.subplots(1, 2, figsize=(12, 4))
            cols = plt.cm.viridis(np.linspace(0, 0.9, len(sel)))
            for c, (r, m) in zip(cols, sel):
                h = r['hist']; x = np.log10([q['step'] for q in h])
                lab = f"{axis}={r['args'][axis]:g}"
                ax[0].plot(x, [q['val_loss'] for q in h], color=c, label=lab)
                ax[1].plot(x, [q['train_loss'] for q in h], color=c, label=lab)
            ax[0].set_title(f'{tgt}/{st}: val loss (fixed {fixed})'); ax[1].set_title('train loss')
            for a_ in ax:
                a_.set_xlabel('log10(step)'); a_.legend(fontsize=8)
            if tgt == 'sig':
                ax[0].set_ylim(top=min(ax[0].get_ylim()[1], 3.0))
            fig.tight_layout(); fig.savefig(os.path.join(OUT, 'plots', f'{tgt}_{st}_{axis}.png'), dpi=100)
            plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    r = sub.add_parser('run'); r.add_argument('--spec', required=True); r.add_argument('--jobs', type=int, default=3)
    z = sub.add_parser('analyze'); z.add_argument('--no-plots', dest='plots', action='store_false')
    a = ap.parse_args(argv)
    {'run': run_main, 'analyze': analyze_main}[a.cmd](a)


if __name__ == '__main__':
    main()
