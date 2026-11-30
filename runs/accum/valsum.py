"""Val-only summary of pooled TF runs: min early-stopping val loss per fold, epochs/steps to best, secs. Usage: valsum.py [glob ...]"""
import json, glob, os, sys, numpy as np
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'pooled', 'runs'))
pats = sys.argv[1:] or ['a_*', 'g_base_s0__tf']
for d in sorted(set(sum([glob.glob(p) for p in pats], []))):
    rows = []
    for f in range(3):
        p = f'{d}/f{f}.json'
        if not os.path.exists(p): rows.append(None); continue
        i = json.load(open(p))['info']['tf']
        if 'val_hist' not in i: rows.append(None); continue
        rows.append((min(i['val_hist']), i.get('best_epoch_frac'), i.get('best_step'), json.load(open(p))['secs']))
    v = [r[0] for r in rows if r]
    print(f"{d:28s} val/fold " + ' '.join(f"{r[0]:.4f}" if r else '  -   ' for r in rows) +
          f" | mean {np.mean(v):.4f} (n={len(v)}) | ep " + ' '.join(f"{r[1]:.2f}" if r and r[1] is not None else '-' for r in rows) +
          " | steps " + ' '.join(str(r[2]) if r else '-' for r in rows) + " | s " + ' '.join(f"{r[3]:.0f}" if r else '-' for r in rows))
