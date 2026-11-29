"""Aggregate runs/vol/results.jsonl -> mean±std tables (over folds x seeds).

    python scripts/vol_report.py [--file runs/vol/results.jsonl] [--split test|val] [--tag-filter _x]
"""
import argparse, json, re
from collections import defaultdict
import numpy as np


def ms(v):
    v = np.asarray([x for x in v if x is not None and np.isfinite(x)], float)
    return f"{v.mean():.3f}±{v.std():.3f}" if len(v) else 'n/a'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--file', default='runs/vol/results.jsonl')
    ap.add_argument('--split', default='test')
    ap.add_argument('--tag-filter', default=None)
    ap.add_argument('--strategy', action='store_true')
    a = ap.parse_args()
    G = defaultdict(list)
    for line in open(a.file):
        r = json.loads(line)
        if a.tag_filter is not None and r.get('tag', '') != a.tag_filter:
            continue
        G[(r['task'], r['feats'], re.sub(r'_s\d+$', '', r['model']), r.get('tag', ''))].append(r)
    for (task, feats, model, tag), rs in sorted(G.items()):
        hs = list(rs[0][a.split].keys())
        keys = list(rs[0][a.split][hs[0]].keys())
        cells = []
        for h in hs:
            cells.append(f"h{h}: " + ' '.join(f"{k}={ms([r[a.split][h][k] for r in rs])}" for k in keys))
        n = f"n={len(rs)} folds={sorted(set(r['fold'] for r in rs))}"
        print(f"{task:3s} {feats:4s} {model:9s} {tag:24s} {n}\n   " + '\n   '.join(cells))
        if a.strategy and a.split == 'test':
            for key in ('strategy_test', 'strategy_test_cap1'):
                if key not in rs[0]:
                    continue
                st = [s for r in rs for s in r[key].values()]
                print(f'   {key} (per symbol x fold): ' + ' '.join(
                      f"{k}={ms([s[k] for s in st])}" for k in ('sh', 'sh_bh', 'mdd', 'mdd_bh', 'tot', 'tot_bh', 'expo', 'turn_yr'))
                      + f" dSharpe={ms([s['sh'] - s['sh_bh'] for s in st])} dMDD={ms([s['mdd'] - s['mdd_bh'] for s in st])}")


if __name__ == '__main__':
    main()
