"""Summarise ``model.risk backtest`` variant runs (runs/risk_v/<variant>/records.jsonl, see runs/risk_v/run.sh) into
one table: PORT (equal-weight 4 symbols), test, 5bp, mean±std over folds (``*_dflt`` rows = last fold only).

    python scripts/risk_variants_report.py --variants base calmar mdd carry bar --out runs/risk_v/summary.md
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))


def ms(v, scale=1.0, d=2):
    v = np.asarray(v, float) * scale
    return f'{v.mean():.{d}f}±{v.std():.{d}f}' if len(v) > 1 else f'{v.mean():.{d}f}'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', default=os.path.join(ROOT, 'runs', 'risk_v'))
    ap.add_argument('--variants', nargs='+', default=['base', 'calmar', 'mdd', 'carry', 'bar'])
    ap.add_argument('--forecasters', nargs='+', default=['bh', 'ewma', 'har', 'hgb', 'ens'])
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    lines = ['| variant | forecaster | policy | Sharpe | CAGR % | MDD % | Calmar | expo | turnover/yr | folds |',
             '|---|---|---|---|---|---|---|---|---|---|']
    for v in a.variants:
        f = os.path.join(a.dir, v, 'records.jsonl')
        if not os.path.exists(f):
            continue
        d = pd.DataFrame([json.loads(x) for x in open(f)])
        d = d[(d.cost_bps == 5.0) & (d.symbol == 'PORT') & d.forecaster.isin(a.forecasters)]
        for (m, fam), g in d.groupby(['forecaster', 'family'], sort=False):
            lines.append(f'| {v} | {m} | {fam} | {ms(g.sharpe)} | {ms(g.cagr, 100, 1)} | {ms(g.mdd, 100, 1)} | '
                         f'{ms(g.calmar)} | {g.expo.mean():.2f} | {g.turnover.mean():.1f} | {len(g)} |')
    out = '\n'.join(lines) + '\n'
    if a.out:
        open(a.out, 'w', encoding='utf-8').write(out)
    print(out)


if __name__ == '__main__':
    main()
