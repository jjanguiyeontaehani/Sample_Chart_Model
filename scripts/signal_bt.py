"""Signal backtest realism (R5): same-close vs t+1-open execution, signal vs barrier holding, single-val vs
block-median thresholds, on the HGB 3-class signal baseline (same features/splits as scripts/baselines.py).

Per fold (expanding walk-forward, purged chronological 70/15/15 per symbol): HGB fit on train, signal probs on
every consecutive val/test decision bar, [sell, buy] thresholds chosen on val only, test reported once.
Metrics: equal-weight mean over symbols of evaluate.signal_backtest (hourly bars, 5bp per unit traded).

    python scripts/signal_bt.py --data data/alpaca/{AAPL,GOOGL,QQQ,TQQQ}_1h_alpaca_*.csv --folds 3
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "model"))
sys.path.insert(0, os.path.dirname(__file__))
from baselines import LAGS, build  # noqa: E402
from evaluate import (_macro_f1_3, apply_signal_thresholds, compute_chronological_splits,  # noqa: E402
                      select_signal_thresholds, signal_backtest_over_segments)
from model import ModelConfig  # noqa: E402
from preprocessing import prepare_series, read_price_csv  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402
from train import walk_forward_length  # noqa: E402

# name: (threshold mode, n_blocks, execution used for selection and test, hold)
VARIANTS = {
    "legacy_sameclose_f1": ("val_f1", 1, "same_close", "signal"),
    "nextopen_f1": ("val_f1", 1, "next_open", "signal"),
    "nextopen_sharpe": ("val_sharpe", 1, "next_open", "signal"),
    "nextopen_sharpe_med4": ("val_sharpe", 4, "next_open", "signal"),
    "nextopen_f1_med4": ("val_f1", 4, "next_open", "signal"),
    "barrier_sharpe_med4": ("val_sharpe", 4, "next_open", "barrier"),
    "barrier_f1_med4": ("val_f1", 4, "next_open", "barrier"),
}
KEYS = ("sharpe", "sortino", "mdd", "exposure", "turnover", "strategy_return", "excess_return_vs_buy_and_hold")


def split_arrays(s, rows_from):
    """Consecutive decision bars of one split slice that have bar t+1 inside the slice."""
    rows, X = build(s)
    keep = rows[rows < len(s) - 1]
    X = X[: len(keep)]
    y = s.labels[keep]
    return {"X": X, "y": y, "close": s.close[keep], "next_open": s.open[keep + 1], "next_close": s.close[keep + 1]}


def concat(parts, names):
    segs, off = [], 0
    for nm, p in zip(names, parts):
        segs.append((nm, off, off + len(p["y"])))
        off += len(p["y"])
    out = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    out["segments"] = segs
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--folds", type=int, default=3)
    ap.add_argument("--cost", type=float, default=0.0005)
    ap.add_argument("--out", default="runs/signal_bt")
    a = ap.parse_args()
    cfg = ModelConfig()
    offs = list(cfg.future_offset)
    names = [os.path.basename(p).split("_")[0] for p in a.data]
    full = [prepare_series(read_price_csv(p, cfg), cfg, symbol=n) for p, n in zip(a.data, names)]
    os.makedirs(a.out, exist_ok=True)
    recs = []
    for fold in range(a.folds):
        parts = {"train": [], "val": [], "test": []}
        for s in full:
            s = s.slice(slice(0, walk_forward_length(len(s), fold, a.folds, cfg.split_ratios)))
            sp = compute_chronological_splits(len(s), cfg.window_size, offs, cfg.barrier_horizon, 0,
                                              cfg.split_ratios, s.timestamps, None)
            for nm, sl in zip(parts, (sp.train_slice, sp.val_slice, sp.test_slice)):
                parts[nm].append(split_arrays(s.slice(sl), max(LAGS)))
        D = {k: concat(v, names) for k, v in parts.items()}
        ok = np.isfinite(D["train"]["y"])
        mu, sd = D["train"]["X"][ok].mean(0), D["train"]["X"][ok].std(0) + 1e-9
        Z = {k: np.clip((D[k]["X"] - mu) / sd, -10, 10) for k in D}
        m = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=150, l2_regularization=5.0,
                                           class_weight="balanced", random_state=0)
        m.fit(Z["train"][ok], D["train"]["y"][ok].astype(int))
        P = {k: m.predict_proba(Z[k]) for k in ("val", "test")}  # classes sorted: -1, 0, 1
        ev = {k: {"_signal_probs": P[k], "_true_signals": np.nan_to_num(D[k]["y"], nan=9).astype(int),
                  "_last_closes": D[k]["close"], "_segments": D[k]["segments"], "_next_open": D[k]["next_open"],
                  "_next_close": D[k]["next_close"]} for k in P}
        bt_kw = dict(transaction_cost=a.cost, horizon=cfg.barrier_horizon)
        for name, (mode, nb, ex, hold) in VARIANTS.items():
            sel = select_signal_thresholds(ev["val"], mode=mode, transaction_cost=a.cost, n_blocks=nb,
                                           execution=ex, hold=hold, horizon=cfg.barrier_horizon)
            row = {"fold": fold, "variant": name, "thresholds": sel["thresholds"],
                   "block_thresholds": sel["block_thresholds"]}
            for sp in ("val", "test"):
                sig = apply_signal_thresholds(P[sp], sel["thresholds"])
                bt = signal_backtest_over_segments(D[sp]["close"], D[sp]["next_open"], D[sp]["next_close"], sig,
                                                   D[sp]["segments"], execution=ex, hold=hold, **bt_kw)
                known = np.isfinite(D[sp]["y"])
                row[sp] = {k: bt[k] for k in KEYS} | {"bh_sharpe": bt["bh_sharpe"], "bh_mdd": bt["bh_mdd"],
                                                      "bh_return": bt["buy_and_hold_return"],
                                                      "macro_f1": _macro_f1_3(D[sp]["y"][known].astype(int),
                                                                              sig[known])}
            recs.append(row)
            print(f"[fold {fold}] {name:22s} thr={sel['thresholds']} test sharpe {row['test']['sharpe']:+.2f} "
                  f"(B&H {row['test']['bh_sharpe']:+.2f}) mdd {row['test']['mdd']:.3f} expo "
                  f"{row['test']['exposure']:.2f} turn {row['test']['turnover']:.0f}", flush=True)
    with open(os.path.join(a.out, "records.jsonl"), "w") as f:
        for r in recs:
            f.write(json.dumps(r, default=float) + "\n")
    lines = ["| variant | Sharpe | Sortino | MDD % | exposure | turnover/yr | return % | excess vs B&H %p | F1 |",
             "|---|---|---|---|---|---|---|---|---|"]

    def ms(v, scale=1.0, d=2):
        v = np.asarray(v) * scale
        return f"{v.mean():.{d}f}±{v.std():.{d}f}"
    bh = [r["test"] for r in recs if r["variant"] == "nextopen_f1"]
    lines.append(f"| B&H (t+1 open) | {ms([b['bh_sharpe'] for b in bh])} | | {ms([b['bh_mdd'] for b in bh], 100, 1)} "
                 f"| 1.00 | | {ms([b['bh_return'] for b in bh], 100, 1)} | | |")
    for name in VARIANTS:
        t = [r["test"] for r in recs if r["variant"] == name]
        lines.append(f"| {name} | {ms([x['sharpe'] for x in t])} | {ms([x['sortino'] for x in t])} | "
                     f"{ms([x['mdd'] for x in t], 100, 1)} | {ms([x['exposure'] for x in t])} | "
                     f"{ms([x['turnover'] for x in t], 1, 0)} | {ms([x['strategy_return'] for x in t], 100, 1)} | "
                     f"{ms([x['excess_return_vs_buy_and_hold'] for x in t], 100, 1)} | {ms([x['macro_f1'] for x in t], 1, 3)} |")
    open(os.path.join(a.out, "report.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
