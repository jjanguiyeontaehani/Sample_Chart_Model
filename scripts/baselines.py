"""Non-neural baselines on the same purged chronological splits / walk-forward folds as the Transformer.

For each fold: per-symbol series -> prepare_series -> compute_chronological_splits (same purge gap).
Samples = decision bars t with lagged stationary features. Models (fit on train only, chosen on val,
test reported once): prior/majority, always-up, persistence (zero return), logistic regression,
HistGradientBoosting (signal 3-class + direction at --dir-offset) and ridge (price skill vs persistence).

    python scripts/baselines.py --data data/alpaca/*.csv --folds 3
"""
import argparse, json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "model"))
from model import ModelConfig
from preprocessing import read_price_csv, prepare_series, dense_targets
from evaluate import compute_chronological_splits
from train import walk_forward_length
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import f1_score, accuracy_score

LAGS = (0, 1, 2, 3, 5, 8, 13)


def build(series, lags=LAGS):
    X = series.features; cal = series.calendar
    n = len(X); rows = np.arange(max(lags), n)
    cols = [X[rows - l] for l in lags]
    cols.append(np.stack([np.cumsum(np.r_[0, X[:-1, 0]])[rows] - np.cumsum(np.r_[0, X[:-1, 0]])[rows - 8]], 1))  # 8-bar cum log-ret
    cols.append(cal[rows, :2])
    return rows, np.concatenate(cols, axis=1)


def make_split(series, offs, bh):
    tg = dense_targets(series, offs, bh)
    rows, X = build(series)
    ok = tg["signal_mask"][rows]
    return X[ok], tg["signal"][rows][ok].astype(int), tg["price"][rows][ok], tg["price_mask"][rows][ok].all(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--folds", type=int, default=3)
    ap.add_argument("--dir-offset", type=int, default=7)
    ap.add_argument("--out", default="runs/baselines.jsonl")
    a = ap.parse_args()
    cfg = ModelConfig(); offs = list(cfg.future_offset); di = offs.index(a.dir_offset)
    full = [prepare_series(read_price_csv(p, cfg), cfg, symbol=os.path.basename(p).split("_")[0]) for p in a.data]
    results = []
    for fold in range(a.folds):
        parts = {"train": [], "val": [], "test": []}
        for s in full:
            s = s.slice(slice(0, walk_forward_length(len(s), fold, a.folds, cfg.split_ratios)))
            sp = compute_chronological_splits(len(s), cfg.window_size, offs, cfg.barrier_horizon, 0, cfg.split_ratios, s.timestamps, None)
            for n, sl in zip(parts, (sp.train_slice, sp.val_slice, sp.test_slice)):
                parts[n].append(make_split(s.slice(sl), offs, cfg.barrier_horizon))
        D = {n: tuple(np.concatenate([p[i] for p in v]) for i in range(4)) for n, v in parts.items()}
        mu, sd = D["train"][0].mean(0), D["train"][0].std(0) + 1e-9
        Z = {n: np.clip((D[n][0] - mu) / sd, -10, 10) for n in D}
        ytr = D["train"][1]
        dtr = (D["train"][2][:, di] > 0).astype(int)
        rec = {"fold": fold, "n": {n: len(D[n][1]) for n in D}}
        models = {
            "logreg": LogisticRegression(C=0.01, max_iter=300, class_weight="balanced"),
            "hgb": HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=150, l2_regularization=5.0, class_weight="balanced", random_state=0),
        }
        for name, m in models.items():
            m.fit(Z["train"], ytr)
            dm = type(m)(**m.get_params()).fit(Z["train"], dtr)
            for sp in ("val", "test"):
                f1 = f1_score(D[sp][1], m.predict(Z[sp]), average="macro")
                pr = (D[sp][2][:, di] > 0).astype(int)
                dacc = accuracy_score(pr, dm.predict(Z[sp]))
                rec[f"{name}_{sp}"] = {"macroF1": f1, "dir_acc": dacc, "always_up": pr.mean(), "dir_vs_alwaysup": dacc - max(pr.mean(), 1 - pr.mean())}
        for sp in ("val", "test"):
            maj = np.bincount(D[sp][1] + 1, minlength=3).argmax() - 1
            rec[f"majority_{sp}"] = {"macroF1": f1_score(D[sp][1], np.full_like(D[sp][1], maj), average="macro")}
        rg = Ridge(alpha=1e4).fit(Z["train"], D["train"][2])
        for sp in ("val", "test"):
            y = D[sp][2]; p = rg.predict(Z[sp])
            rec[f"ridge_skill_{sp}"] = {f"k{k}": 1 - np.mean((y[:, i] - p[:, i]) ** 2) / np.mean(y[:, i] ** 2) for i, k in enumerate(offs)}
        results.append(rec); print(json.dumps(rec, default=float, indent=1))
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "a") as f:
        for r in results: f.write(json.dumps(r, default=float) + "\n")


if __name__ == "__main__":
    main()
