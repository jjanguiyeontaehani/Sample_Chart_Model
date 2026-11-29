"""End-to-end tiny synthetic pipeline through the real CLIs (CPU, a few seconds):

CSV -> preprocess -> 1 epoch training (train.main) -> checkpoint -> load ->
evaluate.main (metrics.jsonl) -> predict.main.
"""
import json

import numpy as np
import pandas as pd

import evaluate
import predict
import train


def _write_ohlcv(path, n=300, seed=0):
    rng = np.random.default_rng(seed)
    close = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.02, n)))
    pd.DataFrame({
        "Date": pd.date_range("2024-01-01 09:00:00", periods=n, freq="h").strftime("%Y-%m-%d %H:%M:%S"),
        "open": close * 1.001, "high": close * 1.004, "low": close * 0.996, "close": close,
        "volume": 1000.0 + np.arange(n) % 7 * 10,
    }).to_csv(path, index=False)


def test_train_checkpoint_evaluate_predict_end_to_end(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # train writes preprocessed_data/, runs/, logs/ relative to cwd
    csv = tmp_path / "SYN_1h.csv"
    _write_ohlcv(csv)
    ckpt = tmp_path / "ckpt" / "m.pt"

    train.main([
        "--data", str(csv), "--epoch", "1", "--device", "cpu", "--seed", "3",
        "--checkpoint-path", str(ckpt), "--log-dir", str(tmp_path / "tb"),
        "--performance-file", str(tmp_path / "runs" / "performance.txt"),
        "--set", "window_size=12", "--set", "future_offset=[1,3,7]", "--set", "barrier_horizon=5",
        "--set", "batch_size=8", "--set", "dim_model=16", "--set", "dim_ff=32",
        "--set", "num_layers=1", "--set", "num_heads=2", "--set", "dropout=0.0",
        "--set", "split_ratios=[0.6,0.2,0.2]", "--set", "tb_profit_take=0.01", "--set", "tb_stop_loss=0.01",
        "--set", f"metrics_log_path={json.dumps(str(tmp_path / 'runs' / 'metrics.jsonl'))}",
    ])
    assert ckpt.exists()
    assert (tmp_path / "runs" / "performance.txt").exists()
    train_records = (tmp_path / "runs" / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(train_records) >= 1

    log = tmp_path / "runs" / "eval.jsonl"
    result = evaluate.main(["--checkpoint", str(ckpt), "--data", str(csv), "--split", "test",
                            "--device", "cpu", "--log-path", str(log)])
    assert np.isfinite(result["loss"]["total"])
    rec = json.loads(log.read_text(encoding="utf-8").splitlines()[-1])
    assert rec["split_name"] == "test" and rec["metadata"]["checkpoint_path"] == str(ckpt)

    pred = predict.main(["--checkpoint", str(ckpt), "--data", str(csv), "--device", "cpu"])
    assert pred["offsets"] == [1, 3, 7]
    assert len(pred["price_ratio"]) == 3 and all(np.isfinite(pred["price_ratio"]))
    assert pred["signal"] in (-1, 0, 1)
