import csv
import json
import math
import os

import numpy as np
import pandas as pd
import pytest
import torch

import evaluate
import train
from model import ModelConfig, TransformerModel


def _write_synthetic_csv(path, n_rows=200, start_price=100.0, drift=0.001, seed=0, custom_open=None, custom_close=None):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2024-01-01 09:00:00", periods=n_rows, freq="h")
    if custom_close is not None:
        close = np.asarray(custom_close, dtype=np.float64)
    else:
        rets = rng.normal(drift, 0.01, size=n_rows)
        close = start_price * np.exp(np.cumsum(rets))

    if custom_open is not None:
        open_p = np.asarray(custom_open, dtype=np.float64)
    else:
        open_p = close * (1.0 + rng.normal(0.0, 0.002, size=n_rows))

    labels = rng.choice([-1, 0, 1], size=n_rows, p=[0.25, 0.5, 0.25])
    tb_return = np.clip(1.0 + rng.normal(0.0, 0.03, size=n_rows), 0.5, 1.5)

    cols = [
        "Date",
        "open",
        "close",
        "volume",
        "macd",
        "signal_line",
        "macd_hist",
        "sma_10",
        "sma_20",
        "sma_50",
        "upper_band",
        "lower_band",
        "bollinger_width",
        "rsi",
        "labels",
        "tb_return",
    ]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(cols)
        for i in range(n_rows):
            c = float(close[i])
            o = float(open_p[i])
            writer.writerow(
                [
                    dates[i].strftime("%Y-%m-%d %H:%M:%S"),
                    o,
                    c,
                    1000.0 + i,
                    0.1,
                    0.05,
                    0.05,
                    c,
                    c,
                    c,
                    c * 1.02,
                    c * 0.98,
                    c * 0.04,
                    50.0,
                    int(labels[i]),
                    float(tb_return[i]),
                ]
            )
    return dates


# ---------------------------------------------------------------------------
# 1. Chronological split, purge/embargo gap, barrier horizon, and cross-symbol
# ---------------------------------------------------------------------------


def test_chronological_split_ratios_no_overlap_and_gap():
    spec = evaluate.compute_chronological_splits(
        n_bars=300,
        window_size=16,
        future_offset=[1, 3, 5],
        barrier_horizon=15,
        embargo_bars=4,
        split_ratios=(0.6, 0.2, 0.2),
    )
    # Effective horizon uses max(max(future_offset)=5, barrier_horizon=15) = 15; +4 embargo = 19
    assert spec.effective_horizon == 15
    assert spec.purge_gap == 19
    assert spec.val_slice.start - spec.train_slice.stop == 19
    assert spec.test_slice.start - spec.val_slice.stop == 19

    # Raw bar index sets must be completely disjoint
    tr_idx = set(range(spec.train_slice.start, spec.train_slice.stop))
    va_idx = set(range(spec.val_slice.start, spec.val_slice.stop))
    te_idx = set(range(spec.test_slice.start, spec.test_slice.stop))
    assert tr_idx.isdisjoint(va_idx)
    assert tr_idx.isdisjoint(te_idx)
    assert va_idx.isdisjoint(te_idx)

    # Every sample's full footprint (input window + price targets + barrier horizon) must not overlap
    def all_touched(slc):
        touched = set()
        n_samples = (slc.stop - slc.start) - spec.window_size - 5
        assert n_samples > 0
        for local_s in range(n_samples):
            lo, hi = evaluate.sample_bar_footprint(
                slc.start + local_s, spec.window_size, [1, 3, 5], barrier_horizon=15
            )
            touched.update(range(lo, hi + 1))
        return touched

    tr_touched = all_touched(spec.train_slice)
    va_touched = all_touched(spec.val_slice)
    te_touched = all_touched(spec.test_slice)
    assert max(tr_touched) < min(va_touched)
    assert max(va_touched) < min(te_touched)


def test_chronological_split_respects_future_offset_when_larger_than_barrier():
    spec = evaluate.compute_chronological_splits(
        n_bars=500,
        window_size=16,
        future_offset=[1, 10, 30],
        barrier_horizon=15,
        embargo_bars=0,
        split_ratios=(0.6, 0.2, 0.2),
    )
    assert spec.effective_horizon == 30
    assert spec.purge_gap == 30
    assert spec.val_slice.start - spec.train_slice.stop >= 30
    assert spec.test_slice.start - spec.val_slice.stop >= 30


def test_chronological_split_date_cutoffs():
    dates = pd.date_range("2024-01-01 00:00:00", periods=300, freq="h")
    val_cut = dates[180].strftime("%Y-%m-%d %H:%M:%S")
    test_cut = dates[240].strftime("%Y-%m-%d %H:%M:%S")

    spec = evaluate.compute_chronological_splits(
        n_bars=len(dates),
        window_size=10,
        future_offset=[1, 5],
        barrier_horizon=12,
        embargo_bars=2,
        timestamps=dates,
        date_cutoffs=(val_cut, test_cut),
    )
    assert spec.mode == "date_cutoffs"
    assert spec.purge_gap == 14
    assert spec.val_slice.start == 180
    assert spec.train_slice.stop == 180 - 14
    assert spec.test_slice.start == 240
    assert spec.val_slice.stop == 240 - 14


def test_load_multiscale_chronological_and_cross_symbol_modes(tmp_path):
    csv_a = tmp_path / "SYMA.csv"
    csv_b = tmp_path / "SYMB.csv"
    csv_c = tmp_path / "SYMC.csv"
    _write_synthetic_csv(csv_a, n_rows=220, seed=1)
    _write_synthetic_csv(csv_b, n_rows=220, seed=2)
    _write_synthetic_csv(csv_c, n_rows=220, seed=3)

    cfg = ModelConfig(
        window_size=12,
        future_offset=[1, 3, 5],
        barrier_horizon=15,
        embargo_bars=2,
        batch_size=8,
        dim_model=16,
        dim_ff=32,
        num_layers=1,
        num_heads=2,
        device="cpu",
        split_mode="chronological",
        split_ratios=(0.6, 0.2, 0.2),
        metrics_log_path=None,
    )

    tr_dl, va_dl, te_dl = train.load_multiscale_stock_data(
        hourly_paths=[str(csv_a), str(csv_b)],
        daily_paths=[None, None],
        config=cfg,
        preprocessed_dir=str(tmp_path / "prep_chrono"),
    )

    # Multi-symbol chronological splits combine per-symbol datasets via ConcatDataset
    assert isinstance(tr_dl.dataset, torch.utils.data.ConcatDataset)
    assert len(tr_dl.dataset.datasets) == 2

    # Check per-symbol strict temporal ordering & gap across train -> val -> test
    for sym_i in range(2):
        ds_tr = tr_dl.dataset.datasets[sym_i]
        ds_va = va_dl.dataset.datasets[sym_i]
        ds_te = te_dl.dataset.datasets[sym_i]
        assert ds_tr.symbol == ds_va.symbol == ds_te.symbol

        tr_h_last, tr_fut_last = ds_tr.get_sample_bar_indices(len(ds_tr) - 1)
        va_h_first, _ = ds_va.get_sample_bar_indices(0)
        va_h_last, va_fut_last = ds_va.get_sample_bar_indices(len(ds_va) - 1)
        te_h_first, _ = ds_te.get_sample_bar_indices(0)

        # Decision bar + barrier_horizon of last train sample strictly precedes first val window bar
        assert tr_h_last[-1] + cfg.barrier_horizon < va_h_first[0]
        assert tr_fut_last[-1] < va_h_first[0]
        assert va_h_last[-1] + cfg.barrier_horizon < te_h_first[0]
        assert va_fut_last[-1] < te_h_first[0]
        # Gap between last train decision bar and first val decision bar >= barrier_horizon + window_size
        assert va_h_first[-1] - tr_h_last[-1] >= cfg.barrier_horizon + cfg.window_size

    # Cross-symbol generalization mode stays selectable via config
    cfg_cs = ModelConfig(
        window_size=12,
        future_offset=[1, 3, 5],
        batch_size=8,
        dim_model=16,
        dim_ff=32,
        num_layers=1,
        num_heads=2,
        device="cpu",
        split_mode="cross_symbol",
        metrics_log_path=None,
    )
    cs_tr, cs_va, cs_te = train.load_multiscale_stock_data(
        hourly_paths=[str(csv_a), str(csv_b), str(csv_c)],
        daily_paths=[None, None, None],
        config=cfg_cs,
        preprocessed_dir=str(tmp_path / "prep_cs"),
    )
    assert cs_tr.dataset.symbol == "SYMA"
    assert cs_va.dataset.symbol == "SYMB"
    assert cs_te.dataset.symbol == "SYMC"


def test_get_stock_area_reads_close_not_open(tmp_path):
    """Regression test: get_stock_area must measure volatility on 'close', not 'open'."""
    n = 120
    # First half: 'open' oscillates wildly while 'close' is flat.
    # Second half: 'open' is flat while 'close' oscillates wildly.
    open_series = np.full(n, 100.0)
    close_series = np.full(n, 100.0)
    for i in range(60):
        open_series[i] = 100.0 * (1.20 if i % 2 == 0 else 0.80)
    for i in range(60, n):
        close_series[i] = 100.0 * (1.15 if i % 2 == 0 else 0.85)

    csv_tr = tmp_path / "TR.csv"
    csv_va = tmp_path / "VA.csv"
    csv_te = tmp_path / "TE.csv"
    _write_synthetic_csv(csv_tr, n_rows=n, seed=10)
    _write_synthetic_csv(csv_va, n_rows=n, custom_open=open_series, custom_close=close_series)
    _write_synthetic_csv(csv_te, n_rows=n, custom_open=open_series, custom_close=close_series)

    cfg = ModelConfig(
        window_size=10,
        future_offset=[1, 3],
        val_clip_range=30,
        split_mode="cross_symbol",
        device="cpu",
        metrics_log_path=None,
    )
    _, va_dl, _ = train.load_multiscale_stock_data(
        hourly_paths=[str(csv_tr), str(csv_va), str(csv_te)],
        daily_paths=[None, None, None],
        config=cfg,
        preprocessed_dir=str(tmp_path / "prep_clip"),
    )
    # High-volatility window on 'close' is in indices >= 60 (would be < 30 if reading 'open').
    assert va_dl.dataset.bar_offset >= 55


# ---------------------------------------------------------------------------
# 2. Naive baselines (persistence & drift) and skill score
# ---------------------------------------------------------------------------


def test_persistence_baseline_skill_score_zero_when_model_equals_persistence():
    y_true = np.array(
        [
            [1.02, 0.99, 1.05],
            [0.97, 1.01, 0.95],
            [1.01, 1.03, 1.08],
            [0.98, 0.96, 0.92],
        ],
        dtype=np.float64,
    )
    y_persist = np.ones_like(y_true)

    res = evaluate.compute_regression_metrics(y_true, y_persist, offsets=[1, 3])
    assert set(res["per_offset"].keys()) == {"1", "3"}
    for key in ("1", "3"):
        m = res["per_offset"][key]
        assert m["mse"] == pytest.approx(m["persistence_mse"], abs=1e-12)
        assert m["mae"] == pytest.approx(m["persistence_mae"], abs=1e-12)
        assert m["skill_score"] == pytest.approx(0.0, abs=1e-12)
    assert res["aggregate"]["skill_score"] == pytest.approx(0.0, abs=1e-12)

    # Perfect prediction gives skill_score == 1.0
    perfect = evaluate.compute_regression_metrics(y_true, y_true, offsets=[1, 3])
    assert perfect["per_offset"]["1"]["skill_score"] == pytest.approx(1.0, abs=1e-12)
    assert perfect["per_offset"]["3"]["skill_score"] == pytest.approx(1.0, abs=1e-12)
    assert perfect["aggregate"]["skill_score"] == pytest.approx(1.0, abs=1e-12)


def test_window_drift_baseline_exact_on_constant_growth():
    # Pure exponential growth +1% per bar
    r = math.log(1.01)
    close_windows = np.array([[100.0 * math.exp(r * t) for t in range(10)]])
    drift_pred = evaluate.compute_window_drift_predictions(close_windows, offsets=[1, 3, 5])
    expected = np.array([[math.exp(r * h) for h in range(1, 6)]])
    np.testing.assert_allclose(drift_pred, expected, rtol=1e-10, atol=1e-10)


# ---------------------------------------------------------------------------
# 3. Directional accuracy per offset vs always-up / majority-class baseline
# ---------------------------------------------------------------------------


def test_directional_accuracy_hand_built_per_offset():
    # Offset 1 (col 0): true = [up, up, down, up] -> always_up = 0.75, majority = 0.75
    #                   pred = [up, down, down, up] -> matches 3/4 = 0.75
    # Offset 2 (col 1): unused
    # Offset 3 (col 2): true = [down, down, down, up] -> always_up = 0.25, majority = 0.75 (down_or_flat)
    #                   pred = [down, down, up,   up] -> matches 3/4 = 0.75
    y_true = np.array(
        [
            [1.05, 1.00, 0.95],
            [1.02, 1.00, 0.90],
            [0.96, 1.00, 0.98],
            [1.01, 1.00, 1.04],
        ],
        dtype=np.float64,
    )
    y_pred = np.array(
        [
            [1.01, 1.00, 0.99],
            [0.99, 1.00, 0.97],
            [0.98, 1.00, 1.03],
            [1.02, 1.00, 1.01],
        ],
        dtype=np.float64,
    )

    res = evaluate.compute_regression_metrics(y_true, y_pred, offsets=[1, 3])
    m1 = res["per_offset"]["1"]
    m3 = res["per_offset"]["3"]

    assert m1["directional_accuracy"] == pytest.approx(0.75)
    assert m1["always_up_accuracy"] == pytest.approx(0.75)
    assert m1["majority_class_accuracy"] == pytest.approx(0.75)
    assert m1["majority_class"] == "up"
    assert m1["directional_lift_vs_always_up"] == pytest.approx(0.0)

    assert m3["directional_accuracy"] == pytest.approx(0.75)
    assert m3["always_up_accuracy"] == pytest.approx(0.25)
    assert m3["majority_class_accuracy"] == pytest.approx(0.75)
    assert m3["majority_class"] == "down_or_flat"
    assert m3["directional_lift_vs_always_up"] == pytest.approx(0.50)

    # Distinct per-offset MSEs are preserved rather than collapsed
    assert m1["mse"] != pytest.approx(m3["mse"])
    assert res["aggregate"]["directional_accuracy"] == pytest.approx(0.75)


# ---------------------------------------------------------------------------
# 4. Full 3-class + non-hold classification metrics
# ---------------------------------------------------------------------------


def test_classification_metrics_3class_and_non_hold():
    # Ground truth: 2 sell (-1), 2 hold (0), 2 buy (1)
    y_true = [-1, -1, 0, 0, 1, 1]
    # Preds:        -1,  0, 0, 1, 1, 0  (two non-hold truths predicted as hold!)
    y_pred = [-1, 0, 0, 1, 1, 0]

    cls = evaluate.compute_classification_metrics(y_true, y_pred)
    all3 = cls["all_classes"]
    nh = cls["non_hold_only"]

    assert all3["labels"] == [-1, 0, 1]
    assert all3["confusion_matrix"] == [
        [1, 1, 0],  # true -1 -> 1 sell, 1 hold, 0 buy
        [0, 1, 1],  # true  0 -> 0 sell, 1 hold, 1 buy
        [0, 1, 1],  # true  1 -> 0 sell, 1 hold, 1 buy
    ]
    assert all3["accuracy"] == pytest.approx(3 / 6)
    assert all3["per_class"]["hold"]["support"] == 2
    assert all3["per_class"]["sell"]["precision"] == pytest.approx(1.0)
    assert all3["per_class"]["sell"]["recall"] == pytest.approx(0.5)
    assert all3["per_class"]["buy"]["precision"] == pytest.approx(0.5)
    assert all3["per_class"]["buy"]["recall"] == pytest.approx(0.5)

    # Non-hold-only metrics explicitly report restricted sample count & hold predictions on non-hold
    assert nh["n_samples"] == 4
    assert nh["predicted_hold_on_non_hold"] == 2
    assert nh["confusion_matrix"] == [[1, 0], [0, 1]]


# ---------------------------------------------------------------------------
# 5. Backtest vs buy-and-hold with transaction cost
# ---------------------------------------------------------------------------


def test_backtest_vs_buy_and_hold_and_transaction_cost():
    closes = [100.0, 105.0, 110.0, 108.0, 120.0]

    # Buy at bar 0, never sell -> matches buy-and-hold net return exactly
    bt_bh = evaluate.compute_backtest_metrics(closes, [1, 0, 0, 0, 0], transaction_cost=0.0005)
    assert bt_bh["buy_and_hold_gross_return"] == pytest.approx(0.20)
    assert bt_bh["strategy_return"] == pytest.approx(bt_bh["buy_and_hold_return"], rel=1e-12)
    assert bt_bh["excess_return_vs_buy_and_hold"] == pytest.approx(0.0, abs=1e-12)
    assert bt_bh["num_trades"] == 1

    # Zero transaction cost gives exact gross return
    bt_zero = evaluate.compute_backtest_metrics(closes, [1, 0, -1, 1, -1], transaction_cost=0.0)
    bt_cost = evaluate.compute_backtest_metrics(closes, [1, 0, -1, 1, -1], transaction_cost=0.001)
    assert bt_zero["num_trades"] == 2
    assert bt_cost["strategy_return"] < bt_zero["strategy_return"]
    assert bt_zero["strategy_return"] == pytest.approx((110.0 / 100.0) * (120.0 / 108.0) - 1.0)


# ---------------------------------------------------------------------------
# 6. Structured JSONL writer, train_model integration, and checkpoint eval
# ---------------------------------------------------------------------------


def test_jsonl_writer_and_checkpoint_evaluation(tiny_config, tmp_path):
    csv_path = tmp_path / "SYN.csv"
    # 300 rows: 50 warm-up rows are dropped and tail samples with unknown barrier outcome skipped
    _write_synthetic_csv(csv_path, n_rows=300, seed=42)

    tiny_config.barrier_horizon = 15
    tiny_config.split_ratios = (0.6, 0.2, 0.2)
    log_path = str(tmp_path / "runs" / "metrics.jsonl")
    tiny_config.metrics_log_path = log_path

    tr_dl, va_dl, te_dl = train.load_multiscale_stock_data(
        hourly_paths=[str(csv_path)],
        daily_paths=[None],
        config=tiny_config,
        preprocessed_dir=str(tmp_path / "prep"),
    )

    model = TransformerModel(tiny_config)
    trained_model, *_ = train.train_model(model, tr_dl, va_dl, te_dl, tiny_config, writer=None)

    # train_model should have appended 2 valid JSONL lines (val + test)
    with open(log_path, "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f if line.strip()]
    assert len(lines) == 2

    records = [json.loads(line) for line in lines]
    assert [r["split_name"] for r in records] == ["val", "test"]

    required_keys = {
        "timestamp",
        "git_commit",
        "seed",
        "split_mode",
        "split_name",
        "config",
        "per_offset",
        "aggregate",
        "baselines",
        "classification",
        "backtest",
        "loss",
    }
    for rec in records:
        assert required_keys.issubset(rec.keys())
        assert rec["seed"] == tiny_config.seed
        assert rec["split_mode"] == "chronological"
        assert set(rec["per_offset"].keys()) == {"1", "3", "5"}
        assert "persistence" in rec["baselines"]
        assert "drift" in rec["baselines"]
        assert "directional" in rec["baselines"]
        assert "buy_and_hold" in rec["baselines"]
        assert "window_size" in rec["config"] and "future_offset" in rec["config"]
        assert "all_classes" in rec["classification"] and "non_hold_only" in rec["classification"]

    # Standalone checkpoint save + evaluate produces identical metrics and appends 3rd JSONL line
    ckpt_path = str(tmp_path / "ckpt.pt")
    evaluate.save_checkpoint(trained_model, tiny_config, ckpt_path, preprocessor=train.resolve_preprocessor(tr_dl))

    direct_eval = evaluate.evaluate_model(trained_model, te_dl, tiny_config, split_name="test", print_report=False)
    ckpt_eval = evaluate.evaluate_checkpoint(
        ckpt_path,
        te_dl,
        split_name="test_ckpt",
        log_path=log_path,
        print_report=False,
    )
    assert ckpt_eval["aggregate"]["mse"] == pytest.approx(direct_eval["aggregate"]["mse"], abs=1e-7)
    assert ckpt_eval["classification"]["all_classes"]["macro_f1"] == pytest.approx(
        direct_eval["classification"]["all_classes"]["macro_f1"], abs=1e-7
    )

    with open(log_path, "r", encoding="utf-8") as f:
        lines_after = [json.loads(line) for line in f if line.strip()]
    assert len(lines_after) == 3
    assert lines_after[-1]["split_name"] == "test_ckpt"
    assert lines_after[-1]["metadata"]["checkpoint_path"] == ckpt_path
