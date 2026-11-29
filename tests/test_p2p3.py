"""P2 (stationary features, train-only scaler, warm-up drop) and P3 (log-return targets) tests.

All data is synthetic and tiny (CPU, seconds). No training on real data.
"""

import math

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim.optimizer import register_optimizer_step_post_hook

import evaluate
import predict
import train
from labels import triple_barrier_labels
from model import FocalLoss, ModelConfig, TransformerModel
from preprocessing import (
    Preprocessor,
    compute_indicators,
    prepare_series,
    price_log_returns,
    read_price_csv,
    sample_decision_bars,
)


def _write_csv(path, close, volume=None, open_=None, labels=None, tb_return=None, garbage_indicators=False):
    n = len(close)
    close = np.asarray(close, dtype=np.float64)
    df = pd.DataFrame({
        "Date": pd.date_range("2024-01-01 09:00:00", periods=n, freq="h").strftime("%Y-%m-%d %H:%M:%S"),
        "open": close * 1.001 if open_ is None else open_,
        "high": close * 1.004,
        "low": close * 0.996,
        "close": close,
        "volume": np.full(n, 1000.0) + np.arange(n) % 7 * 10 if volume is None else volume,
    })
    if garbage_indicators:  # bfilled / nonsense CSV indicator columns must be ignored
        for col in ("macd", "signal_line", "macd_hist", "sma_10", "sma_20", "sma_50",
                    "upper_band", "lower_band", "bollinger_width", "rsi"):
            df[col] = 12345.0
    df["labels"] = 0 if labels is None else labels
    df["tb_return"] = 1.0 if tb_return is None else tb_return
    df.to_csv(path, index=False)
    return df


def _random_walk(n, seed=0, vol=0.01, start=100.0):
    rng = np.random.default_rng(seed)
    return start * np.exp(np.cumsum(rng.normal(0.0, vol, size=n)))


def _cfg(**kw):
    base = dict(
        window_size=12, future_offset=[1, 3, 7], barrier_horizon=5, embargo_bars=0,
        batch_size=8, dim_model=16, dim_ff=32, num_layers=1, num_heads=2, dropout=0.0,
        epoch=1, device="cpu", split_ratios=(0.6, 0.2, 0.2), metrics_log_path=None,
        tb_profit_take=0.01, tb_stop_loss=0.01, barrier_mode="fixed",
    )
    base.update(kw)
    return ModelConfig(**base)


def _loaders(tmp_path, cfg, paths):
    return train.load_multiscale_stock_data(
        hourly_paths=[str(p) for p in paths], daily_paths=None, config=cfg,
        preprocessed_dir=str(tmp_path / "prep"),
    )


# ---------------------------------------------------------------------------
# Triple-barrier labels (moved from the notebook)
# ---------------------------------------------------------------------------


def test_triple_barrier_hand_built_and_simultaneous_branch_is_ratio():
    close = np.array([100.0, 101.0, 106.0, 90.0, 100.0, 100.0])
    labels, tb = triple_barrier_labels(close, pt=0.05, sl=0.05, horizon=3)
    # bar 0: 106 >= 105 at j=1 (pt) before 90 <= 95 at j=2 (sl) -> both hit, pt first -> ratio 1.06
    assert labels[0] == 1 and tb[0] == pytest.approx(106.0 / 100.0)
    # bar 1: 106 < 101*1.05 (no pt); 90 <= 95.95 -> sell
    assert labels[1] == -1 and tb[1] == pytest.approx(90.0 / 101.0)
    # bar 2: 90 <= 100.7 first -> sell, ratio (NOT raw price)
    assert labels[2] == -1 and tb[2] == pytest.approx(90.0 / 106.0)
    # both barriers hit with sl first: close 100 -> 94 (sl) -> 106 (pt)
    l2, tb2 = triple_barrier_labels(np.array([100.0, 94.0, 106.0, 100.0]), pt=0.05, sl=0.05, horizon=3)
    assert l2[0] == -1 and tb2[0] == pytest.approx(0.94)
    # every tb_return is a ratio around 1, never a price
    assert np.all((tb > 0.5) & (tb < 2.0))


def test_triple_barrier_uses_only_own_future_window_and_marks_tail():
    close = _random_walk(80, seed=3, vol=0.02)
    labels, tb = triple_barrier_labels(close, pt=0.03, sl=0.03, horizon=5, mark_incomplete=True)
    i = 40
    changed = close.copy()
    changed[:i] *= 1.5  # past bars
    changed[i + 6:] *= 0.5  # bars after the horizon
    l2, tb2 = triple_barrier_labels(changed, pt=0.03, sl=0.03, horizon=5, mark_incomplete=True)
    assert l2[i] == labels[i] and tb2[i] == pytest.approx(tb[i])
    # last bar never has a known outcome; earlier rows without enough future are NaN unless a barrier hit
    assert np.isnan(labels[-1]) and np.isnan(tb[-1])
    assert np.isfinite(labels[: len(close) - 5]).all()
    # notebook-compatible mode keeps integer labels for every row
    l_nb, _ = triple_barrier_labels(close, pt=0.03, sl=0.03, horizon=5)
    assert l_nb.dtype.kind == "i" and len(l_nb) == len(close)


def test_focal_loss_alpha_none_and_gamma_zero_equals_cross_entropy():
    logits = torch.randn(10, 3)
    target = torch.randint(0, 3, (10,))
    assert FocalLoss().gamma == 2.0
    ce = F.cross_entropy(logits, target)
    assert torch.allclose(FocalLoss(alpha=None, gamma=0.0)(logits, target), ce)
    w = torch.tensor([2.0, 0.5, 1.0])
    expected = (w[target] * F.cross_entropy(logits, target, reduction="none")).mean()
    assert torch.allclose(FocalLoss(alpha=w, gamma=0.0)(logits, target), expected)


# ---------------------------------------------------------------------------
# P2: warm-up drop, stationary features, train-only scaler
# ---------------------------------------------------------------------------


def test_warmup_rows_dropped_not_backfilled(tmp_path):
    n = 250
    close = _random_walk(n, seed=1)
    path = tmp_path / "W.csv"
    _write_csv(path, close, garbage_indicators=True)
    cfg = _cfg(min_warmup_bars=0)
    df = read_price_csv(str(path), cfg)
    series = prepare_series(df, cfg, symbol="W")

    # sma_50 and the 50-bar volume z-score are first defined at raw row 49 -> 49 rows dropped
    assert series.warmup_dropped == 49
    assert len(series) == n - 49
    assert np.isfinite(series.features).all()
    # the first kept row equals the true (past-only) indicator, not a back-filled later value
    ind = compute_indicators(df)
    j = cfg.feature_cols.index("sma_50_close")
    assert series.features[0, j] == pytest.approx(ind["sma_50"].iloc[49] / close[49] - 1.0)
    assert series.close[0] == pytest.approx(close[49])
    # CSV indicator columns (bfilled/garbage) are ignored
    assert np.abs(series.features).max() < 100

    # min_warmup_bars enforces a longer burn-in; split indices map back to raw CSV rows
    cfg2 = _cfg(min_warmup_bars=60)
    assert prepare_series(df, cfg2).warmup_dropped == 60
    tr_dl, _, _ = _loaders(tmp_path, cfg2, [path])
    h_idx, _ = tr_dl.dataset.get_sample_bar_indices(0)
    assert h_idx[0] == 60  # first window starts at the first non-warm-up raw row


def test_features_are_stationary_and_configurable(tmp_path):
    close = _random_walk(200, seed=2) * 50.0  # price level should not matter
    path = tmp_path / "S.csv"
    _write_csv(path, close)
    cfg = _cfg(feature_cols=["log_return", "high_close", "rsi_centered"])
    series = prepare_series(read_price_csv(str(path), cfg), cfg)
    assert series.features.shape[1] == 3
    w = series.warmup_dropped
    np.testing.assert_allclose(series.features[:, 0], np.log(close[w:] / close[w - 1:-1]))
    np.testing.assert_allclose(series.features[:, 1], 0.004, atol=1e-9)
    assert np.all(np.abs(series.features[:, 2]) <= 0.5)
    with pytest.raises(ValueError, match="Unknown feature"):
        prepare_series(read_price_csv(str(path), cfg), _cfg(feature_cols=["close"]))


def test_scaler_and_target_stats_fit_on_train_split_only(tmp_path):
    n = 300
    close = _random_walk(n, seed=4, vol=0.005)
    volume = np.full(n, 1000.0) + np.arange(n) % 5
    # make everything after the train region wildly different (volatility x20, volume x1e4)
    rng = np.random.default_rng(9)
    tail = 200
    close[tail:] = close[tail - 1] * np.exp(np.cumsum(rng.normal(0.0, 0.1, size=n - tail)))
    volume[tail:] *= 1e4
    path = tmp_path / "LEAK.csv"
    _write_csv(path, close, volume=volume)

    cfg = _cfg()
    tr_dl, va_dl, te_dl = _loaders(tmp_path, cfg, [path])
    prep = train.resolve_preprocessor(tr_dl)
    assert prep is train.resolve_preprocessor(va_dl) is train.resolve_preprocessor(te_dl)

    series = prepare_series(read_price_csv(str(path), cfg), cfg)
    spec = evaluate.compute_chronological_splits(
        n_bars=len(series), window_size=cfg.window_size, future_offset=cfg.future_offset,
        barrier_horizon=cfg.barrier_horizon, split_ratios=cfg.split_ratios,
    )
    assert spec.train_slice.stop + series.warmup_dropped <= tail  # distinct values start after train
    train_part = series.slice(spec.train_slice)
    np.testing.assert_allclose(prep.feature_mean, train_part.features.mean(axis=0), rtol=1e-10)
    std = train_part.features.std(axis=0)
    np.testing.assert_allclose(prep.feature_std, np.where(std > 1e-12, std, 1.0), rtol=1e-10)  # const open_close -> 1
    assert prep.n_train_rows == len(train_part)

    bars = sample_decision_bars(len(train_part), cfg.window_size, cfg.future_offset)
    bars = bars[np.isfinite(train_part.labels[bars])]
    lr = price_log_returns(train_part.close, bars, cfg.future_offset)
    np.testing.assert_allclose(prep.price_target_std, lr.std(axis=0), rtol=1e-10)
    np.testing.assert_allclose(prep.train_mean_ratio, np.exp(lr).mean(axis=0), rtol=1e-10)

    # sanity: if val/test had leaked, the log_return std would be far larger
    j = cfg.feature_cols.index("log_return")
    assert prep.feature_std[j] < 0.02
    assert series.features[:, j].std() > 0.04
    # val features are transformed with the train stats (so they are far from unit scale)
    va_x = va_dl.dataset.features[:, j]
    assert np.abs(va_x).max() > 3.0


def test_class_weights_from_train_split_only(tmp_path):
    n = 300
    close = _random_walk(n, seed=5)
    labels = np.zeros(n, dtype=int)
    labels[::4] = 1  # train region: 25% buy, 75% hold, no sell
    labels[200:] = -1  # val/test region (raw rows >= 199): all sell
    path = tmp_path / "CW.csv"
    _write_csv(path, close, labels=labels, tb_return=np.full(n, 1.01))
    cfg = _cfg(recompute_labels=False, class_weight_mode="inv_freq")
    tr_dl, _, _ = _loaders(tmp_path, cfg, [path])
    prep = train.resolve_preprocessor(tr_dl)
    y = tr_dl.dataset.signal_targets
    assert set(np.unique(y)) <= {0.0, 1.0}
    n_hold, n_buy = np.sum(y == 0), np.sum(y == 1)
    assert prep.signal_class_weights[0] == 0.0  # sell absent from train
    assert prep.signal_class_weights[1] == pytest.approx(len(y) / (3 * n_hold))
    assert prep.signal_class_weights[2] == pytest.approx(len(y) / (3 * n_buy))
    # default sqrt inverse frequency: w_c ~ 1/sqrt(n_c), sample-weighted mean weight = 1
    prep_sqrt = train.resolve_preprocessor(_loaders(tmp_path, _cfg(recompute_labels=False), [path])[0])
    w = prep_sqrt.signal_class_weights
    assert w[0] == 0.0
    assert w[1] / w[2] == pytest.approx(np.sqrt(n_buy / n_hold))
    assert (n_hold * w[1] + n_buy * w[2]) / len(y) == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# P3: log-return targets, persistence baseline, checkpoints, shuffle
# ---------------------------------------------------------------------------


def test_target_log_return_round_trip(tmp_path):
    close = _random_walk(260, seed=6, vol=0.02)
    path = tmp_path / "RT.csv"
    _write_csv(path, close)
    cfg = _cfg()
    tr_dl, _, _ = _loaders(tmp_path, cfg, [path])
    ds = tr_dl.dataset
    prep = ds.preprocessor
    for idx in (0, len(ds) // 2, len(ds) - 1):
        _, y_price, _, y_change, close_win = ds[idx]
        t = int(ds.decision_bars[idx])
        raw_t = t + ds.bar_offset
        ratio = np.exp(prep.denormalize_price(y_price.numpy().astype(np.float64)))
        expected = np.array([close[raw_t + k] / close[raw_t] for k in cfg.future_offset])
        np.testing.assert_allclose(ratio, expected, rtol=1e-5)
        assert close_win[-1].item() == pytest.approx(close[raw_t], rel=1e-6)
        _, tb = triple_barrier_labels(close, cfg.tb_profit_take, cfg.tb_stop_loss, cfg.barrier_horizon,
                                      mark_incomplete=True)
        assert math.exp(prep.denormalize_change(float(y_change))) == pytest.approx(tb[raw_t], rel=1e-5)
    # torch path of denormalize matches numpy
    z = torch.randn(4, len(cfg.future_offset), dtype=torch.float64)
    np.testing.assert_allclose(prep.denormalize_price(z).numpy(), prep.denormalize_price(z.numpy()))


class _ConstantModel(nn.Module):
    """Predicts log return 0 (= persistence) for every offset."""

    def __init__(self, k):
        super().__init__()
        self.k = k
        self.dummy = nn.Parameter(torch.zeros(1))

    def forward(self, x, freqs_cis=None, attention_mask=None):
        b = x[0].shape[0]
        return torch.zeros(b, self.k), torch.zeros(b, 3), torch.zeros(b)


def test_persistence_model_has_zero_skill_under_log_return_target(tmp_path):
    path = tmp_path / "P.csv"
    _write_csv(path, _random_walk(300, seed=7, vol=0.02))
    cfg = _cfg()
    _, va_dl, _ = _loaders(tmp_path, cfg, [path])
    res = evaluate.evaluate_model(_ConstantModel(len(cfg.future_offset)), va_dl, cfg, print_report=False)
    assert set(res["per_offset"]) == {str(k) for k in cfg.future_offset}
    for k in cfg.future_offset:
        m = res["per_offset"][str(k)]
        assert m["skill_score"] == pytest.approx(0.0, abs=1e-12)
        assert m["log_skill_score"] == pytest.approx(0.0, abs=1e-12)
        assert m["mse"] == pytest.approx(m["persistence_mse"])
    assert res["aggregate"]["skill_score"] == pytest.approx(0.0, abs=1e-12)
    assert res["_legacy_arrays"]["accuracies_pct"].shape == (len(cfg.future_offset),)
    # backtest uses raw closes from the batch, not the scaled features
    assert res["backtest"]["buy_and_hold_gross_return"] != 0.0


def test_regression_metrics_offsets_aligned_layout():
    y_true = np.array([[1.01, 0.98, 1.05], [0.99, 1.02, 0.97]])
    res = evaluate.compute_regression_metrics(y_true, np.ones_like(y_true), offsets=[1, 7, 30])
    assert set(res["per_offset"]) == {"1", "7", "30"}
    assert res["per_offset"]["30"]["persistence_mse"] == pytest.approx(np.mean((1 - y_true[:, 2]) ** 2))
    with pytest.raises(ValueError):
        evaluate.compute_regression_metrics(y_true, y_true, offsets=[1, 7])


def test_checkpoint_round_trip_with_scaler_and_old_format_rejected(tmp_path):
    path = tmp_path / "C.csv"
    _write_csv(path, _random_walk(300, seed=8, vol=0.02))
    cfg = _cfg()
    tr_dl, va_dl, _ = _loaders(tmp_path, cfg, [path])
    prep = train.resolve_preprocessor(tr_dl)
    model = TransformerModel(cfg)
    ckpt = str(tmp_path / "ckpt" / "m.pt")
    evaluate.save_checkpoint(model, cfg, ckpt, preprocessor=prep)

    m2, cfg2, prep2 = evaluate.load_checkpoint(ckpt, device="cpu")
    assert cfg2.feature_cols == cfg.feature_cols and cfg2.future_offset == cfg.future_offset
    assert prep2.to_dict() == prep.to_dict()
    for k, v in model.state_dict().items():
        assert torch.equal(v, m2.state_dict()[k])
    r1 = evaluate.evaluate_model(model, va_dl, cfg, print_report=False)
    r2 = evaluate.evaluate_checkpoint(ckpt, va_dl, device="cpu", print_report=False)
    assert r1["aggregate"]["mse"] == pytest.approx(r2["aggregate"]["mse"], rel=1e-9)

    # re-loading data with the saved scaler does not refit (identical stats on other data)
    other = tmp_path / "OTHER.csv"
    _write_csv(other, _random_walk(300, seed=99, vol=0.05))
    o_tr, _, _ = train.load_multiscale_stock_data([str(other)], config=cfg2, preprocessed_dir=None, preprocessor=prep2)
    assert train.resolve_preprocessor(o_tr) is prep2

    # prediction uses the same preprocessing path
    out = predict.predict_latest(m2, cfg2, prep2, read_price_csv(str(path), cfg2))
    assert len(out["price_ratio"]) == len(cfg.future_offset) and out["signal"] in (-1, 0, 1)

    with pytest.raises(ValueError, match="preprocessor"):
        evaluate.save_checkpoint(model, cfg, str(tmp_path / "x.pt"))
    old_raw = str(tmp_path / "old_raw.pt")
    torch.save(model.state_dict(), old_raw)
    with pytest.raises(ValueError, match="format_version"):
        evaluate.load_checkpoint(old_raw, device="cpu")
    old_p1 = str(tmp_path / "old_p1.pt")
    torch.save({"model_state_dict": model.state_dict(), "config": {}}, old_p1)
    with pytest.raises(ValueError, match="incompatible"):
        evaluate.load_checkpoint(old_p1, device="cpu")


def test_tiny_training_step_with_shuffled_train_loader(tmp_path):
    torch.manual_seed(0)
    path = tmp_path / "T.csv"
    _write_csv(path, _random_walk(300, seed=10, vol=0.02))
    cfg = _cfg(checkpoint_path=str(tmp_path / "out" / "model.pt"))
    tr_dl, va_dl, te_dl = _loaders(tmp_path, cfg, [path])
    assert tr_dl.shuffle and not va_dl.shuffle and not te_dl.shuffle

    model = TransformerModel(cfg)
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    steps = []
    handle = register_optimizer_step_post_hook(lambda opt, args, kwargs: steps.append(1))
    try:
        trained, train_hist, *_ = train.train_model(model, tr_dl, va_dl, te_dl, cfg, writer=None)
    finally:
        handle.remove()
    assert len(steps) == len(tr_dl)
    assert np.isfinite(train_hist[0])
    # signal head is trained (loss weight > 0) and the checkpoint is written self-describing
    assert not torch.equal(before["output_signal.weight"], trained.output_signal.weight)
    _, cfg2, prep2 = evaluate.load_checkpoint(cfg.checkpoint_path, device="cpu")
    assert prep2.feature_cols == cfg.feature_cols


def _notebook_triple_barrier(close, pt, sl, horizon):
    """Verbatim copy of the original parse_chart.ipynb implementation (with its bug)."""
    n = len(close)
    labels = np.zeros(n, dtype=int)
    future_values = np.zeros(n, dtype=float)
    future_matrix = np.zeros((n, horizon))
    for i in range(horizon):
        future_matrix[:n-i-1, i] = close[i+1:]
        future_matrix[n-i-1:, i] = close[-1]
    hit_pt = future_matrix >= close[:, None] * (1 + pt)
    hit_sl = future_matrix <= close[:, None] * (1 - sl)
    first_hit_pt = np.argmax(hit_pt, axis=1)
    first_hit_sl = np.argmax(hit_sl, axis=1)
    hit_pt_any = hit_pt.any(axis=1)
    hit_sl_any = hit_sl.any(axis=1)
    for i in range(n):
        cv = close[i]
        if hit_pt_any[i] and hit_sl_any[i]:
            labels[i] = 1 if first_hit_pt[i] < first_hit_sl[i] else -1
            future_values[i] = future_matrix[i, first_hit_pt[i]] if first_hit_pt[i] < first_hit_sl[i] else future_matrix[i, first_hit_sl[i]] / cv
        elif hit_pt_any[i]:
            labels[i] = 1
            future_values[i] = future_matrix[i, first_hit_pt[i]] / cv
        elif hit_sl_any[i]:
            labels[i] = -1
            future_values[i] = future_matrix[i, first_hit_sl[i]] / cv
        else:
            future_values[i] = future_matrix[i, -1] / cv
    return labels, future_values


def test_labels_module_matches_notebook_except_fixed_branch():
    close = _random_walk(500, seed=11, vol=0.03)
    pt, sl, h = 0.05, 0.07, 15
    old_l, old_tb = _notebook_triple_barrier(close, pt, sl, h)
    new_l, new_tb = triple_barrier_labels(close, pt, sl, h)
    np.testing.assert_array_equal(old_l, new_l)
    buggy = old_tb > 2.0  # raw price returned instead of a ratio
    assert buggy.any()
    np.testing.assert_allclose(new_tb[~buggy], old_tb[~buggy])
    np.testing.assert_allclose(new_tb[buggy], old_tb[buggy] / close[buggy])
