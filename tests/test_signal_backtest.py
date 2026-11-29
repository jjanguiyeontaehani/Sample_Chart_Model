"""Realistic signal backtest (t+1 open execution, barrier holding, risk metrics) and block-median thresholds."""

import numpy as np
import pytest

import evaluate
from test_p2p3 import _ConstantModel, _cfg, _loaders, _random_walk, _write_csv


def test_signal_positions_signal_and_barrier_hold():
    np.testing.assert_array_equal(evaluate.signal_positions([1, 0, -1, 0, 1, 0]), [1, 1, 0, 0, 1, 1])
    # barrier: a buy holds exactly `horizon` bars, sells are ignored, a new buy restarts the clock
    np.testing.assert_array_equal(evaluate.signal_positions([1, -1, 0, 0, 0], "barrier", 2), [1, 1, 0, 0, 0])
    np.testing.assert_array_equal(evaluate.signal_positions([1, 0, 1, 0, 0, 0], "barrier", 2), [1, 1, 1, 1, 0, 0])
    with pytest.raises(ValueError):
        evaluate.signal_positions([1], "barrier", None)


def test_next_open_execution_earns_gap_with_old_position():
    close = np.array([100.0, 110.0, 121.0])
    next_open = np.array([105.0, 115.0, 120.0])
    next_close = np.array([110.0, 121.0, 125.0])
    pos = np.array([1.0, 0.0, 0.0])
    r = evaluate.position_bar_returns(close, next_open, next_close, pos, "next_open", 0.0)
    # bar 1: flat during the gap 100->105, long 105->110; bar 2: long during the gap 110->115, flat after
    np.testing.assert_allclose(r, [110 / 105 - 1, 115 / 110 - 1, 0.0])
    r_sc = evaluate.position_bar_returns(close, next_open, next_close, pos, "same_close", 0.0)
    np.testing.assert_allclose(r_sc, [0.1, 0.0, 0.0])
    # cost: one unit traded per entry/exit
    r_c = evaluate.position_bar_returns(close, next_open, next_close, pos, "next_open", 0.01)
    assert r_c[0] == pytest.approx(0.99 * 110 / 105 - 1)


def test_same_close_matches_legacy_backtest_without_costs():
    rng = np.random.default_rng(0)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, 200)))
    sig = rng.choice([-1, 0, 1], 199)
    sig[-1] = -1  # flat at the end, so both ignore the final bar
    new = evaluate.signal_backtest(close[:-1], close[1:], close[1:], sig, "same_close", transaction_cost=0.0)
    old = evaluate.compute_backtest_metrics(close[:-1], sig, transaction_cost=0.0)
    assert new["strategy_return"] == pytest.approx(old["strategy_return"])
    assert 0 <= new["exposure"] <= 1 and new["mdd"] >= 0
    bh = evaluate.signal_backtest(close[:-1], close[1:], close[1:], np.ones(199, int), "same_close",
                                  transaction_cost=0.0)
    assert bh["strategy_return"] == pytest.approx(close[-1] / close[0] - 1)
    assert bh["sharpe"] == pytest.approx(bh["bh_sharpe"])


def test_block_median_threshold_selection():
    rng = np.random.default_rng(1)
    n = 400
    y = rng.choice([-1, 0, 1], size=n)
    probs = np.full((n, 3), 0.25)
    probs[:, 1] = 0.5
    probs[y == 1] = [0.25, 0.40, 0.35]
    probs[y == -1] = [0.35, 0.40, 0.25]
    close = np.linspace(1, 2, n)
    res = {"_signal_probs": probs, "_true_signals": y, "_last_closes": close,
           "_segments": [("A", 0, 200), ("B", 200, 400)], "_next_open": close * 1.001, "_next_close": close * 1.002}
    one = evaluate.select_signal_thresholds(res, mode="val_f1")
    four = evaluate.select_signal_thresholds(res, mode="val_f1", n_blocks=4)
    assert four["n_blocks"] == 4 and len(four["block_thresholds"]) == 4
    assert four["thresholds"] == one["thresholds"] == [0.35, 0.35]
    sh = evaluate.select_signal_thresholds(res, mode="val_sharpe", n_blocks=2, hold="barrier", horizon=3)
    assert sh["mode"] == "val_sharpe" and len(sh["thresholds"]) == 2


def test_evaluate_model_uses_next_open_and_keeps_legacy(tmp_path):
    path = tmp_path / "P.csv"
    _write_csv(path, _random_walk(300, seed=3, vol=0.02))
    cfg = _cfg()
    _, va_dl, _ = _loaders(tmp_path, cfg, [path])
    res = evaluate.evaluate_model(_ConstantModel(len(cfg.future_offset)), va_dl, cfg, print_report=False)
    bt = res["backtest"]
    assert bt["execution"] == "next_open" and not bt["execution_fallback_no_open"]
    np.testing.assert_allclose(res["_next_open"], res["_next_close"] * 1.001, rtol=1e-12)  # open = close*1.001
    assert "strategy_return" in res["backtest_same_close_legacy"]
    for k in ("sharpe", "sortino", "mdd", "exposure", "turnover", "bh_sharpe", "bh_mdd"):
        assert np.isfinite(bt[k])
    assert "Sharpe=" in evaluate.format_evaluation_report(res)
