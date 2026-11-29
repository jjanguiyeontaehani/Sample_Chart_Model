"""model/risk.py: causality, t+1-open execution, overlay edge cases, save/load, deterministic backtest.
Synthetic data only (no exog files needed: forecasters run with use_exog=False or method='har'/'ewma')."""
import os
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'model'))
import risk  # noqa: E402
from risk import OverlayConfig, RiskOverlay, VolForecaster  # noqa: E402

SYMS = ['AAA', 'BBB']


def _frame(days=160, seed=0, bump_after=None):
    rng = np.random.default_rng(seed)
    ts = [d + pd.Timedelta(hours=h) for d in pd.bdate_range('2021-03-01', periods=days) for h in range(14, 21)]
    n = len(ts)
    vol = 0.004 * np.exp(np.cumsum(rng.normal(0, 0.05, n)) * 0.3)
    r = rng.normal(0, 1, n) * vol
    og = rng.normal(0, 0.001, n); v = rng.integers(1000, 5000, n).astype(float); big = rng.normal(0, 0.03, n)
    if bump_after is not None:  # only the future changes: same random draws up to bump_after
        r[bump_after + 1:] = big[bump_after + 1:]; v[bump_after + 1:] *= 3
    c = 100 * np.exp(np.cumsum(r))
    o = np.r_[c[0], c[:-1]] * np.exp(og)
    hi = np.maximum(o, c) * 1.001; lo = np.minimum(o, c) * 0.999
    return pd.DataFrame({'Date': pd.to_datetime(ts), 'open': o, 'high': hi, 'low': lo, 'close': c, 'volume': v})


def _frames(**kw):
    return {s: _frame(seed=i, **kw) for i, s in enumerate(SYMS)}


HGB_FAST = dict(max_iter=20, min_samples_leaf=20)


# ------------------------------------------------------------------------------------------- causality
def test_features_are_causal():
    k = 7 * 100 + 3
    a = risk.feature_frame(_frame(), 'AAA', SYMS, use_exog=False)
    b = risk.feature_frame(_frame(bump_after=k), 'AAA', SYMS, use_exog=False)
    np.testing.assert_allclose(a.iloc[:k + 1].values, b.iloc[:k + 1].values, equal_nan=True)
    assert not np.allclose(a.iloc[k + 1:].fillna(0).values, b.iloc[k + 1:].fillna(0).values)


@pytest.mark.parametrize('method', ['hgb', 'har', 'ewma'])
def test_fit_predict_and_stats_use_only_train(method):
    """Changing data after train_end changes neither the fitted model's stats/thresholds nor any forecast <= k."""
    train_end = 7 * 100
    k = train_end + 20
    kw = dict(method=method, symbols=SYMS, use_exog=False, hgb_params=HGB_FAST)
    f1, f2 = _frames(), _frames(bump_after=k)
    a = VolForecaster(**kw).fit(f1, train_end)
    b = VolForecaster(**kw).fit(f2, train_end)
    assert a.stats == b.stats
    pa, pb = a.predict(f1), b.predict(f2)
    for s in SYMS:
        np.testing.assert_allclose(pa[s][:k + 1], pb[s][:k + 1], equal_nan=True)
        assert np.isfinite(pa[s][risk.WARM:]).all()


def test_ensemble_is_mean_of_parts(monkeypatch):
    # ens = equal-weight mean of hgb and harx; harx without exog columns reduces to HAR design
    fr = _frames(); te = 7 * 100
    e = VolForecaster('ens', symbols=SYMS, use_exog=False, hgb_params=HGB_FAST).fit(fr, te)
    p = e.predict(fr)['AAA']
    h = VolForecaster('hgb', symbols=SYMS, use_exog=False, hgb_params=HGB_FAST).fit(fr, te).predict(fr)['AAA']
    x = VolForecaster('harx', symbols=SYMS, use_exog=False).fit(fr, te).predict(fr)['AAA']
    np.testing.assert_allclose(p, (h + x) / 2, equal_nan=True)


def test_walk_forward_bounds_are_expanding_and_day_aligned():
    fr = _frames()
    outs = list(VolForecaster.walk_forward(fr, 3, method='ewma', symbols=SYMS, use_exog=False))
    assert len(outs) == 3
    day = risk.day_index(fr['AAA']['Date'])
    for f, (a, b, L), fc, _ in outs:
        assert a < b < L <= len(day)
        for i in (a, b):
            assert day[i] != day[i - 1]          # split starts at a new trading day
        assert fc.train_info['train_end'] == a
    assert outs[0][1][0] < outs[1][1][0] < outs[2][1][0]


# ------------------------------------------------------------------------------------------- execution
def test_t_plus_one_open_execution():
    """A change of the raw target at period k affects nothing up to and including period k; at k+1 the gap is
    earned with the old exposure and the open->close move with the new one."""
    n = 12
    gap = np.full(n, 0.01); intra = np.full(n, 0.02)
    cfg = OverlayConfig('vt', cap=2.0)
    st = {7: {'median': 0.0, 'q33': -1, 'q67': 1}}
    raw1 = np.ones(n); raw2 = raw1.copy(); k = 6; raw2[k] = 0.5
    a = risk.simulate(gap, intra, raw1, RiskOverlay(cfg, st), 0.0, 1, n)
    b = risk.simulate(gap, intra, raw2, RiskOverlay(cfg, st), 0.0, 1, n)
    i = k - 1                                    # output index of period k (k0 = 1)
    np.testing.assert_allclose(a['ret'][:i + 1], b['ret'][:i + 1])
    assert b['pos'][i + 1] == 0.5 and b['pos'][i] == 1.0
    assert np.isclose(b['ret'][i + 1], (1 + 1.0 * 0.01) * (1 + 0.5 * 0.02) - 1)
    # first period: start flat, so the gap earns nothing and the entry happens at the open
    assert np.isclose(a['ret'][0], (1 + 0.0 * 0.01) * (1 + 1.0 * 0.02) - 1)


def test_costs_charged_on_trades_at_open():
    gap = np.zeros(4); intra = np.zeros(4)
    st = {7: {'median': 0.0, 'q33': -1, 'q67': 1}}
    raw = np.array([1.0, 0.5, 0.5, 0.5])
    r = risk.simulate(gap, intra, raw, RiskOverlay(OverlayConfig('vt', cap=1.0), st), 10.0, 1, 4)
    np.testing.assert_allclose(r['trade'], [1.0, 0.5, 0.0])
    np.testing.assert_allclose(r['ret'], [-1e-3, -5e-4, 0.0])


def test_periods_daily_gap_and_intra():
    df = _frame(days=3)
    P = risk.periods(df)
    assert len(P) == 3
    c, o = df['close'].values, df['open'].values
    assert np.isclose(P['intra'][1], c[13] / o[7] - 1) and np.isclose(P['gap'][1], o[7] / c[6] - 1)
    assert np.isnan(P['gap'][0]) and list(P['last']) == [6, 13, 20]


# ------------------------------------------------------------------------------------------- policies
ST = {7: {'median': np.log(0.01), 'q33': np.log(0.008), 'q67': np.log(0.012)}}


def _steps(cfg, raws, dds=None):
    ov = RiskOverlay(cfg, ST)
    return [ov.step(r, 0.0 if dds is None else dds[i]) for i, r in enumerate(raws)]


def test_vt_raw_target_and_cap_floor():
    ov = RiskOverlay(OverlayConfig('vt', target_k=1.0, cap=1.5, floor=0.25), ST)
    raw = ov.raw_target(np.log([0.005, 0.01, 0.05, np.nan]))
    np.testing.assert_allclose(raw[:3], [2.0, 1.0, 0.2]); assert np.isnan(raw[3])
    assert _steps(OverlayConfig('vt', cap=1.5, floor=0.25), raw[:3]) == [1.5, 1.0, 0.25]
    np.testing.assert_allclose(_steps(OverlayConfig('vt', cap=1.0, floor=0.0), raw[:3]), [1.0, 1.0, 0.2])


def test_nan_forecast_keeps_position():
    assert _steps(OverlayConfig('vt'), [0.7, np.nan, np.nan]) == [0.7, 0.7, 0.7]


def test_no_trade_band():
    out = _steps(OverlayConfig('vt', band=0.1), [0.8, 0.85, 0.89, 0.95, 0.6])
    assert out == [0.8, 0.8, 0.8, 0.95, 0.6]


def test_band_cannot_hold_below_floor():
    # starting flat (0) below the floor -> must trade into [floor, cap] even if the move is inside the band
    assert _steps(OverlayConfig('vt', floor=0.25, band=0.5), [0.3]) == [0.3]


def test_smoothing():
    out = _steps(OverlayConfig('vt', smooth=0.5), [1.0, 0.0, 0.0])
    np.testing.assert_allclose(out, [1.0, 0.5, 0.25])


def test_regime_multipliers():
    ov = RiskOverlay(OverlayConfig('regime', high_mult=0.25, mid_mult=0.75), ST)
    np.testing.assert_allclose(ov.raw_target(np.log([0.007, 0.01, 0.02])), [1.0, 0.75, 0.25])
    ov = RiskOverlay(OverlayConfig('combo', target_k=1.0, high_mult=0.5, cap=2), ST)
    np.testing.assert_allclose(ov.raw_target(np.log([0.005, 0.02])), [2.0, 0.25])


def test_drawdown_brake_hysteresis():
    cfg = OverlayConfig('vt', dd_threshold=0.1, dd_mult=0.5, dd_release=0.5)
    out = _steps(cfg, [1.0] * 5, dds=[0.0, 0.12, 0.08, 0.04, 0.0])
    assert out == [1.0, 0.5, 0.5, 1.0, 1.0]


def test_bh_is_always_one():
    gap = np.full(6, 0.01); intra = np.full(6, -0.01)
    r = risk.simulate(gap, intra, np.ones(6), RiskOverlay(OverlayConfig('bh'), {}), 5.0, 1, 6)
    assert (r['pos'] == 1).all() and r['trade'].sum() == 1.0


# ------------------------------------------------------------------------------------------- persistence
@pytest.mark.parametrize('method', ['hgb', 'harx', 'ewma'])
def test_save_load_round_trip(tmp_path, method):
    fr = _frames()
    fc = VolForecaster(method, symbols=SYMS, use_exog=False, hgb_params=HGB_FAST).fit(fr, 7 * 100)
    p = tmp_path / 'fc.pkl'
    fc.save(str(p))
    assert (tmp_path / 'fc.json').exists()
    g = VolForecaster.load(str(p))
    assert g.config() == fc.config() and g.stats == fc.stats and g.feature_cols == fc.feature_cols
    for s in SYMS:
        np.testing.assert_array_equal(g.predict(fr)[s], fc.predict(fr)[s])


# ------------------------------------------------------------------------------------------- backtest
def test_backtest_is_deterministic_and_bh_matches_compounding():
    fr = _frames()
    fc = VolForecaster('har', symbols=SYMS, use_exog=False).fit(fr, 7 * 100)
    pr = fc.predict(fr)
    per = {s: risk.periods(fr[s]) for s in SYMS}
    cfg = OverlayConfig('vt', target_k=0.8, band=0.1, dd_threshold=0.05)
    r1 = risk._run(per, pr, fc.stats, cfg, 'AAA', (100, 160), 5.0)
    r2 = risk._run(per, pr, fc.stats, cfg, 'AAA', (100, 160), 5.0)
    np.testing.assert_array_equal(r1['ret'], r2['ret'])
    bh = risk._run(per, pr, fc.stats, OverlayConfig('bh'), 'AAA', (100, 160), 0.0)
    P = per['AAA']; df = fr['AAA']
    eq = np.prod(1 + bh['ret'])
    assert np.isclose(eq, df['close'].values[P['last'][159]] / df['open'].values[P['first'][100]])
    m = risk.metrics(r1['ret'], r1['pos'], r1['trade'])
    assert 0 <= m['expo'] <= 1 and m['mdd'] >= 0 and np.isfinite(m['sharpe'])


def test_sharpe_diff_test_detects_identical_series():
    rng = np.random.default_rng(0); x = rng.normal(5e-4, 0.01, 300)
    t = risk.sharpe_diff_test(x, x, B=200)
    assert t['dsharpe'] == 0 and t['ci_lo'] == 0 and t['ci_hi'] == 0
    t = risk.sharpe_diff_test(x + 2e-3, x, B=200)
    assert t['dsharpe'] > 0 and t['ci_lo'] > 0 and t['p'] < 0.05


def test_cli_backtest_fit_predict_end_to_end(tmp_path):
    """CLI smoke on synthetic CSVs (linear/EWMA forecasters need no exog files)."""
    d = tmp_path / 'data'; d.mkdir()
    for i, s in enumerate(SYMS):
        f = _frame(days=300, seed=i)
        f['Date'] = f['Date'].dt.strftime('%Y-%m-%d %H:%M:%S')
        f.to_csv(d / f'{s}_1h_alpaca_2021-01-01_2022-12-31.csv', index=False)
    out = tmp_path / 'bt'
    risk.main(['backtest', '--data-dir', str(d), '--symbols', *SYMS, '--forecasters', 'ewma', 'har',
               '--boot', '50', '--out', str(out)])
    for name in ('report.md', 'records.jsonl', 'sharpe_tests.json', 'default_policy.json', 'forecast_accuracy.jsonl'):
        assert (out / name).exists()
    m = tmp_path / 'model'
    risk.main(['fit', '--data-dir', str(d), '--symbols', *SYMS, '--method', 'har', '--out', str(m)])
    res = risk.main(['predict', '--model', str(m), '--data-dir', str(d)])['results']
    assert [r['symbol'] for r in res] == SYMS
    for r in res:
        assert 0.0 <= r['recommended_exposure'] <= risk.DEFAULT_POLICY.cap
        assert r['execute'] == 'next session open'
