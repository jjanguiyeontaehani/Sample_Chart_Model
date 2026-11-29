"""Opt-in risk-layer options: cash yield / borrow cost, bar-level rebalancing, validation objectives, daily-horizon
targets (target_unit='day', har_d). Defaults must keep the old numbers (see test_additivity.py)."""
import json
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'model'))
sys.path.insert(0, HERE)
import risk  # noqa: E402
from risk import OverlayConfig, RiskOverlay, VolForecaster  # noqa: E402
from test_risk import SYMS, _frame, _frames  # noqa: E402


def test_cash_and_borrow_carry():
    n = 50
    gap = np.zeros(n); intra = np.zeros(n)
    ov = RiskOverlay(OverlayConfig('vt', cap=2.0), {7: {'median': 0.0, 'q33': 0.0, 'q67': 0.0}})
    half = np.full(n, 0.5)                  # raw target exposure
    r = risk.simulate(gap, intra, half, ov, 0.0, 1, n, cash_rate=0.0252, periods_per_year=252)
    np.testing.assert_allclose(r['ret'], 0.5 * 0.0252 / 252)
    lev = np.full(n, 1.5)
    r = risk.simulate(gap, intra, lev, ov, 0.0, 1, n, cash_rate=0.03, borrow_rate=0.0504, periods_per_year=252)
    np.testing.assert_allclose(r['ret'], -0.5 * 0.0504 / 252)
    # defaults: identical to the no-carry path
    a = risk.simulate(gap + 0.01, intra, half, ov, 5.0, 1, n)
    b = risk.simulate(gap + 0.01, intra, half, ov, 5.0, 1, n, cash_rate=0.0, borrow_rate=0.0)
    np.testing.assert_array_equal(a['ret'], b['ret'])


def test_metrics_rf_only_changes_sharpe_sortino():
    x = np.random.default_rng(0).normal(4e-4, 0.01, 500)
    m0, m1 = risk.metrics(x), risk.metrics(x, rf=0.05)
    assert m1['sharpe'] < m0['sharpe'] and m1['cagr'] == m0['cagr'] and m1['mdd'] == m0['mdd']
    assert risk.metrics(x, rf=0.0) == m0


def test_to_daily_compounds_bar_returns():
    fr = _frames()
    df = fr['AAA']
    P = risk.periods(df, 'bar')
    res = {'ret': np.full(len(P), 0.001), 'pos': np.ones(len(P)), 'trade': np.zeros(len(P)), 'drawdown': 0.0}
    d = risk.to_daily(res, P['date'].values)
    assert len(d['ret']) == len(risk.periods(df))
    np.testing.assert_allclose(d['ret'], 1.001 ** 7 - 1)


def test_select_score_objectives():
    x = np.random.default_rng(1).normal(3e-4, 0.01, 400)
    assert risk.select_score(x, 'sharpe') == pytest.approx(risk.sharpe(x))
    assert risk.select_score(x, 'mdd') == pytest.approx(-risk.metrics(x)['mdd'])
    assert risk.select_score(x, 'calmar') == pytest.approx(risk.metrics(x)['calmar'])
    with pytest.raises(ValueError):
        risk.select_score(x, 'nope')


def test_future_logvol_days_matches_manual_sum():
    df = _frame(days=40)
    y, rv2 = risk.future_logvol_days(df['Date'], df['close'].values, 2)
    r = np.r_[0.0, np.diff(np.log(df['close'].values))]
    t = 7 * 10 + 6                               # last bar of day 10 -> days 11, 12 = bars 77..90
    assert rv2[t] == pytest.approx(np.sum(r[t + 1:t + 15] ** 2))
    assert rv2[t - 3] == pytest.approx(rv2[t])  # any bar of day 10 sees the same next-2-day window
    assert np.isnan(rv2[-1]) and np.isfinite(y[t])
    F = risk.daily_har_features(df)
    assert F['dlrv1'].iloc[t] == pytest.approx(0.5 * np.log(np.sum(r[t - 6:t + 1] ** 2) + risk.EPS))


@pytest.mark.parametrize('method', ['har_d', 'har', 'hgb'])
def test_day_unit_forecaster_is_causal_and_roundtrips(method, tmp_path):
    train_end = 7 * 100
    k = train_end + 20
    kw = dict(method=method, horizons=(1, 5), symbols=SYMS, use_exog=False, target_unit='day',
              hgb_params=dict(max_iter=20, min_samples_leaf=20))
    f1, f2 = _frames(), _frames(bump_after=k)
    a = VolForecaster(**kw).fit(f1, train_end)
    b = VolForecaster(**kw).fit(f2, train_end)
    assert a.stats == b.stats
    pa, pb = a.predict(f1), b.predict(f2)
    for s in SYMS:
        np.testing.assert_allclose(pa[s][:k + 1], pb[s][:k + 1], equal_nan=True)
        assert np.isfinite(pa[s][risk.WARM:]).all()
    a.save(str(tmp_path / 'm.pkl'))
    c = VolForecaster.load(str(tmp_path / 'm.pkl'))
    assert c.target_unit == 'day' and json.load(open(tmp_path / 'm.json'))['config']['target_unit'] == 'day'
    for s in SYMS:
        np.testing.assert_array_equal(c.predict(f1)[s], pa[s])


def test_har_d_requires_day_unit_and_default_config_unchanged():
    with pytest.raises(ValueError):
        VolForecaster('har_d', symbols=SYMS)
    assert 'target_unit' not in VolForecaster('har', symbols=SYMS, use_exog=False).config()


def test_cli_backtest_options(tmp_path):
    d = tmp_path / 'data'; d.mkdir()
    for i, s in enumerate(SYMS):
        f = _frame(days=300, seed=i)
        f['Date'] = f['Date'].dt.strftime('%Y-%m-%d %H:%M:%S')
        f.to_csv(d / f'{s}_1h_alpaca_2021-01-01_2022-12-31.csv', index=False)
    out = tmp_path / 'bt'
    risk.main(['backtest', '--data-dir', str(d), '--symbols', *SYMS, '--forecasters', 'har', '--families', 'vt',
               'vt_default', '--select', 'calmar', '--rebalance', 'bar', '--cash-rate', '0.03', '--borrow-rate',
               '0.05', '--boot', '50', '--out', str(out)])
    dp = json.load(open(out / 'default_policy.json'))
    assert dp['select'] == 'calmar' and dp['rebalance'] == 'bar' and dp['cash_rate'] == 0.03
    recs = [json.loads(line) for line in open(out / 'records.jsonl')]
    assert {r['family'] for r in recs} >= {'vt', 'vt_default', 'bh'}
