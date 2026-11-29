"""Causality checks for data/exog.py and scripts/vol_exp.py (synthetic data, no network)."""
import importlib.util
import os
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from data import exog  # noqa: E402

spec = importlib.util.spec_from_file_location('vol_exp', os.path.join(ROOT, 'scripts', 'vol_exp.py'))
vol_exp = importlib.util.module_from_spec(spec); spec.loader.exec_module(vol_exp)


def _grid(days=60):
    ts = []
    for d in pd.bdate_range('2021-03-01', periods=days):
        for h in range(14, 21):  # 7 bars/day labelled like the fetcher (winter-ish UTC hours)
            ts.append(d + pd.Timedelta(hours=h))
    return pd.Series(pd.to_datetime(ts))


def _write_fake(tmp, grid, rng, bump_after=None):
    os.makedirs(tmp / 'alpaca', exist_ok=True)
    for e in exog.ETFS:
        c = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, len(grid))))
        if bump_after is not None:
            c[bump_after + 1:] *= 1.5
        pd.DataFrame({'Date': grid.dt.strftime('%Y-%m-%d %H:%M:%S'), 'close': c}).to_csv(
            tmp / 'alpaca' / f'{e}_1h_alpaca_2021-01-01_2021-12-31.csv', index=False)
    days = pd.DatetimeIndex(grid.dt.normalize().unique())
    for t in exog.VIX_TICKERS:
        v = 20 + rng.normal(0, 1, len(days))
        if bump_after is not None:
            v[days > grid.iloc[bump_after].normalize() - pd.Timedelta(days=1)] += 30  # changes the bump day's own close
        pd.DataFrame({'Close': v}, index=days.rename('Date')).to_csv(tmp / f"{t.strip('^')}_daily.csv")
    for s in ('AAPL', 'GOOGL'):
        pd.DataFrame({'when': ['2021-04-01 16:30:00-04:00'], 'EPS Estimate': [1.0]}).to_csv(tmp / f'earnings_{s}.csv', index=False)


def test_build_exog_is_causal(tmp_path, monkeypatch):
    grid = _grid(); k = 7 * 40 + 3
    rng = np.random.default_rng(0)
    close = 50 * np.exp(np.cumsum(rng.normal(0, 0.01, len(grid))))
    outs = []
    for bump in (None, k):
        d = tmp_path / str(bump); d.mkdir()
        _write_fake(d, grid, np.random.default_rng(1), bump_after=bump)
        monkeypatch.setattr(exog, 'EXOG_DIR', str(d))
        c = close.copy()
        if bump is not None:
            c[k + 1:] *= 2.0
        outs.append(exog.build_exog(grid, 'AAPL', c, data_dirs=[str(d / 'alpaca')]))
    a, b = outs
    np.testing.assert_allclose(a.iloc[:k + 1].values, b.iloc[:k + 1].values, equal_nan=True)
    assert not np.allclose(a.iloc[k + 1:].fillna(0).values, b.iloc[k + 1:].fillna(0).values)


def test_vix_is_lagged_one_day(tmp_path, monkeypatch):
    grid = _grid(10)
    _write_fake(tmp_path, grid, np.random.default_rng(2))
    monkeypatch.setattr(exog, 'EXOG_DIR', str(tmp_path))
    out = exog.build_exog(grid, 'QQQ', np.linspace(10, 11, len(grid)), data_dirs=[str(tmp_path / 'alpaca')])
    vix = pd.read_csv(tmp_path / 'VIX_daily.csv', index_col=0, parse_dates=True)['Close']
    # bars of day 3 must carry the close of day 2
    day3 = grid.dt.normalize() == vix.index[2]
    assert np.allclose(out.loc[day3.values, 'lvix'], np.log(vix.iloc[1]))
    assert np.isnan(out.loc[(grid.dt.normalize() == vix.index[0]).values, 'lvix']).all()


def test_event_feats():
    td = pd.bdate_range('2021-01-04', periods=10)
    day = pd.Series(np.repeat(td, 2))
    f = exog._event_feats(day, td, ['2021-01-08'], 10, 'x')  # 5th trading day
    assert f['x_today'].values.reshape(-1, 2)[:, 0].tolist() == [0, 0, 0, 0, 1, 0, 0, 0, 0, 0]
    assert f['x_to_next'].values[0] == pytest.approx(0.4)
    assert f['x_since'].values[-1] == pytest.approx(0.5)


def test_base_features_causal_targets_future():
    grid = _grid(40); rng = np.random.default_rng(3)
    c = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, len(grid))))
    df = pd.DataFrame({'Date': grid, 'open': c, 'high': c * 1.01, 'low': c * 0.99, 'close': c, 'volume': 1e6})
    k = 150
    df2 = df.copy(); df2.loc[k + 1:, ['open', 'high', 'low', 'close']] *= 1.3; df2.loc[k + 1:, 'volume'] = 5e6
    f1, r1, lc1, _ = vol_exp.base_features(df); f2, r2, lc2, _ = vol_exp.base_features(df2)
    np.testing.assert_allclose(f1.iloc[:k + 1].values, f2.iloc[:k + 1].values, equal_nan=True)
    Y, RV2, B, D = vol_exp.targets(r1, lc1, [1, 7], np.full(len(r1), 0.01))
    assert Y[k, 0] == pytest.approx(0.5 * np.log(r1[k + 1] ** 2 + vol_exp.EPS))
    assert np.isnan(Y[-7:, 1]).all() and not np.isnan(Y[-8, 1])
