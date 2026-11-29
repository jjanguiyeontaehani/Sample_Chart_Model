"""Per-symbol labels / normalisation use only that symbol's train split; commonality features are causal;
universe alignment (synthetic data only)."""
import os
import sys

import numpy as np
import pandas as pd
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'model'))
sys.path.insert(0, HERE)
import labels  # noqa: E402
import pooled  # noqa: E402
import risk  # noqa: E402
from risk import VolForecaster  # noqa: E402
from test_risk import _frame  # noqa: E402

SY = ['AAA', 'BBB', 'CCC']
TE = 7 * 100


def _fr(change=None, after=None, scale=1.0):
    """3 symbols; optionally symbol ``change`` gets different data after bar ``after`` (or everywhere, scaled)."""
    out = {}
    for i, s in enumerate(SY):
        f = _frame(seed=i, bump_after=after if s == change else None)
        if s == change and after is None:      # change the whole history of that symbol (incl. its train split)
            r = np.r_[0.0, np.diff(np.log(f['close'].values))] * scale
            f['close'] = 100 * np.exp(np.cumsum(r)); f['open'] = f['close']
            f['high'] = f['close'] * 1.001; f['low'] = f['close'] * 0.999
        out[s] = f
    return out


def _y(fr, h=7):
    return {s: risk.future_logvol(f['close'].values, h)[0] for s, f in fr.items()}


# ------------------------------------------------------------------------------------------ labels
def test_regime_thresholds_per_symbol_use_only_own_train_split():
    base = pooled.regime_thresholds(_y(_fr()), TE, 7, 'symbol')
    fut = pooled.regime_thresholds(_y(_fr('AAA', after=TE)), TE, 7, 'symbol')       # AAA changes after train
    assert fut == base
    other = pooled.regime_thresholds(_y(_fr('BBB', scale=3.0)), TE, 7, 'symbol')    # BBB changes everywhere
    assert other['AAA'] == base['AAA'] and other['CCC'] == base['CCC'] and other['BBB'] != base['BBB']
    g0 = pooled.regime_thresholds(_y(_fr()), TE, 7, 'global')
    g1 = pooled.regime_thresholds(_y(_fr('BBB', scale=3.0)), TE, 7, 'global')
    assert g1['AAA'] != g0['AAA'] and len(set(g0.values())) == 1                     # global: shared + pooled
    y = _y(_fr())['AAA']
    lab = pooled.regime_labels(y, base['AAA'])
    t = np.arange(risk.WARM, TE - 7)
    assert abs(np.mean(lab[t] == 2) - 1 / 3) < 0.01 and np.isnan(lab[-1])


def test_barrier_sigma_per_symbol_and_labels():
    cl = lambda fr: {s: f['close'].values for s, f in fr.items()}
    s0 = pooled.barrier_sigma(cl(_fr()), TE, 'symbol')
    assert pooled.barrier_sigma(cl(_fr('AAA', after=TE)), TE, 'symbol') == s0
    s1 = pooled.barrier_sigma(cl(_fr('BBB', scale=3.0)), TE, 'symbol')
    assert s1['AAA'] == s0['AAA'] and np.isclose(s1['BBB'], 3 * s0['BBB'], rtol=1e-6)
    c = _fr()['AAA']['close'].values
    r = np.diff(np.log(c))[risk.WARM:TE - 1]
    assert np.isclose(s0['AAA'], np.std(r))
    lab, hit = pooled.barrier_labels(c, 7, 1.5, s0['AAA'])
    b = 1.5 * s0['AAA'] * np.sqrt(7)
    ref, _ = labels.triple_barrier_labels(c, b, b, 7, mark_incomplete=True)
    np.testing.assert_array_equal(lab, ref)
    assert set(np.unique(lab[np.isfinite(lab)])) <= {-1.0, 0.0, 1.0} and np.isnan(hit[-1])


# ------------------------------------------------------------------------------------- normalisation
@pytest.mark.parametrize('opt', [dict(target_norm='symbol'), dict(feat_norm='symbol')])
def test_per_symbol_normalisation_stats_use_only_own_train_split(opt):
    kw = dict(method='harx', symbols=SY, use_exog=False, **opt)
    a = VolForecaster(**kw).fit(_fr(), TE)
    b = VolForecaster(**kw).fit(_fr('AAA', after=TE), TE)       # future of AAA changes -> nothing changes
    c = VolForecaster(**kw).fit(_fr('BBB', scale=3.0), TE)      # BBB's own train data changes
    key = 'tnorm' if 'target_norm' in opt else 'fscale'
    get = (lambda f, s: f.tnorm[7][s]) if key == 'tnorm' else (lambda f, s: f.fscale[s])
    assert get(a, 'AAA') == get(b, 'AAA') == get(c, 'AAA')
    assert get(a, 'BBB') != get(c, 'BBB')
    pa, pb = a.predict(_fr()), b.predict(_fr('AAA', after=TE))
    np.testing.assert_allclose(pa['AAA'][:TE + 1], pb['AAA'][:TE + 1], equal_nan=True)


def test_target_norm_symbol_matches_own_moments_and_global_is_affine_noop_for_ols():
    fr = _fr()
    f = VolForecaster('harx', symbols=SY, use_exog=False, target_norm='symbol').fit(fr, TE)
    y = _y(fr)['BBB'][risk.WARM:TE - 7]
    mu, sd = f.tnorm[7]['BBB']
    assert np.isclose(mu, np.nanmean(y)) and np.isclose(sd, np.nanstd(y), rtol=1e-6)
    g = VolForecaster('harx', symbols=SY, use_exog=False, target_norm='global').fit(fr, TE).predict(fr)
    n = VolForecaster('harx', symbols=SY, use_exog=False).fit(fr, TE).predict(fr)
    for s in SY:
        np.testing.assert_allclose(g[s], n[s], atol=1e-8, equal_nan=True)


def test_normalised_forecaster_round_trip(tmp_path):
    fr = _fr()
    f = VolForecaster('harnet_x', symbols=SY, use_exog=False, target_norm='symbol', feat_norm='symbol',
                      harnet_params=dict(epochs=2, device='cpu', hidden=8)).fit(fr, TE, val_end=TE + 140)
    f.save(str(tmp_path / 'f.pkl'))
    g = VolForecaster.load(str(tmp_path / 'f.pkl'))
    assert g.config()['target_norm'] == 'symbol' and g.fscale == f.fscale
    for s in SY:
        np.testing.assert_allclose(g.predict(fr)[s], f.predict(fr)[s], atol=1e-6, equal_nan=True)


# ---------------------------------------------------------------------------------------- commonality
def test_commonality_features_are_causal(tmp_path):
    k = 7 * 90 + 2
    def cf(fr):
        b = {s: risk.base_features(f) for s, f in fr.items()}
        return risk.commonality_features(fr, b, market='AAA')
    a = cf(_fr()); b = cf(_fr('BBB', after=k))
    assert set(a.columns) == set(risk.COMMON_COLS)
    np.testing.assert_allclose(a.iloc[:k + 1].values, b.iloc[:k + 1].values, equal_nan=True)
    assert not np.allclose(a.iloc[k + 1:].fillna(0).values, b.iloc[k + 1:].fillna(0).values)
    fr = _fr(); base = {s: risk.base_features(f) for s, f in fr.items()}
    np.testing.assert_allclose(a['cs_lrv7'].values[200:], np.mean([base[s]['lrv7'].values[200:] for s in SY], 0))
    np.testing.assert_allclose(a['mkt_lrv35'].values[200:], base['AAA']['lrv35'].values[200:])
    with pytest.raises(ValueError):
        risk.commonality_features({'AAA': fr['AAA'], 'BBB': fr['BBB'].iloc[:-7]}, base, market='AAA')


def test_commonality_forecaster_needs_universe_features():
    fr = _fr()
    f = VolForecaster('harx', symbols=SY, use_exog=False, commonality=True)
    F = f.features({**fr, 'SPY': fr['AAA']})
    assert all(c in F['AAA'].columns for c in risk.COMMON_COLS)
    f.fit(fr, TE, F)
    assert any(c.startswith('cs_') for c in f.exog_cols)
    with pytest.raises(ValueError):
        f.predict_one('AAA', fr['AAA'])


# ------------------------------------------------------------------------------------------ alignment
def test_align_universe_fills_missing_bars_and_drops_late_symbols(tmp_path):
    d = tmp_path / 'data'; d.mkdir()
    a = _frame(days=60, seed=0); b = _frame(days=60, seed=1).drop(index=[30, 31]); c = _frame(days=60, seed=2).iloc[7 * 20:]
    for s, f in (('AAA', a), ('BBB', b), ('LATE', c)):
        f = f.copy(); f['Date'] = f['Date'].dt.strftime('%Y-%m-%d %H:%M:%S')
        f.to_csv(d / f'{s}_1h_alpaca_2021-01-01_2021-12-31.csv', index=False)
    frames, q, dropped = pooled.align_universe(['AAA', 'BBB', 'LATE'], str(d), ref='AAA', max_missing_frac=0.01)
    assert set(frames) == {'AAA', 'BBB'} and 'LATE' in dropped
    assert q.loc['BBB', 'missing_grid_bars'] == 2
    fb = frames['BBB']
    assert len(fb) == len(a) and (fb['Date'].values == frames['AAA']['Date'].values).all()
    assert fb['close'].iloc[30] == fb['close'].iloc[29] and fb['volume'].iloc[30] == 0
    assert not fb[['open', 'high', 'low', 'close', 'volume']].isna().any().any()
