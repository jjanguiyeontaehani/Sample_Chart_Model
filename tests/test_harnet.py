"""model/harnet.py + the opt-in 'harnet' / 'harnet_x' / 'ens2' forecasters (CPU, synthetic data)."""
import os
import sys

import numpy as np
import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'model'))
sys.path.insert(0, HERE)
import harnet  # noqa: E402
import risk  # noqa: E402
from risk import VolForecaster  # noqa: E402
from test_risk import SYMS, _frames  # noqa: E402

FAST = dict(epochs=3, patience=2, hidden=16, batch_size=512, device='cpu')


def test_qlike_numpy_and_torch_agree_and_min_at_truth():
    rng = np.random.default_rng(0)
    rv2 = np.exp(rng.normal(-9, 1, 500)); p = 0.5 * np.log(rv2) + rng.normal(0, 0.3, 500)
    f2 = np.exp(2 * p); rv2e = rv2 + harnet.EPS   # same EPS as risk.forecast_accuracy
    ref = np.mean(rv2e / f2 - np.log(rv2e / f2) - 1)
    assert np.isclose(harnet.qlike(rv2, p), ref, rtol=1e-6)
    t = harnet._torch_loss('qlike', torch.as_tensor(p), None, torch.as_tensor(np.log(rv2 + harnet.EPS)))
    assert np.isclose(float(t), ref, rtol=1e-6)
    # minimised (=0) by the true variance; shifting the forecast either way increases it
    p0 = 0.5 * np.log(rv2 + harnet.EPS)
    assert harnet.qlike(rv2, p0) < 1e-9
    assert harnet.qlike(rv2, p0 + 0.1) > 0 and harnet.qlike(rv2, p0 - 0.1) > 0


@pytest.mark.parametrize('method', ['harnet', 'harnet_x'])
def test_harnet_step0_equals_har(method):
    """epochs=0: the net is the OLS-initialised linear layer + a zero head -> identical to the fitted HAR(-X)."""
    fr = _frames(); te = 7 * 100
    ref = VolForecaster('har' if method == 'harnet' else 'harx', symbols=SYMS, use_exog=False).fit(fr, te)
    hn = VolForecaster(method, symbols=SYMS, use_exog=False, harnet_params=dict(FAST, epochs=0)).fit(fr, te,
                                                                                                    val_end=te + 140)
    pr, ph = ref.predict(fr), hn.predict(fr)
    for s in SYMS:
        np.testing.assert_allclose(ph[s], pr[s], atol=2e-5, equal_nan=True)   # float32 net vs float64 OLS
        m = hn.models[7][method]
        X = hn._design(method, risk.feature_frame(fr[s], s, SYMS, False))
        np.testing.assert_allclose(m.predict_ols(X), ref.models[7][{'harnet': 'har', 'harnet_x': 'harx'}[method]].predict(X), atol=1e-8)


def test_harnet_tcn_step0_equals_har_too():
    fr = _frames(); te = 7 * 100
    ref = VolForecaster('har', symbols=SYMS, use_exog=False).fit(fr, te)
    hn = VolForecaster('harnet', symbols=SYMS, use_exog=False,
                       harnet_params=dict(FAST, epochs=0, arch='tcn', n_seq=16)).fit(fr, te, val_end=te + 140)
    for s in SYMS:
        np.testing.assert_allclose(hn.predict(fr)[s], ref.predict(fr)[s], atol=2e-5, equal_nan=True)


def test_harnet_trains_improves_val_and_round_trips(tmp_path):
    fr = _frames(); te = 7 * 100
    hn = VolForecaster('harnet', symbols=SYMS, use_exog=False, harnet_params=dict(FAST, epochs=8, lr=3e-3))
    hn.fit(fr, te, val_end=te + 140)
    info = hn.models[7]['harnet'].info
    assert info['val_best'] <= info['val_step0']          # early stopping keeps the best (>= step-0) weights
    p = tmp_path / 'hn.pkl'; hn.save(str(p))
    g = VolForecaster.load(str(p))
    assert g.config() == hn.config() and g.config()['harnet_params']['epochs'] == 8
    for s in SYMS:
        np.testing.assert_allclose(g.predict(fr)[s], hn.predict(fr)[s], atol=1e-6, equal_nan=True)


def test_harnet_is_causal_and_train_only():
    """Changing data after train_end does not change forecasts up to k (val/test rows unused when no val_end)."""
    from test_risk import _frames as F
    te = 7 * 100; k = te + 20
    kw = dict(method='harnet', symbols=SYMS, use_exog=False, harnet_params=FAST)
    a = VolForecaster(**kw).fit(F(), te); b = VolForecaster(**kw).fit(F(bump_after=k), te)
    for s in SYMS:
        np.testing.assert_allclose(a.predict(F())[s][:k + 1], b.predict(F(bump_after=k))[s][:k + 1], atol=1e-6,
                                   equal_nan=True)


def test_ens2_is_mean_of_members():
    fr = _frames(); te = 7 * 100
    hp = dict(FAST, epochs=0)
    e = VolForecaster('ens2', symbols=SYMS, use_exog=False, harnet_params=hp).fit(fr, te, val_end=te + 140)
    assert e._parts() == ['harnet_x', 'harx']
    a = VolForecaster('harnet_x', symbols=SYMS, use_exog=False, harnet_params=hp).fit(fr, te, val_end=te + 140)
    b = VolForecaster('harx', symbols=SYMS, use_exog=False).fit(fr, te)
    np.testing.assert_allclose(e.predict(fr)['AAA'], (a.predict(fr)['AAA'] + b.predict(fr)['AAA']) / 2, atol=1e-6,
                               equal_nan=True)
    c = VolForecaster('ens2', symbols=SYMS, use_exog=False, ens_members=['har', 'hgb'],
                      hgb_params=dict(max_iter=10, min_samples_leaf=20))
    assert c._parts() == ['har', 'hgb'] and c.config()['ens_members'] == ['har', 'hgb']
    with pytest.raises(ValueError):
        VolForecaster('ens2', symbols=SYMS, ens_members=['ewma'])
