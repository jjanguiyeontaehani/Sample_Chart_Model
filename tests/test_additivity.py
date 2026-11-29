"""The HARNet / pooled additions are opt-in: existing forecasters, CLI outputs and old checkpoints must be unchanged.
Reference values come from tests/_make_risk_snapshot.py run on master f7fde87 (before the additions)."""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'model'))
sys.path.insert(0, HERE)
import risk  # noqa: E402
from _make_risk_snapshot import snapshot_values  # noqa: E402
from test_risk import SYMS, _frames  # noqa: E402

SNAP = os.path.join(HERE, 'data', 'risk_snapshot.npz')


def test_existing_outputs_match_pre_change_snapshot():
    ref = np.load(SNAP, allow_pickle=False)
    now = snapshot_values()
    assert set(now) == set(ref.files)
    for k in ref.files:
        if ref[k].dtype.kind in 'US':
            assert (now[k] == ref[k]).all(), k
        else:
            np.testing.assert_allclose(now[k], ref[k], rtol=1e-9, atol=1e-12, equal_nan=True, err_msg=k)


def test_defaults_unchanged():
    assert risk.METHODS == ('ewma', 'har', 'harx', 'harx_lvl', 'hgb', 'ens')
    assert risk.FAMILIES == ['vt', 'vt15', 'regime', 'combo', 'vt_fixed']
    assert risk.DEFAULT_METHOD == 'har'
    assert risk.DEFAULT_POLICY == risk.OverlayConfig('vt', 30, 0.6, 1.0, 0.0, 0.2, 0.5)
    assert risk.policy_grid('vt_default') == [risk.DEFAULT_POLICY]
    fc = risk.VolForecaster('har', symbols=SYMS, use_exog=False)
    assert set(fc.config()) == {'method', 'horizons', 'use_exog', 'symbols', 'hgb_params', 'ewma_halflife'}


def test_legacy_checkpoint_still_loads():
    fc = risk.VolForecaster.load(os.path.join(HERE, 'data', 'legacy_har.pkl'))
    ref = np.load(SNAP)
    fr = _frames()
    for s in SYMS:
        np.testing.assert_allclose(fc.predict(fr)[s], ref[f'pred|har|{s}'], rtol=1e-9, equal_nan=True)
