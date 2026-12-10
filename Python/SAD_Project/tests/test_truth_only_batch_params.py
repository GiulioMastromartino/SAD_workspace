"""The truth-only optimizer must not leave any estimator path enabled."""
import numpy as np

from SAD_Project.core import config as C
from SAD_Project.optimization.objective import build_batch_params
from SAD_Project.optimization.params import DEFAULTS


def test_estimator_false_disables_every_estimator_consumer(monkeypatch):
    monkeypatch.setattr(C, 'EST_ENABLED', True, raising=False)
    monkeypatch.setattr(C, 'QRAUKF_ENABLED', True, raising=False)
    bp, _ = build_batch_params(np.array(DEFAULTS, float), estimator=False,
                              point_error_mode=1)
    assert bp.att_ukf is False
    assert bp.est_qraukf is False
    assert bp.ctrl_use_est is False
    assert bp.ctrl_use_est_rate is False
    assert bp.ctrl_predict is False
    assert bp.est_decimate is False
    assert bp.est_track_only is False
