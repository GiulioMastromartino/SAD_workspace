"""The angle->distance cascade mode must build and run in truth control."""
import numpy as np

import sad_py
from SAD_Project.optimization.objective import build_batch_params
from SAD_Project.optimization.params import DEFAULTS


def test_cascade_mode_builds_and_runs():
    bp, _ = build_batch_params(np.array(DEFAULTS, float), estimator=False,
                              point_error_mode=2)
    bp.track_dt = 0.2
    bp.cascade_outer_K = 3.0
    r = sad_py.run_mission_batch(1, 990000, bp)
    assert r['failed'][0] == 0
    assert np.isfinite(r['point_ground_p50_m'][0])
    assert np.isfinite(r['point_ground_p95_m'][0])
