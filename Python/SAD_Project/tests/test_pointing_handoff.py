"""Pointing hand-off regression gate.

The controller hand-off must stay explicit: the estimate aligns with the
control epoch, so the one-step q_hat prediction is a lead unless the reference
is led too (see R_ADAPT_PROPOSAL 8.10/8.11).  With the prediction silently on,
the reference scenario points at 132-168"; with it off, at ~4".

This gate:
  * locks the batch default to "no prediction";
  * runs the accepted two-head reference scenario and checks the *physical*
    pointing (ephemeris LOS, same timestamp) stays under 20".
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'python'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'Python'))

import sad_py
import SAD_Project.optimization.bank_optimizer as B
import SAD_Project.optimization.bank_params as BP
from SAD_Project.optimization import pointing_map as PM

D2A = 3600.0
VECTOR = os.path.join(os.path.dirname(__file__), '..', 'results_opt',
                      'bank_result_bank4_twohead_v2.json')


def _boresight(q):
    q = np.asarray(q, float)
    q = q / np.linalg.norm(q, axis=1)[:, None]
    x, y, z, w = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    return np.stack([1 - 2 * (y * y + z * z),
                     2 * (x * y + z * w),
                     2 * (x * z - y * w)], axis=1)


def test_batch_default_handoff_is_no_prediction():
    # The batch default that silently predicted one step is gone.
    assert sad_py.BatchParams().ctrl_predict is False


def test_reference_pointing_stays_under_20_arcsec():
    doc = json.load(open(VECTOR))
    th = np.array([doc['params'][n] for n in BP.space(4)[0]], float)
    bp = B._bp(th, 4, True)
    bp.est_bank_n = 1
    bp.track_dt = 0.2
    bp.ctrl_use_est = True
    bp.ctrl_predict = False           # explicit, never the default
    bp.record_history = True
    bp.st_secondary = 2
    bp.st2_mount_cant_deg = 100.0
    bp.st2_mount_azim_deg = 180.0
    bp.st_bias_max = 0.0
    bp.qraukf_n_st_heads = 2
    bp.qraukf_adapt = False
    res = sad_py.run_mission_batch(1, 600000, bp)
    t = np.array(res['hist_t'], float)
    q = np.array(res['hist_q'], float).reshape(len(t), 4)
    rv = np.array(res['hist_r'], float).reshape(len(t), 3)
    vis = np.array(res['hist_point_vis'], float).ravel() > 0.5
    los = PM.los_unit(t, rv)
    ang = np.degrees(np.arccos(np.clip(
        np.sum(_boresight(q) * los, axis=1), -1, 1))) * D2A
    p50 = float(np.median(ang[vis]))
    assert p50 < 20.0, (
        'physical pointing %.1f" >= 20" -- check the controller hand-off '
        '(ctrl_predict must be False without a matching reference lead)' % p50)