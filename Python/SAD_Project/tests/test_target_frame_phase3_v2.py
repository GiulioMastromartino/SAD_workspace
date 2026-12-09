"""Phase 3 v2 LOS-gain controller tests and the J/torque sign check."""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, '..')
sys.path.insert(0, os.path.join(HERE, '..'))
sys.path.insert(0, os.path.join(HERE, '..', '..'))

import sad_py
import SAD_Project.optimization.pointing_map as PM
from SAD_Project.optimization import bank_optimizer as B

BANK = os.path.join(ROOT, 'results_opt', 'bank_result_bank4_twohead_v2.json')


def _theta():
    d = json.load(open(BANK))
    return np.array([d['params'][n] for n in B.BP.space(4)[0]], float)


def _bp(v2=False, gc=1.0, gi=1.0):
    bp = B._bp(_theta(), 4, True)
    bp.track_dt = 0.2
    bp.ctrl_use_est = False
    bp.ctrl_predict = False
    bp.imu_model = 2
    bp.star_tracker_model = 2
    bp.st_mount_cant_deg = 53.5
    bp.st_mount_azim_deg = 145.0
    bp.st_secondary = 2
    bp.st2_mount_cant_deg = 100.0
    bp.st2_mount_azim_deg = 180.0
    bp.qraukf_n_st_heads = 2
    bp.est_bank_n = 4
    bp.point_roll_avoid = True
    bp.point_roll_max_deg = 90.0
    bp.point_roll_rate_deg_s = 2.0
    bp.maneuver_t0_s = 600.0
    bp.maneuver_t2_s = 6840.0
    bp.point_controller_v2 = 1 if v2 else 0
    bp.point_los_gain_cross = gc
    bp.point_los_gain_inplane = gi
    bp.record_history = True
    return bp


def test_equal_los_gains_reproduce_baseline_exactly():
    a = sad_py.run_mission_batch(1, 990000, _bp(False))
    b = sad_py.run_mission_batch(1, 990000, _bp(True, 1.0, 1.0))
    for key in ('hist_t', 'hist_q', 'hist_tau_cmd'):
        assert np.array_equal(np.asarray(a[key]), np.asarray(b[key]))


def test_j_command_sign_reduces_ground_error():
    J = np.array([[2.0e6, 0.3e6, -0.1e6],
                  [0.2e6, 8.0e6, 0.4e6]])
    e = np.array([100.0, -250.0])
    u = PM.task_ground_rotation(J, e[0], e[1], 1e-6, 1.0, 1.0)
    achieved = J @ u
    assert np.dot(achieved, e) > 0.0
    assert np.linalg.norm(achieved - e) < 1e-3 * np.linalg.norm(e)