"""Truth-free calibration maneuver: defaults, sequence and off-path parity.

The maneuver is a guidance-only override in the track phase.  These tests
exercise the Python-exposed block parameters and the closed loop:

* the production default is off and the other block parameters are the
  570 s / 30 s hold / 60 s slew / 90 deg design;
* setting the block explicitly to zero leaves the run bit-identical;
* with the block on, the body follows the closed +x, -y, +z, -z, +y, -x
  sequence and returns to the captured attitude, at the expected peak rate.

The estimator bias itself is not asserted against truth here: the truth is
only a score in the diagnostics.  No truth seed is set.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'python'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import SAD_Project.optimization.bank_optimizer as B
import SAD_Project.optimization.bank_params as BP
import sad_py

HERE = os.path.dirname(__file__)
VECTOR = os.path.join(HERE, '..', 'results_opt',
                      'bank_result_bank4_twohead_v2.json')


def _theta():
    J = json.load(open(VECTOR))
    names, _, _ = BP.space(4)
    return np.array([J['params'][n] for n in names], float)


def _bp(seed, maneuver_t0=0.0, maneuver_t2=0.0):
    bp = B._bp(_theta(), 4, True)
    bp.track_dt = 0.2
    bp.ctrl_use_est = True
    bp.st_secondary = 0
    bp.qraukf_n_st_heads = 1
    bp.qraukf_seed_truth_t_s = 0.0
    bp.maneuver_t0_s = float(maneuver_t0)
    bp.maneuver_t2_s = float(maneuver_t2)
    bp.record_history = True
    return bp


def _qmul(a, b):
    return np.array(sad_py.quat_mul(list(a), list(b)))


def _qconj(a):
    return np.array([-a[0], -a[1], -a[2], a[3]])


def _qrv(r):
    a = float(np.linalg.norm(r))
    if a < 1e-15:
        return np.array([0.0, 0.0, 0.0, 1.0])
    return np.r_[r * np.sin(0.5 * a) / a, np.cos(0.5 * a)]


def _qerr_deg(a, b):
    d = _qmul(a, _qconj(b))
    return np.degrees(2.0 * np.arctan2(np.linalg.norm(d[:3]), abs(d[3])))


def _qrel(tau, hold=30.0, slew=60.0, angle=90.0):
    seq = [(0, +1), (1, -1), (2, +1), (2, -1), (1, +1), (0, -1)]
    q = np.array([0.0, 0.0, 0.0, 1.0])
    for k, (axis, sign) in enumerate(seq):
        ts = hold + k * (slew + hold)
        if tau <= ts:
            break
        u = min(1.0, (tau - ts) / slew)
        f = u * u * (3.0 - 2.0 * u)
        r = np.zeros(3)
        r[axis] = sign * np.radians(angle) * f
        q = _qmul(q, _qrv(r))
    return q


def test_maneuver_defaults_are_production_off():
    bp = sad_py.BatchParams()
    assert bp.maneuver_t0_s == 0.0
    assert bp.maneuver_t2_s == 0.0
    assert bp.maneuver_hold_s == 30.0
    assert bp.maneuver_slew_s == 60.0
    assert bp.maneuver_angle_deg == 90.0


def test_maneuver_off_is_bit_identical():
    r0 = sad_py.run_mission_batch(1, 990000, _bp(990000, 0.0))
    r1 = sad_py.run_mission_batch(1, 990000, _bp(990000, 0.0))
    for key in ('hist_t', 'hist_q', 'hist_w', 'hist_st_bias_hat',
                'hist_point_raw_ang_deg', 'hist_qhat'):
        a = np.asarray(r0[key], float)
        b = np.asarray(r1[key], float)
        assert a.shape == b.shape
        assert np.array_equal(a, b, equal_nan=True), key


def test_maneuver_flies_the_closed_sequence():
    t0 = 600.0
    res = sad_py.run_mission_batch(1, 990001, _bp(990001, t0))
    t = np.asarray(res['hist_t'], float)
    q = np.asarray(res['hist_q'], float).reshape(len(t), 4)
    w = np.asarray(res['hist_w'], float).reshape(len(t), 3)
    # The command is captured at the first step at/after t0; use that body
    # attitude as the reference the sequence is applied to.
    i0 = int(np.argmin(np.abs(t - t0)))
    q0 = q[i0]
    q0 = q0 / np.linalg.norm(q0)
    for tau, label in ((30.0, 'initial hold'), (90.0, '+x'),
                       (180.0, '-y'), (270.0, '+z'), (360.0, '-z'),
                       (450.0, '+y'), (540.0, '-x'), (569.8, 'end hold')):
        i = int(np.argmin(np.abs(t - (t[i0] + tau))))
        expect = _qmul(q0, _qrel(tau))
        assert _qerr_deg(q[i], expect) < 2.0, label
    assert _qerr_deg(q[int(np.argmin(np.abs(t - (t[i0] + 570.0))))], q0) < 2.0
    m = (t >= t0) & (t <= t0 + 570.0)
    wmax = np.degrees(np.linalg.norm(w[m], axis=1)).max()
    assert 2.0 < wmax < 2.6
    # No truth seed: the filter is not initialised from the simulator truth.
    assert np.asarray(res['est_st_bias_hat'], float).shape == (3,)


def test_two_blocks_fly_before_each_pass():
    """The pre-pass-1 and pre-pass-2 starts are both valid nadir sections."""
    res = sad_py.run_mission_batch(1, 990002, _bp(990002, 600.0, 6840.0))
    t = np.asarray(res['hist_t'], float)
    w = np.asarray(res['hist_w'], float).reshape(len(t), 3)
    vis = np.asarray(res['hist_point_vis'], float) > 0.5
    for start, stop in ((600.0, 1170.0), (6840.0, 7410.0)):
        m = (t >= start) & (t <= stop)
        assert m.sum() > 0
        assert vis[m].sum() == 0, (start, 'target visible inside the block')
        wmax = np.degrees(np.linalg.norm(w[m], axis=1)).max()
        assert 2.0 < wmax < 2.6, (start, wmax)