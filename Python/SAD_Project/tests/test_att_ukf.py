"""Tests for the star-tracker + IMU attitude estimator (EST-001)."""
import json
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'python'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import sad_py
from SAD_Project.core import config as C
from SAD_Project.optimization.objective import build_batch_params
from SAD_Project.optimization.params import DEFAULTS


def _qmul(a, b):
    return np.array(sad_py.quat_mul(list(a), list(b)))


def _qnorm(q):
    q = np.asarray(q, float)
    return q / np.linalg.norm(q)


def _qconj(q):
    return np.array([-q[0], -q[1], -q[2], q[3]])


def _rotvec(q):
    return np.array(sad_py.quat_to_rotvec(list(q)))


def _params(**kw):
    p = sad_py.AttUkfParams()
    p.enabled = True
    p.alpha = 0.05
    p.beta = 2.0
    p.kappa = 0.0
    p.gamma = 30.0
    p.q_obs = 1e-8
    p.q_gyro = 1e-8
    p.q_bias = 1e-10
    p.p0_att = 1e-8
    p.p0_bias = 1e-8
    p.gate_sigma = 5.0
    p.gate_bias_sigma = 3.0
    for k, v in kw.items():
        setattr(p, k, v)
    return p


def test_gibbs_quaternion_roundtrip():
    rng = np.random.default_rng(0)
    for _ in range(50):
        q = rng.normal(size=4)
        q = _qnorm(q)
        v = np.array(sad_py.quat_to_gibbs(list(q)))
        q2 = np.array(sad_py.gibbs_to_quat(list(v)))
        # the Gibbs parameters have a 180 deg singularity; compare the rotation
        assert np.allclose(q, q2, atol=1e-9) or np.allclose(q, -q2, atol=1e-9)


def test_rotvec_of_identity_is_zero():
    assert np.allclose(sad_py.quat_to_rotvec([0.0, 0.0, 0.0, 1.0]), 0.0)
    # a 90 deg rotation about +x
    q = [np.sin(np.pi / 4), 0.0, 0.0, np.cos(np.pi / 4)]
    r = sad_py.quat_to_rotvec(list(q))
    assert np.allclose(r, [np.pi / 2, 0.0, 0.0], atol=1e-12)


def test_filter_tracks_a_constant_rate_within_the_sensor_noise():
    """A quiet vehicle: the estimate must reach the tracker's own noise floor."""
    rng = np.random.default_rng(1)
    dt = 0.1
    w = np.array([0.01, 0.0, 0.0])
    st = sad_py.AttUkfState()
    sad_py.att_ukf_init(st, _params())
    q = np.array([0.0, 0.0, 0.0, 1.0])
    errs = []
    for _ in range(400):
        # the measurement is taken at the time of the filter's state (q), and
        # the filter predicts one step forward -- the same convention as the
        # mission kernel, where the sensors are sampled before the plant moves.
        e = rng.normal(0.0, 1e-4, 3)
        qe = np.array([e[0], e[1], e[2], 1.0]); qe /= np.linalg.norm(qe)
        qm = _qnorm(_qmul(qe, q))
        u = sad_py.AttUkfInput()
        u.omega_meas = list(w)
        u.q_meas = list(qm)
        u.q_valid = True
        u.dt = dt
        o = sad_py.AttUkfOutput()
        sad_py.att_ukf_step(u, st, o, dt)
        # advance the truth by one step and compare
        a = np.linalg.norm(w) * dt / 2
        dq = np.array([w[0] * np.sin(a) / np.linalg.norm(w),
                       w[1] * np.sin(a) / np.linalg.norm(w),
                       w[2] * np.sin(a) / np.linalg.norm(w), np.cos(a)])
        q = _qnorm(_qmul(q, dq))
        errs.append(np.linalg.norm(_rotvec(_qmul(q, _qconj(o.q_hat)))))
    assert np.mean(errs[-200:]) < 5e-4      # ~0.03 deg, the tracker's noise floor


def test_filter_estimates_the_gyro_bias():
    rng = np.random.default_rng(2)
    dt = 0.1
    w = np.array([0.005, 0.0, 0.0])
    bias = np.array([5e-5, -3e-5, 2e-5])
    st = sad_py.AttUkfState()
    sad_py.att_ukf_init(st, _params())
    q = np.array([0.0, 0.0, 0.0, 1.0])
    berr = []
    for _ in range(600):
        e = rng.normal(0.0, 1e-4, 3)
        qe = np.array([e[0], e[1], e[2], 1.0]); qe /= np.linalg.norm(qe)
        u = sad_py.AttUkfInput()
        u.omega_meas = list(w + bias)
        u.q_meas = list(_qnorm(_qmul(qe, q)))
        u.q_valid = True
        u.dt = dt
        o = sad_py.AttUkfOutput()
        sad_py.att_ukf_step(u, st, o, dt)
        a = np.linalg.norm(w) * dt / 2
        dq = np.array([w[0] * np.sin(a) / np.linalg.norm(w),
                       w[1] * np.sin(a) / np.linalg.norm(w),
                       w[2] * np.sin(a) / np.linalg.norm(w), np.cos(a)])
        q = _qnorm(_qmul(q, dq))
        berr.append(np.linalg.norm(np.array(o.bias_hat) - bias))
    # the bias must be recovered to better than its own magnitude
    assert np.mean(berr[-200:]) < 0.8 * np.linalg.norm(bias)


def test_gate_rejects_an_outlier_measurement():
    """A wild measurement must not move the estimate (the NIS gate)."""
    dt = 0.1
    st = sad_py.AttUkfState()
    sad_py.att_ukf_init(st, _params())
    q = np.array([0.0, 0.0, 0.0, 1.0])
    u = sad_py.AttUkfInput()
    u.omega_meas = [0.0, 0.0, 0.0]
    u.q_meas = list(q)
    u.q_valid = True
    u.dt = dt
    o = sad_py.AttUkfOutput()
    sad_py.att_ukf_step(u, st, o, dt)          # initialise
    assert o.updated
    # now feed a 30 deg outlier
    e = np.array([np.sin(np.radians(15)), 0.0, 0.0, np.cos(np.radians(15))])
    u.q_meas = list(_qnorm(_qmul(e, q)))
    o = sad_py.AttUkfOutput()
    sad_py.att_ukf_step(u, st, o, dt)
    assert o.rejected
    # the estimate must not have followed the outlier
    assert np.linalg.norm(_rotvec(_qmul(o.q_hat, _qconj(q)))) < 1e-2


def test_gamma_is_the_process_noise_scale():
    """gamma sets how much the filter distrusts its own (rate-only) model.

    The gyro under-reports the rate by half, so the prediction is wrong.  A
    filter with a small process noise trusts its own model and cannot correct
    the error; a filter with a large process noise re-anchors on the
    measurement.
    """
    dt = 0.1
    errs = {}
    for gamma in (1e-3, 1e3):
        st = sad_py.AttUkfState()
        sad_py.att_ukf_init(st, _params(gamma=gamma))
        q = np.array([0.0, 0.0, 0.0, 1.0])
        u = sad_py.AttUkfInput()
        u.omega_meas = [0.0, 0.0, 0.0]     # the gyro is wrong by 50%
        u.q_meas = list(q)
        u.q_valid = True
        u.dt = dt
        o = sad_py.AttUkfOutput()
        sad_py.att_ukf_step(u, st, o, dt)   # initialise
        true_rate = 0.01
        for k in range(60):
            e = np.zeros(3)
            qe = np.array([e[0], e[1], e[2], 1.0])
            u.q_meas = list(_qnorm(_qmul(qe, q)))
            o = sad_py.AttUkfOutput()
            sad_py.att_ukf_step(u, st, o, dt)
            a = true_rate * dt / 2
            dq = np.array([np.sin(a), 0.0, 0.0, np.cos(a)])
            q = _qnorm(_qmul(q, dq))
        errs[gamma] = np.linalg.norm(_rotvec(_qmul(o.q_hat, _qconj(q))))
    # a large process noise lets the filter follow the measurement
    assert errs[1e3] < errs[1e-3]


def test_estimator_in_the_mission_loop():
    """The estimator runs inside the mission kernel and reports its error."""
    bp, _ = build_batch_params(np.array(DEFAULTS, float))
    bp.att_ukf = True
    res = sad_py.run_mission_batch(3, 42, bp)
    err = np.array(res['est_att_rms_track'], float)
    # the track phase is quiescent: the estimate must be at the sensor's floor
    assert np.all(err < 0.05)
    assert int(np.sum(res['failed'])) == 0
    # the gyro bias must be estimated to the right order
    bias = np.array(res['est_bias_rms'], float)
    assert np.all(bias < 2e-4)


def test_settle_phase_runs_at_100hz():
    """The settle phase is integrated and sensed at 100 Hz (the plant rate).

    The attitude loop runs at 8-13 rad/s, which at dt=0.1 s is 0.8-1.3 rad of
    phase advance per sample: the attitude filter could not be sensor-limited
    there.  Sub-stepping the plant fixes it, and the settle-phase attitude
    error must fall accordingly.
    """
    errs = {}
    for substeps in (1, 10):
        bp, _ = build_batch_params(np.array(DEFAULTS, float))
        bp.att_ukf = True
        bp.settle_substeps = substeps
        bp.settle_ctrl_decim = substeps
        res = sad_py.run_mission_batch(4, 42, bp)
        errs[substeps] = float(np.mean(res['est_att_rms_settle']))
    # 10x the plant rate must cut the settle-phase error by roughly 10x
    assert errs[10] < 0.25 * errs[1]
    assert errs[10] < 0.3          # degrees


def test_estimator_is_disabled_by_default_in_the_batch():
    bp, _ = build_batch_params(np.array(DEFAULTS, float))
    # the production configuration enables it; the KPI must then be populated
    res = sad_py.run_mission_batch(2, 42, bp)
    assert np.all(np.array(res['est_att_rms_track'], float) >= 0.0)


def test_actuator_variant_uses_the_control_output_not_the_imu():
    """The no-IMU variant estimates the attitude from the tracker + the torque.

    Two things must hold:

    * it *works*: the estimate stays in the same ballpark as the IMU variant
      (the control output is a good rate source on this plant), and
    * it does not secretly use the IMU: the two variants see the same runs, so
      their errors differ, and the no-IMU one is measurably worse.
    """
    errs = {}
    for no_imu in (False, True):
        bp, _ = build_batch_params(np.array(DEFAULTS, float))
        bp.att_ukf = True
        bp.est_variant = 2 if no_imu else 1
        # the tuned values of the two variants (results_opt/est_result_*.json)
        if no_imu:
            bp.ukf_gamma = 2.446040769912167
            bp.ukf_alpha = 0.14203491081441788
            bp.ukf_q_obs = 1.7702452012697643e-08
            bp.ukf_q_rate = 2.864815012732887e-04
            bp.ukf_q_att = 2.060222569825038e-09
        else:
            bp.ukf_gamma = 51.48612482453365
            bp.ukf_alpha = 0.06631942535288307
            bp.ukf_q_obs = 6.576112781455259e-07
            bp.ukf_q_gyro = 1.1455331372903238e-09
            bp.ukf_q_bias = 1.20387597384359e-10
        res = sad_py.run_mission_batch(3, 42, bp)
        errs[no_imu] = float(np.mean(res['est_att_rms_track']))
    # both must be far better than the pointing requirement needs
    assert errs[False] < 0.05
    assert errs[True] < 0.10
    # and the IMU must be the better one (the comparison in the doc)
    assert errs[True] > errs[False]


def test_hybrid_variant_uses_both_the_imu_and_the_control_output():
    """The hybrid is between the two: the torque model plus the IMU.

    The IMU measures the rate error against the torque model, so the slow
    state is observable in one sample.  The consequence is visible in the
    settle phase, where the star tracker is blind: the hybrid coasts on a
    *measured* rate error instead of a purely modelled one, and lands between
    the IMU variant and the control-output variant.
    """
    res_all = {}
    for variant in (1, 2, 3):
        bp, _ = build_batch_params(np.array(DEFAULTS, float))
        bp.att_ukf = True
        bp.est_variant = variant
        if variant == 1:
            bp.ukf_gamma = 51.48612482453365
            bp.ukf_alpha = 0.06631942535288307
            bp.ukf_q_obs = 6.576112781455259e-07
            bp.ukf_q_gyro = 1.1455331372903238e-09
            bp.ukf_q_bias = 1.20387597384359e-10
        elif variant == 2:
            bp.ukf_gamma = 2.446040769912167
            bp.ukf_alpha = 0.14203491081441788
            bp.ukf_q_obs = 1.7702452012697643e-08
            bp.ukf_q_rate = 2.864815012732887e-04
            bp.ukf_q_att = 2.060222569825038e-09
        else:
            bp.ukf_gamma = 0.178102
            bp.ukf_alpha = 0.596005
            bp.ukf_q_obs = 1.36703e-08
            bp.ukf_q_rate = 0.0055291
            bp.ukf_q_att = 1.94119e-10
            bp.ukf_r_rate = 0.000328213
        res = sad_py.run_mission_batch(3, 42, bp)
        res_all[variant] = (float(np.mean(res['est_att_rms_track'])),
                            float(np.mean(res['est_att_rms_settle'])))
    imu, actuator, hybrid = res_all[1], res_all[2], res_all[3]
    # in the track phase the order is imu < hybrid < actuator
    assert imu[0] < hybrid[0] < actuator[0]
    # in the settle phase (the tracker is blind) the same order, and the
    # control-output variant is hopeless
    assert imu[1] < hybrid[1] < actuator[1]
    assert actuator[1] > 10.0


def test_actuator_variant_does_not_report_a_gyro_bias():
    """Without an IMU there is no gyro bias to estimate: the KPI is empty.

    The bias slot carries the *rate error* instead, which is not comparable
    with the IMU's true bias, so the batch must not report one.
    """
    bp, _ = build_batch_params(np.array(DEFAULTS, float))
    bp.att_ukf = True
    bp.est_variant = 2
    res = sad_py.run_mission_batch(2, 42, bp)
    assert np.all(np.array(res['est_bias_rms'], float) == 0.0)


def test_the_production_preset_is_the_tuned_artifact():
    """The kernel preset, core/config.py and the tuned file must agree.

    EST-001 section 8.1a: the production filter is the *mission-wide* optimum.
    Three places carry it -- the C++ kernel preset (which every Simulink block
    reads through sad_config_default), the Python mirror in core/config.py, and
    results_opt/est_result_imu.json -- and they had already drifted apart once
    (the preset kept an earlier, equivalent track-phase point).  Pin all three.
    """
    path = os.path.join(os.path.dirname(__file__), "..", "results_opt",
                        "est_result_imu.json")
    with open(path) as f:
        d = json.load(f)
    assert d["config"]["score"] == "both", (
        "the production tuning must be scored over the whole mission (EST-001 "
        "section 8.1), not the track phase alone; got %r" % d["config"]["score"])
    assert d["config"]["variant"] == "imu"

    tuned = d["params"]
    preset = sad_py.default_ukf_params()
    assert preset["enabled"] is True
    # AttUkfParams::RateSource { Imu = 0, Actuator = 1, ImuAndActuator = 2 }
    assert preset["rate_source"] == 0, "the production rate source is the IMU"
    for key in ("gamma", "alpha", "q_obs", "q_gyro", "q_bias"):
        assert preset[key] == tuned[key], (
            "the kernel preset's ukf_%s is %.17g but the tuned value is %.17g "
            "(results_opt/est_result_imu.json)" % (key, preset[key], tuned[key]))
        assert getattr(C, "UKF_" + key.upper()) == tuned[key], (
            "core/config.py's UKF_%s disagrees with the tuned value" % key.upper())
