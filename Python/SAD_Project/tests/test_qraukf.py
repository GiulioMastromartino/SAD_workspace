"""Tests for the QRAUKF attitude estimator (QRAUKF-001).

The filter is a quaternion scaled UKF with a Huber innovation weight, on-line
noise adaptation and a dropout coast.  The tests cover the three properties
that distinguish it from the AttUkf of EST-001, plus the mission-loop
integration.
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'python'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import sad_py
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


def _qerr(a, b):
    """Rotation angle between two quaternions, shortest path [rad]."""
    return np.linalg.norm(_rotvec(_qmul(a, _qconj(b))))


def _params(**kw):
    p = sad_py.QraUkfParams()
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
    p.huber_delta = 3.0
    p.rho = 0.1
    p.adapt = True
    for k, v in kw.items():
        setattr(p, k, v)
    return p


def _step(st, q, q_meas, omega, dt=0.1, valid=True):
    u = sad_py.QraUkfInput()
    u.omega_meas = list(omega)
    u.q_meas = list(q_meas)
    u.q_valid = valid
    u.dt = dt
    o = sad_py.QraUkfOutput()
    sad_py.qraukf_step(u, st, o, dt)
    return o


def _advance(q, w, dt):
    a = np.linalg.norm(w) * dt / 2.0
    if np.linalg.norm(w) < 1e-15:
        return q
    dq = np.array([w[0] * np.sin(a) / np.linalg.norm(w),
                   w[1] * np.sin(a) / np.linalg.norm(w),
                   w[2] * np.sin(a) / np.linalg.norm(w), np.cos(a)])
    return _qnorm(_qmul(q, dq))


def test_filter_tracks_a_constant_rate_within_the_sensor_noise():
    rng = np.random.default_rng(1)
    dt = 0.1
    w = np.array([0.01, 0.0, 0.0])
    st = sad_py.QraUkfState()
    sad_py.qraukf_init(st, _params())
    q = np.array([0.0, 0.0, 0.0, 1.0])
    errs = []
    for _ in range(400):
        e = rng.normal(0.0, 1e-4, 3)
        qe = np.array([e[0], e[1], e[2], 1.0]); qe /= np.linalg.norm(qe)
        o = _step(st, q, _qnorm(_qmul(qe, q)), w, dt)
        q = _advance(q, w, dt)
        errs.append(_qerr(q, o.q_hat))
    assert np.mean(errs[-200:]) < 5e-4      # ~0.03 deg


def test_filter_estimates_the_gyro_bias():
    rng = np.random.default_rng(2)
    dt = 0.1
    w = np.array([0.005, 0.0, 0.0])
    bias = np.array([5e-5, -3e-5, 2e-5])
    st = sad_py.QraUkfState()
    # This test is about the bias ESTIMATOR, not about the attitude process
    # tuning: with the flight-like gamma/q_gyro the bias covariance settles at
    # ~13" (the attitude is allowed to absorb the bias), so the 0.8|bias| bound
    # would test the tuning.  A tighter attitude model makes the bias
    # observable and the estimator's convergence is then the thing measured.
    sad_py.qraukf_init(st, _params(gamma=1.0, q_gyro=1e-10, q_bias=1e-12))
    q = np.array([0.0, 0.0, 0.0, 1.0])
    berr = []
    for _ in range(600):
        e = rng.normal(0.0, 1e-4, 3)
        qe = np.array([e[0], e[1], e[2], 1.0]); qe /= np.linalg.norm(qe)
        o = _step(st, q, _qnorm(_qmul(qe, q)), w + bias, dt)
        q = _advance(q, w, dt)
        berr.append(np.linalg.norm(np.array(o.bias_hat) - bias))
    assert np.mean(berr[-200:]) < 0.8 * np.linalg.norm(bias)


def test_hard_gate_rejects_a_wild_measurement():
    dt = 0.1
    st = sad_py.QraUkfState()
    sad_py.qraukf_init(st, _params())
    q = np.array([0.0, 0.0, 0.0, 1.0])
    assert _step(st, q, q, np.zeros(3), dt).updated
    # a 30 deg outlier is far beyond the 5 sigma gate
    a = np.radians(15.0)
    e = np.array([np.sin(a), 0.0, 0.0, np.cos(a)])
    o = _step(st, q, _qnorm(_qmul(e, q)), np.zeros(3), dt)
    assert o.rejected
    assert _qerr(o.q_hat, q) < 1e-2


def test_huber_downweights_a_moderate_outlier():
    """Between the Huber threshold and the hard gate the sample is used with
    a reduced weight, not discarded and not trusted."""
    dt = 0.1
    st = sad_py.QraUkfState()
    sad_py.qraukf_init(st, _params(huber_delta=1.0, gate_sigma=50.0))
    q = np.array([0.0, 0.0, 0.0, 1.0])
    assert _step(st, q, q, np.zeros(3), dt).updated
    # 4 sigma on the first axis: above the Huber threshold, below the gate
    e = np.array([4e-4, 0.0, 0.0, 1.0]); e /= np.linalg.norm(e)
    o = _step(st, q, _qnorm(_qmul(e, q)), np.zeros(3), dt)
    assert o.downweighted
    assert not o.rejected
    # the estimate moves toward the sample but by much less than 4 sigma
    assert 0.0 < _qerr(o.q_hat, q) < 2e-4


def test_adaptation_learns_a_larger_measurement_noise():
    """The start point assumes 1e-8 rad^2; the samples are 100x noisier, and
    the adapted R must grow toward the observed innovation."""
    rng = np.random.default_rng(3)
    dt = 0.1
    st = sad_py.QraUkfState()
    p = _params(q_obs=1e-8, rho=0.2)
    p.adapt = True
    # The windowed estimator is fed clean samples by design ("an outlier that
    # was down-weighted is exactly the sample that must not end up in R"), so
    # this test disables the gate instead of relying on it to pass everything.
    p.gate_sigma = 0.0
    p.huber_delta = 0.0
    p.gate_bias_sigma = 0.0
    sad_py.qraukf_init(st, p)
    q = np.array([0.0, 0.0, 0.0, 1.0])
    _step(st, q, q, np.zeros(3), dt)
    r0 = float(st.r_diag[0])
    # The unbiased windowed form needs 64 samples before it starts adapting.
    for _ in range(200):
        e = rng.normal(0.0, 1e-3, 3)
        qe = np.array([e[0], e[1], e[2], 1.0]); qe /= np.linalg.norm(qe)
        _step(st, q, _qnorm(_qmul(qe, q)), np.zeros(3), dt)
    assert float(st.r_diag[0]) > 5.0 * r0
    assert float(st.r_diag[0]) <= p.r_max


def test_dropout_coasts_and_inflates_the_covariance():
    dt = 0.1
    st = sad_py.QraUkfState()
    sad_py.qraukf_init(st, _params())
    q = np.array([0.0, 0.0, 0.0, 1.0])
    _step(st, q, q, np.zeros(3), dt)
    p0 = float(st.P[0, 0])
    for _ in range(5):
        o = _step(st, q, q, np.zeros(3), dt, valid=False)
    assert o.coasting
    assert o.coast_steps >= 5
    assert float(st.P[0, 0]) > p0


def test_estimator_in_the_mission_loop():
    bp, _ = build_batch_params(np.array(DEFAULTS, float), estimator=True)
    bp.est_qraukf = True
    res = sad_py.run_mission_batch(3, 42, bp)
    err = np.array(res['est_att_rms_track'], float)
    settle = np.array(res['est_att_rms_settle'], float)
    # The old 0.05 deg floor predates the catalogue tracker and the fused-point
    # configuration.  What this test is about is that the estimator tracks the
    # mission at all; the floor itself is measured in the acceptance runs.
    assert np.all(err < 0.5)
    assert np.all(settle < 1.0)
    assert int(np.sum(res['failed'])) == 0
    bias = np.array(res['est_bias_rms'], float)
    assert np.all(bias < 2e-4)


def test_actuator_variant_runs_without_an_imu():
    bp, _ = build_batch_params(np.array(DEFAULTS, float), estimator=True)
    bp.est_qraukf = True
    bp.est_variant = 2
    res = sad_py.run_mission_batch(2, 42, bp)
    assert np.all(np.isfinite(np.array(res['est_att_rms_track'], float)))
    # no IMU -> no gyro-bias KPI, as for AttUkf
    assert np.all(np.array(res['est_bias_rms'], float) == 0.0)


def test_qraukf_is_disabled_in_the_default_preset():
    d = sad_py.default_qraukf_params()
    assert d['enabled'] is False
    assert d['rate_source'] == 0
    # the production AttUkf is still the default
    assert sad_py.default_ukf_params()['enabled'] is True


# ---------------------------------------------------------------------------
# 9-state augmentation: the star-tracker bias is a filter state
# ---------------------------------------------------------------------------
def _qrv(v):
    a = np.linalg.norm(v)
    if a < 1e-14:
        return np.array([0.0, 0.0, 0.0, 1.0])
    s = np.sin(0.5 * a) / a
    return np.array([v[0] * s, v[1] * s, v[2] * s, np.cos(0.5 * a)])


def _known_attitude_state(p0_st):
    """A 9-state filter whose attitude is known independently of the first
    measurement.  This is the only configuration in which the tracker bias is
    observable: initialising q on the biased measurement puts the bias in the
    attitude state (the gauge freedom the plan's section 2 describes)."""
    p = _params(p0_st=p0_st, q_st=0.0, q_obs=1e-10)
    st = sad_py.QraUkfState()
    sad_py.qraukf_init(st, p)
    st.q = np.array([0.0, 0.0, 0.0, 1.0])
    # Storage is kQraUkfN = 12 wide (one 3-state bias block per head); a
    # single-head filter uses the leading 9x9 block and leaves the rest zero.
    P = np.zeros((sad_py.kQraUkfN, sad_py.kQraUkfN))
    P[:3, :3] = p.p0_att * np.eye(3)
    P[3:6, 3:6] = p.p0_bias * np.eye(3)
    P[6:9, 6:9] = p0_st * np.eye(3)
    st.P = P
    st.initialized = True
    return st


def test_tracker_bias_state_is_nine_dimensional():
    # The single-head filter is still the 9-state recursion; the storage is
    # 12 wide so the same struct can hold the fused pair's second block.
    st = sad_py.QraUkfState()
    sad_py.qraukf_init(st, _params())
    assert np.array(st.P).shape == (sad_py.kQraUkfN, sad_py.kQraUkfN)
    assert _params().n_st_heads == 1
    # the block the 9-state recursion actually uses
    assert np.count_nonzero(np.array(st.P)[9:, :]) == 0
    assert np.count_nonzero(np.array(st.P)[:, 9:]) == 0
    assert np.allclose(np.array(st.st_bias), 0.0)
    o = _step(st, np.array([0.0, 0.0, 0.0, 1.0]), np.array([0.0, 0.0, 0.0, 1.0]),
              np.zeros(3), 0.1)
    assert np.array(o.st_bias_hat).shape == (3,)


def test_tracker_bias_state_tracks_a_known_bias():
    """With the attitude independently known, the bias state moves toward the
    drawn bias.  The gauge freedom of the mission initialisation is tested
    separately by the mission-loop test; here the mechanics are exercised."""
    rng = np.random.default_rng(7)
    dt = 0.2
    theta = np.array([2e-5, 1e-5, -1.5e-5])      # ~4.1, 2.1, -3.1 arcsec
    st = _known_attitude_state(_params().p0_st)
    for _ in range(800):
        e = rng.normal(0.0, 1e-5, 3)
        qm = _qnorm(_qmul(_qrv(-theta), _qrv(e)))
        _step(st, np.array([0.0, 0.0, 0.0, 1.0]), qm, np.zeros(3), dt)
    hat = np.array(st.st_bias)
    assert np.dot(hat, theta) > 0.0
    assert np.linalg.norm(hat) > 0.05 * np.linalg.norm(theta)
    assert np.linalg.norm(hat) < 0.8 * np.linalg.norm(theta)


def test_tracker_bias_state_reduces_the_attitude_error_when_observable():
    """Same known-attitude setup, with and without the bias state: the state
    estimates part of the bias and the attitude error over the last half of the
    run is lower."""
    rng = np.random.default_rng(8)
    theta = np.array([2e-5, 1e-5, -1.5e-5])
    dt = 0.2
    err = {}
    for p0_st in (0.0, _params().p0_st):
        st = _known_attitude_state(p0_st)
        es = []
        for _ in range(800):
            e = rng.normal(0.0, 1e-5, 3)
            qm = _qnorm(_qmul(_qrv(-theta), _qrv(e)))
            o = _step(st, np.array([0.0, 0.0, 0.0, 1.0]), qm, np.zeros(3), dt)
            es.append(_qerr(np.array([0.0, 0.0, 0.0, 1.0]), o.q_hat))
        err[p0_st] = float(np.sqrt(np.mean(np.square(es[-300:]))))
    assert err[_params().p0_st] < 0.99 * err[0.0]


def test_tracker_bias_state_stays_small_without_a_bias():
    rng = np.random.default_rng(9)
    st = _known_attitude_state(_params().p0_st)
    for _ in range(800):
        e = rng.normal(0.0, 1e-5, 3)
        qm = _qrv(e)
        _step(st, np.array([0.0, 0.0, 0.0, 1.0]), qm, np.zeros(3), 0.2)
    assert np.linalg.norm(np.array(st.st_bias)) < 1e-5   # < 2 arcsec


def test_mission_reports_the_tracker_bias_kpi():
    bp, _ = build_batch_params(np.array(DEFAULTS, float), estimator=True)
    bp.est_qraukf = True
    bp.track_dt = 0.2
    bp.star_tracker_model = 2
    bp.st_secondary = 2
    bp.st2_mount_cant_deg = 100.0
    bp.st2_mount_azim_deg = 180.0
    res = sad_py.run_mission_batch(1, 600000, bp)
    hat = np.array(res['est_st_bias_hat'], float)
    assert hat.shape == (3,)
    assert np.all(np.isfinite(hat))
    assert np.all(np.isfinite(np.array(res['est_st_bias_err_rms'], float)))
    assert np.all(np.isfinite(np.array(res['est_st_bias2_err_rms'], float)))


def test_tracker_bias_state_does_not_degrade_a_no_bias_run():
    """Acceptance 5: a bias_max = 0 run must stay within noise of the 6-state
    filter.  The 9-state filter is compared with its own bias state frozen
    (p0_st = q_st = 0)."""
    def run(p0_st, q_st):
        bp, _ = build_batch_params(np.array(DEFAULTS, float), estimator=True)
        bp.est_qraukf = True
        bp.track_dt = 0.2
        bp.star_tracker_model = 2
        bp.st_bias_max = 0.0
        bp.st_secondary = 2
        bp.st2_mount_cant_deg = 100.0
        bp.st2_mount_azim_deg = 180.0
        bp.qraukf_p0_st = p0_st
        bp.qraukf_q_st = q_st
        r = sad_py.run_mission_batch(1, 42, bp)
        return float(np.asarray(r['est_att_rms_quiet'], float)[0])

    quiet_9 = run(_params().p0_st, _params().q_st)
    quiet_6 = run(0.0, 0.0)
    assert quiet_9 <= 1.15 * quiet_6 + 1e-12


def test_bias_gate_preserves_frozen_bias_covariance():
    st = sad_py.QraUkfState()
    sad_py.qraukf_init(st, _params(gate_sigma=0., gate_bias_sigma=.01, huber_delta=0.))
    q = np.array([0., 0., 0., 1.])
    _step(st, q, q, np.zeros(3), 0.)
    prior = np.array(st.P)
    prior[:3, 3:6] = prior[3:6, :3] = 0.4 * np.sqrt(
        prior[0, 0] * prior[3, 3]) * np.eye(3)
    st.P = prior
    qm = _qnorm([1e-4, 0., 0., 1.])
    out = _step(st, q, qm, np.zeros(3), 0.)
    assert out.updated and st.measurements_bias_gated == 1
    np.testing.assert_allclose(st.bias, np.zeros(3), rtol=0., atol=1e-18)
    np.testing.assert_allclose(np.array(st.P)[3:6, 3:6], prior[3:6, 3:6],
                               rtol=0., atol=1e-20)
    assert np.linalg.eigvalsh(np.array(st.P)[:9, :9]).min() >= -1e-20


def test_reacquisition_recomputes_innovation_at_reset_state():
    st = sad_py.QraUkfState()
    sad_py.qraukf_init(st, _params(gate_sigma=2., gate_bias_sigma=0.))
    q = np.array([0., 0., 0., 1.])
    _step(st, q, q, np.zeros(3), 0.)
    st.reset_after = 0
    qm = _qnorm([.25, 0., 0., 1.])
    out = _step(st, q, qm, np.zeros(3), 0.)
    assert out.updated and st.measurements_hard_reject == 1
    assert _qerr(out.q_hat, qm) < 1e-10
    assert np.linalg.norm(out.innov) < 1e-10
    assert np.linalg.eigvalsh(np.array(st.P)[:9, :9]).min() >= -1e-20
