"""Parity of the numpy port with the C++ kernel on the PER-HEAD (12-state) path.

The 9-state parity test lives in ``test_online_qraukf.py`` and drives the kernel
through the mission stream.  This one drives ``qraukf_step`` directly, which is
the only way to feed a chosen head index, and checks that

  * the numpy port follows the C++ recursion step by step (attitude AND both
    bias blocks), and
  * the 1-head path still reproduces the 9-state kernel (regression for the
    per-head refactor: ``n_st_heads = 1`` is the block the flight filter uses).

The synthetic sensor model follows ``sad_sensor_catalogue_startracker``: the
star field is rotated by -theta, so a head whose effective bias is b reports
``q_true (x) exp(-b)`` and the filter's state converges to ``+b``.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'python'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import sad_py

from SAD_Project.optimization.online_qraukf import (
    NumpyQraUkf, params_from_theta, tuned_theta, qmul, qconj, q_from_rotvec,
    q_to_rotvec)

AS = np.pi / 180.0 / 3600.0


def _cpp_params(p):
    """Mirror the numpy parameter dict onto sad_py.QraUkfParams."""
    q = sad_py.QraUkfParams()
    p = dict(p)
    p.pop('rate_source', None)
    p.pop('variant', None)
    for k, v in p.items():
        if k in ('q0', 'inertia'):
            setattr(q, k, np.asarray(v, float))
        elif hasattr(q, k) and isinstance(v, (bool, int, float)):
            setattr(q, k, v)
    q.enabled = True
    q.rate_source = sad_py.QraRateSource.Imu
    q.n_st_heads = int(p.get('n_st_heads', 1))
    return q


def _run(n_heads, n_steps=400, seed=4):
    rng = np.random.default_rng(seed)
    p = dict(params_from_theta(tuned_theta('imu'), 'imu'))
    p['n_st_heads'] = n_heads

    cpp = sad_py.QraUkfState()
    sad_py.qraukf_init(cpp, _cpp_params(p))
    cpp.reset_after = 10
    port = NumpyQraUkf(p)

    q_true = np.array([0.0, 0.0, 0.0, 1.0])
    omega = np.zeros(3)
    tau = np.zeros(3)
    biases = [np.array([5.0, -3.0, 2.0]) * AS,
              np.array([-4.0, 6.0, -7.0]) * AS]

    worst_q = 0.0
    worst_b = 0.0
    for k in range(n_steps):
        head = k % n_heads
        eps = 0.2 * AS * rng.standard_normal(3)
        q_meas = qmul(q_true, q_from_rotvec(-biases[head] + eps))
        q_meas = q_meas / np.linalg.norm(q_meas)
        dt = 0.2 if head == 0 else 0.0

        inp = sad_py.QraUkfInput()
        inp.q_meas = np.asarray(q_meas, float)
        inp.q_valid = True
        inp.omega_meas = np.asarray(omega, float)
        inp.torque_cmd = np.asarray(tau, float)
        inp.st_head = head
        inp.meas_sigma = 5.0 * AS
        inp.dt = dt
        out = sad_py.QraUkfOutput()
        sad_py.qraukf_step(inp, cpp, out, dt)

        ref = port.step(q_meas, omega, tau, True, dt,
                        meas_sigma=5.0 * AS, st_head=head)

        dq = q_to_rotvec(qmul(out.q_hat, qconj(ref['q_hat'])))
        worst_q = max(worst_q, float(np.linalg.norm(dq)))
        b_cpp = np.array(cpp.st_bias_all)[:n_heads]
        b_py = (ref['st_bias_hat'][None, :] if n_heads == 1
                else np.asarray(ref['st_bias_hat']))
        worst_b = max(worst_b, float(np.linalg.norm(b_cpp - b_py)))
    return worst_q, worst_b


def test_numpy_port_matches_cpp_one_head():
    wq, wb = _run(1)
    assert np.degrees(wq) < 1e-5, np.degrees(wq)
    assert np.degrees(wb) < 1e-5, np.degrees(wb)


def test_numpy_port_matches_cpp_two_heads():
    wq, wb = _run(2)
    assert np.degrees(wq) < 1e-5, np.degrees(wq)
    assert np.degrees(wb) < 1e-5, np.degrees(wb)

def _q_of(r):
    a = np.linalg.norm(r)
    if a < 1e-14:
        return np.array([0.0, 0.0, 0.0, 1.0])
    s = np.sin(0.5 * a) / a
    return np.array([r[0] * s, r[1] * s, r[2] * s, np.cos(0.5 * a)])


def _two_head_params(sigma, adapt=False):
    p = sad_py.QraUkfParams()
    p.enabled = True
    p.alpha = 0.05
    p.beta = 2.0
    p.kappa = 0.0
    p.gamma = 30.0
    p.q_obs = 0.0
    p.q_gyro = 1e-8
    p.q_bias = 1e-10
    p.p0_att = 1e-8
    p.p0_bias = 1e-8
    p.p0_st = (10.0 * AS) ** 2
    p.n_st_heads = 2
    p.adapt = bool(adapt)
    p.rho = 0.05
    p.gate_sigma = 0.0
    p.gate_bias_sigma = 0.0
    p.huber_delta = 0.0
    p.rate_source = sad_py.QraRateSource.Imu
    return p


def _differential_error(joint, seed, n_steps=400):
    """Run a known-bias pair; return |(b2_hat-b1_hat) - (b2-b1)| [arcsec]."""
    rng = np.random.default_rng(seed)
    sigma = 19.0 * AS
    p = _two_head_params(sigma)
    st = sad_py.QraUkfState()
    sad_py.qraukf_init(st, p)
    q_true = np.array([0.0, 0.0, 0.0, 1.0])
    b1 = np.array([6.0, -3.0, 2.0]) * AS
    b2 = -b1
    for k in range(n_steps):
        qm1 = qmul(q_true, _q_of(-b1 + rng.normal(0.0, sigma, 3)))
        qm2 = qmul(q_true, _q_of(-b2 + rng.normal(0.0, sigma, 3)))
        if joint:
            inp = sad_py.QraUkfInput()
            inp.q_meas, inp.q_valid, inp.meas_sigma, inp.st_head = qm1, True, sigma, 0
            inp.q_meas2, inp.q_valid2, inp.meas_sigma2, inp.st_head2 = qm2, True, sigma, 1
            inp.dt = 0.0
            o = sad_py.QraUkfOutput()
            sad_py.qraukf_step(inp, st, o, 0.0)
        else:
            for head, qm in ((0, qm1), (1, qm2)):
                ins = sad_py.QraUkfInput()
                ins.q_meas, ins.q_valid, ins.meas_sigma, ins.st_head = qm, True, sigma, head
                ins.dt = 0.0
                o = sad_py.QraUkfOutput()
                sad_py.qraukf_step(ins, st, o, 0.0)
    b = np.array(st.st_bias_all)
    return float(np.linalg.norm((b[1] - b[0]) - (b2 - b1)) / AS)


def test_joint_update_beats_the_sequential_approximation():
    """The joint 6-d update is the correct posterior for two frames at one
    epoch; the sequential pair double-counts the shared attitude error in the
    second innovation.  The differential estimate is the observable, so it is
    what must not get worse."""
    errs = {}
    for joint in (True, False):
        errs[joint] = float(np.mean([_differential_error(joint, sd)
                                     for sd in (5, 6, 7)]))
    assert errs[True] <= errs[False] * 1.10, errs


def test_differential_r_estimator_recovers_the_noise():
    """R = var(z1 - z2)/2 adapts to the ACTUAL frame noise, not the reported one.

    A fused pair whose sensor reports 19.9" but delivers 9" must drive R down
    to the measured differential variance: that is the gap closer of
    docs/R_ADAPT_PROPOSAL.md section 8 (no P_zz term).
    """
    rng = np.random.default_rng(3)
    sigma_true = 9.0 * AS
    sigma_report = 19.9 * AS
    p = _two_head_params(sigma_report, adapt=True)
    st = sad_py.QraUkfState()
    sad_py.qraukf_init(st, p)
    st.reset_after = 10
    q_true = np.array([0.0, 0.0, 0.0, 1.0])
    for k in range(1500):
        inp = sad_py.QraUkfInput()
        inp.q_meas = qmul(q_true, _q_of(rng.normal(0.0, sigma_true, 3)))
        inp.meas_sigma = sigma_report
        inp.q_meas2 = qmul(q_true, _q_of(rng.normal(0.0, sigma_true, 3)))
        inp.meas_sigma2 = sigma_report
        inp.q_valid = True
        inp.q_valid2 = True
        inp.st_head, inp.st_head2 = 0, 1
        inp.dt = 0.0
        o = sad_py.QraUkfOutput()
        sad_py.qraukf_step(inp, st, o, 0.0)
    r = float(np.array(st.r_diag)[0])
    sigma_hat = np.sqrt(r) / AS
    assert 0.5 * 9.0 < sigma_hat < 1.5 * 9.0, sigma_hat
    assert sigma_hat < 0.9 * 19.9, sigma_hat