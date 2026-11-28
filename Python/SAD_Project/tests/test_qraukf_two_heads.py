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