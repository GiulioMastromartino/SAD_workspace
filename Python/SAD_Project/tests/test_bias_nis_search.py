"""Synthetic tests for the NIS-vs-bias shift used by ``bias_nis_search``.

No mission is run.  The tests pin down the three things the diagnostic relies
on:

  * the sign and frame of the analytic shift: for a body-frame bias change
    ``delta``, the recorded inertial innovation changes by ``C_ib delta``
    (``z_body`` grows by ``+delta``);
  * the 3- and 6-dof NIS arithmetic, including the joint two-head frame;
  * the gauge: with no noise, the joint NIS minimum recovers the bias
    *differential* exactly but is offset by the (unobservable) common attitude
    error.

The C++ checks drive ``qraukf_step`` directly with a known predicted attitude,
so they double as a regression of the diagnostic recording fields
(``last_q_pred``, ``last_S_full``, ``last_nz``, ``last_heads``).
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'python'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import sad_py

from SAD_Project.diagnostics.bias_nis_search import (
    AS, AS_RAD, _nis_parts, coordinate_search, quat_to_dcm_np)
from SAD_Project.diagnostics.bias_nis_law import (
    nis_from_quadratic, quadratic_terms)


def _qmul(a, b):
    return np.array(sad_py.quat_mul(np.asarray(a, float), np.asarray(b, float)))


def _q_of(r):
    r = np.asarray(r, float)
    a = np.linalg.norm(r)
    if a < 1e-18:
        return np.array([0.0, 0.0, 0.0, 1.0])
    return np.r_[r * (np.sin(0.5 * a) / a), np.cos(0.5 * a)]


def _qconj(q):
    q = np.asarray(q, float)
    return np.array([-q[0], -q[1], -q[2], q[3]])


def _params(heads=1, p_att=(20.0 * AS_RAD) ** 2,
            p_st=(10.0 * AS_RAD) ** 2, sigma=20.0 * AS_RAD):
    p = sad_py.QraUkfParams()
    p.enabled = True
    p.n_st_heads = int(heads)
    p.alpha = 0.05
    p.beta = 2.0
    p.kappa = 0.0
    p.gamma = 30.0
    p.q_obs = sigma * sigma
    p.p0_att = p_att
    p.p0_bias = 1e-10
    p.p0_st = p_st
    p.q_gyro = 0.0
    p.q_bias = 0.0
    p.q_st = 0.0
    p.gate_sigma = 0.0
    p.gate_bias_sigma = 0.0
    p.huber_delta = 1e9
    p.adapt = False
    p.rate_source = sad_py.QraRateSource.Imu
    return p


def _fresh_state(heads, q_pred=None, b_prior=None,
                 p_att=(20.0 * AS_RAD) ** 2,
                 p_st=(10.0 * AS_RAD) ** 2,
                 sigma=20.0 * AS_RAD):
    """A filter initialised and then placed at a chosen prior."""
    s = sad_py.QraUkfState()
    sad_py.qraukf_init(s, _params(heads, p_att, p_st, sigma))
    u = sad_py.QraUkfInput()
    u.q_valid = True
    u.q_meas = np.array([0.0, 0.0, 0.0, 1.0])
    u.meas_sigma = sigma
    u.q_valid2 = False
    u.dt = 0.0
    y = sad_py.QraUkfOutput()
    sad_py.qraukf_step(u, s, y, 0.0)          # initialise

    if q_pred is None:
        q_pred = np.array([0.0, 0.0, 0.0, 1.0])
    if b_prior is None:
        b_prior = np.zeros((2, 3))
    s.q = np.asarray(q_pred, float)
    s.st_bias_all = np.array(b_prior, float)
    P = np.zeros((12, 12))
    P[:3, :3] = np.eye(3) * p_att
    P[3:6, 3:6] = np.eye(3) * 1e-10
    for j in range(heads):
        P[6 + 3 * j:9 + 3 * j, 6 + 3 * j:9 + 3 * j] = np.eye(3) * p_st
    s.P = P
    return s


def _step(s, q_meas1, q_meas2, sigma, heads):
    u = sad_py.QraUkfInput()
    u.q_valid = True
    u.q_meas = np.asarray(q_meas1, float)
    u.meas_sigma = sigma
    u.q_valid2 = bool(heads == 2)
    if heads == 2:
        u.q_meas2 = np.asarray(q_meas2, float)
        u.meas_sigma2 = sigma
        u.st_head2 = 1
    u.dt = 0.0
    y = sad_py.QraUkfOutput()
    sad_py.qraukf_step(u, s, y, 0.0)
    return s, y


def _frames_from_one(zb1, zb2, S6b, nz, heads):
    S6b = np.asarray(S6b, float)[None, :, :]
    Sinv = np.zeros_like(S6b)
    Sinv[0, :nz, :nz] = np.linalg.inv(S6b[0, :nz, :nz])
    return dict(
        n=1,
        nz=np.array([nz], int),
        heads=np.array([heads], int),
        zb1=np.asarray(zb1, float)[None, :],
        zb2=np.asarray(zb2, float)[None, :],
        S6b=S6b, Sinv=Sinv,
        b_prior=np.zeros((1, 2, 3)),
        b_ref=np.zeros((2, 3)),
        cref=np.zeros((1, 6)),
        joint=np.array([nz == 6]),
        single=np.array([nz == 3]),
    )


def test_body_shift_matches_cpp_single_head():
    """z_body + delta reproduces the C++ innovation at the shifted bias."""
    rng = np.random.default_rng(3)
    q_pred = _q_of([0.3, -0.2, 0.4])
    b_true = np.array([11.0, -7.0, 4.0]) * AS_RAD
    eta = np.array([2.0, -1.5, 0.5]) * AS_RAD
    q_true = _qmul(q_pred, _q_of(eta))
    q_meas = _qmul(q_true, _q_of(-b_true))
    sigma = 20.0 * AS_RAD
    rot = quat_to_dcm_np(q_pred)

    prev = None
    for off_as in (-20.0, -5.0, 0.0, 5.0, 20.0):
        b_prior = np.full((2, 3), off_as * AS_RAD)
        s = _fresh_state(1, q_pred, b_prior, sigma=sigma)
        s, _ = _step(s, q_meas, q_meas, sigma, 1)
        z_body = rot @ np.array(s.last_innov, float)
        if prev is None:
            prev = z_body
        else:
            # the shift is relative to the first prior (-20 as); compare the
            # difference against the analytic body-frame shift
            d = (off_as + 20.0) * AS_RAD
            assert np.allclose(z_body - prev, d, atol=0.03 * AS_RAD), \
                (np.round((z_body - prev) / AS_RAD, 3), d / AS_RAD)
        # the analytic NIS from the recorded S must match the kernel's raw NIS
        S_body = rot @ np.array(s.last_S) @ rot.T
        nis = float(z_body @ np.linalg.solve(S_body, z_body))
        assert abs(nis - float(s.last_nis)) < 1e-6, (nis, s.last_nis)


def test_body_shift_matches_cpp_joint_two_heads():
    """Both blocks of a joint frame shift with their own body-frame delta."""
    q_pred = _q_of([-0.5, 0.25, 0.1])
    eta = np.array([1.0, 1.0, -1.0]) * AS_RAD
    q_true = _qmul(q_pred, _q_of(eta))
    b1 = np.array([10.0, -8.0, 5.0]) * AS_RAD
    b2 = np.array([-6.0, 4.0, 9.0]) * AS_RAD
    qm1 = _qmul(q_true, _q_of(-b1))
    qm2 = _qmul(q_true, _q_of(-b2))
    sigma = 15.0 * AS_RAD
    rot = quat_to_dcm_np(q_pred)
    rot6 = np.zeros((6, 6))
    rot6[:3, :3] = rot
    rot6[3:, 3:] = rot

    base = None
    for off in (-15.0, 0.0, 15.0):
        pattern = np.array([1.0, -0.5, 0.25])
        b_prior = np.array([off * pattern, -off * pattern], float) * AS_RAD
        s = _fresh_state(2, q_pred, b_prior, sigma=sigma)
        s, _ = _step(s, qm1, qm2, sigma, 2)
        assert int(s.last_nz) == 6
        assert int(s.last_heads) == 3
        z6 = np.r_[np.array(s.last_innov, float),
                   np.array(s.last_innov2, float)]
        z6b = rot6 @ z6
        if base is None:
            base = z6b
        else:
            # delta for both heads relative to the first prior
            d = np.r_[(off + 15.0) * pattern,
                      -(off + 15.0) * pattern] * AS_RAD
            assert np.allclose(z6b - base, d, atol=0.03 * AS_RAD), \
                (np.round((z6b - base) / AS_RAD, 3), np.round(d / AS_RAD, 3))
        S_body = rot6 @ np.array(s.last_S_full) @ rot6.T
        nis = float(z6b @ np.linalg.solve(S_body, z6b))
        assert abs(nis - float(s.last_nis)) < 1e-6, (nis, s.last_nis)


def test_nis_minimiser_recovers_bias_without_attitude_error():
    """Zero noise/attitude error: the joint 6-dof minimum is the true bias."""
    b1 = np.array([5.0, -3.0, 2.0]) * AS_RAD
    b2 = np.array([-4.0, 6.0, -7.0]) * AS_RAD
    # exact innovations for b_prior = 0 and eta = 0
    z1 = -b1
    z2 = -b2
    S = np.eye(6) * (20.0 * AS_RAD) ** 2
    frames = _frames_from_one(z1, z2, S, 6, 3)
    delta, _ = coordinate_search(frames, 20.0, 5.0, [1.0, 0.2, 0.05])
    assert np.allclose(delta * AS_RAD, np.r_[b1, b2], atol=0.2 * AS_RAD)


def test_lone_head2_uses_the_stored_head1_slot():
    """A lone head-2 frame is stored in last_innov (head-1 slot), not innov2."""
    sigma = 10.0 * AS_RAD
    z = np.array([5.0, -3.0, 2.0]) * AS_RAD
    S = np.eye(3) * sigma ** 2
    frames = _frames_from_one(z, np.zeros(3), np.eye(6) * sigma ** 2, 3, 2)
    d2 = np.array([0.0, 2.0, 0.0]) * AS_RAD
    _, total, dof = _nis_parts(np.r_[np.zeros(3), d2 * AS], frames)
    expected = (z + d2) @ np.linalg.solve(S, z + d2)
    assert dof == 3
    assert abs(total - expected) < 1e-12
    # a head-1 shift must not touch a head-2-only frame
    _, total1, _ = _nis_parts(np.r_[np.array([7.0, 0, 0]) * AS, np.zeros(3)],
                              frames)
    expected1 = z @ np.linalg.solve(S, z)
    assert abs(total1 - expected1) < 1e-12


def test_quadratic_terms_reproduce_frame_nis():
    """The H/g/c0 law reproduces the frame-based NIS and has the right min."""
    z1 = np.array([4.0, -2.0, 1.0]) * AS_RAD
    z2 = np.array([-3.0, 1.0, 2.0]) * AS_RAD
    S = np.eye(6) * (12.0 * AS_RAD) ** 2
    frames = _frames_from_one(z1, z2, S, 6, 3)
    H, g, c0, dof = quadratic_terms(frames, 2)
    assert dof == 6
    d_as = np.array([3.0, -2.0, 1.0, -4.0, 2.0, 0.5])
    nis_q, _ = nis_from_quadratic(d_as, H, g, c0, np.zeros(6))
    _, total, _ = _nis_parts(d_as, frames)
    assert abs(nis_q - total) < 1e-10
    delta_ml = -np.linalg.solve(H, g)
    nis_min = c0 + g @ delta_ml
    nis_min_q, _ = nis_from_quadratic(delta_ml * AS, H, g, c0, np.zeros(6))
    assert abs(nis_min_q - nis_min) < 1e-10
    rng = np.random.default_rng(5)
    for _ in range(20):
        d = delta_ml + rng.normal(0.0, 5.0 * AS_RAD, 6)
        val, _ = nis_from_quadratic(d * AS, H, g, c0, np.zeros(6))
        assert val >= nis_min - 1e-12


def test_nis_dof_normalisation_single_and_joint():
    rng = np.random.default_rng(11)
    sigma = 20.0 * AS_RAD
    S3 = np.eye(3) * sigma ** 2
    n = 400
    z = rng.normal(0.0, sigma, size=(n, 3))
    frames = dict(
        n=n, nz=np.full(n, 3), heads=np.ones(n, int),
        zb1=z, zb2=np.zeros_like(z),
        S6b=np.tile(np.eye(6) * sigma ** 2, (n, 1, 1)),
        Sinv=np.tile(np.linalg.inv(np.eye(6) * sigma ** 2), (n, 1, 1)),
        b_prior=np.zeros((n, 2, 3)), b_ref=np.zeros((2, 3)),
        cref=np.zeros((n, 6)), joint=np.zeros(n, bool),
        single=np.ones(n, bool),
    )
    nis, total, dof = _nis_parts(np.zeros(6), frames)
    assert dof == 3 * n
    assert abs(nis - 1.0) < 0.20, nis

    n = 200
    z = rng.normal(0.0, sigma, size=(n, 6))
    frames6 = dict(
        n=n, nz=np.full(n, 6), heads=np.full(n, 3, int),
        zb1=z[:, :3], zb2=z[:, 3:],
        S6b=np.tile(np.eye(6) * sigma ** 2, (n, 1, 1)),
        Sinv=np.tile(np.linalg.inv(np.eye(6) * sigma ** 2), (n, 1, 1)),
        b_prior=np.zeros((n, 2, 3)), b_ref=np.zeros((2, 3)),
        cref=np.zeros((n, 6)), joint=np.ones(n, bool),
        single=np.zeros(n, bool),
    )
    nis, total, dof = _nis_parts(np.zeros(6), frames6)
    assert dof == 6 * n
    assert abs(nis - 1.0) < 0.20, nis


def test_joint_minimum_recovers_the_differential_not_the_common_mode():
    """A common attitude error is indistinguishable from a common bias."""
    eta = np.array([3.0, -5.0, 7.0]) * AS_RAD
    b1 = np.array([8.0, -2.0, 4.0]) * AS_RAD
    b2 = np.array([-3.0, 6.0, 1.0]) * AS_RAD
    z1 = eta - b1
    z2 = eta - b2
    S = np.eye(6) * (10.0 * AS_RAD) ** 2
    frames = _frames_from_one(z1, z2, S, 6, 3)
    delta, _ = coordinate_search(frames, 20.0, 5.0, [1.0, 0.2, 0.05])
    sel = delta.reshape(2, 3) * AS_RAD
    # differential is exact; common is offset by -eta
    assert np.allclose(sel[0] - sel[1], b1 - b2, atol=0.2 * AS_RAD)
    assert np.allclose(0.5 * (sel[0] + sel[1]), 0.5 * (b1 + b2) - eta,
                       atol=0.2 * AS_RAD)


if __name__ == '__main__':
    raise SystemExit(pytest.main([__file__, '-q']))