#!/usr/bin/env python3
"""Phase 2, increment 3: batched MLX port of the 9-state QRAUKF.

Reference: `qraukf_port.QraFilter` (NumPy, validated against the C++
`run_estimator_kernel` to 2.4e-6 deg) which mirrors
`cpp/estimation/sad_qraukf.cpp::step_impl<1>`:
19 sigma points, scaled-UKF weights, tangent-space mean, Huber weight, hard
gate, gyro-bias gate, single tracker-bias state, coast inflation, adapt=false,
IMU rate source.

The MLX filter carries a leading batch axis N.  Every per-lane decision is a
`mx.where` mask; there is no Python branch on lane data.  The whole step is
`mx.compile`d.

Linear algebra note (MLX 0.32.3): `mx.linalg.cholesky`, `mx.linalg.inv`,
`mx.linalg.solve` and `mx.linalg.eigh` are **CPU-only** on this release --
calling them with the default GPU device raises
"`This op is not yet supported on the GPU`".  A GPU-resident filter therefore
cannot use them.  This port implements

  * a batched 9x9 Cholesky (right-looking, column by column) in plain MLX
    elementwise ops, with a relative diagonal floor so a non-PSD covariance
    degrades to a near-singular factor instead of a NaN, and
  * a batched analytic 3x3 inverse (adjugate, trace-normalised so the
    determinant floor is scale-free).

Both run on the GPU, both are used for the fp64 CPU and fp32 GPU runs, so the
two precisions exercise the same code path.  On CPU the Cholesky is checked
against `mx.linalg.cholesky` / `np.linalg.cholesky` (`chol_check` in the JSON).

Usage:
  env/bin/python feasibility/mlx_hybrid/phase2_mlx.py [--mode all|stream|fp64|fp32|perf]
"""
import argparse
import json
import os
import platform
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", "Python"))
sys.path.insert(0, os.path.join(HERE, "..", "..", "Python", "SAD_Project", "python"))

import mlx.core as mx  # noqa: E402
import mlx  # noqa: E402

N = 9                       # tangent-state dimension
NSP = 2 * N + 1             # sigma points

DATA = os.path.join(HERE, "data")
STREAM_CACHE = os.path.join(DATA, "qraukf_stream600.npz")

# ---------------------------------------------------------------------------
# MLX helpers.  All take arbitrary leading batch axes.
# ---------------------------------------------------------------------------


def qmul(a, b):
    a0, a1, a2, a3 = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    b0, b1, b2, b3 = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return mx.stack([a3 * b0 + a0 * b3 + a1 * b2 - a2 * b1,
                     a3 * b1 - a0 * b2 + a1 * b3 + a2 * b0,
                     a3 * b2 + a0 * b1 - a1 * b0 + a2 * b3,
                     a3 * b3 - a0 * b0 - a1 * b1 - a2 * b2], axis=-1)


def qconj(q):
    return mx.stack([-q[..., 0], -q[..., 1], -q[..., 2], q[..., 3]], axis=-1)


def qnorm(q):
    n = mx.sqrt((q * q).sum(axis=-1, keepdims=True))
    ok = n > 1e-15
    n = mx.where(ok, n, 1.0)
    out = q / n
    ident = mx.array([0.0, 0.0, 0.0, 1.0], dtype=q.dtype)
    return mx.where(ok, out, ident)


def q_from_rotvec(r):
    a2 = (r * r).sum(axis=-1, keepdims=True)
    small = a2 < 2.5e-3
    s_small = 0.5 - a2 / 48.0 + a2 * a2 / 3840.0
    c_small = 1.0 - a2 / 8.0 + a2 * a2 / 384.0
    a = mx.sqrt(mx.maximum(a2, 1e-30))
    s_big = mx.sin(0.5 * a) / a
    c_big = mx.cos(0.5 * a)
    s = mx.where(small, s_small, s_big)
    c = mx.where(small, c_small, c_big)
    return mx.concatenate([r * s, c], axis=-1)


def q_to_rotvec(q):
    v = q[..., :3]
    n2 = (v * v).sum(axis=-1, keepdims=True)
    w = q[..., 3:4]
    flip = w < 0.0
    v = mx.where(flip, -v, v)
    w = mx.where(flip, -w, w)
    small = n2 < 1e-4
    v_small = v * (2.0 + (2.0 / 3.0) * n2 + 0.4 * n2 * n2)
    n = mx.sqrt(mx.maximum(n2, 1e-30))
    ang = 2.0 * mx.arctan2(n, w)
    v_big = v * (ang / n)
    out = mx.where(small, v_small, v_big)
    return mx.where(n2 < 1e-28, 0.0, out)


def _geq(j):
    return mx.array(np.arange(N) >= j)


def _eq(j):
    return mx.array(np.arange(N) == j)


GE = [_geq(j) for j in range(N)]
EQ = [_eq(j) for j in range(N)]


def chol9(P, floor_rel=1e-12, eps=1e-30):
    """Batched lower Cholesky factor of a symmetric (...,9,9) matrix.

    Right-looking column recursion L[:,j] = (A[:,j] - sum_{k<j} L[:,k]
    L[j,k]) / L[j,j].  The diagonal is floored at `floor_rel * trace`, so a
    covariance that has lost positive-definiteness to rounding (or an
    all-zero covariance on a not-yet-initialised lane) gives a finite,
    near-singular factor rather than sqrt(negative) = NaN.
    """
    tr = P[..., 0, 0] + P[..., 1, 1] + P[..., 2, 2] + P[..., 3, 3] + \
        P[..., 4, 4] + P[..., 5, 5] + P[..., 6, 6] + P[..., 7, 7] + P[..., 8, 8]
    fl = mx.maximum(tr * floor_rel, eps)
    cols = []
    for j in range(N):
        s = P[..., :, j]
        for k in range(j):
            s = s - cols[k] * cols[k][..., j][..., None]
        d = mx.maximum(s[..., j], fl)
        ljj = mx.sqrt(d)
        col = s / ljj[..., None]
        col = mx.where(GE[j], col, 0.0)
        col = mx.where(EQ[j], ljj[..., None], col)
        cols.append(col)
    return mx.stack(cols, axis=-1)


def inv3(A, eps=1e-30):
    """Batched analytic inverse of a (...,3,3) matrix.

    Normalised by the mean diagonal so the determinant floor is scale-free
    (the measurement covariance is O(1e-11) here, where an absolute floor
    would misfire).  A singular matrix returns zero, not NaN.
    """
    t = (A[..., 0, 0] + A[..., 1, 1] + A[..., 2, 2]) / 3.0
    t = mx.maximum(t, eps)
    B = A / t[..., None, None]
    a, b, c = B[..., 0, 0], B[..., 0, 1], B[..., 0, 2]
    d, e, f = B[..., 1, 0], B[..., 1, 1], B[..., 1, 2]
    g, h, i = B[..., 2, 0], B[..., 2, 1], B[..., 2, 2]
    a00 = e * i - f * h
    a01 = c * h - b * i
    a02 = b * f - c * e
    a10 = f * g - d * i
    a11 = a * i - c * g
    a12 = c * d - a * f
    a20 = d * h - e * g
    a21 = b * g - a * h
    a22 = a * e - b * d
    det = a * a00 + b * a10 + c * a20
    det = mx.where(mx.abs(det) < eps, eps, det)
    invB = mx.stack([mx.stack([a00, a01, a02], axis=-1),
                     mx.stack([a10, a11, a12], axis=-1),
                     mx.stack([a20, a21, a22], axis=-1)], axis=-2) / det[..., None, None]
    return invB / t[..., None, None]


def sym(P):
    return 0.5 * (P + mx.swapaxes(P, -1, -2))


# ---------------------------------------------------------------------------
# The batched filter
# ---------------------------------------------------------------------------


class QraBatch:
    """Batched 9-state QRAUKF, single head, IMU rate, adapt=false.

    State (leading axis N): q (N,4) wxyz, b (N,3) gyro bias, bst (N,3) tracker
    bias, P (N,9,9), init (N,), r_diag (N,3), coast (N,), streak (N,).
    """

    def __init__(self, bp, dtype, device, use_sigma=True, compile_step=True,
                 sanitize=False, recenter=False, recenter_cov=False):
        mx.set_default_device(device)
        self.dtype = dtype
        self.npd = np.float64 if dtype == mx.float64 else np.float32
        self.device = device
        self.use_sigma = bool(use_sigma)
        self.sanitize = bool(sanitize)
        self.recenter = bool(recenter)
        self.recenter_cov = bool(recenter_cov)
        if self.recenter_cov:
            self.recenter = True

        p = bp
        self.alpha = float(p.qraukf_alpha)
        self.beta = float(p.qraukf_beta)
        self.kappa = float(p.qraukf_kappa)
        self.gamma = float(p.qraukf_gamma)
        self.q_obs = float(p.qraukf_q_obs)
        self.q_gyro = float(p.qraukf_q_gyro)
        self.q_bias = float(p.qraukf_q_bias)
        self.q_st = float(p.qraukf_q_st)
        self.p0_att = float(p.qraukf_p0_att)
        self.p0_bias = float(p.qraukf_p0_bias)
        self.p0_st = float(p.qraukf_p0_st)
        self.gate_sigma = float(p.qraukf_gate_sigma)
        self.gate_bias = float(p.qraukf_gate_bias_sigma)
        self.huber = float(p.qraukf_huber_delta)
        # Constants of the C++ default (QraUkfParams); the NumPy port uses the
        # same values as literals.
        self.coast_inflate = float(getattr(p, "qraukf_coast_inflate", 1.05))
        self.coast_cap = int(getattr(p, "qraukf_coast_cap", 50))
        self.reset_after = int(getattr(p, "qraukf_reset_after", 10))
        self.reset_c_after = int(getattr(p, "qraukf_reset_consistent_after", 3))
        self.reset_c_tol = float(getattr(p, "qraukf_reset_consistent_tol", 0.25))

        lam = self.alpha * self.alpha * (N + self.kappa) - N
        c = N + lam
        assert c > 1e-12
        self.c = c
        wM = np.full(NSP, 1.0 / (2.0 * c))
        wC = wM.copy()
        wM[0] = lam / c
        wC[0] = wM[0] + (1.0 - self.alpha * self.alpha + self.beta)
        A = lambda v: mx.array(np.asarray(v, dtype=self.npd), dtype=self.dtype)
        self.wM = A(wM)
        self.wC = A(wC)
        self.sqrtc = mx.sqrt(A(c))
        self.gate2 = A(self.gate_sigma * self.gate_sigma)
        self.gate_bias2 = A(self.gate_bias * self.gate_bias)
        self.huber2 = A(self.huber * self.huber)

        P0 = np.zeros((N, N), self.npd)
        P0[0:3, 0:3] = self.p0_att * np.eye(3)
        P0[3:6, 3:6] = self.p0_bias * np.eye(3)
        P0[6:9, 6:9] = self.p0_st * np.eye(3)
        self.P0 = A(P0)
        self.eye3 = A(np.eye(3))
        self.eye9 = A(np.eye(N))
        infl = np.ones((N, N), self.npd)
        infl[0:3, 0:3] *= self.coast_inflate
        infl[3:6, 3:6] *= self.coast_inflate
        self.infl_block = A(infl)
        self.cap = mx.array(self.coast_cap, dtype=mx.int32)
        self.zero_i = mx.array(0, dtype=mx.int32)
        self.one_i = mx.array(1, dtype=mx.int32)

        # rate-dependent measurement noise (use_sigma=False path)
        self.rate_edges = (0.008726646259971648, 0.026179938779914945)
        self.rate_sig = (2.8e-6, 8.1e-6, 2.9e-5)
        self.rate_floor = 3.5e-6

        raw = self._step_raw

        def fwd(q, b, bst, P, init, r_diag, coast, streak, consistent, prev_reject,
                q_meas, q_valid, omega, sigma, dt):
            return raw(q, b, bst, P, init, r_diag, coast, streak, consistent,
                       prev_reject, q_meas, q_valid, omega, sigma, dt)

        self._step = mx.compile(fwd) if compile_step else fwd

    # -- sigma points ------------------------------------------------------
    def _sigma(self, q, b, bst, P):
        L = chol9(sym(P))
        x0 = mx.concatenate([mx.zeros_like(b), b, bst], axis=-1)      # (N,9)
        T = mx.swapaxes(L, -1, -2) * self.sqrtc                       # (N,9,9) cols
        xs = mx.concatenate([x0[:, None, :],
                             x0[:, None, :] + T,
                             x0[:, None, :] - T], axis=1)             # (N,19,9)
        qs = qnorm(qmul(q[:, None, :], q_from_rotvec(xs[..., :3])))
        return xs, qs

    # -- one step ----------------------------------------------------------
    def _step_raw(self, q, b, bst, P, init, r_diag, coast, streak,
                  consistent, prev_reject,
                  q_meas, q_valid, omega, sigma, dt, rate=None):
        n = q.shape[0]
        qm_b = q_meas.reshape(-1, 1, 4)          # (1,1,4) or (N,1,4)
        om_b = omega.reshape(-1, 1, 3)
        dt_b = dt.reshape(-1, 1, 1)
        dt_c = dt.reshape(-1, 1)

        # ---- measurement-noise base (Terma T1 order: sigma, rate, q_obs) --
        sig2 = sigma * sigma
        r_base = mx.where(sigma > 0.0, sig2, self.q_obs)
        if not self.use_sigma:
            rr = rate if rate is not None else mx.zeros_like(sigma)
            s = mx.where(rr <= self.rate_edges[0], self.rate_sig[0],
                         mx.where(rr <= self.rate_edges[1], self.rate_sig[1],
                                  self.rate_sig[2]))
            s = mx.maximum(s, self.rate_floor)
            r_base = mx.where(sigma > 0.0, sig2,
                              mx.where(rr > 0.0, s * s, self.q_obs))
        r_base_c = r_base.reshape(-1, 1)

        # ---- first valid measurement: initialise ---------------------------
        first = (~init) & q_valid
        q_init = qnorm(q_meas.reshape(-1, 4))
        q1 = mx.where(first[:, None], q_init, q)
        b1 = mx.where(first[:, None], 0.0, b)
        bst1 = mx.where(first[:, None], 0.0, bst)
        P1 = mx.where(first[:, None, None], self.P0, P)
        init1 = init | first
        rd1 = mx.where(first[:, None], r_base_c, r_diag)
        coast1 = mx.where(first, self.zero_i, coast)
        streak1 = mx.where(first, self.zero_i, streak)

        # ---- measurement update (lanes already initialised, valid sample) --
        upd_path = init & q_valid
        xs, qs = self._sigma(q1, b1, bst1, P1)
        qm = qmul(qm_b, qconj(q_from_rotvec(-xs[..., 6:9])))
        z = q_to_rotvec(qmul(qm, qconj(qs)))                      # (N,19,3)
        wM = self.wM[None, :, None]
        wC = self.wC[None, :, None]
        if self.recenter:
            z0 = z[:, 0, :]
            zbar = z0 + (wM * (z - z0[:, None, :])).sum(axis=1)  # (N,3)
        else:
            zbar = (z * wM).sum(axis=1)                           # (N,3)
        x0 = mx.concatenate([mx.zeros_like(b1), b1, bst1], axis=-1)
        if self.recenter_cov:
            # exact centered-covariance identity, means already re-centered
            dz0 = z - z0[:, None, :]
            dzb = zbar - z0
            S0 = mx.matmul(mx.swapaxes(dz0 * wC, 1, 2), dz0) - \
                dzb[:, :, None] * dzb[:, None, :]
            Pxz = mx.matmul(mx.swapaxes((xs - x0[:, None, :]) * wC, 1, 2), dz0)
        else:
            dz = z - zbar[:, None, :]
            S0 = mx.matmul(mx.swapaxes(dz * wC, 1, 2), dz)        # (N,3,3)
            Pxz = mx.matmul(mx.swapaxes((xs - x0[:, None, :]) * wC, 1, 2), dz)
        R0 = rd1[..., :, None] * self.eye3
        S = S0 + R0
        nis = (zbar * mx.matmul(inv3(S), zbar[..., None])[..., 0]).sum(axis=-1)

        if self.gate_sigma > 0.0:
            hard = nis > self.gate2
        else:
            hard = mx.zeros_like(nis) > 0.0
        streak_new = mx.where(upd_path, mx.where(hard, streak1 + self.one_i,
                                                 self.zero_i), streak1)
        # C++ reset_consistent_*: consecutive hard rejects whose innovations
        # agree mean the prediction, not the sensor, is wrong.
        mag = mx.sqrt((zbar * zbar).sum(axis=-1))
        pmag = mx.sqrt((prev_reject * prev_reject).sum(axis=-1))
        dprev = mx.sqrt(((zbar - prev_reject) ** 2).sum(axis=-1))
        agree_tol = self.reset_c_tol * mx.maximum(mag, pmag)
        agrees = (streak_new > 1) & (dprev < agree_tol)
        consistent_new = mx.where(upd_path & hard,
                                  mx.where(agrees, consistent + self.one_i,
                                           self.zero_i), self.zero_i)
        reset_fixed = upd_path & hard & (streak_new > self.reset_after)
        reset_cons = (upd_path & hard & (self.reset_c_after > 0) &
                      (consistent_new >= self.reset_c_after))
        reset = reset_fixed | reset_cons
        prev_new = mx.where((upd_path & hard)[:, None], zbar, mx.zeros_like(zbar))

        # ---- Huber weight, Kalman update -----------------------------------
        w = mx.ones_like(nis)
        if self.huber > 0.0:
            w_h = mx.clip(self.huber / mx.sqrt(mx.maximum(nis, 1e-30)),
                          1e-6, 1.0)
            w = mx.where(nis > self.huber2, w_h, w)
        Seff = S0 + R0 / (w * w)[:, None, None]
        K = mx.matmul(Pxz, inv3(Seff))                            # (N,9,3)
        dx = -mx.matmul(K, zbar[..., None])[..., 0]               # (N,9)
        if self.gate_bias > 0.0:
            bias_gated = nis > self.gate_bias2
        else:
            bias_gated = mx.zeros_like(nis) > 0.0
        dx_bias = mx.where(bias_gated[:, None], 0.0, dx[..., 3:6])
        q_upd = qnorm(qmul(q1, q_from_rotvec(dx[..., :3])))
        b_upd = b1 + dx_bias
        bst_upd = bst1 + dx[..., 6:9]
        P_upd = sym(P1 - mx.matmul(mx.matmul(K, Seff), mx.swapaxes(K, 1, 2)))

        upd = upd_path & (~hard)
        q2 = mx.where(upd[:, None], q_upd, q1)
        b2 = mx.where(upd[:, None], b_upd, b1)
        bst2 = mx.where(upd[:, None], bst_upd, bst1)
        P2 = mx.where(upd[:, None, None], P_upd, P1)
        rd2 = rd1
        # hard-gate reset (streak > reset_after): back to the raw measurement
        q2 = mx.where(reset[:, None], q_init, q2)
        b2 = mx.where(reset[:, None], 0.0, b2)
        bst2 = mx.where(reset[:, None], 0.0, bst2)
        P2 = mx.where(reset[:, None, None], self.P0, P2)
        rd2 = mx.where(reset[:, None], r_base_c, rd1)
        streak2 = mx.where(reset, self.zero_i, streak_new)
        consistent2 = mx.where(reset, self.zero_i, consistent_new)
        prev2 = mx.where(reset[:, None], mx.zeros_like(prev_reject), prev_new)

        # ---- dropout coast inflation (Python-port order: before predict) ----
        invalid = init1 & (~q_valid)
        infl = invalid & (coast1 < self.cap)
        coast2 = mx.where(q_valid, self.zero_i,
                          mx.where(invalid, mx.minimum(coast1 + self.one_i, self.cap),
                                   coast1))
        P2 = mx.where(infl[:, None, None], P2 * self.infl_block, P2)
        if self.sanitize:
            bad = (~mx.isfinite(P2)) | (~mx.isfinite(q2))
            P2 = mx.where(bad[:, None, None], sym(self.P0 * 1.0), P2)
            q2 = mx.where(bad[:, None], q_init, q2)

        # ---- predict -------------------------------------------------------
        xs2, qs2 = self._sigma(q2, b2, bst2, P2)
        wv = om_b - xs2[..., 3:6]
        qpred = qnorm(qmul(qs2, q_from_rotvec(wv * dt_b)))
        qref = qpred[:, 0, :]
        datt = q_to_rotvec(qmul(qconj(qref)[:, None, :], qpred))
        dd = mx.concatenate([datt, xs2[..., 3:6], xs2[..., 6:9]], axis=-1)
        if self.recenter:
            dd0 = dd[:, 0, :]
            dmean = dd0 + (wM * (dd - dd0[:, None, :])).sum(axis=1)
        else:
            dmean = (dd * wM).sum(axis=1)
        if self.recenter_cov:
            dd0c = dd - dd0[:, None, :]
            dmc = dmean - dd0
            Pbar = mx.matmul(mx.swapaxes(dd0c * wC, 1, 2), dd0c) - \
                dmc[:, :, None] * dmc[:, None, :]
        else:
            ddm = dd - dmean[:, None, :]
            Pbar = mx.matmul(mx.swapaxes(ddm * wC, 1, 2), ddm)
        var_att = (self.gamma * self.q_gyro) * dt_c
        var_slow = (self.gamma * self.q_bias) * dt_c
        var_st = self.q_st * dt_c
        var9 = mx.concatenate([mx.broadcast_to(var_att, (n, 3)),
                               mx.broadcast_to(var_slow, (n, 3)),
                               mx.broadcast_to(var_st, (n, 3))], axis=-1)
        Pbar = Pbar + var9[..., :, None] * self.eye9
        q3 = qnorm(qmul(qpred[:, 0, :], q_from_rotvec(dmean[..., :3])))
        b3 = dmean[..., 3:6]
        bst3 = dmean[..., 6:9]
        P3 = sym(Pbar)
        mi = init1
        q_out = mx.where(mi[:, None], q3, q2)
        b_out = mx.where(mi[:, None], b3, b2)
        bst_out = mx.where(mi[:, None], bst3, bst2)
        P_out = mx.where(mi[:, None, None], P3, P2)

        kn = mx.sqrt((K * K).sum(axis=(1, 2)))
        trP = P2[:, 0, 0] + P2[:, 1, 1] + P2[:, 2, 2] + P2[:, 3, 3] + P2[:, 4, 4] + \
              P2[:, 5, 5] + P2[:, 6, 6] + P2[:, 7, 7] + P2[:, 8, 8]
        trS0 = S0[:, 0, 0] + S0[:, 1, 1] + S0[:, 2, 2]
        diag = (nis, first, upd, hard, reset, bias_gated, infl, invalid, coast2,
                w, kn, trP, trS0)
        return (q_out, b_out, bst_out, P_out, init1, rd2, coast2, streak2,
                consistent2, prev2), diag

    # -- runner ------------------------------------------------------------
    def init_state(self, n):
        z3 = mx.zeros((n, 3), dtype=self.dtype)
        return (mx.broadcast_to(mx.array([0.0, 0.0, 0.0, 1.0], dtype=self.dtype),
                                (n, 4)),
                z3, mx.zeros_like(z3), mx.zeros((n, N, N), dtype=self.dtype),
                mx.zeros((n,), dtype=mx.bool_), mx.zeros((n, 3), dtype=self.dtype),
                mx.zeros((n,), dtype=mx.int32), mx.zeros((n,), dtype=mx.int32),
                mx.zeros((n,), dtype=mx.int32), mx.zeros((n, 3), dtype=self.dtype))


def _np(x):
    return np.asarray(x)


def run_batch(filt, stream, n_lanes=1, steps=None, n_steps_np=None,
              ref_qhat=None, record_q=False, progress=None):
    """Drive the filter over `steps` samples, `n_lanes` replicated lanes.

    `ref_qhat` (T,4) is the NumPy-reference q_hat; when given the per-step
    dtheta error is accumulated on the fly so the (T,N,4) estimate never has
    to be materialised at large N.
    """
    T = len(stream["t"]) if steps is None else int(steps)
    q_meas_np = np.ascontiguousarray(stream["q_meas"][:T])
    qv_np = np.ascontiguousarray(stream["st_valid"][:T].astype(bool))
    om_np = np.ascontiguousarray(stream["omega"][:T])
    sg_np = np.ascontiguousarray(stream["sigma"][:T])
    dt_np = np.ascontiguousarray(stream["dt_arr"][:T])

    qm_mx = mx.array(q_meas_np, dtype=filt.dtype)
    qv_mx = mx.array(qv_np)
    om_mx = mx.array(om_np, dtype=filt.dtype)
    sg_mx = mx.array(sg_np, dtype=filt.dtype)
    dt_mx = mx.array(dt_np, dtype=filt.dtype)
    mx.eval(qm_mx, qv_mx, om_mx, sg_mx, dt_mx)

    state = filt.init_state(n_lanes)
    mx.eval(*state)

    if record_q:
        q_hist = np.zeros((T, n_lanes, 4), dtype=np.float32 if
                          filt.dtype == mx.float32 else np.float64)
    step_max = np.zeros(T)
    lane_max = np.zeros(n_lanes)
    ss = 0.0
    cnt = 0
    first_step = -1
    counts = dict(init=0, upd=0, hard=0, reset=0, bias_gate=0, coast=0)
    nonfinite = 0
    t0 = time.perf_counter()
    for k in range(T):
        state, diag = filt._step(*state, qm_mx[k], qv_mx[k], om_mx[k], sg_mx[k],
                                 dt_mx[k])
        mx.eval(*state, *diag)
        q_np = _np(state[0])
        if not np.all(np.isfinite(q_np)):
            nonfinite += 1
        if record_q:
            q_hist[k] = q_np
        if ref_qhat is not None:
            d = 2.0 * np.arccos(np.clip(np.abs(q_np @ ref_qhat[k]), -1.0, 1.0))
            step_max[k] = d.max()
            lane_max = np.maximum(lane_max, d)
            ss += float((d * d).sum())
            cnt += d.size
        f, u, h, r, bg, inf, inv, cst = (diag[1], diag[2], diag[3], diag[4],
                                         diag[5], diag[6], diag[7], diag[8])
        counts["init"] += int(np.asarray(f).sum())
        counts["upd"] += int(np.asarray(u).sum())
        counts["hard"] += int(np.asarray(h).sum())
        counts["reset"] += int(np.asarray(r).sum())
        counts["bias_gate"] += int(np.asarray(bg).sum())
        counts["coast"] += int(np.asarray(inv).sum())
        if first_step < 0 and np.asarray(state[4]).any():
            first_step = k
        if progress and (k + 1) % progress == 0:
            print(f"    {k + 1}/{T} steps  {time.perf_counter() - t0:.1f} s",
                  flush=True)
    wall = time.perf_counter() - t0
    out = dict(n_lanes=int(n_lanes), steps=int(T), wall_s=wall,
               ms_per_step=1e3 * wall / T, steps_per_s=T / wall,
               lane_steps_per_s=T * n_lanes / wall,
               nonfinite_steps=int(nonfinite), counts=counts,
               first_init_step=int(first_step),
               final_q=_np(state[0]).astype(float).tolist())
    if record_q:
        out["q_hist_dtype"] = "float32" if q_hist.dtype == np.float32 else "float64"
    if ref_qhat is not None:
        d = step_max
        valid_from = int(np.flatnonzero(qv_np)[0]) if qv_np.any() else 0
        dv = d[valid_from:]
        nv = max(len(dv), 1)
        q10 = max(1, len(dv) // 5)
        out.update(
            max_dtheta_deg=float(d.max()),
            rms_dtheta_deg=float(np.sqrt(ss / max(cnt, 1))),
            max_dtheta_valid_deg=float(dv.max()),
            rms_valid_deg=float(np.sqrt((dv * dv).mean())) if len(dv) else 0.0,
            max_lane_deg=float(lane_max.max()),
            lane_spread_deg=float(lane_max.max() - lane_max.min()),
            step_of_max=int(np.argmax(d)),
            first_window_max_deg=float(dv[:q10].max()),
            last_window_max_deg=float(dv[-q10:].max()),
        )
        out["step_max_deg"] = d.astype(np.float32).tolist()
        out["lane_max_deg"] = lane_max.astype(np.float32).tolist()
    return out, (q_hist if record_q else None), state


# ---------------------------------------------------------------------------
# Stream + NumPy reference
# ---------------------------------------------------------------------------


def load_stream(t_end=600.0, refresh=False):
    from target_config import target_bp
    bp = target_bp()
    if os.path.exists(STREAM_CACHE) and not refresh:
        z = np.load(STREAM_CACHE)
        if "t_end" in z and float(z["t_end"]) >= t_end:
            stream = {k: z[k] for k in z.files if k != "t_end"}
            stream["t_end"] = float(z["t_end"])
            return stream, bp
    from phase2_qraukf import get_stream
    s = get_stream(t_end)
    s["dt_arr"] = np.full(len(s["t"]), float(s["dt"]))
    s["t_end"] = float(t_end)
    os.makedirs(DATA, exist_ok=True)
    np.savez_compressed(STREAM_CACHE, **s)
    return s, bp


def numpy_reference(stream, bp):
    from phase2_qraukf import filter_port
    t0 = time.perf_counter()
    res = filter_port(stream, bp)
    wall = time.perf_counter() - t0
    n = len(stream["t"])
    return res, dict(steps=int(n), wall_s=wall, ms_per_step=1e3 * wall / n,
                     steps_per_s=n / wall)


def dtheta_deg(a, b):
    return 2.0 * np.degrees(np.arccos(np.clip(np.abs(np.sum(a * b, axis=-1)),
                                              -1.0, 1.0)))


def dtheta_rel_deg(a, b):
    """Sign-invariant angle between quaternions in fp64, via atan2.

    q_rel = a (x) conj(b); angle = 2 atan2(|vec(q_rel)|, |w(q_rel)|).
    Inputs are cast up to float64 *before* the arithmetic, so fp32-cast
    quaternions are measured at fp64 resolution.  Valid to ~1e-9 deg.
    """
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    ax, ay, az, aw = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    bx, by, bz, bw = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    # qmul(a, conj(b))
    x = -aw * bx + ax * bw - ay * bz + az * by
    y = -aw * by + ax * bz + ay * bw - az * bx
    z = -aw * bz - ax * by + ay * bx + az * bw
    w = aw * bw + ax * bx + ay * by + az * bz
    vn = np.sqrt(x * x + y * y + z * z)
    return 2.0 * np.degrees(np.arctan2(vn, np.abs(w)))


def chol_check(dtype, device, n=2000, seed=0):
    """Custom batched Cholesky vs mx.linalg.cholesky / numpy (CPU only)."""
    mx.set_default_device(device)
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(n, 9, 9)).astype(np.float64)
    P = np.einsum("nia,nja->nij", A, A) + 1e-3 * np.eye(9)
    Pm = mx.array(P, dtype=dtype)
    L = _np(chol9(Pm))
    if dtype == mx.float64:
        Lref = np.linalg.cholesky(P)
        d = np.abs(L - Lref).max()
        # reconstruction
        rec = np.abs(np.einsum("nij,nkj->nik", L, L) - P).max()
        return dict(method="numpy.linalg.cholesky", n=n, max_abs_L_diff=float(d),
                    max_abs_recon=float(rec))
    Lm = _np(mx.linalg.cholesky(Pm))  # CPU stream required: run at fp32 on cpu
    rec = np.abs(np.einsum("nij,nkj->nik", L, L) - P).max()
    return dict(method="mx.linalg.cholesky (fp32 CPU)", n=n,
                max_abs_L_diff=float(np.abs(L - Lm).max()),
                max_abs_recon=float(rec))


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="all",
                    choices=["all", "stream", "fp64", "fp32", "perf"])
    ap.add_argument("--lanes", default="64,1024")
    ap.add_argument("--perf-lanes", default="64,1024,10000")
    ap.add_argument("--perf-steps", type=int, default=600)
    ap.add_argument("--steps", type=int, default=0,
                    help="limit stream steps (0 = full 600 s)")
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--progress", type=int, default=0)
    ap.add_argument("--eager", action="store_true", help="skip mx.compile (slow compile with the custom Cholesky)")
    ap.add_argument("--chol-n", type=int, default=2000)
    args = ap.parse_args()

    laps = [int(v) for v in args.lanes.split(",") if v]
    peri = [int(v) for v in args.perf_lanes.split(",") if v]

    out_path = os.path.join(HERE, "phase2_mlx.json")
    report = {}
    if os.path.exists(out_path):
        try:
            report = json.load(open(out_path))
        except Exception:
            report = {}
    mvd = __import__("importlib.metadata", fromlist=["version"])
    report.setdefault("environment", {})
    report["environment"].update(
        mlx_version=mvd.version("mlx"), mlx_file=mx.__file__,
        numpy_version=np.__version__, python=platform.python_version(),
        machine=platform.machine(), device_info=mx.metal.device_info()
        if mx.metal.is_available() else "no-metal",
        platform=platform.platform())

    stream, bp = load_stream(600.0, refresh=args.refresh)
    T = len(stream["t"]) if args.steps <= 0 else min(int(args.steps), len(stream["t"]))
    report["stream"] = dict(t_end=float(stream["t_end"]), steps=int(T),
                            valid_steps=int(stream["st_valid"][:T].sum()),
                            first_valid=int(np.flatnonzero(stream["st_valid"])[0]),
                            dt=float(stream["dt"]), seed=7100,
                            kernel="run_estimator_kernel / EstimatorKernelOptions",
                            qraukf_adapt=False, n_st_heads=1)

    # ---- NumPy fp64 reference -------------------------------------------
    if args.mode in ("all", "stream", "fp64", "fp32", "perf"):
        ref_path = os.path.join(DATA, "qraukf_numpy_ref.npz")
        if os.path.exists(ref_path) and not args.refresh:
            z = np.load(ref_path)
            if len(z["q_hat"]) >= T:
                ref_qhat = z["q_hat"][:T]
                ref_meta = json.loads(str(z["meta"]))
            else:
                ref_qhat, ref_meta = None, None
        else:
            ref_qhat, ref_meta = None, None
        if ref_qhat is None:
            print("[numpy] running QraFilter reference ...", flush=True)
            res, meta = numpy_reference(stream, bp)
            ref_qhat = res["q_hat"][:T]
            ref_meta = meta
            os.makedirs(DATA, exist_ok=True)
            np.savez_compressed(ref_path, q_hat=ref_qhat,
                                nis=res["nis"], meta=json.dumps(meta))
        qcpp = stream["q_hat"][:T]
        valid = np.arange(T) >= int(np.flatnonzero(stream["st_valid"])[0])
        d_np = dtheta_deg(ref_qhat[valid], qcpp[valid])
        report["numpy_reference"] = dict(
            ref_meta, steps=int(T),
            max_dtheta_vs_cpp_deg=float(d_np.max()),
            rms_dtheta_vs_cpp_deg=float(np.sqrt((d_np ** 2).mean())))
        print(f"[numpy] vs C++ max {d_np.max():.3e} deg  "
              f"{ref_meta['ms_per_step']:.2f} ms/step", flush=True)

    report["chol_check"] = chol_check(mx.float64, mx.cpu, n=args.chol_n)
    report["chol_check_fp32"] = chol_check(mx.float32, mx.cpu, n=args.chol_n)

    # ---- fp64 CPU --------------------------------------------------------
    fp64_q = {}
    if args.mode in ("all", "fp64"):
        report["fp64_cpu"] = {}
        for n in laps:
            print(f"[fp64 cpu] N={n} ...", flush=True)
            filt = QraBatch(bp, mx.float64, mx.cpu, compile_step=not args.eager)
            r, qh, _ = run_batch(filt, stream, n_lanes=n, steps=T,
                                 ref_qhat=ref_qhat, record_q=True,
                                 progress=args.progress)
            if qh is not None:
                fp64_q[n] = qh
            r["max_abs_vs_numpy_deg"] = r["max_dtheta_valid_deg"]
            report["fp64_cpu"][str(n)] = r
            print(f"   max {r['max_dtheta_valid_deg']:.3e} deg  rms "
                  f"{r['rms_valid_deg']:.3e} deg  {r['steps_per_s']:.0f} steps/s  "
                  f"nonfinite {r['nonfinite_steps']}", flush=True)

    # ---- fp32 GPU --------------------------------------------------------
    if args.mode in ("all", "fp32"):
        mx.set_default_device(mx.gpu)
        report["fp32_gpu"] = {}
        for n in laps:
            print(f"[fp32 gpu] N={n} ...", flush=True)
            mx.reset_peak_memory()
            filt = QraBatch(bp, mx.float32, mx.gpu, compile_step=not args.eager)
            r, qh, _ = run_batch(filt, stream, n_lanes=n, steps=T,
                                 ref_qhat=ref_qhat, record_q=True,
                                 progress=args.progress)
            r["peak_memory_bytes"] = int(mx.get_peak_memory())
            if qh is not None:
                r["q_hist_dtype"] = "float32"
                if n in fp64_q:
                    d = dtheta_deg(qh, fp64_q[n])
                    valid = np.arange(T) >= int(np.flatnonzero(stream["st_valid"])[0])
                    dv = d[valid]   # (T_valid, N)
                    r.update(
                        fp32_vs_fp64_max_deg=float(dv.max()),
                        fp32_vs_fp64_rms_deg=float(np.sqrt((dv ** 2).mean())),
                        fp32_vs_fp64_last_step_deg=float(dv[-1].max()),
                        fp32_vs_fp64_step_of_max=int(np.argmax(dv) // d.shape[1]
                                                     + int(valid.argmax())),
                    )
                    q64_last = np.asarray(fp64_q[n][-1])
                    r["fp32_vs_fp64_max_per_lane_deg"] = float(
                        dtheta_deg(qh[-1], q64_last).max())
            report["fp32_gpu"][str(n)] = r
            print(f"   max {r['max_dtheta_valid_deg']:.3e} deg  rms "
                  f"{r['rms_valid_deg']:.3e} deg  {r['steps_per_s']:.0f} steps/s  "
                  f"nonfinite {r['nonfinite_steps']}  "
                  f"peak {r['peak_memory_bytes'] / 2**20:.1f} MiB", flush=True)
            if "fp32_vs_fp64_max_deg" in r:
                print(f"   fp32 vs fp64: max {r['fp32_vs_fp64_max_deg']:.3e} deg  "
                      f"rms {r['fp32_vs_fp64_rms_deg']:.3e} deg  "
                      f"last {r['fp32_vs_fp64_last_step_deg']:.3e} deg", flush=True)

    # ---- performance -----------------------------------------------------
    if args.mode in ("all", "perf"):
        mx.set_default_device(mx.gpu)
        print("[perf] GPU fp32 ...", flush=True)
        perf = {"steps": args.perf_steps, "dtype": "float32", "device": "gpu",
                "configs": {}}
        for n in peri:
            for comp in (True, False):
                key = f"N{n}_{'compile' if comp else 'eager'}"
                mx.reset_peak_memory()
                filt = QraBatch(bp, mx.float32, mx.gpu, compile_step=comp and not args.eager)
                # warm-up
                run_batch(filt, stream, n_lanes=n, steps=5, ref_qhat=None)
                mx.reset_peak_memory()
                r, _, _ = run_batch(filt, stream, n_lanes=n,
                                    steps=args.perf_steps, ref_qhat=None)
                cfg = dict(n_lanes=n, compile=comp, steps=r["steps"],
                           wall_s=r["wall_s"], ms_per_run=1e3 * r["wall_s"],
                           steps_per_s=r["steps_per_s"],
                           lane_steps_per_s=r["lane_steps_per_s"],
                           ns_per_lane_step=1e9 * r["wall_s"] / (r["steps"] * n),
                           peak_memory_bytes=int(mx.get_peak_memory()))
                perf["configs"][key] = cfg
                print(f"   {key}: {cfg['ms_per_run']:.1f} ms/run  "
                      f"{cfg['steps_per_s']:.1f} steps/s  "
                      f"{cfg['ns_per_lane_step']:.1f} ns/lane-step  "
                      f"peak {cfg['peak_memory_bytes'] / 2**20:.1f} MiB", flush=True)
        perf["numpy_reference_ms_per_step"] = report["numpy_reference"]["ms_per_step"]
        perf["speedup_vs_numpy_1lane"] = {
            k: (report["numpy_reference"]["ms_per_step"] * v["steps"] / 1e3)
            / v["wall_s"] for k, v in perf["configs"].items()}
        report["perf"] = perf

    json.dump(report, open(out_path, "w"), indent=1)
    print("wrote", out_path, flush=True)


if __name__ == "__main__":
    main()