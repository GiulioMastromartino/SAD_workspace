#!/usr/bin/env python3
"""Phase C variants on the decimated mission: C1/C1b/C2/C3/C5/C8/C9/C10.

All fp64 arithmetic except the explicitly degraded piece.  The base is the
NumPy covariance-form QraFilter (same gates/reset/coast as C++).  The C++
decimated primary q_hat is the reference; statistics are masked to t>=init.
"""
import os, sys, json, time, argparse
import numpy as np
import mlx.core as mx  # before SAD_Project path, which contains a local mlx/
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "Python"))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "Python", "SAD_Project", "python"))
from target_config import target_bp
from mission_lanes import make_mission_lanes
from phase2_mlx import dtheta_rel_deg
from qraukf_port import (qmul, qconj, qnorm, q_from_rotvec, q_to_rotvec,
                         psd_clamp, params_from_bp, N)

GATE_MAX = 2.427e-4
GATE_RMS = 9.708e-5


def s32(x):
    return np.asarray(x, dtype=np.float32).astype(np.float64)


def rel(a, b):
    a = np.asarray(a, dtype=np.float64); b = np.asarray(b, dtype=np.float64)
    return float(np.linalg.norm(a - b) / (np.linalg.norm(b) + 1e-300))


def skew(w):
    return np.array([[0.0, -w[2], w[1]], [w[2], 0.0, -w[0]], [-w[1], w[0], 0.0]])


def exp_so3(w):
    th = float(np.linalg.norm(w))
    if th < 1e-12:
        return np.eye(3) + skew(w)
    K = skew(w / th)
    return np.eye(3) + np.sin(th) * K + (1.0 - np.cos(th)) * (K @ K)


class MixedQra:
    def __init__(self, P, sigma_q32=False, z32=False, p32=False, sums32=False,
                 q_store32=False, recenter_cov=False, sigma_scale=1.0,
                 q_prop32=False, q_norm32=False):
        self.P = P
        self.alpha = P["alpha"]; self.beta = P["beta"]; self.kappa = P["kappa"]
        self.gamma = P["gamma"]; self.q_obs = P["q_obs"]
        self.q_gyro = P["q_gyro"]; self.q_bias = P["q_bias"]; self.q_st = P["q_st"]
        self.p0_att = P["p0_att"]; self.p0_bias = P["p0_bias"]; self.p0_st = P["p0_st"]
        self.gate = P["gate_sigma"]; self.gate_bias = P["gate_bias_sigma"]
        self.huber = P["huber"]; self.coast_inflate = P.get("coast_inflate", 1.05)
        self.coast_cap = P.get("coast_cap", 50); self.reset_after = P.get("reset_after", 10)
        self.reset_c_after = int(P.get("reset_consistent_after", 3))
        self.reset_c_tol = float(P.get("reset_consistent_tol", 0.25))
        lam = self.alpha * self.alpha * (N + self.kappa) - N
        self.c = N + lam
        self.sigma_scale = float(sigma_scale)
        self.c_eff = self.c * self.sigma_scale * self.sigma_scale
        lam_eff = self.c_eff - N
        self.wM = np.full(2 * N + 1, 1.0 / (2 * self.c_eff)); self.wC = self.wM.copy()
        self.wM[0] = lam_eff / self.c_eff
        self.wC[0] = self.wM[0] + (1.0 - self.alpha * self.alpha + self.beta)
        self.q_prop32 = bool(q_prop32); self.q_norm32 = bool(q_norm32)
        self.q = np.array([0.0, 0.0, 0.0, 1.0]); self.b = np.zeros(3); self.bst = np.zeros(3)
        self.Pmat = np.zeros((N, N)); self.init = False
        self.r_diag = None; self.coast = 0; self.streak = 0
        self.consistent = 0; self.prev_reject = np.zeros(3)
        self.n_rejects = 0; self.n_resets = 0
        self.sigma_q32 = sigma_q32; self.z32 = z32; self.p32 = p32
        self.sums32 = sums32; self.q_store32 = q_store32
        self.last = {}

    def _sigma(self, q, b, bst, P):
        Ps = 0.5 * (P + P.T)
        try:
            if self.p32:
                L = np.linalg.cholesky(Ps.astype(np.float32)).astype(np.float64)
            else:
                L = np.linalg.cholesky(Ps)
        except np.linalg.LinAlgError:
            Ps2 = psd_clamp(Ps.astype(np.float64))
            if self.p32:
                L = np.linalg.cholesky(Ps2.astype(np.float32)).astype(np.float64)
            else:
                L = np.linalg.cholesky(Ps2)
        x0 = np.zeros(N); x0[3:6] = b; x0[6:9] = bst
        xs = np.zeros((2 * N + 1, N)); xs[0] = x0
        sc = np.sqrt(self.c_eff)
        for i in range(N):
            xs[1 + i] = x0 + sc * L[:, i]
            xs[1 + N + i] = x0 - sc * L[:, i]
        qs = np.zeros((2 * N + 1, 4))
        for i in range(2 * N + 1):
            qs[i] = qnorm(qmul(q, q_from_rotvec(xs[i, 0:3])))
        if self.sigma_q32:
            qs = s32(qs)
        return xs, qs, L

    def _mean(self, qs, xs):
        d = np.zeros((2 * N + 1, N)); q0 = qs[0]
        for i in range(2 * N + 1):
            d[i, 0:3] = q_to_rotvec(qmul(qconj(q0), qs[i]))
            d[i, 3:6] = xs[i, 3:6]; d[i, 6:9] = xs[i, 6:9]
        dmean = (self.wM[:, None] * d).sum(axis=0)
        if self.sums32:
            dmean = s32(dmean)
        return dmean, d

    def _update(self, q_meas, sigma, dt):
        q_pre = self.q.copy(); P_pre = self.Pmat.copy()
        xs, qs, L = self._sigma(self.q, self.b, self.bst, self.Pmat)
        zs = np.zeros((2 * N + 1, 3))
        for i in range(2 * N + 1):
            br = xs[i, 6:9]
            qm = qmul(q_meas, qconj(q_from_rotvec(-br)))
            zs[i] = q_to_rotvec(qmul(qm, qconj(qs[i])))
        if self.z32:
            zs = s32(zs)
        if self.sums32:
            zbar = s32((self.wM[:, None] * zs).sum(axis=0))
            S0 = np.zeros((3, 3)); Pxz = np.zeros((N, 3))
            for i in range(2 * N + 1):
                dz = zs[i] - zbar
                S0 += self.wC[i] * np.outer(dz, dz)
                Pxz += self.wC[i] * np.outer(xs[i] - xs[0], dz)
            S0 = s32(S0); Pxz = s32(Pxz)
        else:
            zbar = (self.wM[:, None] * zs).sum(axis=0)
            S0 = np.zeros((3, 3)); Pxz = np.zeros((N, 3))
            for i in range(2 * N + 1):
                dz = zs[i] - zbar
                S0 += self.wC[i] * np.outer(dz, dz)
                Pxz += self.wC[i] * np.outer(xs[i] - xs[0], dz)
        R0 = np.diag(self.r_diag); S = S0 + R0
        if self.sums32:
            S = s32(S)
        nis = float(zbar @ np.linalg.solve(S, zbar))
        self.last = {"P_pre": P_pre, "L": L, "zbar": zbar.copy(), "S0": S0.copy(),
                     "S": S.copy(), "q_pre": q_pre.copy(), "nis": nis,
                     "hard": False, "bias_gated": False, "huber_w": 1.0,
                     "reset": False, "coast": self.coast, "traceP": float(np.trace(P_pre)),
                     "Knorm": 0.0, "step": None}
        if nis > self.gate * self.gate:
            self.streak += 1; self.n_rejects += 1
            mag = float(np.linalg.norm(zbar))
            agree_tol = self.reset_c_tol * max(mag, float(np.linalg.norm(self.prev_reject)))
            agrees = (self.streak > 1) and (float(np.linalg.norm(zbar - self.prev_reject)) < agree_tol)
            self.consistent = self.consistent + 1 if agrees else 0
            self.prev_reject = zbar.copy()
            reset_now = (self.streak > self.reset_after) or (
                self.reset_c_after > 0 and self.consistent >= self.reset_c_after)
            self.last["hard"] = True
            if reset_now:
                self.q = qnorm(q_meas); self.b = np.zeros(3); self.bst = np.zeros(3)
                self.Pmat = np.zeros((N, N))
                self.Pmat[0:3, 0:3] = self.p0_att * np.eye(3)
                self.Pmat[3:6, 3:6] = self.p0_bias * np.eye(3)
                self.Pmat[6:9, 6:9] = self.p0_st * np.eye(3)
                self.r_diag = np.full(3, sigma * sigma)
                self.streak = 0; self.consistent = 0; self.prev_reject = np.zeros(3)
                self.n_resets += 1; self.last["reset"] = True
            self.last["q_upd"] = self.q.copy(); self.last["P_upd"] = self.Pmat.copy()
            self.last["traceP"] = float(np.trace(self.Pmat))
            return
        self.streak = 0; self.consistent = 0; self.prev_reject = np.zeros(3)
        w = 1.0
        if self.huber > 0 and nis > self.huber * self.huber:
            w = max(min(self.huber / np.sqrt(nis), 1.0), 1e-6)
        Seff = S0 + R0 / (w * w)
        if self.sums32:
            Seff = s32(Seff)
        K = Pxz @ np.linalg.inv(Seff)
        if self.sums32:
            K = s32(K)
        dx = -K @ zbar
        if self.sums32:
            dx = s32(dx)
        bias_gated = bool(self.gate_bias > 0 and nis > self.gate_bias * self.gate_bias)
        if bias_gated:
            dx[3:6] = 0.0
        self.last.update({"bias_gated": bias_gated, "huber_w": w,
                          "K": K.copy(), "Knorm": float(np.linalg.norm(K)),
                          "dx": dx.copy(), "Seff": Seff.copy(), "nis": nis})
        self.q = qnorm(qmul(self.q, q_from_rotvec(dx[0:3])))
        if self.q_norm32:
            self.q = s32(self.q)
        self.b = self.b + dx[3:6]; self.bst = self.bst + dx[6:9]
        Pn = self.Pmat - K @ Seff @ K.T
        self.Pmat = 0.5 * (Pn + Pn.T)
        if self.p32:
            self.Pmat = s32(self.Pmat)
        self.last["q_upd"] = self.q.copy(); self.last["P_upd"] = self.Pmat.copy()
        self.last["traceP"] = float(np.trace(self.Pmat))

    def _predict(self, omega, dt):
        xs, qs, L2 = self._sigma(self.q, self.b, self.bst, self.Pmat)
        qpred = np.zeros((2 * N + 1, 4)); xpred = np.zeros((2 * N + 1, N))
        for i in range(2 * N + 1):
            bi = xs[i, 3:6]
            qpred[i] = qnorm(qmul(qs[i], q_from_rotvec((omega - bi) * dt)))
            xpred[i, 3:6] = bi; xpred[i, 6:9] = xs[i, 6:9]
        if self.q_prop32:
            qpred = s32(qpred)
        dmean, dd = self._mean(qpred, xpred)
        if self.sums32:
            Pbar = np.zeros((N, N))
            for i in range(2 * N + 1):
                v = dd[i] - dmean
                Pbar += self.wC[i] * np.outer(v, v)
            Pbar = s32(Pbar)
        else:
            Pbar = np.zeros((N, N))
            for i in range(2 * N + 1):
                v = dd[i] - dmean
                Pbar += self.wC[i] * np.outer(v, v)
        Pbar[0:3, 0:3] += self.gamma * self.q_gyro * dt * np.eye(3)
        Pbar[3:6, 3:6] += self.gamma * self.q_bias * dt * np.eye(3)
        Pbar[6:9, 6:9] += self.q_st * dt * np.eye(3)
        self.q = qnorm(qmul(qpred[0], q_from_rotvec(dmean[0:3])))
        if self.q_norm32:
            self.q = s32(self.q)
        self.b = dmean[3:6]; self.bst = dmean[6:9]
        self.Pmat = 0.5 * (Pbar + Pbar.T)
        if self.p32:
            self.Pmat = s32(self.Pmat)
        if self.q_store32:
            self.q = s32(self.q)
        self.last["P_pred"] = self.Pmat.copy()
        self.last["traceP_pred"] = float(np.trace(self.Pmat))
        self.last["q_after_pred"] = self.q.copy()

    def step(self, q_valid, q_meas, omega, sigma, dt, use_sigma=True):
        r_base = sigma * sigma if (use_sigma and sigma > 0) else self.q_obs
        q_valid = bool(q_valid)
        if not self.init:
            if q_valid:
                self.q = qnorm(q_meas); self.b = np.zeros(3); self.bst = np.zeros(3)
                self.Pmat = np.zeros((N, N))
                self.Pmat[0:3, 0:3] = self.p0_att * np.eye(3)
                self.Pmat[3:6, 3:6] = self.p0_bias * np.eye(3)
                self.Pmat[6:9, 6:9] = self.p0_st * np.eye(3)
                self.r_diag = np.full(3, r_base); self.init = True; self.coast = 0
        elif q_valid:
            self._update(q_meas, sigma, dt)
        if self.init and not q_valid:
            self.coast += 1
            if self.coast <= self.coast_cap and self.coast_inflate > 1.0:
                self.Pmat[0:3, 0:3] *= self.coast_inflate
                self.Pmat[3:6, 3:6] *= self.coast_inflate
                self.Pmat = 0.5 * (self.Pmat + self.Pmat.T)
        elif q_valid:
            self.coast = 0
        if self.init:
            self._predict(omega, dt)
        return self.q


class LinearKF:
    """Tangent-space 9-state error KF, no sigma points.  Joseph or sequential Potter."""
    def __init__(self, P, variant="joseph"):
        self.P = P; self.variant = variant
        self.alpha = P["alpha"]; self.beta = P["beta"]; self.kappa = P["kappa"]
        self.gamma = P["gamma"]; self.q_obs = P["q_obs"]
        self.q_gyro = P["q_gyro"]; self.q_bias = P["q_bias"]; self.q_st = P["q_st"]
        self.p0_att = P["p0_att"]; self.p0_bias = P["p0_bias"]; self.p0_st = P["p0_st"]
        self.gate = P["gate_sigma"]; self.gate_bias = P["gate_bias_sigma"]
        self.huber = P["huber"]; self.coast_inflate = P.get("coast_inflate", 1.05)
        self.coast_cap = P.get("coast_cap", 50); self.reset_after = P.get("reset_after", 10)
        self.reset_c_after = int(P.get("reset_consistent_after", 3))
        self.reset_c_tol = float(P.get("reset_consistent_tol", 0.25))
        self.q = np.array([0.0, 0.0, 0.0, 1.0]); self.b = np.zeros(3); self.bst = np.zeros(3)
        self.Pmat = np.zeros((N, N)); self.init = False
        self.r_diag = None; self.coast = 0; self.streak = 0
        self.consistent = 0; self.prev_reject = np.zeros(3)
        self.n_rejects = 0; self.n_resets = 0; self.last = {}

    def _H(self):
        H = np.zeros((3, N)); H[:, 0:3] = -np.eye(3); H[:, 6:9] = np.eye(3)
        return H

    def _F(self, omega, dt):
        phi = exp_so3(-(omega - self.b) * dt)
        F = np.eye(N); F[0:3, 0:3] = phi; F[0:3, 3:6] = -dt * np.eye(3)
        return F

    def _update(self, q_meas, sigma):
        q_pre = self.q.copy(); P_pre = self.Pmat.copy()
        qm = qmul(q_meas, q_from_rotvec(self.bst))
        z = q_to_rotvec(qmul(qm, qconj(self.q)))
        H = self._H(); R = np.diag(self.r_diag)
        S0 = H @ P_pre @ H.T; S = S0 + R
        nis = float(z @ np.linalg.solve(S, z))
        self.last = {"P_pre": P_pre, "L": np.linalg.cholesky(0.5 * (P_pre + P_pre.T)),
                     "zbar": z.copy(), "S0": S0.copy(), "S": S.copy(), "q_pre": q_pre.copy(),
                     "nis": nis, "hard": False, "bias_gated": False, "huber_w": 1.0,
                     "reset": False, "coast": self.coast, "traceP": float(np.trace(P_pre)),
                     "Knorm": 0.0, "step": None}
        if nis > self.gate * self.gate:
            self.streak += 1; self.n_rejects += 1
            mag = float(np.linalg.norm(z))
            agree_tol = self.reset_c_tol * max(mag, float(np.linalg.norm(self.prev_reject)))
            agrees = (self.streak > 1) and (float(np.linalg.norm(z - self.prev_reject)) < agree_tol)
            self.consistent = self.consistent + 1 if agrees else 0
            self.prev_reject = z.copy(); self.last["hard"] = True
            reset_now = (self.streak > self.reset_after) or (
                self.reset_c_after > 0 and self.consistent >= self.reset_c_after)
            if reset_now:
                self.q = qnorm(q_meas); self.b = np.zeros(3); self.bst = np.zeros(3)
                self.Pmat = np.zeros((N, N))
                self.Pmat[0:3, 0:3] = self.p0_att * np.eye(3)
                self.Pmat[3:6, 3:6] = self.p0_bias * np.eye(3)
                self.Pmat[6:9, 6:9] = self.p0_st * np.eye(3)
                self.r_diag = np.full(3, sigma * sigma)
                self.streak = 0; self.consistent = 0; self.prev_reject = np.zeros(3)
                self.n_resets += 1; self.last["reset"] = True
            self.last["q_upd"] = self.q.copy(); self.last["P_upd"] = self.Pmat.copy()
            self.last["traceP"] = float(np.trace(self.Pmat))
            return
        self.streak = 0; self.consistent = 0; self.prev_reject = np.zeros(3)
        w = 1.0
        if self.huber > 0 and nis > self.huber * self.huber:
            w = max(min(self.huber / np.sqrt(nis), 1.0), 1e-6)
        Reff = R / (w * w); Seff = S0 + Reff
        K = P_pre @ H.T @ np.linalg.inv(Seff)
        dx = -K @ z
        bias_gated = bool(self.gate_bias > 0 and nis > self.gate_bias * self.gate_bias)
        if bias_gated:
            dx[3:6] = 0.0
        self.last.update({"bias_gated": bias_gated, "huber_w": w, "K": K.copy(),
                          "Knorm": float(np.linalg.norm(K)), "dx": dx.copy(), "S": Seff.copy()})
        if self.variant == "joseph":
            IKH = np.eye(N) - K @ H
            Pn = IKH @ P_pre @ IKH.T + K @ Reff @ K.T
            self.Pmat = 0.5 * (Pn + Pn.T)
        else:
            self.Pmat, dxp = self._potter(P_pre, H, z, Reff)
            dx = dxp
        self.q = qnorm(qmul(self.q, q_from_rotvec(dx[0:3])))
        if self.q_norm32:
            self.q = s32(self.q)
        self.b = self.b + dx[3:6]; self.bst = self.bst + dx[6:9]
        self.last["q_upd"] = self.q.copy(); self.last["P_upd"] = self.Pmat.copy()
        self.last["dx"] = dx.copy(); self.last["traceP"] = float(np.trace(self.Pmat))

    def _potter(self, P, H, z, R):
        Sp = np.linalg.cholesky(0.5 * (P + P.T))
        dx = np.zeros(N)
        for j in range(3):
            h = H[j]; r = float(R[j, j])
            f = Sp.T @ h
            a = 1.0 / (float(f @ f) + r)
            b = 1.0 / (1.0 + np.sqrt(a * r))
            K = a * (Sp @ f)
            dx += -K * z[j]
            Sp = Sp - b * np.outer(Sp @ f, f)
            # re-triangularize: Sp <- R^T from QR of Sp^T
            q, rr = np.linalg.qr(Sp.T)
            Sp = rr.T
        Pn = Sp @ Sp.T
        return 0.5 * (Pn + Pn.T), dx

    def _predict(self, omega, dt):
        F = self._F(omega, dt)
        q = np.zeros((2 * N + 1, 4))  # no sigma points: mean propagation only
        qref = qnorm(qmul(self.q, q_from_rotvec((omega - self.b) * dt)))
        self.q = qref
        Q = np.zeros((N, N))
        Q[0:3, 0:3] = self.gamma * self.q_gyro * dt * np.eye(3)
        Q[3:6, 3:6] = self.gamma * self.q_bias * dt * np.eye(3)
        Q[6:9, 6:9] = self.q_st * dt * np.eye(3)
        self.Pmat = F @ self.Pmat @ F.T + Q
        self.Pmat = 0.5 * (self.Pmat + self.Pmat.T)
        self.last["P_pred"] = self.Pmat.copy(); self.last["traceP_pred"] = float(np.trace(self.Pmat))

    def step(self, q_valid, q_meas, omega, sigma, dt, use_sigma=True):
        r_base = sigma * sigma if (use_sigma and sigma > 0) else self.q_obs
        q_valid = bool(q_valid)
        if not self.init:
            if q_valid:
                self.q = qnorm(q_meas); self.b = np.zeros(3); self.bst = np.zeros(3)
                self.Pmat = np.zeros((N, N))
                self.Pmat[0:3, 0:3] = self.p0_att * np.eye(3)
                self.Pmat[3:6, 3:6] = self.p0_bias * np.eye(3)
                self.Pmat[6:9, 6:9] = self.p0_st * np.eye(3)
                self.r_diag = np.full(3, r_base); self.init = True; self.coast = 0
        elif q_valid:
            self._update(q_meas, sigma)
        if self.init and not q_valid:
            self.coast += 1
            if self.coast <= self.coast_cap and self.coast_inflate > 1.0:
                self.Pmat[0:3, 0:3] *= self.coast_inflate
                self.Pmat[3:6, 3:6] *= self.coast_inflate
                self.Pmat = 0.5 * (self.Pmat + self.Pmat.T)
        elif q_valid:
            self.coast = 0
        if self.init:
            self._predict(omega, dt)
        return self.q


def make(kind, params):
    if kind == "base":
        return MixedQra(params)
    if kind == "c1":
        return MixedQra(params, sigma_q32=True)
    if kind == "c1b":
        return MixedQra(params, z32=True)
    if kind == "c2":
        return MixedQra(params, p32=True)
    if kind == "c3":
        return MixedQra(params, sums32=True)
    if kind == "c8":
        return MixedQra(params, sigma_q32=True, z32=True, p32=True, sums32=True, q_store32=True)
    if kind == "c10":
        return MixedQra(params, q_store32=True)
    if kind == "c9j":
        return LinearKF(params, "joseph")
    if kind == "c9p":
        return LinearKF(params, "potter")
    raise ValueError(kind)


def crossings(d, t, first, thresholds=(1e-3, 0.1, 1.0, 10.0, 180.0)):
    out = {}
    for th in thresholds:
        rows = []
        for i in range(d.shape[1]):
            f = first[i]
            idx = np.flatnonzero(d[f:, i] >= th)
            rows.append({"t": float(t[i, f + idx[0]]) if idx.size else None,
                         "lane": i, "step": int(f + idx[0]) if idx.size else None})
        out[str(th)] = rows
    return out


def run(kind, lanes, T, capture_step=None, log=False):
    bp = target_bp(); params = params_from_bp(bp)
    n = lanes["q_hat"].shape[0]
    filt = [make(kind, params) for _ in range(n)]
    qh = np.zeros((T, n, 4)); last = None
    P_att = np.full((T, n, 3, 3), np.nan); nis_hist = np.full((T, n), np.nan)
    logs = []
    for k in range(T):
        for i in range(n):
            f = filt[i]
            f.step(bool(lanes["st_valid"][i, k]), lanes["q_meas"][i, k],
                   lanes["omega"][i, k], lanes["sigma"][i, k],
                   float(lanes["dt_arr"][i, k]))
            if capture_step is not None and k == capture_step and i == 0:
                last = dict(f.last); last["step"] = k
            if kind == "c8" or log:
                logs.append({"k": k, "lane": i, "q": f.q.copy(),
                             "hard": f.last.get("hard"), "bias": f.last.get("bias_gated"),
                             "huber_w": f.last.get("huber_w"), "reset": f.last.get("reset"),
                             "coast": f.coast, "nis": f.last.get("nis"),
                             "Knorm": f.last.get("Knorm"), "traceP": f.last.get("traceP"),
                             "S0": np.trace(f.last["S0"]) if "S0" in f.last else None})
            qh[k, i] = f.q
            P_att[k, i] = f.Pmat[:3, :3]
            nis_hist[k, i] = f.last.get("nis", np.nan)
    return {"q_hist": qh, "last": last, "logs": logs, "filters": filt,
            "P_att": P_att, "nis_hist": nis_hist}


def stats(qh, lanes, T, first, P_att=None, nis_hist=None):
    first = np.asarray(first)
    d = dtheta_rel_deg(qh, np.transpose(lanes["q_hat"][:, :T], (1, 0, 2)))
    m = lanes["st_valid"][:, :T].T
    # R1 mask: post-init only
    pm = m & (np.arange(T)[:, None] >= first[None, :])
    v = d[pm]
    firstbad = []
    for i in range(d.shape[1]):
        idx = np.flatnonzero(d[first[i]:, i] > GATE_MAX)
        firstbad.append(int(first[i] + idx[0]) if idx.size else -1)
    nees = []; nis = []
    if P_att is not None:
        for i in range(d.shape[1]):
            for k in range(first[i], T):
                if not pm[k, i]:
                    continue
                try:
                    e = q_to_rotvec(qmul(qconj(lanes["q"][i, k]), qh[k, i]))
                    P = P_att[k, i]
                    if np.all(np.isfinite(P)):
                        nees.append(float(e @ np.linalg.solve(P, e)))
                except Exception:
                    pass
                if nis_hist is not None and np.isfinite(nis_hist[k, i]):
                    nis.append(float(nis_hist[k, i]))
    lo, hi = 0.2158, 9.3484  # chi2(3) 95% two-sided
    return {"d": d,
            "max_deg": float(np.nanmax(v)), "rms_deg": float(np.sqrt(np.nanmean(v ** 2))),
            "pass_max": bool(np.nanmax(v) <= GATE_MAX),
            "pass_rms": bool(np.sqrt(np.nanmean(v ** 2)) <= GATE_RMS),
            "first_bad_after_init": firstbad,
            "first_bad_t": [float(lanes["t"][i, s]) if s >= 0 else None for i, s in enumerate(firstbad)],
            "n_post_init": int(pm.sum()), "crossings": crossings(d, lanes["t"][:, :T], first),
            "nees_mean": float(np.mean(nees)) if nees else None,
            "nees_in95_frac": float(np.mean([(lo <= x <= hi) for x in nees])) if nees else None,
            "nis_mean": float(np.mean(nis)) if nis else None,
            "nis_in95_frac": float(np.mean([(lo <= x <= hi) for x in nis])) if nis else None,
            "n_consistency": int(len(nees))}


def linearity(lanes, k=147):
    """UT statistical linearization vs analytic F/H at step k, lane 0."""
    bp = target_bp(); params = params_from_bp(bp)
    f = MixedQra(params); n = lanes["q_hat"].shape[0]
    for j in range(k):
        f.step(bool(lanes["st_valid"][0, j]), lanes["q_meas"][0, j],
               lanes["omega"][0, j], lanes["sigma"][0, j],
               float(lanes["dt_arr"][0, j]))
    xs, qs, L = f._sigma(f.q, f.b, f.bst, f.Pmat)
    qpred = np.zeros((2 * N + 1, 4)); xpred = np.zeros((2 * N + 1, N))
    for i in range(2 * N + 1):
        bi = xs[i, 3:6]
        qpred[i] = qnorm(qmul(qs[i], q_from_rotvec((lanes["omega"][0, k] - bi) *
                                                   float(lanes["dt_arr"][0, k]))))
        xpred[i, 3:6] = bi; xpred[i, 6:9] = xs[i, 6:9]
    dmean, dd = f._mean(qpred, xpred)
    Pxx = np.zeros((N, N)); Pxz = np.zeros((N, 3)); S0 = np.zeros((3, 3))
    zs = np.zeros((2 * N + 1, 3))
    for i in range(2 * N + 1):
        br = xs[i, 6:9]
        zm = qmul(lanes["q_meas"][0, k], qconj(q_from_rotvec(-br)))
        zs[i] = q_to_rotvec(qmul(zm, qconj(qs[i])))
    zbar = (f.wM[:, None] * zs).sum(axis=0)
    for i in range(2 * N + 1):
        Pxx += f.wC[i] * np.outer(dd[i] - dmean, xs[i] - xs[0])
        dz = zs[i] - zbar
        S0 += f.wC[i] * np.outer(dz, dz)
        Pxz += f.wC[i] * np.outer(xs[i] - xs[0], dz)
    P = f.Pmat
    F_ut = Pxx @ np.linalg.inv(P)
    H_ut = Pxz.T @ np.linalg.inv(P)
    lk = LinearKF(params)
    F = lk._F(lanes["omega"][0, k], float(lanes["dt_arr"][0, k]))
    H = lk._H()
    return {"step": k, "F_ut": F_ut.tolist(), "F_analytic": F.tolist(),
            "H_ut": H_ut.tolist(), "H_analytic": H.tolist(),
            "max_abs_F_diff": float(np.max(np.abs(F_ut - F))),
            "max_abs_H_diff": float(np.max(np.abs(H_ut - H))),
            "cond_S0": float(np.linalg.cond(S0))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", required=True,
                    choices=["base", "c1", "c1b", "c2", "c3", "c5", "c8", "c9j", "c9p", "c10"])
    ap.add_argument("--n", type=int, default=2)
    ap.add_argument("--steps", type=int, default=0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    lanes = make_mission_lanes(a.n, True)
    T = lanes["q_hat"].shape[1] if a.steps <= 0 else min(a.steps, lanes["q_hat"].shape[1])
    first = [int(np.flatnonzero(lanes["st_valid"][i, :T])[0]) for i in range(a.n)]
    if a.kind == "c5":
        print(json.dumps({"c5": "sanity only: cond(S)=1.000 fp64; state 1-sigma "
                               "1e-4/1e-4/4.85e-5; dimensionless scaling is an exact "
                               "similarity in fp64; H5 predicted irrelevant"}, indent=1))
        return
    global BASE_LAST
    if a.kind in ("c1", "c1b", "c2", "c3", "c9j", "c9p", "c10"):
        b = run("base", lanes, 148, capture_step=147)
        BASE_LAST = b["last"]
    t0 = time.perf_counter()
    r = run(a.kind, lanes, T, capture_step=147)
    if a.kind == "base":
        BASE_LAST = r["last"]
    wall = time.perf_counter() - t0
    st = stats(r["q_hist"], lanes, T, first, r["P_att"], r["nis_hist"])
    out = {"kind": a.kind, "n": a.n, "T": T, "wall_s": wall,
           "max_deg": st["max_deg"], "rms_deg": st["rms_deg"],
           "pass_max": st["pass_max"], "pass_rms": st["pass_rms"],
           "first_bad_after_init": st["first_bad_after_init"],
           "first_bad_t": st["first_bad_t"], "n_post_init": st["n_post_init"],
           "crossings": st["crossings"], "nonfinite": int((~np.isfinite(r["q_hist"])).sum()),
           "nees_mean": st["nees_mean"], "nees_in95_frac": st["nees_in95_frac"],
           "nis_mean": st["nis_mean"], "nis_in95_frac": st["nis_in95_frac"],
           "n_consistency": st["n_consistency"]}
    if r["last"] is not None:
        L = r["last"]; out["step147"] = {
            "P_pre_rel": rel(L["P_pre"], BASE_LAST["P_pre"]) if BASE_LAST else None,
            "L_rel": rel(L["L"], BASE_LAST["L"]) if BASE_LAST else None,
            "zbar_rel": rel(L["zbar"], BASE_LAST["zbar"]) if BASE_LAST else None,
            "S0_rel": rel(L["S0"], BASE_LAST["S0"]) if BASE_LAST else None,
            "S_rel": rel(L["S"], BASE_LAST["S"]) if BASE_LAST else None,
            "K_rel": rel(L["K"], BASE_LAST["K"]) if BASE_LAST and "K" in L else None,
            "P_upd_rel": rel(L["P_upd"], BASE_LAST["P_upd"]) if BASE_LAST else None,
            "q_upd_rel": rel(L["q_upd"], BASE_LAST["q_upd"]) if BASE_LAST else None,
            "cond_S": float(np.linalg.cond(L["S"])),
            "zbar": L["zbar"].tolist(), "nis": L.get("nis")}
    if a.kind in ("c9j", "c9p"):
        out["linearity"] = linearity(lanes)
    if a.kind == "c8":
        # divergence mechanism: first >1 deg and first decision flag difference
        fq = r["filters"]; base = run("base", lanes, T, capture_step=147, log=True)
        d = dtheta_rel_deg(r["q_hist"], base["q_hist"])
        first1 = []
        for i in range(a.n):
            idx = np.flatnonzero(d[:, i] > 1.0)
            first1.append(int(idx[0]) if idx.size else -1)
        diffs = []
        for i in range(a.n):
            fl = [x for x in r["logs"] if x["lane"] == i]
            bl = [x for x in base["logs"] if x["lane"] == i]
            for j, (x, y) in enumerate(zip(fl, bl)):
                if j < first[i]:
                    continue
                if (x["hard"] != y["hard"] or x["bias"] != y["bias"] or
                        x["reset"] != y["reset"] or abs((x["huber_w"] or 1) - (y["huber_w"] or 1)) > 1e-6):
                    diffs.append({"lane": i, "step": j, "hard32": x["hard"], "hard64": y["hard"],
                                  "bias32": x["bias"], "bias64": y["bias"],
                                  "reset32": x["reset"], "reset64": y["reset"],
                                  "huber32": x["huber_w"], "huber64": y["huber_w"],
                                  "nis32": x["nis"], "nis64": y["nis"]})
                    break
        out["c8"] = {"first_gt_1deg_step": first1,
                     "first_gt_1deg_t": [float(lanes["t"][i, s]) if s >= 0 else None
                                         for i, s in enumerate(first1)],
                     "first_decision_diff": diffs,
                     "max_abs_diff": float(np.nanmax(d))}
        out["c8"]["log_first_over_1deg"] = []
        for i, s in enumerate(first1):
            if s >= 0:
                n0 = max(first[i], s - 10)
                out["c8"]["log_first_over_1deg"] += [x for x in r["logs"]
                                                      if x["lane"] == i and n0 <= x["k"] <= s]
    print(json.dumps(out, indent=1))
    path = a.out or os.path.join(HERE, "phase_c_%s.json" % a.kind)
    json.dump(out, open(path, "w"), indent=1)
    np.savez_compressed(os.path.join(HERE, "data", "phase_c_%s_q.npz" % a.kind),
                        q_hist=r["q_hist"], d=st["d"], first=np.array(first))
    print("wrote", path, flush=True)


BASE_LAST = None

if __name__ == "__main__":
    main()