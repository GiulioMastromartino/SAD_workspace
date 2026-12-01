#!/usr/bin/env python3
"""V5 deviation-form UKF: no absolute sigma-point quaternion.

Form equivalence target: fp64 V5 vs existing absolute-form MixedQra fp64,
1e-9 deg before 2625 s.  Same C++ UT params, gates, Huber, coast/reset.
"""
import os, sys, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "Python"))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "Python", "SAD_Project", "python"))
from target_config import target_bp
from mission_lanes import make_mission_lanes
from qraukf_port import (qmul, qconj, qnorm, q_from_rotvec, q_to_rotvec,
                         psd_clamp, params_from_bp, N)
from phase2_mlx import dtheta_rel_deg
from phase_c_variants import MixedQra, rel, GATE_MAX, GATE_RMS


def q_to_dcm(q):
    x, y, z, w = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


class DevUKF:
    def __init__(self, P, dtype=np.float64):
        self.P = P; self.dt = dtype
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
        self.wM = np.full(2 * N + 1, 1.0 / (2 * self.c)); self.wC = self.wM.copy()
        self.wM[0] = lam / self.c
        self.wC[0] = self.wM[0] + (1.0 - self.alpha * self.alpha + self.beta)
        self.sqrtc = np.sqrt(self.c)
        self.q = np.array([0., 0., 0., 1.], dtype=dtype)
        self.b = np.zeros(3, dtype=dtype); self.bst = np.zeros(3, dtype=dtype)
        self.Pmat = np.zeros((N, N), dtype=dtype); self.init = False
        self.r_diag = None; self.coast = 0; self.streak = 0
        self.consistent = 0; self.prev_reject = np.zeros(3)
        self.n_rejects = 0; self.n_resets = 0; self.last = {}
        self.record = False; self.rec = {}
        # P3: C++ applies the dropout coast AFTER the time update
        # (sad_qraukf.cpp:789-818); the V5/V0 ports apply it before.
        self.coast_after = False

    def _sigma(self):
        P = 0.5 * (self.Pmat + self.Pmat.T)
        try:
            L = np.linalg.cholesky(P)
        except np.linalg.LinAlgError:
            L = np.linalg.cholesky(psd_clamp(P))
        x0 = np.zeros(N, dtype=self.dt); x0[3:6] = self.b; x0[6:9] = self.bst
        xs = np.zeros((2 * N + 1, N), dtype=self.dt); xs[0] = x0
        for i in range(N):
            xs[1 + i] = x0 + self.sqrtc * L[:, i]
            xs[1 + N + i] = x0 - self.sqrtc * L[:, i]
        return xs, L

    def _r(self, q_meas):
        return qmul(q_meas, qconj(self.q))

    def _z(self, q_meas, xs):
        r = self._r(q_meas); R = q_to_dcm(self.q)
        z = np.zeros((2 * N + 1, 3), dtype=self.dt)
        for i in range(2 * N + 1):
            bst_i = xs[i, 6:9]
            d_i = xs[i, 0:3]
            # q_meas exp(R bst_i) exp(-R d_i) conj(q_bar)
            qe = qmul(q_from_rotvec(R @ bst_i), q_from_rotvec(-(R @ d_i)))
            z[i] = q_to_rotvec(qmul(r, qe))
        return z

    def _update(self, q_meas, sigma):
        q_pre = self.q.copy(); P_pre = self.Pmat.copy()
        b_pre = self.b.copy(); bst_pre = self.bst.copy()
        xs, L = self._sigma()
        zs = self._z(q_meas, xs)
        zbar = (self.wM[:, None] * zs).sum(axis=0)
        S0 = np.zeros((3, 3)); Pxz = np.zeros((N, 3))
        for i in range(2 * N + 1):
            dz = zs[i] - zbar
            S0 += self.wC[i] * np.outer(dz, dz)
            Pxz += self.wC[i] * np.outer(xs[i] - xs[0], dz)
        R0 = np.diag(self.r_diag); S = S0 + R0
        nis = float(zbar @ np.linalg.solve(S, zbar))
        if self.record:
            self.rec.update({"u_xs": xs.copy(), "u_L": L.copy(), "u_z": zs.copy(),
                             "u_zbar": zbar.copy(), "u_S0": S0.copy(),
                             "u_S": S.copy(), "u_Pxz": Pxz.copy(),
                             "u_R0": R0.copy(), "u_nis": nis})
        self.last = {"P_pre": P_pre, "L": L, "z": zs.copy(), "zbar": zbar.copy(),
                     "S0": S0.copy(), "S": S.copy(), "Pxz": Pxz.copy(),
                     "q_pre": q_pre.copy(), "nis": nis,
                     "hard": False, "bias_gated": False, "huber_w": 1.0,
                     "reset": False, "coast": self.coast,
                     "traceP": float(np.trace(P_pre)), "Knorm": 0.0}
        if nis > self.gate * self.gate:
            self.streak += 1; self.n_rejects += 1
            mag = float(np.linalg.norm(zbar)); pn = float(np.linalg.norm(self.prev_reject))
            agree_tol = self.reset_c_tol * max(mag, pn)
            agrees = (self.streak > 1) and (float(np.linalg.norm(zbar - self.prev_reject)) < agree_tol)
            self.consistent = self.consistent + 1 if agrees else 0
            self.prev_reject = zbar.copy(); self.last["hard"] = True
            if self.record:
                self.rec.update({"u_q_pre": q_pre.copy(), "u_b_pre": b_pre.copy(),
                                 "u_bst_pre": bst_pre.copy(), "u_P_pre": P_pre.copy(),
                                 "u_hard": True, "u_w": 1.0, "u_bias": False,
                                 "u_dx": None, "u_K": None, "u_Seff": None})
            if (self.streak > self.reset_after or
                    (self.reset_c_after > 0 and self.consistent >= self.reset_c_after)):
                self.q = qnorm(q_meas); self.b = np.zeros(3, dtype=self.dt)
                self.bst = np.zeros(3, dtype=self.dt); self.Pmat = np.zeros((N, N), dtype=self.dt)
                self.Pmat[0:3, 0:3] = self.p0_att * np.eye(3)
                self.Pmat[3:6, 3:6] = self.p0_bias * np.eye(3)
                self.Pmat[6:9, 6:9] = self.p0_st * np.eye(3)
                self.r_diag = np.full(3, sigma * sigma); self.streak = 0; self.consistent = 0
                self.prev_reject = np.zeros(3); self.n_resets += 1; self.last["reset"] = True
            self.last["q_upd"] = self.q.copy(); self.last["P_upd"] = self.Pmat.copy()
            if self.record:
                self.rec.update({"u_q_post": self.q.copy(), "u_b_post": self.b.copy(),
                                 "u_bst_post": self.bst.copy(), "u_P_post": self.Pmat.copy(),
                                 "u_r_post": self.r_diag.copy(),
                                 "u_reset": bool(self.last.get("reset", False))})
            self.last["traceP"] = float(np.trace(self.Pmat)); return
        self.streak = 0; self.consistent = 0; self.prev_reject = np.zeros(3)
        w = 1.0
        if self.huber > 0 and nis > self.huber * self.huber:
            w = max(min(self.huber / np.sqrt(nis), 1.0), 1e-6)
        Seff = S0 + R0 / (w * w)
        K = Pxz @ np.linalg.inv(Seff); dx = -K @ zbar
        bias_gated = bool(self.gate_bias > 0 and nis > self.gate_bias * self.gate_bias)
        if bias_gated:
            dx[3:6] = 0.0
        self.q = qnorm(qmul(self.q, q_from_rotvec(dx[0:3])))
        self.b = self.b + dx[3:6]; self.bst = self.bst + dx[6:9]
        Pn = self.Pmat - K @ Seff @ K.T
        self.Pmat = 0.5 * (Pn + Pn.T)
        if self.record:
            self.rec.update({"u_q_pre": q_pre.copy(), "u_b_pre": b_pre.copy(),
                             "u_bst_pre": bst_pre.copy(), "u_P_pre": P_pre.copy(),
                             "u_hard": False, "u_w": w, "u_bias": bias_gated,
                             "u_dx": dx.copy(), "u_K": K.copy(), "u_Seff": Seff.copy(),
                             "u_q_upd": self.q.copy(), "u_b_upd": self.b.copy(),
                             "u_bst_upd": self.bst.copy(), "u_P_upd": self.Pmat.copy(),
                             "u_q_post": self.q.copy(), "u_b_post": self.b.copy(),
                             "u_bst_post": self.bst.copy(), "u_P_post": self.Pmat.copy(),
                             "u_r_post": self.r_diag.copy(), "u_reset": False})
        self.last.update({"bias_gated": bias_gated, "huber_w": w, "K": K.copy(),
                          "Knorm": float(np.linalg.norm(K)), "dx": dx.copy(),
                          "P_upd": self.Pmat.copy(), "q_upd": self.q.copy(),
                          "b_upd": self.b.copy(), "bst_upd": self.bst.copy(),
                          "b": self.b.copy(), "bst": self.bst.copy()})
        self.last["traceP"] = float(np.trace(self.Pmat))

    def _predict(self, omega, dt):
        xs, L = self._sigma()
        phi_bar = (omega - self.b) * dt
        q_pred0 = qnorm(qmul(self.q, q_from_rotvec(phi_bar)))
        if self.record:
            self.rec.update({"p_xs": xs.copy(), "p_L": L.copy(),
                             "p_phi_bar": phi_bar.copy(), "p_q_pred0": q_pred0.copy()})
        dnew = np.zeros((2 * N + 1, N), dtype=self.dt)
        for i in range(2 * N + 1):
            phi_i = (omega - xs[i, 3:6]) * dt
            # exp(-phi_bar) exp(d_i) exp(phi_i)
            qe = qmul(qmul(q_from_rotvec(-phi_bar), q_from_rotvec(xs[i, 0:3])),
                      q_from_rotvec(phi_i))
            dnew[i, 0:3] = q_to_rotvec(qe)
            dnew[i, 3:6] = xs[i, 3:6]; dnew[i, 6:9] = xs[i, 6:9]
        dmean = (self.wM[:, None] * dnew).sum(axis=0)
        Pbar = np.zeros((N, N))
        for i in range(2 * N + 1):
            v = dnew[i] - dmean
            Pbar += self.wC[i] * np.outer(v, v)
        Pbar[0:3, 0:3] += self.gamma * self.q_gyro * dt * np.eye(3)
        Pbar[3:6, 3:6] += self.gamma * self.q_bias * dt * np.eye(3)
        Pbar[6:9, 6:9] += self.q_st * dt * np.eye(3)
        self.q = qnorm(qmul(q_pred0, q_from_rotvec(dmean[0:3])))
        self.b = dmean[3:6]; self.bst = dmean[6:9]
        self.Pmat = 0.5 * (Pbar + Pbar.T)
        self.last["P_pred"] = self.Pmat.copy()
        if self.record:
            self.rec.update({"p_dnew": dnew.copy(), "p_dmean": dmean.copy(),
                             "p_Pbar": Pbar.copy(), "p_P_pred": self.Pmat.copy(),
                             "p_q_pred": self.q.copy(), "p_b_pred": self.b.copy(),
                             "p_bst_pred": self.bst.copy()})

    def step(self, q_valid, q_meas, omega, sigma, dt):
        r_base = sigma * sigma if sigma > 0 else self.q_obs
        q_valid = bool(q_valid)
        if self.record:
            self.rec = {
                "s_q_in": self.q.copy(), "s_b_in": self.b.copy(),
                "s_bst_in": self.bst.copy(), "s_P_in": self.Pmat.copy(),
                "s_init_in": bool(self.init), "s_coast_in": int(self.coast),
                "s_r_in": None if self.r_diag is None else self.r_diag.copy(),
                "s_valid": q_valid, "s_first": bool((not self.init) and q_valid),
                "s_update": bool(self.init and q_valid), "s_coast": False,
                "c_P_pre": self.Pmat.copy(), "c_P_post": self.Pmat.copy()}
        if not self.init:
            if q_valid:
                self.q = qnorm(np.asarray(q_meas, dtype=self.dt))
                self.b = np.zeros(3, dtype=self.dt); self.bst = np.zeros(3, dtype=self.dt)
                self.Pmat = np.zeros((N, N), dtype=self.dt)
                self.Pmat[0:3, 0:3] = self.p0_att * np.eye(3)
                self.Pmat[3:6, 3:6] = self.p0_bias * np.eye(3)
                self.Pmat[6:9, 6:9] = self.p0_st * np.eye(3)
                self.r_diag = np.full(3, r_base); self.init = True; self.coast = 0
        elif q_valid:
            self._update(q_meas, sigma)
        def _coast_block():
            if self.init and not q_valid:
                self.coast += 1
                if self.coast <= self.coast_cap and self.coast_inflate > 1.0:
                    self.Pmat[0:3, 0:3] *= self.coast_inflate
                    self.Pmat[3:6, 3:6] *= self.coast_inflate
                    self.Pmat = 0.5 * (self.Pmat + self.Pmat.T)
                    if self.record:
                        self.rec["s_coast"] = True
            elif q_valid:
                self.coast = 0
            if self.record:
                self.rec["c_P_post"] = self.Pmat.copy()
                self.rec["c_coast_out"] = int(self.coast)

        if self.coast_after:
            if self.init:
                self._predict(omega, dt)
            _coast_block()
        else:
            _coast_block()
            if self.init:
                self._predict(omega, dt)
        if self.dt is np.float32:
            self.q = np.asarray(self.q, dtype=np.float32)
            self.b = np.asarray(self.b, dtype=np.float32)
            self.bst = np.asarray(self.bst, dtype=np.float32)
            self.Pmat = np.asarray(self.Pmat, dtype=np.float32)
        if self.record:
            self.rec.update({
                "s_q_out": self.q.copy(), "s_b_out": self.b.copy(),
                "s_bst_out": self.bst.copy(), "s_P_out": self.Pmat.copy(),
                "s_init_out": bool(self.init),
                "s_r_out": None if self.r_diag is None else self.r_diag.copy()})
        return self.q