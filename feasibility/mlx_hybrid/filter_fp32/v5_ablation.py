#!/usr/bin/env python3
"""Step 2: stage-switchable NumPy V5 for the fp32 ablation.

One implementation, one dtype switch per stage.  A stage's dtype means: its
inputs are cast to that dtype, the stage is computed there, and its outputs
carry that dtype; the next stage casts as needed.  Endpoints are calibrated
against the production ports: ALL64 vs DevUKF fp64 and the MLX fp64 Gate P
reference, ALL32 vs DevUKF32 (strict all-fp32).

Stages: inputs, const, chol, sigma, dev (sigma-point quaternion deviations),
z (absolute residual), zbar, center (z_i-z_0 / xs-x0), S0, Pxz, sinvk
(S assembly, inverse, K), dx, pupd, sym, qbar (q/b/bst update and predict
state), ppre (predict means and Q), coast, state (storage between steps).
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "Python"))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "Python", "SAD_Project", "python"))

import mlx.core  # noqa: F401,E402
from target_config import target_bp  # noqa: E402
from mission_lanes import make_mission_lanes  # noqa: E402
from qraukf_port import params_from_bp  # noqa: E402

N = 9
STAGES = ("inputs", "const", "chol", "sigma", "dev", "z", "zbar", "center",
          "S0", "Pxz", "sinvk", "dx", "pupd", "sym", "qbar", "ppre", "coast",
          "state")


def qmul(a, b):
    dt = np.result_type(a, b)
    a0, a1, a2, a3 = a[0], a[1], a[2], a[3]
    b0, b1, b2, b3 = b[0], b[1], b[2], b[3]
    return np.array([a3*b0 + a0*b3 + a1*b2 - a2*b1,
                     a3*b1 - a0*b2 + a1*b3 + a2*b0,
                     a3*b2 + a0*b1 - a1*b0 + a2*b3,
                     a3*b3 - a0*b0 - a1*b1 - a2*b2], dtype=dt)


def qconj(q):
    return np.array([-q[0], -q[1], -q[2], q[3]], dtype=q.dtype)


def qnorm(q):
    n = np.sqrt((q * q).sum(dtype=q.dtype)).astype(q.dtype)
    if not n > np.asarray(1e-15, q.dtype):
        return np.array([0, 0, 0, 1], dtype=q.dtype)
    return (q / n).astype(q.dtype)


def q_from_rotvec(r):
    r = np.asarray(r)
    dt = r.dtype
    a2 = (r * r).sum(dtype=dt).astype(dt)
    if a2 < np.asarray(2.5e-3, dt):
        s = np.asarray(0.5, dt) - a2 / np.asarray(48.0, dt) + a2 * a2 / np.asarray(3840.0, dt)
        c = np.asarray(1.0, dt) - a2 / np.asarray(8.0, dt) + a2 * a2 / np.asarray(384.0, dt)
    else:
        a = np.sqrt(a2).astype(dt)
        s = np.sin(np.asarray(0.5, dt) * a) / a
        c = np.cos(np.asarray(0.5, dt) * a)
    return np.array([r[0]*s, r[1]*s, r[2]*s, c], dtype=dt)


def q_to_rotvec(q):
    dt = q.dtype
    v = np.array(q[:3], dtype=dt)
    n2 = (v * v).sum(dtype=dt).astype(dt)
    if n2 < np.asarray(1e-28, dt):
        return np.zeros(3, dtype=dt)
    w = q[3].astype(dt)
    if w < np.asarray(0.0, dt):
        v = -v; w = -w
    if n2 < np.asarray(1e-4, dt):
        out = v * (np.asarray(2.0, dt) + np.asarray(2.0/3.0, dt) * n2 +
                   np.asarray(0.4, dt) * n2 * n2)
    else:
        n = np.sqrt(n2).astype(dt)
        out = v * (np.asarray(2.0, dt) * np.arctan2(n, w) / n)
    return np.asarray(out, dtype=dt)


def dcm(q):
    dt = q.dtype
    x, y, z, w = q
    return np.array([
        [1 - 2*(y*y + z*z), 2*(x*y - z*w), 2*(x*z + y*w)],
        [2*(x*y + z*w), 1 - 2*(x*x + z*z), 2*(y*z - x*w)],
        [2*(x*z - y*w), 2*(y*z + x*w), 1 - 2*(x*x + y*y)]], dtype=dt)


def sym(P):
    return (np.asarray(0.5, P.dtype) * (P + P.T)).astype(P.dtype)


class AblUKF:
    def __init__(self, P, f64_stages):
        f64 = set(f64_stages)
        self.D = {s: (np.float64 if s in f64 else np.float32) for s in STAGES}
        dt = self.D["const"]
        a = float(P["alpha"]); b = float(P["beta"]); k = float(P["kappa"])
        lam = a*a*(N + k) - N; c = N + lam
        wM = np.full(2*N + 1, 1.0/(2.0*c)); wC = wM.copy()
        wM[0] = lam/c; wC[0] = wM[0] + (1.0 - a*a + b)
        self.wM = wM.astype(dt); self.wC = wC.astype(dt)
        self.sqrtc = np.asarray(np.sqrt(c), dt)
        self.gamma = np.asarray(P["gamma"], dt); self.q_obs = np.asarray(P["q_obs"], dt)
        self.q_gyro = np.asarray(P["q_gyro"], dt); self.q_bias = np.asarray(P["q_bias"], dt)
        self.q_st = np.asarray(P["q_st"], dt)
        self.p0_att = np.asarray(P["p0_att"], dt); self.p0_bias = np.asarray(P["p0_bias"], dt)
        self.p0_st = np.asarray(P["p0_st"], dt)
        self.gate = np.asarray(P["gate_sigma"], dt)
        self.gate_bias = np.asarray(P["gate_bias_sigma"], dt)
        self.huber = np.asarray(P["huber"], dt)
        self.coast_inflate = np.asarray(P.get("coast_inflate", 1.05), dt)
        self.coast_cap = int(P.get("coast_cap", 50))
        self.reset_after = int(P.get("reset_after", 10))
        self.reset_c_after = int(P.get("reset_consistent_after", 3))
        self.reset_c_tol = np.asarray(P.get("reset_consistent_tol", 0.25), dt)
        self.P0 = np.zeros((N, N), dtype=self.D["state"])
        self.P0[0:3, 0:3] = self.p0_att * np.eye(3, dtype=dt)
        self.P0[3:6, 3:6] = self.p0_bias * np.eye(3, dtype=dt)
        self.P0[6:9, 6:9] = self.p0_st * np.eye(3, dtype=dt)
        self.P0 = self.P0.astype(self.D["state"])
        self.q = np.array([0, 0, 0, 1], dtype=self.D["state"])
        self.b = np.zeros(3, dtype=self.D["state"])
        self.bst = np.zeros(3, dtype=self.D["state"])
        self.Pmat = np.zeros((N, N), dtype=self.D["state"])
        self.r_diag = np.zeros(3, dtype=self.D["state"])
        self.init = False
        self.coast = 0; self.streak = 0; self.consistent = 0
        self.prev_reject = np.zeros(3, dtype=self.D["state"])
        self.last = {}

    def c(self, stage, x):
        return np.asarray(x, dtype=self.D[stage])

    def _sigma(self):
        P = sym(self.c("chol", self.Pmat))
        try:
            L = np.linalg.cholesky(P)
        except np.linalg.LinAlgError:
            ev, E = np.linalg.eigh(P)
            fl = max(1e-18, 1e-12 * float(np.trace(P)))
            ev = np.maximum(ev, fl)
            Pc = (E * ev) @ E.T
            Pc = 0.5 * (Pc + Pc.T)
            try:
                L = np.linalg.cholesky(Pc)
            except np.linalg.LinAlgError:
                L = np.diag(np.sqrt(np.maximum(np.diag(Pc), fl)))
                L = np.asarray(L, dtype=P.dtype)
        L = self.c("chol", L)
        x0 = np.zeros(N, dtype=self.D["sigma"])
        x0[3:6] = self.c("sigma", self.b); x0[6:9] = self.c("sigma", self.bst)
        xs = np.zeros((2*N + 1, N), dtype=self.D["sigma"])
        xs[0] = x0
        sc = self.c("sigma", self.sqrtc)
        Ls = self.c("sigma", L)
        for i in range(N):
            xs[1 + i] = x0 + sc * Ls[:, i]
            xs[1 + N + i] = x0 - sc * Ls[:, i]
        return xs, L

    def _z(self, q_meas, xs):
        qm = self.c("z", q_meas)
        qv = self.c("z", self.q)
        r = qmul(qm, qconj(qv))
        R = dcm(self.c("dev", self.q))
        z = np.zeros((2*N + 1, 3), dtype=self.D["z"])
        for i in range(2*N + 1):
            bst_i = self.c("dev", xs[i, 6:9])
            d_i = self.c("dev", xs[i, 0:3])
            qe = qmul(q_from_rotvec(self.c("dev", R @ bst_i)),
                      q_from_rotvec(self.c("dev", -(R @ d_i))))
            z[i] = q_to_rotvec(qmul(r, self.c("z", qe)))
        return z

    def _update(self, q_meas, sigma):
        xs, L = self._sigma()
        z = self._z(q_meas, xs)
        wM = self.c("zbar", self.wM)
        zbar = (wM[:, None] * self.c("zbar", z)).sum(axis=0, dtype=self.D["zbar"])
        dz = self.c("center", z) - self.c("center", zbar)[None, :]
        xdev = self.c("center", xs) - self.c("center", xs[0])[None, :]
        wC0 = self.c("S0", self.wC)
        S0 = np.zeros((3, 3), dtype=self.D["S0"])
        for i in range(2*N + 1):
            d = self.c("S0", dz[i])
            S0 = (S0 + wC0[i] * np.outer(d, d)).astype(self.D["S0"])
        wC1 = self.c("Pxz", self.wC)
        Pxz = np.zeros((N, 3), dtype=self.D["Pxz"])
        for i in range(2*N + 1):
            t = wC1[i] * np.outer(self.c("Pxz", xdev[i]), self.c("Pxz", dz[i]))
            Pxz = (Pxz + t).astype(self.D["Pxz"])
        r = self.c("sinvk", self.r_diag)
        R0 = np.diag(r).astype(self.D["sinvk"])
        S = (self.c("sinvk", S0) + R0).astype(self.D["sinvk"])
        zv = self.c("sinvk", zbar)
        nis = np.asarray(zv @ np.linalg.solve(S, zv), self.D["sinvk"])
        hard = bool(nis > self.c("sinvk", self.gate) ** 2)
        self.last = {"zbar": zbar.copy(), "S": S.copy(), "K": None,
                     "P_pre": self.Pmat.copy(), "q_pre": self.q.copy(),
                     "hard": hard, "reset": False, "bias": False, "nis": float(nis)}
        if hard:
            self.streak += 1
            mag = np.sqrt((zv * zv).sum(dtype=self.D["sinvk"]))
            pn = np.sqrt((self.c("sinvk", self.prev_reject) ** 2).sum(dtype=self.D["sinvk"]))
            dp = np.sqrt(((zv - self.c("sinvk", self.prev_reject)) ** 2).sum(dtype=self.D["sinvk"]))
            agrees = self.streak > 1 and dp < self.reset_c_tol * max(mag, pn)
            self.consistent = self.consistent + 1 if agrees else 0
            self.prev_reject = self.c("state", zbar)
            if (self.streak > self.reset_after or
                    (self.reset_c_after > 0 and self.consistent >= self.reset_c_after)):
                self.q = qnorm(self.c("state", q_meas))
                self.b = np.zeros(3, dtype=self.D["state"])
                self.bst = np.zeros(3, dtype=self.D["state"])
                self.Pmat = self.P0.copy()
                self.r_diag = np.full(3, self.c("state", sigma * sigma), dtype=self.D["state"])
                self.streak = 0; self.consistent = 0
                self.prev_reject = np.zeros(3, dtype=self.D["state"])
                self.last["reset"] = True
            return
        self.streak = 0; self.consistent = 0
        self.prev_reject = np.zeros(3, dtype=self.D["state"])
        w = np.asarray(1.0, self.D["sinvk"])
        if self.huber > 0 and nis > self.huber ** 2:
            w = np.clip(self.huber / np.sqrt(nis), np.asarray(1e-6, self.D["sinvk"]),
                        np.asarray(1.0, self.D["sinvk"])).astype(self.D["sinvk"])
        Seff = (self.c("sinvk", S0) + R0 / (w * w)).astype(self.D["sinvk"])
        K = np.asarray(self.c("sinvk", Pxz) @ np.linalg.inv(Seff), self.D["sinvk"])
        dx = np.asarray(-self.c("dx", K) @ self.c("dx", zbar), self.D["dx"])
        bias = bool(self.gate_bias > 0 and nis > self.gate_bias ** 2)
        if bias:
            dx = dx.copy(); dx[3:6] = np.asarray(0.0, self.D["dx"])
        qd = self.D["qbar"]
        self.q = qnorm(qmul(self.c("qbar", self.q), q_from_rotvec(self.c("qbar", dx[0:3]))))
        self.b = (self.c("qbar", self.b) + self.c("qbar", dx[3:6])).astype(qd)
        self.bst = (self.c("qbar", self.bst) + self.c("qbar", dx[6:9])).astype(qd)
        Pn = self.c("pupd", self.Pmat) - self.c("pupd", K) @ self.c("pupd", Seff) @ self.c("pupd", K).T
        self.Pmat = sym(self.c("sym", Pn))
        self.last.update({"K": K.copy(), "bias": bias, "dx": dx.copy()})

    def _predict(self, omega, dt):
        xs, L = self._sigma()
        qd = self.D["qbar"]
        om = self.c("qbar", omega); d = self.c("qbar", dt)
        phi_bar = ((om - self.c("qbar", self.b)) * d).astype(qd)
        q_pred0 = qnorm(qmul(self.c("qbar", self.q), q_from_rotvec(phi_bar)))
        dnew = np.zeros((2*N + 1, N), dtype=self.D["dev"])
        for i in range(2*N + 1):
            phi_i = ((om - self.c("qbar", xs[i, 3:6])) * d).astype(qd)
            qe = qmul(qmul(q_from_rotvec(-phi_bar), q_from_rotvec(self.c("dev", xs[i, 0:3]))),
                      q_from_rotvec(phi_i))
            dnew[i, 0:3] = q_to_rotvec(self.c("dev", qe))
            dnew[i, 3:6] = self.c("dev", xs[i, 3:6]); dnew[i, 6:9] = self.c("dev", xs[i, 6:9])
        wM = self.c("ppre", self.wM)
        dmean = (wM[:, None] * self.c("ppre", dnew)).sum(axis=0, dtype=self.D["ppre"])
        Pbar = np.zeros((N, N), dtype=self.D["ppre"])
        wC = self.c("ppre", self.wC)
        for i in range(2*N + 1):
            v = self.c("ppre", dnew[i]) - dmean
            Pbar = (Pbar + wC[i] * np.outer(v, v)).astype(self.D["ppre"])
        va = np.asarray(self.c("ppre", self.gamma) * self.c("ppre", self.q_gyro) * self.c("ppre", dt), self.D["ppre"])
        vs = np.asarray(self.c("ppre", self.gamma) * self.c("ppre", self.q_bias) * self.c("ppre", dt), self.D["ppre"])
        vt = np.asarray(self.c("ppre", self.q_st) * self.c("ppre", dt), self.D["ppre"])
        Pbar[0:3, 0:3] += va * np.eye(3, dtype=self.D["ppre"])
        Pbar[3:6, 3:6] += vs * np.eye(3, dtype=self.D["ppre"])
        Pbar[6:9, 6:9] += vt * np.eye(3, dtype=self.D["ppre"])
        self.q = qnorm(qmul(q_pred0, q_from_rotvec(self.c("qbar", dmean[0:3]))))
        self.b = self.c("qbar", dmean[3:6])
        self.bst = self.c("qbar", dmean[6:9])
        self.Pmat = sym(self.c("sym", Pbar))

    def step(self, q_valid, q_meas, omega, sigma, dt):
        qv = bool(q_valid)
        # inputs cast
        qm = self.c("inputs", q_meas); om = self.c("inputs", omega)
        sig = self.c("inputs", sigma); dti = self.c("inputs", dt)
        r_base = np.asarray(sig * sig, self.D["inputs"]) if sig > 0 else self.c("inputs", self.q_obs)
        if not self.init:
            if qv:
                self.q = qnorm(self.c("state", qm))
                self.b = np.zeros(3, dtype=self.D["state"])
                self.bst = np.zeros(3, dtype=self.D["state"])
                self.Pmat = self.P0.copy()
                self.r_diag = np.full(3, r_base, dtype=self.D["state"])
                self.init = True; self.coast = 0
        elif qv:
            self._update(qm, sig)
        # coast
        if self.init and not qv:
            self.coast += 1
            if self.coast <= self.coast_cap and self.coast_inflate > 1.0:
                P = self.c("coast", self.Pmat).copy()
                P[0:3, 0:3] *= self.c("coast", self.coast_inflate)
                P[3:6, 3:6] *= self.c("coast", self.coast_inflate)
                self.Pmat = sym(self.c("state", P))
        elif qv:
            self.coast = 0
        if self.init:
            self._predict(om, dti)
        # state storage
        sd = self.D["state"]
        self.q = self.c("state", self.q); self.b = self.c("state", self.b)
        self.bst = self.c("state", self.bst); self.Pmat = self.c("state", self.Pmat)
        self.r_diag = self.c("state", self.r_diag)
        return self.q


def run(flags, T, N_lanes=8, L=None, p=None):
    fs = [AblUKF(p, flags) for _ in range(N_lanes)]
    q = np.zeros((T, N_lanes, 4))
    for k in range(T):
        for i in range(N_lanes):
            fs[i].step(bool(L["st_valid"][i, k]), L["q_meas"][i, k],
                       L["omega"][i, k], L["sigma"][i, k],
                       float(L["dt_arr"][i, k]))
        q[k] = [f.q for f in fs]
    return q


def metric(q, ref, L, span, N_lanes=8):
    from phase2_mlx import dtheta_rel_deg
    d = dtheta_rel_deg(q, ref[:span])
    inits = [int(np.flatnonzero(L["st_valid"][i])[0]) for i in range(N_lanes)]
    m = np.zeros((span, N_lanes), bool)
    for i in range(N_lanes):
        m[inits[i]:, i] = True
    dv = d[:span][m]
    first = {}
    for th in (1e-4, 2.427e-4, 1e-2, 1.0):
        first["%g" % th] = [
            int(inits[i] + np.flatnonzero(d[inits[i]:span, i] > th)[0])
            if np.any(d[inits[i]:span, i] > th) else -1 for i in range(N_lanes)]
    return float(np.nanmax(dv)), float(np.sqrt(np.nanmean(dv ** 2))), first


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="sweep", choices=["sweep", "extend"])
    ap.add_argument("--span", type=int, default=3000)
    ap.add_argument("--lanes", type=int, default=8)
    a = ap.parse_args()
    L = make_mission_lanes(a.lanes, True)
    p = params_from_bp(target_bp())
    ref = np.load(os.path.join(HERE, "data", "gate_mx64_20000.npz"))["q"]
    F64 = set(STAGES)
    F32 = set()
    HYBRID = {"inputs", "const", "zbar", "center", "S0", "Pxz", "sinvk", "dx",
              "pupd", "sym", "qbar", "ppre"}
    out = {}

    def one(name, flags, span=None):
        span = span or a.span
        q = run(flags, span, a.lanes, L, p)
        mx_, rms, first = metric(q, ref, L, span, a.lanes)
        out[name] = {"f64": sorted(flags), "max_deg": mx_, "rms_deg": rms,
                     "first": first}
        print("%-28s max %.3e rms %.3e  gate-first %s"
              % (name, mx_, rms, first.get("0.0002427")), flush=True)

    one("ALL64", F64)
    one("ALL32", F32)
    one("HYBRID_model", HYBRID)
    one("c_inputs_f32_only", F64 - {"inputs"})
    one("d_z_zbar_f32_only", F64 - {"z", "zbar"})
    for s in STAGES:
        if s in HYBRID:
            one("a_hybrid_%s_f32" % s, HYBRID - {s})
    for s in STAGES:
        if s not in HYBRID:
            one("b_all32_%s_f64" % s, F32 | {s})
    json.dump(out, open(os.path.join(HERE, "v5_ablation_%d.json" % a.span), "w"), indent=1)
    print("DONE v5_ablation_%d.json" % a.span, flush=True)


if __name__ == "__main__":
    main()