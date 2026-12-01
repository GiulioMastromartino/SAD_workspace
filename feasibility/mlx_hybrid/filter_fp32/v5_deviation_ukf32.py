#!/usr/bin/env python3
"""Strict all-fp32 NumPy V5 deviation-form UKF.

Every array and every scalar constant is np.float32 at every stage.  The
scaled-UKF weights are computed once in fp64 and cast to fp32.  `_chk` fails
on any value whose dtype is not float32; it is called at every stage
boundary.  This is the "true fp32" reference for the fp32 matrix: the
existing DevUKF(dtype=np.float32) keeps weights, zbar, S0/Pxz, S/K and dx in
float64.

State and equations mirror v5_deviation_ukf.DevUKF (which mirrors the C++
step_impl<1> and, for the coast, the NumPy/C++ block scale).
"""
import numpy as np

N = 9

F32 = np.float32


def _chk(*vals):
    for v in vals:
        if v is None:
            continue
        a = np.asarray(v)
        if a.dtype != np.float32:
            raise AssertionError("non-fp32 intermediate: dtype %s shape %s"
                                 % (a.dtype, a.shape))
    return vals[0] if len(vals) == 1 else vals


def qmul(a, b):
    a0, a1, a2, a3 = a[0], a[1], a[2], a[3]
    b0, b1, b2, b3 = b[0], b[1], b[2], b[3]
    out = np.array([a3 * b0 + a0 * b3 + a1 * b2 - a2 * b1,
                    a3 * b1 - a0 * b2 + a1 * b3 + a2 * b0,
                    a3 * b2 + a0 * b1 - a1 * b0 + a2 * b3,
                    a3 * b3 - a0 * b0 - a1 * b1 - a2 * b2], dtype=np.float32)
    return _chk(out)


def qconj(q):
    return _chk(np.array([-q[0], -q[1], -q[2], q[3]], dtype=np.float32))


def qnorm(q):
    n = np.sqrt((q * q).sum(dtype=np.float32)).astype(np.float32)
    _chk(n)
    if not n > F32(1e-15):
        return np.array([0, 0, 0, 1], dtype=np.float32)
    return _chk(q / n)


def q_from_rotvec(r):
    r = _chk(np.asarray(r, dtype=np.float32))
    a2 = (r * r).sum(dtype=np.float32).astype(np.float32)
    _chk(a2)
    if a2 < F32(2.5e-3):
        s = F32(0.5) - a2 / F32(48.0) + a2 * a2 / F32(3840.0)
        c = F32(1.0) - a2 / F32(8.0) + a2 * a2 / F32(384.0)
    else:
        a = np.sqrt(a2).astype(np.float32)
        s = np.sin(F32(0.5) * a) / a
        c = np.cos(F32(0.5) * a)
    out = np.array([r[0] * s, r[1] * s, r[2] * s, c], dtype=np.float32)
    return _chk(out)


def q_to_rotvec(q):
    v = np.array(q[:3], dtype=np.float32)
    n2 = (v * v).sum(dtype=np.float32).astype(np.float32)
    _chk(n2)
    if n2 < F32(1e-28):
        return np.zeros(3, dtype=np.float32)
    w = q[3].astype(np.float32)
    if w < F32(0.0):
        v = -v
        w = -w
    if n2 < F32(1e-4):
        out = v * (F32(2.0) + (F32(2.0) / F32(3.0)) * n2 + F32(0.4) * n2 * n2)
    else:
        n = np.sqrt(n2).astype(np.float32)
        out = v * (F32(2.0) * np.arctan2(n, w) / n)
    return _chk(np.asarray(out, dtype=np.float32))


def q_to_dcm(q):
    x, y, z, w = q
    out = np.array([
        [F32(1) - F32(2) * (y * y + z * z), F32(2) * (x * y - z * w), F32(2) * (x * z + y * w)],
        [F32(2) * (x * y + z * w), F32(1) - F32(2) * (x * x + z * z), F32(2) * (y * z - x * w)],
        [F32(2) * (x * z - y * w), F32(2) * (y * z + x * w), F32(1) - F32(2) * (x * x + y * y)]],
        dtype=np.float32)
    return _chk(out)


def sym(P):
    return _chk((F32(0.5) * (P + P.T)).astype(np.float32))


def psd_clamp(P, floor=F32(1e-18)):
    S = (F32(0.5) * (P + P.T)).astype(np.float32)
    if not np.all(np.isfinite(S)):
        return np.eye(N, dtype=np.float32) * np.float32(floor)
    ev, E = np.linalg.eigh(S)
    if np.any(~np.isfinite(ev)) or np.any(ev < floor):
        ev = np.maximum(np.where(np.isfinite(ev), ev, floor), floor).astype(np.float32)
        return _chk((E @ np.diag(ev) @ E.T).astype(np.float32))
    return _chk(S)


class DevUKF32:
    def __init__(self, P):
        # weights in fp64, cast ONCE (the only fp64 computation in the class)
        a = float(P["alpha"]); b = float(P["beta"]); k = float(P["kappa"])
        lam = a * a * (N + k) - N
        c = N + lam
        wM = np.full(2 * N + 1, 1.0 / (2.0 * c))
        wC = wM.copy()
        wM[0] = lam / c
        wC[0] = wM[0] + (1.0 - a * a + b)
        self.wM = wM.astype(np.float32)
        self.wC = wC.astype(np.float32)
        self.sqrtc = np.float32(np.sqrt(c))
        _chk(self.wM, self.wC, self.sqrtc)
        self.alpha = np.float32(a); self.beta = np.float32(b)
        self.kappa = np.float32(k)
        self.gamma = np.float32(P["gamma"]); self.q_obs = np.float32(P["q_obs"])
        self.q_gyro = np.float32(P["q_gyro"]); self.q_bias = np.float32(P["q_bias"])
        self.q_st = np.float32(P["q_st"])
        self.p0_att = np.float32(P["p0_att"]); self.p0_bias = np.float32(P["p0_bias"])
        self.p0_st = np.float32(P["p0_st"])
        self.gate = np.float32(P["gate_sigma"]); self.gate_bias = np.float32(P["gate_bias_sigma"])
        self.huber = np.float32(P["huber"])
        self.coast_inflate = np.float32(P.get("coast_inflate", 1.05))
        self.coast_cap = int(P.get("coast_cap", 50))
        self.reset_after = int(P.get("reset_after", 10))
        self.reset_c_after = int(P.get("reset_consistent_after", 3))
        self.reset_c_tol = np.float32(P.get("reset_consistent_tol", 0.25))
        _chk(self.alpha, self.beta, self.kappa, self.gamma, self.q_obs,
             self.q_gyro, self.q_bias, self.q_st, self.p0_att, self.p0_bias,
             self.p0_st, self.gate, self.gate_bias, self.huber,
             self.coast_inflate, self.reset_c_tol)
        self.P0 = np.zeros((N, N), dtype=np.float32)
        self.P0[0:3, 0:3] = self.p0_att * np.eye(3, dtype=np.float32)
        self.P0[3:6, 3:6] = self.p0_bias * np.eye(3, dtype=np.float32)
        self.P0[6:9, 6:9] = self.p0_st * np.eye(3, dtype=np.float32)
        _chk(self.P0)
        self.q = np.array([0, 0, 0, 1], dtype=np.float32)
        self.b = np.zeros(3, dtype=np.float32)
        self.bst = np.zeros(3, dtype=np.float32)
        self.Pmat = np.zeros((N, N), dtype=np.float32)
        self.init = False
        self.r_diag = None
        self.coast = 0; self.streak = 0; self.consistent = 0
        self.prev_reject = np.zeros(3, dtype=np.float32)
        self.n_rejects = 0; self.n_resets = 0
        self.last = {}
        self.rec = {}

    def _sigma(self):
        P = sym(self.Pmat)
        try:
            L = np.linalg.cholesky(P)
        except np.linalg.LinAlgError:
            L = np.linalg.cholesky(psd_clamp(P))
        L = _chk(np.asarray(L))   # numpy keeps float32; a float64 here fails
        x0 = np.zeros(N, dtype=np.float32)
        x0[3:6] = self.b; x0[6:9] = self.bst
        xs = np.zeros((2 * N + 1, N), dtype=np.float32)
        xs[0] = x0
        for i in range(N):
            xs[1 + i] = x0 + self.sqrtc * L[:, i]
            xs[1 + N + i] = x0 - self.sqrtc * L[:, i]
        _chk(xs, L)
        return xs, L

    def _z(self, q_meas, xs):
        qm = _chk(np.asarray(q_meas, dtype=np.float32))
        r = qmul(qm, qconj(self.q))
        R = q_to_dcm(self.q)
        z = np.zeros((2 * N + 1, 3), dtype=np.float32)
        for i in range(2 * N + 1):
            qe = qmul(q_from_rotvec(R @ xs[i, 6:9]),
                      q_from_rotvec(-(R @ xs[i, 0:3])))
            z[i] = q_to_rotvec(qmul(r, qe))
        _chk(z)
        return z

    def _update(self, q_meas, sigma):
        q_pre = self.q.copy(); P_pre = self.Pmat.copy()
        b_pre = self.b.copy(); bst_pre = self.bst.copy()
        xs, L = self._sigma()
        zs = self._z(q_meas, xs)
        zbar = (self.wM[:, None] * zs).sum(axis=0, dtype=np.float32)
        _chk(zbar)
        S0 = np.zeros((3, 3), dtype=np.float32)
        Pxz = np.zeros((N, 3), dtype=np.float32)
        for i in range(2 * N + 1):
            dz = _chk(zs[i] - zbar)
            t0 = _chk((self.wC[i] * np.outer(dz, dz)).astype(np.float32))
            t1 = _chk((self.wC[i] * np.outer(xs[i] - xs[0], dz)).astype(np.float32))
            S0 = _chk((S0 + t0).astype(np.float32))
            Pxz = _chk((Pxz + t1).astype(np.float32))
        S0 = _chk(S0); Pxz = _chk(Pxz)
        R0 = np.diag(self.r_diag).astype(np.float32)
        S = _chk((S0 + R0).astype(np.float32))
        nis = _chk((zbar @ np.linalg.solve(S, zbar)).astype(np.float32))
        self.last = {"P_pre": P_pre, "L": L, "xs": xs.copy(),
                     "z": zs.copy(), "zbar": zbar.copy(),
                     "S0": S0.copy(), "S": S.copy(), "Pxz": Pxz.copy(),
                     "q_pre": q_pre.copy(), "nis": float(nis),
                     "hard": False, "bias_gated": False, "huber_w": 1.0,
                     "reset": False, "coast": self.coast,
                     "traceP": float(np.trace(P_pre)), "Knorm": 0.0}
        if nis > self.gate * self.gate:
            self.streak += 1; self.n_rejects += 1
            mag = np.sqrt((zbar * zbar).sum(dtype=np.float32)).astype(np.float32)
            pn = np.sqrt((self.prev_reject * self.prev_reject).sum(dtype=np.float32)).astype(np.float32)
            agree_tol = self.reset_c_tol * max(mag, pn)
            dp = np.sqrt(((zbar - self.prev_reject) ** 2).sum(dtype=np.float32)).astype(np.float32)
            agrees = (self.streak > 1) and (dp < agree_tol)
            self.consistent = self.consistent + 1 if agrees else 0
            self.prev_reject = zbar.copy(); self.last["hard"] = True
            if (self.streak > self.reset_after or
                    (self.reset_c_after > 0 and self.consistent >= self.reset_c_after)):
                self.q = qnorm(q_meas); self.b = np.zeros(3, dtype=np.float32)
                self.bst = np.zeros(3, dtype=np.float32); self.Pmat = self.P0.copy()
                self.r_diag = np.full(3, sigma * sigma, dtype=np.float32)
                self.streak = 0; self.consistent = 0
                self.prev_reject = np.zeros(3, dtype=np.float32)
                self.n_resets += 1; self.last["reset"] = True
            self.last["q_upd"] = self.q.copy(); self.last["P_upd"] = self.Pmat.copy()
            self.last["traceP"] = float(np.trace(self.Pmat))
            _chk(self.q, self.b, self.bst, self.Pmat, self.r_diag)
            return
        self.streak = 0; self.consistent = 0
        self.prev_reject = np.zeros(3, dtype=np.float32)
        w = np.float32(1.0)
        if self.huber > 0 and nis > self.huber * self.huber:
            w = np.clip(self.huber / np.sqrt(nis), F32(1e-6), F32(1.0)).astype(np.float32)
        _chk(w)
        Seff = _chk((S0 + R0 / (w * w)).astype(np.float32))
        K = _chk((Pxz @ np.linalg.inv(Seff)).astype(np.float32))
        dx = _chk((-K @ zbar).astype(np.float32))
        bias_gated = bool(self.gate_bias > 0 and nis > self.gate_bias * self.gate_bias)
        if bias_gated:
            dx = dx.copy(); dx[3:6] = F32(0.0)
        self.q = qnorm(qmul(self.q, q_from_rotvec(dx[0:3])))
        self.b = _chk((self.b + dx[3:6]).astype(np.float32))
        self.bst = _chk((self.bst + dx[6:9]).astype(np.float32))
        Pn = _chk((self.Pmat - K @ Seff @ K.T).astype(np.float32))
        self.Pmat = sym(Pn)
        self.last.update({"bias_gated": bias_gated, "huber_w": float(w), "K": K.copy(),
                          "Knorm": float(np.linalg.norm(K)), "dx": dx.copy(),
                          "P_upd": self.Pmat.copy(), "q_upd": self.q.copy(),
                          "b_upd": self.b.copy(), "bst_upd": self.bst.copy(),
                          "b": self.b.copy(), "bst": self.bst.copy()})
        self.last["traceP"] = float(np.trace(self.Pmat))
        _chk(self.q, self.b, self.bst, self.Pmat, self.q, dx, K, Seff)

    def _predict(self, omega, dt):
        om = _chk(np.asarray(omega, dtype=np.float32))
        dt = _chk(np.float32(dt))
        xs, L = self._sigma()
        phi_bar = _chk(((om - self.b) * dt).astype(np.float32))
        q_pred0 = qnorm(qmul(self.q, q_from_rotvec(phi_bar)))
        dnew = np.zeros((2 * N + 1, N), dtype=np.float32)
        for i in range(2 * N + 1):
            phi_i = _chk(((om - xs[i, 3:6]) * dt).astype(np.float32))
            qe = qmul(qmul(q_from_rotvec(-phi_bar), q_from_rotvec(xs[i, 0:3])),
                      q_from_rotvec(phi_i))
            dnew[i, 0:3] = q_to_rotvec(qe)
            dnew[i, 3:6] = xs[i, 3:6]; dnew[i, 6:9] = xs[i, 6:9]
        _chk(dnew)
        dmean = (self.wM[:, None] * dnew).sum(axis=0, dtype=np.float32)
        _chk(dmean)
        Pbar = np.zeros((N, N), dtype=np.float32)
        for i in range(2 * N + 1):
            v = _chk(dnew[i] - dmean)
            t = _chk((self.wC[i] * np.outer(v, v)).astype(np.float32))
            Pbar = _chk((Pbar + t).astype(np.float32))
        Pbar = _chk(Pbar)
        var_att = _chk((self.gamma * self.q_gyro * dt).astype(np.float32))
        var_slow = _chk((self.gamma * self.q_bias * dt).astype(np.float32))
        var_st = _chk((self.q_st * dt).astype(np.float32))
        Pbar[0:3, 0:3] = _chk((Pbar[0:3, 0:3] + var_att * np.eye(3, dtype=np.float32)).astype(np.float32))
        Pbar[3:6, 3:6] = _chk((Pbar[3:6, 3:6] + var_slow * np.eye(3, dtype=np.float32)).astype(np.float32))
        Pbar[6:9, 6:9] = _chk((Pbar[6:9, 6:9] + var_st * np.eye(3, dtype=np.float32)).astype(np.float32))
        self.q = qnorm(qmul(q_pred0, q_from_rotvec(dmean[0:3])))
        self.b = _chk(dmean[3:6].copy())
        self.bst = _chk(dmean[6:9].copy())
        self.Pmat = sym(Pbar)
        self.last["P_pred"] = self.Pmat.copy()
        _chk(self.q, self.b, self.bst, self.Pmat, Pbar, dmean, dnew)

    def step(self, q_valid, q_meas, omega, sigma, dt):
        q_valid = bool(q_valid)
        sig = _chk(np.float32(sigma))
        r_base = np.float32(sig * sig) if sig > 0 else self.q_obs
        _chk(r_base)
        if not self.init:
            if q_valid:
                self.q = qnorm(np.asarray(q_meas, dtype=np.float32))
                self.b = np.zeros(3, dtype=np.float32)
                self.bst = np.zeros(3, dtype=np.float32)
                self.Pmat = self.P0.copy()
                self.r_diag = np.full(3, r_base, dtype=np.float32)
                self.init = True; self.coast = 0
                _chk(self.q, self.b, self.bst, self.Pmat, self.r_diag)
        elif q_valid:
            self._update(q_meas, sig)
        if self.init and not q_valid:
            self.coast += 1
            if self.coast <= self.coast_cap and self.coast_inflate > 1.0:
                self.Pmat[0:3, 0:3] *= self.coast_inflate
                self.Pmat[3:6, 3:6] *= self.coast_inflate
                self.Pmat = sym(self.Pmat)
        elif q_valid:
            self.coast = 0
        if self.init:
            self._predict(omega, dt)
        _chk(self.q, self.b, self.bst, self.Pmat, self.r_diag)
        return self.q