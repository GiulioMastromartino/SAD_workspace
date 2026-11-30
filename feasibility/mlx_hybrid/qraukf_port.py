"""Reusable 9-state QRAUKF port (single head, IMU rate, adapt=false).

Mirrors cpp/estimation/sad_qraukf.cpp, step_impl<1>: 19 sigma points, tangent
mean, Huber + hard gate + bias gate, tracker-bias state, coast inflation.
"""
import numpy as np

N = 9


def qmul(a, b):
    x1, y1, z1, w1 = a
    x2, y2, z2, w2 = b
    return np.array([w1*x2 + x1*w2 + y1*z2 - z1*y2,
                     w1*y2 - x1*z2 + y1*w2 + z1*x2,
                     w1*z2 + x1*y2 - y1*x2 + z1*w2,
                     w1*w2 - x1*x2 - y1*y2 - z1*z2])


def qconj(q):
    return np.array([-q[0], -q[1], -q[2], q[3]])


def qnorm(q):
    n = np.linalg.norm(q)
    return q/n if n > 1e-15 else np.array([0.0, 0.0, 0.0, 1.0])


def q_from_rotvec(r):
    a2 = float(r @ r)
    if a2 < 2.5e-3:
        s = 0.5 - a2/48.0 + a2*a2/3840.0
        c = 1.0 - a2/8.0 + a2*a2/384.0
        return np.array([r[0]*s, r[1]*s, r[2]*s, c])
    a = np.sqrt(a2)
    s = np.sin(0.5*a)/a
    return np.array([r[0]*s, r[1]*s, r[2]*s, np.cos(0.5*a)])


def q_to_rotvec(q):
    v = np.array(q[:3], float)
    n2 = float(v @ v)
    if n2 < 1e-28:
        return np.zeros(3)
    w = q[3]
    if w < 0.0:
        v = -v; w = -w
    if n2 < 1e-4:
        return v*(2.0 + (2.0/3.0)*n2 + 0.4*n2*n2)
    n = np.sqrt(n2)
    return v*(2.0*np.arctan2(n, w)/n)


def psd_clamp(P, floor=1e-18):
    S = 0.5*(P+P.T)
    if not np.all(np.isfinite(S)):
        return floor*np.eye(N)
    ev, E = np.linalg.eigh(S)
    if np.any(~np.isfinite(ev)) or np.any(ev < floor):
        ev = np.maximum(np.where(np.isfinite(ev), ev, floor), floor)
        return E @ np.diag(ev) @ E.T
    return S


def build_sigma(q, b, bst, P, c):
    Ps = 0.5*(P+P.T)
    try:
        L = np.linalg.cholesky(Ps)
    except np.linalg.LinAlgError:
        Ps = psd_clamp(Ps)
        try:
            L = np.linalg.cholesky(Ps)
        except np.linalg.LinAlgError:
            L = np.linalg.cholesky(1e-12*np.eye(N))
    x0 = np.zeros(N); x0[3:6] = b; x0[6:9] = bst
    xs = np.zeros((2*N+1, N)); xs[0] = x0
    sc = np.sqrt(c)
    for i in range(N):
        xs[1+i] = x0 + sc*L[:, i]
        xs[1+N+i] = x0 - sc*L[:, i]
    qs = np.zeros((2*N+1, 4))
    for i in range(2*N+1):
        qs[i] = qnorm(qmul(q, q_from_rotvec(xs[i, 0:3])))
    return xs, qs


def mean_tangent(qs, xs, wM):
    d = np.zeros((2*N+1, N)); q0 = qs[0]
    for i in range(2*N+1):
        d[i, 0:3] = q_to_rotvec(qmul(qconj(q0), qs[i]))
        d[i, 3:6] = xs[i, 3:6]
        d[i, 6:9] = xs[i, 6:9]
    return (wM[:, None]*d).sum(axis=0), d


class QraFilter:
    def __init__(self, P):
        self.P = P
        self.alpha = P["alpha"]; self.beta = P["beta"]; self.kappa = P["kappa"]
        self.gamma = P["gamma"]; self.q_obs = P["q_obs"]
        self.q_gyro = P["q_gyro"]; self.q_bias = P["q_bias"]; self.q_st = P["q_st"]
        self.p0_att = P["p0_att"]; self.p0_bias = P["p0_bias"]; self.p0_st = P["p0_st"]
        self.gate = P["gate_sigma"]; self.gate_bias = P["gate_bias_sigma"]
        self.huber = P["huber"]; self.coast_inflate = P.get("coast_inflate", 1.05)
        self.coast_cap = P.get("coast_cap", 50); self.reset_after = P.get("reset_after", 10)
        # C++ QraUkfParams: re-anchor after this many consecutive hard rejects
        # whose innovations agree (the prediction, not the sensor, is wrong).
        self.reset_c_after = int(P.get("reset_consistent_after", 3))
        self.reset_c_tol = float(P.get("reset_consistent_tol", 0.25))
        lam = self.alpha*self.alpha*(N+self.kappa) - N
        self.c = N + lam
        self.wM = np.full(2*N+1, 1.0/(2*self.c)); self.wC = self.wM.copy()
        self.wM[0] = lam/self.c; self.wC[0] = self.wM[0] + (1.0 - self.alpha*self.alpha + self.beta)
        self.q = np.array([0.0, 0.0, 0.0, 1.0])
        self.b = np.zeros(3); self.bst = np.zeros(3)
        self.Pmat = np.zeros((N, N)); self.init = False
        self.r_diag = None; self.coast = 0; self.streak = 0
        self.consistent = 0; self.prev_reject = np.zeros(3)
        self.n_rejects = 0; self.n_resets = 0

    def copy_from(self, other):
        self.q = other.q.copy(); self.b = other.b.copy(); self.bst = other.bst.copy()
        self.Pmat = other.Pmat.copy(); self.r_diag = other.r_diag.copy()
        self.init = other.init; self.coast = other.coast

    def step(self, q_valid, q_meas, omega, sigma, dt, use_sigma=True, rate=0.0):
        if use_sigma:
            r_base = sigma*sigma if sigma > 0 else self.q_obs
        else:
            r_base = self.q_obs
            if rate > 0.0:
                if rate <= 0.008726646259971648:
                    sig = 2.8e-6
                elif rate <= 0.026179938779914945:
                    sig = 8.1e-6
                else:
                    sig = 2.9e-5
                sig = max(sig, 3.5e-6)
                r_base = sig*sig
        q_valid = bool(q_valid)
        if not self.init:
            if q_valid:
                self.q = qnorm(q_meas); self.b = np.zeros(3); self.bst = np.zeros(3)
                self.Pmat = np.zeros((N, N))
                self.Pmat[0:3, 0:3] = self.p0_att*np.eye(3)
                self.Pmat[3:6, 3:6] = self.p0_bias*np.eye(3)
                self.Pmat[6:9, 6:9] = self.p0_st*np.eye(3)
                self.r_diag = np.full(3, r_base); self.init = True; self.coast = 0
        elif q_valid:
            xs, qs = build_sigma(self.q, self.b, self.bst, self.Pmat, self.c)
            zs = np.zeros((2*N+1, 3))
            for i in range(2*N+1):
                br = xs[i, 6:9]
                qm = qmul(q_meas, qconj(q_from_rotvec(-br)))
                zs[i] = q_to_rotvec(qmul(qm, qconj(qs[i])))
            zbar = (self.wM[:, None]*zs).sum(axis=0)
            S0 = np.zeros((3, 3)); Pxz = np.zeros((N, 3))
            for i in range(2*N+1):
                dz = zs[i]-zbar
                S0 += self.wC[i]*np.outer(dz, dz)
                Pxz += self.wC[i]*np.outer(xs[i]-xs[0], dz)
            R0 = np.diag(self.r_diag)
            S = S0 + R0
            nis = float(zbar @ np.linalg.solve(S, zbar))
            if nis > self.gate*self.gate:
                self.streak += 1
                self.n_rejects += 1
                # C++ reset_consistent_*: consecutive rejects that agree with
                # each other mean the prediction is wrong, so re-anchor to the
                # frame instead of waiting for the fixed streak limit.
                mag = float(np.linalg.norm(zbar))
                agree_tol = self.reset_c_tol*max(
                    mag, float(np.linalg.norm(self.prev_reject)))
                agrees = (self.streak > 1) and (
                    float(np.linalg.norm(zbar - self.prev_reject)) < agree_tol)
                self.consistent = self.consistent + 1 if agrees else 0
                self.prev_reject = zbar.copy()
                reset_now = (self.streak > self.reset_after) or (
                    self.reset_c_after > 0
                    and self.consistent >= self.reset_c_after)
                if reset_now:
                    self.q = qnorm(q_meas); self.b = np.zeros(3); self.bst = np.zeros(3)
                    self.Pmat = np.zeros((N, N))
                    self.Pmat[0:3, 0:3] = self.p0_att*np.eye(3)
                    self.Pmat[3:6, 3:6] = self.p0_bias*np.eye(3)
                    self.Pmat[6:9, 6:9] = self.p0_st*np.eye(3)
                    self.r_diag = np.full(3, r_base); self.streak = 0
                    self.consistent = 0; self.prev_reject = np.zeros(3)
                    self.n_resets += 1
            else:
                self.streak = 0
                self.consistent = 0; self.prev_reject = np.zeros(3)
                w = 1.0
                if self.huber > 0 and nis > self.huber*self.huber:
                    w = max(min(self.huber/np.sqrt(nis), 1.0), 1e-6)
                Seff = S0 + R0/(w*w)
                K = Pxz @ np.linalg.inv(Seff)
                dx = -K @ zbar
                if self.gate_bias > 0 and nis > self.gate_bias*self.gate_bias:
                    dx[3:6] = 0.0
                self.q = qnorm(qmul(self.q, q_from_rotvec(dx[0:3])))
                self.b = self.b + dx[3:6]; self.bst = self.bst + dx[6:9]
                self.Pmat = self.Pmat - K @ Seff @ K.T
                self.Pmat = 0.5*(self.Pmat+self.Pmat.T)
        if self.init and not q_valid:
            self.coast += 1
            if self.coast <= self.coast_cap and self.coast_inflate > 1.0:
                self.Pmat[0:3, 0:3] *= self.coast_inflate
                self.Pmat[3:6, 3:6] *= self.coast_inflate
                self.Pmat = 0.5*(self.Pmat+self.Pmat.T)
        elif q_valid:
            self.coast = 0
        if self.init:
            xs, qs = build_sigma(self.q, self.b, self.bst, self.Pmat, self.c)
            qpred = np.zeros((2*N+1, 4)); xpred = np.zeros((2*N+1, N))
            for i in range(2*N+1):
                bi = xs[i, 3:6]
                wv = omega - bi
                qpred[i] = qnorm(qmul(qs[i], q_from_rotvec(wv*dt)))
                xpred[i, 3:6] = bi; xpred[i, 6:9] = xs[i, 6:9]
            dmean, dd = mean_tangent(qpred, xpred, self.wM)
            Pbar = np.zeros((N, N))
            for i in range(2*N+1):
                v = dd[i]-dmean
                Pbar += self.wC[i]*np.outer(v, v)
            Pbar[0:3, 0:3] += self.gamma*self.q_gyro*dt*np.eye(3)
            Pbar[3:6, 3:6] += self.gamma*self.q_bias*dt*np.eye(3)
            Pbar[6:9, 6:9] += self.q_st*dt*np.eye(3)
            self.q = qnorm(qmul(qpred[0], q_from_rotvec(dmean[0:3])))
            self.b = dmean[3:6]; self.bst = dmean[6:9]
            self.Pmat = 0.5*(Pbar+Pbar.T)
        return self.q


def params_from_bp(bp, member=0):
    if member == 0:
        return dict(alpha=bp.qraukf_alpha, beta=bp.qraukf_beta, kappa=bp.qraukf_kappa,
                    gamma=bp.qraukf_gamma, q_obs=bp.qraukf_q_obs,
                    q_gyro=bp.qraukf_q_gyro, q_bias=bp.qraukf_q_bias,
                    q_st=bp.qraukf_q_st, p0_att=bp.qraukf_p0_att,
                    p0_bias=bp.qraukf_p0_bias, p0_st=bp.qraukf_p0_st,
                    gate_sigma=bp.qraukf_gate_sigma, gate_bias_sigma=bp.qraukf_gate_bias_sigma,
                    huber=bp.qraukf_huber_delta)
    bm = (bp.bank1, bp.bank2, bp.bank3)[member-1]
    return dict(alpha=bm.alpha, beta=2.0, kappa=0.0, gamma=bm.gamma,
                q_obs=bm.q_obs, q_gyro=bm.q_gyro, q_bias=bm.q_bias,
                q_st=bp.qraukf_q_st, p0_att=bp.qraukf_p0_att,
                p0_bias=bp.qraukf_p0_bias, p0_st=bp.qraukf_p0_st,
                gate_sigma=bm.gate_sigma, gate_bias_sigma=bp.qraukf_gate_bias_sigma,
                huber=bm.delta)