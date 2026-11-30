#!/usr/bin/env python3
"""Phase 2, increment 2: QRAUKF 9-state (single head, IMU rate, adapt=false)
port, validated against the C++ `run_estimator_kernel` stream.

The C++ filter core is cpp/estimation/sad_qraukf.cpp, step_impl<1>.  The port
implements the same scaled-UKF: 19 sigma points, tangent-space mean, Huber/gate,
single tracker-bias block, coast inflation.  No adaptation (adapt=false) and no
gauge (one head).

Usage: env/bin/python feasibility/mlx_hybrid/phase2_qraukf.py [T_END]
"""
import sys, os, json
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", "Python"))
sys.path.insert(0, os.path.join(HERE, "..", "..", "Python", "SAD_Project", "python"))
from target_config import target_bp
import sad_py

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
    return q / n if n > 1e-15 else np.array([0.0, 0.0, 0.0, 1.0])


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
        return v * (2.0 + (2.0/3.0)*n2 + 0.4*n2*n2)
    n = np.sqrt(n2)
    ang = 2.0*np.arctan2(n, w)
    return v * (ang/n)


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
    xs = np.zeros((2*N+1, N))
    xs[0] = x0
    sc = np.sqrt(c)
    for i in range(N):
        xs[1+i] = x0 + sc*L[:, i]
        xs[1+N+i] = x0 - sc*L[:, i]
    qs = np.zeros((2*N+1, 4))
    for i in range(2*N+1):
        qs[i] = qnorm(qmul(q, q_from_rotvec(xs[i, 0:3])))
    return xs, qs


def mean_tangent(qs, xs, wM):
    d = np.zeros((2*N+1, N))
    q0 = qs[0]
    for i in range(2*N+1):
        d[i, 0:3] = q_to_rotvec(qmul(qconj(q0), qs[i]))
        d[i, 3:6] = xs[i, 3:6]
        d[i, 6:9] = xs[i, 6:9]
    return (wM[:, None]*d).sum(axis=0), d


def filter_port(stream, bp):
    alpha, beta, kappa, gamma = bp.qraukf_alpha, bp.qraukf_beta, bp.qraukf_kappa, bp.qraukf_gamma
    q_obs, q_gyro, q_bias = bp.qraukf_q_obs, bp.qraukf_q_gyro, bp.qraukf_q_bias
    q_st = bp.qraukf_q_st
    p0_att, p0_bias, p0_st = bp.qraukf_p0_att, bp.qraukf_p0_bias, bp.qraukf_p0_st
    gate_sigma, gate_bias = bp.qraukf_gate_sigma, bp.qraukf_gate_bias_sigma
    huber = bp.qraukf_huber_delta
    coast_inflate, coast_cap = 1.05, 50
    reset_after = 10
    lam = alpha*alpha*(N+kappa) - N
    c = N + lam
    wM = np.full(2*N+1, 1.0/(2*c)); wC = wM.copy()
    wM[0] = lam/c; wC[0] = wM[0] + (1.0 - alpha*alpha + beta)
    q = np.array([0.0, 0.0, 0.0, 1.0])
    b = np.zeros(3); bst = np.zeros(3)
    P = np.zeros((N, N))
    init = False
    r_diag = None
    q_factor = 1.0
    coast = 0
    streak = 0
    t = stream["t"]
    n = len(t)
    qhat = np.zeros((n, 4)); nis_out = np.full(n, np.nan); dh = np.zeros((n, 4))
    for k in range(n):
        q_valid = bool(stream["st_valid"][k])
        sigma = float(stream["sigma"][k])
        r_base = sigma*sigma if sigma > 0 else q_obs
        if not init:
            if q_valid:
                q = qnorm(stream["q_meas"][k]); b = np.zeros(3); bst = np.zeros(3)
                P = np.zeros((N, N))
                P[0:3, 0:3] = p0_att*np.eye(3)
                P[3:6, 3:6] = p0_bias*np.eye(3)
                P[6:9, 6:9] = p0_st*np.eye(3)
                r_diag = np.full(3, r_base)
                init = True
                coast = 0
        elif q_valid:
            xs, qs = build_sigma(q, b, bst, P, c)
            zs = np.zeros((2*N+1, 3))
            for i in range(2*N+1):
                br = xs[i, 6:9]
                qm = qmul(stream["q_meas"][k], qconj(q_from_rotvec(-br)))
                zs[i] = q_to_rotvec(qmul(qm, qconj(qs[i])))
            zbar = (wM[:, None]*zs).sum(axis=0)
            S0 = np.zeros((3, 3)); Pxz = np.zeros((N, 3))
            for i in range(2*N+1):
                dz = zs[i]-zbar
                S0 += wC[i]*np.outer(dz, dz)
                Pxz += wC[i]*np.outer(xs[i]-xs[0], dz)
            R0 = np.diag(r_diag)
            S = S0 + R0
            innov = zbar
            nis = float(innov @ np.linalg.solve(S, innov))
            nis_out[k] = nis
            gate2 = gate_sigma*gate_sigma
            if nis > gate2:
                streak += 1
                if streak > reset_after:
                    q = qnorm(stream["q_meas"][k]); b = np.zeros(3); bst = np.zeros(3)
                    P = np.zeros((N, N))
                    P[0:3, 0:3] = p0_att*np.eye(3); P[3:6, 3:6] = p0_bias*np.eye(3); P[6:9, 6:9] = p0_st*np.eye(3)
                    r_diag = np.full(3, r_base); q_factor = 1.0; streak = 0
            else:
                streak = 0
                w = 1.0
                if huber > 0 and nis > huber*huber:
                    w = max(min(huber/np.sqrt(nis), 1.0), 1e-6)
                Reff = R0/(w*w)
                Seff = S0 + Reff
                K = Pxz @ np.linalg.inv(Seff)
                dx = -K @ innov
                if gate_bias > 0 and nis > gate_bias*gate_bias:
                    dx[3:6] = 0.0
                q = qnorm(qmul(q, q_from_rotvec(dx[0:3])))
                b = b + dx[3:6]
                bst = bst + dx[6:9]
                P = P - K @ Seff @ K.T
                P = 0.5*(P+P.T)
        if init and not q_valid:
            coast += 1
            if coast <= coast_cap and coast_inflate > 1.0:
                P[0:3, 0:3] *= coast_inflate
                P[3:6, 3:6] *= coast_inflate
                P = 0.5*(P+P.T)
        elif q_valid:
            coast = 0
        # predict
        if init:
            xs, qs = build_sigma(q, b, bst, P, c)
            qpred = np.zeros((2*N+1, 4)); xpred = np.zeros((2*N+1, N))
            for i in range(2*N+1):
                bi = xs[i, 3:6]
                wv = stream["omega"][k] - bi
                qpred[i] = qnorm(qmul(qs[i], q_from_rotvec(wv*stream["dt"])))
                xpred[i, 3:6] = bi
                xpred[i, 6:9] = xs[i, 6:9]
            dmean, dd = mean_tangent(qpred, xpred, wM)
            Pbar = np.zeros((N, N))
            for i in range(2*N+1):
                v = dd[i]-dmean
                Pbar += wC[i]*np.outer(v, v)
            var_att = gamma*q_gyro*stream["dt"]*q_factor
            var_slow = gamma*q_bias*stream["dt"]*q_factor
            var_st = q_st*stream["dt"]*q_factor
            Pbar[0:3, 0:3] += var_att*np.eye(3)
            Pbar[3:6, 3:6] += var_slow*np.eye(3)
            Pbar[6:9, 6:9] += var_st*np.eye(3)
            q = qnorm(qmul(qpred[0], q_from_rotvec(dmean[0:3])))
            b = dmean[3:6]
            bst = dmean[6:9]
            P = 0.5*(Pbar+Pbar.T)
        qhat[k] = q
    return {"q_hat": qhat, "nis": nis_out}


def get_stream(t_end=60.0, seed=7100):
    bp = target_bp()
    bp.est_qraukf = True
    bp.est_bank_n = 1
    bp.qraukf_adapt = False
    bp.star_tracker_model = 2
    opt = sad_py.EstimatorKernelOptions()
    opt.dt = 0.1
    opt.t_end = t_end
    opt.record_history = True
    opt.history_run = 0
    r = sad_py.run_estimator_kernel(1, seed, bp, opt)
    n = len(r["hist_t"])
    return {
        "t": np.asarray(r["hist_t"]),
        "q": np.asarray(r["hist_q"]).reshape(n, 4),
        "q_meas": np.asarray(r["hist_q_meas"]).reshape(n, 4),
        "q_hat": np.asarray(r["hist_q_hat"]).reshape(n, 4),
        "omega": np.asarray(r["hist_omega"]).reshape(n, 3),
        "sigma": np.asarray(r["hist_sigma"]),
        "st_valid": np.asarray(r["hist_st_valid"]),
        "dt": 0.1,
    }


def main():
    t_end = float(sys.argv[1]) if len(sys.argv) > 1 else 60.0
    stream = get_stream(t_end)
    bp = target_bp()
    res = filter_port(stream, bp)
    qa = res["q_hat"]; qb = stream["q_hat"]
    dth = 2*np.arccos(np.clip(np.abs(np.sum(qa*qb, axis=1)), -1, 1))
    valid = np.arange(len(qa)) >= np.flatnonzero(stream["st_valid"])[0] if stream["st_valid"].any() else np.zeros(len(qa), bool)
    print("first valid", np.flatnonzero(stream["st_valid"])[:5] if stream["st_valid"].any() else None)
    print("q_hat max dtheta deg", np.degrees(dth[valid]).max(), "rms", np.degrees(np.sqrt((dth[valid]**2).mean())))
    print("port q_hat last", qa[-1], "cpp", qb[-1])
    out = {"t_end": t_end, "max_dtheta_deg": float(np.degrees(dth[valid]).max()),
           "rms_dtheta_deg": float(np.degrees(np.sqrt((dth[valid]**2).mean()))),
           "n_valid": int(valid.sum())}
    json.dump(out, open(os.path.join(HERE, "phase2_qraukf.json"), "w"), indent=2)


if __name__ == "__main__":
    main()