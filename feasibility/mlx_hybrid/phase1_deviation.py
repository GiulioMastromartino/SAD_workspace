#!/usr/bin/env python3
"""Phase 1 Gate 0: fp32 deviation replay vs fp64 truth.

Reference = pilot sample 7100 (fp64 history + commands).  Perturbed samples =
7101..7120 with orbital-only perturbations (their r,v at t=0.1; reference
attitude/rate/mass/inertia/tmax, so the open-loop command replay is stable).
Truth = absolute fp64 propagation of the perturbed initial state with the
reference commands.  Candidate = fp32 deviation state relative to the reference.

Terms are added incrementally: gravity only (exact Encke), then full
(+gravity gradient +thruster-force attitude coupling + omega x I omega).

Outputs phase1_deviation.json.
"""
import sys, os, json, glob
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from phase1_abs_fp32 import (qnorm, qmul, qdcm, qderiv, rhs, rk4, integrate,
                             POS, DIR, MU, R_ORBIT)


def qconj(q):
    return np.concatenate([-q[..., :3], q[..., 3:4]], axis=-1)


def slerp(q0, q1, s):
    d = np.sum(q0 * q1, axis=-1, keepdims=True)
    q1 = np.where(d < 0, -q1, q1)
    d = np.abs(d)
    th = np.arccos(np.clip(d, -1.0, 1.0))
    sinth = np.sin(th)
    small = sinth < 1e-8
    a = np.where(small, 1.0 - s, np.sin((1.0 - s) * th) / np.maximum(sinth, 1e-30))
    b = np.where(small, s, np.sin(s * th) / np.maximum(sinth, 1e-30))
    out = a * q0 + b * q1
    return qnorm(out)


def hermite(r0, v0, r1, v1, s, h):
    s2 = s*s; s3 = s2*s
    h00 = 2*s3 - 3*s2 + 1
    h10 = s3 - 2*s2 + s
    h01 = -2*s3 + 3*s2
    h11 = s3 - s2
    return h00*r0 + h10*h*v0 + h01*r1 + h11*h*v1


def tgg_fn(r, q, inertia, dtype):
    rn = np.maximum(np.linalg.norm(r, axis=1), 1e3)
    Rbi = qdcm(q)
    rb = np.einsum('nij,nj->ni', Rbi, r)
    return (3.0*MU/rn**5)[:, None] * np.cross(rb, inertia*rb)


def dev_rhs(d, ref, Fb, Tb, mass, inertia, inv, mode, dtype, gg_fp64=False):
    # d: (n,13) [dr, dv, dq(4), dw]; ref: (n,3),(n,4),(n,3) stage values
    r_ref, q_ref, w_ref = ref
    dr, dv, dq, dw = d[:, 0:3], d[:, 3:6], d[:, 6:10], d[:, 10:13]
    if r_ref.ndim == 1:
        r_ref = np.broadcast_to(r_ref, dr.shape)
    if q_ref.ndim == 1:
        q_ref = np.broadcast_to(q_ref, dq.shape)
    if w_ref.ndim == 1:
        w_ref = np.broadcast_to(w_ref, dw.shape)
    if Fb.ndim == 1:
        Fb = np.broadcast_to(Fb, dr.shape)
    if Tb.ndim == 1:
        Tb = np.broadcast_to(Tb, dr.shape)
    r_t = r_ref + dr
    q_t = qnorm(qmul(q_ref, dq))
    w_t = w_ref + dw
    rn = np.maximum(np.linalg.norm(r_ref, axis=1), 1e3)
    # Encke gravity difference
    dd = np.sum(dr*dr, axis=1)
    rd = np.sum(r_ref*dr, axis=1)
    qq = (dd + 2*rd) / rn**2
    g = qq*(3 + 3*qq + qq*qq) / (1 + (1 + qq)**1.5)
    f = g / (1 + g)
    da = -(MU / rn**3)[:, None] * (dr - f[:, None] * (r_ref + dr))
    if mode == "gravity":
        return np.concatenate([dv, da, np.zeros_like(dq), np.zeros_like(dw)], axis=1)
    # gravity gradient difference
    Rbi_t = qdcm(q_t); rb_t = np.einsum('nij,nj->ni', Rbi_t, r_t)
    Rbi_r = qdcm(q_ref); rb_r = np.einsum('nij,nj->ni', Rbi_r, r_ref)
    if gg_fp64:
        tgg_t = tgg_fn(r_t.astype(np.float64), q_t.astype(np.float64),
                       inertia.astype(np.float64), np.float64)
        tgg_r = tgg_fn(r_ref.astype(np.float64), q_ref.astype(np.float64),
                       inertia.astype(np.float64), np.float64)
        dtgg = (tgg_t - tgg_r).astype(dtype)
    else:
        tgg_t = (3.0*MU/rn**5)[:, None] * np.cross(rb_t, inertia*rb_t)
        tgg_r = (3.0*MU/rn**5)[:, None] * np.cross(rb_r, inertia*rb_r)
        dtgg = tgg_t - tgg_r
    # thrust force difference (body force same; attitude differs)
    Fi_t = np.einsum('nji,nj->ni', Rbi_t, Fb)
    Fi_r = np.einsum('nji,nj->ni', Rbi_r, Fb)
    da_thrust = (Fi_t - Fi_r) / mass[:, None]
    if mode == "gg":
        da_thrust = np.zeros_like(da_thrust)
    # relative attitude kinematics
    wq_t = np.concatenate([w_t, np.zeros((d.shape[0], 1), dtype=dtype)], axis=1)
    wq_r = np.concatenate([w_ref, np.zeros((d.shape[0], 1), dtype=dtype)], axis=1)
    dqdot = 0.5 * (qmul(dq, wq_t) - qmul(wq_r, dq))
    # angular rate difference
    dwdot = inv * (dtgg - (np.cross(w_t, inertia*w_t) - np.cross(w_ref, inertia*w_ref)))
    return np.concatenate([dv, da + da_thrust, dqdot, dwdot], axis=1)


def dev_rk4(d, ref_stage, Fb, Tb, h, mass, inertia, inv, mode, dtype):
    h = dtype(h)
    k1 = dev_rhs(d, ref_stage, Fb, Tb, mass, inertia, inv, mode, dtype)
    d2 = d + dtype(0.5)*h*k1
    ref2 = tuple(x for x in ref_stage)  # stage reference is fixed per stage
    k2 = dev_rhs(d2, ref_stage, Fb, Tb, mass, inertia, inv, mode, dtype)
    k3 = dev_rhs(d + dtype(0.5)*h*k2, ref_stage, Fb, Tb, mass, inertia, inv, mode, dtype)
    k4 = dev_rhs(d + h*k3, ref_stage, Fb, Tb, mass, inertia, inv, mode, dtype)
    return d + (h/dtype(6.0))*(k1 + 2*k2 + 2*k3 + k4)


def deviation(files, thr, t, dtype, mode, gg_fp64=False):
    z = [np.load(f) for f in files]
    zref = z[0]
    n = len(files)
    qref0 = zref['q'][0].astype(dtype); wref0 = zref['w'][0].astype(dtype)
    d = np.zeros((n, 13), dtype=dtype)
    for i, zi in enumerate(z):
        d[i, 0:3] = (zi['r'][0] - zref['r'][0]).astype(dtype)
        d[i, 3:6] = (zi['v'][0] - zref['v'][0]).astype(dtype)
        d[i, 6:10] = np.array([0, 0, 0, 1], dtype=dtype)
        d[i, 10:13] = 0
    mass = np.full(n, float(zref['mass'][0]), dtype=dtype)
    inertia = np.tile(zref['inertia'].astype(dtype), (n, 1))
    inv = dtype(1.0) / inertia
    tmax = zref['tmax'].astype(dtype)
    R = zref['r'].astype(dtype) if dtype == np.float32 else zref['r']
    V = zref['v'].astype(dtype) if dtype == np.float32 else zref['v']
    Q = zref['q'].astype(dtype) if dtype == np.float32 else zref['q']
    W = zref['w'].astype(dtype) if dtype == np.float32 else zref['w']
    U = thr.astype(dtype)
    point_dir = zref['point_raw_dir'].astype(dtype)
    point_vis = zref['point_vis'] > 0.5
    nsteps = len(t)
    R, V, Q, W = R[:nsteps], V[:nsteps], Q[:nsteps], W[:nsteps]
    U = U[:nsteps]; point_dir = point_dir[:nsteps]; point_vis = point_vis[:nsteps]
    track0 = int(np.searchsorted(t, 6.9))
    box = np.zeros(n, dtype=dtype); orb = np.zeros(n, dtype=dtype); orb_n = 0
    pt_sq = np.zeros(n, dtype=dtype); pt_n = np.zeros(n, dtype=dtype)
    tr_t = []; tr_d = []
    for i in range(nsteps - 1):
        dt = t[i+1] - t[i]
        j = min(i + 1, nsteps - 1)
        Fj = (tmax * U[j][None, :])[:, :, None] * DIR.astype(dtype)[None, :, :]
        Fb = np.broadcast_to(Fj.sum(axis=1), (n, 3))
        Tb = np.broadcast_to(np.cross(POS.astype(dtype)[None, :, :], Fj).sum(axis=1), (n, 3))
        nsub = 10 if abs(dt - 0.1) < 1e-9 else 1
        h = dt / nsub
        for k in range(nsub):
            ref0 = (hermite(R[i], V[i], R[i+1], V[i+1], dtype((k+0.0)/nsub), dtype(dt)),
                    slerp(Q[i], Q[i+1], dtype((k+0.0)/nsub)),
                    W[i] + dtype((k+0.0)/nsub)*(W[i+1]-W[i]))
            refh = (hermite(R[i], V[i], R[i+1], V[i+1], dtype((k+0.5)/nsub), dtype(dt)),
                    slerp(Q[i], Q[i+1], dtype((k+0.5)/nsub)),
                    W[i] + dtype((k+0.5)/nsub)*(W[i+1]-W[i]))
            ref1 = (R[i+1], Q[i+1], W[i+1])
            k1 = dev_rhs(d, ref0, Fb, Tb, mass, inertia, inv, mode, dtype, gg_fp64)
            k2 = dev_rhs(d + dtype(0.5)*h*k1, refh, Fb, Tb, mass, inertia, inv, mode, dtype, gg_fp64)
            k3 = dev_rhs(d + dtype(0.5)*h*k2, refh, Fb, Tb, mass, inertia, inv, mode, dtype, gg_fp64)
            k4 = dev_rhs(d + h*k3, ref1, Fb, Tb, mass, inertia, inv, mode, dtype, gg_fp64)
            d = d + (h/dtype(6.0))*(k1 + 2*k2 + 2*k3 + k4)
        if (i + 1) % 100 == 0:
            tr_t.append(float(t[i+1])); tr_d.append(np.asarray(d, dtype=np.float64).copy())
        if i + 1 >= track0:
            r_t = R[i+1] + d[:, 0:3]
            rn = np.linalg.norm(r_t, axis=1)
            e = np.abs(rn - dtype(R_ORBIT))
            box = np.maximum(box, e); orb += e; orb_n += 1
            q_t = qnorm(qmul(Q[i+1], d[:, 6:10]))
            Rbi = qdcm(q_t); body_x = Rbi[:, 0, :]
            cosang = np.clip(np.sum(body_x * point_dir[i+1], axis=1), -1, 1)
            ang = np.arccos(cosang); m = point_vis[i+1]
            pt_sq[m] += ang[m]**2; pt_n[m] += 1
    r_true = R[-1] + d[:, 0:3]
    v_true = V[-1] + d[:, 3:6]
    q_true = qnorm(qmul(Q[-1], d[:, 6:10]))
    w_true = W[-1] + d[:, 10:13]
    return {"final_rate": np.linalg.norm(w_true, axis=1),
            "box": box, "orbit": orb/max(orb_n, 1),
            "point": np.sqrt(pt_sq/np.maximum(pt_n, 1)),
            "final_state": np.concatenate([r_true, v_true, q_true, w_true], axis=1),
            "trace_t": np.array(tr_t), "trace_d": np.stack(tr_d, axis=0) if tr_d else None}


def compare(r64, r32, truth):
    d = {}
    for name in ("final_rate", "box", "orbit", "point"):
        a = np.asarray(r64[name], float)[1:]; b = np.asarray(r32[name], float)[1:]
        tval = np.asarray(truth[name], float)[1:]
        d[name] = {
            "fp64_vs_truth_rms": float(np.sqrt(((a-tval)**2).mean())),
            "fp32_vs_fp64_bias": float((b-a).mean()),
            "fp32_vs_fp64_std": float((b-a).std(ddof=1)),
            "fp32_vs_fp64_rms": float(np.sqrt(((b-a)**2).mean())),
            "fp32_vs_fp64_max": float(np.max(np.abs(b-a))),
            "fp32_vs_truth_rms": float(np.sqrt(((b-tval)**2).mean())),
        }
    dr = np.linalg.norm(r32["final_state"][1:, 0:3]-r64["final_state"][1:, 0:3], axis=1)
    dv = np.linalg.norm(r32["final_state"][1:, 3:6]-r64["final_state"][1:, 3:6], axis=1)
    qa = qnorm(r32["final_state"][1:, 6:10]); qb = qnorm(r64["final_state"][1:, 6:10])
    dth = 2*np.arccos(np.clip(np.abs(np.sum(qa*qb, axis=1)), -1, 1))
    dw = np.linalg.norm(r32["final_state"][1:, 10:13]-r64["final_state"][1:, 10:13], axis=1)
    d["final_state_fp32_vs_fp64"] = {
        "dr_rms": float(np.sqrt((dr**2).mean())), "dr_max": float(dr.max()),
        "dv_rms": float(np.sqrt((dv**2).mean())), "dtheta_rms": float(np.sqrt((dth**2).mean())),
        "domega_rms": float(np.sqrt((dw**2).mean())),
    }
    if r32.get("trace_d") is not None and r64.get("trace_d") is not None:
        tr = np.asarray(r32["trace_d"])[:, 1:, :] - np.asarray(r64["trace_d"])[:, 1:, :]
        dtr = np.linalg.norm(tr[..., 0:3], axis=-1)
        wtr = np.linalg.norm(tr[..., 10:13], axis=-1)
        k = int(np.unravel_index(np.argmax(dtr), dtr.shape)[0])
        d["trace"] = {
            "t_max_dr_s": float(r32["trace_t"][k]),
            "dr_max_m": float(dtr.max()),
            "dr_rms_m": float(np.sqrt((dtr**2).mean())),
            "dw_max_rad_s": float(wtr.max()),
            "t_max_dw_s": float(r32["trace_t"][int(np.unravel_index(np.argmax(wtr), wtr.shape)[0])]),
        }
    return d


def main():
    files = sorted(glob.glob(os.path.join(HERE, "data", "pilot_*.npz")))[:21]
    ref = np.load(files[0])
    t = ref['t']; thr = ref['thr']
    quick = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 0
    if quick:
        t = t[:quick]; thr = thr[:quick]; files = files[:3]
    out = {"n_samples": len(files)-1, "reference": os.path.basename(files[0]),
           "n_steps": len(t)}
    truth = integrate(files, thr, t, np.float64, orbital_only=True)
    out["modes"] = {}
    for mode in ("gravity", "gg", "full"):
        r64 = deviation(files, thr, t, np.float64, mode)
        r32 = deviation(files, thr, t, np.float32, mode)
        out["modes"][mode] = compare(r64, r32, truth)
        print(mode, json.dumps(out["modes"][mode], indent=1))
    if "fix" in sys.argv:
        r64 = deviation(files, thr, t, np.float64, "full", gg_fp64=True)
        r32 = deviation(files, thr, t, np.float32, "full", gg_fp64=True)
        out["fix_gg_fp64"] = compare(r64, r32, truth)
        print("fix_gg_fp64", json.dumps(out["fix_gg_fp64"], indent=1))
    json.dump(out, open(os.path.join(HERE, "phase1_deviation.json"), "w"), indent=2)


if __name__ == "__main__":
    main()