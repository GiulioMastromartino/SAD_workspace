#!/usr/bin/env python3
"""Phase C0: gross-failure isolation on the decimated production mission.

C0a: fp32 vs C++ q_hat at every control step, before/at/after the first valid
     frame; initial q/sign/normalization check.
C0b: open-loop fp32 quaternion propagation vs fp64 over the mission.
C0d: analytic sigma-point / weight / fp32-spacing quantization numbers.
C0e: V1b re-centered weighted sums, fp32 CPU and GPU, vs C++.

Reference: C++ primary QRAUKF on the same decimated mission lanes (est_bank_n=1,
est_decimate=1).  The decimated-vs-production C++ difference is reported
separately (0.0314 deg max / 0.0052 deg RMS in the Phase C preamble).

Usage:
  PYTHONPATH=. timeout 600 env/bin/python phase_c0.py --mode a --n 2
  ... --mode e --device gpu --n 2
"""
import os, sys, json, time, argparse
import numpy as np
import mlx.core as mx  # before the SAD_Project path, which contains a local mlx/
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "Python"))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "Python", "SAD_Project", "python"))
from target_config import target_bp
from mission_lanes import make_mission_lanes
from lanes_mlx import run_lanes, compare_lanes
from phase2_mlx import QraBatch, dtheta_rel_deg


def crossings(d, t, first, thresholds=(1e-3, 0.1, 1.0, 10.0, 180.0)):
    out = {}
    for th in thresholds:
        rows = []
        for i in range(d.shape[1]):
            f = first[i]
            idx = np.flatnonzero(d[f:, i] >= th)
            rows.append({"step": int(f + idx[0]) if idx.size else None,
                         "t": float(t[i, f + idx[0]]) if idx.size else None})
        out[str(th)] = rows
    return out


def sigma_track(lanes, t_min=30.0):
    qhat = lanes["q_hat"]; qtrue = lanes["q"]; valid = lanes["st_valid"]
    d = dtheta_rel_deg(qhat, qtrue)  # (N,T) deg
    m = valid & (lanes["t"] >= t_min)
    return {"sigma_trk_deg": float(np.sqrt(np.nanmean(d[m] ** 2))),
            "rms_deg": float(np.sqrt(np.nanmean(d[m] ** 2))),
            "n": int(m.sum()), "t_min": t_min}


def qmul32(a, b, dt=np.float32):
    x1, y1, z1, w1 = a; x2, y2, z2, w2 = b
    return np.array([w1*x2 + x1*w2 + y1*z2 - z1*y2,
                     w1*y2 - x1*z2 + y1*w2 + z1*x2,
                     w1*z2 + x1*y2 - y1*x2 + z1*w2,
                     w1*w2 - x1*x2 - y1*y2 - z1*z2], dtype=dt)


def qnorm32(q):
    n = np.sqrt(np.sum(q*q, dtype=np.float32))
    return (q/n).astype(np.float32) if n > 1e-15 else np.array([0, 0, 0, 1], np.float32)


def qrot32(r):
    a2 = np.float32(r[0]*r[0] + r[1]*r[1] + r[2]*r[2])
    if a2 < 2.5e-3:
        s = np.float32(0.5 - a2/48.0 + a2*a2/3840.0)
        c = np.float32(1.0 - a2/8.0 + a2*a2/384.0)
    else:
        a = np.sqrt(a2); s = np.sin(0.5*a)/a; c = np.cos(0.5*a)
    return np.array([r[0]*s, r[1]*s, r[2]*s, c], dtype=np.float32)


def open_loop(lanes):
    v = lanes["st_valid"]; N, T = v.shape
    first = np.array([np.flatnonzero(v[i])[0] for i in range(N)])
    q0 = lanes["q_hat"][np.arange(N), first].astype(np.float32)
    omega = lanes["omega"].astype(np.float32); dt = lanes["dt_arr"].astype(np.float32)
    qh = np.zeros((T, N, 4), dtype=np.float32)
    nonfinite = 0
    for i in range(N):
        q = q0[i].copy(); qh[first[i], i] = q
        for k in range(first[i], T-1):
            q = qnorm32(qmul32(q, qrot32(omega[i, k]*dt[i, k])))
            qh[k+1, i] = q
            if not np.all(np.isfinite(q)):
                nonfinite += 1
    return qh, first, nonfinite


def open_loop64(lanes):
    v = lanes["st_valid"]; N, T = v.shape
    first = np.array([np.flatnonzero(v[i])[0] for i in range(N)])
    q0 = lanes["q_hat"][np.arange(N), first].astype(np.float64)
    omega = lanes["omega"].astype(np.float64); dt = lanes["dt_arr"].astype(np.float64)
    qh = np.zeros((T, N, 4), dtype=np.float64); nonfinite = 0
    for i in range(N):
        q = q0[i].copy(); qh[first[i], i] = q
        for k in range(first[i], T-1):
            w = omega[i, k]
            a2 = float(w[0]*w[0]+w[1]*w[1]+w[2]*w[2])*(dt[i, k]**2)
            r = w*dt[i, k]
            if a2 < 2.5e-3:
                s = 0.5 - a2/48.0 + a2*a2/3840.0; c = 1.0 - a2/8.0 + a2*a2/384.0
            else:
                a = np.sqrt(a2); s = np.sin(0.5*a)/a; c = np.cos(0.5*a)
            dq = np.array([r[0]*s, r[1]*s, r[2]*s, c])
            q = qmul32(q, dq, np.float64); q = q/np.linalg.norm(q)
            qh[k+1, i] = q
            if not np.all(np.isfinite(q)): nonfinite += 1
    return qh, first, nonfinite


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="a", choices=["a", "b", "d", "e"])
    ap.add_argument("--n", type=int, default=2)
    ap.add_argument("--device", default="gpu")
    ap.add_argument("--steps", type=int, default=0)
    ap.add_argument("--recenter-cov", action="store_true")
    a = ap.parse_args()
    out_path = os.path.join(HERE, "phase_c0.json")
    out = json.load(open(out_path)) if os.path.exists(out_path) else {}
    lanes = make_mission_lanes(a.n, True)
    T = len(lanes["t"][0]) if a.steps <= 0 else min(a.steps, lanes["q_hat"].shape[1])
    bp = target_bp()
    v0 = lanes["st_valid"][:, :T].T
    out["sigma_trk"] = sigma_track({k: lanes[k][:, :T] for k in ("q_hat", "q", "st_valid", "t")})
    gate_max = 0.05 * out["sigma_trk"]["sigma_trk_deg"]
    gate_rms = 0.02 * out["sigma_trk"]["sigma_trk_deg"]
    # decimated vs production C++ is reported by the caller; store the mission slice
    if a.mode == "d":
        alpha = float(bp.qraukf_alpha); beta = float(bp.qraukf_beta); kappa = float(bp.qraukf_kappa)
        lam = alpha*alpha*(9+kappa)-9; c = 9+lam
        p0a = float(bp.qraukf_p0_att); p0b = float(bp.qraukf_p0_bias); p0s = float(bp.qraukf_p0_st)
        sig = np.sqrt([p0a, p0b, p0s])
        disp = np.sqrt(c)*sig
        out["c0d"] = {"alpha": alpha, "beta": beta, "kappa": kappa,
                      "lambda": lam, "c": c, "sqrt_c": float(np.sqrt(c)),
                      "wM0": lam/c, "wC0": lam/c + (1-alpha*alpha+beta),
                      "w_i": 1/(2*c), "gamma": float(bp.qraukf_gamma),
                      "p0_1sigma": sig.tolist(), "sigma_disp_rad": disp.tolist(),
                      "quat_component_rad": (disp/2).tolist(),
                      "fp32_spacing_near_1": 2.0**-24,
                      "quantization_frac": (2.0**-24/(disp/2)).tolist()}
        print(json.dumps(out["c0d"], indent=1))
        json.dump(out, open(out_path, "w"), indent=1); return
    if a.mode == "b":
        t0 = time.perf_counter()
        q32, first, nf32 = open_loop(lanes)
        wall32 = time.perf_counter()-t0
        t0 = time.perf_counter(); q64, _, nf64 = open_loop64(lanes); wall64 = time.perf_counter()-t0
        d = dtheta_rel_deg(q32, q64); m = v0 & (np.arange(T)[:, None] >= first[None, :])
        firstbad = []
        for i in range(a.n):
            idx = np.flatnonzero(m[:, i] & (d[:, i] > gate_max))
            firstbad.append(int(idx[0]) if idx.size else -1)
        out["c0b"] = {"max_deg": float(np.nanmax(d[m])), "rms_deg": float(np.sqrt(np.nanmean(d[m]**2))),
                      "gate_max_deg": gate_max, "gate_rms_deg": gate_rms,
                      "pass_max": bool(np.nanmax(d[m]) <= gate_max),
                      "pass_rms": bool(np.sqrt(np.nanmean(d[m]**2)) <= gate_rms),
                      "first_bad_step": firstbad,
                      "first_bad_t": [float(lanes["t"][i, s]) if s >= 0 else None for i, s in enumerate(firstbad)],
                      "wall_fp32_s": wall32, "wall_fp64_s": wall64}
        print(json.dumps(out["c0b"], indent=1))
        json.dump(out, open(out_path, "w"), indent=1); return
    if a.mode == "a":
        f = QraBatch(bp, mx.float32, mx.gpu if a.device == "gpu" else mx.cpu,
                     compile_step=False)
        t0 = time.perf_counter(); r = run_lanes(f, lanes, steps=T); wall = time.perf_counter()-t0
        qh = r["q_hist"]; d = dtheta_rel_deg(qh, np.transpose(lanes["q_hat"][:, :T], (1, 0, 2)))
        m = lanes["st_valid"][:, :T].T
        first = [int(np.flatnonzero(lanes["st_valid"][i, :T])[0]) for i in range(a.n)]
        firstbad = []
        firstbad_after = []
        for i in range(a.n):
            idx = np.flatnonzero(d[:, i] > gate_max)
            firstbad.append(int(idx[0]) if idx.size else -1)
            idx2 = np.flatnonzero(d[first[i]:, i] > gate_max)
            firstbad_after.append(int(first[i] + idx2[0]) if idx2.size else -1)
        pre = [float(np.nanmax(d[:first[i], i])) if first[i] > 0 else 0.0 for i in range(a.n)]
        cr = crossings(d, lanes["t"][:, :T], first)
        np.savez_compressed(os.path.join(HERE, "data", "c0a_v0_q.npz"),
                            q_hist=qh, d=d, first=np.array(first))
        q0 = qh[0]; qc = lanes["q_hat"][:, 0]
        out["c0a"] = {"device": a.device, "n": a.n, "wall_s": wall,
                      "max_deg": float(np.nanmax(d[m])), "rms_deg": float(np.sqrt(np.nanmean(d[m]**2))),
                      "gate_max_deg": gate_max, "gate_rms_deg": gate_rms,
                      "pass_max": bool(np.nanmax(d[m]) <= gate_max),
                      "pass_rms": bool(np.sqrt(np.nanmean(d[m]**2)) <= gate_rms),
                      "first_valid": first, "first_bad_step": firstbad,
                      "first_bad_after_init": firstbad_after,
                      "first_bad_t": [float(lanes["t"][i, s]) if s >= 0 else None for i, s in enumerate(firstbad)],
                      "first_bad_after_init_t": [float(lanes["t"][i, s]) if s >= 0 else None for i, s in enumerate(firstbad_after)],
                      "pre_valid_max_deg": pre,
                      "crossings": cr,
                      "q0_norm_port": np.linalg.norm(q0, axis=1).tolist(),
                      "q0_norm_cpp": np.linalg.norm(qc, axis=1).tolist(),
                      "q0_dot": (q0*qc).sum(axis=1).tolist(),
                      "nonfinite_steps": r["nonfinite_steps"]}
        print(json.dumps(out["c0a"], indent=1))
        json.dump(out, open(out_path, "w"), indent=1); return
    if a.mode == "e":
        f = QraBatch(bp, mx.float32, mx.gpu if a.device == "gpu" else mx.cpu,
                     compile_step=False, recenter=True,
                     recenter_cov=a.recenter_cov)
        t0 = time.perf_counter(); r = run_lanes(f, lanes, steps=T); wall = time.perf_counter()-t0
        qh = r["q_hist"]; d = dtheta_rel_deg(qh, np.transpose(lanes["q_hat"][:, :T], (1, 0, 2)))
        m = lanes["st_valid"][:, :T].T
        first = [int(np.flatnonzero(lanes["st_valid"][i, :T])[0]) for i in range(a.n)]
        firstbad = []
        firstbad_after = []
        for i in range(a.n):
            idx = np.flatnonzero(d[:, i] > gate_max)
            firstbad.append(int(idx[0]) if idx.size else -1)
            idx2 = np.flatnonzero(d[first[i]:, i] > gate_max)
            firstbad_after.append(int(first[i] + idx2[0]) if idx2.size else -1)
        cr = crossings(d, lanes["t"][:, :T], first)
        tag = a.device + ("_all" if a.recenter_cov else "")
        np.savez_compressed(os.path.join(HERE, "data", "c0e_%s_q.npz" % tag),
                            q_hist=qh, d=d, first=np.array(first))
        out.setdefault("c0e", {})[tag] = {
            "n": a.n, "wall_s": wall,
            "recenter_cov": bool(a.recenter_cov),
            "crossings": cr,
            "max_deg": float(np.nanmax(d[m])), "rms_deg": float(np.sqrt(np.nanmean(d[m]**2))),
            "gate_max_deg": gate_max, "gate_rms_deg": gate_rms,
            "pass_max": bool(np.nanmax(d[m]) <= gate_max),
            "pass_rms": bool(np.sqrt(np.nanmean(d[m]**2)) <= gate_rms),
            "first_bad_step": firstbad,
            "first_bad_after_init": firstbad_after,
            "nonfinite_steps": r["nonfinite_steps"]}
        print(json.dumps(out["c0e"][tag], indent=1))
        json.dump(out, open(out_path, "w"), indent=1); return


if __name__ == "__main__":
    main()