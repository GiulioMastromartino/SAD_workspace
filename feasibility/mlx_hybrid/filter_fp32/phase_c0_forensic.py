#!/usr/bin/env python3
"""C0c: single-step forensic at the first measurement update after init.

Lane 0, step 147 (first valid 146).  Runs the port to the state at 146 in
fp64 CPU and fp32 GPU, then repeats the measurement-update math at step 147
in both precisions and reports the first quantity whose relative difference
exceeds 1e-3.  Order: pre-update q/P -> Cholesky L -> sigma spread -> zbar
-> S0 -> S -> K -> dx -> P_upd -> q_upd.
"""
import os, sys, json
import numpy as np
import mlx.core as mx
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "Python"))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "Python", "SAD_Project", "python"))
from target_config import target_bp
from mission_lanes import make_mission_lanes
from phase2_mlx import (QraBatch, chol9, inv3, sym, qmul, qconj, qnorm,
                        q_from_rotvec, q_to_rotvec, dtheta_rel_deg)


def rel(a, b):
    a = np.asarray(a, dtype=np.float64); b = np.asarray(b, dtype=np.float64)
    return float(np.linalg.norm(a - b) / (np.linalg.norm(b) + 1e-300))


def update_quantities(f, state, k, L, qm, valid, om, sg, dt):
    q, b, bst, P, init, rd, coast, streak = state
    q1 = q; b1 = b; bst1 = bst; P1 = P
    xs, qs = f._sigma(q1, b1, bst1, P1)
    qm_b = mx.array(qm).reshape(-1, 1, 4)
    qmf = qmul(qm_b, qconj(q_from_rotvec(-xs[..., 6:9])))
    z = q_to_rotvec(qmul(qmf, qconj(qs)))
    wM = f.wM[None, :, None]; wC = f.wC[None, :, None]
    zbar = (z * wM).sum(axis=1)
    dz = z - zbar[:, None, :]
    S0 = mx.matmul(mx.swapaxes(dz * wC, 1, 2), dz)
    x0 = mx.concatenate([mx.zeros_like(b1), b1, bst1], axis=-1)
    Pxz = mx.matmul(mx.swapaxes((xs - x0[:, None, :]) * wC, 1, 2), dz)
    r0 = rd[..., :, None] * f.eye3
    S = S0 + r0
    nis = (zbar * mx.matmul(inv3(S), zbar[..., None])[..., 0]).sum(axis=-1)
    w = mx.ones_like(nis)
    w_h = mx.clip(f.huber / mx.sqrt(mx.maximum(nis, 1e-30)), 1e-6, 1.0)
    w = mx.where(nis > f.huber2, w_h, w)
    Seff = S0 + r0 / (w * w)[:, None, None]
    K = mx.matmul(Pxz, inv3(Seff))
    dx = -mx.matmul(K, zbar[..., None])[..., 0]
    q_upd = qnorm(qmul(q1, q_from_rotvec(dx[..., :3])))
    P_upd = sym(P1 - mx.matmul(mx.matmul(K, Seff), mx.swapaxes(K, 1, 2)))
    Lp = chol9(sym(P1))
    spread = mx.swapaxes(Lp, -1, -2) * f.sqrtc
    vals = {"q_pre": q1, "P_pre": P1, "L": Lp, "sigma_spread": spread,
            "xs": xs, "qs": qs, "z": z, "zbar": zbar, "S0": S0, "S": S,
            "Seff": Seff, "K": K, "dx": dx, "P_upd": P_upd, "q_upd": q_upd}
    sc = {"cond_S": float(np.linalg.cond(np.asarray(S[0], dtype=np.float64))),
          "diag_L": np.diag(np.asarray(Lp[0])).tolist(),
          "diag_P_upd": np.diag(np.asarray(P_upd[0])).tolist(),
          "zbar": np.asarray(zbar[0]).tolist()}
    return {k2: np.asarray(v[0] if v.ndim > 1 and v.shape[0] == 1 else v,
                           dtype=np.float64) for k2, v in vals.items()}, sc


def run(dtype, device, lanes, k_init, k_upd):
    bp = target_bp(); f = QraBatch(bp, dtype, device, compile_step=False)
    state = f.init_state(1)
    L = lanes
    for k in range(0, k_init + 1):
        qm = L["q_meas"][0, k][None, :]; vv = bool(L["st_valid"][0, k])
        om = L["omega"][0, k][None, :]; sg = L["sigma"][0, k][None]
        dt = L["dt_arr"][0, k][None]
        state, _ = f._step(*state, mx.array(qm, dtype=dtype), mx.array(vv),
                           mx.array(om, dtype=dtype), mx.array(sg, dtype=dtype),
                           mx.array(dt, dtype=dtype))
    qm = L["q_meas"][0, k_upd][None, :]; vv = bool(L["st_valid"][0, k_upd])
    om = L["omega"][0, k_upd][None, :]; sg = L["sigma"][0, k_upd][None]
    dt = L["dt_arr"][0, k_upd][None]
    q1 = state[0]; qpre = np.asarray(q1[0], dtype=np.float64)
    vals, sc = update_quantities(f, state, k_upd, L, qm, vv, om, sg, dt)
    vals["q_pre"] = qpre
    return vals, sc


if __name__ == "__main__":
    L = make_mission_lanes(2, True)
    v = L["st_valid"][0]
    first = int(np.flatnonzero(v)[0])
    # first update = first valid frame at which the lane is already initialised
    upd = first + 1
    while upd < len(v) and not bool(v[upd]):
        upd += 1
    print("first valid", first, "first update", upd, "t", L["t"][0, upd], flush=True)
    vals64, sc64 = run(mx.float64, mx.cpu, L, first, upd)
    vals32, sc32 = run(mx.float32, mx.gpu, L, first, upd)
    order = ["q_pre", "P_pre", "L", "sigma_spread", "xs", "z", "zbar",
             "S0", "S", "Seff", "K", "dx", "P_upd", "q_upd"]
    rows = []
    first_bad = None
    for name in order:
        r = rel(vals32[name], vals64[name])
        rows.append((name, r, float(np.linalg.norm(vals32[name] - vals64[name])),
                     float(np.linalg.norm(vals64[name]))))
        if first_bad is None and r > 1e-3:
            first_bad = (name, r)
    qpre_ang = float(dtheta_rel_deg(vals32["q_pre"], vals64["q_pre"]))
    qupd_ang = float(dtheta_rel_deg(vals32["q_upd"], vals64["q_upd"]))
    out = {"first_valid": first, "first_update": upd, "t": float(L["t"][0, upd]),
           "rel": {n: r for n, r, _, _ in rows},
           "first_over_1e-3": first_bad,
           "q_pre_angle_deg": qpre_ang, "q_upd_angle_deg": qupd_ang,
           "cond_S_fp64": sc64["cond_S"], "cond_S_fp32": sc32["cond_S"],
           "diag_L_fp64": sc64["diag_L"], "diag_L_fp32": sc32["diag_L"],
           "zbar_fp64": sc64["zbar"], "zbar_fp32": sc32["zbar"],
           "diag_P_upd_fp32": sc32["diag_P_upd"]}
    print(json.dumps(out, indent=1))
    json.dump(out, open(os.path.join(HERE, "phase_c0_forensic.json"), "w"), indent=1)