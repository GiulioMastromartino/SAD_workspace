#!/usr/bin/env python3
"""D1c/d/e/f: op audit, weight quantization, C10 direct, S0 amplification."""
import os, sys, json
import numpy as np
import mlx.core as mx
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "Python"))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "Python", "SAD_Project", "python"))
from target_config import target_bp
from mission_lanes import make_mission_lanes
from phase2_mlx import QraBatch, dtheta_rel_deg
L = make_mission_lanes(2, True)
out = {}

# ---- D1c: MLX fp32 CPU vs GPU and NumPy all-fp32, steps 140-150 ----
def mlx_run(dev, T=151):
    f = QraBatch(target_bp(), mx.float32, dev, compile_step=False)
    st = f.init_state(2); q = np.zeros((T, 2, 4)); P = np.zeros((T, 2, 9, 9))
    for k in range(T):
        st, dg = f._step(*st, mx.array(L["q_meas"][:, k]), mx.array(L["st_valid"][:, k]),
                         mx.array(L["omega"][:, k]), mx.array(L["sigma"][:, k]),
                         mx.array(L["dt_arr"][:, k]))
        mx.eval(st, dg); q[k] = np.asarray(st[0]); P[k] = np.asarray(st[3])
    return q, P

qc, Pc = mlx_run(mx.cpu); qg, Pg = mlx_run(mx.gpu)
d = dtheta_rel_deg(qc, qg)
first = None
for k in range(1, 151):
    relP = np.linalg.norm(Pc[k] - Pg[k]) / (np.linalg.norm(Pc[k]) + 1e-300)
    if d[k].max() > 4 * np.finfo(np.float32).eps or relP > 4 * np.finfo(np.float32).eps:
        first = {"step": k, "q_diff_deg": float(d[k].max()), "P_rel": float(relP)}; break
out["d1c"] = {"cpu_vs_gpu_first": first, "max_q_diff_140_150": float(d[140:151].max()),
              "nonzero_steps": [int(k) for k in range(140, 151) if d[k].max() > 0]}
# NumPy all-fp32 stage comparison at 147 (from MixedQra cumulative)
try:
    from phase_c_variants import MixedQra, params_from_bp, rel
    f = MixedQra(params_from_bp(target_bp()), sigma_q32=True, z32=True, p32=True,
                 sums32=True, q_store32=True, q_prop32=True, q_norm32=True)
    for k in range(148):
        f.step(bool(L["st_valid"][0, k]), L["q_meas"][0, k], L["omega"][0, k],
               L["sigma"][0, k], float(L["dt_arr"][0, k]))
    out["d1c"]["numpy_all32_q_vs_mlx_cpu_147_deg"] = float(
        dtheta_rel_deg(f.q, qc[147, 0]))
    out["d1c"]["numpy_all32_P_rel_vs_mlx_cpu_147"] = float(
        np.linalg.norm(f.Pmat - Pc[147, 0]) / (np.linalg.norm(Pc[147, 0]) + 1e-300))
except Exception as e:
    out["d1c"]["numpy_error"] = str(e)

# ---- D1d: weight quantization ----
f64 = QraBatch(target_bp(), mx.float64, mx.cpu, compile_step=False)
f32 = QraBatch(target_bp(), mx.float32, mx.cpu, compile_step=False)
wM = np.asarray(f64.wM); wC = np.asarray(f64.wC)
out["d1d"] = {
    "sum_wM_fp64": float(wM.sum()), "sum_wC_fp64": float(wC.sum()),
    "sum_wM_fp32": float(np.float32(wM).sum(dtype=np.float64)),
    "sum_wC_fp32": float(np.float32(wC).sum(dtype=np.float64)),
    "sum_wM_mx32": float(np.asarray(f32.wM).sum()),
    "sum_wC_mx32": float(np.asarray(f32.wC).sum()),
    "wM0": float(wM[0]), "w_i": float(wM[1]), "wC0": float(wC[0]),
}

# ---- D1e: C10 vs base, first 13k ----
try:
    z10 = np.load(os.path.join(HERE, "data", "phase_c_c10_q.npz"))
    zb = np.load(os.path.join(HERE, "data", "phase_c_base_q.npz"))
    q10 = z10["q_hist"][:13000]; qb = zb["q_hist"][:13000]
    dd = dtheta_rel_deg(q10, qb)
    out["d1e"] = {"max_deg_first13k": float(np.nanmax(dd)),
                  "per_lane_max": np.nanmax(dd, axis=0).tolist(),
                  "first_gt_gate": [int(np.flatnonzero(dd[:, i] > 2.427e-4)[0]) if np.any(dd[:, i] > 2.427e-4) else -1 for i in range(dd.shape[1])]}
except Exception as e:
    out["d1e"] = {"error": str(e)}

# ---- D1f: MLX V0 S0 amplification at first S0 > 100R ----
# Re-run fp32 GPU to the first step where trace S0 > 100 R (R=sigma^2)
f = QraBatch(target_bp(), mx.float32, mx.gpu, compile_step=False)
st = f.init_state(2); hit = None
for k in range(600):
    st, dg = f._step(*st, mx.array(L["q_meas"][:, k]), mx.array(L["st_valid"][:, k]),
                     mx.array(L["omega"][:, k]), mx.array(L["sigma"][:, k]),
                     mx.array(L["dt_arr"][:, k]))
    mx.eval(st, dg)
    trS0 = np.asarray(dg[12]); R = np.asarray(L["sigma"][:, k]) ** 2
    if np.any(trS0 > 100 * R):
        i = int(np.argmax(trS0 > 100 * R))
        hit = {"step": k, "lane": i, "trS0": float(trS0[i]), "R": float(R[i]),
               "ratio": float(trS0[i] / R[i]),
               "nis": float(np.asarray(dg[0])[i]), "K": float(np.asarray(dg[10])[i])}
        # recompute the S0 decomposition at this state (prior P, z0, zbar, weights)
        q, b, bst, P, init, rd, coast, streak, consistent, prev = st
        xs, qs = f._sigma(q, b, bst, P)
        qm = L["q_meas"][i, k][None, :]
        qmb = mx.array(qm)
        qmf = mx.qmul if hasattr(mx, "qmul") else None  # not used; placeholder
        break
out["d1f"] = hit
print(json.dumps(out, indent=1))
json.dump(out, open(os.path.join(HERE, "phase_d_d1cdef.json"), "w"), indent=1)