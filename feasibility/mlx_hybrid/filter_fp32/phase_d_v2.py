#!/usr/bin/env python3
"""D2 V2: alpha=1, kappa=0, beta=0; fp64 vs C++ V2; fp32 MLX."""
import os, sys, json, time
import numpy as np
import mlx.core as mx
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "Python"))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "Python", "SAD_Project", "python"))
from target_config import target_bp
from mission_lanes import make_mission_lanes
from phase2_mlx import QraBatch, dtheta_rel_deg
from phase_c_variants import MixedQra, params_from_bp, stats, rel, GATE_MAX, GATE_RMS

L = make_mission_lanes(2, True)
bp = target_bp(); bp.qraukf_alpha = 1.0; bp.qraukf_beta = 0.0; bp.qraukf_kappa = 0.0
params = params_from_bp(bp)
T = L["q_hat"].shape[1]
first = [int(np.flatnonzero(L["st_valid"][i])[0]) for i in range(2)]

# C++ V2 reference
cpp = []
import sad_py
for seed in (7100, 7101):
    b = target_bp(history=True); b.qraukf_alpha = 1.0; b.qraukf_beta = 0.0
    b.qraukf_kappa = 0.0; b.est_qraukf = True; b.est_bank_n = 1
    b.est_decimate = True; b.qraukf_adapt = False
    r = sad_py.run_mission_batch(1, seed, b)
    n = len(r["hist_t"]); cpp.append(np.asarray(r["hist_qhat"]).reshape(n, 4))

# fp64 NumPy V2, also capture step147
f = [MixedQra(params) for _ in range(2)]
q64 = np.zeros((T, 2, 4)); last = None
for k in range(T):
    for i in range(2):
        f[i].step(bool(L["st_valid"][i, k]), L["q_meas"][i, k], L["omega"][i, k],
                  L["sigma"][i, k], float(L["dt_arr"][i, k]))
        if k == 147 and i == 0:
            last = dict(f[i].last)
    q64[k] = [x.q for x in f]
d64 = dtheta_rel_deg(q64, np.transpose(np.stack(cpp), (1, 0, 2)))
pm = L["st_valid"].T
v = d64[pm]
out = {"T": T, "fp64_max": float(np.nanmax(v)), "fp64_rms": float(np.sqrt(np.nanmean(v**2))),
       "fp64_pass_max": bool(np.nanmax(v) <= 0.1 * GATE_MAX),
       "fp64_pass_rms": bool(np.sqrt(np.nanmean(v**2)) <= 0.1 * GATE_RMS),
       "step147": {"P_pre": float(np.linalg.norm(last["P_pre"])),
                   "zbar": last["zbar"].tolist(),
                   "S0": float(np.linalg.norm(last["S0"])),
                   "cond_S": float(np.linalg.cond(last["S"]))}}

# fp32 MLX V2
t0 = time.perf_counter()
fm = QraBatch(bp, mx.float32, mx.gpu, compile_step=False)
st = fm.init_state(2); q32 = np.zeros((T, 2, 4))
for k in range(T):
    st, _ = fm._step(*st, mx.array(L["q_meas"][:, k]), mx.array(L["st_valid"][:, k]),
                     mx.array(L["omega"][:, k]), mx.array(L["sigma"][:, k]),
                     mx.array(L["dt_arr"][:, k]))
    q32[k] = np.asarray(st[0])
wall = time.perf_counter() - t0
d32 = dtheta_rel_deg(q32, np.transpose(np.stack(cpp), (1, 0, 2)))
v32 = d32[pm]
out["fp32"] = {"wall_s": wall, "max": float(np.nanmax(v32)),
               "rms": float(np.sqrt(np.nanmean(v32**2))),
               "pass_max": bool(np.nanmax(v32) <= GATE_MAX),
               "pass_rms": bool(np.sqrt(np.nanmean(v32**2)) <= GATE_RMS),
               "first_bad": [int(first[i] + np.flatnonzero(d32[first[i]:, i] > GATE_MAX)[0]) if np.any(d32[first[i]:, i] > GATE_MAX) else -1 for i in range(2)],
               "cross_0.01": [int(first[i] + np.flatnonzero(d32[first[i]:, i] > 0.01)[0]) if np.any(d32[first[i]:, i] > 0.01) else -1 for i in range(2)],
               "cross_1": [int(first[i] + np.flatnonzero(d32[first[i]:, i] > 1.0)[0]) if np.any(d32[first[i]:, i] > 1.0) else -1 for i in range(2)]}
print(json.dumps(out, indent=1))
json.dump(out, open(os.path.join(HERE, "phase_d_v2.json"), "w"), indent=1)
np.savez_compressed(os.path.join(HERE, "data", "v2_fp64.npz"), q=q64, d=d64)
np.savez_compressed(os.path.join(HERE, "data", "v2_fp32.npz"), q=q32, d=d32)