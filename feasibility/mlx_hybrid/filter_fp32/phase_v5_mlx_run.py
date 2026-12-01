#!/usr/bin/env python3
"""V5 MLX fp64 vs NumPy, fp32 MLX CPU/GPU, Gate P, event survival (N=2 first)."""
import os, sys, json, time
import numpy as np
import mlx.core as mx
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "Python"))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "Python", "SAD_Project", "python"))
from target_config import target_bp
from mission_lanes import make_mission_lanes
from phase2_mlx import dtheta_rel_deg
from qraukf_port import params_from_bp
from v5_deviation_ukf import DevUKF
from v5_mlx import DevMLX, run

N = int(os.environ.get("V5N", "2")); STEPS = int(os.environ.get("V5T", "0"))
L = make_mission_lanes(N, True)
T = L["q_hat"].shape[1] if STEPS <= 0 else min(STEPS, L["q_hat"].shape[1])
p = params_from_bp(target_bp())
out = {"N": N, "T": T}
# NumPy V5 fp64
nf = [DevUKF(p) for _ in range(N)]
qn = np.zeros((T, N, 4))
for k in range(T):
    for i in range(N):
        nf[i].step(bool(L["st_valid"][i, k]), L["q_meas"][i, k], L["omega"][i, k],
                   L["sigma"][i, k], float(L["dt_arr"][i, k]))
    qn[k] = [f.q for f in nf]
# MLX V5 fp64 (pre-event only for speed)
pre = min(T, 13200)
t0 = time.perf_counter(); q64, f64, last64 = run(DevMLX(p, mx.float64, mx.cpu), L, pre, capture=147)
w64 = time.perf_counter() - t0
out["mlx64"] = {"wall_s": w64, "steps": pre,
                "vs_numpy_max": float(np.nanmax(dtheta_rel_deg(q64, qn[:pre]))),
                "vs_numpy_rms": float(np.sqrt(np.nanmean(dtheta_rel_deg(q64, qn[:pre]) ** 2)))}
# MLX V5 fp32 CPU/GPU full
res = {}
for name, dev, dtp in (("cpu", mx.cpu, mx.float32), ("gpu", mx.gpu, mx.float32)):
    print("start backend", name, flush=True)
    t0 = time.perf_counter(); q32, f32, l32 = run(DevMLX(p, dtp, dev), L, T, capture=147)
    wall = time.perf_counter() - t0
    d = dtheta_rel_deg(q32, qn)  # vs NumPy fp64
    m = L["st_valid"].T
    v = d[m]
    first = [int(np.flatnonzero(L["st_valid"][i])[0]) for i in range(N)]
    cross = {}
    for th in (0.01, 1.0, 10.0):
        cross[str(th)] = [int(first[i] + np.flatnonzero(d[first[i]:, i] > th)[0])
                          if np.any(d[first[i]:, i] > th) else -1 for i in range(N)]
    # Gate P vs MLX fp64, pre-event
    d64 = dtheta_rel_deg(q32[:pre], q64)
    v64 = d64[L["st_valid"][:, :pre].T]
    # decision discordance fp32 vs fp64
    disc = 0; firstdisc = -1
    for k in range(pre):
        for i in range(N):
            a = f32[k]; b = f64[k]
            if (bool(a[0][i]) != bool(b[0][i]) or bool(a[1][i]) != bool(b[1][i])
                    or bool(a[2][i]) != bool(b[2][i]) or abs(float(a[3][i]) - float(b[3][i])) > 1e-6):
                disc += 1
                if firstdisc < 0: firstdisc = k
    res[name] = {"wall_s": wall, "steps": T, "max": float(np.nanmax(v)),
                 "rms": float(np.sqrt(np.nanmean(v ** 2))),
                 "gateP_max_pre": float(np.nanmax(v64)), "gateP_rms_pre": float(np.sqrt(np.nanmean(v64 ** 2))),
                 "cross": cross, "first_bad": [int(first[i] + np.flatnonzero(d[first[i]:, i] > 2.427e-4)[0])
                                               if np.any(d[first[i]:, i] > 2.427e-4) else -1 for i in range(N)],
                 "discordance_steps": disc, "first_discordance": firstdisc,
                 "step147": {"P_pre_rel": float(np.linalg.norm(l32["P_pre"] - last64["P_pre"]) /
                                                (np.linalg.norm(last64["P_pre"]) + 1e-300)) if last64 else None,
                             "L_rel": float(np.linalg.norm(l32["L"] - last64["L"]) /
                                            (np.linalg.norm(last64["L"]) + 1e-300)) if last64 else None,
                             "zbar_rel": float(np.linalg.norm(l32["zbar"] - last64["zbar"]) /
                                               (np.linalg.norm(last64["zbar"]) + 1e-300)) if last64 else None,
                             "S0_rel": float(np.linalg.norm(l32["S0"] - last64["S0"]) /
                                             (np.linalg.norm(last64["S0"]) + 1e-300)) if last64 else None,
                             "condS": float(np.linalg.cond(l32["S"][0]))}}
out["fp32"] = res
print(json.dumps(out, indent=1))
json.dump(out, open(os.path.join(HERE, "v5_mlx_results_N%d.json" % N), "w"), indent=1)
np.savez_compressed(os.path.join(HERE, "data", "v5_mlx32_N%d.npz" % N), q=q32, d=d)
np.savez_compressed(os.path.join(HERE, "data", "v5_mlx64_N%d.npz" % N), q=q64, qn=qn[:pre])