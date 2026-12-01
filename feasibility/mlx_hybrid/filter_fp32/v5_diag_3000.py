#!/usr/bin/env python3
"""V5 diagnostics Steps 1-2: MLX fp64/CPU/GPU fp32 vs NumPy, 3000 steps."""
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

N = 2; T = 3000
L = make_mission_lanes(N, True); p = params_from_bp(target_bp())
out = {}

# NumPy fp64 and hybrid fp32
for tag, dt in (("numpy64", np.float64), ("numpy32", np.float32)):
    fs = [DevUKF(p, dtype=dt) for _ in range(N)]
    q = np.zeros((T, N, 4)); P = np.zeros((T, N, 9, 9)); b = np.zeros((T, N, 3))
    t0 = time.perf_counter()
    for k in range(T):
        for i in range(N):
            fs[i].step(bool(L["st_valid"][i, k]), L["q_meas"][i, k], L["omega"][i, k],
                       L["sigma"][i, k], float(L["dt_arr"][i, k]))
        q[k] = [f.q for f in fs]; P[k] = [f.Pmat for f in fs]; b[k] = [f.b for f in fs]
    np.savez_compressed(os.path.join(HERE, "data", "diag_%s.npz" % tag), q=q, P=P, b=b)
    out[tag] = {"wall_s": time.perf_counter() - t0, "q": q, "P": P, "b": b}

# MLX fp64 CPU and fp32 CPU/GPU, capture step 960
for tag, dt, dev in (("mlx64_cpu", mx.float64, mx.cpu),
                     ("mlx32_cpu", mx.float32, mx.cpu),
                     ("mlx32_gpu", mx.float32, mx.gpu)):
    t0 = time.perf_counter()
    d = DevMLX(p, dt, dev)
    q, f, last = run(d, L, T, capture=960)
    wall = time.perf_counter() - t0
    np.savez_compressed(os.path.join(HERE, "data", "diag_%s.npz" % tag), q=q)
    out[tag] = {"wall_s": wall, "q": q, "last": last}

qn = out["numpy64"]["q"]
for tag in ("numpy64", "numpy32", "mlx64_cpu", "mlx32_cpu", "mlx32_gpu"):
    d = dtheta_rel_deg(out[tag]["q"], qn); v = d[L["st_valid"][:, :T].T]
    first = [int(np.flatnonzero(L["st_valid"][i])[0]) for i in range(N)]
    def cross(th):
        return [int(first[i] + np.flatnonzero(d[first[i]:, i] > th)[0])
                if np.any(d[first[i]:, i] > th) else -1 for i in range(N)]
    out[tag]["max"] = float(np.nanmax(v)); out[tag]["rms"] = float(np.sqrt(np.nanmean(v ** 2)))
    out[tag]["cross_1e4"] = cross(1e-4); out[tag]["cross_gate"] = cross(2.427e-4)
    out[tag]["cross_0.01"] = cross(0.01); out[tag]["cross_1"] = cross(1.0)
    del out[tag]["q"]

# per-quantity at 960 for mlx CPU fp32 vs mlx fp64
if out["mlx32_cpu"]["last"] and out["mlx64_cpu"]["last"]:
    a = out["mlx32_cpu"]["last"]; b = out["mlx64_cpu"]["last"]
    relq = {}
    for x in ("P_pre", "S0", "K", "P_upd", "zbar"):
        relq[x] = float(np.linalg.norm(a[x] - b[x]) / (np.linalg.norm(b[x]) + 1e-300))
    out["quant960"] = relq
    out["quant960"]["traceP32"] = float(np.trace(a["P_pre"][0]))
    out["quant960"]["traceP64"] = float(np.trace(b["P_pre"][0]))
    out["quant960"]["Knorm32"] = float(np.linalg.norm(a["K"][0]))
    out["quant960"]["Knorm64"] = float(np.linalg.norm(b["K"][0]))
    out["quant960"]["logdet32"] = float(np.linalg.slogdet(a["P_pre"][0])[1])
    out["quant960"]["logdet64"] = float(np.linalg.slogdet(b["P_pre"][0])[1])
for tag in out:
    out[tag].pop("last", None)
    out[tag].pop("P", None)
    out[tag].pop("b", None)
print(json.dumps(out, indent=1))
json.dump(out, open(os.path.join(HERE, "v5_diag_3000.json"), "w"), indent=1)