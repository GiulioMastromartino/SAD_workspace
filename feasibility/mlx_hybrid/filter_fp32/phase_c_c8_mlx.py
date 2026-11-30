#!/usr/bin/env python3
"""C8 on the actual MLX V0 (fp32 vs fp64) + fp64-vs-C++ 14k check."""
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

L = make_mission_lanes(2, True); bp = target_bp()
T = 600


def run(dtype, device, steps):
    f = QraBatch(bp, dtype, device, compile_step=False)
    st = f.init_state(2)
    q = np.zeros((steps, 2, 4)); rec = []
    for k in range(steps):
        qm = mx.array(L["q_meas"][:, k], dtype=dtype)
        vv = mx.array(L["st_valid"][:, k])
        om = mx.array(L["omega"][:, k], dtype=dtype)
        sg = mx.array(L["sigma"][:, k], dtype=dtype)
        dt = mx.array(L["dt_arr"][:, k], dtype=dtype)
        st, dg = f._step(*st, qm, vv, om, sg, dt)
        mx.eval(st, dg)
        q[k] = np.asarray(st[0])
        rec.append([np.asarray(x) for x in dg])
    return q, rec


q32, r32 = run(mx.float32, mx.gpu, T)
q64, r64 = run(mx.float64, mx.cpu, T)
d = dtheta_rel_deg(q32, q64)
first1 = []
for i in range(2):
    f0 = int(np.flatnonzero(L["st_valid"][i])[0])
    idx = np.flatnonzero(d[f0:, i] > 1.0)
    first1.append(int(f0 + idx[0]) if idx.size else -1)
diff = []
for i in range(2):
    f0 = int(np.flatnonzero(L["st_valid"][i])[0])
    for k in range(f0, T):
        a, b = r32[k], r64[k]
        # diag: nis, first, upd, hard, reset, bias_gated, infl, invalid, coast, w, kn, trP, trS0
        flags_a = (bool(a[3][i]), bool(a[4][i]), bool(a[5][i]), float(a[9][i]))
        flags_b = (bool(b[3][i]), bool(b[4][i]), bool(b[5][i]), float(b[9][i]))
        if flags_a[:3] != flags_b[:3] or abs(flags_a[3] - flags_b[3]) > 1e-6:
            diff.append({"lane": i, "step": k, "t": float(L["t"][i, k]),
                         "hard32": flags_a[0], "hard64": flags_b[0],
                         "reset32": flags_a[1], "reset64": flags_b[1],
                         "bias32": flags_a[2], "bias64": flags_b[2],
                         "huber32": flags_a[3], "huber64": flags_b[3],
                         "nis32": float(a[0][i]), "nis64": float(b[0][i]),
                         "K32": float(a[10][i]), "K64": float(b[10][i]),
                         "trP32": float(a[11][i]), "trP64": float(b[11][i]),
                         "trS032": float(a[12][i]), "trS064": float(b[12][i])})
            break
log = {}
for i, s in enumerate(first1):
    if s >= 0:
        log[i] = [{"step": k, "t": float(L["t"][i, k]), "err": float(d[k, i]),
                   "nis32": float(r32[k][0][i]), "nis64": float(r64[k][0][i]),
                   "K32": float(r32[k][10][i]), "K64": float(r64[k][10][i]),
                   "trP32": float(r32[k][11][i]), "trP64": float(r64[k][11][i]),
                   "trS032": float(r32[k][12][i]), "trS064": float(r64[k][12][i]),
                   "hard32": bool(r32[k][3][i]), "hard64": bool(r64[k][3][i]),
                   "reset32": bool(r32[k][4][i]), "reset64": bool(r64[k][4][i]),
                   "bias32": bool(r32[k][5][i]), "bias64": bool(r64[k][5][i]),
                   "huber32": float(r32[k][9][i]), "huber64": float(r64[k][9][i])}
                for k in range(max(0, s - 10), s + 1)]
out = {"first_gt_1deg_step": first1,
       "first_gt_1deg_t": [float(L["t"][i, s]) if s >= 0 else None for i, s in enumerate(first1)],
       "first_decision_diff": diff,
       "max_err_deg": float(np.nanmax(d)), "log": log}
print(json.dumps({k: out[k] for k in ("first_gt_1deg_step", "first_gt_1deg_t",
                                     "first_decision_diff", "max_err_deg")}, indent=1))
json.dump(out, open(os.path.join(HERE, "phase_c_c8_mlx.json"), "w"), indent=1)

# fp64 MLX vs C++ over 14k steps (base-event check)
T2 = 14000
q64b, _ = run(mx.float64, mx.cpu, T2)
dc = dtheta_rel_deg(q64b, np.transpose(L["q_hat"][:, :T2], (1, 0, 2)))
first = [int(np.flatnonzero(L["st_valid"][i, :T2])[0]) for i in range(2)]
fc = []
for i in range(2):
    idx = np.flatnonzero(dc[first[i]:, i] > 2.427e-4)
    fc.append(int(first[i] + idx[0]) if idx.size else -1)
out2 = {"T": T2, "max_deg": float(np.nanmax(dc)), "rms_deg": float(np.sqrt(np.nanmean(dc ** 2))),
        "first_bad": fc, "first_bad_t": [float(L["t"][i, s]) if s >= 0 else None
                                        for i, s in enumerate(fc)]}
print(json.dumps(out2, indent=1))
json.dump(out2, open(os.path.join(HERE, "phase_c_fp64_14k.json"), "w"), indent=1)