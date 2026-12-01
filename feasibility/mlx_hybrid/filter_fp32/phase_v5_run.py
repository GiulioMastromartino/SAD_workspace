#!/usr/bin/env python3
"""Tier 0 (0a/0b/0c) + V5 form/fp32 track (N=2) with flags."""
import os, sys, json, hashlib
import numpy as np
import mlx.core as mx
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "Python"))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "Python", "SAD_Project", "python"))
from target_config import target_bp
from mission_lanes import make_mission_lanes
from phase2_mlx import dtheta_rel_deg
from phase_c_variants import MixedQra, params_from_bp, rel, GATE_MAX, GATE_RMS
from v5_deviation_ukf import DevUKF
import sad_py

L = make_mission_lanes(2, True)
out = {}


def h(q):
    return hashlib.sha256(np.ascontiguousarray(np.asarray(q, dtype=np.float64)).tobytes()).hexdigest()


def v2bp(history=True):
    b = target_bp(history=history); b.qraukf_alpha = 1.0; b.qraukf_beta = 0.0
    b.qraukf_kappa = 0.0; b.est_qraukf = True; b.est_bank_n = 1
    b.est_decimate = True; b.qraukf_adapt = False
    return b


# ---- 0a C++ V0 vs V2, N=8 on same lanes ----
L8 = make_mission_lanes(8, True)
c0 = []; c2 = []
for i, seed in enumerate(L8["seeds"]):
    b = target_bp(history=True); b.est_qraukf = True; b.est_bank_n = 1
    b.est_decimate = True; b.qraukf_adapt = False
    r = sad_py.run_mission_batch(1, int(seed), b)
    c0.append(np.asarray(r["hist_qhat"]).reshape(-1, 4))
    b = v2bp(); r = sad_py.run_mission_batch(1, int(seed), b)
    c2.append(np.asarray(r["hist_qhat"]).reshape(-1, 4))
q0 = np.stack(c0); q2 = np.stack(c2)
d = dtheta_rel_deg(q0, q2)
out["0a"] = {"sha_v0": h(q0), "sha_v2": h(q2), "bit_identical": h(q0) == h(q2),
             "max_deg": float(np.nanmax(d)), "rms_deg": float(np.sqrt(np.nanmean(d ** 2))),
             "note": "N=8, decimated, same seeds"}

# ---- 0b NumPy V0 vs V2 fp64, N=2 first 13k ----
p0 = params_from_bp(target_bp()); p2 = params_from_bp(v2bp(False))
qs = {}
for name, pp in (("v0", p0), ("v2", p2)):
    fs = [MixedQra(pp) for _ in range(2)]
    q = np.zeros((13000, 2, 4))
    for k in range(13000):
        for i in range(2):
            fs[i].step(bool(L["st_valid"][i, k]), L["q_meas"][i, k], L["omega"][i, k],
                       L["sigma"][i, k], float(L["dt_arr"][i, k]))
        q[k] = [f.q for f in fs]
    qs[name] = q
d = dtheta_rel_deg(qs["v0"], qs["v2"])
out["0b"] = {"max_deg": float(np.nanmax(d)), "rms_deg": float(np.sqrt(np.nanmean(d ** 2))),
             "sha_v0": h(qs["v0"]), "sha_v2": h(qs["v2"]), "span": "2 lanes, first 13000 steps"}

# ---- 0c paired fp32 vs fp64, existing data ----
def pair(f32, f64, span):
    d = dtheta_rel_deg(f32[:span], f64[:span])
    return {"max": float(np.nanmax(d)), "rms": float(np.sqrt(np.nanmean(d ** 2))),
            "tmax_step": int(np.unravel_index(np.nanargmax(d), d.shape)[0])}
try:
    z2f = np.load(os.path.join(HERE, "data", "v2_fp32.npz"))["q"]
    z2d = np.load(os.path.join(HERE, "data", "v2_fp64.npz"))["q"]
    out["0c_v2"] = {"pre_event": pair(z2f, z2d, 13000),
                    "full": pair(z2f, z2d, z2f.shape[0])}
except Exception as e:
    out["0c_v2"] = {"error": str(e)}
try:
    z0f = np.load(os.path.join(HERE, "data", "c0a_v0_q.npz"))["q_hist"]
    z0d = np.load(os.path.join(HERE, "data", "phase_c_base_q.npz"))["q_hist"]
    out["0c_v0"] = {"pre_event": pair(z0f, z0d, 13000),
                    "full": pair(z0f, z0d, min(z0f.shape[0], z0d.shape[0]))}
except Exception as e:
    out["0c_v0"] = {"error": str(e)}

# ---- V5 fp64 vs C++ V0 (pre-event), and vs absolute form ----
fv = [DevUKF(p0) for _ in range(2)]
qv = np.zeros((13000, 2, 4)); last = None
for k in range(13000):
    for i in range(2):
        fv[i].step(bool(L["st_valid"][i, k]), L["q_meas"][i, k], L["omega"][i, k],
                   L["sigma"][i, k], float(L["dt_arr"][i, k]))
        if k == 147 and i == 0:
            last = dict(fv[i].last)
    qv[k] = [f.q for f in fv]
cpp = np.transpose(np.stack(c0[:2])[:, :13000], (1, 0, 2))
d = dtheta_rel_deg(qv, cpp)
out["v5_fp64_vs_cpp"] = {"max_deg": float(np.nanmax(d)), "rms_deg": float(np.sqrt(np.nanmean(d ** 2))),
                         "span": "2 lanes, first 13000 steps"}
d = dtheta_rel_deg(qv, qs["v0"])
out["v5_form_vs_abs"] = {"max_deg": float(np.nanmax(d)), "rms_deg": float(np.sqrt(np.nanmean(d ** 2)))}
out["v5_step147"] = {"P_pre": float(np.linalg.norm(last["P_pre"])),
                     "L": float(np.linalg.norm(last["L"])),
                     "zbar": last["zbar"].tolist(), "S0": float(np.linalg.norm(last["S0"])),
                     "condS": float(np.linalg.cond(last["S"]))}

# ---- V5 fp32 NumPy full (state cast each step) ----
ff = [DevUKF(p0, dtype=np.float32) for _ in range(2)]
qf = np.zeros((L["q_hat"].shape[1], 2, 4)); last32 = None
for k in range(qf.shape[0]):
    for i in range(2):
        ff[i].step(bool(L["st_valid"][i, k]), L["q_meas"][i, k], L["omega"][i, k],
                   L["sigma"][i, k], float(L["dt_arr"][i, k]))
        if k == 147 and i == 0:
            last32 = dict(ff[i].last)
    qf[k] = [f.q for f in ff]
cpp2 = np.transpose(np.stack(c0[:2])[:, :qf.shape[0]], (1, 0, 2))
d = dtheta_rel_deg(qf, cpp2)
m = L["st_valid"].T
v = d[m]
first = [int(np.flatnonzero(L["st_valid"][i])[0]) for i in range(2)]
cross = {}
for th in (0.01, 1.0, 10.0):
    cross[str(th)] = [int(first[i] + np.flatnonzero(d[first[i]:, i] > th)[0])
                      if np.any(d[first[i]:, i] > th) else -1 for i in range(2)]
out["v5_fp32"] = {"max": float(np.nanmax(v)), "rms": float(np.sqrt(np.nanmean(v ** 2))),
                  "cross": cross, "first_bad": [int(first[i] + np.flatnonzero(d[first[i]:, i] > GATE_MAX)[0])
                                                if np.any(d[first[i]:, i] > GATE_MAX) else -1 for i in range(2)],
                  "step147": {"P_pre": float(np.linalg.norm(last32["P_pre"])),
                              "L": float(np.linalg.norm(last32["L"])),
                              "zbar": last32["zbar"].tolist(),
                              "S0": float(np.linalg.norm(last32["S0"])),
                              "condS": float(np.linalg.cond(last32["S"]))}}
print(json.dumps(out, indent=1))
json.dump(out, open(os.path.join(HERE, "phase_v5_results.json"), "w"), indent=1)
np.savez_compressed(os.path.join(HERE, "data", "v5_fp32.npz"), q=qf, d=d)
np.savez_compressed(os.path.join(HERE, "data", "v5_fp64.npz"), q=qv, d=dtheta_rel_deg(qv, cpp))