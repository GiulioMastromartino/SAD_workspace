#!/usr/bin/env python3
"""D0a: event forensics around decimated step ~13157 (2625 s), 2 lanes."""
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
from phase_c_variants import MixedQra, params_from_bp

L = make_mission_lanes(2, True)
K = 13157
W0, W1 = K - 20, K + 50


def qerr(a, b):
    return float(dtheta_rel_deg(a, b))


# C++ with filter diagnostics
cpp = []
for seed in (7100, 7101):
    bp = target_bp(history=True)
    bp.est_qraukf = True; bp.est_bank_n = 1; bp.est_decimate = True
    bp.qraukf_adapt = False; bp.record_filter_diag = True
    r = sad = sys.modules.get("sad_py")
    import sad_py
    r = sad_py.run_mission_batch(1, seed, bp)
    n = len(r["hist_t"])
    qh = np.asarray(r["hist_qhat"]).reshape(n, 4)
    ft = np.asarray(r.get("hist_filt_t", []))
    fi = np.asarray(r.get("hist_filt_innov", [])).reshape(-1, 3) if len(r.get("hist_filt_innov", [])) else np.zeros((0, 3))
    fS = np.asarray(r.get("hist_filt_S", [])).reshape(-1, 3, 3) if len(r.get("hist_filt_S", [])) else np.zeros((0, 3, 3))
    fn = np.asarray(r.get("hist_nis", []))
    cpp.append({"q": qh, "ft": ft, "innov": fi, "S": fS, "nis": fn,
                "t": np.asarray(r["hist_t"]), "valid": np.asarray(r["hist_st_valid"]),
                "fresh": np.asarray(r["hist_st_fresh"])})

# NumPy fp64 base with flags
params = params_from_bp(target_bp())
nf = [MixedQra(params), MixedQra(params)]
nq = np.zeros((len(L["t"][0]), 2, 4)); nrec = []
for k in range(len(nq)):
    row = []
    for i in range(2):
        f = nf[i]
        f.step(bool(L["st_valid"][i, k]), L["q_meas"][i, k], L["omega"][i, k],
               L["sigma"][i, k], float(L["dt_arr"][i, k]))
        b = f.last
        row.append({"nis": b.get("nis"), "hard": b.get("hard"),
                    "bias": b.get("bias_gated"), "huber": b.get("huber_w"),
                    "reset": b.get("reset"), "coast": f.coast,
                    "trP": b.get("traceP"), "zbar": b.get("zbar")})
    nrec.append(row); nq[k] = [f.q for f in nf]

# MLX fp64 with diag
f = QraBatch(target_bp(), mx.float64, mx.cpu, compile_step=False)
st = f.init_state(2); mq = np.zeros((len(nq), 2, 4)); mrec = []
for k in range(len(nq)):
    st, dg = f._step(*st, mx.array(L["q_meas"][:, k]), mx.array(L["st_valid"][:, k]),
                     mx.array(L["omega"][:, k]), mx.array(L["sigma"][:, k]),
                     mx.array(L["dt_arr"][:, k]))
    mx.eval(st, dg); mq[k] = np.asarray(st[0])
    mrec.append([{"nis": float(np.asarray(dg[0])[i]), "hard": bool(np.asarray(dg[3])[i]),
                  "reset": bool(np.asarray(dg[4])[i]), "bias": bool(np.asarray(dg[5])[i]),
                  "huber": float(np.asarray(dg[9])[i]), "kn": float(np.asarray(dg[10])[i]),
                  "trP": float(np.asarray(dg[11])[i]), "trS0": float(np.asarray(dg[12])[i])}
                 for i in range(2)])


def window(q, first=0):
    rows = []
    for k in range(max(0, W0), min(W1, len(q))):
        rows.append({"k": k, "t": float(L["t"][0, k]), "q": q[k].tolist()})
    return rows


out = {"K": K, "window": [W0, W1]}
for i in range(2):
    c = cpp[i]; n = nq[:, i]; m = mq[:, i]
    # C++ NIS at the event: hist_nis is consistency-history (measurement times);
    # use hist_filt_innov/S to recompute when available.
    rows = []
    for k in range(max(0, W0), min(W1, len(c["q"]))):
        ft_i = np.flatnonzero(np.abs(c["ft"] - c["t"][k]) < 1e-9) if len(c["ft"]) else np.array([], int)
        j = int(ft_i[0]) if ft_i.size else -1
        nis_c = float("nan")
        if j >= 0 and j < len(c["innov"]):
            try:
                nis_c = float(c["innov"][j] @ np.linalg.solve(c["S"][j], c["innov"][j]))
            except Exception:
                pass
        rows.append({"k": k, "t": float(c["t"][k]),
                     "err_np": qerr(n[k], c["q"][k]), "err_mlx": qerr(m[k], c["q"][k]),
                     "q_cpp": c["q"][k].tolist(), "q_np": n[k].tolist(), "q_mlx": m[k].tolist(),
                     "nis_cpp": nis_c, "nis_np": nrec[k][i].get("nis"),
                     "nis_mlx": mrec[k][i]["nis"],
                     "np": {x: nrec[k][i].get(x) for x in ("hard", "bias", "huber", "reset", "coast", "trP")},
                     "mlx": {x: mrec[k][i].get(x) for x in ("hard", "bias", "huber", "reset", "kn", "trP", "trS0")},
                     "valid": bool(c["valid"][k]), "fresh": bool(c["fresh"][k])})
    out["lane%d" % i] = rows
json.dump(out, open(os.path.join(HERE, "phase_d_d0a.json"), "w"), indent=1)
for i in range(2):
    print("lane", i)
    for r in out["lane%d" % i]:
        print({x: (round(r[x], 6) if isinstance(r[x], float) else r[x])
               for x in ("k", "t", "err_np", "err_mlx", "nis_cpp", "nis_np", "nis_mlx",
                         "np", "mlx", "valid", "fresh")})