#!/usr/bin/env python3
"""Gate P compare: MLX V5 vs NumPy V5 at one span, N lanes.

Asserts the lane guard (per-lane input hashes, init steps) and every per-step
input hash, then reports the post-init dtheta max/RMS and per-quantity
agreement at the capture steps.

Usage:
  python v5_gate_compare.py --ref data/gate_np64.npz --test data/gate_mx64.npz \
      --out v5_gate_p.json
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "Python"))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "Python", "SAD_Project", "python"))

from phase2_mlx import dtheta_rel_deg  # noqa: E402
from v5_lane_guard import assert_guard  # noqa: E402

QKEYS = ("P_pre", "L", "zbar", "S0", "S", "K", "P_upd", "q_upd", "b_upd",
         "bst_upd", "P_post", "q_post")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--tol", type=float, default=1e-9)
    ap.add_argument("--out", default=os.path.join(HERE, "v5_gate_p.json"))
    a = ap.parse_args()
    z = np.load(a.ref)
    m = np.load(a.test)
    gn = json.loads(str(z["guard"]))
    gm = json.loads(str(m["guard"]))
    assert_guard(gn, gm, "gate")
    for lane in range(gn["N"]):
        hn = [str(x) for x in z["step_hash_%d" % lane]]
        hm = [str(x) for x in m["step_hash_%d" % lane]]
        if hn != hm:
            bad = [k for k in range(len(hn)) if hn[k] != hm[k]]
            raise AssertionError("lane %d step inputs differ at %s"
                                 % (lane, bad[:5]))
    print("[guard] lanes %d steps %d: input hashes + init step match; "
          "per-step inputs match" % (gn["N"], gn["T"]), flush=True)

    qn = z["q"]
    qm = m["q"]
    T, N = qn.shape[0], qn.shape[1]
    d = dtheta_rel_deg(qm, qn)                      # (T,N)
    inits = [gn["lanes"][str(i)]["init_step"] for i in range(N)]
    mask = np.zeros_like(d, dtype=bool)
    for i in range(N):
        mask[inits[i]:, i] = True
    dv = d[mask]
    out = {"N": N, "T": T, "inits": inits,
           "max_deg": float(np.nanmax(dv)),
           "rms_deg": float(np.sqrt(np.nanmean(dv ** 2))),
           "max_step": int(np.unravel_index(np.nanargmax(np.where(mask, d, -1)),
                                            d.shape)[0]),
           "max_lane": int(np.unravel_index(np.nanargmax(np.where(mask, d, -1)),
                                            d.shape)[1]),
           "tol": a.tol, "pass": bool(np.nanmax(dv) <= a.tol)}
    # crossings per lane from init
    for th in (1e-12, 1e-10, 1e-9, 1e-4, 2.427e-4, 0.01, 1.0):
        first = []
        for i in range(N):
            seg = d[inits[i]:, i]
            idx = np.flatnonzero(seg > th)
            first.append(int(inits[i] + idx[0]) if idx.size else -1)
        out["first_over_%g" % th] = first
    # per-quantity at capture steps
    quant = {}
    for k in (150, 300, 1000, 3000, 19999):
        if k >= T:
            continue
        row = {}
        for key in QKEYS:
            kk = "%s_%d" % (key, k)
            if kk not in z.files or kk not in m.files:
                continue
            A = np.asarray(z[kk], dtype=np.float64)
            B = np.asarray(m[kk], dtype=np.float64)
            if not np.all(np.isfinite(A)) or not np.all(np.isfinite(B)):
                row[key] = {"nan": True}
                continue
            ab = float(np.linalg.norm(A - B))
            row[key] = {"abs": ab,
                        "rel": ab / max(float(np.linalg.norm(A)), 1e-300)}
        quant[str(k)] = row
    out["quant"] = quant
    print(json.dumps(out, indent=1), flush=True)
    json.dump(out, open(a.out, "w"), indent=1)
    print("DONE", a.out, flush=True)


if __name__ == "__main__":
    main()