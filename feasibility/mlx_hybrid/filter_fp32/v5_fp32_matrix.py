#!/usr/bin/env python3
"""fp32 matrix vs the MLX V5 fp64 reference (Gate P reference run).

Rows: MLX V5 fp32 CPU, MLX V5 fp32 GPU, NumPy V5 fp32 (state fp32, weights
fp64).  Columns: 0-300, 0-3000, 0-20000, N=8, post-init.
"""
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

ROWS = (("mlx_fp32_cpu", "data/gate_mx32_cpu_20000.npz"),
        ("mlx_fp32_gpu", "data/gate_mx32_gpu_20000.npz"),
        ("numpy_fp32", "data/gate_np32_20000.npz"))
SPANS = (300, 3000, 20000)
QKEYS = ("P_pre", "L", "zbar", "S0", "S", "K", "P_upd", "q_upd", "P_post",
         "q_post")


def main():
    ref = np.load(os.path.join(HERE, "data", "gate_mx64_20000.npz"))
    g = json.loads(str(ref["guard"]))
    N = g["N"]
    inits = [g["lanes"][str(i)]["init_step"] for i in range(N)]
    out = {}
    for name, path in ROWS:
        z = np.load(os.path.join(HERE, path))
        assert_guard(g, json.loads(str(z["guard"])), name)
        for lane in range(N):
            if [str(x) for x in ref["step_hash_%d" % lane]] != \
               [str(x) for x in z["step_hash_%d" % lane]]:
                raise AssertionError("%s lane %d inputs differ" % (name, lane))
        qr = ref["q"]
        qt = z["q"]
        d = dtheta_rel_deg(qt, qr)
        row = {}
        for span in SPANS:
            mask = np.zeros((span, N), dtype=bool)
            for i in range(N):
                mask[inits[i]:, i] = True
            dv = d[:span][mask]
            first = {}
            for th in (1e-12, 1e-9, 1e-6, 1e-4, 2.427e-4, 1e-2, 1.0, 10.0):
                first["%g" % th] = [
                    int(inits[i] + np.flatnonzero(d[inits[i]:span, i] > th)[0])
                    if np.any(d[inits[i]:span, i] > th) else -1
                    for i in range(N)]
            row["%d" % span] = {
                "max_deg": float(np.nanmax(dv)),
                "rms_deg": float(np.sqrt(np.nanmean(dv ** 2))),
                "max_step": int(np.unravel_index(
                    np.nanargmax(np.where(mask, d[:span], -1)), d[:span].shape)[0]),
                "max_lane": int(np.unravel_index(
                    np.nanargmax(np.where(mask, d[:span], -1)), d[:span].shape)[1]),
                "first_over": first}
        quant = {}
        for k in (150, 300, 1000, 3000, 19999):
            qrow = {}
            for key in QKEYS:
                kk = "%s_%d" % (key, k)
                if kk not in ref.files or kk not in z.files:
                    continue
                A = np.asarray(ref[kk], dtype=np.float64)
                B = np.asarray(z[kk], dtype=np.float64)
                if not (np.all(np.isfinite(A)) and np.all(np.isfinite(B))):
                    qrow[key] = {"nan": True}
                    continue
                ab = float(np.linalg.norm(A - B))
                qrow[key] = {"abs": ab,
                             "rel": ab / max(float(np.linalg.norm(A)), 1e-300)}
            quant[str(k)] = qrow
        row["quant"] = quant
        out[name] = row
        print(name, {s: (round(row[s]["max_deg"], 6), round(row[s]["rms_deg"], 6))
                     for s in ("300", "3000", "20000")}, flush=True)
    json.dump(out, open(os.path.join(HERE, "v5_fp32_matrix.json"), "w"), indent=1)
    print("DONE v5_fp32_matrix.json", flush=True)


if __name__ == "__main__":
    main()