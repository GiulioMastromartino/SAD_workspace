#!/usr/bin/env python3
"""Revised fp32 matrix: MLX fp32 CPU/GPU, strict all-fp32 NumPy, hybrid NumPy.

Reference = MLX V5 fp64 CPU (gate_mx64_20000).  Replaces the hybrid NumPy
row of v5_fp32_matrix.json with the true-fp32 row and keeps the hybrid for
comparison.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, ".."),
                os.path.join(HERE, "..", "..", "..", "Python"),
                os.path.join(HERE, "..", "..", "..", "Python", "SAD_Project", "python")]

from phase2_mlx import dtheta_rel_deg  # noqa: E402
from v5_lane_guard import assert_guard  # noqa: E402

ROWS = (("mlx_fp32_cpu", "data/gate_mx32_cpu_20000.npz"),
        ("mlx_fp32_gpu", "data/gate_mx32_gpu_20000.npz"),
        ("numpy_true_fp32", "data/np32s_20000.npz"),
        ("numpy_hybrid_fp32", "data/gate_np32_20000.npz"))
SPANS = (300, 3000, 20000)


def main():
    ref = np.load(os.path.join(HERE, "data", "gate_mx64_20000.npz"))
    g = json.loads(str(ref["guard"]))
    N = g["N"]
    inits = [g["lanes"][str(i)]["init_step"] for i in range(N)]
    qr = ref["q"]
    out = {}
    for name, path in ROWS:
        z = np.load(os.path.join(HERE, path))
        assert_guard(g, json.loads(str(z["guard"])), name)
        d = dtheta_rel_deg(z["q"], qr)
        row = {}
        for span in SPANS:
            m = np.zeros((span, N), bool)
            for i in range(N):
                m[inits[i]:, i] = True
            dv = d[:span][m]
            first = {}
            for th in (1e-4, 2.427e-4, 1e-2, 1.0):
                first["%g" % th] = [
                    int(inits[i] + np.flatnonzero(d[inits[i]:span, i] > th)[0])
                    if np.any(d[inits[i]:span, i] > th) else -1 for i in range(N)]
            row["%d" % span] = {"max_deg": float(np.nanmax(dv)),
                                "rms_deg": float(np.sqrt(np.nanmean(dv ** 2))),
                                "first_over": first}
        out[name] = row
        print(name, {s: (row[s]["max_deg"], row[s]["rms_deg"])
                     for s in ("300", "3000", "20000")}, flush=True)
    pair = {}
    a = np.load(os.path.join(HERE, "data", "np32s_20000.npz"))["q"]
    b = np.load(os.path.join(HERE, "data", "gate_mx32_cpu_20000.npz"))["q"]
    for span in SPANS:
        m = np.zeros((span, N), bool)
        for i in range(N):
            m[inits[i]:, i] = True
        d = dtheta_rel_deg(a[:span], b[:span])[m]
        pair["%d" % span] = {"max_deg": float(np.nanmax(d)),
                             "rms_deg": float(np.sqrt(np.nanmean(d ** 2)))}
    out["pair_numpy_true_vs_mlx"] = pair
    json.dump(out, open(os.path.join(HERE, "v5_fp32_matrix_true.json"), "w"), indent=1)
    print("DONE v5_fp32_matrix_true.json", flush=True)


if __name__ == "__main__":
    main()