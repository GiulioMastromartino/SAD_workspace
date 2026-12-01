#!/usr/bin/env python3
"""5c: throughput of the existing MLX V5 fp32 GPU path (accuracy irrelevant).

N in {64,1024,8192,32768}, 200 steps each, q and P evaluated after EVERY step
(the production cadence), plus the hard/reset masks.  5-step warm-up excluded.
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "Python"))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "Python", "SAD_Project", "python"))

import mlx.core as mx  # noqa: E402
from target_config import target_bp  # noqa: E402
from mission_lanes import make_mission_lanes  # noqa: E402
from qraukf_port import params_from_bp  # noqa: E402
from v5_mlx import DevMLX  # noqa: E402


def main():
    L = make_mission_lanes(8, True)
    p = params_from_bp(target_bp())
    T = 210
    warm = 10
    steps = 200
    out = {"eval": "q,P,hard,reset every step", "steps": steps,
           "warmup": warm, "rows": []}
    for n in (64, 1024, 8192, 32768):
        rep = int(np.ceil(n / 8))
        # (T, N, ...) replicated along the lane axis -> index [k] gives (n, ...)
        qm = np.tile(L["q_meas"].transpose(1, 0, 2), (1, rep, 1))[:, :n]
        om = np.tile(L["omega"].transpose(1, 0, 2), (1, rep, 1))[:, :n]
        sg = np.tile(L["sigma"].transpose(1, 0), (1, rep))[:, :n]
        dt = np.tile(L["dt_arr"].transpose(1, 0), (1, rep))[:, :n]
        vv = np.tile(L["st_valid"].transpose(1, 0), (1, rep))[:, :n]
        d = DevMLX(p, mx.float32, mx.gpu)
        d.init(n)
        mx.set_cache_limit(0)
        t0 = time.perf_counter()
        for k in range(T):
            d.step(mx.array(vv[k]), mx.array(qm[k], dtype=d.dtype),
                   mx.array(om[k], dtype=d.dtype),
                   mx.array(sg[k], dtype=d.dtype),
                   mx.array(dt[k], dtype=d.dtype))
            hard = d.last.get("hard", mx.zeros((n,), dtype=mx.bool_))
            reset = d.last.get("reset", mx.zeros((n,), dtype=mx.bool_))
            mx.eval(d.q, d.Pmat, hard, reset)
            d.last = {}
            if k == warm:
                t0 = time.perf_counter()
            if k % 50 == 0:
                mx.clear_cache()
        wall = time.perf_counter() - t0
        row = {"N": n, "wall_s": wall, "ms_per_step": 1e3 * wall / steps,
               "lane_steps_per_s": n * steps / wall,
               "ms_per_1k_lanes_step": 1e3 * wall / steps / (n / 1000.0)}
        out["rows"].append(row)
        print("N %6d  %7.2f ms/step  %10.1f lane-steps/s  %.4f ms/1k-lane-step"
              % (n, row["ms_per_step"], row["lane_steps_per_s"],
                 row["ms_per_1k_lanes_step"]), flush=True)
        del d
        mx.clear_cache()
    json.dump(out, open(os.path.join(HERE, "p5c_gpu_throughput.json"), "w"), indent=1)
    print("DONE p5c_gpu_throughput.json", flush=True)


if __name__ == "__main__":
    main()