#!/usr/bin/env python3
"""P3: does the C++ coast order (inflation AFTER predict) close the 2625 s
event?  Runs NumPy V5 with the port order (before predict) and the C++ order
(after predict), N=8, full span, and compares both to the C++ q_hat.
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

import mlx.core  # noqa: F401  (pin the real mlx package before project imports)
from target_config import target_bp  # noqa: E402
from mission_lanes import make_mission_lanes  # noqa: E402
from qraukf_port import params_from_bp  # noqa: E402
from phase2_mlx import dtheta_rel_deg  # noqa: E402


def run(L, p, N, T, coast_after):
    from v5_deviation_ukf import DevUKF
    fs = [DevUKF(p) for _ in range(N)]
    for f in fs:
        f.coast_after = bool(coast_after)
    q = np.zeros((T, N, 4))
    t0 = time.perf_counter()
    for k in range(T):
        for i in range(N):
            fs[i].step(bool(L["st_valid"][i, k]), L["q_meas"][i, k],
                       L["omega"][i, k], L["sigma"][i, k],
                       float(L["dt_arr"][i, k]))
        q[k] = [f.q for f in fs]
        if k % 5000 == 0:
            print("[hb] after=%d step %d/%d %.0fs"
                  % (coast_after, k, T, time.perf_counter() - t0), flush=True)
    return q


def main():
    L = make_mission_lanes(8, True)
    p = params_from_bp(target_bp())
    N = 8
    T = L["q_hat"].shape[1]
    cpp = np.transpose(L["q_hat"], (1, 0, 2))          # (T,N,4)
    inits = [int(np.flatnonzero(L["st_valid"][i])[0]) for i in range(N)]
    out = {"N": N, "T": T, "inits": inits, "variants": {}}
    for tag, ca in (("before_predict", False), ("after_predict", True)):
        q = run(L, p, N, T, ca)
        d = dtheta_rel_deg(q, cpp)
        mask = np.zeros((T, N), bool)
        for i in range(N):
            mask[inits[i]:, i] = True
        dv = d[mask]
        win = d[13150:13161]
        cross = {}
        for th in (0.01, 0.1, 1.0, 10.0):
            cross[str(th)] = [
                int(inits[i] + np.flatnonzero(d[inits[i]:, i] > th)[0])
                if np.any(d[inits[i]:, i] > th) else -1 for i in range(N)]
        out["variants"][tag] = {
            "max_deg": float(np.nanmax(dv)),
            "rms_deg": float(np.sqrt(np.nanmean(dv ** 2))),
            "max_step": int(np.unravel_index(
                np.nanargmax(np.where(mask, d, -1)), d.shape)[0]),
            "window_13150_13160_max_deg": float(np.nanmax(win)),
            "window_per_lane_max_deg": [float(np.nanmax(win[:, i])) for i in range(N)],
            "q_err_13156_deg": [float(d[13156, i]) for i in range(N)],
            "q_err_13160_deg": [float(d[13160, i]) for i in range(N)],
            "first_over": cross,
        }
        print(tag, json.dumps(out["variants"][tag], indent=1), flush=True)
    json.dump(out, open(os.path.join(HERE, "p3_coast_order.json"), "w"), indent=1)
    print("DONE p3_coast_order.json", flush=True)


if __name__ == "__main__":
    main()