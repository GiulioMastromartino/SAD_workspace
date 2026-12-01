#!/usr/bin/env python3
"""GPU-only V5 fp32 full run, save immediately."""
import os, sys, time
import numpy as np
import mlx.core as mx
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "Python"))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "Python", "SAD_Project", "python"))
from target_config import target_bp
from mission_lanes import make_mission_lanes
from qraukf_port import params_from_bp
from v5_mlx import DevMLX, run
from phase2_mlx import dtheta_rel_deg
L = make_mission_lanes(2, True); p = params_from_bp(target_bp())
T = L["q_hat"].shape[1]
t0 = time.perf_counter()
q, f, last = run(DevMLX(p, mx.float32, mx.gpu), L, T, capture=147)
wall = time.perf_counter() - t0
np.savez_compressed(os.path.join(HERE, "data", "v5_gpu_full.npz"), q=q)
d = dtheta_rel_deg(q, np.transpose(L["q_hat"], (1, 0, 2)))
m = L["st_valid"].T
v = d[m]
first = [int(np.flatnonzero(L["st_valid"][i])[0]) for i in range(2)]
cross = {}
for th in (0.01, 1.0, 10.0):
    cross[str(th)] = [int(first[i] + np.flatnonzero(d[first[i]:, i] > th)[0])
                      if np.any(d[first[i]:, i] > th) else -1 for i in range(2)]
print("DONE wall", wall, "max", float(np.nanmax(v)), "rms", float(np.sqrt(np.nanmean(v ** 2))),
      "cross", cross, "first_bad",
      [int(first[i] + np.flatnonzero(d[first[i]:, i] > 2.427e-4)[0])
       if np.any(d[first[i]:, i] > 2.427e-4) else -1 for i in range(2)], flush=True)