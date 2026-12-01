#!/usr/bin/env python3
"""One-port Gate P run: q history + stage captures, N lanes, T steps.

Run one backend per process:
  python v5_gate_run.py --port numpy --lanes 8 --steps 20000 --out data/gate_np64.npz
  python v5_gate_run.py --port mlx   --lanes 8 --steps 20000 --out data/gate_mx64.npz
  python v5_gate_run.py --port numpy --dtype float32 ...
  python v5_gate_run.py --port mlx --dtype float32 --device gpu ...

The lane guard and per-step input hashes are stored in the npz; the compare
script asserts them before measuring.
"""
import argparse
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

# MLX imported before project modules (a local Python/SAD_Project/mlx package
# shadows the real one once bank_optimizer extends sys.path).
import mlx.core as mx  # noqa: E402

from target_config import target_bp           # noqa: E402
from mission_lanes import make_mission_lanes  # noqa: E402
from qraukf_port import params_from_bp        # noqa: E402
from v5_lane_guard import lane_guard, step_hashes  # noqa: E402

CAPTURE = (150, 300, 1000, 3000, 19999)
QKEYS = ("P_pre", "L", "zbar", "S0", "S", "K", "P_upd", "q_upd", "b_upd",
         "bst_upd")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", required=True,
                    choices=["numpy", "mlx", "numpy32s"])
    ap.add_argument("--dtype", default="float64", choices=["float64", "float32"])
    ap.add_argument("--device", default="cpu", choices=["cpu", "gpu"])
    ap.add_argument("--lanes", type=int, default=8)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--out", required=True)
    ap.add_argument("--captures", default="")
    a = ap.parse_args()
    caps = ([int(x) for x in a.captures.split(",") if x]
            if a.captures else [c for c in CAPTURE if c < a.steps])

    L = make_mission_lanes(a.lanes, True)
    p = params_from_bp(target_bp())
    g = lane_guard(L, a.steps)
    sh = step_hashes(L, a.steps)
    out = {"guard": np.array(json.dumps(g))}
    for i in range(a.lanes):
        out["step_hash_%d" % i] = np.array(sh[str(i)])

    q = np.zeros((a.steps, a.lanes, 4), dtype=np.float64)
    t0 = time.perf_counter()
    if a.port in ("numpy", "numpy32s"):
        if a.port == "numpy32s":
            from v5_deviation_ukf32 import DevUKF32
            fs = [DevUKF32(p) for _ in range(a.lanes)]
        else:
            from v5_deviation_ukf import DevUKF
            dtp = np.float64 if a.dtype == "float64" else np.float32
            fs = [DevUKF(p, dtype=dtp) for _ in range(a.lanes)]
        for k in range(a.steps):
            for i in range(a.lanes):
                fs[i].step(bool(L["st_valid"][i, k]), L["q_meas"][i, k],
                           L["omega"][i, k], L["sigma"][i, k],
                           float(L["dt_arr"][i, k]))
            q[k] = [np.asarray(f.q) for f in fs]
            if k in caps:
                shapes = {"P_pre": (9, 9), "L": (9, 9), "zbar": (3,),
                          "S0": (3, 3), "S": (3, 3), "K": (9, 3),
                          "P_upd": (9, 9), "q_upd": (4,), "b_upd": (3,),
                          "bst_upd": (3,)}
                for key in QKEYS:
                    vals = []
                    for f in fs:
                        v = f.last.get(key)
                        vals.append(np.asarray(v) if v is not None
                                    else np.full(shapes[key], np.nan))
                    out["%s_%d" % (key, k)] = np.stack(vals)
                out["P_post_%d" % k] = np.stack([np.asarray(f.Pmat) for f in fs])
                out["q_post_%d" % k] = np.stack([np.asarray(f.q) for f in fs])
            if k % 1000 == 0:
                print("[hb] numpy %s step %d/%d %.0fs"
                      % (a.dtype, k, a.steps, time.perf_counter() - t0), flush=True)
    else:
        from v5_mlx import DevMLX
        d = DevMLX(p, mx.float64 if a.dtype == "float64" else mx.float32,
                   mx.cpu if a.device == "cpu" else mx.gpu)
        d.buggy_coast = bool(os.environ.get("V5_BUGGY_COAST", "0") == "1")
        d.init(a.lanes)
        mx.set_cache_limit(0)
        for k in range(a.steps):
            d.step(mx.array(L["st_valid"][:, k]),
                   mx.array(L["q_meas"][:, k], dtype=d.dtype),
                   mx.array(L["omega"][:, k], dtype=d.dtype),
                   mx.array(L["sigma"][:, k], dtype=d.dtype),
                   mx.array(L["dt_arr"][:, k], dtype=d.dtype))
            hard = d.last.get("hard", mx.zeros((a.lanes,), dtype=mx.bool_))
            reset = d.last.get("reset", mx.zeros((a.lanes,), dtype=mx.bool_))
            mx.eval(d.q, d.Pmat, hard, reset)
            q[k] = np.asarray(d.q)
            if k in caps:
                keys = [d.last[x] for x in QKEYS if x in d.last]
                mx.eval(*keys)
                for key in QKEYS:
                    if key in d.last:
                        out["%s_%d" % (key, k)] = np.asarray(d.last[key])
                out["P_post_%d" % k] = np.asarray(d.Pmat)
                out["q_post_%d" % k] = np.asarray(d.q)
            d.last = {}
            if k % 1000 == 0:
                print("[hb] mlx %s %s step %d/%d %.0fs"
                      % (a.dtype, a.device, k, a.steps,
                         time.perf_counter() - t0), flush=True)
            if k % 50 == 0:
                mx.clear_cache()
    print("[done] %s %s %d steps in %.0fs"
          % (a.port, a.dtype, a.steps, time.perf_counter() - t0), flush=True)
    out["q"] = q
    np.savez_compressed(a.out, **out)
    print("DONE", a.out, flush=True)


if __name__ == "__main__":
    main()