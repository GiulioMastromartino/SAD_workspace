#!/usr/bin/env python3
"""One-port per-step probe for the V5 divergence bisection.

Runs ONE backend in this process (numpy, or MLX cpu/gpu) and writes a record
for every step of every lane:

  state entering the step, per-stage intermediate quantities, state after
  the update (before reset), state after reset, prediction sigma/mean, state
  after predict.

The comparison script loads one NumPy probe and one MLX probe, asserts the
lane guard (per-lane input hashes + init step) and the per-step input hashes,
then compares the points in order.  Never run two backends in one process.

Usage:
  python v5_step_probe.py --port numpy --steps 180 --out data/probe_np64.npz
  python v5_step_probe.py --port mlx   --steps 180 --out data/probe_mx64.npz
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

# NB: MLX is imported before any project module.  `bank_optimizer` appends
# Python/SAD_Project to sys.path, where a local `mlx/` package shadows the
# real one; importing mlx.core first pins the real package in sys.modules.
# Importing the library also in the NumPy probe creates no backend context;
# the port's own step never touches it.
import mlx.core as _mx  # noqa: E402,F401

from target_config import target_bp           # noqa: E402
from mission_lanes import make_mission_lanes  # noqa: E402
from qraukf_port import params_from_bp        # noqa: E402
from v5_lane_guard import lane_guard, step_hashes  # noqa: E402

# scalar / small-array keys recorded by both ports; entries are per lane and
# step.  "None" (no update path this step) is stored as NaN.
SCALAR_KEYS = ("u_nis", "u_w", "c_coast_in", "c_coast_out")


def _np_rec(rec, n_lanes, n_keys):
    """Convert one step's per-lane records to a flat dict of numpy arrays."""
    out = {}
    for k, v in rec.items():
        arr = np.asarray(v)
        out[k] = np.asarray(arr, dtype=np.float64 if arr.dtype.kind == "f" else arr.dtype)
    return out


def run_numpy(L, p, T, N):
    from v5_deviation_ukf import DevUKF
    fs = [DevUKF(p) for _ in range(N)]
    for f in fs:
        f.record = True
    recs = []
    t0 = time.perf_counter()
    for k in range(T):
        step = []
        for i in range(N):
            fs[i].step(bool(L["st_valid"][i, k]), L["q_meas"][i, k],
                       L["omega"][i, k], L["sigma"][i, k],
                       float(L["dt_arr"][i, k]))
            step.append({kk: (None if vv is None else np.asarray(vv))
                         for kk, vv in fs[i].rec.items()})
        recs.append(step)
        if k % 50 == 0:
            print("[hb] numpy step %d/%d %.1fs" % (k, T, time.perf_counter() - t0),
                  flush=True)
    return recs


def run_mlx(L, p, T, N, device, dtype="float64"):
    import mlx.core as mx
    from v5_mlx import DevMLX
    dtp = mx.float64 if dtype == "float64" else mx.float32
    dev = DevMLX(p, dtp, mx.cpu if device == "cpu" else mx.gpu)
    dev.buggy_coast = bool(os.environ.get("V5_BUGGY_COAST", "0") == "1")
    dev.init(N)
    dev.record = True
    recs = []
    t0 = time.perf_counter()
    for k in range(T):
        dev.step(mx.array(L["st_valid"][:, k]),
                 mx.array(L["q_meas"][:, k], dtype=dev.dtype),
                 mx.array(L["omega"][:, k], dtype=dev.dtype),
                 mx.array(L["sigma"][:, k], dtype=dev.dtype),
                 mx.array(L["dt_arr"][:, k], dtype=dev.dtype))
        vals = list(dev.rec.values())
        mx.eval(*vals)
        step = []
        for i in range(N):
            step.append({kk: np.asarray(vv)[i] for kk, vv in dev.rec.items()})
        recs.append(step)
        if k % 50 == 0:
            print("[hb] mlx %s step %d/%d %.1fs"
                  % (device, k, T, time.perf_counter() - t0), flush=True)
    return recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", required=True, choices=["numpy", "mlx"])
    ap.add_argument("--device", default="cpu", choices=["cpu", "gpu"])
    ap.add_argument("--dtype", default="float64", choices=["float64", "float32"])
    ap.add_argument("--lanes", type=int, default=2)
    ap.add_argument("--steps", type=int, default=180)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    L = make_mission_lanes(a.lanes, True)
    p = params_from_bp(target_bp())
    g = lane_guard(L, a.steps)
    sh = step_hashes(L, a.steps)

    if a.port == "numpy":
        recs = run_numpy(L, p, a.steps, a.lanes)
    else:
        recs = run_mlx(L, p, a.steps, a.lanes, a.device, a.dtype)

    # per-key shapes (from the first non-None sample) and stacking
    keys = sorted({k for step in recs for lane in step for k in lane})
    out = {"guard": np.array(json.dumps(g))}
    for lane in range(a.lanes):
        out["step_hash_%d" % lane] = np.array(sh[str(lane)])
    for k in keys:
        vals = []
        sample = None
        for step in recs:
            for lane in step:
                if sample is None and lane.get(k) is not None:
                    sample = lane[k]
        if sample is None:
            continue
        arr = np.full((a.steps, a.lanes) + np.shape(sample), np.nan,
                      dtype=np.float64)
        for t, step in enumerate(recs):
            for i, lane in enumerate(step):
                v = lane.get(k)
                if v is not None:
                    arr[t, i] = v
        out[k] = arr

    # the port's own init mask must agree with the input-derived init step
    init = out.get("s_first")
    if init is not None:
        for i in range(a.lanes):
            first = int(np.flatnonzero(np.asarray(init[:, i], dtype=bool))[0])
            want = g["lanes"][str(i)]["init_step"]
            if first != want:
                raise AssertionError("lane %d port init %d != valid %d"
                                     % (i, first, want))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    np.savez_compressed(a.out, **out)
    print("DONE", a.port, a.out, "keys", len(out), flush=True)


if __name__ == "__main__":
    main()