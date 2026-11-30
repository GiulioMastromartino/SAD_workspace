#!/usr/bin/env python3
"""Per-lane C++ estimator-kernel streams for the fp32 filter harness.

The previous harness replicated ONE stream across lanes, so N=2 and N=64 were
identical by construction.  Here every lane is a distinct C++ run with its own
seed -> its own truth profile and sensor-noise realization; the lane's q_hat is
the C++ reference for that lane.

Cache: filter_fp32/data/lanes_N{N}_T{T}.npz
"""
import os, sys, json
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(ROOT, "Python"))
sys.path.insert(0, os.path.join(ROOT, "Python", "SAD_Project", "python"))
from target_config import target_bp
import sad_py

DATA = os.path.join(HERE, "data")
os.makedirs(DATA, exist_ok=True)


def make_lanes(N, T=600.0, seed0=7100, dt=0.1, force=False):
    path = os.path.join(DATA, "lanes_N%d_T%d.npz" % (N, int(T)))
    if os.path.exists(path) and not force:
        z = np.load(path)
        return {k: z[k] for k in z.files}
    bp = target_bp()
    bp.est_qraukf = True
    bp.est_bank_n = 1
    bp.qraukf_adapt = False
    bp.star_tracker_model = 2
    lanes = {k: [] for k in ("t", "q", "q_meas", "q_hat", "omega", "sigma", "st_valid")}
    for i in range(N):
        opt = sad_py.EstimatorKernelOptions()
        opt.dt = dt
        opt.t_end = T
        opt.profile_dispersion = 0.1
        opt.record_history = True
        opt.history_run = 0
        r = sad_py.run_estimator_kernel(1, seed0 + i, bp, opt)
        n = len(r["hist_t"])
        lanes["t"].append(np.asarray(r["hist_t"]))
        lanes["q"].append(np.asarray(r["hist_q"]).reshape(n, 4))
        lanes["q_meas"].append(np.asarray(r["hist_q_meas"]).reshape(n, 4))
        lanes["q_hat"].append(np.asarray(r["hist_q_hat"]).reshape(n, 4))
        lanes["omega"].append(np.asarray(r["hist_omega"]).reshape(n, 3))
        lanes["sigma"].append(np.asarray(r["hist_sigma"]).reshape(n))
        lanes["st_valid"].append(np.asarray(r["hist_st_valid"]).reshape(n))
        if (i + 1) % 64 == 0:
            print("lane %d/%d" % (i + 1, N), flush=True)
    out = {k: np.stack(v, axis=0) for k, v in lanes.items()}
    out["seeds"] = np.array([seed0 + i for i in range(N)])
    out["dt"] = np.array(dt)
    out["t_end"] = np.array(T)
    np.savez_compressed(path, **out)
    print("wrote", path, "shape", out["q_hat"].shape, flush=True)
    return out


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2)
    ap.add_argument("--t", type=float, default=600.0)
    ap.add_argument("--seed0", type=int, default=7100)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    d = make_lanes(a.n, a.t, a.seed0, force=a.force)
    # dispersion check: q_hat at the first valid step must differ across lanes
    v = d["st_valid"].astype(bool)
    first = np.array([np.flatnonzero(v[i])[0] for i in range(a.n)])
    q0 = np.array([d["q_hat"][i, first[i]] for i in range(a.n)])
    print("first valid steps", first[:5], "...", first[-3:])
    print("q0 spread max-min", (q0.max(0) - q0.min(0)))
    print("unique q0 rows", np.unique(np.round(q0, 12), axis=0).shape[0], "of", a.n)
    print("q_meas first spread", (d["q_meas"][:, 20].max(0) - d["q_meas"][:, 20].min(0)))