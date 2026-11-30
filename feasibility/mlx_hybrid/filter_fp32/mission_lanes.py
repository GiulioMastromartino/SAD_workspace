#!/usr/bin/env python3
"""Per-lane production-mission streams for the Phase C fp32 filter work.

N distinct seeds, primary 9-state filter only (est_bank_n=1), record_history
one run.  `decimate=True` uses the est_decimate path (filter at the control
rate); `decimate=False` is the production per-plant-substep path.  The history
is at the control cadence in both cases, so the decimated equivalence check is
a like-for-like comparison.

Also exports the measured sigma (mission constant 9.542e-5), q_meas, q_hat,
plant truth q, omega, valid&fresh, and the per-step dt.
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


def make_mission_lanes(N, decimate=True, seed0=7100, force=False):
    path = os.path.join(DATA, "mission_N%d_dec%d.npz" % (N, int(decimate)))
    if os.path.exists(path) and not force:
        z = np.load(path)
        return {k: z[k] for k in z.files}
    lanes = {k: [] for k in ("t", "q", "q_meas", "q_hat", "q_bank", "omega",
                             "sigma", "valid", "fresh")}
    for i in range(N):
        bp = target_bp(history=True)
        bp.est_qraukf = True
        bp.est_bank_n = 1
        bp.est_decimate = bool(decimate)
        bp.qraukf_adapt = False
        r = sad_py.run_mission_batch(1, seed0 + i, bp)
        n = len(r["hist_t"])
        lanes["t"].append(np.asarray(r["hist_t"]))
        lanes["q"].append(np.asarray(r["hist_q"]).reshape(n, 4))
        lanes["q_meas"].append(np.asarray(r["hist_q_meas"]).reshape(n, 4))
        lanes["q_hat"].append(np.asarray(r["hist_qhat"]).reshape(n, 4))
        lanes["q_bank"].append(np.asarray(r["hist_q_bank"]).reshape(n, 4))
        lanes["omega"].append(np.asarray(r["hist_omega_imu"]).reshape(n, 3))
        lanes["sigma"].append(np.asarray(r["hist_st_sigma"]).reshape(n))
        lanes["valid"].append(np.asarray(r["hist_st_valid"]).reshape(n))
        lanes["fresh"].append(np.asarray(r["hist_st_fresh"]).reshape(n))
        if (i + 1) % 16 == 0:
            print("mission lane %d/%d" % (i + 1, N), flush=True)
    out = {k: np.stack(v, axis=0) for k, v in lanes.items()}
    dt = np.diff(out["t"], axis=1)
    dt = np.concatenate([dt, dt[:, -1:]], axis=1)
    out["dt_arr"] = dt
    out["st_valid"] = (out["valid"] > 0.5) & (out["fresh"] > 0.5)
    out["seeds"] = np.array([seed0 + i for i in range(N)])
    out["decimate"] = np.array(int(decimate))
    np.savez_compressed(path, **out)
    print("wrote", path, out["q_hat"].shape, flush=True)
    return out


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2)
    ap.add_argument("--decimate", type=int, default=1)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    d = make_mission_lanes(a.n, bool(a.decimate), force=a.force)
    v = d["st_valid"]
    print("n", a.n, "T", d["q_hat"].shape[1], "valid", int(v.sum()))
    print("sigma min/max", d["sigma"].min(), d["sigma"].max())
    print("first valid", [int(np.flatnonzero(v[i])[0]) for i in range(min(a.n, 5))])
    print("unique q0", np.unique(np.round(d["q_hat"][np.arange(a.n), [np.flatnonzero(v[i])[0] for i in range(a.n)]], 12), axis=0).shape[0])