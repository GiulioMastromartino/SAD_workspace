#!/usr/bin/env python3
"""Diagnose the QRAUKF primary filter over the full mission stream.

Logs, per control step: q error vs hist_qhat, min eigenvalue of P, Cholesky
success, NIS, and the filter's init/coast state.  Finds the first divergence.
"""
import sys, os, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", "Python"))
sys.path.insert(0, os.path.join(HERE, "..", "..", "Python", "SAD_Project", "python"))
from target_config import target_bp
import sad_py
from qraukf_port import QraFilter, params_from_bp, qnorm, qmul, qconj, q_from_rotvec


def run_mission(seed=7100):
    bp = target_bp(history=True); bp.est_decimate = True
    r = sad_py.run_mission_batch(1, seed, bp)
    n = len(r["hist_t"])
    return bp, {
        "t": np.asarray(r["hist_t"]),
        "q_meas": np.asarray(r["hist_q_meas"]).reshape(n, 4),
        "omega": np.asarray(r["hist_omega_imu"]).reshape(n, 3),
        "valid": (np.asarray(r["hist_st_valid"]) > 0.5) & (np.asarray(r["hist_st_fresh"]) > 0.5),
        "sigma": np.asarray(r["hist_st_sigma"]),
        "qhat": np.asarray(r["hist_qhat"]).reshape(n, 4),
    }


def main():
    bp, s = run_mission()
    f = QraFilter(params_from_bp(bp, 0))
    n = len(s["t"])
    dth = np.full(n, np.nan); eig = np.full(n, np.nan); chol = np.zeros(n, bool)
    dt_arr = np.zeros(n)
    for k in range(n):
        dt = float(s["t"][k+1]-s["t"][k]) if k+1 < n else (float(s["t"][k]-s["t"][k-1]) if k > 0 else 0.1)
        dt_arr[k] = dt
        v = bool(s["valid"][k])
        sig = float(s["sigma"][k]) if v else 0.0
        f.step(v, s["q_meas"][k], s["omega"][k], sig, dt, use_sigma=True,
               rate=float(np.linalg.norm(s["omega"][k])))
        qa = qnorm(f.q); qb = qnorm(s["qhat"][k])
        dth[k] = np.degrees(2*np.arccos(np.clip(abs(float(qa @ qb)), -1, 1)))
        if f.init:
            try:
                np.linalg.cholesky(0.5*(f.Pmat+f.Pmat.T)); chol[k] = True
            except np.linalg.LinAlgError:
                chol[k] = False
            eig[k] = np.linalg.eigvalsh(0.5*(f.Pmat+f.Pmat.T))[0]
    start = int(np.flatnonzero(s["valid"])[0])
    bad = np.flatnonzero(dth[start:] > 1e-3) + start
    first = int(bad[0]) if bad.size else -1
    print("first valid", start, "t", s["t"][start])
    print("first dtheta>1e-3 at", first, "t", s["t"][first] if first >= 0 else None,
          "dtheta", dth[first] if first >= 0 else None)
    print("min eig", np.nanmin(eig), "at", int(np.nanargmin(eig)) if np.isfinite(eig).any() else -1,
          "t", s["t"][int(np.nanargmin(eig))] if np.isfinite(eig).any() else None)
    print("chol failures", int((~chol[start:]).sum()), "of", n-start)
    for k in range(first-3, first+4):
        if 0 <= k < n:
            print(k, "t", round(float(s["t"][k]),2), "valid", bool(s["valid"][k]),
                  "dth", dth[k], "eig", eig[k], "chol", bool(chol[k]),
                  "dt", dt_arr[k])
    # sample the error growth
    for frac in (0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 1.0):
        k = start + int(frac*(n-1-start))
        print("frac", frac, "k", k, "t", round(float(s["t"][k]),1),
              "dth", dth[k], "eig", eig[k], "chol", bool(chol[k]))
    out = {"first_valid": start, "first_bad": first,
           "t_first_bad": float(s["t"][first]) if first >= 0 else None,
           "min_eig": float(np.nanmin(eig)), "chol_failures": int((~chol[start:]).sum()),
           "n": n}
    json.dump(out, open(os.path.join(HERE, "phase2_filter_debug.json"), "w"), indent=2)


if __name__ == "__main__":
    main()