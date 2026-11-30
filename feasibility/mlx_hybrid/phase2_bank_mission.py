#!/usr/bin/env python3
"""Phase 2, increment 2c: full bank-published mission comparison.

Runs the target mission with est_decimate=True (filter at the control rate, so
the recorded frame stream aligns one-to-one), record_history=True.  Replays the
four bank members on the recorded (q_frame, omega_imu, st_valid) stream, applies
the rate/coast schedule, and compares the published q_hat to the mission
hist_qhat; the per-member published fractions are compared to bank_pub.

Usage: env/bin/python feasibility/mlx_hybrid/phase2_bank_mission.py [SEED]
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


def reported_sigma(omega, bp):
    # catalogue sensor: sigma_band = sig3/3, N_avg = n_cat (1-cos fov)/2
    rate = np.linalg.norm(omega)
    lo, mid = bp.catalogue_star.rate_lo if hasattr(bp, 'catalogue_star') else 0.008726646, 0.026179939
    if rate <= 0.008726646259971648:
        s3 = 8.241839770070359e-06
    elif rate <= 0.026179938779914945:
        s3 = 2.424164976923453e-05
    else:
        s3 = 8.726578269733577e-05
    n_avg = 1500.0*(1.0 - np.cos(0.17453292519943295))/2.0
    sig = max(s3/3.0, bp.st_sigma_static if bp.st_sigma_static > 0 else 0.0)*np.sqrt(n_avg)
    return sig


def main():
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 7100
    n_use = int(sys.argv[2]) if len(sys.argv) > 2 else 10**9
    bp = target_bp(history=True)
    bp.est_decimate = True
    r = sad_py.run_mission_batch(1, seed, bp)
    n = len(r["hist_t"])
    q_meas = np.asarray(r["hist_q_meas"]).reshape(n, 4)
    omega = np.asarray(r["hist_omega_imu"]).reshape(n, 3)
    valid = (np.asarray(r["hist_st_valid"]) > 0.5) & (np.asarray(r["hist_st_fresh"]) > 0.5)
    sigma = np.asarray(r["hist_st_sigma"])
    qhat = np.asarray(r["hist_qhat"]).reshape(n, 4)
    q_bank = np.asarray(r["hist_q_bank"]).reshape(n, 4)
    bank_pub = np.asarray(r["bank_pub"], float).reshape(4)
    t = np.asarray(r["hist_t"])
    n_use = min(n_use, n)
    start_dbg = int(np.flatnonzero(valid[:n_use])[0]) if valid[:n_use].any() else 0
    filters = [QraFilter(params_from_bp(bp, m)) for m in range(4)]
    # initialise the filter parameters: primary uses the reported sigma; the
    # single-head bank extras ignore meas_sigma and use q_obs/st_rate bands.
    pub = np.zeros(n, int); qpub = np.zeros((n, 4)); q0 = np.zeros((n, 4))
    tsv = 1e9; coast = False; prev = 0
    counts = np.zeros(4, int)
    for k in range(n_use):
        dt = float(t[k+1]-t[k]) if k+1 < n else (float(t[k]-t[k-1]) if k > 0 else 0.1)
        v = bool(valid[k])
        sig = float(sigma[k]) if v else 0.0
        for m, f in enumerate(filters):
            f.step(v, q_meas[k], omega[k], sig, dt, use_sigma=(m == 0),
                   rate=float(np.linalg.norm(omega[k])) if v else 0.0)
        tsv = 0.0 if v else tsv + dt
        if coast:
            if tsv <= bp.bank_coast_exit: coast = False
        else:
            if tsv >= bp.bank_coast_enter: coast = True
        rate_deg = np.degrees(np.linalg.norm(omega[k]))
        band = 2 if rate_deg > bp.bank_w_hi else (1 if rate_deg > bp.bank_w_lo else 0)
        want = 3 if coast else min(band, 3)
        if want != prev:
            # cold-start handover: copy only into a member that is not initialised
            if bp.bank_handover and not filters[want].init and filters[prev].init:
                filters[want].copy_from(filters[prev])
            prev = want
        pub[k] = want; counts[want] += 1
        qpub[k] = filters[want].q
        q0[k] = filters[0].q
        if start_dbg <= k < start_dbg + 8:
            print("dbg", k, "port", qpub[k], "cpp", qhat[k],
                  "dot", float(qpub[k] @ qhat[k]), "qm", q_meas[k], "v", v)
    start = np.flatnonzero(valid[:n_use])[0] if valid[:n_use].any() else 0
    qa = qnorm(q0[start:n_use]); qb = qnorm(qhat[start:n_use])
    dth = 2*np.arccos(np.clip(np.abs(np.sum(qa*qb, axis=1)), -1, 1))
    qpa = qnorm(qpub[start:n_use]); qpb = qnorm(q_bank[start:n_use])
    dth_pub = 2*np.arccos(np.clip(np.abs(np.sum(qpa*qpb, axis=1)), -1, 1))
    print("debug start", start, "primary", q0[start], "cpp", qhat[start],
          "dot", float(q0[start] @ qhat[start]), "valid", bool(valid[start]))
    out = {"seed": seed, "n": n, "n_use": n_use, "first_valid": int(start),
           "primary_max_dtheta_deg": float(np.degrees(dth).max()),
           "primary_rms_dtheta_deg": float(np.degrees(np.sqrt((dth**2).mean()))),
           "bankq_max_dtheta_deg": float(np.degrees(dth_pub).max()),
           "bankq_rms_dtheta_deg": float(np.degrees(np.sqrt((dth_pub**2).mean()))),
           "max_dtheta_deg": float(np.degrees(dth).max()),
           "rms_dtheta_deg": float(np.degrees(np.sqrt((dth**2).mean()))),
           "schedule_frac": (counts/counts.sum()).tolist(),
           "mission_bank_pub": bank_pub.tolist(),
           "mission_est_track_deg": float(np.asarray(r["est_att_rms_track"])[0])}
    print(json.dumps(out, indent=2))
    json.dump(out, open(os.path.join(HERE, "phase2_bank_mission.json"), "w"), indent=2)


if __name__ == "__main__":
    main()