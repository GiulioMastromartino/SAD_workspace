#!/usr/bin/env python3
"""Phase 2, increment 2c: full bank-published mission comparison.

Runs the target mission (seed 7100 by default) with est_decimate=True and
record_history=True, then replays the four QRAUKF bank members on the recorded
mission stream:

    q_meas   = hist_q_meas        (frame fused by the filter)
    q_valid  = hist_st_valid & hist_st_fresh
    sigma    = hist_st_sigma      (tracker-reported sigma; primary only)
    omega    = hist_omega_imu

The bank extras run with st_rate = 0 and meas_sigma = 0, exactly like the C++
bank path in sad_single_run.cpp (the members use their own tuned q_obs).  The
schedule is the target bp's rate/coast hysteresis; a switch hands the previous
member's q/bias/P only into an uninitialised member.

Comparisons:
  * filters[0].q  vs hist_qhat   -- the primary QRAUKF estimate;
  * filters[want].q vs hist_q_bank -- the bank-published estimate (est_pub_q_);
  * published fraction per member vs bank_pub.

Usage: Python/env/bin/python feasibility/mlx_hybrid/phase2_bank_mission.py [SEED] [N_USE]
"""
import sys, os, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", "Python"))
sys.path.insert(0, os.path.join(HERE, "..", "..", "Python", "SAD_Project", "python"))
from target_config import target_bp
import sad_py
from qraukf_port import QraFilter, params_from_bp


def row_unit(a):
    """Row-wise normalisation (never np.linalg.norm on a 2-D array: that is a
    Frobenius norm and silently shrinks every row)."""
    a = np.asarray(a, float)
    n = np.linalg.norm(a, axis=1, keepdims=True)
    n = np.where(n > 1e-15, n, 1.0)
    return a / n


def dtheta_deg(a, b):
    """Angle between unit quaternions, row-wise, sign-insensitive."""
    a = row_unit(a); b = row_unit(b)
    d = np.abs(np.sum(a * b, axis=1))
    return np.degrees(2.0 * np.arccos(np.clip(d, -1.0, 1.0)))


def cold_handover(dst, src):
    """C++ filter_bank_handover: copy q/b/st_bias/P into a cold member only.

    It does not copy r_diag, the coast counter or the gate streak; those stay
    with the target member."""
    dst.q = src.q.copy(); dst.b = src.b.copy(); dst.bst = src.bst.copy()
    dst.Pmat = src.Pmat.copy(); dst.init = src.init


def run_mission(seed=7100, history=True):
    bp = target_bp(history=history)
    bp.est_decimate = True
    r = sad_py.run_mission_batch(1, seed, bp)
    n = len(r["hist_t"])
    return bp, r, {
        "t": np.asarray(r["hist_t"], float),
        "q_meas": np.asarray(r["hist_q_meas"], float).reshape(n, 4),
        "omega": np.asarray(r["hist_omega_imu"], float).reshape(n, 3),
        "valid": (np.asarray(r["hist_st_valid"], float) > 0.5)
                 & (np.asarray(r["hist_st_fresh"], float) > 0.5),
        "sigma": np.asarray(r["hist_st_sigma"], float).reshape(n),
        "qhat": np.asarray(r["hist_qhat"], float).reshape(n, 4),
        "q_bank": np.asarray(r["hist_q_bank"], float).reshape(n, 4),
        "bank_pub": np.asarray(r["bank_pub"], float).reshape(4),
    }


def main():
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 7100
    n_use = int(sys.argv[2]) if len(sys.argv) > 2 else 10**9
    bp, r, s = run_mission(seed)
    n = len(s["t"])
    n_use = min(n_use, n)
    t = s["t"]

    filters = [QraFilter(params_from_bp(bp, m)) for m in range(4)]
    pub = np.full(n_use, -1, int)
    q_pub = np.zeros((n_use, 4))
    q_prim = np.zeros((n_use, 4))
    counts = np.zeros(4, int)
    handovers = 0

    tsv = 1e9
    coast = False
    prev = 0

    for k in range(n_use):
        dt = float(t[k + 1] - t[k]) if k + 1 < n else (
            float(t[k] - t[k - 1]) if k > 0 else 0.1)
        # C++ passes the exact control dt (0.1 detumble/slew, 0.2 track); the
        # recorded timestamps carry ~1e-12 round-off.  Left in, that flips the
        # 10 s coast_enter threshold by one step.
        dt = round(dt, 6)
        v = bool(s["valid"][k])
        sig = float(s["sigma"][k]) if v else 0.0
        rate = float(np.linalg.norm(s["omega"][k]))
        for m, f in enumerate(filters):
            # Primary: the tracker's reported sigma.  Bank extras: exactly what
            # sad_single_run::step_filter_bank_ passes (st_rate=0,
            # meas_sigma=0 for the single-head config), i.e. their own q_obs.
            f.step(v, s["q_meas"][k], s["omega"][k], sig, dt,
                   use_sigma=(m == 0), rate=0.0)

        tsv = 0.0 if v else tsv + dt
        if coast:
            if tsv <= bp.bank_coast_exit:
                coast = False
        else:
            if tsv >= bp.bank_coast_enter:
                coast = True
        rate_deg = np.degrees(rate)
        band = 2 if rate_deg > bp.bank_w_hi else (
            1 if rate_deg > bp.bank_w_lo else 0)
        want = 3 if coast else min(band, 3)
        if want != prev:
            if bp.bank_handover and not filters[want].init and filters[prev].init:
                cold_handover(filters[want], filters[prev])
                handovers += 1
            prev = want

        pub[k] = want
        counts[want] += 1
        q_pub[k] = filters[want].q
        q_prim[k] = filters[0].q

    qhat = s["qhat"][:n_use]
    q_bank = s["q_bank"][:n_use]
    start = int(np.flatnonzero(s["valid"][:n_use])[0]) if s["valid"][:n_use].any() else 0
    sl = slice(start, n_use)

    d_prim = dtheta_deg(q_prim[sl], qhat[sl])
    d_bank = dtheta_deg(q_pub[sl], q_bank[sl])
    d_meas = dtheta_deg(s["q_meas"][:n_use][sl], qhat[sl])

    # Per-member: steps where that member is published.  The schedule fractions
    # match the mission, so hist_q_bank is that member's C++ estimate there.
    per_member = {}
    for m in range(4):
        sel = np.zeros(n_use, bool)
        sel[start:] = (pub[start:] == m)
        cnt = int(sel.sum())
        if cnt:
            e = dtheta_deg(q_pub[sel], q_bank[sel])
            per_member[m] = {
                "published_steps": cnt,
                "max_dtheta_deg": float(e.max()),
                "rms_dtheta_deg": float(np.sqrt((e ** 2).mean())),
                "max_step": int(np.flatnonzero(sel)[int(np.argmax(e))]),
                "max_t_s": float(t[np.flatnonzero(sel)[int(np.argmax(e))]]),
            }
        else:
            per_member[m] = {"published_steps": 0, "max_dtheta_deg": None,
                             "rms_dtheta_deg": None}

    ip = int(np.argmax(d_prim)); ib = int(np.argmax(d_bank))
    frac = counts / counts.sum()
    out = {
        "seed": seed,
        "n": n,
        "n_use": n_use,
        "first_valid": start,
        "first_valid_t_s": float(t[start]),
        "first_valid_dot": float(row_unit(q_prim[start:start + 1])[0]
                                 @ row_unit(qhat[start:start + 1])[0]),
        "primary_max_dtheta_deg": float(d_prim.max()),
        "primary_rms_dtheta_deg": float(np.sqrt((d_prim ** 2).mean())),
        "primary_median_dtheta_deg": float(np.median(d_prim)),
        "primary_max_step": int(start + ip),
        "primary_max_t_s": float(t[start + ip]),
        "bankq_max_dtheta_deg": float(d_bank.max()),
        "bankq_rms_dtheta_deg": float(np.sqrt((d_bank ** 2).mean())),
        "bankq_median_dtheta_deg": float(np.median(d_bank)),
        "bankq_max_step": int(start + ib),
        "bankq_max_t_s": float(t[start + ib]),
        "meas_vs_qhat_max_dtheta_deg": float(d_meas.max()),
        "meas_vs_qhat_rms_dtheta_deg": float(np.sqrt((d_meas ** 2).mean())),
        "per_member_published": per_member,
        "member_filter_diag": {
            str(m): {"hard_rejects": int(f.n_rejects),
                     "consistent_resets": int(f.n_resets)}
            for m, f in enumerate(filters)},
        "schedule_counts": counts.tolist(),
        "schedule_frac": frac.tolist(),
        "mission_bank_pub": s["bank_pub"].tolist(),
        "schedule_frac_diff": (frac - s["bank_pub"]).tolist(),
        "schedule": {
            "w_lo_deg_s": float(bp.bank_w_lo),
            "w_hi_deg_s": float(bp.bank_w_hi),
            "coast_enter_s": float(bp.bank_coast_enter),
            "coast_exit_s": float(bp.bank_coast_exit),
            "handover_copy": bool(bp.bank_handover),
            "n_total": int(bp.est_bank_n),
        },
        "handover_copies": int(handovers),
        "mission_est_track_deg": float(np.asarray(r["est_att_rms_track"])[0]),
    }

    print(json.dumps(out, indent=2))
    json.dump(out, open(os.path.join(HERE, "phase2_bank_mission.json"), "w"),
              indent=2)


if __name__ == "__main__":
    main()