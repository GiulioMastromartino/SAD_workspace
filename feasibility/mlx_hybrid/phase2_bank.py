#!/usr/bin/env python3
"""Phase 2, increment 2b: validate the four QRAUKF bank members and the
bank schedule.

The estimator kernel runs only the primary filter, so each bank member is
validated by copying its parameters into the primary and replaying the same
sensor stream.  The bank scheduler (rate bands + coast hysteresis) is then
applied to the four validated member filters; the published estimate is the
selected member's.

Usage: env/bin/python feasibility/mlx_hybrid/phase2_bank.py [T_END]
"""
import sys, os, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", "Python"))
sys.path.insert(0, os.path.join(HERE, "..", "..", "Python", "SAD_Project", "python"))
from target_config import target_bp
import sad_py
from qraukf_port import QraFilter, params_from_bp, qnorm


def stream_for(bp, t_end):
    opt = sad_py.EstimatorKernelOptions()
    opt.dt = 0.1; opt.t_end = t_end; opt.record_history = True; opt.history_run = 0
    r = sad_py.run_estimator_kernel(1, 7100, bp, opt)
    n = len(r["hist_t"])
    return {"t": np.asarray(r["hist_t"]),
            "q_meas": np.asarray(r["hist_q_meas"]).reshape(n, 4),
            "q_hat": np.asarray(r["hist_q_hat"]).reshape(n, 4),
            "omega": np.asarray(r["hist_omega"]).reshape(n, 3),
            "sigma": np.asarray(r["hist_sigma"]),
            "st_valid": np.asarray(r["hist_st_valid"])}


def member_bp(member):
    bp = target_bp()
    bp.est_qraukf = True; bp.est_bank_n = 1
    bp.qraukf_adapt = False; bp.star_tracker_model = 2
    if member > 0:
        bm = (bp.bank1, bp.bank2, bp.bank3)[member - 1]
        bp.qraukf_alpha = bm.alpha; bp.qraukf_gamma = bm.gamma
        bp.qraukf_q_obs = bm.q_obs; bp.qraukf_q_gyro = bm.q_gyro
        bp.qraukf_q_bias = bm.q_bias; bp.qraukf_rho = bm.rho
        bp.qraukf_huber_delta = bm.delta; bp.qraukf_gate_sigma = bm.gate_sigma
    return bp


def port_member(stream, member):
    bp = target_bp()
    P = params_from_bp(bp, member)
    f = QraFilter(P)
    n = len(stream["t"])
    qh = np.zeros((n, 4))
    for k in range(n):
        qh[k] = f.step(stream["st_valid"][k], stream["q_meas"][k],
                       stream["omega"][k], stream["sigma"][k], 0.1)
    return qh


def main():
    t_end = float(sys.argv[1]) if len(sys.argv) > 1 else 600.0
    streams = []
    out = {"t_end": t_end, "members": {}}
    for m in range(4):
        bp = member_bp(m)
        s = stream_for(bp, t_end)
        streams.append(s)
        qh = port_member(s, m)
        qa = qnorm(qh[-1]); qb = qnorm(s["q_hat"][-1])
        dth = 2*np.arccos(np.clip(np.abs(np.sum(qh*s["q_hat"], axis=1)), -1, 1))
        valid = np.arange(len(qh)) >= np.flatnonzero(s["st_valid"])[0]
        out["members"][m] = {"max_dtheta_deg": float(np.degrees(dth[valid]).max()),
                             "rms_dtheta_deg": float(np.degrees(np.sqrt((dth[valid]**2).mean()))),
                             "last_q_port": qa.tolist(), "last_q_cpp": qb.tolist()}
        print(m, out["members"][m])
    # sensor stream should be identical across members
    diffs = [np.max(np.abs(streams[m]["q_meas"]-streams[0]["q_meas"])) for m in range(4)]
    out["stream_max_diff"] = float(max(diffs))
    # scheduler on the four validated filters
    bp = target_bp()
    filters = [QraFilter(params_from_bp(bp, m)) for m in range(4)]
    n = len(streams[0]["t"])
    pub = np.zeros(n, int)
    coast_state = False; tsv = 1e9
    counts = np.zeros(4, int)
    w_lo, w_hi = bp.bank_w_lo, bp.bank_w_hi
    for k in range(n):
        valid = bool(streams[0]["st_valid"][k])
        for f in filters:
            f.step(valid, streams[0]["q_meas"][k], streams[0]["omega"][k],
                   streams[0]["sigma"][k], 0.1)
        tsv = 0.0 if valid else tsv + 0.1
        if coast_state:
            if tsv <= bp.bank_coast_exit: coast_state = False
        else:
            if tsv >= bp.bank_coast_enter: coast_state = True
        rate = np.degrees(np.linalg.norm(streams[0]["omega"][k]))
        band = 2 if rate > w_hi else (1 if rate > w_lo else 0)
        want = 3 if coast_state else band
        want = min(want, 3)
        pub[k] = want; counts[want] += 1
    out["schedule_counts"] = counts.tolist()
    out["schedule_frac"] = (counts/counts.sum()).tolist()
    json.dump(out, open(os.path.join(HERE, "phase2_bank.json"), "w"), indent=2)
    print("stream max diff", out["stream_max_diff"], "counts", counts, "frac", counts/counts.sum())


if __name__ == "__main__":
    main()