#!/usr/bin/env python3
"""Phase 2, increment 1: fp64 closed-loop port of the plant + GNC (truth state).

Configuration (a portable subset of the target):
  thruster_mode=1 (direct torque, no allocation, no orbit hold),
  estimator off, ctrl_use_est=false, point_mode=0 (Sun), no blend/lead/roll,
  track_fine_rate=0, track_dt=0.2, RK4 (no Heyoka).

Compares the port against a C++ `run_mission_batch` reference with the same
flags, per control interval: r, v, q, w, commanded torque, phase transitions.

The port is scalar-per-sample here (5 samples); batching/masking is the next
increment.  Everything is fp64; the fp64 port must reproduce the C++ to the
fp64 floor before any fp32 work.

Usage: env/bin/python feasibility/mlx_hybrid/phase2_port.py [N]
"""
import sys, os, json
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "Python"))
sys.path.insert(0, os.path.join(ROOT, "Python", "SAD_Project", "python"))
from target_config import target_bp
import sad_py
from phase1_abs_fp32 import qnorm, qmul, qdcm, qderiv, rk4, POS, DIR, MU

PI = np.pi
YEAR = 365.25 * 86400.0
SUN_PHASE0 = PI / 2.0


def qconj(q):
    return np.array([-q[0], -q[1], -q[2], q[3]])


def qerr(qd, qc):
    qe = qmul(qconj(qd), qc)
    if qe[3] < 0:
        qe = -qe
    return qe[:3]


def dcm_to_quat(R):
    S = R.T
    tr = np.trace(S)
    q = np.zeros(4)
    if tr > 0:
        s = 2.0 * np.sqrt(tr + 1.0)
        q[3] = 0.25 * s; q[0] = (S[2, 1]-S[1, 2])/s; q[1] = (S[0, 2]-S[2, 0])/s; q[2] = (S[1, 0]-S[0, 1])/s
    elif S[0, 0] > S[1, 1] and S[0, 0] > S[2, 2]:
        s = 2.0 * np.sqrt(1.0 + S[0, 0]-S[1, 1]-S[2, 2])
        q[0] = 0.25*s; q[1] = (S[0, 1]+S[1, 0])/s; q[2] = (S[0, 2]+S[2, 0])/s; q[3] = (S[2, 1]-S[1, 2])/s
    elif S[1, 1] > S[2, 2]:
        s = 2.0 * np.sqrt(1.0 + S[1, 1]-S[0, 0]-S[2, 2])
        q[0] = (S[0, 1]+S[1, 0])/s; q[1] = 0.25*s; q[2] = (S[1, 2]+S[2, 1])/s; q[3] = (S[0, 2]-S[2, 0])/s
    else:
        s = 2.0 * np.sqrt(1.0 + S[2, 2]-S[0, 0]-S[1, 1])
        q[0] = (S[0, 2]+S[2, 0])/s; q[1] = (S[1, 2]+S[2, 1])/s; q[2] = 0.25*s; q[3] = (S[1, 0]-S[0, 1])/s
    return q / np.linalg.norm(q)


def sun_pointing_quat(sun_n, roll_ref):
    x = sun_n / np.linalg.norm(sun_n)
    r = roll_ref - (roll_ref @ x) * x
    if np.linalg.norm(r) < 1e-9:
        r = np.array([0.0, 0.0, 1.0]) - (np.array([0.0, 0.0, 1.0]) @ x) * x
    if np.linalg.norm(r) < 1e-9:
        r = np.array([0.0, 1.0, 0.0])
    r = r / np.linalg.norm(r)
    z = np.cross(x, r); z = z / np.linalg.norm(z)
    y = np.cross(z, x); y = y / np.linalg.norm(y)
    R = np.stack([x, y, z], axis=0)
    return dcm_to_quat(R)


def make_bp(history=True):
    bp = target_bp(history=history)
    bp.thruster_mode = 1          # direct torque, no allocation, no orbit hold
    bp.orbit_hold = False
    bp.att_ukf = False
    bp.est_qraukf = False
    bp.ctrl_use_est = False
    bp.est_track_only = False
    bp.est_bank_n = 1
    bp.point_mode = 0             # Sun
    bp.point_blend_rate = 0.0
    bp.point_lead_s = 0.0
    bp.point_blend_settle_s = 0.0
    bp.track_ref_rate_max = 0.0
    bp.track_fine_rate = 0.0
    bp.point_roll_avoid = False
    bp.star_tracker_model = 0
    bp.imu_model = 0
    bp.record_history = history
    return bp


def draw(seed):
    bp = make_bp(False)
    dp = sad_py.DispersionParams()
    dp.disp_r_m = bp.disp_r_m; dp.disp_v_mps = bp.disp_v_mps
    dp.seed = seed; dp.flat = bp.disp_flat
    rp = bp.R_ORBIT * (1 - bp.eccentricity)
    vp = np.sqrt(bp.MU * (2 / rp - 1 / bp.R_ORBIT))
    d = sad_py.dispersion_draw(dp, 0, np.array([rp, 0, 0.0]), np.array([0, vp, 0.0]),
                               np.array([0, 0, 0, 1.0]), np.array([0.017, 0.0087, -0.0087]), 12)
    mass = bp.mass * float(np.asarray(d["mass"]).reshape(-1)[0])
    nominal_I = np.array([bp.mass/12*(bp.box_y**2+bp.box_z**2),
                          bp.mass/12*(bp.box_x**2+bp.box_z**2),
                          bp.mass/12*(bp.box_x**2+bp.box_y**2)])
    inertia = nominal_I * np.asarray(d["inertia"]).reshape(3)
    r0 = np.asarray(d["r0"], float).reshape(3)
    v0 = np.asarray(d["v0"], float).reshape(3)
    q0 = np.asarray(d["q0"], float).reshape(4)
    w0 = np.asarray(d["w0"], float).reshape(3)
    inc = np.deg2rad(bp.inclination_deg); raan = np.deg2rad(bp.raan_deg)
    ci, si = np.cos(inc), np.sin(inc)
    cr, sr = np.cos(raan), np.sin(raan)
    Rinc = np.array([[1, 0, 0], [0, ci, -si], [0, si, ci]])
    Rraan = np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]])
    r0 = Rraan @ (Rinc @ r0)
    v0 = Rraan @ (Rinc @ v0)
    return bp, mass, inertia, r0, v0, q0, w0


def run_port(hist, seed, bp, phase_schedule=None, phase_time0=0.0):
    _, mass, inertia, r0, v0, q0, w0 = draw(seed)
    inv = 1.0 / inertia
    t = np.r_[0.0, hist["t"]]
    n = len(t)
    q = q0.copy(); w = w0.copy()
    r = r0.copy(); v = v0.copy()
    phase = 0; phase_time = phase_time0
    integral = np.zeros(3)
    K = np.array([bp.detumble_K, bp.slew_K, bp.track_K])
    P = np.array([bp.detumble_P, bp.slew_P, bp.track_P])
    Ki = np.array([bp.detumble_Ki, bp.slew_Ki, bp.track_Ki])
    I_nom = np.array([bp.inertia_xx if bp.inertia_xx > 0 else bp.mass/12*(bp.box_y**2+bp.box_z**2),
                      bp.inertia_yy if bp.inertia_yy > 0 else bp.mass/12*(bp.box_x**2+bp.box_z**2),
                      bp.inertia_zz if bp.inertia_zz > 0 else bp.mass/12*(bp.box_x**2+bp.box_y**2)])
    tau_max = bp.tau_max
    q_slew = np.array([0.0, 0.0, np.sin(PI/4), np.cos(PI/4)])
    rec_tau = np.zeros((n, 3)); rec_phase = np.zeros(n, int)
    rec_r = np.zeros((n, 3)); rec_v = np.zeros((n, 3)); rec_q = np.zeros((n, 4)); rec_w = np.zeros((n, 3))
    rec_r[0] = r; rec_v[0] = v; rec_q[0] = q; rec_w[0] = w
    for i in range(n - 1):
        dt_ctrl = t[i+1] - t[i]
        settle = phase != 2
        sun_n = np.array([np.cos(2*PI*t[i]/YEAR + SUN_PHASE0),
                          np.sin(2*PI*t[i]/YEAR + SUN_PHASE0), 0.0])
        Rbi = qdcm(q[None, :])[0]
        roll_ref = Rbi.T @ np.array([0.0, 1.0, 0.0])
        q_sun = sun_pointing_quat(sun_n, roll_ref)
        # mission step
        phase_time += dt_ctrl
        rate = np.linalg.norm(w)
        qe = qmul(q_slew, qconj(q)); 
        if qe[3] < 0: qe = -qe
        ang_err = 2*np.arctan2(np.linalg.norm(qe[:3]), abs(qe[3]))
        if phase_schedule is not None:
            b0, b1 = phase_schedule
            phase = 0 if i < b0 else (1 if i < b1 else 2)
            phase_time = 0.0
        else:
            if phase == 0 and rate < 0.05 and phase_time > 2.0:
                phase = 1; phase_time = 0.0
            elif phase == 1 and ang_err < 0.1 and rate < 0.05:
                phase = 2; phase_time = 0.0
        q_des = np.array([0.0, 0.0, 0.0, 1.0]) if phase == 0 else (q_slew if phase == 1 else q_sun)
        ctrl_mode = phase
        # PD
        e = qerr(q_des, q)
        integral += e * dt_ctrl
        integral = np.clip(integral, -bp.pd_integral_limit, bp.pd_integral_limit)
        tau = np.zeros(3)
        for k in range(3):
            D = 1.0 + dt_ctrl*P[ctrl_mode]/I_nom[k] + 0.5*dt_ctrl*dt_ctrl*K[ctrl_mode]/I_nom[k]
            Ke = K[ctrl_mode]/D; Pe = (P[ctrl_mode] + 0.5*dt_ctrl*K[ctrl_mode])/D; Kie = Ki[ctrl_mode]/D
            tau[k] = -Ke*e[k] - Pe*w[k] - Kie*integral[k]
        tau = np.clip(tau, -tau_max, tau_max)
        rec_tau[i] = tau; rec_phase[i] = phase
        # plant
        nsub = 10 if settle else 1
        h = dt_ctrl / nsub
        x = np.concatenate([r, v, q, w])[None, :]
        Fb = np.zeros((1, 3)); Tb = tau[None, :]
        for _ in range(nsub):
            x = rk4(x, Fb, Tb, h, np.array([mass]), inertia[None, :], inv[None, :], np.float64)
        r, v, q, w = x[0, 0:3], x[0, 3:6], qnorm(x[0, 6:10]), x[0, 10:13]
        rec_r[i+1] = r; rec_v[i+1] = v; rec_q[i+1] = q; rec_w[i+1] = w
    return {"t": t, "r": rec_r, "v": rec_v, "q": rec_q, "w": rec_w,
            "tau": rec_tau, "phase": rec_phase}


def main():
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    PT0 = float(sys.argv[2]) if len(sys.argv) > 2 else 0.0
    seeds = [7100 + i for i in range(N)]
    bp = make_bp(True); bp.timing = True
    rows = []
    for seed in seeds:
        res = sad_py.run_mission_batch(1, seed, bp)
        hist = {"t": np.asarray(res["hist_t"]), "r": np.asarray(res["hist_r"]).reshape(-1, 3),
                "v": np.asarray(res["hist_v"]).reshape(-1, 3),
                "q": np.asarray(res["hist_q"]).reshape(-1, 4),
                "w": np.asarray(res["hist_w"]).reshape(-1, 3),
                "tau": np.asarray(res["hist_tau_cmd"]).reshape(-1, 3)}
        port = run_port(hist, seed, bp, phase_time0=PT0)
        cpp_phase = list(res["timing"]["phase_steps"])
        n = len(hist["t"])
        pr = port["r"][1:]; pv = port["v"][1:]; pq = qnorm(port["q"][1:]); pw = port["w"][1:]
        dr = np.linalg.norm(pr - hist["r"], axis=1)
        dv = np.linalg.norm(pv - hist["v"], axis=1)
        qb = qnorm(hist["q"])
        dth = 2*np.arccos(np.clip(np.abs(np.sum(pq*qb, axis=1)), -1, 1))
        dw = np.linalg.norm(pw - hist["w"], axis=1)
        dtau = np.linalg.norm(port["tau"][:n] - hist["tau"], axis=1)
        # phase transitions
        cp = np.flatnonzero(np.diff(np.r_[0, port["phase"]]))
        rows.append({"seed": seed, "n": n,
                     "dr_max": float(dr.max()), "dr_rms": float(np.sqrt((dr**2).mean())),
                     "dv_max": float(dv.max()), "dtheta_max": float(dth.max()),
                     "dtheta_rms": float(np.sqrt((dth**2).mean())),
                     "dw_max": float(dw.max()), "dtau_max": float(dtau.max()),
                     "dtau_rms": float(np.sqrt((dtau**2).mean())),
                     "phase_change_port": cp.tolist(),
                     "cpp_phase_steps": cpp_phase})
        print(rows[-1])
    out = {"config": "phase2 truth-control Sun direct-torque", "n": N,
           "phase_time0": PT0, "rows": rows}
    json.dump(out, open(os.path.join(HERE, "phase2_port.json"), "w"), indent=2)


if __name__ == "__main__":
    main()