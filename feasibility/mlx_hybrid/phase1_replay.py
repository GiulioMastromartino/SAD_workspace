#!/usr/bin/env python3
"""Phase 1: fp64 reference replay for one target-config sample.

Reconstructs the 13-state plant from the recorded per-jet throttle using the
same RK4 as cpp/dynamics/sad_dynamics.cpp.  Validates the replay against the
C++ history before it is used to drive the fp32 deviation kernel.

Usage:
  env/bin/python feasibility/mlx_hybrid/phase1_replay.py [seed]
"""
import sys, os, json
import numpy as np
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "feasibility", "mlx_hybrid"))
sys.path.insert(0, os.path.join(ROOT, "Python"))
sys.path.insert(0, os.path.join(ROOT, "Python", "SAD_Project", "python"))
from target_config import target_bp
import sad_py

POS = np.array([
    [0.05, 0.10, 0.0], [0.05, -0.10, 0.0], [-0.05, 0.10, 0.0], [-0.05, -0.10, 0.0],
    [0.05, 0.0, 0.15], [-0.05, 0.0, 0.15], [0.05, 0.0, -0.15], [-0.05, 0.0, -0.15],
    [0.0, 0.10, 0.15], [0.0, 0.10, -0.15], [0.0, -0.10, 0.15], [0.0, -0.10, -0.15],
])
DIR = np.array([
    [-1, 0, 0], [-1, 0, 0], [1, 0, 0], [1, 0, 0],
    [0, 0, -1], [0, 0, -1], [0, 0, 1], [0, 0, 1],
    [0, -1, 0], [0, -1, 0], [0, 1, 0], [0, 1, 0],
], float)
TMAX0 = 0.5


def quat_mul(a, b):
    x1, y1, z1, w1 = a
    x2, y2, z2, w2 = b
    return np.array([
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2,
        w1*w2 - x1*x2 - y1*y2 - z1*z2,
    ])


def quat_norm(q):
    return q / np.linalg.norm(q)


def quat_to_dcm(q):
    x, y, z, w = q
    return np.array([
        [1-2*(y*y+z*z), 2*(x*y+z*w), 2*(x*z-y*w)],
        [2*(x*y-z*w), 1-2*(x*x+z*z), 2*(y*z+x*w)],
        [2*(x*z+y*w), 2*(y*z-x*w), 1-2*(x*x+y*y)],
    ])


def quat_deriv(q, w):
    x, y, z, qw = q
    wx, wy, wz = w
    return 0.5 * np.array([
        qw*wx + y*wz - z*wy,
        qw*wy - x*wz + z*wx,
        qw*wz + x*wy - y*wx,
        -x*wx - y*wy - z*wz,
    ])


def rhs(x, Fb, Tb, mass, inertia, inv_inertia, mu):
    r, v, q, w = x[0:3], x[3:6], x[6:10], x[10:13]
    q = quat_norm(q)
    Rn = max(np.linalg.norm(r), 1e3)
    a_grav = -mu * r / Rn**3
    Rbi = quat_to_dcm(q)
    Fi = Rbi.T @ Fb
    ai = Fi / mass + a_grav
    rb = Rbi @ r
    tgg = (3.0 * mu / Rn**5) * np.cross(rb, inertia @ rb)
    wdot = inv_inertia @ (Tb + tgg - np.cross(w, inertia @ w))
    return np.concatenate([v, ai, quat_deriv(q, w), wdot])


def rk4(x, Fb, Tb, h, mass, inertia, inv_inertia, mu):
    k1 = rhs(x, Fb, Tb, mass, inertia, inv_inertia, mu)
    k2 = rhs(x + 0.5*h*k1, Fb, Tb, mass, inertia, inv_inertia, mu)
    k3 = rhs(x + 0.5*h*k2, Fb, Tb, mass, inertia, inv_inertia, mu)
    k4 = rhs(x + h*k3, Fb, Tb, mass, inertia, inv_inertia, mu)
    y = x + (h/6.0)*(k1 + 2*k2 + 2*k3 + k4)
    y[6:10] = quat_norm(y[6:10])
    return y


def sample(seed):
    bp = target_bp(history=True)
    r = sad_py.run_mission_batch(1, seed, bp)
    hist = {k: np.asarray(v, float) for k, v in r.items() if k.startswith("hist_")}
    t = hist["hist_t"]
    n = len(t)
    hrs = {
        "t": t,
        "r": hist["hist_r"].reshape(n, 3),
        "v": hist["hist_v"].reshape(n, 3),
        "q": hist["hist_q"].reshape(n, 4),
        "w": hist["hist_w"].reshape(n, 3),
        "thr": hist["hist_thr"].reshape(n, 12),
    }
    # dispersion draw (same seed, run 0)
    dp = sad_py.DispersionParams()
    dp.disp_r_m = bp.disp_r_m
    dp.disp_v_mps = bp.disp_v_mps
    dp.seed = seed
    dp.flat = bp.disp_flat
    rp = bp.R_ORBIT * (1 - bp.eccentricity)
    vp = np.sqrt(bp.MU * (2/rp - 1/bp.R_ORBIT))
    d = sad_py.dispersion_draw(dp, 0, np.array([rp, 0, 0.0]), np.array([0, vp, 0.0]),
                               np.array([0, 0, 0, 1.0]), np.array([0.017, 0.0087, -0.0087]), 12)
    mass = bp.mass * float(np.asarray(d["mass"]).reshape(-1)[0])
    inertia = np.diag([bp.mass/12*(bp.box_y**2+bp.box_z**2),
                       bp.mass/12*(bp.box_x**2+bp.box_z**2),
                       bp.mass/12*(bp.box_x**2+bp.box_y**2)]) * np.asarray(d["inertia"]).reshape(3)
    tmax = TMAX0 * np.asarray(d["tmax"]).reshape(12)
    return bp, hrs, r, mass, inertia, tmax


def replay(hrs, mass, inertia, tmax, tmax_shift=1, nsub_track=1):
    t = hrs["t"]
    n = len(t)
    x = np.concatenate([hrs["r"][0], hrs["v"][0], hrs["q"][0], hrs["w"][0]])
    inv = np.linalg.inv(inertia)
    mu = target_bp().MU
    out = np.zeros((n, 13)); out[0] = x
    for i in range(n - 1):
        dt = t[i+1] - t[i]
        j = min(i + tmax_shift, n - 1)
        u = hrs["thr"][j]
        Fb = (u * tmax)[:, None] * DIR
        Fb = Fb.sum(axis=0)
        Tb = np.cross(POS, (u * tmax)[:, None] * DIR).sum(axis=0)
        nsub = 10 if abs(dt - 0.1) < 1e-9 else nsub_track
        h = dt / nsub
        for _ in range(nsub):
            x = rk4(x, Fb, Tb, h, mass, inertia, inv, mu)
        out[i+1] = x
    return out


def main():
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 7100
    bp, hrs, r, mass, inertia, tmax = sample(seed)
    print("seed", seed, "n", len(hrs["t"]), "mass", mass, "tmax0", tmax[0])
    for shift in (0, 1):
        out = replay(hrs, mass, inertia, tmax, tmax_shift=shift)
        dr = np.max(np.linalg.norm(out[:, 0:3] - hrs["r"], axis=1))
        dv = np.max(np.linalg.norm(out[:, 3:6] - hrs["v"], axis=1))
        dq = np.max(np.abs(np.sum(out[:, 6:10] * hrs["q"], axis=1)) - 1.0)
        dw = np.max(np.linalg.norm(out[:, 10:13] - hrs["w"], axis=1))
        print(f"shift={shift} max|dr|={dr:.3e} m  max|dv|={dv:.3e} m/s  q dot={dq:.3e}  max|dw|={dw:.3e} rad/s")
    np.savez_compressed(os.path.join(os.path.dirname(__file__), "phase1_one_sample.npz"),
                       t=hrs["t"], r=hrs["r"], v=hrs["v"], q=hrs["q"], w=hrs["w"],
                       thr=hrs["thr"], mass=mass, inertia=inertia, tmax=tmax)
    print("saved phase1_one_sample.npz")


if __name__ == "__main__":
    main()