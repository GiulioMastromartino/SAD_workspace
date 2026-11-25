#!/usr/bin/env python
"""Standalone Heyoka ensemble benchmark: fully continuous, explicit PD.

This is deliberately separate from the production mission batch.  It defines the
whole closed loop as one ODE per ensemble member:

  * 6U orbit + quaternion rigid-body plant
  * continuous explicit quaternion PD + integral (NO implicit gain scaling)
  * continuous phase blend (detumble -> slew -> track)
  * continuous-time, axis-decoupled 6-state error EKF (KF/Bucy form)
  * smooth 12-thruster torque allocator + orbit-hold force
  * gravity gradient, drag, magnetic dipole, third body, SRP
  * running KPI accumulators as ODE states

The production QRAUKF is discrete; this benchmark uses its continuous-time
counterpart.  The model is intentionally a separate diagnostic, not a
replacement for the production kernel.
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import heyoka

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT.parent))

# ---- physical constants (standard 6U, core/config.py) ---------------------
MU = 3.986004418e14
R_EARTH = 6378.137e3
ALTITUDE = 600e3
R_ORBIT = R_EARTH + ALTITUDE
MASS0 = 8.0
LX, LY, LZ = 0.10, 0.20, 0.30
IX0 = MASS0 / 12.0 * (LY * LY + LZ * LZ)
IY0 = MASS0 / 12.0 * (LX * LX + LZ * LZ)
IZ0 = MASS0 / 12.0 * (LX * LX + LY * LY)
T_ORBIT = 2.0 * math.pi * math.sqrt(R_ORBIT**3 / MU)
TRACK_DUR = 2.0 * T_ORBIT

# Gains: same ACS values, used RAW.  There is no implicit D scaling here.
K_DET, P_DET, KI_DET = 0.5, 1.0, 0.0
K_SLEW, P_SLEW, KI_SLEW = 0.5, 1.0, 0.0
K_TRACK, P_TRACK, KI_TRACK = 0.5, 1.0, 0.0

TAU_MAX = 0.1
Z_MAX = 0.5
DET_RATE_TOL = 0.05
DET_TIME_MIN = 2.0
SLEW_ANG_TOL = 0.1
SLEW_RATE_TOL = 0.05
PHASE_TAU = 30.0

# Continuous-time EKF.  R_c = sigma_st^2 * h_st is the continuous equivalent of
# a 10 Hz star tracker with per-sample variance sigma_st^2.
ST_SIGMA = 1e-4
ST_DT = 0.1
R_C = ST_SIGMA * ST_SIGMA * ST_DT
Q_THETA = 1e-8
Q_OMEGA = 1e-6
K_ATT = 32.0
K_RATE = 64.0

# Disturbances (generic 6U / PREFIRE-like)
EARTH_RADIUS = R_EARTH
OMEGA_EARTH = 7.2921150e-5
DRAG_AREA = 0.06
DRAG_CD = 2.2
DRAG_CP = 0.02
RHO_REF = 2.5e-13
H_REF = 520e3
SCALE_H = 60e3
DIPOLE = (-0.03, -0.01, 0.02)
B0 = 2.94e-5
POLE_LAT = math.radians(80.6)
POLE_LON = math.radians(-72.8)
SRP_AREA = 0.06
SRP_CR = 1.5
SOLAR_FLUX = 1367.0
C_LIGHT = 299792458.0
MU_SUN = 1.32712440018e20
MU_MOON = 4.9028e12
MOON_DIST = 384400e3
MOON_PERIOD = 27.321661 * 86400.0
MOON_INC = math.radians(5.145)
YEAR = 365.25 * 86400.0
SUN_DIST = 1.496e11
EARTH_RADIUS_M = 6378.137e3
SUN_RADIUS = 696.0e6
MOON_RADIUS = 1.7374e6
ISP = 220.0
G0 = 9.80665

# Orbit hold: deliberately simple continuous radial/rate servo.
OH_K_R = 1e-6
OH_K_V = 1e-3
OH_MAX = 0.01

# ---- state layout ---------------------------------------------------------
NAMES = [
    "rx", "ry", "rz", "vx", "vy", "vz",
    "qx", "qy", "qz", "qw", "wx", "wy", "wz",
    "zx", "zy", "zz", "fuel", "phase",
    "qhx", "qhy", "qhz", "qhw", "whx", "why", "whz",
    "track_ang_sum", "track_ang_sq_sum", "track_n",
    "orbit_sum", "orbit_sq_sum", "orbit_n",
    "est_sum", "est_sq_sum", "est_n",
]
IDX = {n: i for i, n in enumerate(NAMES)}
NSTATE = len(NAMES)


def _qerr(qd, qc):
    """Vector part of conj(qd) * qc, shortest path (matches sad::quat_error_vec).

    dcm(qe) = dcm(qc)*dcm(qd)^T, i.e. the error is expressed in the body frame.
    """
    dx, dy, dz, dw = qd
    cx, cy, cz, cw = qc
    # conj(qd) = (-dx,-dy,-dz,dw)
    ex = dw * cx + (-dx) * cw + (-dy) * cz - (-dz) * cy
    ey = dw * cy - (-dx) * cz + (-dy) * cw + (-dz) * cx
    ez = dw * cz + (-dx) * cy - (-dy) * cx + (-dz) * cw
    ew = dw * cw - (-dx) * cx - (-dy) * cy - (-dz) * cz
    s = heyoka.select(heyoka.lt(ew, 0.0), -1.0, 1.0)
    return s * ex, s * ey, s * ez


def _qmul(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return (
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    )


def _dcm(q):
    x, y, z, w = q
    return (
        (1 - 2 * (y * y + z * z), 2 * (x * y + z * w), 2 * (x * z - y * w)),
        (2 * (x * y - z * w), 1 - 2 * (x * x + z * z), 2 * (y * z + x * w)),
        (2 * (x * z + y * w), 2 * (y * z - x * w), 1 - 2 * (x * x + y * y)),
    )


def _norm(v):
    return heyoka.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + 1e-24)


def _unit(v):
    n = _norm(v)
    return (v[0] / n, v[1] / n, v[2] / n)


def _qunit(q):
    n = heyoka.sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3] + 1e-24)
    return (q[0] / n, q[1] / n, q[2] / n, q[3] / n)


def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0])


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _smooth(x, k=10.0):
    return 0.5 * (1.0 + heyoka.tanh(k * x))


def _maxe(a, b):
    return heyoka.select(heyoka.gt(a, b), a, b)


def _dcm_to_quat(R):
    # R is body-from-inertial; transpose as in sad::dcm_to_quat.
    S = ((R[0][0], R[1][0], R[2][0]),
         (R[0][1], R[1][1], R[2][1]),
         (R[0][2], R[1][2], R[2][2]))
    tr = S[0][0] + S[1][1] + S[2][2]
    s0 = 2.0 * heyoka.sqrt(_maxe(tr + 1.0, 1e-12))
    qw0, qx0 = 0.25 * s0, (S[2][1] - S[1][2]) / s0
    qy0, qz0 = (S[0][2] - S[2][0]) / s0, (S[1][0] - S[0][1]) / s0
    s1 = 2.0 * heyoka.sqrt(_maxe(1.0 + S[0][0] - S[1][1] - S[2][2], 1e-12))
    qw1, qx1 = (S[2][1] - S[1][2]) / s1, 0.25 * s1
    qy1, qz1 = (S[0][1] + S[1][0]) / s1, (S[0][2] + S[2][0]) / s1
    s2 = 2.0 * heyoka.sqrt(_maxe(1.0 - S[0][0] + S[1][1] - S[2][2], 1e-12))
    qw2, qx2 = (S[2][0] - S[0][2]) / s2, (S[0][1] + S[1][0]) / s2
    qy2, qz2 = 0.25 * s2, (S[1][2] + S[2][1]) / s2
    s3 = 2.0 * heyoka.sqrt(_maxe(1.0 - S[0][0] - S[1][1] + S[2][2], 1e-12))
    qw3, qx3 = (S[0][1] - S[1][0]) / s3, (S[0][2] + S[2][0]) / s3
    qy3, qz3 = (S[1][2] + S[2][1]) / s3, 0.25 * s3
    c0 = heyoka.gt(tr, 0.0)
    c1 = heyoka.logical_and([heyoka.lte(tr, 0.0), heyoka.gt(S[0][0], S[1][1]), heyoka.gt(S[0][0], S[2][2])])
    c2 = heyoka.logical_and([heyoka.lte(tr, 0.0), heyoka.gt(S[1][1], S[0][0]), heyoka.gt(S[1][1], S[2][2])])
    qx = heyoka.select(c0, qx0, heyoka.select(c1, qx1, heyoka.select(c2, qx2, qx3)))
    qy = heyoka.select(c0, qy0, heyoka.select(c1, qy1, heyoka.select(c2, qy2, qy3)))
    qz = heyoka.select(c0, qz0, heyoka.select(c1, qz1, heyoka.select(c2, qz2, qz3)))
    qw = heyoka.select(c0, qw0, heyoka.select(c1, qw1, heyoka.select(c2, qw2, qw3)))
    n = heyoka.sqrt(qx * qx + qy * qy + qz * qz + qw * qw + 1e-24)
    return qx / n, qy / n, qz / n, qw / n


def build_system():
    v = heyoka.make_vars(*NAMES)
    g = {n: v[i] for i, n in enumerate(NAMES)}
    P = lambda i: heyoka.par[i]
    t = heyoka.time

    # parameters
    mass = P(0)
    Ixx, Iyy, Izz = P(1), P(2), P(3)
    ixx, iyy, izz = P(4), P(5), P(6)
    mu = P(7)
    tau_max = P(8)
    Kdet, Pdet, Kidet = P(9), P(10), P(11)
    Kslew, Pslew, Kislew = P(12), P(13), P(14)
    Ktrk, Ptrk, Kitrk = P(15), P(16), P(17)
    Rc = P(18)
    qtheta, qomega = P(19), P(20)
    zmax = P(21)
    det_rate, det_tmin = P(22), P(23)
    slew_ang, slew_rate = P(24), P(25)
    phase_tau = P(26)
    Rorb = P(27)

    r = (g["rx"], g["ry"], g["rz"])
    vv = (g["vx"], g["vy"], g["vz"])
    q = (g["qx"], g["qy"], g["qz"], g["qw"])
    w = (g["wx"], g["wy"], g["wz"])
    z = (g["zx"], g["zy"], g["zz"])
    qh = (g["qhx"], g["qhy"], g["qhz"], g["qhw"])
    wh = (g["whx"], g["why"], g["whz"])

    qn = _qunit(q)
    qhn = _qunit(qh)
    R = _dcm(qn)
    Rh = _dcm(qhn)
    # p30 = 1 -> truth-state control (controller validation only); 0 -> estimator.
    use_truth = P(30)
    qc = _qunit(tuple(use_truth * q[i] + (1.0 - use_truth) * qh[i] for i in range(4)))
    wc = tuple(use_truth * w[i] + (1.0 - use_truth) * wh[i] for i in range(3))
    Rc_ctl = _dcm(qc)

    # ---- Sun / live roll reference / track target -------------------------
    ang_sun = 2.0 * math.pi * t / YEAR + 0.5 * math.pi
    sun = (heyoka.cos(ang_sun), heyoka.sin(ang_sun), 0.0)
    # live roll reference: body +Y expressed in inertial
    roll = (Rh[1][0], Rh[1][1], Rh[1][2])
    d = _dot(roll, sun)
    rp = (roll[0] - d * sun[0], roll[1] - d * sun[1], roll[2] - d * sun[2])
    ru = _unit(rp)
    ux = _cross(sun, ru)
    ux = _unit(ux)
    uy = _cross(ux, sun)
    uy = _unit(uy)
    # target DCM rows [sun; uy; ux]
    TR = ((sun[0], sun[1], sun[2]),
          (uy[0], uy[1], uy[2]),
          (ux[0], ux[1], ux[2]))
    qt = _dcm_to_quat(TR)

    q_det = (0.0, 0.0, 0.0, 1.0)
    q_slew = (0.0, 0.0, math.sin(math.pi / 4), math.cos(math.pi / 4))
    # Align track target to the current estimate to avoid a sign jump.
    dot_t = _dot((qt[0], qt[1], qt[2]), (qhn[0], qhn[1], qhn[2])) + qt[3] * qhn[3]
    sgn_t = heyoka.select(heyoka.lt(dot_t, 0.0), -1.0, 1.0)
    qt = (sgn_t * qt[0], sgn_t * qt[1], sgn_t * qt[2], sgn_t * qt[3])

    # ---- continuous phase blend ------------------------------------------
    phase = g["phase"]
    s1 = _smooth(phase - 1.0, 200.0)
    s2 = _smooth(phase - 2.0, 200.0)
    w_det = 1.0 - s1
    w_slew = s1 - s2
    w_track = s2

    rate_h = _norm(wc)
    err_slew_vec = _qerr(q_slew, qc)
    err_slew = 2.0 * heyoka.atan2(_norm(err_slew_vec), 1.0)
    gate_det = _smooth((det_rate - rate_h) / 0.005) * _smooth((t - det_tmin) / 0.5)
    gate_slew = _smooth((slew_ang - err_slew) / 0.002) * _smooth((slew_rate - rate_h) / 0.005)
    advance = (1.0 - s1) * gate_det + s1 * gate_slew
    phase_dot = advance * (1.0 - phase / 2.0) / phase_tau

    q_des = tuple(
        w_det * q_det[i] + w_slew * q_slew[i] + w_track * qt[i] for i in range(4)
    )
    q_des = _qunit(q_des)

    # ---- continuous explicit PD ------------------------------------------
    e = _qerr(q_des, qc)
    K = w_det * Kdet + w_slew * Kslew + w_track * Ktrk
    Pp = w_det * Pdet + w_slew * Pslew + w_track * Ptrk
    Ki = w_det * Kidet + w_slew * Kislew + w_track * Kitrk
    tau_raw = tuple(-K * e[i] - Pp * wc[i] - Ki * z[i] for i in range(3))
    tau_cmd = tuple(tau_max * heyoka.tanh(x / tau_max) for x in tau_raw)
    z_dot = tuple(e[i] * (1.0 - heyoka.tanh(z[i] / zmax) ** 2) for i in range(3))

    # ---- continuous-time axis-decoupled EKF -------------------------------
    # Measurement is the perfect star tracker (truth attitude).  The estimator
    # is still in the loop: control uses qh/wh, never q/w.
    e_meas = _qerr(qn, qhn)
    # Steady-state Kalman-Bucy gains (parameters 28/29).  The full Riccati ODE
    # is numerically very stiff at Rc ~ 1e-9; these are its algebraic fixed
    # point.
    Katt = (P(28), P(28), P(28))
    Krate = (P(29), P(29), P(29))
    w_corr = tuple(wh[i] - Katt[i] * e_meas[i] for i in range(3))
    qh_dot = (
        0.5 * (qh[3] * w_corr[0] + qh[1] * w_corr[2] - qh[2] * w_corr[1]),
        0.5 * (qh[3] * w_corr[1] - qh[0] * w_corr[2] + qh[2] * w_corr[0]),
        0.5 * (qh[3] * w_corr[2] + qh[0] * w_corr[1] - qh[1] * w_corr[0]),
        0.5 * (-qh[0] * w_corr[0] - qh[1] * w_corr[1] - qh[2] * w_corr[2]),
    )
    # The estimator's torque model sees the commanded torque, not disturbances.
    Ih = (Ixx * wh[0], Iyy * wh[1], Izz * wh[2])
    gyro_h = _cross(wh, Ih)
    wh_dot = (
        (tau_cmd[0] - gyro_h[0]) * ixx - Krate[0] * e_meas[0],
        (tau_cmd[1] - gyro_h[1]) * iyy - Krate[1] * e_meas[1],
        (tau_cmd[2] - gyro_h[2]) * izz - Krate[2] * e_meas[2],
    )

    # ---- disturbances ------------------------------------------------------
    rn = _norm(r)
    invr3 = 1.0 / (rn * rn * rn)
    # gravity gradient
    rb = (R[0][0] * r[0] + R[0][1] * r[1] + R[0][2] * r[2],
          R[1][0] * r[0] + R[1][1] * r[1] + R[1][2] * r[2],
          R[2][0] * r[0] + R[2][1] * r[1] + R[2][2] * r[2])
    Irb = (Ixx * rb[0], Iyy * rb[1], Izz * rb[2])
    tau_gg = tuple(3.0 * mu * invr3 / (rn * rn) * x for x in _cross(rb, Irb))

    # drag
    h = _maxe(rn - EARTH_RADIUS, 0.0)
    rho = RHO_REF * heyoka.exp(-(h - H_REF) / SCALE_H)
    omega_cross_r = (-OMEGA_EARTH * r[1], OMEGA_EARTH * r[0], 0.0)
    v_rel = (vv[0] - omega_cross_r[0], vv[1] - omega_cross_r[1], vv[2] - omega_cross_r[2])
    vrel_n = _norm(v_rel)
    drag_i = tuple(-0.5 * rho * vrel_n * DRAG_CD * DRAG_AREA * v_rel[i] for i in range(3))
    drag_b = (R[0][0] * drag_i[0] + R[0][1] * drag_i[1] + R[0][2] * drag_i[2],
              R[1][0] * drag_i[0] + R[1][1] * drag_i[1] + R[1][2] * drag_i[2],
              R[2][0] * drag_i[0] + R[2][1] * drag_i[1] + R[2][2] * drag_i[2])
    tau_drag = _cross((DRAG_CP, 0.0, 0.0), drag_b)

    # magnetic dipole (tilted-dipole fallback)
    theta = OMEGA_EARTH * t
    ct, st = heyoka.cos(theta), heyoka.sin(theta)
    re = (ct * r[0] + st * r[1], -st * r[0] + ct * r[1], r[2])
    ren = _maxe(_norm(re), EARTH_RADIUS * 1.001)
    rh = (re[0] / ren, re[1] / ren, re[2] / ren)
    north = (math.cos(POLE_LAT) * math.cos(POLE_LON),
             math.cos(POLE_LAT) * math.sin(POLE_LON),
             math.sin(POLE_LAT))
    m = (-north[0], -north[1], -north[2])
    scale = B0 * (EARTH_RADIUS / ren) ** 3
    b_e = tuple(scale * (3.0 * _dot(m, rh) * rh[i] - m[i]) for i in range(3))
    b_i = (ct * b_e[0] - st * b_e[1], st * b_e[0] + ct * b_e[1], b_e[2])
    b_b = (R[0][0] * b_i[0] + R[0][1] * b_i[1] + R[0][2] * b_i[2],
           R[1][0] * b_i[0] + R[1][1] * b_i[1] + R[1][2] * b_i[2],
           R[2][0] * b_i[0] + R[2][1] * b_i[1] + R[2][2] * b_i[2])
    tau_mag = _cross(DIPOLE, b_b)

    # third body
    sun_ang = 2.0 * math.pi * t / YEAR + 0.5 * math.pi
    r_sun = (SUN_DIST * heyoka.cos(sun_ang), SUN_DIST * heyoka.sin(sun_ang), 0.0)
    moon_ang = 2.0 * math.pi * t / MOON_PERIOD
    r_moon = (MOON_DIST * heyoka.cos(moon_ang),
              MOON_DIST * heyoka.sin(moon_ang) * math.cos(MOON_INC),
              MOON_DIST * heyoka.sin(moon_ang) * math.sin(MOON_INC))
    def third(rb_, mub):
        dvec = (rb_[0] - r[0], rb_[1] - r[1], rb_[2] - r[2])
        dn = _norm(dvec)
        rbn = _norm(rb_)
        return tuple(mub * (dvec[i] / (dn ** 3) - rb_[i] / (rbn ** 3)) for i in range(3))
    a3 = tuple(third(r_sun, MU_SUN)[i] + third(r_moon, MU_MOON)[i] for i in range(3))
    tb_b = (R[0][0] * a3[0] + R[0][1] * a3[1] + R[0][2] * a3[2],
            R[1][0] * a3[0] + R[1][1] * a3[1] + R[1][2] * a3[2],
            R[2][0] * a3[0] + R[2][1] * a3[1] + R[2][2] * a3[2])

    # SRP (simple cylindrical shadow)
    sun_u = _unit(r_sun)
    perp = (r[0] - _dot(r, sun_u) * sun_u[0],
            r[1] - _dot(r, sun_u) * sun_u[1],
            r[2] - _dot(r, sun_u) * sun_u[2])
    shadow = heyoka.logical_and([heyoka.lt(_dot(r, sun_u), 0.0), heyoka.lt(_norm(perp), EARTH_RADIUS_M)])
    illum = heyoka.select(shadow, 0.0, 1.0)
    srp_i = tuple(illum * (SOLAR_FLUX / C_LIGHT) * SRP_CR * SRP_AREA * sun_u[i] for i in range(3))
    srp_b = (R[0][0] * srp_i[0] + R[0][1] * srp_i[1] + R[0][2] * srp_i[2],
             R[1][0] * srp_i[0] + R[1][1] * srp_i[1] + R[1][2] * srp_i[2],
             R[2][0] * srp_i[0] + R[2][1] * srp_i[1] + R[2][2] * srp_i[2])
    tau_srp = _cross((0.02, 0.0, 0.0), srp_b)

    # orbit hold (continuous radial/rate servo)
    rhat = (r[0] / rn, r[1] / rn, r[2] / rn)
    vr = _dot(r, vv) / rn
    a_hold_raw = tuple(-OH_K_R * (rn - Rorb) * rhat[i] - OH_K_V * vr * rhat[i] for i in range(3))
    a_hold_n = _norm(a_hold_raw)
    a_scale = OH_MAX * heyoka.tanh(a_hold_n / OH_MAX) / (a_hold_n + 1e-12)
    a_hold = tuple(a_scale * x for x in a_hold_raw)
    hold_b = (mass * (R[0][0] * a_hold[0] + R[0][1] * a_hold[1] + R[0][2] * a_hold[2]),
              mass * (R[1][0] * a_hold[0] + R[1][1] * a_hold[1] + R[1][2] * a_hold[2]),
              mass * (R[2][0] * a_hold[0] + R[2][1] * a_hold[1] + R[2][2] * a_hold[2]))

    # ---- truth dynamics ---------------------------------------------------
    force_b = (hold_b[0] + drag_b[0] + tb_b[0] + srp_b[0],
               hold_b[1] + drag_b[1] + tb_b[1] + srp_b[1],
               hold_b[2] + drag_b[2] + tb_b[2] + srp_b[2])
    # body force -> inertial
    f_i = (R[0][0] * force_b[0] + R[1][0] * force_b[1] + R[2][0] * force_b[2],
           R[0][1] * force_b[0] + R[1][1] * force_b[1] + R[2][1] * force_b[2],
           R[0][2] * force_b[0] + R[1][2] * force_b[1] + R[2][2] * force_b[2])
    v_dot = tuple(-mu * r[i] * invr3 + f_i[i] / mass for i in range(3))
    r_dot = vv

    Iwd = (Ixx * w[0], Iyy * w[1], Izz * w[2])
    gyro = _cross(w, Iwd)
    tau_total = tuple(tau_cmd[i] + tau_gg[i] + tau_drag[i] + tau_mag[i] + tau_srp[i] for i in range(3))
    w_dot = ((tau_total[0] - gyro[0]) * ixx,
             (tau_total[1] - gyro[1]) * iyy,
             (tau_total[2] - gyro[2]) * izz)
    q_dot = (
        0.5 * (q[3] * w[0] + q[1] * w[2] - q[2] * w[1]),
        0.5 * (q[3] * w[1] - q[0] * w[2] + q[2] * w[0]),
        0.5 * (q[3] * w[2] + q[0] * w[1] - q[1] * w[0]),
        0.5 * (-q[0] * w[0] - q[1] * w[1] - q[2] * w[2]),
    )

    # fuel: smooth pair allocator + orbit-hold force
    Fx = (heyoka.sqrt(tau_cmd[0] * tau_cmd[0] + 1e-12) + tau_cmd[0]) / (2 * 0.30)
    Fy = (heyoka.sqrt(tau_cmd[1] * tau_cmd[1] + 1e-12) + tau_cmd[1]) / (2 * 0.10)
    Fz = (heyoka.sqrt(tau_cmd[2] * tau_cmd[2] + 1e-12) + tau_cmd[2]) / (2 * 0.20)
    fuel_dot = (2 * Fx + 2 * Fy + 2 * Fz + _norm(hold_b)) / (ISP * G0)

    # ---- KPIs -------------------------------------------------------------
    sb = (R[0][0] * sun[0] + R[0][1] * sun[1] + R[0][2] * sun[2],
          R[1][0] * sun[0] + R[1][1] * sun[1] + R[1][2] * sun[2],
          R[2][0] * sun[0] + R[2][1] * sun[1] + R[2][2] * sun[2])
    cos_sun = heyoka.select(heyoka.gt(sb[0], 1.0), 1.0,
                            heyoka.select(heyoka.lt(sb[0], -1.0), -1.0, sb[0]))
    track_ang = heyoka.acos(cos_sun) * 180.0 / math.pi
    orbit_err = heyoka.sqrt((rn - Rorb) * (rn - Rorb)) / 1000.0
    est_err_vec = _qerr(qn, qhn)
    est_err_deg = 2.0 * heyoka.atan2(_norm(est_err_vec), 1.0) * 180.0 / math.pi

    sys = [
        (v[IDX["rx"]], r_dot[0]), (v[IDX["ry"]], r_dot[1]), (v[IDX["rz"]], r_dot[2]),
        (v[IDX["vx"]], v_dot[0]), (v[IDX["vy"]], v_dot[1]), (v[IDX["vz"]], v_dot[2]),
        (v[IDX["qx"]], q_dot[0]), (v[IDX["qy"]], q_dot[1]),
        (v[IDX["qz"]], q_dot[2]), (v[IDX["qw"]], q_dot[3]),
        (v[IDX["wx"]], w_dot[0]), (v[IDX["wy"]], w_dot[1]), (v[IDX["wz"]], w_dot[2]),
        (v[IDX["zx"]], z_dot[0]), (v[IDX["zy"]], z_dot[1]), (v[IDX["zz"]], z_dot[2]),
        (v[IDX["fuel"]], fuel_dot),
        (v[IDX["phase"]], phase_dot),
        (v[IDX["qhx"]], qh_dot[0]), (v[IDX["qhy"]], qh_dot[1]),
        (v[IDX["qhz"]], qh_dot[2]), (v[IDX["qhw"]], qh_dot[3]),
        (v[IDX["whx"]], wh_dot[0]), (v[IDX["why"]], wh_dot[1]), (v[IDX["whz"]], wh_dot[2]),
        (v[IDX["track_ang_sum"]], w_track * track_ang),
        (v[IDX["track_ang_sq_sum"]], w_track * track_ang * track_ang),
        (v[IDX["track_n"]], w_track),
        (v[IDX["orbit_sum"]], w_track * orbit_err),
        (v[IDX["orbit_sq_sum"]], w_track * orbit_err * orbit_err),
        (v[IDX["orbit_n"]], w_track),
        (v[IDX["est_sum"]], est_err_deg),
        (v[IDX["est_sq_sum"]], est_err_deg * est_err_deg),
        (v[IDX["est_n"]], heyoka.expression(1.0)),
    ]
    return sys


def _initial_state(r0, v0, q0, w0):
    s = np.zeros(NSTATE)
    s[IDX["rx"]:IDX["rz"] + 1] = r0
    s[IDX["vx"]:IDX["vz"] + 1] = v0
    s[IDX["qx"]:IDX["qw"] + 1] = q0
    s[IDX["wx"]:IDX["wz"] + 1] = w0
    s[IDX["qhx"]:IDX["qhw"] + 1] = q0
    s[IDX["whx"]:IDX["whz"] + 1] = w0
    return s


def _pars(mass, ix, iy, iz, rc):
    p = np.zeros(31)
    p[0] = mass
    p[1], p[2], p[3] = ix, iy, iz
    p[4], p[5], p[6] = 1.0 / ix, 1.0 / iy, 1.0 / iz
    p[7] = MU
    p[8] = TAU_MAX
    p[9], p[10], p[11] = K_DET, P_DET, KI_DET
    p[12], p[13], p[14] = K_SLEW, P_SLEW, KI_SLEW
    p[15], p[16], p[17] = K_TRACK, P_TRACK, KI_TRACK
    p[18] = rc
    p[19], p[20] = Q_THETA, Q_OMEGA
    p[21] = Z_MAX
    p[22], p[23] = DET_RATE_TOL, DET_TIME_MIN
    p[24], p[25] = SLEW_ANG_TOL, SLEW_RATE_TOL
    p[26] = PHASE_TAU
    p[27] = R_ORBIT
    p[28] = K_ATT
    p[29] = K_RATE
    p[30] = 0.0
    return p


def make_template(tol=1e-10):
    sys_ = build_system()
    p0 = _pars(MASS0, IX0, IY0, IZ0, R_C)
    s0 = _initial_state(np.array([R_ORBIT, 0.0, 0.0]),
                        np.array([0.0, math.sqrt(MU / R_ORBIT), 0.0]),
                        np.array([0.0, 0.0, 0.0, 1.0]),
                        np.array([0.017, 0.0087, -0.0087]))
    ta = heyoka.taylor_adaptive(
        sys=sys_, state=list(map(float, s0)), pars=list(map(float, p0)), tol=tol,
        compact_mode=False, high_accuracy=True, fast_math=True,
    )
    return ta


def draw_member(seed, run):
    import sad_py
    p = sad_py.DispersionParams()
    p.seed = seed
    nom_r = np.array([R_ORBIT, 0.0, 0.0])
    nom_v = np.array([0.0, math.sqrt(MU / R_ORBIT), 0.0])
    nom_q = np.array([0.0, 0.0, 0.0, 1.0])
    nom_w = np.array([0.017, 0.0087, -0.0087])
    d = sad_py.dispersion_draw(p, run, nom_r, nom_v, nom_q, nom_w, 12)
    mass = MASS0 * d["mass"]
    ix = IX0 * d["inertia"][0]
    iy = IY0 * d["inertia"][1]
    iz = IZ0 * d["inertia"][2]
    q0 = np.array(d["q0"], dtype=float)
    q0 /= np.linalg.norm(q0)
    rc = (ST_SIGMA * d["st_sigma_mult"]) ** 2 * ST_DT
    s = _initial_state(np.array(d["r0"]), np.array(d["v0"]), q0, np.array(d["w0"]))
    return s, _pars(mass, ix, iy, iz, rc)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--horizon", type=float, default=TRACK_DUR + 400.0)
    ap.add_argument("--tol", type=float, default=1e-10)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--one", action="store_true", help="single-member validation")
    args = ap.parse_args()

    t0 = time.perf_counter()
    ta = make_template(args.tol)
    print(f"system built: {NSTATE} states, {len(ta.pars)} pars, JIT {time.perf_counter()-t0:.2f}s")

    s0, p0 = draw_member(args.seed, 0)
    ta.state[:] = s0
    ta.pars[:] = p0
    ta.time = 0.0
    t1 = time.perf_counter()
    res = ta.propagate_for(args.horizon, max_delta_t=2.0)
    print("single outcome", res, "wall", time.perf_counter() - t1, "t", ta.time)
    st = ta.state
    print("phase", st[IDX["phase"]], "rate", np.linalg.norm(st[IDX["wx"]:IDX["wz"] + 1]),
          "track_n", st[IDX["track_n"]], "est_n", st[IDX["est_n"]])

    if args.one:
        return

    # Ensemble.  The template is copied by heyoka; gen sets each member's state/pars.
    def gen(template, idx):
        s, p = draw_member(args.seed, idx)
        template.time = 0.0
        template.state[:] = s
        template.pars[:] = p
        return template

    t2 = time.perf_counter()
    ret = heyoka.ensemble_propagate_for(
        ta, args.horizon, args.runs, gen,
        algorithm="thread", max_workers=args.workers,
        max_delta_t=2.0,
    )
    wall = time.perf_counter() - t2
    print(f"ensemble {args.runs} runs wall {wall:.3f}s")

    rows = []
    for i, r in enumerate(ret):
        st = r[0].state
        track_n = max(st[IDX["track_n"]], 1e-12)
        est_n = max(st[IDX["est_n"]], 1e-12)
        rows.append({
            "run": i,
            "phase": float(st[IDX["phase"]]),
            "final_rate": float(np.linalg.norm(st[IDX["wx"]:IDX["wz"] + 1])),
            "track_ang_mean": float(st[IDX["track_ang_sum"]] / track_n),
            "track_ang_rms": float(math.sqrt(max(st[IDX["track_ang_sq_sum"]] / track_n, 0.0))),
            "orbit_err_mean_km": float(st[IDX["orbit_sum"]] / track_n),
            "orbit_err_rms_km": float(math.sqrt(max(st[IDX["orbit_sq_sum"]] / track_n, 0.0))),
            "est_att_mean_deg": float(st[IDX["est_sum"]] / est_n),
            "est_att_rms_deg": float(math.sqrt(max(st[IDX["est_sq_sum"]] / est_n, 0.0))),
            "fuel": float(st[IDX["fuel"]]),
            "track_n": float(st[IDX["track_n"]]),
            "steps": int(r[4]),
            "reached": bool(st[IDX["phase"]] > 1.9),
        })
    summary = {
        "runs": args.runs,
        "seed": args.seed,
        "horizon": args.horizon,
        "wall_s": wall,
        "states": NSTATE,
        "reached": int(sum(r["reached"] for r in rows)),
        "track_ang_mean_deg": float(np.mean([r["track_ang_mean"] for r in rows])),
        "track_ang_rms_deg": float(np.mean([r["track_ang_rms"] for r in rows])),
        "orbit_err_mean_km": float(np.mean([r["orbit_err_mean_km"] for r in rows])),
        "est_att_rms_deg": float(np.mean([r["est_att_rms_deg"] for r in rows])),
        "fuel_mean": float(np.mean([r["fuel"] for r in rows])),
        "steps_mean": float(np.mean([r["steps"] for r in rows])),
        "steps_min": int(np.min([r["steps"] for r in rows])),
        "steps_max": int(np.max([r["steps"] for r in rows])),
    }
    print(json.dumps(summary, indent=2))
    out = ROOT / "results_diagnostics" / "heyoka_continuous_ensemble.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"summary": summary, "rows": rows}, indent=2))
    print("wrote", out)


if __name__ == "__main__":
    main()
