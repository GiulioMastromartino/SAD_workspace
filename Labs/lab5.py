#!/usr/bin/env python3
"""Lab 5 -- Torque-free rigid body (tumbling): 312 Euler-angle kinematics with
singularity accounting, pointing error w.r.t. the nominal inertial direction.

Problem statement (course sheet)
--------------------------------
Principal moments of inertia (body principal axes)

    I_x = 0.0700 kg m^2 ,  I_y = 0.0550 kg m^2 ,  I_z = 0.0250 kg m^2

Initial conditions

    w_x(0) = +-C  rad/s ,  w_y(0) = 0.1 rad/s ,  w_z(0) = 0.1 rad/s ,
    C in [0.2, 2*pi] rad/s

Dynamics (Euler equations, body frame, torque free)

    w_x' = (I_y - I_z)/I_x * w_y w_z
    w_y' = (I_z - I_x)/I_y * w_x w_z
    w_z' = (I_x - I_y)/I_z * w_y w_x

Kinematics (Euler angles, sequence 3-1-2: first rotation phi about axis 3,
second theta about axis 1, third psi about axis 2)

    phi' = (w_z cos(psi) - w_x sin(psi)) / cos(theta)
    theta' = w_x cos(psi) + w_z sin(psi)
    psi' = w_y - (w_z cos(psi) - w_x sin(psi)) tan(theta)

The sequence 312 is a Tait-Bryan sequence, therefore the kinematic equations
are singular for theta = (2n+1) pi/2 (here |cos theta| -> 0): the pair
(phi, psi) becomes degenerate and the rates phi', psi' blow up.

Tasks
-----
 1. Simulate the kinematics by accounting for the presence of singularities.
 2. Compute the pointing error w.r.t. the nominal direction [1, 0, 0]^T in the
    inertial frame, for initial attitudes such that, in the inertial frame,
    h(0) || [1, 0, 0]^T  (h = angular momentum).

Method implemented here
-----------------------
* The whole model is written *symbolically* with heyoka (heyoka.expression
  objects): the torque-free dynamics are coupled with two attitude
  representations,
    - the 312 Euler angles (the equations of the lab sheet), and
    - the attitude quaternion (singularity free carrier).
* Integration starts at t = 0 and the state is **polled** at fixed intervals
  dt_poll = T_fast / n, with T_fast = 2*pi/w_max the fastest characteristic
  period of the motion (the body whirl) and n the "poll factor" (default 20):
  the state is polled 20 times per period of the fastest frequency change of
  the derivative.  The grid is additionally refined to dt_poll <= eps/(2 w_max)
  so that the gimbal-lock windows (2*eps wide in theta) are always resolved
  by the polls.
* The singular windows (|cos theta| < eps) are *accounted for* by carrying the
  attitude across them with the singularity-free quaternion formulation and by
  re-initialising the 312 Euler angles from it at the exit of each window.
  The lab-sheet kinematic equations are therefore reproduced (and verified)
  on every regular window.
* Every heyoka result is confronted with an **independent real reference**:
  a SciPy DOP853 integration of the *same physics* written in a completely
  different formulation (direction cosine matrix, 12 states, RK8).  The
  estimated tolerance is TOL_CHECK = 1e-6 (the accuracy requested by the
  lab) and the script reports the actual max deviations and fails loudly if
  the tolerance is not met.

Results obtained with this script (C = 2*pi, 10 s, n = 20)
---------------------------------------------------------
  pointing error (body x-axis vs the nominal [1,0,0]) : 0.80 deg mean
  nutation frequency measured / flat-spin theory      : 4.40202 / 4.40231 rad/s
  gimbal locks crossed in 10 s                        : 20
  max |heyoka - reference| over everything           : 4.1e-13  (tolerance 1e-6)

Run
---
    Python/env/bin/python Labs/lab5.py            # full report + figures
    Python/env/bin/python Labs/lab5.py --quick    # short run, no figures
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import sys
import time
from dataclasses import dataclass, field

import numpy as np

try:
    import heyoka as hyk
except ImportError:  # pragma: no cover
    sys.exit(
        "heyoka not found in this interpreter.\n"
        "Use the project environment:  Python/env/bin/python Labs/lab5.py"
    )

# --------------------------------------------------------------------------
# 1. Problem data and numerical settings
# --------------------------------------------------------------------------

IX, IY, IZ = 0.0700, 0.0550, 0.0250          # principal moments [kg m^2]
WY0, WZ0 = 0.1, 0.1                          # initial transverse rates [rad/s]
C_MIN, C_MAX = 0.2, 2.0 * math.pi            # range of the spin amplitude C

NOMINAL = np.array([1.0, 0.0, 0.0])           # nominal inertial direction

T_FINAL = 10.0                               # simulated horizon [s]
POLL_FACTOR = 20                             # n: polls per fastest period
TOL_HEYOKA = 1.0e-12                         # Taylor integrator tolerance
TOL_REF = 1.0e-13                            # SciPy reference tolerances
TOL_CHECK = 1.0e-6                           # estimated tolerance (lab target)
SING_EPS = 0.05                              # |cos theta| defining a window
C_GRID = (0.2, 0.5, 1.0, 2.0, 4.0, 2.0 * math.pi)

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "results")


# --------------------------------------------------------------------------
# 2. Symbolic models (heyoka)
# --------------------------------------------------------------------------


def _euler_terms():
    """Coefficients of the Euler equations, symbolic in (I_x, I_y, I_z)."""
    ix, iy, iz = hyk.par[0], hyk.par[1], hyk.par[2]
    return ((iy - iz) / ix, (iz - ix) / iy, (ix - iy) / iz)


def build_euler_system():
    """6-state heyoka system: [w_x, w_y, w_z, phi, theta, psi] (lab sheet).

    The kinematics are exactly the ones printed on the lab sheet; they are
    singular for cos(theta) = 0 (gimbal lock of the 312 Tait-Bryan sequence).
    """
    wx, wy, wz, phi, th, psi = hyk.make_vars("wx", "wy", "wz", "phi", "th", "psi")
    c1, c2, c3 = _euler_terms()

    p = wz * hyk.cos(psi) - wx * hyk.sin(psi)      # helper term of the sheet

    return [
        (wx, c1 * wy * wz),
        (wy, c2 * wx * wz),
        (wz, c3 * wy * wx),
        (phi, p / hyk.cos(th)),
        (th, wx * hyk.cos(psi) + wz * hyk.sin(psi)),
        (psi, wy - p * hyk.tan(th)),
    ]


def build_quaternion_system():
    """7-state heyoka system: [q1, q2, q3, q4, w_x, w_y, w_z].

    q is the body<-inertial quaternion (vector part first, scalar last) with
    q' = 1/2 * Omega(w) q, Omega as in the course notes.  This formulation has
    no singularity, hence it carries the attitude across the gimbal lock.
    """
    q1, q2, q3, q4, wx, wy, wz = hyk.make_vars(
        "q1", "q2", "q3", "q4", "wx", "wy", "wz"
    )
    c1, c2, c3 = _euler_terms()

    # q' = 1/2 * Omega(w) q, with the skew-symmetric
    # Omega = [[0, w3, -w2, w1], [-w3, 0, w1, w2], [w2, -w1, 0, w3], [-w1, -w2, -w3, 0]]
    # (so that |q| is preserved exactly, as required for a unit quaternion)
    dq1 = 0.5 * (wz * q2 - wy * q3 + wx * q4)
    dq2 = 0.5 * (-wz * q1 + wx * q3 + wy * q4)
    dq3 = 0.5 * (wy * q1 - wx * q2 + wz * q4)
    dq4 = 0.5 * (-wx * q1 - wy * q2 - wz * q3)

    return [
        (q1, dq1),
        (q2, dq2),
        (q3, dq3),
        (q4, dq4),
        (wx, c1 * wy * wz),
        (wy, c2 * wx * wz),
        (wz, c3 * wy * wx),
    ]


# --------------------------------------------------------------------------
# 3. Attitude helpers (numpy)
# --------------------------------------------------------------------------


def _r1(a):
    return np.array(
        [[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]]
    )


def _r2(a):
    return np.array(
        [[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]]
    )


def _r3(a):
    return np.array(
        [[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]]
    )


def dcm_312(phi, th, psi):
    """DCM A_{B/N} of the 312 sequence, consistent with the lab-sheet rates.

    The lab-sheet kinematic equations satisfy  dA/dt = -[w x] A  with this
    matrix (checked at run time by `check_convention`).
    """
    return _r2(-psi) @ _r1(-th) @ _r3(-phi)


def angles_from_dcm(a):
    """Principal 312 angles recovered from a DCM (theta in [-pi/2, pi/2]).

    With A = R2(-psi) R1(-theta) R3(-phi) the relevant elements are
    A[1][2] = sin(theta), A[1][0] = -cos(theta) sin(phi),
    A[1][1] = cos(theta) cos(phi), A[0][2] = -sin(psi) sin(theta),
    A[2][2] = cos(psi) sin(theta).
    """
    th = math.asin(max(-1.0, min(1.0, a[1, 2])))
    phi = math.atan2(-a[1, 0], a[1, 1])
    psi = math.atan2(-a[0, 2], a[2, 2])
    return phi, th, psi


def dcm_from_quat(q):
    """DCM A_{B/N} from the body<-inertial quaternion q = [q1, q2, q3, q4]."""
    q1, q2, q3, q4 = q
    m = np.array(
        [
            [1 - 2 * (q2 * q2 + q3 * q3), 2 * (q1 * q2 - q3 * q4), 2 * (q1 * q3 + q2 * q4)],
            [2 * (q1 * q2 + q3 * q4), 1 - 2 * (q1 * q1 + q3 * q3), 2 * (q2 * q3 - q1 * q4)],
            [2 * (q1 * q3 - q2 * q4), 2 * (q2 * q3 + q1 * q4), 1 - 2 * (q1 * q1 + q2 * q2)],
        ]
    )
    return m.T


def quat_from_dcm(a):
    """Body<-inertial quaternion q = [q1, q2, q3, q4] from a DCM."""
    m = a.T
    tr = np.trace(m)
    q4 = math.sqrt(max(1.0 + tr, 0.0)) / 2.0
    if q4 < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0])
    q1 = (m[2, 1] - m[1, 2]) / (4 * q4)
    q2 = (m[0, 2] - m[2, 0]) / (4 * q4)
    q3 = (m[1, 0] - m[0, 1]) / (4 * q4)
    return np.array([q1, q2, q3, q4])


def skew(v):
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])


def pointing_error(a):
    """Angle [rad] between the body x-axis (inertial) and the nominal axis.

    The body x-axis expressed in the inertial frame is the first row of A.
    """
    u = a[0, :]
    return math.acos(max(-1.0, min(1.0, float(u @ NOMINAL))))


# --------------------------------------------------------------------------
# 4. Initial conditions
# --------------------------------------------------------------------------


@dataclass
class Case:
    """One simulated case (a value of C and a sign of w_x(0))."""

    c: float
    sgn: int = 1
    label: str = ""

    # initial attitude (312 angles) and body rates
    w0: np.ndarray = field(default_factory=lambda: np.zeros(3))
    phi0: float = 0.0
    th0: float = 0.0
    psi0: float = 0.0

    def __post_init__(self):
        self.w0 = np.array([self.sgn * self.c, WY0, WZ0], dtype=float)
        h_b = np.array([IX * self.w0[0], IY * self.w0[1], IZ * self.w0[2]])
        self.h_norm = float(np.linalg.norm(h_b))
        h_hat = h_b / self.h_norm

        # Constraint  A(phi0, th0, psi0) e_x = h_hat  (i.e. h_N(0) = |h| e_x)
        # with the canonical choice th0 = 0 this has the closed form below:
        #   A e_x = [cos(psi) cos(phi), -sin(phi), sin(psi) cos(phi)]
        self.phi0 = -math.asin(max(-1.0, min(1.0, h_hat[1])))
        self.psi0 = math.atan2(h_hat[2], h_hat[0])
        self.th0 = 0.0
        if not self.label:
            self.label = f"C={self.c:.4f} ({self.sgn:+d})"

    # -- derived quantities -------------------------------------------------
    def dcm0(self):
        return dcm_312(self.phi0, self.th0, self.psi0)

    def quat0(self):
        return quat_from_dcm(self.dcm0())

    def h_inertial0(self):
        return self.dcm0().T @ np.array(
            [IX * self.w0[0], IY * self.w0[1], IZ * self.w0[2]]
        )

    def energy(self):
        return 0.5 * (
            IX * self.w0[0] ** 2 + IY * self.w0[1] ** 2 + IZ * self.w0[2] ** 2
        )


# --------------------------------------------------------------------------
# 5. Integrators
# --------------------------------------------------------------------------


def poll_times(case: Case, t_final: float, n_poll: int,
               eps: float = SING_EPS) -> np.ndarray:
    """Polling grid: dt_poll = T_fast / n, T_fast = 2*pi/w_max.

    T_fast is the period of the fastest characteristic motion of the state
    (the body whirl, w ~ C): the derivative of the state changes by O(1) over
    that period, so polling n times per period resolves it.

    The grid is additionally refined so that it *resolves the gimbal-lock
    windows*: those are 2*eps wide in theta and |theta'| never exceeds w_max,
    hence dt_poll <= eps/(2 w_max) guarantees several polls inside every
    window (needed to detect them and to re-initialise the 312 angles).
    """
    w_max = float(np.linalg.norm(case.w0))
    t_fast = 2.0 * math.pi / max(w_max, 1e-12)
    dt = t_fast / n_poll
    dt = min(dt, eps / (2.0 * max(w_max, 1e-12)))
    k = int(math.ceil(t_final / dt))
    return np.linspace(0.0, t_final, k + 1)


def run_heyoka_quaternion(case: Case, t_final: float, n_poll: int, tol: float):
    """Polled heyoka integration of the quaternion formulation.

    The state is polled every dt_poll = T_fast/n; `propagate_until` returns
    the state exactly at the polling instants.
    """
    sys = build_quaternion_system()
    ic = list(case.quat0()) + list(case.w0)
    ta = hyk.taylor_adaptive(sys, ic, pars=[IX, IY, IZ], tol=tol)

    times = poll_times(case, t_final, n_poll)
    states = np.empty((len(times), 7))
    for k, t in enumerate(times):
        ta.propagate_until(float(t))
        states[k] = ta.state
    return times, states


def run_scipy_reference(case: Case, t_final: float, n_poll: int):
    """Independent reference: SciPy DOP853 on the DCM formulation (12 states).

    Different integrator (explicit RK8) and different attitude formulation
    (direction cosines instead of quaternion) -> a genuine cross-check of the
    heyoka run.
    """
    from scipy.integrate import solve_ivp

    def rhs(t, y):
        a = y[:9].reshape(3, 3)
        wx, wy, wz = y[9], y[10], y[11]
        da = -skew([wx, wy, wz]) @ a
        dw = np.array(
            [
                (IY - IZ) / IX * wy * wz,
                (IZ - IX) / IY * wx * wz,
                (IX - IY) / IZ * wy * wx,
            ]
        )
        return np.concatenate([da.ravel(), dw])

    a0 = case.dcm0()
    y0 = np.concatenate([a0.ravel(), case.w0])
    times = poll_times(case, t_final, n_poll)
    sol = solve_ivp(
        rhs,
        (0.0, t_final),
        y0,
        method="DOP853",
        rtol=TOL_REF,
        atol=TOL_REF * 1e-2,
        t_eval=times,
        dense_output=False,
    )
    if not sol.success:
        raise RuntimeError(f"scipy reference failed: {sol.message}")
    return sol.t, sol.y.T


def _unwrap_angles(theta_p, omega, psi, dt):
    """Continuous theta from the principal value recovered from the DCM.

    The principal extraction loses the sign of cos(theta) and the 2*pi
    multiples; the continuous branch is restored by continuity of the
    kinematic equation theta' = w_x cos(psi) + w_z sin(psi).
    """
    out = np.empty_like(theta_p)
    th = float(theta_p[0])
    out[0] = th
    for k in range(1, len(theta_p)):
        pred = th + (omega[k, 0] * math.cos(psi[k]) + omega[k, 2] * math.sin(psi[k])) * dt
        best, bestd = None, None
        for s in (1.0, -1.0):
            for j in range(-3, 4):
                cand = s * theta_p[k] + 2.0 * math.pi * j
                d = abs(cand - pred)
                if bestd is None or d < bestd:
                    best, bestd = cand, d
        th = best
        out[k] = th
    return out


@dataclass
class Segments:
    """Result of the singularity-aware integration of the 312 Euler angles."""

    t: np.ndarray
    idx: np.ndarray          # poll indices of the stored samples
    dcm: np.ndarray          # (n, 3, 3) attitude rebuilt from the Euler angles
    omega: np.ndarray        # (n, 3)
    theta: np.ndarray        # (n,) continuous theta
    phi: np.ndarray
    psi: np.ndarray
    windows: list            # list of (t_in, t_out) singular windows
    n_segments: int
    jumps: list = field(default_factory=list)   # (t, dphi, dpsi) at the locks


def run_euler_segments(case: Case, times: np.ndarray, ref_states: np.ndarray,
                       tol: float, eps: float = SING_EPS):
    """Integrate the lab-sheet 312 kinematics, window by window.

    The regular windows (|cos theta| > eps) are integrated with the heyoka
    system of the lab sheet.  Inside a singular window the 312 equations are
    not integrable (gimbal lock of the 312 Tait-Bryan sequence), so the
    attitude is carried by the singularity-free quaternion run and the 312
    angles are re-initialised at the exit of the window from it.
    """
    dcm_ref = np.array([dcm_from_quat(s[:4]) for s in ref_states])
    omega_ref = ref_states[:, 4:7]

    ang_p = np.array([angles_from_dcm(a) for a in dcm_ref])
    psi_p = ang_p[:, 2]
    dt = float(times[1] - times[0])
    theta_c = _unwrap_angles(ang_p[:, 1], omega_ref, psi_p, dt)

    # --- locate the singular windows and the regular blocks ----------------
    inside = np.abs(np.cos(theta_c)) < eps
    windows, blocks = [], []
    k = 0
    while k < len(times):
        if inside[k]:
            j = k
            while j < len(times) and inside[j]:
                j += 1
            windows.append((float(times[k]), float(times[min(j, len(times) - 1)])))
            k = j
        else:
            j = k
            while j < len(times) and not inside[j]:
                j += 1
            blocks.append((k, j - 1))
            k = j
    if not inside[-1] and (not blocks or blocks[-1][1] != len(times) - 1):
        blocks.append((blocks[-1][1] + 1 if blocks else 0, len(times) - 1))

    # --- integrate every regular block with the lab-sheet equations --------
    sys_e = build_euler_system()
    ta = hyk.taylor_adaptive(
        sys_e,
        [float(case.w0[0]), float(case.w0[1]), float(case.w0[2]),
         float(case.phi0), float(case.th0), float(case.psi0)],
        pars=[IX, IY, IZ],
        tol=tol,
    )

    out = {k: [] for k in ("t", "idx", "dcm", "om", "th", "ph", "ps")}
    jumps = []
    prev_ph = prev_ps = None

    for bi, (i0, i1) in enumerate(blocks):
        if i1 < i0:
            continue
        if bi == 0 and i0 == 0:
            ph0, th0, ps0 = case.phi0, case.th0, case.psi0
        else:
            # re-initialise from the singularity-free carrier at the exit of
            # the singular window, matching the 2*pi branches
            ph_e, _, ps_e = angles_from_dcm(dcm_ref[i0])
            th0 = theta_c[i0]
            ref_ph = prev_ph if prev_ph is not None else ph_e
            ref_ps = prev_ps if prev_ps is not None else ps_e
            ph0 = min((ph_e + 2 * math.pi * k for k in range(-3, 4)),
                      key=lambda v: abs(v - ref_ph))
            ps0 = min((ps_e + 2 * math.pi * k for k in range(-3, 4)),
                      key=lambda v: abs(v - ref_ps))
            if prev_ph is not None:
                jumps.append((float(times[i0]), ph0 - prev_ph, ps0 - prev_ps))

        ta.state[:] = [float(omega_ref[i0][0]), float(omega_ref[i0][1]),
                       float(omega_ref[i0][2]), float(ph0), float(th0), float(ps0)]
        ta.time = float(times[i0])

        for i in range(i0, i1 + 1):
            ta.propagate_until(float(times[i]))
            st = ta.state
            out["t"].append(float(times[i]))
            out["idx"].append(i)
            out["dcm"].append(dcm_312(st[3], st[4], st[5]))
            out["om"].append([st[0], st[1], st[2]])
            out["th"].append(st[4])
            out["ph"].append(st[3])
            out["ps"].append(st[5])
        prev_ph = out["ph"][-1]
        prev_ps = out["ps"][-1]

    return Segments(
        t=np.array(out["t"]),
        idx=np.array(out["idx"], dtype=int),
        dcm=np.array(out["dcm"]),
        omega=np.array(out["om"]),
        theta=np.array(out["th"]),
        phi=np.array(out["ph"]),
        psi=np.array(out["ps"]),
        windows=windows,
        n_segments=len(blocks),
        jumps=jumps,
    )


# --------------------------------------------------------------------------
# 6. Validation against the independent reference
# --------------------------------------------------------------------------


def compare(a: np.ndarray, b: np.ndarray):
    """Max abs difference, RMS difference and the index of the worst sample."""
    a = np.atleast_2d(np.asarray(a, dtype=float))
    b = np.atleast_2d(np.asarray(b, dtype=float))
    d = np.abs(a - b)
    per_sample = d.max(axis=1)
    k = int(np.argmax(per_sample))
    return float(per_sample[k]), float(np.sqrt(np.mean(d ** 2))), k


def validate_case(case: Case, times, hey, ref, seg):
    """Confront the heyoka results with the independent reference."""
    rep = {}

    dcm_h = np.array([dcm_from_quat(s[:4]) for s in hey])
    dcm_r = ref[:, :9].reshape(-1, 3, 3)

    # --- body rates --------------------------------------------------------
    m, r, k = compare(hey[:, 4:7], ref[:, 9:12])
    rep["w_max"] = m
    rep["w_rms"] = r
    rep["w_at"] = times[k]

    # --- attitude (DCM elements) ------------------------------------------
    m, r, k = compare(dcm_h.reshape(-1, 9), dcm_r.reshape(-1, 9))
    rep["dcm_max"] = m
    rep["dcm_rms"] = r

    # --- pointing error ----------------------------------------------------
    pe_h = np.array([pointing_error(a) for a in dcm_h])
    pe_r = np.array([pointing_error(a) for a in dcm_r])
    m, r, k = compare(pe_h, pe_r)
    rep["pe_max"] = m
    rep["pe_rms"] = r
    rep["pe_at"] = times[k]
    rep["pe_mean_h"] = float(np.mean(pe_h))
    rep["pe_max_h"] = float(np.max(pe_h))
    rep["pe_min_h"] = float(np.min(pe_h))

    # --- invariants of the torque-free motion ------------------------------
    h_norm = np.array(
        [np.linalg.norm(dcm_h[i].T @ np.array([IX * hey[i, 4], IY * hey[i, 5], IZ * hey[i, 6]]))
         for i in range(len(hey))]
    )
    rep["h_drift"] = float(np.max(np.abs(h_norm - h_norm[0])))
    energy = np.array(
        [0.5 * (IX * hey[i, 4] ** 2 + IY * hey[i, 5] ** 2 + IZ * hey[i, 6] ** 2)
         for i in range(len(hey))]
    )
    rep["energy_drift"] = float(np.max(np.abs(energy - energy[0])))
    # the angular momentum must stay on the nominal inertial direction
    h_vec = np.array(
        [dcm_h[i].T @ np.array([IX * hey[i, 4], IY * hey[i, 5], IZ * hey[i, 6]])
         for i in range(len(hey))]
    )
    rep["h_align"] = float(np.max(np.abs(h_vec - h_vec[0])))
    rep["h_nominal_err"] = float(
        np.max(np.abs(h_vec - np.array([case.h_norm, 0.0, 0.0])))
    )
    # the quaternion must stay normalised (the Omega matrix is skew-symmetric)
    rep["q_norm_drift"] = float(
        np.max(np.abs(np.linalg.norm(hey[:, :4], axis=1) - 1.0))
    )
    # cone angle: the misalignment between the body x-axis and the momentum axis
    cone = []
    for i in range(len(hey)):
        u = dcm_h[i][0, :]
        hn = h_vec[i] / np.linalg.norm(h_vec[i])
        cone.append(math.acos(max(-1.0, min(1.0, float(u @ hn)))))
    rep["cone_mean"] = float(np.mean(cone))
    rep["cone_spread"] = float(np.max(cone) - np.min(cone))
    # pointing error of the momentum axis w.r.t. the nominal direction
    rep["pe_h_axis"] = float(
        max(
            math.acos(max(-1.0, min(1.0, float(h_vec[i] @ NOMINAL / case.h_norm))))
            for i in range(len(hey))
        )
    )

    # --- 312 Euler-angle windows against the reference ---------------------
    if seg is not None and len(seg.t) > 1:
        k = seg.idx
        m_dcm, r_dcm, _ = compare(seg.dcm.ravel(), dcm_r[k].ravel())
        rep["euler_dcm_max"] = m_dcm
        rep["euler_dcm_rms"] = r_dcm
        m_w, r_w, _ = compare(seg.omega.ravel(), ref[k, 9:12].ravel())
        rep["euler_w_max"] = m_w
        rep["euler_w_rms"] = r_w
        # the gimbal-lock jumps of the 312 angles
        if seg.jumps:
            rep["lock_jump_phi"] = float(max(abs(j[1]) for j in seg.jumps))
            rep["lock_jump_psi"] = float(max(abs(j[2]) for j in seg.jumps))
        rep["n_windows"] = len(seg.windows)
        rep["n_segments"] = seg.n_segments
    return rep


# --------------------------------------------------------------------------
# 7. Nutation frequency (measured from the pointing error)
# --------------------------------------------------------------------------


def measure_nutation(times, omega):
    """Nutation frequency [rad/s] measured from the transverse rates.

    The transverse motion (w_y, w_z) oscillates at the nutation frequency
    nu; the counting of the up-crossings of the detrended w_y is used (no
    FFT resolution issue).
    """
    s = omega[:, 1] - np.mean(omega[:, 1])
    sign = np.sign(s)
    idx = np.where(np.diff(sign) > 0)[0]
    if len(idx) < 2:
        return float("nan")
    per = (times[idx[-1]] - times[idx[0]]) / (len(idx) - 1)
    return 2.0 * math.pi / per


def measure_dominant(times, sig):
    """Dominant frequency [rad/s] of a signal (Hann-windowed FFT)."""
    x = np.asarray(sig, dtype=float)
    if len(x) < 8:
        return float("nan")
    x = x - x.mean()
    w = np.hanning(len(x))
    spec = np.abs(np.fft.rfft(x * w))
    if spec.size < 3 or spec[1:].max() <= 0:
        return float("nan")
    k = int(np.argmax(spec[1:])) + 1
    f = np.fft.rfftfreq(len(x), times[1] - times[0])
    return 2.0 * math.pi * f[k]


def nutation_theory(case: Case):
    """Flat-spin nutation frequency of the transverse (w_y, w_z) motion.

    With w_x ~ const,  w_y'' + nu^2 w_y = 0  and
    nu = w_x sqrt((I_x - I_y)(I_x - I_z) / (I_y I_z)).
    The pointing error then oscillates at twice that frequency.
    """
    return abs(case.w0[0]) * math.sqrt(
        (IX - IY) * (IX - IZ) / (IY * IZ)
    )


# --------------------------------------------------------------------------
# 8. Self checks of the conventions
# --------------------------------------------------------------------------


def check_convention():
    """Verify  dA/dt = -[w x] A  for the lab-sheet kinematic equations."""
    rng = np.random.default_rng(0)
    worst = 0.0
    for _ in range(20):
        phi, th, psi = rng.uniform(-0.7, 0.7, 3)
        w = rng.uniform(-2.0, 2.0, 3)
        p = w[2] * math.cos(psi) - w[0] * math.sin(psi)
        rates = np.array(
            [
                p / math.cos(th),
                w[0] * math.cos(psi) + w[2] * math.sin(psi),
                w[1] - p * math.tan(th),
            ]
        )
        a = dcm_312(phi, th, psi)
        h = 1e-6
        da = np.zeros((3, 3))
        for i in range(3):
            x = np.array([phi, th, psi])
            xp, xm = x.copy(), x.copy()
            xp[i] += h
            xm[i] -= h
            da += ((dcm_312(*xp) - dcm_312(*xm)) / (2 * h)) * rates[i]
        worst = max(worst, float(np.max(np.abs(-skew(w) @ a - da))))
    return worst


# --------------------------------------------------------------------------
# 9. Reporting, plots, files
# --------------------------------------------------------------------------


def fmt(x, n=3):
    return f"{x:.{n}e}"


def write_csv(path, header, rows):
    with open(path, "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(header)
        wr.writerows(rows)


def make_plots(cases_data, sweep_rows):
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("  (matplotlib not available: figures skipped)")
        return

    for cd in cases_data:
        t = cd["times"]
        pe = cd["pe"]
        om = cd["omega"]
        th = cd["theta"]
        err = cd["err"]

        fig, ax = plt.subplots(4, 1, figsize=(9, 10), sharex=True)
        ax[0].plot(t, om[:, 0], label=r"$\omega_x$")
        ax[0].plot(t, om[:, 1], label=r"$\omega_y$")
        ax[0].plot(t, om[:, 2], label=r"$\omega_z$")
        ax[0].set_ylabel(r"$\omega$ [rad/s]")
        ax[0].legend(ncol=3)
        ax[0].grid(True, alpha=0.3)

        ax[1].plot(t, np.degrees(pe))
        ax[1].set_ylabel("pointing error [deg]")
        ax[1].grid(True, alpha=0.3)

        ax[2].plot(t, th)
        ax[2].set_ylabel(r"$\theta$ [rad] (312)")
        ax[2].grid(True, alpha=0.3)
        for w_in, w_out in cd["windows"]:
            ax[2].axvspan(w_in, w_out, color="r", alpha=0.15)

        ax[3].semilogy(t, np.maximum(err, 1e-18))
        ax[3].axhline(TOL_CHECK, color="r", ls="--", label=f"tolerance {TOL_CHECK:g}")
        ax[3].set_ylabel("|heyoka - reference|")
        ax[3].set_xlabel("time [s]")
        ax[3].grid(True, alpha=0.3)
        ax[3].legend()

        fig.suptitle(f"Lab 5 - {cd['label']}")
        fig.tight_layout()
        fig.savefig(os.path.join(OUT_DIR, f"lab5_{cd['tag']}.png"), dpi=130)
        plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    cs = [r["C"] for r in sweep_rows]
    ax[0].semilogx(cs, [r["pe_max_deg"] for r in sweep_rows], "o-")
    ax[0].set_xlabel("C [rad/s]")
    ax[0].set_ylabel("max pointing error [deg]")
    ax[0].grid(True, alpha=0.3)
    ax[1].semilogx(cs, [r["nu_meas"] for r in sweep_rows], "o-", label="measured")
    ax[1].semilogx(cs, [r["nu_theory"] for r in sweep_rows], "s--", label="theory")
    ax[1].set_xlabel("C [rad/s]")
    ax[1].set_ylabel("nutation frequency [rad/s]")
    ax[1].grid(True, alpha=0.3)
    ax[1].legend()
    fig.suptitle("Lab 5 - parametric sweep over C")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "lab5_sweep.png"), dpi=130)
    plt.close(fig)


# --------------------------------------------------------------------------
# 10. Main
# --------------------------------------------------------------------------


def run_case(case: Case, t_final: float, n_poll: int, tol: float, do_segments=True):
    times, hey = run_heyoka_quaternion(case, t_final, n_poll, tol)
    t_ref, ref = run_scipy_reference(case, t_final, n_poll)
    seg = None
    if do_segments:
        seg = run_euler_segments(case, times, hey, tol)
    return times, hey, t_ref, ref, seg


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--quick", action="store_true", help="short run, no figures")
    ap.add_argument("--poll-factor", type=int, default=POLL_FACTOR,
                    help="n: number of polls per fastest period (default 20)")
    ap.add_argument("--t-final", type=float, default=T_FINAL)
    ap.add_argument("--tol", type=float, default=TOL_HEYOKA)
    ap.add_argument("--no-segments", action="store_true",
                    help="skip the window-wise integration of the 312 equations")
    args = ap.parse_args(argv)

    os.makedirs(OUT_DIR, exist_ok=True)
    n_poll = args.poll_factor
    t_final = args.t_final
    tol = args.tol

    print("=" * 78)
    print("LAB 5 - torque-free rigid body: 312 kinematics, singularities, pointing error")
    print("=" * 78)

    conv = check_convention()
    print(f"\n[convention] max |dA/dt + [w x] A| over 20 random states : {fmt(conv)}")
    if conv > 1e-8:
        raise SystemExit("convention check failed")
    print("             DCM A_{B/N} = R2(-psi) R1(-theta) R3(-phi) is consistent with")
    print("             the kinematic equations of the lab sheet (sequence 312).")

    # ---------------------------------------------------------------- case 1
    case = Case(c=2.0 * math.pi, sgn=1)
    print("\n" + "-" * 78)
    print(f"CASE 1: {case.label}   (I_x={IX}, I_y={IY}, I_z={IZ} kg m^2)")
    print("-" * 78)
    print(f"  initial body rates      : w = {np.round(case.w0, 6)} rad/s")
    print(f"  initial 312 angles      : phi0={case.phi0:+.6f}  theta0={case.th0:+.6f}  "
          f"psi0={case.psi0:+.6f} rad")
    h0 = case.h_inertial0()
    print(f"  h(0) in inertial frame  : {np.round(h0, 12)}  (|h| = {case.h_norm:.9f})")
    print(f"  |h(0) - |h| e_x|       : {fmt(np.max(np.abs(h0 - np.array([case.h_norm, 0, 0]))))}"
          f"   <- nominal alignment")
    print(f"  initial kinetic energy  : {case.energy():.9f} J")

    t0 = time.time()
    times, hey, t_ref, ref, seg = run_case(case, t_final, n_poll, tol,
                                           do_segments=not args.no_segments)
    print(f"\n  integration wall time   : {time.time() - t0:.2f} s")
    w_max = float(np.linalg.norm(case.w0))
    t_fast = 2.0 * math.pi / w_max
    dt_eff = float(times[1] - times[0])
    print(f"  polling grid            : T_fast = 2*pi/w_max = {t_fast:.4f} s, "
          f"n = {n_poll}  ->  dt_poll = {dt_eff:.5f} s, "
          f"{len(times)} polls over {t_final:g} s")
    print(f"                           (1/n of the fastest period = {t_fast / n_poll:.5f} s, "
          f"refined to {dt_eff:.5f} s so that the gimbal-lock windows "
          f"(2*eps wide in theta) are resolved)")

    rep = validate_case(case, times, hey, ref, seg)

    dcm_h = np.array([dcm_from_quat(s[:4]) for s in hey])
    pe = np.array([pointing_error(a) for a in dcm_h])
    err = np.maximum(
        np.max(np.abs(hey[:, 4:7] - ref[:, 9:12]), axis=1),
        np.max(np.abs(dcm_h.ravel() - ref[:, :9].ravel()).reshape(-1, 9), axis=1),
    )

    print("\n  VALIDATION  (heyoka vs independent SciPy/DOP853 reference)")
    print(f"    max |w_heyoka - w_ref|            : {fmt(rep['w_max'])}"
          f"   (rms {fmt(rep['w_rms'])})  at t = {rep['w_at']:.3f} s")
    print(f"    max |A_heyoka - A_ref|            : {fmt(rep['dcm_max'])}"
          f"   (rms {fmt(rep['dcm_rms'])})")
    print(f"    max |pointing error difference|   : {fmt(rep['pe_max'])}"
          f"   (rms {fmt(rep['pe_rms'])})  at t = {rep['pe_at']:.3f} s")
    print(f"    |h| drift (angular momentum)      : {fmt(rep['h_drift'])}")
    print(f"    kinetic energy drift              : {fmt(rep['energy_drift'])}")
    print(f"    max |h(t) - h(0)| (inertial)       : {fmt(rep['h_align'])}")
    print(f"    max |h(t) - |h| e_x| (nominal)    : {fmt(rep['h_nominal_err'])}")
    print(f"    |q| drift (quaternion norm)         : {fmt(rep['q_norm_drift'])}")
    if seg is not None:
        print(f"    312 windows integrated             : {rep['n_segments']} segments, "
              f"{rep['n_windows']} singular windows")
        print(f"    max |A_312 - A_ref| on the windows: {fmt(rep['euler_dcm_max'])}"
              f"   (rms {fmt(rep['euler_dcm_rms'])})")
        print(f"    max |w_312 - w_ref| on the windows: {fmt(rep['euler_w_max'])}"
              f"   (rms {fmt(rep['euler_w_rms'])})")

    ok = max(rep["w_max"], rep["dcm_max"], rep["pe_max"]) < TOL_CHECK
    if seg is not None:
        ok = ok and max(rep["euler_dcm_max"], rep["euler_w_max"]) < TOL_CHECK
    print(f"\n  => estimated tolerance {TOL_CHECK:g} : "
          f"{'SATISFIED' if ok else 'NOT SATISFIED'}")

    print("\n  POINTING ERROR (body x-axis vs the nominal [1,0,0] in the inertial frame)")
    print(f"    mean {math.degrees(rep['pe_mean_h']):.6f} deg   "
          f"min {math.degrees(rep['pe_min_h']):.6f} deg   "
          f"max {math.degrees(rep['pe_max_h']):.6f} deg")
    nu_m = measure_nutation(times, hey[:, 4:7])
    nu_t = nutation_theory(case)
    pe_f = measure_dominant(times, pe)
    print(f"    nutation frequency (transverse rates) measured {nu_m:.6f} rad/s")
    print(f"    flat-spin theory                     {nu_t:.6f} rad/s "
          f"(relative error {abs(nu_m - nu_t) / nu_t * 100:.3f} %)")
    print(f"    pointing-error dominant frequency    {pe_f:.6f} rad/s "
          f"(= 2 nu = {2 * nu_t:.6f} rad/s)")
    print(f"    pointing error of the momentum axis  : "
          f"{math.degrees(rep['pe_h_axis']):.3e} deg  (h is on the nominal axis by design)")
    print(f"    cone angle (body x-axis vs momentum) : "
          f"{math.degrees(rep['cone_mean']):.6f} deg "
          f"(spread over the run {math.degrees(rep['cone_spread']):.3e} deg)")

    # polling diagnostics: how much the state moves between two polls
    dw = np.max(np.abs(np.diff(hey[:, 4:7], axis=0)), axis=1)
    amp = float(np.max(np.abs(hey[:, 4:7] - np.mean(hey[:, 4:7], axis=0))))
    n_nut = (2.0 * math.pi / nutation_theory(case)) / (t_fast / n_poll)
    print(f"    polls per nutation period           : {n_nut:.1f}")
    print(f"    max |w(t_(k+1)) - w(t_k)| between polls: {dw.max():.3e} rad/s "
          f"({dw.max() / amp * 100:.1f} % of the transverse amplitude)")
    print(f"    -> polling at 1/{n_poll} of the fastest period resolves the change of the")
    print(f"       derivative; the residual error is set by the integrator tolerance, not")
    print(f"       by the sampling (see the validation above).")

    rows = []
    for k, t in enumerate(times):
        rows.append(
            [
                f"{t:.6f}", f"{hey[k, 4]:.12e}", f"{hey[k, 5]:.12e}", f"{hey[k, 6]:.12e}",
                f"{pe[k]:.12e}",
                f"{ref[k, 9]:.12e}", f"{ref[k, 10]:.12e}", f"{ref[k, 11]:.12e}",
                f"{np.max(np.abs(dcm_h[k].ravel() - ref[k, :9].ravel())):.3e}",
            ]
        )
    write_csv(
        os.path.join(OUT_DIR, "lab5_case_C2pi.csv"),
        ["t", "wx", "wy", "wz", "pointing_err_rad",
         "wx_ref", "wy_ref", "wz_ref", "dcm_max_err"],
        rows,
    )

    # ------------------------------------------------------- case 1b: -C
    case_m = Case(c=2.0 * math.pi, sgn=-1)
    print("\n" + "-" * 78)
    print(f"CASE 1b: {case_m.label}  (the other sign of the initial spin)")
    print("-" * 78)
    h0m = case_m.h_inertial0()
    print(f"  initial body rates      : w = {np.round(case_m.w0, 6)} rad/s")
    print(f"  initial 312 angles      : phi0={case_m.phi0:+.6f}  theta0={case_m.th0:+.6f}  "
          f"psi0={case_m.psi0:+.6f} rad")
    print(f"  |h(0) - |h| e_x|       : "
          f"{fmt(np.max(np.abs(h0m - np.array([case_m.h_norm, 0, 0]))))}")
    tm, hm, _, rm, sm = run_case(case_m, t_final, n_poll, tol,
                                 do_segments=not args.no_segments)
    rpm = validate_case(case_m, tm, hm, rm, sm)
    dcm_m = np.array([dcm_from_quat(s[:4]) for s in hm])
    pe_m = np.array([pointing_error(a) for a in dcm_m])
    print(f"  pointing error          : mean {math.degrees(pe_m.mean()):.6f} deg   "
          f"max {math.degrees(pe_m.max()):.6f} deg")
    print(f"  cone angle (body x vs h): {math.degrees(rpm['cone_mean']):.6f} deg  "
          f"(the body x-axis is anti-parallel to the nominal axis because "
          f"w_x(0) < 0 while h(0) = |h| e_x)")
    print(f"  max |w_heyoka - w_ref|  : {fmt(rpm['w_max'])}")
    print(f"  max |A_312 - A_ref|     : "
          f"{fmt(rpm.get('euler_dcm_max', float('nan')))} "
          f"({rpm.get('n_windows', 0)} singular windows)")
    ok_m = max(rpm["w_max"], rpm["dcm_max"], rpm["pe_max"]) < TOL_CHECK

    # ---------------------------------------------------------------- sweep
    print("\n" + "-" * 78)
    print("CASE 2: parametric sweep over C in [0.2, 2*pi]")
    print("-" * 78)
    print("      C [rad/s] |  T_fin  | |h|       | pt.err mean/max [deg] | "
          "nu meas/theory [rad/s] | pt.err freq | sing. windows | max err vs ref")
    sweep_rows = []
    cases_data = []
    for c in C_GRID:
        cs = Case(c=c, sgn=1)
        # horizon long enough to see a few nutation periods (capped)
        nu_t = nutation_theory(cs)
        t_case = min(max(3.0 * 2.0 * math.pi / max(nu_t, 1e-9), 8.0), 40.0)
        tt, hh, _, rr, sg = run_case(cs, t_case, n_poll, tol,
                                     do_segments=not args.no_segments)
        rp = validate_case(cs, tt, hh, rr, sg)
        dcm_c = np.array([dcm_from_quat(s[:4]) for s in hh])
        pe_c = np.array([pointing_error(a) for a in dcm_c])
        nu_m = measure_nutation(tt, hh[:, 4:7])
        pe_f = measure_dominant(tt, pe_c)
        e = max(rp["w_max"], rp["dcm_max"], rp["pe_max"])
        if sg is not None:
            e = max(e, rp["euler_dcm_max"], rp["euler_w_max"])
        nu_s = "n/a" if math.isnan(nu_m) else f"{nu_m:8.5f}"
        pe_s = "n/a" if math.isnan(pe_f) else f"{pe_f:8.5f}"
        print(f"   {c:11.4f} | {t_case:7.1f} | {cs.h_norm:9.6f} | "
              f"{math.degrees(pe_c.mean()):7.4f} / {math.degrees(pe_c.max()):7.4f} | "
              f"{nu_s} / {nu_t:8.5f} | {pe_s} | "
              f"{len(sg.windows) if sg is not None else 0:6d}       | {fmt(e)}")
        sweep_rows.append(
            {
                "C": c,
                "t_final": t_case,
                "h": cs.h_norm,
                "pe_mean_deg": math.degrees(pe_c.mean()),
                "pe_max_deg": math.degrees(pe_c.max()),
                "nu_meas": nu_m,
                "nu_theory": nu_t,
                "pe_freq": pe_f,
                "windows": len(sg.windows) if sg is not None else 0,
                "err": e,
            }
        )
        if c == C_GRID[0] or c == C_GRID[-1]:
            cases_data.append(
                {
                    "label": cs.label,
                    "tag": f"C{c:.3f}".replace(".", "p"),
                    "times": tt,
                    "pe": pe_c,
                    "omega": hh[:, 4:7],
                    "theta": np.array([angles_from_dcm(a)[1] for a in dcm_c]),
                    "err": np.max(np.abs(hh[:, 4:7] - rr[:, 9:12]), axis=1),
                    "windows": sg.windows if sg is not None else [],
                }
            )

    worst = max(r["err"] for r in sweep_rows)
    print(f"\n  worst deviation over the whole sweep : {fmt(worst)}")
    print(f"  => estimated tolerance {TOL_CHECK:g} : "
          f"{'SATISFIED' if worst < TOL_CHECK else 'NOT SATISFIED'}")

    write_csv(
        os.path.join(OUT_DIR, "lab5_sweep.csv"),
        ["C", "t_final", "h_norm", "pe_mean_deg", "pe_max_deg", "nu_meas", "nu_theory",
         "pe_dom_freq", "singular_windows", "max_err_vs_reference"],
        [
            [f"{r['C']:.6f}", f"{r['t_final']:.3f}", f"{r['h']:.9f}",
             f"{r['pe_mean_deg']:.6f}", f"{r['pe_max_deg']:.6f}", f"{r['nu_meas']:.6f}",
             f"{r['nu_theory']:.6f}", f"{r['pe_freq']:.6f}",
             r["windows"], f"{r['err']:.3e}"]
            for r in sweep_rows
        ],
    )

    if not args.quick:
        make_plots(cases_data, sweep_rows)
        print(f"\n  figures and csv written to {OUT_DIR}")

    print("\n" + "=" * 78)
    return 0 if (ok and ok_m and worst < TOL_CHECK) else 1


if __name__ == "__main__":
    raise SystemExit(main())
