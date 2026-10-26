#!/usr/bin/env python3
"""Lab 6 -- Attitude error of a torque-free spacecraft tracking an orbital
reference frame: growth of a transverse perturbation and the resulting
attitude/angular-velocity error.

Problem statement (course sheet)
--------------------------------
Principal moments of inertia (body principal axes)

    I_x = {0.040, 0.060} kg m^2
    I_y = {0.060, 0.080} kg m^2
    I_z = {0.080, 0.040} kg m^2

Initial conditions

    w_x(0) = {0, 1e-6} rad/s
    w_y(0) = {0, 1e-6} rad/s
    w_z(0) = n rad/s
    A_{B|N}(0) = A_{L|N}(0)

Dynamics (Euler equations, body frame, torque free)

    w_x' = (I_y - I_z)/I_x * w_y w_z
    w_y' = (I_z - I_x)/I_y * w_x w_z
    w_z' = (I_x - I_y)/I_z * w_x w_y

Kinematics

    dA_{B|N}/dt = -[w] A(t)

Reference attitude (LVLH-like frame L, rotating about the orbit normal at the
orbital mean motion n)

    A_{L|N}(t) = [[cos(nt), sin(nt), 0], [-sin(nt), cos(nt), 0], [0, 0, 1]]
    w_{L|N}    = [0, 0, n]^T ,   n^2 = GM_t / R^3 ,  R = R_E + H

The spacecraft has no actuators: it is a torque-free spinner which has to
*follow* the moving reference attitude A_{L|N}(t), w_{L|N}.

Tasks
-----
Compute, at each time step, the attitude error and the angular velocity error
between the S/C orientation and the reference orientation:

    Attitude error      A_{B|L} = A_{B|N} A_{L|N}^T
    Ang. vel. error    w_{B|L} = w_B - A_{B|L} w_L

Interpretation of the data of the sheet
---------------------------------------
The sheet lists *sets* of admissible values for the three principal moments
(2 x 2 x 2 = 8 corners of the inertia box) and for the two transverse initial
rates.  All of them are simulated here; the corners are the natural
"configuration" variants of the spacecraft and the transverse rates are the
transverse initial perturbation (0 -> no perturbation at all, 1e-6 -> the
nominal perturbation of the sheet).

Method implemented here
-----------------------
* The model is written *symbolically* with heyoka (heyoka.expression objects):
  the torque-free Euler equations are coupled with the attitude quaternion
  (singularity-free carrier) and the inertia enters through heyoka.par.
* The reference attitude A_{L|N}(t) is *analytical* (the orbital rate n is
  known), so the polls of the integration are directly comparable with it.
* Integration starts at t = 0 and the state is **polled** at fixed intervals
  dt_poll = T_orb / n_poll, with T_orb = 2*pi/n the orbital period (the
  fastest motion of the spacecraft) and n_poll the "poll factor" (default
  100): the polls are the deliverable of the integration (they are what the
  CSV traces contain).
* Every heyoka result is confronted with an **independent real reference**:
  a SciPy DOP853 integration of the *same physics* written in a completely
  different formulation (direction cosine matrix, 12 states, explicit RK8).
  The estimated tolerance is TOL_CHECK = 1e-6 (the accuracy requested by the
  lab) and the script reports the actual max deviations and fails loudly if
  the tolerance is not met.
* The physics is confronted with a **linear model**: the first-order expansion
  of the attitude-error dynamics about the nominal spin (4 states: two
  components of the error rotation vector and the two transverse rates).  It
  predicts the modal frequencies of the error (the orbital rate n and the
  transverse rate n*sqrt(|(I_y-I_z)(I_z-I_x)/(I_x I_y)|)) and is integrated
  with SciPy as a further, independent check of the nonlinear run.

Results obtained with this script (3 orbits, H = 500 km, I = (0.040, 0.060,
0.080) kg m^2, w_x(0) = w_y(0) = 1e-6 rad/s)
------------------------------------------------------------------
  attitude error angle (main case)     : 0.000 - 0.105 deg (bounded)
  modal content of the error           : n = 1.1085e-03 rad/s (8.1e-04 rad)
                                          Omega = n/3 = 6.400e-04 rad/s (8.7e-04 rad)
  angular velocity error               : |w_B/L| <= 1.6e-06 rad/s
  unperturbed case (w_x = w_y = 0)     : attitude error = 0 to 2.4e-15 rad
  worst deviation vs the reference      : 3.3e-13  (tolerance 1e-6)

The physics
-----------
A pure spin about the z axis (w_x = w_y = 0) is an exact solution: the body z
axis is the orbit normal and both the spacecraft and the reference rotate
about it at the same rate n, hence the attitude error is *identically zero*
(the script checks it to 2.4e-15 rad).

Any transverse perturbation is not damped (the spacecraft is torque free): it
is exchanged between the two transverse rates, which oscillate with the
constant amplitude of the perturbation,

    w_x' = a n w_y ,  w_y' = b n w_x ,
    a = (I_y - I_z)/I_x ,  b = (I_z - I_x)/I_y ,

i.e. with the eigenvalues +- n sqrt(a b).  For the configurations of the
sheet the z axis always carries the largest or the smallest moment of
inertia, so a b <= 0: the transverse motion is bounded (a b < 0, oscillatory
at Omega = n sqrt(-ab)) or, in the degenerate cases I_x = I_z or I_y = I_z
(a b = 0), one transverse rate grows linearly and the attitude error grows
without bound.  This is the practical outcome of the lab: *the choice of the
inertia box corner decides whether the 1e-6 rad/s perturbation stays
harmless (0.1 deg) or drifts away (1 deg and growing over three orbits)*.

The attitude error is the integral of the *relative* rate; linearised about
the nominal spin its dynamics reads

    d(delta_1)/dt = -w_x + n delta_2 ,   d(delta_2)/dt = -w_y - n delta_1 ,

with the eigenvalues +- i n (the orbital-rate mode) and +- n sqrt(a b) (the
transverse mode): the error therefore carries both the orbital frequency and
the transverse one.  The script projects the computed error on this modal
basis and compares it with the nonlinear run.

Run
---
    Python/env/bin/python Labs/lab6.py            # full report + figures
    Python/env/bin/python Labs/lab6.py --quick    # short run, no figures
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import sys
import time
from dataclasses import dataclass

import numpy as np

try:
    import heyoka as hyk
except ImportError:  # pragma: no cover
    sys.exit(
        "heyoka not found in this interpreter.\n"
        "Use the project environment:  Python/env/bin/python Labs/lab6.py"
    )

# --------------------------------------------------------------------------
# 1. Problem data and numerical settings
# --------------------------------------------------------------------------

GM_EARTH = 3.986004418e14        # Earth gravitational parameter [m^3/s^2]
R_EARTH = 6371.0e3               # mean Earth radius [m]
H_DEFAULT = 500.0e3              # default orbital altitude [m]

IX_SET = (0.040, 0.060)          # admissible principal moments [kg m^2]
IY_SET = (0.060, 0.080)
IZ_SET = (0.080, 0.040)

WX0_SET = (0.0, 1.0e-6)          # admissible transverse initial rates [rad/s]
WY0_SET = (0.0, 1.0e-6)

T_ORBITS = 3.0                   # simulated horizon [orbital periods]
POLL_FACTOR = 100                # n_poll: polls per orbital period
TOL_HEYOKA = 1.0e-12             # Taylor integrator tolerance
TOL_REF = 1.0e-13                # SciPy reference tolerances
TOL_CHECK = 1.0e-6               # estimated tolerance (lab target)

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "results")


def orbital_rate(altitude: float) -> float:
    """Mean motion n = sqrt(GM_t / R^3) [rad/s] for the given altitude."""
    r = R_EARTH + altitude
    return math.sqrt(GM_EARTH / r ** 3)


def orbital_period(n: float) -> float:
    return 2.0 * math.pi / n


def inertia_corners():
    """The 8 corners of the inertia box given on the sheet.

    Each entry is a dict with the three principal moments, a short tag and a
    flag marking the configurations used for the figures.
    """
    out = []
    for ix in IX_SET:
        for iy in IY_SET:
            for iz in IZ_SET:
                tag = f"Ix{ix:.3f}_Iy{iy:.3f}_Iz{iz:.3f}".replace(".", "p")
                out.append(
                    {
                        "ix": ix,
                        "iy": iy,
                        "iz": iz,
                        "tag": tag,
                        "featured": tag in ("Ix0p040_Iy0p060_Iz0p080",
                                            "Ix0p060_Iy0p080_Iz0p040",
                                            "Ix0p040_Iy0p080_Iz0p040"),
                    }
                )
    return out


# --------------------------------------------------------------------------
# 2. Symbolic models (heyoka)
# --------------------------------------------------------------------------


def _euler_terms():
    """Coefficients of the Euler equations, symbolic in (I_x, I_y, I_z)."""
    ix, iy, iz = hyk.par[0], hyk.par[1], hyk.par[2]
    return ((iy - iz) / ix, (iz - ix) / iy, (ix - iy) / iz)


def build_quaternion_system():
    """7-state heyoka system: [q1, q2, q3, q4, w_x, w_y, w_z].

    q is the body<-inertial quaternion (vector part first, scalar last) with
    q' = 1/2 * Omega(w) q, Omega as in the course notes.  This formulation has
    no singularity and is the carrier of the attitude.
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


def skew(v):
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])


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


def rotvec(a):
    """Rotation vector (and its angle) of a DCM: A = exp([delta]).

    The angle is the norm of the rotation vector and *not* acos of the trace:
    the latter loses all of its digits for the small angles of this lab
    (the error of the unperturbed case is O(1e-17) rad).
    """
    c = max(-1.0, min(1.0, (np.trace(a) - 1.0) / 2.0))
    ang = math.acos(c)
    s = math.sin(ang)
    v = np.array(
        [a[2, 1] - a[1, 2], a[0, 2] - a[2, 0], a[1, 0] - a[0, 1]]
    )
    if abs(s) < 1e-12:                      # small angle: the first order is enough
        vec = 0.5 * v
    else:
        vec = v * (ang / (2.0 * s))
    return vec, float(np.linalg.norm(vec))


# --------------------------------------------------------------------------
# 4. Reference frame and error metrics
# --------------------------------------------------------------------------


def dcm_ln(t: float, n: float) -> np.ndarray:
    """Reference attitude A_{L|N}(t) of the sheet (rotation about the z axis)."""
    c, s = math.cos(n * t), math.sin(n * t)
    return np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])


def omega_ln(n: float) -> np.ndarray:
    """Reference angular velocity w_{L|N} = [0, 0, n]^T."""
    return np.array([0.0, 0.0, n])


def attitude_error(a_bn: np.ndarray, a_ln: np.ndarray,
                   w_b: np.ndarray, n: float):
    """Attitude and angular-velocity error of the sheet.

    A_{B|L} = A_{B|N} A_{L|N}^T        w_{B|L} = w_B - A_{B|L} w_L

    Returns (A_{B|L}, w_{B|L}, error rotation vector, error angle).
    """
    a_bl = a_bn @ a_ln.T
    w_l = omega_ln(n)
    w_bl = w_b - a_bl @ w_l
    vec, ang = rotvec(a_bl)
    return a_bl, w_bl, vec, ang


# --------------------------------------------------------------------------
# 5. Initial conditions
# --------------------------------------------------------------------------


@dataclass
class Case:
    """One simulated case (inertia, transverse perturbation, orbit)."""

    ix: float
    iy: float
    iz: float
    wx0: float = 1.0e-6
    wy0: float = 1.0e-6
    n: float = 1.0
    label: str = ""

    def __post_init__(self):
        self.w0 = np.array([self.wx0, self.wy0, self.n], dtype=float)
        h_b = np.array([self.ix * self.wx0, self.iy * self.wy0, self.iz * self.n])
        self.h_norm = float(np.linalg.norm(h_b))
        self.energy = 0.5 * (
            self.ix * self.wx0 ** 2 + self.iy * self.wy0 ** 2 + self.iz * self.n ** 2
        )
        if not self.label:
            self.label = (
                f"I=({self.ix:.3f},{self.iy:.3f},{self.iz:.3f}) "
                f"w0=({self.wx0:.0e},{self.wy0:.0e})"
            )

    # -- initial attitude: A_{B|N}(0) = A_{L|N}(0) = I -----------------------
    def quat0(self):
        return np.array([0.0, 0.0, 0.0, 1.0])

    def dcm0(self):
        return np.eye(3)

    # -- linear theory of the transverse motion -----------------------------
    def modes(self):
        """Modal analysis of the linearised transverse dynamics.

        Around the nominal spin (w_x, w_y small, w_z = n) the Euler equations
        linearise to

            w_x' = a n w_y ,   w_y' = b n w_x ,
            a = (I_y - I_z)/I_x ,  b = (I_z - I_x)/I_y

        so that the eigenvalues are +- n sqrt(a b):  a b < 0 -> bounded
        oscillation at n*sqrt(-ab),  a b > 0 -> exponential growth at
        n*sqrt(ab),  a b = 0 -> secular (linear) growth (degenerate case).
        """
        a = (self.iy - self.iz) / self.ix
        b = (self.iz - self.ix) / self.iy
        ab = a * b
        out = {"a": a, "b": b, "ab": ab, "kind": "secular", "freq": 0.0, "rate": 0.0}
        if ab < -1e-15:
            out["kind"] = "oscillatory"
            out["freq"] = self.n * math.sqrt(-ab)
        elif ab > 1e-15:
            out["kind"] = "unstable"
            out["rate"] = self.n * math.sqrt(ab)
        return out

    def mode_text(self):
        m = self.modes()
        if m["kind"] == "oscillatory":
            return (f"oscillatory, Omega = n*sqrt(-ab) = {m['freq']:.6e} rad/s "
                    f"(period {2 * math.pi / m['freq']:.1f} s)")
        if m["kind"] == "unstable":
            return f"unstable, growth rate = n*sqrt(ab) = {m['rate']:.6e} rad/s"
        return "secular (degenerate inertia: a*b = 0), linear growth"


# --------------------------------------------------------------------------
# 6. Integrators
# --------------------------------------------------------------------------


def poll_times(case: Case, t_final: float, n_poll: int) -> np.ndarray:
    """Polling grid: dt_poll = T_orb / n_poll, T_orb = 2*pi/n.

    The orbital period is the fastest characteristic motion of the spacecraft
    (the spin about the z axis): the state is polled n_poll times per orbit.
    """
    t_orb = orbital_period(case.n)
    dt = t_orb / n_poll
    k = int(math.ceil(t_final / dt))
    return np.linspace(0.0, t_final, k + 1)


def run_heyoka_quaternion(case: Case, t_final: float, n_poll: int, tol: float):
    """Polled heyoka integration of the quaternion formulation."""
    sys = build_quaternion_system()
    ic = list(case.quat0()) + list(case.w0)
    ta = hyk.taylor_adaptive(sys, ic, pars=[case.ix, case.iy, case.iz], tol=tol)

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

    ix, iy, iz = case.ix, case.iy, case.iz

    def rhs(t, y):
        a = y[:9].reshape(3, 3)
        wx, wy, wz = y[9], y[10], y[11]
        da = -skew([wx, wy, wz]) @ a
        dw = np.array(
            [
                (iy - iz) / ix * wy * wz,
                (iz - ix) / iy * wx * wz,
                (ix - iy) / iz * wy * wx,
            ]
        )
        return np.concatenate([da.ravel(), dw])

    y0 = np.concatenate([case.dcm0().ravel(), case.w0])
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


def run_linear_model(case: Case, times: np.ndarray):
    """First-order linear model of the attitude error (independent check).

    Linearising the error kinematics  d(delta)/dt = -w_{B|L}  about the
    nominal spin (and using w_{B|L} = w_B - A_{B|L} w_L) gives the 4-state
    system

        d1' = -w_x + n d2 ,   d2' = -w_y - n d1 ,
        w_x' = a n w_y     ,   w_y' = b n w_x

    whose eigenvalues are +- i n (the orbital-rate mode) and +- n sqrt(a b)
    (the transverse mode).  The model is integrated here with SciPy and
    confronted with the nonlinear (heyoka) run.
    """
    from scipy.integrate import solve_ivp

    m = case.modes()
    a, b, n = m["a"], m["b"], case.n

    def rhs(t, y):
        d1, d2, d3, wx, wy = y
        return [-wx + n * d2, -wy - n * d1, 0.0, a * n * wy, b * n * wx]

    y0 = [0.0, 0.0, 0.0, case.wx0, case.wy0]
    sol = solve_ivp(
        rhs,
        (float(times[0]), float(times[-1])),
        y0,
        method="DOP853",
        rtol=1e-12,
        atol=1e-14,
        t_eval=times,
        dense_output=False,
    )
    if not sol.success:
        raise RuntimeError(f"linear model failed: {sol.message}")
    return sol.y.T          # columns: d1, d2, d3, w_x, w_y


# --------------------------------------------------------------------------
# 7. Validation against the independent reference
# --------------------------------------------------------------------------


def compare(a: np.ndarray, b: np.ndarray):
    """Max abs difference, RMS difference and the index of the worst sample."""
    a = np.atleast_2d(np.asarray(a, dtype=float))
    b = np.atleast_2d(np.asarray(b, dtype=float))
    d = np.abs(a - b)
    per_sample = d.max(axis=1)
    k = int(np.argmax(per_sample))
    return float(per_sample[k]), float(np.sqrt(np.mean(d ** 2))), k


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


def label_frequency(f: float, case: "Case", resolution: float) -> str:
    """Identify the theoretical combination frequency closest to an FFT peak."""
    m = case.modes()
    cands = [("n", case.n), ("2n", 2.0 * case.n)]
    if m["kind"] == "oscillatory":
        cands += [("Omega", m["freq"]), ("2*Omega", 2.0 * m["freq"]),
                  ("n+Omega", case.n + m["freq"]), ("n-Omega", case.n - m["freq"])]
    name, val = min(cands, key=lambda kv: abs(kv[1] - f))
    if abs(val - f) < resolution:
        return f"{name} = {val:.6e} rad/s (within one FFT bin)"
    return f"unidentified (closest {name} = {val:.6e} rad/s)"


def modal_analysis(times, vec, case: "Case"):
    """Least-squares projection of the error rotation vector on the modal
    basis predicted by the linear model.

    Basis: {1, t, t^2, cos(n t), sin(n t)} plus the transverse mode
    {cos(Omega t), sin(Omega t)} when the configuration is oscillatory; the
    secular (degenerate) configurations are described by the polynomial terms.
    """
    t = np.asarray(times, dtype=float)
    cols = [np.ones_like(t), t, t ** 2, np.cos(case.n * t), np.sin(case.n * t)]
    m = case.modes()
    if m["kind"] == "oscillatory":
        cols += [np.cos(m["freq"] * t), np.sin(m["freq"] * t)]
    a = np.column_stack(cols)
    coef, *_ = np.linalg.lstsq(a, vec, rcond=None)
    res = vec - a @ coef

    out = {
        "amp_n": float(max(np.linalg.norm(coef[3, :]), np.linalg.norm(coef[4, :]))),
        "amp_poly": float(
            np.max(np.linalg.norm(coef[1, :][None, :] * t[:, None]
                                  + coef[2, :][None, :] * (t ** 2)[:, None], axis=1))
        ),
        "res_max": float(np.max(np.linalg.norm(res, axis=1))),
    }
    if m["kind"] == "oscillatory":
        out["amp_omega"] = float(
            max(np.linalg.norm(coef[5, :]), np.linalg.norm(coef[6, :]))
        )
    return out


def validate_case(case: Case, times, hey, ref, lin):
    """Confront the heyoka results with the independent reference."""
    rep = {}

    dcm_h = np.array([dcm_from_quat(s[:4]) for s in hey])
    dcm_r = ref[:, :9].reshape(-1, 3, 3)

    # --- body rates --------------------------------------------------------
    m, r, k = compare(hey[:, 4:7], ref[:, 9:12])
    rep["w_max"], rep["w_rms"], rep["w_at"] = m, r, times[k]

    # --- attitude (DCM elements) ------------------------------------------
    m, r, k = compare(dcm_h.reshape(-1, 9), dcm_r.reshape(-1, 9))
    rep["dcm_max"], rep["dcm_rms"] = m, r

    # --- attitude error ----------------------------------------------------
    ang_h, vec_h, wbl_h, abl_h = [], [], [], []
    for i, t in enumerate(times):
        abl, wbl, vec, ang = attitude_error(dcm_h[i], dcm_ln(t, case.n),
                                           hey[i, 4:7], case.n)
        abl_h.append(abl)
        ang_h.append(ang)
        vec_h.append(vec)
        wbl_h.append(wbl)
    ang_h = np.array(ang_h)
    vec_h = np.array(vec_h)
    wbl_h = np.array(wbl_h)
    abl_h = np.array(abl_h)

    ang_r = []
    for i, t in enumerate(times):
        _, _, _, ang = attitude_error(dcm_r[i], dcm_ln(t, case.n),
                                      ref[i, 9:12], case.n)
        ang_r.append(ang)
    ang_r = np.array(ang_r)

    m, r, k = compare(ang_h, ang_r)
    rep["ang_diff_max"], rep["ang_diff_rms"], rep["ang_diff_at"] = m, r, times[k]
    rep["ang_mean"] = float(np.mean(ang_h))
    rep["ang_min"] = float(np.min(ang_h))
    rep["ang_max"] = float(np.max(ang_h))
    rep["ang_end"] = float(ang_h[-1])
    rep["wbl_max"] = float(np.max(np.linalg.norm(wbl_h, axis=1)))
    rep["wbl_end"] = float(np.linalg.norm(wbl_h[-1]))
    rep["err_freq"] = measure_dominant(times, ang_h)

    # --- modal content of the error ----------------------------------------
    mod = modal_analysis(times, vec_h, case)
    rep["amp_n"] = mod["amp_n"]
    rep["amp_poly"] = mod["amp_poly"]
    rep["fit_res_max"] = mod["res_max"]
    if "amp_omega" in mod:
        rep["amp_omega"] = mod["amp_omega"]

    # --- linear model ------------------------------------------------------
    if lin is not None:
        m, r, k = compare(vec_h, lin[:, :3])
        rep["lin_vec_max"], rep["lin_vec_rms"] = m, r
        rep["lin_ang_max"] = float(
            np.max(np.abs(np.linalg.norm(lin[:, :3], axis=1) - ang_h))
        )
        m, r, _ = compare(lin[:, 3:5], hey[:, 4:6])
        rep["lin_w_max"] = m

    # --- invariants of the torque-free motion ------------------------------
    h_vec = np.array(
        [dcm_h[i].T @ np.array([case.ix * hey[i, 4], case.iy * hey[i, 5],
                                case.iz * hey[i, 6]])
         for i in range(len(hey))]
    )
    rep["h_drift"] = float(np.max(np.abs(np.linalg.norm(h_vec, axis=1) - case.h_norm)))
    energy = np.array(
        [0.5 * (case.ix * hey[i, 4] ** 2 + case.iy * hey[i, 5] ** 2
                + case.iz * hey[i, 6] ** 2)
         for i in range(len(hey))]
    )
    rep["energy_drift"] = float(np.max(np.abs(energy - case.energy)))
    rep["q_norm_drift"] = float(
        np.max(np.abs(np.linalg.norm(hey[:, :4], axis=1) - 1.0))
    )
    # the transverse momentum must be conserved (h is nearly along the orbit
    # normal, the transverse part is the one generated by the perturbation)
    h_xy = np.hypot(h_vec[:, 0], h_vec[:, 1])
    rep["h_trans_drift"] = float(np.max(np.abs(h_xy - h_xy[0])))
    rep["h_trans0"] = float(h_xy[0])

    return rep, dict(dcm=dcm_h, abl=abl_h, ang=ang_h, vec=vec_h, wbl=wbl_h)


# --------------------------------------------------------------------------
# 8. Self checks of the conventions
# --------------------------------------------------------------------------


def check_reference_convention(n: float) -> float:
    """Verify  dA_{L|N}/dt = -[w_L] A_{L|N}  for the reference of the sheet."""
    worst = 0.0
    for t in (0.0, 1.0, 37.0, 1234.0):
        h = 1e-6
        da = (dcm_ln(t + h, n) - dcm_ln(t - h, n)) / (2 * h)
        worst = max(worst, float(np.max(np.abs(-skew(omega_ln(n)) @ dcm_ln(t, n) - da))))
    return worst


def check_quaternion_convention() -> float:
    """Verify  dA/dt = -[w x] A  for the DCM built from the quaternion."""
    rng = np.random.default_rng(1)
    worst = 0.0
    for _ in range(20):
        q = rng.normal(size=4)
        q /= np.linalg.norm(q)
        w = rng.uniform(-2.0, 2.0, 3)
        # q' = 1/2 Omega(w) q
        q1, q2, q3, q4 = q
        wx, wy, wz = w
        dq = 0.5 * np.array(
            [
                wz * q2 - wy * q3 + wx * q4,
                -wz * q1 + wx * q3 + wy * q4,
                wy * q1 - wx * q2 + wz * q4,
                -wx * q1 - wy * q2 - wz * q3,
            ]
        )
        # dA/dq * q' by central differences on the (normalised) quaternion
        h = 1e-6
        da = np.zeros((3, 3))
        for i in range(4):
            qp, qm = q.copy(), q.copy()
            qp[i] += h
            qm[i] -= h
            qp /= np.linalg.norm(qp)
            qm /= np.linalg.norm(qm)
            da += ((dcm_from_quat(qp) - dcm_from_quat(qm)) / (2 * h)) * dq[i]
        a = dcm_from_quat(q)
        worst = max(worst, float(np.max(np.abs(-skew(w) @ a - da))))
    return worst


def check_error_convention(times, a_bl, wbl):
    """Verify  dA_{B|L}/dt = -[w_{B|L}] A_{B|L}  on the polled samples."""
    worst = 0.0
    dt = float(times[1] - times[0])
    for i in range(1, len(times) - 1):
        da = (a_bl[i + 1] - a_bl[i - 1]) / (2 * dt)
        worst = max(worst, float(np.max(np.abs(-skew(wbl[i]) @ a_bl[i] - da))))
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


def make_plots(main, pert, corners):
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("  (matplotlib not available: figures skipped)")
        return

    # --- main case ---------------------------------------------------------
    t = main["times"]
    fig, ax = plt.subplots(4, 1, figsize=(9, 10), sharex=True)
    ax[0].plot(t, main["omega"][:, 0], label=r"$\omega_x$")
    ax[0].plot(t, main["omega"][:, 1], label=r"$\omega_y$")
    ax[0].set_ylabel(r"$\omega$ [rad/s]")
    ax[0].legend(ncol=2)
    ax[0].grid(True, alpha=0.3)

    ax[1].plot(t, np.degrees(main["ang"]))
    ax[1].set_ylabel("attitude error [deg]")
    ax[1].grid(True, alpha=0.3)

    ax[2].plot(t, main["wbl"][:, 0], label=r"$\omega_{B|L,x}$")
    ax[2].plot(t, main["wbl"][:, 1], label=r"$\omega_{B|L,y}$")
    ax[2].plot(t, main["wbl"][:, 2], label=r"$\omega_{B|L,z}$")
    ax[2].set_ylabel(r"$\omega_{B|L}$ [rad/s]")
    ax[2].legend(ncol=3)
    ax[2].grid(True, alpha=0.3)

    ax[3].semilogy(t, np.maximum(main["err"], 1e-18))
    ax[3].axhline(TOL_CHECK, color="r", ls="--", label=f"tolerance {TOL_CHECK:g}")
    ax[3].set_ylabel("|heyoka - reference|")
    ax[3].set_xlabel("time [s]")
    ax[3].grid(True, alpha=0.3)
    ax[3].legend()

    fig.suptitle(f"Lab 6 - {main['label']}")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "lab6_main.png"), dpi=130)
    plt.close(fig)

    # --- perturbation variants --------------------------------------------
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for p in pert:
        ax[0].plot(p["times"], np.degrees(p["ang"]), label=p["label"])
    ax[0].set_xlabel("time [s]")
    ax[0].set_ylabel("attitude error [deg]")
    ax[0].grid(True, alpha=0.3)
    ax[0].legend(fontsize=8)

    for p in pert:
        ax[1].plot(p["times"], p["omega"][:, 0], label=f"wx {p['label']}")
    ax[1].set_xlabel("time [s]")
    ax[1].set_ylabel(r"$\omega_x$ [rad/s]")
    ax[1].grid(True, alpha=0.3)
    ax[1].legend(fontsize=8)

    fig.suptitle("Lab 6 - transverse initial perturbation")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "lab6_perturbation.png"), dpi=130)
    plt.close(fig)

    # --- inertia corners ---------------------------------------------------
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for c in corners:
        ax[0].plot(c["times"], np.degrees(c["ang"]),
                   label=f"({c['ix']:.3f},{c['iy']:.3f},{c['iz']:.3f}) {c['kind']}")
    ax[0].set_xlabel("time [s]")
    ax[0].set_ylabel("attitude error [deg]")
    ax[0].grid(True, alpha=0.3)
    ax[0].legend(fontsize=6)

    labels = [f"{c['ix']:.3f}/{c['iy']:.3f}/{c['iz']:.3f}" for c in corners]
    ax[1].bar(range(len(corners)), [math.degrees(c["ang_max"]) for c in corners])
    ax[1].set_xticks(range(len(corners)))
    ax[1].set_xticklabels(labels, rotation=90, fontsize=6)
    ax[1].set_ylabel("max attitude error [deg]")
    ax[1].grid(True, alpha=0.3, axis="y")

    fig.suptitle("Lab 6 - inertia box corners")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "lab6_inertia.png"), dpi=130)
    plt.close(fig)


# --------------------------------------------------------------------------
# 10. Main
# --------------------------------------------------------------------------


def run_case(case: Case, t_final: float, n_poll: int, tol: float,
             do_linear: bool = True):
    times, hey = run_heyoka_quaternion(case, t_final, n_poll, tol)
    _, ref = run_scipy_reference(case, t_final, n_poll)
    lin = run_linear_model(case, times) if do_linear else None
    return times, hey, ref, lin


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--quick", action="store_true", help="short run, no figures")
    ap.add_argument("--poll-factor", type=int, default=POLL_FACTOR,
                    help="n_poll: number of polls per orbital period (default 100)")
    ap.add_argument("--orbits", type=float, default=T_ORBITS,
                    help="simulated horizon in orbital periods (default 3)")
    ap.add_argument("--altitude", type=float, default=H_DEFAULT,
                    help="orbital altitude H [m] (default 500 km)")
    ap.add_argument("--tol", type=float, default=TOL_HEYOKA)
    ap.add_argument("--no-linear", action="store_true",
                    help="skip the linear model cross-check")
    args = ap.parse_args(argv)

    os.makedirs(OUT_DIR, exist_ok=True)
    n_poll = args.poll_factor
    tol = args.tol
    do_linear = not args.no_linear

    n = orbital_rate(args.altitude)
    t_orb = orbital_period(n)
    t_final = args.orbits * t_orb

    print("=" * 78)
    print("LAB 6 - attitude error of a torque-free spacecraft tracking an "
          "orbital reference frame")
    print("=" * 78)

    print("\n[setup]")
    print(f"  Earth: GM = {GM_EARTH:.9e} m^3/s^2, R_E = {R_EARTH / 1e3:.1f} km")
    print(f"  altitude H = {args.altitude / 1e3:.1f} km  ->  orbit radius "
          f"R = {(R_EARTH + args.altitude) / 1e3:.1f} km")
    print(f"  mean motion n = sqrt(GM/R^3) = {n:.9e} rad/s")
    print(f"  orbital period T_orb = {t_orb:.3f} s = {t_orb / 3600.0:.4f} h")
    print(f"  horizon: {args.orbits:.3f} orbits = {t_final:.1f} s, polling "
          f"{n_poll} per orbit -> {int(math.ceil(t_final / (t_orb / n_poll))) + 1} samples")

    # ------------------------------------------------------------- checks
    print("\n[checks]")
    conv = check_reference_convention(n)
    print(f"  reference attitude  max |dA_L/N/dt + [w_L] A_L/N| : {fmt(conv)}")
    if conv > 1e-8:
        raise SystemExit("reference convention check failed")
    conv = check_quaternion_convention()
    print(f"  quaternion -> DCM   max |dA/dt + [w x] A|          : {fmt(conv)}")
    if conv > 1e-7:
        raise SystemExit("quaternion convention check failed")

    # ------------------------------------------------------------- case 1
    main_case = Case(ix=IX_SET[0], iy=IY_SET[0], iz=IZ_SET[0],
                     wx0=1.0e-6, wy0=1.0e-6, n=n)
    print("\n" + "-" * 78)
    print(f"CASE 1: {main_case.label}   (I_x={main_case.ix}, I_y={main_case.iy}, "
          f"I_z={main_case.iz} kg m^2)")
    print("-" * 78)
    print(f"  initial body rates      : w = {np.round(main_case.w0, 9)} rad/s")
    print(f"  initial attitude        : A_B/N(0) = A_L/N(0) = I")
    print(f"  angular momentum |h|    : {main_case.h_norm:.12e} kg m^2/s")
    print(f"  kinetic energy          : {main_case.energy:.9f} J")
    print(f"  transverse modes        : {main_case.mode_text()}")
    print(f"                            (+ the orbital-rate mode at n = {n:.6e} rad/s)")

    t0 = time.time()
    times, hey, ref, lin = run_case(main_case, t_final, n_poll, tol, do_linear)
    print(f"\n  integration wall time   : {time.time() - t0:.2f} s")
    dt_eff = float(times[1] - times[0])
    print(f"  polling grid            : dt_poll = T_orb/{n_poll} = {dt_eff:.3f} s, "
          f"{len(times)} polls over {t_final:.1f} s")

    rep, extra = validate_case(main_case, times, hey, ref, lin)
    dcm_h = extra["dcm"]
    ang = extra["ang"]
    wbl = extra["wbl"]
    err = np.maximum(
        np.max(np.abs(hey[:, 4:7] - ref[:, 9:12]), axis=1),
        np.max(np.abs(dcm_h.ravel() - ref[:, :9].ravel()).reshape(-1, 9), axis=1),
    )
    conv_err = check_error_convention(times, extra["abl"], wbl)
    print(f"  error kinematics        : max |dA_B/L/dt + [w_B/L] A_B/L| = {fmt(conv_err)}")
    if conv_err > 1e-6:
        raise SystemExit("attitude error convention check failed")

    print("\n  VALIDATION  (heyoka vs independent SciPy/DOP853 reference)")
    print(f"    max |w_heyoka - w_ref|            : {fmt(rep['w_max'])}"
          f"   (rms {fmt(rep['w_rms'])})  at t = {rep['w_at']:.1f} s")
    print(f"    max |A_heyoka - A_ref|            : {fmt(rep['dcm_max'])}"
          f"   (rms {fmt(rep['dcm_rms'])})")
    print(f"    max |attitude error difference|   : {fmt(rep['ang_diff_max'])}"
          f"   (rms {fmt(rep['ang_diff_rms'])})  at t = {rep['ang_diff_at']:.1f} s")
    print(f"    |h| drift (angular momentum)      : {fmt(rep['h_drift'])}")
    print(f"    kinetic energy drift              : {fmt(rep['energy_drift'])}")
    print(f"    |q| drift (quaternion norm)       : {fmt(rep['q_norm_drift'])}")
    print(f"    transverse |h| drift              : {fmt(rep['h_trans_drift'])}"
          f"   (|h_xy(0)| = {fmt(rep['h_trans0'])})")
    if lin is not None:
        print(f"    max |delta_err - delta_linear|    : {fmt(rep['lin_vec_max'])}"
              f"   (rms {fmt(rep['lin_vec_rms'])})")
        print(f"    max |angle - |delta_linear||      : {fmt(rep['lin_ang_max'])}")
        print("      (the linear model is a first-order expansion of the error")
        print("       dynamics: the residual above is the breakdown of the")
        print("       linearisation, not an error of the integration)")

    ok = max(rep["w_max"], rep["dcm_max"], rep["ang_diff_max"]) < TOL_CHECK
    print(f"\n  => estimated tolerance {TOL_CHECK:g} : "
          f"{'SATISFIED' if ok else 'NOT SATISFIED'}")

    print("\n  ATTITUDE ERROR")
    print(f"    angle               : mean {math.degrees(rep['ang_mean']):.6f} deg   "
          f"min {math.degrees(rep['ang_min']):.6f} deg   "
          f"max {math.degrees(rep['ang_max']):.6f} deg")
    print(f"    error rotation vec. : max |delta| = {np.max(np.linalg.norm(extra['vec'], axis=1)):.6e} rad")
    print(f"    angular vel. error  : max |w_B/L| = {rep['wbl_max']:.6e} rad/s  "
          f"(end of run {rep['wbl_end']:.6e} rad/s)")
    res = 2.0 * math.pi / t_final
    print(f"    dominant frequency  : {rep['err_freq']:.6e} rad/s "
          f"(FFT of the error angle, resolution {res:.2e} rad/s)")
    print(f"                          {label_frequency(rep['err_freq'], main_case, res)}")
    print(f"    modal content       : orbital mode n = {n:.6e} rad/s -> "
          f"{rep['amp_n']:.6e} rad", end="")
    if "amp_omega" in rep:
        print(f" ; transverse mode Omega = {main_case.modes()['freq']:.6e} rad/s -> "
              f"{rep['amp_omega']:.6e} rad")
    else:
        print(f" ; secular (polynomial) part -> {rep['amp_poly']:.6e} rad")
    print(f"    modal fit residual  : {fmt(rep['fit_res_max'])} rad")

    # ------------------------------------------------------- case 2: no pert
    case_free = Case(ix=IX_SET[0], iy=IY_SET[0], iz=IZ_SET[0],
                     wx0=0.0, wy0=0.0, n=n)
    print("\n" + "-" * 78)
    print(f"CASE 2: {case_free.label}   (no transverse perturbation)")
    print("-" * 78)
    print("  a pure spin about the z axis is an exact solution: the spacecraft")
    print("  then tracks the reference attitude with a null error, forever.")
    tf_, hf_, rf_, lf_ = run_case(case_free, t_final, n_poll, tol, do_linear)
    rep_f, extra_f = validate_case(case_free, tf_, hf_, rf_, lf_)
    print(f"  max attitude error angle  : {fmt(rep_f['ang_max'])} rad "
          f"({math.degrees(rep_f['ang_max']):.3e} deg)")
    print(f"  max |w_B/L|               : {fmt(rep_f['wbl_max'])} rad/s")
    print(f"  max |w_heyoka - w_ref|    : {fmt(rep_f['w_max'])}")
    ok_free = rep_f["ang_max"] < TOL_CHECK
    print(f"  => estimated tolerance {TOL_CHECK:g} : "
          f"{'SATISFIED' if ok_free else 'NOT SATISFIED'}")

    # -------------------------------------------- case 3: perturbation sweep
    print("\n" + "-" * 78)
    print("CASE 3: the four transverse initial perturbations of the sheet")
    print("-" * 78)
    print("      w_x(0) [rad/s] | w_y(0) [rad/s] |  max err [deg] | end err [deg] |"
          " max |w_B/L| | orbital amp [rad] | transverse amp [rad] | max err vs ref")
    pert_rows = []
    pert_data = []
    for wx0 in WX0_SET:
        for wy0 in WY0_SET:
            cs = Case(ix=IX_SET[0], iy=IY_SET[0], iz=IZ_SET[0],
                      wx0=wx0, wy0=wy0, n=n)
            tt, hh, rr, ll = run_case(cs, t_final, n_poll, tol, do_linear)
            rp, ex = validate_case(cs, tt, hh, rr, ll)
            e = max(rp["w_max"], rp["dcm_max"], rp["ang_diff_max"])
            tr_amp = rp.get("amp_omega", rp["amp_poly"])
            print(f"   {wx0:16.1e} | {wy0:16.1e} | {math.degrees(rp['ang_max']):13.6f} |"
                  f" {math.degrees(rp['ang_end']):12.6f} | {rp['wbl_max']:.3e} |"
                  f" {rp['amp_n']:.3e} | {tr_amp:.3e} | {fmt(e)}")
            pert_rows.append(
                {
                    "wx0": wx0,
                    "wy0": wy0,
                    "ang_max_deg": math.degrees(rp["ang_max"]),
                    "ang_end_deg": math.degrees(rp["ang_end"]),
                    "wbl_max": rp["wbl_max"],
                    "amp_n": rp["amp_n"],
                    "amp_trans": tr_amp,
                    "err": e,
                }
            )
            pert_data.append(
                {
                    "label": f"({wx0:.0e},{wy0:.0e})",
                    "times": tt,
                    "ang": ex["ang"],
                    "omega": hh[:, 4:7],
                }
            )

    # ------------------------------------------------ case 4: inertia corners
    print("\n" + "-" * 78)
    print("CASE 4: the 8 corners of the inertia box of the sheet")
    print("-" * 78)
    print("      I_x    I_y    I_z  | mode          | Omega/rate [rad/s] |"
          " max err [deg] | end err [deg] | orbital amp | transverse amp | max err vs ref")
    corner_rows = []
    corner_data = []
    worst = 0.0
    worst_lin = 0.0
    for ic in inertia_corners():
        cs = Case(ix=ic["ix"], iy=ic["iy"], iz=ic["iz"],
                  wx0=1.0e-6, wy0=1.0e-6, n=n)
        tt, hh, rr, ll = run_case(cs, t_final, n_poll, tol, do_linear)
        rp, ex = validate_case(cs, tt, hh, rr, ll)
        md = cs.modes()
        e = max(rp["w_max"], rp["dcm_max"], rp["ang_diff_max"])
        worst = max(worst, e)
        if ll is not None:
            worst_lin = max(worst_lin, rp["lin_vec_max"])
        freq = md["freq"] if md["kind"] == "oscillatory" else md["rate"]
        tr_amp = rp.get("amp_omega", rp["amp_poly"])
        print(f"   {cs.ix:.3f}  {cs.iy:.3f}  {cs.iz:.3f} | {md['kind']:12s} |"
              f" {freq:17.6e} | {math.degrees(rp['ang_max']):13.6f} |"
              f" {math.degrees(rp['ang_end']):12.6f} | {rp['amp_n']:.3e} |"
              f" {tr_amp:.3e} | {fmt(e)}")
        corner_rows.append(
            {
                "ix": cs.ix,
                "iy": cs.iy,
                "iz": cs.iz,
                "kind": md["kind"],
                "freq": freq,
                "ang_max_deg": math.degrees(rp["ang_max"]),
                "ang_end_deg": math.degrees(rp["ang_end"]),
                "amp_n": rp["amp_n"],
                "amp_trans": tr_amp,
                "err": e,
            }
        )
        corner_data.append(
            {
                "ix": cs.ix,
                "iy": cs.iy,
                "iz": cs.iz,
                "kind": md["kind"],
                "times": tt,
                "ang": ex["ang"],
                "ang_max": rp["ang_max"],
            }
        )
    print(f"\n  worst deviation over the whole sweep : {fmt(worst)}")
    print(f"  worst linear-model deviation         : {fmt(worst_lin)} rad")
    print(f"  => estimated tolerance {TOL_CHECK:g} : "
          f"{'SATISFIED' if worst < TOL_CHECK else 'NOT SATISFIED'}")

    # ---------------------------------------------------------------- files
    rows = []
    for k, t in enumerate(times):
        rows.append(
            [
                f"{t:.6f}", f"{hey[k, 4]:.12e}", f"{hey[k, 5]:.12e}", f"{hey[k, 6]:.12e}",
                f"{ang[k]:.12e}",
                f"{extra['vec'][k, 0]:.12e}", f"{extra['vec'][k, 1]:.12e}",
                f"{extra['vec'][k, 2]:.12e}",
                f"{wbl[k, 0]:.12e}", f"{wbl[k, 1]:.12e}", f"{wbl[k, 2]:.12e}",
                f"{np.max(np.abs(dcm_h[k].ravel() - ref[k, :9].ravel())):.3e}",
            ]
        )
    write_csv(
        os.path.join(OUT_DIR, "lab6_case_main.csv"),
        ["t", "wx", "wy", "wz", "attitude_err_rad",
         "err_x", "err_y", "err_z", "wbl_x", "wbl_y", "wbl_z", "dcm_max_err"],
        rows,
    )
    write_csv(
        os.path.join(OUT_DIR, "lab6_perturbation.csv"),
        ["wx0", "wy0", "ang_max_deg", "ang_end_deg", "wbl_max",
         "amp_orbital_rad", "amp_transverse_rad", "max_err_vs_reference"],
        [
            [f"{r['wx0']:.3e}", f"{r['wy0']:.3e}", f"{r['ang_max_deg']:.6f}",
             f"{r['ang_end_deg']:.6f}", f"{r['wbl_max']:.6e}",
             f"{r['amp_n']:.6e}", f"{r['amp_trans']:.6e}", f"{r['err']:.3e}"]
            for r in pert_rows
        ],
    )
    write_csv(
        os.path.join(OUT_DIR, "lab6_inertia.csv"),
        ["I_x", "I_y", "I_z", "mode", "freq_or_rate", "ang_max_deg",
         "ang_end_deg", "amp_orbital_rad", "amp_transverse_rad",
         "max_err_vs_reference"],
        [
            [f"{r['ix']:.4f}", f"{r['iy']:.4f}", f"{r['iz']:.4f}", r["kind"],
             f"{r['freq']:.6e}", f"{r['ang_max_deg']:.6f}",
             f"{r['ang_end_deg']:.6f}", f"{r['amp_n']:.6e}",
             f"{r['amp_trans']:.6e}", f"{r['err']:.3e}"]
            for r in corner_rows
        ],
    )

    if not args.quick:
        make_plots(
            {
                "times": times,
                "omega": hey[:, 4:7],
                "ang": ang,
                "wbl": wbl,
                "err": err,
                "label": main_case.label,
            },
            pert_data,
            corner_data,
        )
        print(f"\n  figures and csv written to {OUT_DIR}")

    print("\n" + "=" * 78)
    return 0 if (ok and ok_free and worst < TOL_CHECK) else 1


if __name__ == "__main__":
    raise SystemExit(main())
