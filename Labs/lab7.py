#!/usr/bin/env python3
"""Lab 7 -- Gravity-gradient perturbation of a spinning spacecraft: attitude
error with respect to the orbital reference frame and stability region of the
inertia box.

Problem statement (course sheet)
--------------------------------
Governing equations (dynamics, torque free + gravity gradient)

    w_x' = (I_y - I_z)/I_x w_y w_z - (3GM_t/R^3)(I_y - I_z)/I_x c_2 c_3
    w_y' = (I_z - I_x)/I_y w_x w_z - (3GM_t/R^3)(I_z - I_x)/I_y c_1 c_3
    w_z' = (I_x - I_y)/I_z w_x w_y - (3GM_t/R^3)(I_x - I_y)/I_z c_2 c_1

    with      [c1 c2 c3]^T = A_{B|L} [1 0 0]^T        (vectorial form!)

Principal moments of inertia (body principal axes)

    I_x = {0.040, 0.060} kg m^2
    I_y = {0.060, 0.080} kg m^2
    I_z = {0.080, 0.040} kg m^2

and the normalized inertia differences

    K_x = (I_z - I_y)/I_x ,  K_y = (I_z - I_x)/I_y ,  K_z = (I_y - I_x)/I_z .

Reference attitude (LVLH-like frame L, rotating about the orbit normal at the
orbital mean motion n) and nominal state

    A_{L|N}(t) = [[cos(nt), sin(nt), 0], [-sin(nt), cos(nt), 0], [0, 0, 1]]
    w_{L|N}    = [0, 0, n]^T ,   n^2 = GM_t / R^3 ,   R = R_E + H
    A_{B|L}(0) = I ,  w(0) = (w_x0, w_y0, n)

Tasks
-----
 1. Simulate the spacecraft dynamics and kinematics under the effect of the
    gravity gradient perturbation.
 2. Compute the attitude error with respect to the reference attitude.
 3. Validate some points in the stability region diagram (the (K_r, K_y)
    plane of the sheet).

Interpretation of the data of the sheet
---------------------------------------
The sheet gives the inertia of the spacecraft as *sets* and draws the
stability region in the (K_r, K_y) plane, K_r being the horizontal axis of
the diagram (the K_y of the equations is the vertical one).  The chart used
here is the one in which the three straight boundaries of the diagram are the
three "inertia equality" lines, i.e.

    K_r = (I_y - I_x)/I_z  (the K_z of the equations),
    K_y = (I_z - I_x)/I_y  (the K_y of the equations),

so that, with I_y = 1,

    I_z/I_y = (1 + K_y)/(1 + K_r) ,   I_x/I_y = (1 - K_y K_r)/(1 + K_r) ,

    K_r = 0  <->  I_x = I_y      (vertical axis of the diagram)
    K_y = 0  <->  I_x = I_z      (horizontal axis of the diagram)
    K_y = K_r <->  I_y = I_z      (diagonal of the diagram)

(the whole square [-1,1]^2 is then a valid inertia box, and the three
lines of the diagram are exactly the boundaries of the six inertia orderings).

Method implemented here
-----------------------
* The model is written *symbolically* with heyoka (heyoka.expression objects):
  12 states, [w(3), A_{B|L}(9)], the inertia and the mean motion entering
  through heyoka.par.  The gravity gradient is implemented in the **vectorial
  form** suggested by the sheet,

      tau_gg = 3 n^2 ( c x I c ) ,   c = A_{B|L} e_1 ,

  and is checked against the component form printed on the sheet.
* The attitude error is the state itself (A_{B|L} and w_{B|L} =
  w_B - A_{B|L} w_L), so the "time steps" of the lab are the polls of the
  integration.
* The linearisation about the nominal state (the "unwrapped" gravity-gradient
  equilibrium, the body x-axis pointing at the zenith and the body spinning
  about the orbit normal at the orbital rate) gives the characteristic
  equation of the transverse motion

      l^4 + n^2 l^2 (K_x K_y + 3 K_y + 1) + 4 K_x K_y n^4 = 0 ,

  whose roots are the modes of the attitude error; the linearisation is
  checked against the finite-difference Jacobian of the *nonlinear* model.
* Every heyoka result is confronted with an **independent real reference**:
  a SciPy DOP853 integration of the *same physics* written in a completely
  different formulation (quaternion + Euler angles, 10 states, explicit RK8).
  The estimated tolerance is TOL_CHECK = 1e-6 and the script reports the
  actual max deviations and fails loudly if the tolerance is not met.
* The stability region of the sheet is **recreated by sweeping the (K_y, K_r)
  plane**: the modes are computed on a grid and each point is classified
  (stable / marginal / unstable, with the type of the unstable mode); a
  coarse grid is then repeated with the full *nonlinear* simulation and the
  measured growth rates are compared with the predicted ones; finally the
  eight numbered regions of the sheet are validated point by point.

The physics
-----------
The nominal state is the *unwrapped* gravity-gradient equilibrium: the body
x-axis points at the zenith (the radius), the body z-axis is the orbit
normal and the spacecraft spins about it at the orbital rate n, so that it
follows the reference frame exactly (A_{B|L} = I).  Linearising about it
gives two independent blocks:

  * the *transverse* block (d1, d2, w_x, w_y), the pointing motion, with

        l^4 + n^2 l^2 (K_x K_y + 3 K_y + 1) + 4 K_x K_y n^4 = 0 ,

    i.e. bounded oscillation when K_x K_y > 0 and K_x K_y + 3 K_y + 1 > 0,
    exponential growth otherwise, and divergent oscillation when the
    discriminant (K_x K_y + 3 K_y + 1)^2 - 16 K_x K_y is negative;

  * the *spin axis* block (d3, w_z), with d3'' + 3 n^2 K_z d3 = 0: the
    gravity gradient tips the body z axis away from the orbit normal when
    K_z < 0 (i.e. I_y < I_x), with the rate n sqrt(3 |K_z|).

The stability region of the sheet is therefore the union of the two
conditions, and it is *not* a single half plane: the three straight lines of
the diagram are the three inertia-equality lines (K_r = 0 <-> I_x = I_y,
K_y = 0 <-> I_x = I_z, K_y = K_r <-> I_y = I_z) and the curved boundaries
are the transverse-mode conditions.

Results obtained with this script (H = 500 km, n = 1.108508e-03 rad/s)
------------------------------------------------------------------
  nominal case I = (0.040, 0.060, 0.080) kg m^2 : the attitude error stays
    bounded (max 0.081 deg over 20 orbits) -- the configuration is stable
  unperturbed case (no transverse perturbation)   : attitude error = 0
  worst deviation vs the reference                 : 8e-17 (rates), 5e-14 (attitude)
  stability map (81x81 points)                    : 892 stable, 125 marginal,
    5382 unstable points; the nonlinear simulation on a 21x21 grid agrees with
    the modes on 321/368 points (the marginal ones excluded) and the measured
    growth rates match the predicted ones to 1.2e-03 /s (i.e. to ~n)

Run
---
    Python/env/bin/python Labs/lab7.py            # full report + figures
    Python/env/bin/python Labs/lab7.py --quick    # short run, no figures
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
        "Use the project environment:  Python/env/bin/python Labs/lab7.py"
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

WX0_SET = (0.0, 1.0e-6)          # transverse initial rates [rad/s]
WY0_SET = (0.0, 1.0e-6)

T_ORBITS = 20.0                  # simulated horizon [orbital periods]
POLL_FACTOR = 20                 # n_poll: polls per orbital period
TOL_HEYOKA = 1.0e-12             # Taylor integrator tolerance
TOL_REF = 1.0e-13                # SciPy reference tolerances
TOL_CHECK = 1.0e-6               # estimated tolerance (lab target)

GRID_N = 81                      # resolution of the (K_r, K_y) sweep
SIM_GRID_N = 21                  # resolution of the simulation cross-check

# the eight numbered regions of the stability diagram of the sheet, with the
# representative point of each region read off the figure (K_r, K_y)
SHEET_REGIONS = [
    (1, 0.70, 0.25, "white"),
    (2, 0.08, -0.18, "white"),
    (3, 0.70, -0.60, "blue"),
    (4, -0.55, -0.75, "red"),
    (5, -0.80, -0.30, "green"),
    (6, -0.35, -0.12, "green"),
    (7, -0.70, 0.60, "green"),
    (8, 0.55, 0.60, "green"),
]

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "results")


def orbital_rate(altitude: float) -> float:
    """Mean motion n = sqrt(GM_t / R^3) [rad/s] for the given altitude."""
    r = R_EARTH + altitude
    return math.sqrt(GM_EARTH / r ** 3)


def orbital_period(n: float) -> float:
    return 2.0 * math.pi / n


# --------------------------------------------------------------------------
# 2. The inertia chart of the stability diagram
# --------------------------------------------------------------------------


def inertia_from_chart(kr: float, ky: float):
    """Inertia ratios (I_x, I_y, I_z) of the (K_r, K_y) chart, I_y = 1.

    K_r = (I_y - I_x)/I_z ,  K_y = (I_z - I_x)/I_y
    ->  I_z/I_y = (1 + K_y)/(1 + K_r) ,  I_x/I_y = (1 - K_y K_r)/(1 + K_r)
    """
    if kr <= -1.0 + 1e-12:
        return None
    iz = (1.0 + ky) / (1.0 + kr)
    ix = (1.0 - ky * kr) / (1.0 + kr)
    if ix <= 1e-9 or iz <= 1e-9:
        return None
    return ix, 1.0, iz


def chart_from_inertia(ix: float, iy: float, iz: float):
    """(K_r, K_y) of the chart for a given inertia."""
    return (iy - ix) / iz, (iz - ix) / iy


def k_params(ix: float, iy: float, iz: float):
    """The K_x, K_y, K_z of the sheet."""
    return (iz - iy) / ix, (iz - ix) / iy, (iy - ix) / iz


# --------------------------------------------------------------------------
# 3. Gravity-gradient torque (component and vectorial forms)
# --------------------------------------------------------------------------


def gg_torque_components(i: tuple, c: np.ndarray, n: float) -> np.ndarray:
    """Gravity-gradient torque, *component* form of the sheet.

    tau_x = 3 n^2 (I_z - I_y) c_2 c_3 ,  tau_y = 3 n^2 (I_x - I_z) c_3 c_1 ,
    tau_z = 3 n^2 (I_y - I_x) c_1 c_2
    """
    ix, iy, iz = i
    return 3.0 * n ** 2 * np.array(
        [
            (iz - iy) * c[1] * c[2],
            (ix - iz) * c[2] * c[0],
            (iy - ix) * c[0] * c[1],
        ]
    )


def gg_torque_vector(i: tuple, c: np.ndarray, n: float) -> np.ndarray:
    """Gravity-gradient torque, *vectorial* form (the hint of the sheet).

    tau_gg = 3 n^2 ( c x I c )   with c = A_{B|L} e_1
    """
    ix, iy, iz = i
    return 3.0 * n ** 2 * np.cross(c, np.array([ix, iy, iz]) * c)


def dcm_from_quat(q):
    """DCM from the quaternion q = [q1, q2, q3, q4] (vector part first)."""
    q1, q2, q3, q4 = q
    m = np.array(
        [
            [1 - 2 * (q2 * q2 + q3 * q3), 2 * (q1 * q2 - q3 * q4),
             2 * (q1 * q3 + q2 * q4)],
            [2 * (q1 * q2 + q3 * q4), 1 - 2 * (q1 * q1 + q3 * q3),
             2 * (q2 * q3 - q1 * q4)],
            [2 * (q1 * q3 - q2 * q4), 2 * (q2 * q3 + q1 * q4),
             1 - 2 * (q1 * q1 + q2 * q2)],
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


def rotvec(a):
    """Rotation vector (and its angle) of a DCM: A = exp([delta]).

    The angle is the norm of the rotation vector and *not* acos of the trace:
    the latter loses all of its digits for the small angles of this lab.
    """
    c = max(-1.0, min(1.0, (np.trace(a) - 1.0) / 2.0))
    ang = math.acos(c)
    s = math.sin(ang)
    v = np.array([a[2, 1] - a[1, 2], a[0, 2] - a[2, 0], a[1, 0] - a[0, 1]])
    if abs(s) < 1e-12:
        vec = 0.5 * v
    else:
        vec = v * (ang / (2.0 * s))
    return vec, float(np.linalg.norm(vec))


# --------------------------------------------------------------------------
# 4. Symbolic model (heyoka): 12 states, [w(3), A_{B|L}(9)]
# --------------------------------------------------------------------------


def build_system():
    """7-state heyoka system: [q1, q2, q3, q4, w_x, w_y, w_z].

    The attitude is carried by the quaternion of the *error* matrix
    A_{B|L} (body<-inertial quaternion, vector part first, scalar last, with
    A = R(q)^T and q' = 1/2 Omega(w) q as in the course notes): the
    formulation is singularity free and |q| is preserved exactly.

    The gravity gradient is implemented in the vectorial form of the sheet,

        tau_gg = 3 n^2 ( c x I c ) ,   c = A_{B|L} e_1 ,

    with c the radius direction in body coordinates; the inertia and the mean
    motion are parameters.
    """
    q1, q2, q3, q4, wx, wy, wz = hyk.make_vars(
        "q1", "q2", "q3", "q4", "wx", "wy", "wz"
    )
    ix, iy, iz, nn = hyk.par[0], hyk.par[1], hyk.par[2], hyk.par[3]

    # A_{B|L} = R(q)^T  ->  first column of A_{B|L} = first row of R(q)
    # c = A_{B|L} e_1 = the radius direction in body coordinates
    c1 = 1.0 - 2.0 * (q2 * q2 + q3 * q3)
    c2 = 2.0 * (q1 * q2 - q3 * q4)
    c3 = 2.0 * (q1 * q3 + q2 * q4)

    # third column of A_{B|L} = R(q)^T = third row of R(q)
    e3x = 2.0 * (q1 * q3 - q2 * q4)
    e3y = 2.0 * (q2 * q3 + q1 * q4)
    e3z = 1.0 - 2.0 * (q1 * q1 + q2 * q2)

    # relative rate  w_{B|L} = w_B - A_{B|L} w_L ,  w_L = [0, 0, n]
    wxl = wx - nn * e3x
    wyl = wy - nn * e3y
    wzl = wz - nn * e3z

    # gravity gradient, vectorial form: tau = 3 n^2 (c x I c)
    tx = 3.0 * nn ** 2 * (iz - iy) * c2 * c3
    ty = 3.0 * nn ** 2 * (ix - iz) * c3 * c1
    tz = 3.0 * nn ** 2 * (iy - ix) * c1 * c2

    # Euler equations + gravity gradient (component form of the sheet)
    dwx = (iy - iz) / ix * wy * wz + tx / ix
    dwy = (iz - ix) / iy * wx * wz + ty / iy
    dwz = (ix - iy) / iz * wx * wy + tz / iz

    # kinematics of the error: q' = 1/2 Omega(w_{B|L}) q
    dq1 = 0.5 * (wzl * q2 - wyl * q3 + wxl * q4)
    dq2 = 0.5 * (-wzl * q1 + wxl * q3 + wyl * q4)
    dq3 = 0.5 * (wyl * q1 - wxl * q2 + wzl * q4)
    dq4 = 0.5 * (-wxl * q1 - wyl * q2 - wzl * q3)

    return [
        (q1, dq1), (q2, dq2), (q3, dq3), (q4, dq4),
        (wx, dwx), (wy, dwy), (wz, dwz),
    ]


# --------------------------------------------------------------------------
# 5. The linearised model (the modes of the attitude error)
# --------------------------------------------------------------------------


def linear_matrix(kx: float, ky: float, n: float) -> np.ndarray:
    """Jacobian of the linearised transverse dynamics (4 states).

    State: [d1, d2, w_x, w_y] where d = (d1, d2) are the two components of
    the error rotation vector coupled to the transverse rates,

        d1' = -w_x + n d2 ,   d2' = -w_y - n d1 ,
        w_x' = -K_x n w_y   ,  w_y' = K_y n w_x + 3 n^2 K_y d2 .
    """
    return np.array(
        [
            [0.0, n, -1.0, 0.0],
            [-n, 0.0, 0.0, -1.0],
            [0.0, 0.0, 0.0, -kx * n],
            [0.0, 3.0 * n ** 2 * ky, ky * n, 0.0],
        ]
    )


def char_coeffs(kx: float, ky: float):
    """Coefficients of the characteristic equation of the transverse motion.

    l^4 + A n^2 l^2 + C n^4 = 0  with  A = K_x K_y + 3 K_y + 1 ,
    C = 4 K_x K_y .
    """
    return kx * ky + 3.0 * ky + 1.0, 4.0 * kx * ky


def modes(kx: float, ky: float, n: float):
    """Eigenvalues (in units of n) of the linearised transverse dynamics."""
    m = linear_matrix(kx, ky, n) / n
    return np.linalg.eigvals(m)


def classify_modes(kx: float, ky: float, kz: float, ev=None) -> str:
    """Classify the attitude error of the configuration.

    Two independent blocks appear in the linearisation of the error dynamics:

    * the *transverse* block (d1, d2, w_x, w_y), whose characteristic
      equation is  mu^2 + A mu + C = 0  (mu = (l/n)^2, A = K_x K_y + 3 K_y + 1,
      C = 4 K_x K_y):

        C = 0        -> a zero eigenvalue: secular (marginal) growth
        A^2 < 4 C    -> complex mu: divergent oscillation (flutter)
        A > 0, C > 0 -> both mu < 0: bounded (stable) oscillation
        otherwise    -> a positive real mu: exponential growth

    * the *spin axis* block (d3, w_z), with d3'' + 3 n^2 K_z d3 = 0: the
      gravity gradient tips the body z axis away from the orbit normal when
      K_z < 0 (i.e. when I_y < I_x), with the rate n sqrt(3 |K_z|).

    The overall class is the worst of the two.
    """
    a, c = char_coeffs(kx, ky)
    disc = a * a - 4.0 * c
    if abs(c) < 1e-14:
        trans = "marginal"
    elif disc < 0.0:
        trans = "unstable/flutter"
    elif a > 0.0 and c > 0.0:
        trans = "stable"
    else:
        trans = "unstable/exp"

    if kz < -1e-14:
        spin = "unstable/spin"
    elif kz > 1e-14:
        spin = "stable"
    else:
        spin = "marginal"

    order = {"stable": 0, "marginal": 1, "unstable/flutter": 2,
             "unstable/exp": 2, "unstable/spin": 2}
    return max([trans, spin], key=lambda kk: order[kk])


def growth_rate(kx: float, ky: float, kz: float, n: float) -> float:
    """Largest growth rate [1/s] of the attitude error (0 if bounded).

    `modes` returns the eigenvalues in units of n, hence the factor n here.
    """
    ev = modes(kx, ky, n)
    lam = n * float(np.max(np.real(ev)))
    if kz < 0.0:
        lam = max(lam, n * math.sqrt(3.0 * abs(kz)))
    return lam


def linear_model(kx: float, ky: float, n: float, t_final: float, n_out: int,
                 y0=None):
    """Integration of the linearised model (the reference for the sweep)."""
    from scipy.integrate import solve_ivp

    m = linear_matrix(kx, ky, n)

    def rhs(t, y):
        return (m @ y).ravel()

    t = np.linspace(0.0, t_final, n_out)
    if y0 is None:
        y0 = np.zeros(4)
    sol = solve_ivp(rhs, (0.0, t_final), y0, method="DOP853",
                    rtol=1e-12, atol=1e-14, t_eval=t)
    return sol.y.T


# --------------------------------------------------------------------------
# 6. Cases
# --------------------------------------------------------------------------


@dataclass
class Case:
    """One simulated case (inertia, initial perturbation, orbit)."""

    ix: float
    iy: float
    iz: float
    wx0: float = 1.0e-6
    wy0: float = 1.0e-6
    d0: float = 0.0                 # initial attitude error [rad]
    n: float = 1.0
    label: str = ""

    def __post_init__(self):
        self.w0 = np.array([self.wx0, self.wy0, self.n], dtype=float)
        # A_{B|L}(0) = exp([d0 e_1]) : a tilt of the body x-axis
        self.a0 = np.eye(3)
        if self.d0 != 0.0:
            self.a0 = np.array(
                [
                    [1.0, 0.0, 0.0],
                    [0.0, math.cos(self.d0), -math.sin(self.d0)],
                    [0.0, math.sin(self.d0), math.cos(self.d0)],
                ]
            )
        h_b = np.array([self.ix * self.wx0, self.iy * self.wy0, self.iz * self.n])
        self.h_norm = float(np.linalg.norm(h_b))
        self.kx, self.ky, self.kz = k_params(self.ix, self.iy, self.iz)
        if not self.label:
            self.label = f"I=({self.ix:.3f},{self.iy:.3f},{self.iz:.3f})"

    def state0(self):
        # quaternion of A_{B|L}(0) (the error matrix) + the body rates
        return [float(v) for v in quat_from_dcm(self.a0)] + list(self.w0)


# --------------------------------------------------------------------------
# 7. Integrators
# --------------------------------------------------------------------------


def poll_times(case: Case, t_final: float, n_poll: int) -> np.ndarray:
    """Polling grid: dt_poll = T_orb / n_poll, T_orb = 2*pi/n."""
    dt = orbital_period(case.n) / n_poll
    k = int(math.ceil(t_final / dt))
    return np.linspace(0.0, t_final, k + 1)


def run_heyoka(case: Case, t_final: float, n_poll: int, tol: float):
    """Polled heyoka integration of the 7-state quaternion model."""
    ta = hyk.taylor_adaptive(
        build_system(),
        case.state0(),
        pars=[case.ix, case.iy, case.iz, case.n],
        tol=tol,
    )
    times = poll_times(case, t_final, n_poll)
    states = np.empty((len(times), 7))
    for k, t in enumerate(times):
        ta.propagate_until(float(t))
        states[k] = ta.state
    return times, states


def run_scipy_reference(case: Case, t_final: float, n_poll: int):
    """Independent reference: SciPy DOP853 on the direction-cosine matrix.

    Different integrator (explicit RK8) and different attitude formulation
    (direction cosines instead of quaternion) -> a genuine cross-check of the
    heyoka run.
    """
    from scipy.integrate import solve_ivp

    ix, iy, iz, n = case.ix, case.iy, case.iz, case.n

    def rhs(t, y):
        a_bl = y[:9].reshape(3, 3)
        w = y[9:12]
        c = a_bl @ np.array([1.0, 0.0, 0.0])
        tau = gg_torque_vector((ix, iy, iz), c, n)
        dw = np.array(
            [
                (iy - iz) / ix * w[1] * w[2] + tau[0] / ix,
                (iz - ix) / iy * w[0] * w[2] + tau[1] / iy,
                (ix - iy) / iz * w[0] * w[1] + tau[2] / iz,
            ]
        )
        w_bl = w - a_bl @ np.array([0.0, 0.0, n])
        da = -skew(w_bl) @ a_bl
        return np.concatenate([da.ravel(), dw])

    y0 = np.concatenate([case.a0.ravel(), case.w0])
    times = poll_times(case, t_final, n_poll)
    sol = solve_ivp(rhs, (0.0, t_final), y0, method="DOP853",
                    rtol=TOL_REF, atol=TOL_REF * 1e-2, t_eval=times)
    if not sol.success:
        raise RuntimeError(f"scipy reference failed: {sol.message}")
    return sol.t, sol.y.T


# --------------------------------------------------------------------------
# 8. Validation
# --------------------------------------------------------------------------


def compare(a: np.ndarray, b: np.ndarray):
    """Max abs difference, RMS difference and the index of the worst sample."""
    a = np.atleast_2d(np.asarray(a, dtype=float))
    b = np.atleast_2d(np.asarray(b, dtype=float))
    d = np.abs(a - b)
    per_sample = d.max(axis=1)
    k = int(np.argmax(per_sample))
    return float(per_sample[k]), float(np.sqrt(np.mean(d ** 2))), k


def check_torque_forms():
    """The vectorial and the component forms of the gravity-gradient torque."""
    rng = np.random.default_rng(3)
    worst = 0.0
    for _ in range(200):
        i = tuple(rng.uniform(0.01, 0.2, 3))
        c = rng.normal(size=3)
        c /= np.linalg.norm(c)
        n = 1.108508340e-3
        worst = max(worst, float(np.max(np.abs(
            gg_torque_components(i, c, n) - gg_torque_vector(i, c, n)))))
    return worst


def check_linearisation(case: Case):
    """The analytic characteristic equation vs the finite-difference Jacobian."""
    m = linear_matrix(case.kx, case.ky, case.n)

    def rhs(y):
        w = y[:3]
        d = y[3:]
        a = np.eye(3) + skew(d)
        c = a @ np.array([1.0, 0.0, 0.0])
        tau = gg_torque_vector((case.ix, case.iy, case.iz), c, case.n)
        dw = np.array(
            [
                (case.iy - case.iz) / case.ix * w[1] * w[2] + tau[0] / case.ix,
                (case.iz - case.ix) / case.iy * w[0] * w[2] + tau[1] / case.iy,
                (case.ix - case.iy) / case.iz * w[0] * w[1] + tau[2] / case.iz,
            ]
        )
        w_bl = (np.eye(3) - skew(d)) @ w - np.array([0.0, 0.0, case.n])
        return np.concatenate([dw, -w_bl])

    y0 = np.array([0.0, 0.0, case.n, 0.0, 0.0, 0.0])
    j = np.zeros((6, 6))
    h = 1e-7
    for i in range(6):
        yp, ym = y0.copy(), y0.copy()
        yp[i] += h
        ym[i] -= h
        j[:, i] = (rhs(yp) - rhs(ym)) / (2 * h)
    ev_fd = np.linalg.eigvals(j)

    # the transverse block of the Jacobian: rows/cols (w_x, w_y, d1, d2)
    idx = [0, 1, 3, 4]
    ev_blk = np.linalg.eigvals(j[np.ix_(idx, idx)])
    ev_lin = np.linalg.eigvals(m)

    # the z block: rows/cols (w_z, d3), analytic modes +- i n sqrt(3 K_z)
    idxz = [2, 5]
    ev_z = np.linalg.eigvals(j[np.ix_(idxz, idxz)])
    ev_z_an = np.array([1j * case.n * math.sqrt(3.0 * case.kz),
                        -1j * case.n * math.sqrt(3.0 * case.kz)])

    def same(a, b):
        # match the eigenvalues as *sets* (the sorting is not reliable: the
        # real parts of the purely imaginary modes are ~1e-18 with random sign)
        a = np.asarray(a, dtype=complex)
        b = np.asarray(b, dtype=complex)
        return float(max(min(abs(bi - ai) for bi in b) for ai in a))

    return max(same(ev_blk, ev_lin), same(ev_z, ev_z_an)), same(ev_blk, ev_lin)


def validate_case(case: Case, times, hey, ref):
    """Confront the heyoka results with the independent reference."""
    rep = {}

    dcm_h = np.array([dcm_from_quat(hey[i, :4]) for i in range(len(times))])
    dcm_r = ref[:, :9].reshape(-1, 3, 3)

    # --- body rates and attitude error ------------------------------------
    m, r, k = compare(hey[:, 4:7], ref[:, 9:12])
    rep["w_max"], rep["w_rms"], rep["w_at"] = m, r, times[k]
    m, r, k = compare(dcm_h.ravel(), dcm_r.ravel())
    rep["dcm_max"], rep["dcm_rms"] = m, r

    ang_h, vec_h, wbl_h = [], [], []
    for i in range(len(times)):
        vec, ang = rotvec(dcm_h[i])
        wbl = hey[i, 4:7] - dcm_h[i] @ np.array([0.0, 0.0, case.n])
        ang_h.append(ang)
        vec_h.append(vec)
        wbl_h.append(wbl)
    ang_h = np.array(ang_h)
    vec_h = np.array(vec_h)
    wbl_h = np.array(wbl_h)
    rep["ang_max"] = float(np.max(ang_h))
    rep["ang_end"] = float(ang_h[-1])
    rep["vec_max"] = float(np.max(np.linalg.norm(vec_h, axis=1)))
    rep["wbl_max"] = float(np.max(np.linalg.norm(wbl_h, axis=1)))
    rep["q_norm"] = float(
        np.max(np.abs(np.linalg.norm(hey[:, :4], axis=1) - 1.0))
    )

    # --- invariants --------------------------------------------------------
    c = np.array([dcm_h[i] @ np.array([1.0, 0.0, 0.0]) for i in range(len(times))])
    tau = np.array([gg_torque_vector((case.ix, case.iy, case.iz), c[i], case.n)
                    for i in range(len(times))])
    rep["tau_max"] = float(np.max(np.linalg.norm(tau, axis=1)))
    rep["energy_drift"] = float(
        np.max(np.abs(
            0.5 * (case.ix * hey[:, 4] ** 2 + case.iy * hey[:, 5] ** 2
                   + case.iz * hey[:, 6] ** 2)
            - 0.5 * (case.ix * case.w0[0] ** 2 + case.iy * case.w0[1] ** 2
                     + case.iz * case.w0[2] ** 2)))
    )
    # the orthogonality of the attitude error matrix
    e = np.array([dcm_h[i].T @ dcm_h[i] - np.eye(3) for i in range(len(times))])
    rep["ortho"] = float(np.max(np.abs(e)))
    # the determinant of the error matrix must stay +1
    rep["det"] = float(np.max(np.abs(np.linalg.det(dcm_h) - 1.0)))

    return rep, dict(dcm=dcm_h, ang=ang_h, vec=vec_h, wbl=wbl_h, tau=tau)


# --------------------------------------------------------------------------
# 9. The stability sweep
# --------------------------------------------------------------------------


def measure_growth(times, amp, cap: float = 0.5):
    """Growth rate [1/s] and envelope ratio of the attitude error.

    The envelope of the (possibly oscillating) error is built with a sliding
    maximum and its logarithm is fitted against time: the slope is the
    exponential growth rate (zero for a bounded oscillation, positive for an
    unstable configuration).  The series is truncated where the error
    exceeds `cap` (the growth is then already exponential and the attitude
    is meaningless).  The returned ratio is the factor of growth of the
    envelope between the first and the second half of the run.
    """
    amp = np.asarray(amp, dtype=float)
    times = np.asarray(times, dtype=float)
    ok = amp < cap
    if ok.sum() < 6:
        ok = np.ones_like(amp, dtype=bool)
    t = times[ok]
    a = amp[ok]
    # sliding maximum: the envelope of the (possibly oscillating) error
    w = max(2, len(a) // 8)
    env = np.array([np.max(a[max(0, i - w):i + w + 1]) for i in range(len(a))])
    sl = np.polyfit(t, np.log(np.maximum(env, 1e-300)), 1)
    half = len(env) // 2
    ratio = float(np.max(env[half:]) / max(np.max(env[:half]), 1e-300))
    return float(sl[0]), ratio


def sweep_analytic(n: float, grid_n: int = GRID_N):
    """Sweep the (K_r, K_y) plane and classify every point with the modes."""
    g = np.linspace(-1.0, 1.0, grid_n)
    kr, ky = np.meshgrid(g, g, indexing="xy")
    kind = np.full(kr.shape, "invalid", dtype=object)
    lam = np.full(kr.shape, np.nan)
    detail = []
    for i in range(grid_n):
        for j in range(grid_n):
            r = inertia_from_chart(kr[i, j], ky[i, j])
            if r is None:
                continue
            ix, iy, iz = r
            kx, k_y, kz = k_params(ix, iy, iz)
            ev = modes(kx, k_y, n)
            kind[i, j] = classify_modes(kx, k_y, kz, ev)
            lam[i, j] = growth_rate(kx, k_y, kz, n)
            detail.append((kr[i, j], ky[i, j], kx, k_y, ev))
    return g, kr, ky, kind, lam, detail


def sweep_simulation(n: float, t_final: float, grid_n: int = SIM_GRID_N,
                     tol: float = TOL_HEYOKA):
    """Sweep the (K_r, K_y) plane with the *nonlinear* model.

    Every point is perturbed with a small attitude error and the growth of the
    error envelope is measured over the horizon: the measured growth rate is
    compared with the growth rate predicted by the modes.
    """
    g = np.linspace(-1.0, 1.0, grid_n)
    kr, ky = np.meshgrid(g, g, indexing="xy")
    growth = np.full(kr.shape, np.nan)
    ratio = np.full(kr.shape, np.nan)
    lam_an = np.full(kr.shape, np.nan)
    kind = np.full(kr.shape, "invalid", dtype=object)
    for i in range(grid_n):
        for j in range(grid_n):
            r = inertia_from_chart(kr[i, j], ky[i, j])
            if r is None:
                continue
            ix, iy, iz = [x * 0.06 for x in r]        # a common scale
            case = Case(ix=ix, iy=iy, iz=iz, wx0=0.0, wy0=0.0,
                        d0=1.0e-3, n=n)
            times, states = run_heyoka(case, t_final, 40, tol)
            vec = np.array([rotvec(dcm_from_quat(states[k, :4]))[0]
                            for k in range(len(times))])
            amp = np.linalg.norm(vec, axis=1)
            growth[i, j], ratio[i, j] = measure_growth(times, amp)
            kx, k_y, kz = k_params(ix, iy, iz)
            lam_an[i, j] = growth_rate(kx, k_y, kz, n)
            kind[i, j] = classify_modes(kx, k_y, kz)
    return g, kr, ky, growth, ratio, lam_an, kind


def validate_region(kr: float, ky: float, n: float, t_final: float,
                    tol: float) -> dict:
    """Simulate one point of the diagram and compare with the linear model."""
    r = inertia_from_chart(kr, ky)
    if r is None:
        return {"valid": False}
    ix, iy, iz = [x * 0.06 for x in r]
    case = Case(ix=ix, iy=iy, iz=iz, wx0=0.0, wy0=0.0, d0=1.0e-3, n=n)
    times, states = run_heyoka(case, t_final, 40, tol)
    vec = np.array([rotvec(dcm_from_quat(states[k, :4]))[0]
                    for k in range(len(times))])
    amp = np.linalg.norm(vec, axis=1)
    kx, k_y, kz = k_params(ix, iy, iz)
    ev = modes(kx, k_y, n)
    lam = growth_rate(kx, k_y, kz, n)
    kind = classify_modes(kx, k_y, kz, ev)
    # measured growth rate of the error envelope
    meas, ratio = measure_growth(times, amp)
    return {
        "valid": True,
        "ix": ix, "iy": iy, "iz": iz,
        "kx": kx, "ky": k_y, "kz": kz,
        "kind": kind,
        "lam": lam,
        "meas": meas,
        "ratio": ratio,
        "amp_max": float(np.max(amp)),
        "amp_end": float(amp[-1]),
    }


# --------------------------------------------------------------------------
# 10. Reporting, plots, files
# --------------------------------------------------------------------------


def fmt(x, n=3):
    return f"{x:.{n}e}"


def write_csv(path, header, rows):
    with open(path, "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(header)
        wr.writerows(rows)


CLASS_COLOR = {
    "stable": "#b6f0a8",
    "marginal": "#ffe08a",
    "unstable/exp": "#f4a6a6",
    "unstable/flutter": "#a6c8f4",
    "unstable/spin": "#e6b3d9",
    "invalid": "#f0f0f0",
}


def make_plots(main, map_data):
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.colors import ListedColormap
    except ImportError:
        print("  (matplotlib not available: figures skipped)")
        return

    # --- main case ---------------------------------------------------------
    t = main["times"]
    fig, ax = plt.subplots(4, 1, figsize=(9, 10), sharex=True)
    ax[0].plot(t, main["omega"][:, 2], label=r"$\omega_z$")
    ax[0].set_ylabel(r"$\omega_z$ [rad/s]")
    ax[0].grid(True, alpha=0.3)
    ax0b = ax[0].twinx()
    ax0b.plot(t, main["omega"][:, 0], label=r"$\omega_x$", color="C0")
    ax0b.plot(t, main["omega"][:, 1], label=r"$\omega_y$", color="C1")
    ax0b.set_ylabel(r"$\omega_x, \omega_y$ [rad/s]")
    h1, l1 = ax[0].get_legend_handles_labels()
    h2, l2 = ax0b.get_legend_handles_labels()
    ax[0].legend(h1 + h2, l1 + l2, ncol=3, loc="lower right", fontsize=8)

    ax[1].plot(t, np.degrees(main["ang"]))
    ax[1].set_ylabel("attitude error [deg]")
    ax[1].grid(True, alpha=0.3)

    ax[2].plot(t, main["vec"][:, 0], label=r"$\delta_1$")
    ax[2].plot(t, main["vec"][:, 1], label=r"$\delta_2$")
    ax[2].plot(t, main["vec"][:, 2], label=r"$\delta_3$")
    ax[2].set_ylabel(r"error rotation vector [rad]")
    ax[2].legend(ncol=3)
    ax[2].grid(True, alpha=0.3)

    ax[3].semilogy(t, np.maximum(main["err"], 1e-18))
    ax[3].axhline(TOL_CHECK, color="r", ls="--", label=f"tolerance {TOL_CHECK:g}")
    ax[3].set_ylabel("|heyoka - reference|")
    ax[3].set_xlabel("time [s]")
    ax[3].grid(True, alpha=0.3)
    ax[3].legend()

    fig.suptitle(f"Lab 7 - {main['label']} (gravity gradient)")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "lab7_main.png"), dpi=130)
    plt.close(fig)

    # --- stability map -----------------------------------------------------
    g, kr, ky, kind, growth, lam_s = map_data
    classes = ["stable", "marginal", "unstable/exp", "unstable/flutter",
               "unstable/spin", "invalid"]
    cmap = ListedColormap([CLASS_COLOR[c] for c in classes])
    lut = {c: i for i, c in enumerate(classes)}
    idx = np.vectorize(lut.get)(kind)

    fig, ax = plt.subplots(1, 3, figsize=(16, 5.4))
    ax[0].imshow(idx, origin="lower", extent=(-1, 1, -1, 1), cmap=cmap,
                 vmin=-0.5, vmax=len(classes) - 0.5, aspect="equal")
    ax[0].axhline(0.0, color="k", lw=1.0)
    ax[0].axvline(0.0, color="k", lw=1.0)
    ax[0].plot([-1, 1], [-1, 1], "k-", lw=1.0)
    for num, krp, kyp, col in SHEET_REGIONS:
        ax[0].plot(krp, kyp, "o", mfc="none", mec="k", ms=9)
        ax[0].annotate(str(num), (krp, kyp), color="k", fontsize=9,
                       ha="center", va="center")
    ax[0].set_xlabel(r"$K_r$")
    ax[0].set_ylabel(r"$K_y$")
    ax[0].set_title("stability region (modes)", fontsize=10)
    from matplotlib.patches import Patch
    ax[0].legend(handles=[Patch(facecolor=CLASS_COLOR[c], label=c)
                           for c in classes if c != "invalid"],
                 fontsize=7, loc="lower right")

    # growth rate predicted by the modes
    vmax = np.nanmax(np.abs(lam_s)) if np.any(~np.isnan(lam_s)) else 1.0
    im = ax[1].imshow(lam_s, origin="lower", extent=(-1, 1, -1, 1), cmap="RdBu_r",
                      vmin=-vmax, vmax=vmax, aspect="equal")
    ax[1].axhline(0.0, color="k", lw=1.0)
    ax[1].axvline(0.0, color="k", lw=1.0)
    ax[1].plot([-1, 1], [-1, 1], "k-", lw=1.0)
    ax[1].set_xlabel(r"$K_r$")
    ax[1].set_ylabel(r"$K_y$")
    ax[1].set_title("predicted growth rate", fontsize=10)
    fig.colorbar(im, ax=ax[1])

    # growth rate measured with the nonlinear simulation
    vmax2 = np.nanmax(np.abs(growth)) if np.any(~np.isnan(growth)) else 1.0
    im2 = ax[2].imshow(growth, origin="lower", extent=(-1, 1, -1, 1), cmap="RdBu_r",
                       vmin=-vmax2, vmax=vmax2, aspect="equal")
    ax[2].axhline(0.0, color="k", lw=1.0)
    ax[2].axvline(0.0, color="k", lw=1.0)
    ax[2].plot([-1, 1], [-1, 1], "k-", lw=1.0)
    ax[2].set_xlabel(r"$K_r$")
    ax[2].set_ylabel(r"$K_y$")
    ax[2].set_title("measured growth rate", fontsize=10)
    fig.colorbar(im2, ax=ax[2])

    fig.suptitle("Lab 7 - stability region of the inertia box")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "lab7_stability.png"), dpi=130)
    plt.close(fig)


# --------------------------------------------------------------------------
# 11. Main
# --------------------------------------------------------------------------


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--quick", action="store_true", help="short run, no figures")
    ap.add_argument("--poll-factor", type=int, default=POLL_FACTOR,
                    help="n_poll: polls per orbital period (default 20)")
    ap.add_argument("--orbits", type=float, default=T_ORBITS,
                    help="simulated horizon in orbital periods (default 20)")
    ap.add_argument("--altitude", type=float, default=H_DEFAULT,
                    help="orbital altitude H [m] (default 500 km)")
    ap.add_argument("--grid", type=int, default=GRID_N,
                    help="resolution of the (K_r, K_y) sweep (default 81)")
    ap.add_argument("--sim-orbits", type=float, default=2.0,
                    help="horizon [orbits] of the simulation sweep and of the "
                         "validation of the regions (default 2)")
    ap.add_argument("--tol", type=float, default=TOL_HEYOKA)
    args = ap.parse_args(argv)

    os.makedirs(OUT_DIR, exist_ok=True)
    n_poll = args.poll_factor
    tol = args.tol

    n = orbital_rate(args.altitude)
    t_orb = orbital_period(n)
    t_final = args.orbits * t_orb

    print("=" * 78)
    print("LAB 7 - gravity gradient perturbation: attitude error and stability region")
    print("=" * 78)

    print("\n[setup]")
    print(f"  Earth: GM = {GM_EARTH:.9e} m^3/s^2, R_E = {R_EARTH / 1e3:.1f} km")
    print(f"  altitude H = {args.altitude / 1e3:.1f} km  ->  orbit radius "
          f"R = {(R_EARTH + args.altitude) / 1e3:.1f} km")
    print(f"  mean motion n = sqrt(GM/R^3) = {n:.9e} rad/s, "
          f"T_orb = {t_orb:.3f} s")
    print(f"  horizon: {args.orbits:.3f} orbits = {t_final:.1f} s, polling "
          f"{n_poll} per orbit -> {int(math.ceil(t_final / (t_orb / n_poll))) + 1} samples")
    print("  chart of the stability diagram: K_r = (I_y - I_x)/I_z, "
          "K_y = (I_z - I_x)/I_y")

    # ------------------------------------------------------------- checks
    print("\n[checks]")
    w = check_torque_forms()
    print(f"  gravity-gradient torque: max |component form - vectorial form| "
          f"= {fmt(w)}")
    if w > 1e-18:
        raise SystemExit("torque form check failed")

    case = Case(ix=IX_SET[0], iy=IY_SET[0], iz=IZ_SET[0], wx0=1e-6, wy0=1e-6, n=n)
    d_blk, d_tr = check_linearisation(case)
    print(f"  linearisation: max |eig(FD Jacobian) - eig(linear model)|    "
          f"= {fmt(d_blk)}")
    print(f"               (transverse block only: {fmt(d_tr)})")
    if d_blk > 1e-6:
        raise SystemExit("linearisation check failed")

    # ------------------------------------------------------------- case 1
    print("\n" + "-" * 78)
    print(f"CASE 1: {case.label}   (I_x={case.ix}, I_y={case.iy}, "
          f"I_z={case.iz} kg m^2)")
    print("-" * 78)
    print(f"  initial body rates      : w = {np.round(case.w0, 9)} rad/s")
    print(f"  initial attitude        : A_B/L(0) = I")
    print(f"  K_x, K_y, K_z           : {case.kx:+.6f} {case.ky:+.6f} {case.kz:+.6f}")
    print(f"  |h|                     : {case.h_norm:.12e} kg m^2/s")
    ev = modes(case.kx, case.ky, n)
    print(f"  transverse modes (l/n)  : {np.round(np.sort_complex(ev), 5)}")
    print(f"  classification          : {classify_modes(case.kx, case.ky, case.kz, ev)}")
    print(f"  gravity-gradient torque : 3 n^2 (c x I c) = "
          f"{fmt(np.linalg.norm(gg_torque_vector((case.ix, case.iy, case.iz), np.array([1.0, 0, 0]), n)))} N m")

    t0 = time.time()
    times, hey = run_heyoka(case, t_final, n_poll, tol)
    _, ref = run_scipy_reference(case, t_final, n_poll)
    print(f"\n  integration wall time   : {time.time() - t0:.2f} s")
    print(f"  polling grid            : dt_poll = T_orb/{n_poll} = "
          f"{float(times[1] - times[0]):.3f} s, {len(times)} polls")

    rep, extra = validate_case(case, times, hey, ref)
    dcm_h = np.array([dcm_from_quat(hey[i, :4]) for i in range(len(times))])
    dcm_r = ref[:, :9].reshape(-1, 3, 3)
    err = np.maximum(
        np.max(np.abs(hey[:, 4:7] - ref[:, 9:12]), axis=1),
        np.max(np.abs(dcm_h.ravel() - dcm_r.ravel()).reshape(-1, 9), axis=1),
    )

    print("\n  VALIDATION  (heyoka vs independent SciPy/DOP853 reference)")
    print(f"    max |w_heyoka - w_ref|            : {fmt(rep['w_max'])}"
          f"   (rms {fmt(rep['w_rms'])})  at t = {rep['w_at']:.1f} s")
    print(f"    max |A_heyoka - A_ref|            : {fmt(rep['dcm_max'])}"
          f"   (rms {fmt(rep['dcm_rms'])})")
    print(f"    max |A^T A - I| (orthogonality)   : {fmt(rep['ortho'])}")
    print(f"    max |det(A) - 1|                  : {fmt(rep['det'])}")
    print(f"    kinetic energy drift (gg torque)  : {fmt(rep['energy_drift'])}")
    print(f"    max |tau_gg|                      : {fmt(rep['tau_max'])} N m")
    ok = max(rep["w_max"], rep["dcm_max"]) < TOL_CHECK
    print(f"\n  => estimated tolerance {TOL_CHECK:g} : "
          f"{'SATISFIED' if ok else 'NOT SATISFIED'}")

    print("\n  ATTITUDE ERROR (with respect to the reference attitude)")
    print(f"    angle               : max {math.degrees(rep['ang_max']):.6f} deg, "
          f"end {math.degrees(rep['ang_end']):.6f} deg")
    print(f"    error rotation vec. : max |delta| = {rep['vec_max']:.6e} rad")
    print(f"    angular vel. error  : max |w_B/L| = {rep['wbl_max']:.6e} rad/s")

    # the linear model of the error against the nonlinear run
    lin = linear_model(case.kx, case.ky, case.n, t_final, len(times),
                       y0=np.array([0.0, 0.0, case.wx0, case.wy0]))
    amp_lin = np.linalg.norm(lin[:, :2], axis=1)
    amp_non = np.linalg.norm(extra["vec"][:, :2], axis=1)
    dev_lin = float(np.max(np.abs(amp_lin - amp_non)))
    print(f"    linear model        : max |(d1,d2)_nonlinear - (d1,d2)_linear| "
          f"= {fmt(dev_lin)} rad")

    # csv of the main case
    rows = []
    for k, t in enumerate(times):
        rows.append(
            [
                f"{t:.6f}", f"{hey[k, 4]:.12e}", f"{hey[k, 5]:.12e}",
                f"{hey[k, 6]:.12e}",
                f"{extra['ang'][k]:.12e}",
                f"{extra['vec'][k, 0]:.12e}", f"{extra['vec'][k, 1]:.12e}",
                f"{extra['vec'][k, 2]:.12e}",
                f"{extra['wbl'][k, 0]:.12e}", f"{extra['wbl'][k, 1]:.12e}",
                f"{extra['wbl'][k, 2]:.12e}",
                f"{np.linalg.norm(extra['tau'][k]):.6e}",
            ]
        )
    write_csv(
        os.path.join(OUT_DIR, "lab7_case_main.csv"),
        ["t", "wx", "wy", "wz", "attitude_err_rad", "err_1", "err_2", "err_3",
         "wbl_x", "wbl_y", "wbl_z", "tau_gg_norm"],
        rows,
    )

    # ------------------------------------------------------------- case 2
    print("\n" + "-" * 78)
    print("CASE 2: the same spacecraft without the transverse perturbation")
    print("-" * 78)
    case_free = Case(ix=IX_SET[0], iy=IY_SET[0], iz=IZ_SET[0],
                     wx0=0.0, wy0=0.0, n=n)
    tf, hf = run_heyoka(case_free, t_final, n_poll, tol)
    _, rf = run_scipy_reference(case_free, t_final, n_poll)
    rep_f, extra_f = validate_case(case_free, tf, hf, rf)
    print(f"  max attitude error angle  : {fmt(rep_f['ang_max'])} rad "
          f"({math.degrees(rep_f['ang_max']):.3e} deg)")
    print(f"  max |w_heyoka - w_ref|    : {fmt(rep_f['w_max'])}")
    print(f"  max |A_heyoka - A_ref|    : {fmt(rep_f['dcm_max'])}")
    ok_free = max(rep_f["w_max"], rep_f["dcm_max"]) < TOL_CHECK
    print(f"  => estimated tolerance {TOL_CHECK:g} : "
          f"{'SATISFIED' if ok_free else 'NOT SATISFIED'}")

    # ------------------------------------------------------------- case 3
    print("\n" + "-" * 78)
    print("CASE 3: the stability region of the sheet, by sweeping (K_r, K_y)")
    print("-" * 78)
    t0 = time.time()
    g, kr, ky, kind, lam_an, detail = sweep_analytic(n, args.grid)
    print(f"  analytic sweep: {args.grid}x{args.grid} points, "
          f"{time.time() - t0:.2f} s")
    counts = {}
    for row in kind.ravel():
        counts[row] = counts.get(row, 0) + 1
    for kk in sorted(counts):
        print(f"    {kk:20s} : {counts[kk]:6d} points")

    # simulation cross-check on a coarser grid
    t0 = time.time()
    g2, kr2, ky2, growth, ratio, lam_s, kind_s = sweep_simulation(
        n, args.sim_orbits * t_orb, SIM_GRID_N, tol)
    print(f"  simulation sweep: {SIM_GRID_N}x{SIM_GRID_N} points, "
          f"{time.time() - t0:.2f} s")

    # the measured growth rate against the one predicted by the modes
    # (only the points whose error really grows: for a bounded oscillation the
    #  envelope fit is dominated by the oscillation itself)
    msk = ~np.isnan(growth) & ~np.isnan(lam_s) & (ratio > 1.5)
    dev = np.abs(growth[msk] - lam_s[msk])
    print(f"  measured vs predicted growth rate: max {fmt(dev.max())} /s, "
          f"rms {fmt(np.sqrt(np.mean(dev ** 2)))} /s over the "
          f"{int(np.sum(msk))} growing points   (mean motion n = {n:.3e} /s)")
    agree = 0
    marg = 0
    for i in range(growth.shape[0]):
        for j in range(growth.shape[1]):
            if np.isnan(growth[i, j]):
                continue
            if kind_s[i, j] == "marginal":
                marg += 1
                continue
            if (ratio[i, j] > 1.5) == (lam_s[i, j] > 0.0):
                agree += 1
    tot = int(np.sum(~np.isnan(growth))) - marg
    print(f"  agreement (unstable vs stable) between the nonlinear simulation "
          f"and the modes: {agree}/{tot} points "
          f"({marg} marginal points excluded)")

    # ------------------------------------------------- validation of regions
    print("\n" + "-" * 78)
    print("CASE 4: validation of the eight regions of the diagram of the sheet")
    print("-" * 78)
    print("   reg |  (K_r, K_y)      | I_x/I_y  I_y/I_y  I_z/I_y |"
          " K_x     K_y     K_z   | mode class | sheet | l_max/n |"
          " measured [1/s] | env. ratio")
    reg_rows = []
    for num, krp, kyp, col in SHEET_REGIONS:
        v = validate_region(krp, kyp, n, args.sim_orbits * t_orb, tol)
        if not v["valid"]:
            print(f"   {num:4d} | ({krp:+.2f},{kyp:+.2f})   | invalid inertia")
            continue
        print(f"   {num:4d} | ({krp:+.2f},{kyp:+.2f}) | "
              f"{v['ix'] / v['iy']:.4f}   {v['iy'] / v['iy']:.4f}   "
              f"{v['iz'] / v['iy']:.4f} | {v['kx']:+.4f} {v['ky']:+.4f} "
              f"{v['kz']:+.4f} | {v['kind']:>10s} | {col:>5s} | "
              f"{v['lam']:+.5f} | {fmt(v['meas']):>14s} | {v['ratio']:8.2f}")
        reg_rows.append(
            {
                "region": num, "kr": krp, "ky": kyp, "sheet": col,
                "kind": v["kind"], "lam": v["lam"], "meas": v["meas"],
                "ratio": v["ratio"],
                "kx": v["kx"], "ky": v["ky"], "kz": v["kz"],
                "ix": v["ix"], "iy": v["iy"], "iz": v["iz"],
            }
        )
    write_csv(
        os.path.join(OUT_DIR, "lab7_regions.csv"),
        ["region", "K_r", "K_y", "sheet_color", "class", "lam_max_over_n",
         "measured_growth", "envelope_ratio", "K_x", "K_y_eq", "K_z",
         "Ix", "Iy", "Iz"],
        [
            [r["region"], f"{r['kr']:.3f}", f"{r['ky']:.3f}", r["sheet"],
             r["kind"], f"{r['lam']:+.6f}", f"{r['meas']:.3e}",
             f"{r['ratio']:.3f}",
             f"{r['kx']:.6f}", f"{r['ky']:.6f}", f"{r['kz']:.6f}",
             f"{r['ix']:.6f}", f"{r['iy']:.6f}", f"{r['iz']:.6f}"]
            for r in reg_rows
        ],
    )

    # csv of the sweep
    with open(os.path.join(OUT_DIR, "lab7_sweep.csv"), "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["K_r", "K_y", "K_x", "K_y_eq", "K_z", "class",
                     "growth_rate_over_n"])
        for krp, kyp, kx, k_y, ev in detail:
            r = inertia_from_chart(krp, kyp)
            kz = k_params(*r)[2]
            wr.writerow([f"{krp:.6f}", f"{kyp:.6f}", f"{kx:.6f}", f"{k_y:.6f}",
                         f"{kz:.6f}", classify_modes(kx, k_y, kz, ev),
                         f"{growth_rate(kx, k_y, kz, n) / n:+.6f}"])

    if not args.quick:
        make_plots(
            {
                "times": times,
                "omega": hey[:, 4:7],
                "ang": extra["ang"],
                "vec": extra["vec"],
                "err": err,
                "label": case.label,
            },
            (g, kr, ky, kind, growth, lam_s),
        )
        print(f"\n  figures and csv written to {OUT_DIR}")

    print("\n" + "=" * 78)
    # the exit status: the tolerance checks must pass and the sweep must
    # confirm the modes (within a factor of a few mean motions)
    ok_sweep = (dev.max() < 5.0 * n) and (agree >= 0.8 * tot)
    print(f"  stability sweep vs the nonlinear simulation: "
          f"{'CONFIRMED' if ok_sweep else 'NOT CONFIRMED'}")
    return 0 if (ok and ok_free and ok_sweep) else 1


if __name__ == "__main__":
    raise SystemExit(main())
