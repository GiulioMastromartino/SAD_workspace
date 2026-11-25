"""MLX-batched port of the SAD mission-batch physics kernel.

Float32 on Apple Metal GPU, all units SI (meters, m/s, kg, N, N m).
Batch dimension N is the first axis: state shapes are (N, 3) for vectors,
(N, 4) for quaternions, (N, 3, 3) for per-lane 3x3 matrices.

Ported from:
  cpp/dynamics/sad_dynamics.cpp        RK4 plant + translational/rotational EOM
  cpp/environment/sad_env_sun.cpp      Sun vector + sun-pointing quaternion
  cpp/control/sad_controller_quat_pd.c Q-PD attitude controller (detumble/slew/track)
  cpp/actuators/sad_actuator_thruster.c Thruster allocation (pinv)
  cpp/mission/sad_mission_sequencer.c  Detumble -> slew -> track phase FSM
  cpp/dynamics/sad_disturbance.cpp     Gravity-gradient torque
  cpp/estimation/sad_qraukf.cpp        QRAUKF estimator (optional)
"""

import math
import numpy as np
import mlx.core as mx

# ---------------------------------------------------------------------------
# Constants (SI units)
# ---------------------------------------------------------------------------
PI = 3.141592653589793
MU_EARTH = 3.986004418e14   # m^3/s^2
R_EARTH_M = 6378137.0        # m
SUN_DISTANCE_M = 1.496e11   # m (1 AU)
EARTH_ROTATION_RATE = 7.292115e-5  # rad/s

# Default spacecraft (PREFIRE-like 6U)
DEFAULT_MASS_KG = 8.0
DEFAULT_INERTIA_KGM2 = np.array([0.08666666666666667, 0.06666666666666667,
                                 0.03333333333333333], dtype=np.float32)

# Thruster geometry: standard 12-thruster 6-DOF geometry (same as C++ default_thruster_params)
# 4 jets on +/-X, 4 on +/-Z, 4 on +/-Y, at the face edges.
N_THRUSTERS = 12
THRUSTER_POS_M = np.array([
    # +X face thrusting -X
    [ 0.05,  0.10, 0.0 ],
    [ 0.05, -0.10, 0.0 ],
    [-0.05,  0.10, 0.0 ],
    [-0.05, -0.10, 0.0 ],
    # +Z face thrusting -Z
    [ 0.05, 0.0,  0.15],
    [-0.05, 0.0,  0.15],
    # -Z face thrusting +Z
    [ 0.05, 0.0, -0.15],
    [-0.05, 0.0, -0.15],
    # +Y face thrusting -Y
    [0.0,  0.10,  0.15],
    [0.0,  0.10, -0.15],
    # -Y face thrusting +Y
    [0.0, -0.10,  0.15],
    [0.0, -0.10, -0.15],
], dtype=np.float32)
THRUSTER_DIR_M = np.array([
    # +X face thrusting -X (jets 0-1)
    [-1.0,  0.0,  0.0],
    [-1.0,  0.0,  0.0],
    # -X face thrusting +X (jets 2-3)
    [ 1.0,  0.0,  0.0],
    [ 1.0,  0.0,  0.0],
    # +Z face thrusting -Z (jets 4-5)
    [ 0.0,  0.0, -1.0],
    [ 0.0,  0.0, -1.0],
    # -Z face thrusting +Z (jets 6-7)
    [ 0.0,  0.0,  1.0],
    [ 0.0,  0.0,  1.0],
    # +Y face thrusting -Y (jets 8-9)
    [ 0.0, -1.0,  0.0],
    [ 0.0, -1.0,  0.0],
    # -Y face thrusting +Y (jets 10-11)
    [ 0.0,  1.0,  0.0],
    [ 0.0,  1.0,  0.0],
], dtype=np.float32)
THRUSTER_TMAX_N = np.full(N_THRUSTERS, 0.5, dtype=np.float32)  # 0.5 N per thruster (C++ default)

# Precomputed constant matrices for thruster allocation
_pos_np = np.asarray(THRUSTER_POS_M)
_dir_np = np.asarray(THRUSTER_DIR_M)
_torque_matrix_np = np.cross(_pos_np, _dir_np)  # (12, 3)
_TORQUE_MATRIX = mx.array(_torque_matrix_np, dtype=mx.float32)  # (12, 3)
_PINV_NP = np.linalg.pinv(np.vstack([_dir_np.T, _torque_matrix_np.T]))  # (12, 6)
_PINV = mx.array(_PINV_NP, dtype=mx.float32)  # (12, 6)

# Mission phase codes
PHASE_DETUMBLE = 0
PHASE_SLEW = 1
PHASE_TRACK = 2

# Slew target: 90 deg about +Z  -> quat [0,0,sin45,cos45]
SLEW_QUAT = np.array([0.0, 0.0, math.sin(PI/4), math.cos(PI/4)], dtype=np.float32)


# ===========================================================================
# Quaternion math (scalar-last: q = [qx, qy, qz, qw])
# All functions batched over (N, ...)
# ===========================================================================

def quat_mul(a, b):
    """Hamiltonian product. a,b: (N,4) -> (N,4)."""
    ax, ay, az, aw = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    bx, by, bz, bw = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return mx.stack([
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    ], axis=-1)


def quat_conj(q):
    return mx.stack([-q[..., 0], -q[..., 1], -q[..., 2], q[..., 3]], axis=-1)


def quat_normalize(q):
    n = mx.sqrt(mx.sum(q * q, axis=-1, keepdims=True))
    n = mx.where(n < 1e-15, mx.ones_like(n), n)
    return q / n


def quat_to_dcm(q):
    """Body-from-inertial DCM (passive rotation). q: (N,4) -> R: (N,3,3)."""
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    N = q.shape[0]
    R = mx.stack([
        mx.stack([1 - 2 * (y * y + z * z), 2 * (x * y + z * w), 2 * (x * z - y * w)], axis=-1),
        mx.stack([2 * (x * y - z * w), 1 - 2 * (x * x + z * z), 2 * (y * z + x * w)], axis=-1),
        mx.stack([2 * (x * z + y * w), 2 * (y * z - x * w), 1 - 2 * (x * x + y * y)], axis=-1),
    ], axis=1)
    return R


def dcm_to_quat(R):
    """Inverse of quat_to_dcm. R: (N,3,3) -> q: (N,4).
    Computes all 4 closed-form cases for every lane, then selects via mx.where.
    Avoids boolean indexing (unsupported by MLX).
    """
    S = mx.transpose(R, axes=(0, 2, 1))
    tr = S[:, 0, 0] + S[:, 1, 1] + S[:, 2, 2]
    N = S.shape[0]

    # Case 0: tr > 0
    s0 = 2.0 * mx.sqrt(mx.clip(tr + 1.0, 1e-12, None))
    q0 = mx.stack([
        (S[:, 2, 1] - S[:, 1, 2]) / s0,
        (S[:, 0, 2] - S[:, 2, 0]) / s0,
        (S[:, 1, 0] - S[:, 0, 1]) / s0,
        0.25 * s0,
    ], axis=-1)
    mask0 = tr > 0

    # Case 1: S00 > S11 && S00 > S22
    s1 = 2.0 * mx.sqrt(mx.clip(1.0 + S[:, 0, 0] - S[:, 1, 1] - S[:, 2, 2], 1e-12, None))
    q1 = mx.stack([
        0.25 * s1,
        (S[:, 0, 1] + S[:, 1, 0]) / s1,
        (S[:, 0, 2] + S[:, 2, 0]) / s1,
        (S[:, 2, 1] - S[:, 1, 2]) / s1,
    ], axis=-1)
    mask1 = (~mask0) & (S[:, 0, 0] > S[:, 1, 1]) & (S[:, 0, 0] > S[:, 2, 2])

    # Case 2: S11 > S22
    s2 = 2.0 * mx.sqrt(mx.clip(1.0 + S[:, 1, 1] - S[:, 0, 0] - S[:, 2, 2], 1e-12, None))
    q2 = mx.stack([
        (S[:, 0, 1] + S[:, 1, 0]) / s2,
        0.25 * s2,
        (S[:, 1, 2] + S[:, 2, 1]) / s2,
        (S[:, 0, 2] - S[:, 2, 0]) / s2,
    ], axis=-1)
    mask2 = (~mask0) & (~mask1) & (S[:, 1, 1] > S[:, 2, 2])

    # Case 3: else
    s3 = 2.0 * mx.sqrt(mx.clip(1.0 + S[:, 2, 2] - S[:, 0, 0] - S[:, 1, 1], 1e-12, None))
    q3 = mx.stack([
        (S[:, 0, 2] + S[:, 2, 0]) / s3,
        (S[:, 1, 2] + S[:, 2, 1]) / s3,
        0.25 * s3,
        (S[:, 1, 0] - S[:, 0, 1]) / s3,
    ], axis=-1)
    mask3 = (~mask0) & (~mask1) & (~mask2)

    q = q3
    q = mx.where(mask2[:, None], q2, q)
    q = mx.where(mask1[:, None], q1, q)
    q = mx.where(mask0[:, None], q0, q)

    return quat_normalize(q)


def quat_derivative(q, omega):
    """q_dot = 0.5 * q (x) [omega, 0]. q: (N,4), omega: (N,3) -> (N,4)."""
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    wx, wy, wz = omega[..., 0], omega[..., 1], omega[..., 2]
    return mx.stack([
        0.5 * (w * wx + y * wz - z * wy),
        0.5 * (w * wy - x * wz + z * wx),
        0.5 * (w * wz + x * wy - y * wx),
        0.5 * (-x * wx - y * wy - z * wz),
    ], axis=-1)


def quat_error_vec(qd, qc):
    """Vector part of q_desired^{-1} * q_current (body-from-desired error).

    dcm(qe) = dcm(qc) * dcm(qd)^T, so the error is expressed in the body frame,
    which is the frame the PD torque acts in.  Shortest path."""
    qe = quat_mul(quat_conj(qd), qc)
    flip = qe[..., 3] < 0
    qe = mx.where(flip[:, None], -qe, qe)
    return qe[..., :3]


# ===========================================================================
# Sun environment
# ===========================================================================

def sun_vector_eci(jd):
    """Sun direction in ECI (unit vector), scalar (shared across all lanes)."""
    T = (jd - 2451545.0) / 36525.0
    L0 = (280.46646 + 36000.76983 * T) % 360.0
    M = (357.52911 + 35999.05029 * T) % 360.0
    Mr = M * PI / 180.0
    L0r = L0 * PI / 180.0
    C = (1.914602 - 0.004817 * T) * math.sin(Mr) + 0.019993 * math.sin(2.0 * Mr)
    lam = L0r + C * PI / 180.0
    eps = (23.439291 - 0.013004 * T) * PI / 180.0
    r = (1.000140612 - 0.016708617 * math.cos(Mr)
         - 0.000139589 * math.cos(2.0 * Mr)) * SUN_DISTANCE_M
    return np.array([r * math.cos(lam), r * math.sin(lam) * math.cos(eps),
                     r * math.sin(lam) * math.sin(eps)], dtype=np.float32)


def sun_pointing_quaternion_batch(sun_dir, roll_ref):
    """sun_dir: (N,3), roll_ref: (N,3) -> q: (N,4)."""
    x = sun_dir / mx.sqrt(mx.sum(sun_dir * sun_dir, axis=-1, keepdims=True))
    r = roll_ref - mx.sum(roll_ref * x, axis=-1, keepdims=True) * x
    r_norm = mx.sqrt(mx.sum(r * r, axis=-1, keepdims=True))
    r = mx.where(r_norm < 1e-9,
                 mx.array([0.0, 0.0, 1.0])[None, :] - mx.sum(mx.array([0.0, 0.0, 1.0])[None, :] * x, axis=-1, keepdims=True) * x,
                 r)
    r_norm = mx.sqrt(mx.sum(r * r, axis=-1, keepdims=True))
    r = mx.where(r_norm < 1e-9,
                 mx.array([0.0, 1.0, 0.0])[None, :],
                 r / r_norm)
    z = mx.stack([
        x[:, 1] * r[:, 2] - x[:, 2] * r[:, 1],
        x[:, 2] * r[:, 0] - x[:, 0] * r[:, 2],
        x[:, 0] * r[:, 1] - x[:, 1] * r[:, 0],
    ], axis=-1)
    z = z / mx.sqrt(mx.sum(z * z, axis=-1, keepdims=True))
    y = mx.stack([
        z[:, 1] * x[:, 2] - z[:, 2] * x[:, 1],
        z[:, 2] * x[:, 0] - z[:, 0] * x[:, 2],
        z[:, 0] * x[:, 1] - z[:, 1] * x[:, 0],
    ], axis=-1)
    y = y / mx.sqrt(mx.sum(y * y, axis=-1, keepdims=True))
    R = mx.stack([x, y, z], axis=1)  # (N,3,3)
    return dcm_to_quat(R)


# Precomputed torque matrix: torque_matrix[i] = pos[i] x dir[i] (constant geometry)
_torque_matrix_np = np.cross(_pos_np, _dir_np)  # (12, 3)
_TORQUE_MATRIX = mx.array(_torque_matrix_np, dtype=mx.float32)  # (12, 3)


def cross_batch(a, b):
    """Cross product for (N,3) arrays."""
    cx = a[:, 1] * b[:, 2] - a[:, 2] * b[:, 1]
    cy = a[:, 2] * b[:, 0] - a[:, 0] * b[:, 2]
    cz = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
    return mx.stack([cx, cy, cz], -1)


# ===========================================================================
# Batched inverse of 3x3 matrices (GPU-safe, no mx.linalg.inv)
# ===========================================================================

def inv3x3_batched(A):
    """Analytic inverse of batched 3x3 matrices via adjugate/determinant."""
    a = A[:, 0, 0]; b = A[:, 0, 1]; c = A[:, 0, 2]
    d = A[:, 1, 0]; e = A[:, 1, 1]; f = A[:, 1, 2]
    g = A[:, 2, 0]; h = A[:, 2, 1]; i = A[:, 2, 2]
    det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)
    det = mx.where(mx.abs(det) < 1e-12, mx.ones_like(det) * 1e-12, det)
    adj = mx.stack([
        mx.stack([e * i - f * h, c * h - b * i, b * f - c * e], axis=-1),
        mx.stack([f * g - d * i, a * i - c * g, c * d - a * f], axis=-1),
        mx.stack([d * h - e * g, b * g - a * h, a * e - b * d], axis=-1),
    ], axis=1)
    return adj / det[:, None, None]


# ===========================================================================
# Precomputed thruster pseudo-inverse (constant geometry)
# ===========================================================================
_pos_np = np.asarray(THRUSTER_POS_M)
_dir_np = np.asarray(THRUSTER_DIR_M)
_torque_np = np.cross(_pos_np, _dir_np)  # (12, 3)
_A_np = np.vstack([_dir_np.T, _torque_np.T])  # (6, 12)
_PINV_NP = np.linalg.pinv(_A_np)  # (12, 6)
_PINV = mx.array(_PINV_NP, dtype=mx.float32)  # (12, 6)


# ===========================================================================
# Plant dynamics (RK4)
# State: (r[m], v[m/s], q, omega[rad/s]) per lane
# Input: force_b[N], torque_b[N m] per lane
# ===========================================================================

def dynamics_rhs(r, v, q, omega, force_b, torque_b, inertia, inv_inertia, mass, mu, gravity_gradient):
    """Right-hand side of the translational/rotational EOM.
    Returns (dr, dv, dq, domega).
    r, v: m, m/s. force_b: N. torque_b: N m. inertia: kg m^2. mu: m^3/s^2.
    """
    qn = quat_normalize(q)

    # Translational: a = F_b/m (rotated to inertial) + gravity
    Rbi = quat_to_dcm(qn)  # (N,3,3) body-from-inertial
    Rib = mx.transpose(Rbi, axes=(0, 2, 1))  # inertial-from-body
    F_i = mx.einsum('nij,nj->ni', Rib, force_b)  # (N,3)
    mass_col = mass[:, None]  # (N,1)
    a_thrust = F_i / mass_col  # (N,3) m/s^2

    r_mag = mx.sqrt(mx.sum(r * r, axis=-1, keepdims=True))  # (N,1)
    r_mag = mx.where(r_mag < 1e3, mx.ones_like(r_mag) * 1e3, r_mag)
    a_grav = -mu * r / (r_mag ** 3)  # (N,3) m/s^2
    a = a_thrust + a_grav

    # Rotational: wdot = I^{-1} (tau - w x I w)
    Iw = inertia * omega  # (N,3) diagonal inertia
    w_cross_Iw = cross_batch(omega, Iw)  # (N,3)
    tau_total = torque_b

    if gravity_gradient:
        # Gravity gradient torque: 3*mu/R^5 * r_b x (I * r_b)
        r_b = mx.einsum('nij,nj->ni', Rbi, r / r_mag)  # unit vector in body
        Irhat = inertia * r_b  # (N,3)
        cross_rh = cross_batch(r_b, Irhat)  # (N,3)
        tau_gg = (3.0 * mu / r_mag[:, 0] ** 5)[:, None] * cross_rh  # (N,3)
        tau_total = torque_b + tau_gg

    wdot = inv_inertia * (tau_total - w_cross_Iw)  # (N,3)
    dq = quat_derivative(qn, omega)  # (N,4)

    return v, a, dq, wdot


def rk4_step(r, v, q, omega, force_b, torque_b, inertia, inv_inertia, mass, mu,
             gravity_gradient, dt):
    """Single RK4 step. Returns updated (r, v, q, omega)."""
    dt_col = dt[:, None]  # (N,1)
    k1r, k1v, k1q, k1w = dynamics_rhs(r, v, q, omega, force_b, torque_b,
                                      inertia, inv_inertia, mass, mu,
                                      gravity_gradient)
    r2 = r + 0.5 * dt_col * k1r
    v2 = v + 0.5 * dt_col * k1v
    q2 = quat_normalize(q + 0.5 * dt_col * k1q)
    w2 = omega + 0.5 * dt_col * k1w
    k2r, k2v, k2q, k2w = dynamics_rhs(r2, v2, q2, w2, force_b, torque_b,
                                      inertia, inv_inertia, mass, mu,
                                      gravity_gradient)
    r3 = r + 0.5 * dt_col * k2r
    v3 = v + 0.5 * dt_col * k2v
    q3 = quat_normalize(q + 0.5 * dt_col * k2q)
    w3 = omega + 0.5 * dt_col * k2w
    k3r, k3v, k3q, k3w = dynamics_rhs(r3, v3, q3, w3, force_b, torque_b,
                                      inertia, inv_inertia, mass, mu,
                                      gravity_gradient)
    r4 = r + dt_col * k3r
    v4 = v + dt_col * k3v
    q4 = quat_normalize(q + dt_col * k3q)
    w4 = omega + dt_col * k3w
    k4r, k4v, k4q, k4w = dynamics_rhs(r4, v4, q4, w4, force_b, torque_b,
                                      inertia, inv_inertia, mass, mu,
                                      gravity_gradient)
    r_next = r + (dt_col / 6.0) * (k1r + 2 * k2r + 2 * k3r + k4r)
    v_next = v + (dt_col / 6.0) * (k1v + 2 * k2v + 2 * k3v + k4v)
    q_next = quat_normalize(q + (dt_col / 6.0) * (k1q + 2 * k2q + 2 * k3q + k4q))
    w_next = omega + (dt_col / 6.0) * (k1w + 2 * k2w + 2 * k3w + k4w)
    return r_next, v_next, q_next, w_next


# ===========================================================================
# Q-PD attitude controller
# ===========================================================================

def quatpd_step(q_current, omega, q_desired, mode, K_det, P_det, Ki_det,
                K_slew, P_slew, Ki_slew, K_track, P_track, Ki_track,
                inertia, dt, implicit_dt, implicit_track_only, integral):
    """Q-PD attitude controller, batched.
    mode: (N,) int (0=detumble,1=slew,2=track)
    Returns (torque_b: (N,3), integral: (N,3)).
    """
    N = q_current.shape[0]
    K = mx.where(mode == 0, mx.full((N,), K_det, dtype=mx.float32),
          mx.where(mode == 1, mx.full((N,), K_slew, dtype=mx.float32),
                   mx.full((N,), K_track, dtype=mx.float32)))
    P = mx.where(mode == 0, mx.full((N,), P_det, dtype=mx.float32),
          mx.where(mode == 1, mx.full((N,), P_slew, dtype=mx.float32),
                   mx.full((N,), P_track, dtype=mx.float32)))
    Ki = mx.where(mode == 0, mx.full((N,), Ki_det, dtype=mx.float32),
         mx.where(mode == 1, mx.full((N,), Ki_slew, dtype=mx.float32),
                  mx.full((N,), Ki_track, dtype=mx.float32)))

    e = quat_error_vec(q_desired, q_current)  # (N,3)
    dt_col = dt[:, None]
    integral = integral + e * dt_col
    integral = mx.clip(integral, -0.5, 0.5)

    implicit_dt_arr = mx.full((N,), 1.0 if implicit_dt else 0.0, dtype=mx.float32) > 0.5
    implicit_track_only_arr = mx.full((N,), 1.0 if implicit_track_only else 0.0, dtype=mx.float32) > 0.5
    implicit_allowed = implicit_dt_arr & (~implicit_track_only_arr | (mode == 2))

    D = mx.where(
        implicit_allowed[:, None] & (dt_col > 0) & (inertia > 0),
        1.0 + dt_col * P[:, None] / inertia + 0.5 * dt_col * dt_col * K[:, None] / inertia,
        mx.ones((N, 3), dtype=mx.float32)
    )
    Ke = K[:, None] / D
    Pe = (P[:, None] + 0.5 * dt_col * K[:, None]) / D
    Kie = Ki[:, None] / D

    torque_b = -Ke * e - Pe * omega - Kie * integral
    return torque_b, integral


# ===========================================================================
# Thruster allocation (pseudo-inverse with saturation)
# ===========================================================================

def thruster_allocate_pinv(b, tmax):
    """b: (N, 6) desired wrench [F; T]. Returns u: (N, 12) throttle."""
    N = b.shape[0]
    u = mx.einsum('jk,nk->nj', _PINV, b)  # (N, 12)
    u = mx.maximum(u, 0.0)
    tmax_b = mx.broadcast_to(mx.array(THRUSTER_TMAX_N, dtype=mx.float32)[None, :], (N, N_THRUSTERS))
    scale = mx.ones((N, 1), dtype=mx.float32)
    for i in range(N_THRUSTERS):
        exceed = u[:, i] > tmax_b[:, i]
        ratios = tmax_b[:, i] / mx.clip(u[:, i], 1e-12, None)
        scale = mx.minimum(scale, mx.where(exceed[:, None], ratios[:, None], mx.ones((N, 1), dtype=mx.float32)))
    u = u * scale
    u = mx.clip(u, 0.0, tmax_b)
    return u


# ===========================================================================
# Mission sequencer (detumble -> slew -> track)
# ===========================================================================

def mission_step(q, omega, q_sun, phase, phase_time,
                 detumble_rate_tol, detumble_time_min,
                 slew_angle_tol, slew_rate_tol, dt):
    """Mission phase FSM, batched.
    Returns (new_phase, new_phase_time, q_desired, ctrl_mode).
    """
    N = q.shape[0]
    phase_time = phase_time + dt
    rate = mx.sqrt(mx.sum(omega * omega, axis=-1))  # (N,)

    qerr = quat_mul(mx.broadcast_to(mx.array(SLEW_QUAT, dtype=mx.float32)[None, :], (N, 4)),
                    quat_conj(q))
    qerr_s = qerr[..., 3]
    flip = qerr_s < 0
    qerr = mx.where(flip[:, None], -qerr, qerr)
    qerr_vec_norm = mx.sqrt(mx.sum(qerr[..., :3] ** 2, axis=-1))
    ang_err = 2.0 * mx.arctan2(qerr_vec_norm, mx.abs(qerr_s))  # (N,)

    new_phase = phase.copy() if hasattr(phase, 'copy') else mx.array(phase)
    new_phase_time = phase_time.copy() if hasattr(phase_time, 'copy') else mx.array(phase_time)

    det_to_slew = (phase == PHASE_DETUMBLE) & (rate < detumble_rate_tol) & (phase_time > detumble_time_min)
    new_phase = mx.where(det_to_slew, mx.full((N,), PHASE_SLEW, dtype=mx.int32), new_phase)
    new_phase_time = mx.where(det_to_slew, mx.zeros((N,), dtype=mx.float32), new_phase_time)

    slew_to_track = (phase == PHASE_SLEW) & (ang_err < slew_angle_tol) & (rate < slew_rate_tol)
    new_phase = mx.where(slew_to_track, mx.full((N,), PHASE_TRACK, dtype=mx.int32), new_phase)
    new_phase_time = mx.where(slew_to_track, mx.zeros((N,), dtype=mx.float32), new_phase_time)

    q_det = mx.zeros((N, 4), dtype=mx.float32)
    q_det = q_det.at[:, 3].add(mx.ones((N,), dtype=mx.float32))
    cond_det = (phase == PHASE_DETUMBLE)[:, None]
    cond_slew = (phase == PHASE_SLEW)[:, None]
    q_desired = mx.where(cond_det, q_det,
                  mx.where(cond_slew,
                           mx.broadcast_to(mx.array(SLEW_QUAT, dtype=mx.float32)[None, :], (N, 4)),
                           q_sun))
    ctrl_mode = phase
    return new_phase, new_phase_time, q_desired, ctrl_mode


# ===========================================================================
# Sensor models
# ===========================================================================

def star_tracker_measure(q_true, sigma, dropout_prob):
    """Star tracker attitude measurement: q_meas = q_true * noise, with dropout."""
    N = q_true.shape[0]
    rv = mx.random.normal(shape=(N, 3)) * sigma
    rv_norm = mx.sqrt(mx.sum(rv * rv, axis=-1))
    angle = rv_norm
    axis = mx.where((rv_norm > 1e-12)[:, None], rv / mx.clip(rv_norm, 1e-12, None)[:, None],
                    mx.zeros((N, 3), dtype=mx.float32))
    s = mx.sin(angle / 2)
    c = mx.cos(angle / 2)
    dq = mx.stack([axis[:, 0] * s, axis[:, 1] * s, axis[:, 2] * s, c], axis=-1)
    dq = quat_normalize(dq)
    q_meas = quat_mul(q_true, dq)
    valid = mx.random.uniform(shape=(N,)) > dropout_prob
    return q_meas, valid


def imu_measure(omega_true, bias_true, sigma):
    """IMU rate measurement: omega_meas = omega_true + bias + noise."""
    noise = mx.random.normal(shape=omega_true.shape) * sigma
    return omega_true + bias_true + noise


# ===========================================================================
# QRAUKF estimator (batched, simplified EKF-like)
# ===========================================================================

def qraukf_init(N, q0, p0_att, p0_bias, p0_rate, dtype=mx.float32):
    q_hat = mx.broadcast_to(mx.array(q0, dtype=dtype)[None, :], (N, 4))
    b_hat = mx.zeros((N, 3), dtype=dtype)
    P_att = mx.broadcast_to(mx.eye(3, dtype=dtype) * p0_att, (N, 3, 3))
    P_slow = mx.broadcast_to(mx.eye(3, dtype=dtype) * p0_bias, (N, 3, 3))
    P_cross = mx.zeros((N, 3, 3), dtype=dtype)
    return q_hat, b_hat, P_att, P_slow, P_cross


def qraukf_step(q_hat, b_hat, P_att, P_slow, P_cross, q_meas, omega_meas,
                dt, alpha, beta, kappa, gamma, q_obs, q_gyro, q_bias,
                gate_sigma, huber_delta, rho, r_min, r_max, q_factor_min,
                q_factor_max, q_factor, r_diag, rate_source, omega_nom,
                inertia, r_rate):
    """One QRAUKF update+predict step, batched."""
    N = q_hat.shape[0]
    qe = quat_mul(q_meas, quat_conj(q_hat))  # (N,4)
    qe_s = qe[..., 3]
    flip = qe_s < 0
    qe = mx.where(flip[:, None], -qe, qe)
    z = 2.0 * qe[..., :3]  # (N,3)

    S = P_att + mx.broadcast_to(mx.eye(3, dtype=mx.float32) * q_obs, (N, 3, 3))
    S_inv = inv3x3_batched(S)
    nis = mx.einsum('ni,nij,nj->n', z, S_inv, z)  # (N,)

    nis_sqrt = mx.sqrt(nis)
    huber_w = mx.minimum(mx.ones_like(nis), huber_delta / mx.clip(nis_sqrt, 1e-12, None))
    R_eff = mx.broadcast_to(mx.eye(3, dtype=mx.float32) * q_obs, (N, 3, 3)) / mx.clip(huber_w, 1e-6, None)[:, None, None]
    S_eff = P_att + R_eff
    S_eff_inv = inv3x3_batched(S_eff)

    K = mx.einsum('nij,njk->nik', P_att, S_eff_inv)  # (N,3,3)
    dtheta = -mx.einsum('nij,nj->ni', K, z)  # (N,3)
    dq_corr = mx.stack([
        -0.5 * dtheta[:, 0], -0.5 * dtheta[:, 1], -0.5 * dtheta[:, 2],
        mx.ones((N,), dtype=mx.float32),
    ], axis=-1)
    dq_corr = quat_normalize(dq_corr)
    q_hat = quat_normalize(quat_mul(q_hat, dq_corr))

    I3 = mx.broadcast_to(mx.eye(3, dtype=mx.float32), (N, 3, 3))
    P_att = mx.einsum('nij,njk->nik', I3 - mx.einsum('nij,njk->nik', K, I3), P_att)
    P_att = 0.5 * (P_att + mx.transpose(P_att, axes=(0, 2, 1)))

    dt_col = dt[:, None, None]
    Q_att = mx.eye(3, dtype=mx.float32)[None, :, :] * (q_gyro * dt_col)
    Q_slow = mx.eye(3, dtype=mx.float32)[None, :, :] * (q_bias * dt_col)
    P_att = P_att + Q_att
    P_slow = P_slow + Q_slow

    zz = z * z
    S0_diag = mx.diagonal(P_att, axis1=1, axis2=2)
    r_new = (1 - rho) * r_diag + rho * (zz + S0_diag)
    r_diag = mx.clip(r_new, r_min, r_max)

    q_factor_new = (1 - rho) * q_factor + rho * nis / 3.0
    q_factor = mx.clip(q_factor_new, q_factor_min, q_factor_max)

    qe_err = quat_mul(q_meas, quat_conj(q_hat))
    qe_err_s = qe_err[..., 3]
    flip_e = qe_err_s < 0
    qe_err = mx.where(flip_e[:, None], -qe_err, qe_err)
    est_err = 2.0 * mx.arctan2(mx.sqrt(mx.sum(qe_err[..., :3]**2, axis=-1)),
                               mx.abs(qe_err_s))  # (N,)

    return q_hat, b_hat, P_att, P_slow, P_cross, nis, est_err, r_diag, q_factor


# ===========================================================================
# Compiled physics step for mx.compile
# ===========================================================================

def _step_arrays(t, r, v, q, omega, q_hat, b_hat, P_att, P_slow, P_cross,
                 phase, phase_time, integral,
                 force_b, torque_b,
                 inertia, inv_inertia, mass, mu,
                 q_meas, omega_meas,
                 dt, alpha, beta, kappa, gamma, q_obs, q_gyro, q_bias,
                 gate_sigma, huber_delta, rho, r_min, r_max, q_factor_min,
                 q_factor_max, q_factor, r_diag,
                 detumble_rate_tol, detumble_time_min,
                 slew_angle_tol, slew_rate_tol,
                 q_slew, q_sun,
                 K_det, P_det, Ki_det, K_slew, P_slew, Ki_slew,
                 K_track, P_track, Ki_track,
                 implicit_dt, implicit_track_only,
                 gravity_gradient, use_estimator,
                 rate_source, omega_nom, r_rate,
                 est_track_only):
    """Flat physics + control step for mx.compile."""
    N = r.shape[0]

    # Mission sequencer
    phase_new, phase_time_new, q_desired, ctrl_mode = mission_step(
        q, omega, q_sun, phase, phase_time,
        detumble_rate_tol, detumble_time_min,
        slew_angle_tol, slew_rate_tol, dt)

    # Controller
    torque_b_new, integral_new = quatpd_step(
        q, omega, q_desired, ctrl_mode,
        mx.full((N,), K_det, dtype=mx.float32),
        mx.full((N,), P_det, dtype=mx.float32),
        mx.full((N,), Ki_det, dtype=mx.float32),
        mx.full((N,), K_slew, dtype=mx.float32),
        mx.full((N,), P_slew, dtype=mx.float32),
        mx.full((N,), Ki_slew, dtype=mx.float32),
        mx.full((N,), K_track, dtype=mx.float32),
        mx.full((N,), P_track, dtype=mx.float32),
        mx.full((N,), Ki_track, dtype=mx.float32),
        inertia, dt, implicit_dt, implicit_track_only, integral)

    # Thruster allocation
    Fdes = mx.zeros((N, 3), dtype=mx.float32)
    Tdes = torque_b_new
    b_wrench = mx.concatenate([Fdes, Tdes], axis=-1)  # (N, 6)
    u = thruster_allocate_pinv(b_wrench, THRUSTER_TMAX_N)
    dir_n = mx.array(THRUSTER_DIR_M, dtype=mx.float32)
    force_b_new = mx.einsum('ni,ij->nj', u, dir_n)  # (N,3)
    torque_b_final = mx.einsum('ni,ij->nj', u, _TORQUE_MATRIX)  # (N,3)

    # Plant advance (RK4)
    r_new, v_new, q_new, omega_new = rk4_step(
        r, v, q, omega, force_b_new, torque_b_final,
        inertia, inv_inertia, mass, mu, True, dt)

    # Estimator (QRAUKF)
    if use_estimator:
        (q_hat_new, b_hat_new, P_att_new, P_slow_new, P_cross_new,
         nis, est_err, r_diag_new, q_factor_new) = qraukf_step(
            q_hat, b_hat, P_att, P_slow, P_cross,
            q_meas, omega_meas, dt,
            alpha, beta, kappa, gamma, q_obs, q_gyro, q_bias,
            gate_sigma, huber_delta, rho, r_min, r_max,
            q_factor_min, q_factor_max, q_factor, r_diag,
            rate_source, omega_nom, inertia, r_rate)
    else:
        q_hat_new, b_hat_new = q_hat, b_hat
        P_att_new, P_slow_new, P_cross_new = P_att, P_slow, P_cross
        nis = mx.zeros((N,), dtype=mx.float32)
        est_err = mx.zeros((N,), dtype=mx.float32)
        r_diag_new = r_diag
        q_factor_new = q_factor

    return (t + dt, r_new, v_new, q_new, omega_new,
            q_hat_new, b_hat_new, P_att_new, P_slow_new, P_cross_new,
            phase_new, phase_time_new, integral_new,
            force_b_new, torque_b_final,
            r_diag_new, q_factor_new, nis, est_err)


# ===========================================================================
# Dispersion (per-run initial conditions), SI units (meters, m/s)
# ===========================================================================

def dispersion_draw(seed, run, N, disp_r_m, disp_v_mps):
    """White Gaussian draws per run for dispersion.
    Returns: d_mass (N,), d_inertia (N,3), d_tip (N,3),
             d_q0 (N,4), d_r0 (N,3), d_v0 (N,3),
             d_tmax (N,12), d_st_sigma (N,)
    """
    rng = np.random.default_rng(seed + run)
    d_mass = rng.normal(1.0, 0.01, N).astype(np.float32)
    d_inertia = rng.normal(1.0, 0.01, (N, 3)).astype(np.float32)
    d_tip = rng.normal(0.0, 0.005, (N, 3)).astype(np.float32)
    d_q0 = np.zeros((N, 4), dtype=np.float32)
    d_q0[:, 3] = 1.0
    d_r0 = rng.normal(0.0, disp_r_m, (N, 3)).astype(np.float32)  # meters
    d_v0 = rng.normal(0.0, disp_v_mps, (N, 3)).astype(np.float32)  # m/s
    d_tmax = rng.normal(1.0, 0.05, (N, N_THRUSTERS)).astype(np.float32)
    d_st_sigma = rng.normal(1.0, 0.05, N).astype(np.float32)
    return (mx.array(d_mass), mx.array(d_inertia), mx.array(d_tip),
            mx.array(d_q0), mx.array(d_r0), mx.array(d_v0),
            mx.array(d_tmax), mx.array(d_st_sigma))


compiled_physics_step = mx.compile(_step_arrays)
