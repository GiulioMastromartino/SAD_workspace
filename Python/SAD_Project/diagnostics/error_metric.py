"""One rotation-error metric for every comparison in the pointing study.

The project's C++ `quat_to_rotvec` returns the vector part (theta/2) of the
error quaternion; the DCM/boresight differences are rotation angles.  Mixing
the two produced the inconsistent 5.07" / 12.5" / 0.15" numbers.  This module
defines a single metric -- the rotation angle

    theta = 2 * asin(|vec(conj(q1) (x) q2)|)

with the Hamilton product and scalar-last quaternions (the SAD Vec4 layout),
plus the cross-LOS projection of a rotation.  Every per-head, average,
differential, estimate and cross-LOS number must use these functions.
"""
import numpy as np


def quat_mul(a, b):
    """Hamilton product, scalar-last (w = index 3)."""
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    v = np.array([
        a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
        a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
        a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
        a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2],
    ])
    return v


def quat_conj(q):
    q = np.asarray(q, float)
    return np.array([-q[0], -q[1], -q[2], q[3]])


def rotation_angle(q1, q2):
    """Angle [rad] of the rotation taking q1 to q2 (0 .. pi)."""
    qe = quat_mul(quat_conj(q1), q2)
    if qe[3] < 0.0:
        qe = -qe
    v = np.linalg.norm(qe[:3])
    return 2.0 * np.arcsin(np.clip(v, 0.0, 1.0))


def rotvec(q1, q2):
    """Axis-angle vector [rad] of the rotation taking q1 to q2 (body frame)."""
    qe = quat_mul(quat_conj(q1), q2)
    if qe[3] < 0.0:
        qe = -qe
    v = qe[:3]
    n = np.linalg.norm(v)
    if n < 1e-15:
        return np.zeros(3)
    ang = 2.0 * np.arcsin(np.clip(n, 0.0, 1.0))
    return v / n * ang


def cross_los_angle(q_true, q_est, los):
    """Boresight difference (rad) projected onto the plane perpendicular to
    the LOS: the pointing-relevant part of the estimate error."""
    rv = rotvec(q_true, q_est)
    # the rotation moves the boresight x by rv x x; keep the sky-plane part
    d = np.cross(rv, np.array([1.0, 0.0, 0.0]))
    los = np.asarray(los, float)
    d = d - np.dot(d, los) * los
    return np.linalg.norm(d)