"""What torque does the closed-loop allocator actually deliver?

thruster_allocate() solves min-||u|| subject to A u = b with a JacobiSVD, then
clamp_scale_copy() clamps every negative entry to zero (a jet can only push
along its own axis) and rescales if any jet exceeds tmax.

A jet's moment arm has a sign (tau_i = pos_i x dir_i), so the unconstrained
min-norm solution is allowed to use negative thrusts; clamping them away
changes the delivered torque.  This script quantifies the loss, and compares
it with the smooth pair model the embedded Heyoka track uses.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
import numpy as np
from SAD_Project.core import config as C

POS, DIR, TMAX = C.THRUSTER_POS, C.THRUSTER_DIR, C.THRUSTER_TMAX
n = len(POS)
tau_i = np.cross(POS, DIR)
A = np.zeros((6, n))
for i in range(n):
    A[0:3, i] = DIR[i]
    A[3:6, i] = tau_i[i]


def clamp_scale(u, tmax):
    u = np.array(u, dtype=float)
    u[u < 0] = 0.0
    scale = 1.0
    for i in range(n):
        if u[i] > 1e-12 and u[i] > tmax[i]:
            scale = min(scale, tmax[i] / u[i])
    if scale < 1.0:
        u = u * scale
    return np.clip(u, 0.0, tmax)


def delivered(u):
    """Force and torque actually produced by the jets."""
    f = (u[:, None] * DIR).sum(axis=0)
    t = (u[:, None] * tau_i).sum(axis=0)
    return f, t


def mode0(cmd, tmax=TMAX):
    b = np.zeros(6)
    b[3:6] = cmd
    u = A.T @ np.linalg.solve(A @ A.T, b)
    return u


print('=== single-axis commands: commanded vs delivered torque (mode 0) ===')
for name, cmd in (('Tx', np.array([1e-4, 0, 0])),
                  ('Ty', np.array([0, 1e-4, 0])),
                  ('Tz', np.array([0, 0, 1e-4])),
                  ('mixed', np.array([5e-5, -3e-5, 2e-5]))):
    u = mode0(cmd)
    u_c = clamp_scale(u, TMAX)
    f0, t0 = delivered(u_c)
    print(f'  {name:6s} cmd={cmd}')
    print(f'         min-norm u  = {np.round(u, 8)}')
    print(f'         clamped u   = {np.round(u_c, 8)}')
    print(f'         delivered torque = {np.round(t0, 8)}   '
          f'ratio to command = {np.round(t0 / cmd, 4)}')
    print(f'         net force (N)   = {np.round(f0, 8)}   '
          f'sum|u| = {u_c.sum():.6e}')

print()
print('=== saturation: at what torque does the allocator hit tmax? ===')
for name, col in (('Tx', 0), ('Ty', 1), ('Tz', 2)):
    cmd = np.zeros(3)
    cmd[col] = 1.0
    u = clamp_scale(mode0(cmd), TMAX)
    # scale down until nothing clips
    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        c = cmd * mid
        uu = clamp_scale(mode0(c), TMAX)
        if np.any(uu > 0) and np.allclose(uu, uu):
            lo = mid
        else:
            hi = mid
    print(f'  {name}: largest command with no clipping ~ {lo:.4f} Nm '
          f'(per-jet tmax = {TMAX[0]} N)')

print()
print('=== what the embedded Heyoka track model does ===')
print('  it declares torque = tau_cmd directly, and the pair force is')
print('  Fpos = (s+tau)/(2*span) with NO per-jet tmax limit:')
for ax, span, arm in (('X', 0.30, 0.15), ('Y', 0.10, 0.05), ('Z', 0.20, 0.10)):
    for tau_cmd in (0.05, 0.1):
        s = np.sqrt(tau_cmd ** 2 + 1e-12)
        fpos = (s + tau_cmd) / (2 * span)
        per_jet = fpos
        over = per_jet > TMAX[0]
        print(f'    {ax} cmd={tau_cmd:.2f} Nm -> per-jet force {per_jet:.3f} N '
              f'(tmax {TMAX[0]} N)  {"OVER LIMIT" if over else "ok"}')
