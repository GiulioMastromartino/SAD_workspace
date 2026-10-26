"""Quantify the fuel accounting of the three allocation models.

  mode 0 (closed loop, thruster_mode 0): pseudo-inverse (min-L2) over 12 jets
  mode 2 (closed loop, thruster_mode 2): per-axis pairs
  heyoka (optimizer's embedded track)  : smooth per-axis pairs, but the model
                                         only knows ONE force per axis pair

Geometry and directions come from core/config.py, which is the same layout the
C++ kernel uses.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
import numpy as np
from SAD_Project.core import config as C

POS, DIR, TMAX = C.THRUSTER_POS, C.THRUSTER_DIR, C.THRUSTER_TMAX
n = len(POS)
tau_i = np.cross(POS, DIR)          # moment arm vector per thruster
A = np.zeros((6, n))
for i in range(n):
    A[0:3, i] = DIR[i]
    A[3:6, i] = tau_i[i]

ISP, G0 = C.ISP_JET, C.G0
fuel_per_thrust = 1.0 / (ISP * G0)   # kg per N*s


def l1_mode0(b):
    u = A.T @ np.linalg.solve(A @ A.T, b)
    return np.abs(u).sum()


def l1_mode2(cmd):
    """Per-axis pair allocation, as written in sad_single_run.cpp."""
    # positive/negative pair per axis, and the denominator (2*span) in the source
    pairs = {'X': ([8, 11], [9, 10], 0.60),
             'Y': ([4, 7],  [5, 6],  0.20),
             'Z': ([0, 3],  [1, 2],  0.40)}
    u = np.zeros(n)
    for k, (ax, col) in enumerate((('X', 0), ('Y', 1), ('Z', 2))):
        t = cmd[col]
        s = np.sqrt(t * t + 1e-12)
        fpos = (s + t) / pairs[ax][2]
        fneg = (s - t) / pairs[ax][2]
        for i in pairs[ax][0]:
            u[i] = fpos
        for i in pairs[ax][1]:
            u[i] = fneg
    return u


def l1_mode2_real(cmd):
    """Same commands, but the thrusters actually produce the torque."""
    u = l1_mode2(cmd)
    return u


print('per-thruster moment arm vectors (tau_i = pos_i x dir_i):')
for i in range(n):
    print(f'  T{i:2d}  tau = {np.round(tau_i[i], 4)}')

print()
print('=== torque actually produced by mode 2 (should equal the command) ===')
for cmd in ([0.0, 0.0, 0.1], [0.02, -0.03, 0.01]):
    u = l1_mode2(cmd)
    produced = np.sum(u[:, None] * tau_i, axis=0)
    print(f'  cmd={cmd} -> produced torque={np.round(produced, 6)}  '
          f'sum|u|={np.abs(u).sum():.5f} N')

print()
print('=== L1 thrust (=> fuel) for a pure-axis command of 1e-4 Nm ===')
for name, b, cmd in (
        ('Tx', np.array([0, 0, 0, 1e-4, 0, 0]), np.array([1e-4, 0, 0])),
        ('Ty', np.array([0, 0, 0, 0, 1e-4, 0]), np.array([0, 1e-4, 0])),
        ('Tz', np.array([0, 0, 0, 0, 0, 1e-4]), np.array([0, 0, 1e-4]))):
    l0 = l1_mode0(b)
    l2 = np.abs(l1_mode2(cmd)).sum()
    # heyoka model: one force per axis pair, charged as if a single thruster
    pairs = {'X': 0.60, 'Y': 0.20, 'Z': 0.40}
    lh = 0.0
    for k, (ax, col) in enumerate((('X', 0), ('Y', 1), ('Z', 2))):
        t = cmd[col]
        s = np.sqrt(t * t + 1e-12)
        lh += (s + t) / pairs[ax] + (s - t) / pairs[ax]
    print(f'  {name}: mode0(pseudo-inv)={l0:.6e} N   mode2(pair)={l2:.6e} N   '
          f'heyoka-charged={lh:.6e} N   heyoka/real={lh/l2:.3f}')

print()
print('=== fuel over the 2-orbit track phase (7450 s) at 1e-4 Nm ===')
T = 7450.0
for name, b, cmd in (
        ('Tx', np.array([0, 0, 0, 1e-4, 0, 0]), np.array([1e-4, 0, 0])),
        ('Ty', np.array([0, 0, 0, 0, 1e-4, 0]), np.array([0, 1e-4, 0])),
        ('Tz', np.array([0, 0, 0, 0, 0, 1e-4]), np.array([0, 0, 1e-4]))):
    l0 = l1_mode0(b) * T * fuel_per_thrust
    l2 = np.abs(l1_mode2(cmd)).sum() * T * fuel_per_thrust
    pairs = {'X': 0.60, 'Y': 0.20, 'Z': 0.40}
    lh = 0.0
    for ax, col in (('X', 0), ('Y', 1), ('Z', 2)):
        t = cmd[col]
        s = np.sqrt(t * t + 1e-12)
        lh += (s + t) / pairs[ax] + (s - t) / pairs[ax]
    lh *= T * fuel_per_thrust
    print(f'  {name}: fuel mode0={l0:.4e} kg  mode2(real)={l2:.4e} kg  '
          f'heyoka-charges={lh:.4e} kg   (heyoka / real = {lh/l2:.3f})')
