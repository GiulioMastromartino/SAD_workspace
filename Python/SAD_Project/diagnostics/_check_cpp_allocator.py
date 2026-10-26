"""End-to-end check of the production C++ thruster allocator.

Calls sad_py.thruster_allocate / thruster_allocate_cached directly and
recomputes the force and torque the jets actually produce, so the delivered
authority can be compared with the requested one.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'python'))
import numpy as np
import sad_py
from SAD_Project.core import config as C


def make_params():
    tp = sad_py.ThrusterParams()
    tp.n = len(C.THRUSTER_POS)
    tp.pos = [list(p) for p in C.THRUSTER_POS]
    tp.dir = [list(d) for d in C.THRUSTER_DIR]
    tp.tmax = list(C.THRUSTER_TMAX)
    tp.isp = C.ISP_JET
    tp.g0 = C.G0
    return tp


tp = make_params()
POS = np.array(C.THRUSTER_POS)
DIR = np.array(C.THRUSTER_DIR)
TAU = np.cross(POS, DIR)


def delivered(u):
    u = np.asarray(u, dtype=float)
    f = (u[:, None] * DIR).sum(axis=0)
    t = (u[:, None] * TAU).sum(axis=0)
    return f, t


def report(tag, u, cmd):
    f, t = delivered(u)
    print(f'  {tag}')
    print(f'    u        = {np.round(np.asarray(u, dtype=float), 7)}')
    print(f'    torque   = {np.round(t, 9)}')
    print(f'    command  = {np.round(cmd, 9)}')
    with np.errstate(divide='ignore', invalid='ignore'):
        ratio = np.where(np.abs(cmd) > 0, t / np.where(np.abs(cmd) > 0, cmd, 1), np.nan)
    print(f'    delivered/commanded = {np.round(ratio, 4)}')
    print(f'    net force (N) = {np.round(f, 9)}')
    return t


print('=== legacy JacobiSVD path (thruster_allocate) ===')
for name, cmd in (('Tx', np.array([1e-4, 0.0, 0.0])),
                  ('Ty', np.array([0.0, 1e-4, 0.0])),
                  ('Tz', np.array([0.0, 0.0, 1e-4])),
                  ('mixed', np.array([5e-5, -3e-5, 2e-5]))):
    u = sad_py.thruster_allocate(tp, [0.0, 0.0, 0.0], list(cmd))
    report(name, u, cmd)

print()
print('=== production cached path (thruster_allocate_cached) ===')
alloc = sad_py.ThrusterAllocator()
sad_py.thruster_allocator_init(alloc, tp)
for name, cmd in (('Tx', np.array([1e-4, 0.0, 0.0])),
                  ('Ty', np.array([0.0, 1e-4, 0.0])),
                  ('Tz', np.array([0.0, 0.0, 1e-4])),
                  ('mixed', np.array([5e-5, -3e-5, 2e-5]))):
    u = sad_py.thruster_allocate_cached(alloc, tp, [0.0, 0.0, 0.0], list(cmd))
    report(name, u, cmd)

print()
print('=== what the smooth pair model (embedded Heyoka track) delivers ===')
print('  it declares torque = tau_cmd exactly, and the per-jet force has no')
print('  tmax limit:')
for name, cmd, span, arm in (('Tx', 1e-4, 0.30, 0.15), ('Ty', 1e-4, 0.10, 0.05),
                              ('Tz', 1e-4, 0.20, 0.10)):
    s = np.sqrt(cmd ** 2 + 1e-12)
    fpos = (s + cmd) / (2 * span)
    per_jet_force = fpos
    print(f'    {name}: cmd={cmd} -> per-jet {per_jet_force:.6f} N, '
          f'delivered torque = {cmd} (100%), '
          f'per-jet vs tmax {C.THRUSTER_TMAX[0]} N: '
          f'{"OVER" if per_jet_force > C.THRUSTER_TMAX[0] else "ok"}')
