"""Fuel accounting of the embedded (Heyoka) track model vs the closed loop.

The embedded model charges ONE jet per axis pair:
    fuel_dot = (Fpos_x + Fneg_x + Fpos_y + Fneg_y + Fpos_z + Fneg_z) / (isp*g0)
but the geometry has TWO jets in every pair (e.g. jets 8 and 11 both fire at
Fpos_x), so the real thruster propellant flow is twice that.

thruster_mode 2 (the smooth pair allocator in the closed loop) uses exactly the
same pair formula as the embedded model, so it is the apples-to-apples
reference for the same torque profile.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'python'))
import numpy as np
import sad_py
from SAD_Project.optimization.objective import build_batch_params
from SAD_Project.optimization.params import DEFAULTS

theta = np.array(DEFAULTS, float)

def run(n=8, seed=42, **over):
    bp, _ = build_batch_params(theta, disperse=True, timing=False)
    for k, v in over.items():
        setattr(bp, k, v)
    res = sad_py.run_mission_batch(n, seed, bp)
    return {k: np.asarray(res[k], dtype=float) for k in
            ('fuel_used', 'final_rate', 'box_max', 'track_ang_max', 'reached_track', 'failed')}

cases = {
    'embedded track (optimizer path)': dict(track_embedded=True, thruster_mode=0),
    'closed loop, mode 0 (pseudo-inv + clamp)': dict(track_embedded=False, thruster_mode=0),
    'closed loop, mode 2 (smooth pair)': dict(track_embedded=False, thruster_mode=2),
}
out = {}
for tag, kw in cases.items():
    r = run(**kw)
    out[tag] = r
    print(f'{tag}')
    print(f'    fuel mean      = {r["fuel_used"].mean():.6e} kg')
    print(f'    track_ang_max  = {r["track_ang_max"].mean():.4f} deg')
    print(f'    final_rate     = {r["final_rate"].mean():.4e} rad/s')
    print(f'    failed         = {int(r["failed"].sum())}/{len(r["failed"])}')
print()

fe = out['embedded track (optimizer path)']['fuel_used'].mean()
f0 = out['closed loop, mode 0 (pseudo-inv + clamp)']['fuel_used'].mean()
f2 = out['closed loop, mode 2 (smooth pair)']['fuel_used'].mean()
print('=== track-phase fuel (settle-phase fuel is identical in all three) ===')
print(f'  embedded                : {fe:.6e} kg')
print(f'  closed loop mode 0      : {f0:.6e} kg')
print(f'  closed loop mode 2      : {f2:.6e} kg')
print(f'  mode2 / embedded        : {f2/fe:.4f}   (2.0 => the embedded model under-counts fuel by 2x)')
print(f'  mode0 / embedded        : {f0/fe:.4f}')
print()
print('  (mode 0 wastes half the jets AND half the torque, so it burns about')
print('   the same propellant as the embedded model while delivering half the')
print('   torque -- the two errors do not cancel in the attitude KPI.)')
print()

# how much thrust does the track phase actually ask for?  Is the per-jet
# tmax (0.5 N) anywhere near binding?
TRACK_DUR = 2 * 2*np.pi*np.sqrt((6978137.0)**3 / 3.986004418e14)
ISP, G0 = 220.0, 9.80665
print('=== implied per-jet force in the track phase ===')
for tag, f in (('embedded', fe), ('closed loop mode 2', f2)):
    # fuel = thrust_total * t / (isp*g0) -> thrust_total = fuel*isp*g0/t
    # the track phase is TRACK_DUR long; the settle phase is ~5 s
    th_total = f * ISP * G0 / TRACK_DUR
    print(f'  {tag:18s}: mean total thrust over the track phase = {th_total:.3e} N')
    print(f'                     -> per jet (2 per axis pair, 3 axes) ~ {th_total/6:.3e} N'
          f'   (tmax = 0.5 N)')
