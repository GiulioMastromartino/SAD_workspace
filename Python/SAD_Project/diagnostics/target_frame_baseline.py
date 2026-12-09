"""Phase 0: freeze the current 6-run pointing baseline.

Writes ``results_diagnostics/target_frame/baseline/`` with:

* ``map.png``  - the existing PID-angle vs PID-distance map, same 6 seeds;
* ``metrics.json`` - per-pass ground p50/gp50/p95 and elevation statistics;
* a ``README.md`` index.

Nothing in the baseline is overwritten by later phases.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, '..')
sys.path.insert(0, os.path.join(HERE, '..', '..'))
sys.path.insert(0, os.path.join(HERE, '..', 'python'))

import SAD_Project.optimization.pointing_map as PM
from SAD_Project.optimization import bank_optimizer as B

BANK = os.path.join(ROOT, 'results_opt', 'bank_result_bank4_twohead_v2.json')
OUT = os.path.join(ROOT, 'results_diagnostics', 'target_frame', 'baseline')
SEED = 990000
RUNS = 6


def _bank_theta():
    d = json.load(open(BANK))
    return np.array([d['params'][n] for n in B.BP.space(4)[0]], float)


def _geometry(t, rv, keep, q):
    """Ground distance [m] and target elevation [deg] for every kept sample."""
    lat0 = float(PM.C.EARTH_TARGET_LAT_DEG)
    lon0 = float(PM.C.EARTH_TARGET_LON_DEG)
    T = PM.target_ecef()
    n0 = np.array([np.cos(np.radians(lat0)) * np.cos(np.radians(lon0)),
                   np.cos(np.radians(lat0)) * np.sin(np.radians(lon0)),
                   np.sin(np.radians(lat0))])
    g = []
    el = []
    for i in np.flatnonzero(keep):
        p = PM.ellipsoid_hit(rv[i], PM.body_x(q[i]))
        if p is not None:
            th = PM.OMEGA_E * t[i]
            ct, st = np.cos(th), np.sin(th)
            pe = np.array([ct * p[0] + st * p[1],
                           -st * p[0] + ct * p[1], p[2]])
            la, lo = PM.geodetic(pe)
            e, n = PM.enu_km(lat0, lon0, la, lo)
            g.append(float(np.hypot(e, n) * 1e3))
        # elevation of the spacecraft from the target
        th = PM.OMEGA_E * t[i]
        ct, st = np.cos(th), np.sin(th)
        pe_t = np.array([ct * T[0] - st * T[1], st * T[0] + ct * T[1], T[2]])
        up = np.array([ct * n0[0] - st * n0[1],
                       st * n0[0] + ct * n0[1], n0[2]])
        d = rv[i] - pe_t
        el.append(float(np.degrees(np.arcsin(
            np.clip(np.dot(d / np.linalg.norm(d), up), -1.0, 1.0)))))
    return np.asarray(g), np.asarray(el)


def main():
    os.makedirs(OUT, exist_ok=True)
    th = _bank_theta()
    metrics = {'branch': 'feat/target-frame-pointing',
               'seed': SEED, 'runs': RUNS,
               'config': {'two_heads': True, 'dt_s': 0.2, 'imu_model': 2,
                          'star_tracker_model': 2, 'ctrl_use_est': False,
                          'roll_avoid': True, 'maneuver_t0_s': 600.0,
                          'maneuver_t2_s': 6840.0,
                          'point_ground_cone_deg': float(PM.C.EARTH_POINT_CONE_DEG)},
               'cases': {}}
    for name, mode in [('pid_angle', 0), ('pid_distance', 1)]:
        per = {0: {'g': [], 'el': [], 'ang': []},
               1: {'g': [], 'el': [], 'ang': []}}
        for k in range(RUNS):
            t, q, rv, vis, keep = PM.run(
                th, dt=0.2, seed=SEED + k, ctrl_est=False, two=True, imu=2,
                maneuver_t0=600.0, maneuver_t2=6840.0, roll=True,
                variant='imu', error_mode=mode)
            _phase0_q = q
            lab, wins = PM.passes(t, vis)
            los = PM.los_unit(t, rv)
            for pr in range(2):
                sel = (lab == pr) & keep
                gg, ee = _geometry(t, rv, sel, q)
                ang = []
                for i in np.flatnonzero(sel):
                    bx = PM.body_x(q[i])
                    ang.append(np.degrees(np.arccos(
                        np.clip(float(np.dot(bx, los[i])), -1.0, 1.0))) * 3600.0)
                per[pr]['g'].extend(gg.tolist())
                per[pr]['el'].extend(ee.tolist())
                per[pr]['ang'].extend(ang)
        cases = {}
        for pr in range(2):
            g = np.asarray(per[pr]['g'])
            el = np.asarray(per[pr]['el'])
            an = np.asarray(per[pr]['ang'])
            cases[f'pass{pr + 1}'] = {
                'n': int(g.size),
                'ground_p50_m': float(np.percentile(g, 50)),
                'ground_p68_m': float(np.percentile(g, 68.3)),
                'ground_p95_m': float(np.percentile(g, 95.5)),
                'ground_rms_m': float(np.sqrt(np.mean(g * g))),
                'angle_p50_as': float(np.percentile(an, 50)),
                'elevation_min_deg': float(np.min(el)),
                'elevation_p5_deg': float(np.percentile(el, 5)),
                'elevation_p50_deg': float(np.percentile(el, 50)),
                'elevation_p95_deg': float(np.percentile(el, 95)),
            }
        metrics['cases'][name] = cases

    with open(os.path.join(OUT, 'metrics.json'), 'w') as f:
        json.dump(metrics, f, indent=2)

    # Re-run the exact map and write it into the frozen baseline directory.
    PM.maneuver_pid_distance_figure(
        th, RUNS, SEED, t0=600.0, t2=6840.0,
        out=os.path.join(OUT, 'map.png'))

    with open(os.path.join(OUT, 'README.md'), 'w') as f:
        f.write('# Target-frame pointing baseline (Phase 0)\n\n'
                'Frozen from `feat/target-frame-pointing` at seed 990000, '
                '6 runs, truth PID, two heads, DMU41-02, roll 90 deg, '
                'calibration blocks at 600/6840 s.\n\n'
                '- `metrics.json` - per-pass ground p50/p68/p95/RMS and '
                'elevation percentiles for PID angle and PID distance.\n'
                '- `map.png` - the matching 2x2 ground map.\n\n'
                'Later phases write to sibling directories; these files are '
                'not overwritten.\n')
    print('baseline written:', OUT)


if __name__ == '__main__':
    main()