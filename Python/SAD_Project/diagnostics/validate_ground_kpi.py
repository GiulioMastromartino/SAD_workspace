"""Validate the C++ online ground-distance KPI against the Python map helper.

Runs one deterministic mission twice (PID angle and PID distance, truth
control), reads ``point_ground_*`` from the C++ batch result, and recomputes
the same WGS84 intercept distances from the recorded history with the
``pointing_map`` Python functions.  Writes the absolute differences to
``results_diagnostics/ground_kpi_validation.json``.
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

import sad_py
import SAD_Project.optimization.pointing_map as PM
from SAD_Project.optimization import bank_optimizer as B

OUT = os.path.join(ROOT, 'results_diagnostics', 'ground_kpi_validation.json')
BANK = os.path.join(ROOT, 'results_opt', 'bank_result_bank4_twohead_v2.json')


def make_bp(error_mode, seed=990000):
    d = json.load(open(BANK))
    th = np.array([d['params'][n] for n in B.BP.space(4)[0]], float)
    bp = B._bp(th, 4, True)
    bp.track_dt = 0.2
    bp.ctrl_use_est = False
    bp.ctrl_predict = False
    bp.imu_model = 2
    bp.star_tracker_model = 2
    bp.st_mount_cant_deg = 53.5
    bp.st_mount_azim_deg = 145.0
    bp.st_secondary = 2
    bp.st2_mount_cant_deg = 100.0
    bp.st2_mount_azim_deg = 180.0
    bp.qraukf_n_st_heads = 2
    bp.est_bank_n = 4
    bp.point_roll_avoid = True
    bp.point_roll_max_deg = 90.0
    bp.point_roll_rate_deg_s = 2.0
    bp.maneuver_t0_s = 600.0
    bp.maneuver_t2_s = 6840.0
    bp.point_ground_cone_deg = float(PM.C.EARTH_POINT_CONE_DEG)
    bp.point_error_mode = int(error_mode)
    bp.record_history = True
    return bp


def python_ground(r, cone_deg):
    t = np.array(r['hist_t'])
    rv = np.array(r['hist_r']).reshape(-1, 3)
    q = np.array(r['hist_q']).reshape(-1, 4)
    vis = np.array(r['hist_point_vis']) > 0.5
    ang = np.array(r['hist_point_ang_deg'])
    lat0 = float(PM.C.EARTH_TARGET_LAT_DEG)
    lon0 = float(PM.C.EARTH_TARGET_LON_DEG)
    g = []
    for i in np.flatnonzero(vis & (ang <= cone_deg)):
        p = PM.ellipsoid_hit(rv[i], PM.body_x(q[i]))
        if p is None:
            continue
        th = PM.OMEGA_E * t[i]
        ct, st = np.cos(th), np.sin(th)
        pe = np.array([ct * p[0] + st * p[1],
                       -st * p[0] + ct * p[1], p[2]])
        la, lo = PM.geodetic(pe)
        e, n = PM.enu_km(lat0, lon0, la, lo)
        g.append(np.hypot(e, n) * 1e3)
    return np.asarray(g)


def main():
    out = {'bank': os.path.relpath(BANK, ROOT), 'seed': 990000,
           'cone_deg': float(PM.C.EARTH_POINT_CONE_DEG), 'cases': {}}
    for name, mode in [('angle_truth', 0), ('distance_truth', 1)]:
        bp = make_bp(mode)
        r = sad_py.run_mission_batch(1, 990000, bp)
        g = python_ground(r, bp.point_ground_cone_deg)
        py = {
            'p50_m': float(np.percentile(g, 50)),
            'p68_m': float(np.percentile(g, 68.3)),
            'p95_m': float(np.percentile(g, 95.5)),
            'rms_m': float(np.sqrt(np.mean(g * g))),
            'mean_m': float(np.mean(g)),
            'max_m': float(np.max(g)),
            'n': int(g.size),
        }
        cpp = {
            'p50_m': float(r['point_ground_p50_m'][0]),
            'p68_m': float(r['point_ground_p68_m'][0]),
            'p95_m': float(r['point_ground_p95_m'][0]),
            'rms_m': float(r['point_ground_rms_m'][0]),
            'mean_m': float(r['point_ground_mean_m'][0]),
            'max_m': float(r['point_ground_max_m'][0]),
        }
        diff = {k: abs(py[k] - cpp[k]) for k in
                ('p50_m', 'p68_m', 'p95_m', 'rms_m', 'mean_m', 'max_m')}
        out['cases'][name] = {'python': py, 'cpp': cpp, 'abs_diff': diff}
        print(f'{name}: p50 {py["p50_m"]:.6f} vs {cpp["p50_m"]:.6f} m  '
              f'max abs diff {max(diff.values()):.3e} m  n={g.size}')
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, 'w') as f:
        json.dump(out, f, indent=2)
    print('written:', OUT)


if __name__ == '__main__':
    main()