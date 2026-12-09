"""Phase 6: final scalar config with the estimator in the control loop.

The task-controller v2 at equal LOS gains is exactly the scalar baseline and
anisotropic gains were not accepted, so the final config is the best scalar
baseline (distance, by measured p95).  This rerun uses ctrl_use_est=True with
the accepted two-head bank and reports ground p50/p95 per pass; it is not a
new tuning.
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

BANK = os.path.join(ROOT, 'results_opt', 'bank_result_bank4_twohead_v2.json')
OUT = os.path.join(ROOT, 'results_diagnostics', 'target_frame', 'phase6')
SEED = 990000
RUNS = 6


def _theta():
    d = json.load(open(BANK))
    return np.array([d['params'][n] for n in B.BP.space(4)[0]], float)


def _bp(mode):
    bp = B._bp(_theta(), 4, True)
    bp.track_dt = 0.2
    bp.ctrl_use_est = True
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
    bp.point_ground_cone_deg = 1.0
    bp.point_error_mode = int(mode)
    bp.record_history = True
    return bp


def _ground(t, rv, q, vis, ang):
    lat = np.radians(PM.C.EARTH_TARGET_LAT_DEG)
    lon = np.radians(PM.C.EARTH_TARGET_LON_DEG)
    T = PM.target_ecef()
    n = np.array([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon),
                  np.sin(lat)])
    g = []; el = []
    lab, _ = PM.passes(t, vis)
    for i in np.flatnonzero(vis & (ang <= 1.0)):
        gp = PM.ground_pointing(t[i], rv[i], PM.body_x(q[i]), floor_deg=1.0)
        if not gp['valid']:
            continue
        g.append(gp['ground_distance_m'])
        th = PM.OMEGA_E * t[i]; ct, st = np.cos(th), np.sin(th)
        p = np.array([ct * T[0] - st * T[1], st * T[0] + ct * T[1], T[2]])
        up = np.array([ct * n[0] - st * n[1], st * n[0] + ct * n[1], n[2]])
        d = rv[i] - p
        el.append(np.degrees(np.arcsin(np.clip(d / np.linalg.norm(d) @ up, -1, 1))))
    # caller aggregates per pass separately from labels; return labels too
    idx = []
    for i in np.flatnonzero(vis & (ang <= 1.0)):
        gp = PM.ground_pointing(t[i], rv[i], PM.body_x(q[i]), floor_deg=1.0)
        if gp['valid']:
            idx.append(i)
    return np.asarray(g), np.asarray(el), lab[np.asarray(idx)]


def main():
    os.makedirs(OUT, exist_ok=True)
    out = {'branch': 'feat/target-frame-pointing', 'phase': 6,
           'seed': SEED, 'runs': RUNS, 'ctrl_use_est': True,
           'cases': {}}
    for name, mode in [('scalar_angle_est', 0), ('scalar_distance_est', 1)]:
        bins = {0: {'g': [], 'el': []}, 1: {'g': [], 'el': []}}
        for k in range(RUNS):
            r = sad_py.run_mission_batch(1, SEED + k, _bp(mode))
            t = np.array(r['hist_t']); rv = np.array(r['hist_r']).reshape(-1, 3)
            q = np.array(r['hist_q']).reshape(-1, 4)
            vis = np.array(r['hist_point_vis']) > 0.5
            ang = np.array(r['hist_point_raw_ang_deg'])
            g, el, lab = _ground(t, rv, q, vis, ang)
            for pr in range(2):
                m = lab == pr
                bins[pr]['g'].extend(g[m].tolist())
                bins[pr]['el'].extend(el[m].tolist())
        out['cases'][name] = {}
        for pr in range(2):
            g = np.asarray(bins[pr]['g']); el = np.asarray(bins[pr]['el'])
            out['cases'][name][f'pass{pr+1}'] = {
                'n': int(g.size),
                'ground_p50_m': float(np.percentile(g, 50)),
                'ground_p95_m': float(np.percentile(g, 95.5)),
                'elevation_p50_deg': float(np.percentile(el, 50)),
            }
    with open(os.path.join(OUT, 'estimator_in_loop.json'), 'w') as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))
    print('written:', OUT)


if __name__ == '__main__':
    main()