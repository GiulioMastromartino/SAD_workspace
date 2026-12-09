"""Phase 1: per-axis LOS Jacobian/KPI re-score of the frozen baseline.

Runs the same 6 seeds and truth-PID configuration as Phase 0, with
``point_axis_kpi`` enabled.  Writes per-pass cross-LOS and in-plane p50/p95
(metres), parity against the Python Jacobian, and the minimum elevation at
which each axis meets sample ground requirements.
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
OUT = os.path.join(ROOT, 'results_diagnostics', 'target_frame', 'phase1')
SEED = 990000
RUNS = 6
FLOOR_DEG = 1.0
REQUIREMENTS_M = (50.0, 100.0, 200.0)


def _bank_theta():
    d = json.load(open(BANK))
    return np.array([d['params'][n] for n in B.BP.space(4)[0]], float)


def _make_bp(th):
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
    bp.point_axis_kpi = True
    bp.point_axis_floor_deg = FLOOR_DEG
    bp.record_history = True
    return bp


def _elevation(t, rv):
    lat = np.radians(PM.C.EARTH_TARGET_LAT_DEG)
    lon = np.radians(PM.C.EARTH_TARGET_LON_DEG)
    T = PM.target_ecef()
    n = np.array([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon),
                  np.sin(lat)])
    out = np.empty(len(t))
    for i in range(len(t)):
        th = PM.OMEGA_E * t[i]
        ct, st = np.cos(th), np.sin(th)
        p = np.array([ct * T[0] - st * T[1], st * T[0] + ct * T[1], T[2]])
        up = np.array([ct * n[0] - st * n[1], st * n[0] + ct * n[1], n[2]])
        d = rv[i] - p
        out[i] = np.degrees(np.arcsin(
            np.clip(np.dot(d / np.linalg.norm(d), up), -1.0, 1.0)))
    return out

def _threshold(elev, err, req):
    """Minimum elevation such that p95(err | el >= threshold) <= req."""
    order = np.argsort(elev)
    e = elev[order]
    x = np.abs(err[order])
    for i in range(len(e)):
        if e[i] < 0.0:
            continue
        tail = x[i:]
        if tail.size >= 10 and np.percentile(tail, 95.5) <= req:
            return float(e[i])
    return float('nan')


def main():
    os.makedirs(OUT, exist_ok=True)
    th = _bank_theta()
    per = {0: {'cc': [], 'ci': [], 'el': []},
           1: {'cc': [], 'ci': [], 'el': []}}
    parity = []
    for k in range(RUNS):
        bp = _make_bp(th)
        r = sad_py.run_mission_batch(1, SEED + k, bp)
        t = np.array(r['hist_t'])
        rv = np.array(r['hist_r']).reshape(-1, 3)
        q = np.array(r['hist_q']).reshape(-1, 4)
        vis = np.array(r['hist_point_vis']) > 0.5
        ang = np.array(r['hist_point_raw_ang_deg'])
        cc = np.array(r['hist_point_axis_cross_m'])
        ci = np.array(r['hist_point_axis_inplane_m'])
        lab, wins = PM.passes(t, vis)
        # C++ whole-run p50/p95 vs Python reconstruction from history.
        sel = (vis & (ang <= bp.point_ground_cone_deg)
               & np.isfinite(cc) & np.isfinite(ci))
        pcc = np.abs(cc[sel]); pci = np.abs(ci[sel])
        parity.append({
            'seed': SEED + k,
            'cpp_p50_cross': float(r['point_axis_cross_p50_m'][0]),
            'py_p50_cross': float(np.percentile(pcc, 50)),
            'cpp_p95_cross': float(r['point_axis_cross_p95_m'][0]),
            'py_p95_cross': float(np.percentile(pcc, 95.5)),
            'cpp_p50_inplane': float(r['point_axis_inplane_p50_m'][0]),
            'py_p50_inplane': float(np.percentile(pci, 50)),
            'cpp_p95_inplane': float(r['point_axis_inplane_p95_m'][0]),
            'py_p95_inplane': float(np.percentile(pci, 95.5)),
        })
        el = _elevation(t, rv)
        for pr in range(2):
            s = (lab == pr) & sel
            per[pr]['cc'].extend(np.abs(cc[s]).tolist())
            per[pr]['ci'].extend(np.abs(ci[s]).tolist())
            per[pr]['el'].extend(el[s].tolist())

    out = {'branch': 'feat/target-frame-pointing',
           'phase': 1, 'seed': SEED, 'runs': RUNS,
           'floor_deg': FLOOR_DEG, 'requirements_m': list(REQUIREMENTS_M),
           'parity': parity, 'passes': {}}
    for pr in range(2):
        cc = np.asarray(per[pr]['cc']); ci = np.asarray(per[pr]['ci'])
        el = np.asarray(per[pr]['el'])
        out['passes'][f'pass{pr + 1}'] = {
            'n': int(cc.size),
            'cross_p50_m': float(np.percentile(cc, 50)),
            'cross_p95_m': float(np.percentile(cc, 95.5)),
            'inplane_p50_m': float(np.percentile(ci, 50)),
            'inplane_p95_m': float(np.percentile(ci, 95.5)),
            'elevation_p5_deg': float(np.percentile(el, 5)),
            'elevation_p50_deg': float(np.percentile(el, 50)),
            'threshold_elev_deg': {
                f'{req:g}m': {
                    'cross': _threshold(el, cc, req),
                    'inplane': _threshold(el, ci, req),
                } for req in REQUIREMENTS_M},
        }
    with open(os.path.join(OUT, 'metrics.json'), 'w') as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out['passes'], indent=2))
    print('max |C++ - Python| p50/p95:',
          max(max(abs(p['cpp_p50_cross'] - p['py_p50_cross']),
                  abs(p['cpp_p50_inplane'] - p['py_p50_inplane']),
                  abs(p['cpp_p95_cross'] - p['py_p95_cross']),
                  abs(p['cpp_p95_inplane'] - p['py_p95_inplane']))
              for p in parity), 'm')
    print('written:', OUT)


if __name__ == '__main__':
    main()