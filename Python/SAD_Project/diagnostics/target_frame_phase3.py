"""Phase 3 first-attempt task-space controller: 6-run regression check.

Default-off C++ controller (``point_controller=1`` selects it).  This script
keeps the scalar baseline and the task controller on the same 6 seeds and
reports the ground p50/p95 and attitude/pointing errors.  It is a regression
probe, not an adopted controller.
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
OUT = os.path.join(ROOT, 'results_diagnostics', 'target_frame', 'phase3')
SEED = 990000
RUNS = 6


def _theta():
    d = json.load(open(BANK))
    return np.array([d['params'][n] for n in B.BP.space(4)[0]], float)


def _bp(mode):
    bp = B._bp(_theta(), 4, True)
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
    bp.point_ground_cone_deg = 1.0
    bp.point_controller = int(mode)
    bp.point_task_kp_cross = 0.5
    bp.point_task_kp_inplane = 0.5
    bp.point_task_kd_cross = 2.0
    bp.point_task_kd_inplane = 2.0
    bp.point_task_ki_cross = 0.0
    bp.point_task_ki_inplane = 0.0
    bp.point_task_lambda = 1e-6
    bp.point_task_floor_deg = 1.0
    bp.record_history = False
    return bp


def _summary(mode):
    rows = []
    for k in range(RUNS):
        r = sad_py.run_mission_batch(1, SEED + k, _bp(mode))
        rows.append({
            'seed': SEED + k,
            'ground_p50_m': float(r['point_ground_p50_m'][0]),
            'ground_p95_m': float(r['point_ground_p95_m'][0]),
            'track_rms_deg': float(r['est_att_rms_track'][0]),
            'point_ang_rms_deg': float(r['point_ang_rms'][0]),
            'failed': int(r['failed'][0]),
            'reached': int(r['reached_track'][0]),
        })
    return rows


def main():
    os.makedirs(OUT, exist_ok=True)
    out = {'branch': 'feat/target-frame-pointing', 'phase': 3,
           'seed': SEED, 'runs': RUNS, 'cases': {}}
    for name, mode in [('baseline_scalar', 0), ('task_first_attempt', 1)]:
        rows = _summary(mode)
        out['cases'][name] = {
            'rows': rows,
            'ground_p50_median_m': float(np.median(
                [r['ground_p50_m'] for r in rows])),
            'ground_p95_median_m': float(np.median(
                [r['ground_p95_m'] for r in rows])),
            'track_rms_median_deg': float(np.median(
                [r['track_rms_deg'] for r in rows])),
            'point_ang_rms_median_deg': float(np.median(
                [r['point_ang_rms_deg'] for r in rows])),
            'failures': int(sum(r['failed'] for r in rows)),
            'reached': int(sum(r['reached'] for r in rows)),
        }
    with open(os.path.join(OUT, 'metrics.json'), 'w') as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out['cases'], indent=2))
    print('written:', OUT)


if __name__ == '__main__':
    main()