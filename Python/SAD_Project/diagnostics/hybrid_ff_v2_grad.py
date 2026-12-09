"""First hybrid-FF v2 attempt: current IMU base + gradient-tuned FF scale.

The v2 idea is deliberately narrow:

* keep the **current IMU / two-head / roll / 0.2 s** QRAUKF vector as the base
  process-noise and state model (the CMA optimum already in the accepted bank);
* add only the commanded-torque midpoint feedforward, with a scalar
  ``qraukf_torque_scale``;
* after that CMA optimum, refine the scalar with a cheap finite-difference
  Adam optimiser -- no second CMA campaign.

Run from ``Python``::

    PYTHONPATH=.:SAD_Project/python env/bin/python \
        -m SAD_Project.diagnostics.hybrid_ff_v2_grad

The output is ``results_opt/qraukf_result_hybrid_ff_v2.json``.  The objective
is the mean filter track RMS over the batch; the v2 scale is only accepted if
the held-out validation improves on the scale-1 (current feedforward) point.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, '..')
sys.path.insert(0, os.path.join(HERE, '..', '..'))
sys.path.insert(0, os.path.join(HERE, '..', 'python'))

from SAD_Project.optimization.objective import build_batch_params
from SAD_Project.optimization.params import DEFAULTS as MISSION_DEFAULTS
from SAD_Project.optimization.qraukf_optimizer import apply_theta
from SAD_Project.optimization.qraukf_params import space
from SAD_Project.optimization.grad_optimizer import adam_fd

import sad_py

BANK = os.path.join(ROOT, 'results_opt', 'bank_result_bank4_twohead_v2.json')
OUT = os.path.join(ROOT, 'results_opt', 'qraukf_result_hybrid_ff_v2.json')


def _imu_theta(path=BANK):
    """The accepted two-head IMU vector, member 0, in hybrid-FF order."""
    d = json.load(open(path))['params']
    names, _, _ = space('hybrid_ff')
    if all(('m0_' + n) in d for n in names):
        return np.array([float(d['m0_' + n]) for n in names], float)
    return np.array([float(d[n]) for n in names], float)


def make_bp(theta, scale, dt=0.2, ctrl_use_est=True, imu_model=2,
            maneuver_t0=600.0, maneuver_t2=6840.0, roll=True):
    """Current roll / two-head / catalogue IMU point + scalar FF."""
    bp, _ = build_batch_params(np.array(MISSION_DEFAULTS, float),
                               disperse=True, timing=False, estimator=True)
    apply_theta(bp, theta, 'hybrid_ff', ctrl_use_est=ctrl_use_est)
    # Same hand-off as the current IMU figure: no LQG-ordering lead.  With
    # lqg_ordering=True this already-good filter points ~140 arcsec off.
    bp.lqg_ordering = False
    # Rebuild on the current production point: catalogue tracker, two heads,
    # primary 53.5/145 + secondary 100/180, roll 90 @ 2 deg/s.
    bp.star_tracker_model = 2
    bp.st_mount_cant_deg = 53.5
    bp.st_mount_azim_deg = 145.0
    bp.st_secondary = 2
    bp.st2_mount_cant_deg = 100.0
    bp.st2_mount_azim_deg = 180.0
    bp.qraukf_n_st_heads = 2
    bp.est_bank_n = 1
    bp.track_dt = float(dt)
    bp.ctrl_use_est = bool(ctrl_use_est)
    bp.ctrl_predict = False
    bp.imu_model = int(imu_model)
    bp.point_roll_avoid = bool(roll)
    bp.point_roll_max_deg = 90.0
    bp.point_roll_rate_deg_s = 2.0
    bp.maneuver_t0_s = float(maneuver_t0)
    bp.maneuver_t2_s = float(maneuver_t2)
    bp.qraukf_torque_midpoint = 1
    bp.qraukf_torque_scale = float(scale)
    bp.record_history = False
    bp.record_filter_diag = False
    return bp


def _run_chunk(task):
    """Worker: one contiguous run slice of a batch."""
    theta, scale, start, n, seed, kw = task
    bp = make_bp(np.asarray(theta, float), float(scale), **kw)
    bp.run_offset = int(start)
    r = sad_py.run_mission_batch(int(n), int(seed), bp)
    return (int(start), {
        'track': np.asarray(r['est_att_rms_track'], float).tolist(),
        'point': np.asarray(r['point_ang_rms'], float).tolist(),
        'failed': np.asarray(r['failed'], int).tolist(),
        'reached': np.asarray(r['reached_track'], int).tolist(),
    })


def evaluate(theta, scale, runs, seed, pool=None, workers=1, **kw):
    """Run a batch, splitting the runs across worker processes when asked."""
    if pool is None or int(workers) <= 1:
        bp = make_bp(theta, scale, **kw)
        r = sad_py.run_mission_batch(int(runs), int(seed), bp)
        tr = np.asarray(r['est_att_rms_track'], float)
        failed = np.asarray(r['failed'], int)
        reached = np.asarray(r['reached_track'], int)
        pa = np.asarray(r['point_ang_rms'], float)
        if failed.sum() or reached.sum() < runs:
            return 1e3, tr, pa
        return float(np.mean(tr)), tr, pa

    chunk = max(1, int(math.ceil(runs / max(1, int(workers)))))
    tasks = [(np.asarray(theta, float).tolist(), float(scale), start,
              min(chunk, runs - start), int(seed), kw)
             for start in range(0, int(runs), chunk)]
    parts = list(pool.map(_run_chunk, tasks))
    parts.sort(key=lambda z: z[0])
    tr = np.concatenate([np.asarray(p[1]['track'], float) for p in parts])
    pa = np.concatenate([np.asarray(p[1]['point'], float) for p in parts])
    failed = np.concatenate([np.asarray(p[1]['failed'], int) for p in parts])
    reached = np.concatenate([np.asarray(p[1]['reached'], int) for p in parts])
    if failed.sum() or reached.sum() < runs:
        return 1e3, tr, pa
    return float(np.mean(tr)), tr, pa


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--imu-vector', default=BANK)
    ap.add_argument('--runs', type=int, default=20)
    ap.add_argument('--seed', type=int, default=990000)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--steps', type=int, default=8)
    ap.add_argument('--lr', type=float, default=0.25)
    ap.add_argument('--h', type=float, default=0.10)
    ap.add_argument('--start', type=float, default=1.0)
    ap.add_argument('--lo', type=float, default=0.0)
    ap.add_argument('--hi', type=float, default=3.0)
    ap.add_argument('--val-runs', type=int, default=50)
    ap.add_argument('--val-reps', type=int, default=3)
    ap.add_argument('--val-seed', type=int, default=100000)
    ap.add_argument('--maneuver-t0', type=float, default=600.0)
    ap.add_argument('--maneuver-t2', type=float, default=6840.0)
    ap.add_argument('--no-roll', action='store_true')
    ap.add_argument('--out', default=OUT)
    a = ap.parse_args()

    theta = _imu_theta(a.imu_vector)
    kw = dict(maneuver_t0=a.maneuver_t0, maneuver_t2=a.maneuver_t2,
              roll=not a.no_roll)
    print('base: current IMU member 0 + hybrid-FF midpoint')
    print('       two heads, dt=0.2, catalogue 53.5/145 + 100/180, '
          f'roll={not a.no_roll}, maneuver={a.maneuver_t0}/{a.maneuver_t2}')
    print('gradient: central finite differences + Adam')

    pool = ProcessPoolExecutor(max_workers=a.workers) if a.workers > 1 else None

    def f(x):
        return evaluate(theta, float(x[0]), a.runs, a.seed,
                        pool=pool, workers=a.workers, **kw)[0]

    f1 = f(np.array([1.0]))
    print(f'  start scale=1.0: mean track {f1:.6g} deg')
    xb, fb, hist = adam_fd(f, [a.start], steps=a.steps, lr=a.lr, h=a.h,
                           bounds=([a.lo], [a.hi]), verbose=True)
    scale = float(xb[0])
    print(f'gradient result: scale={scale:.6f}  f={fb:.6g} deg')

    # Held-out validation: current IMU base (scale 0), current FF (scale 1),
    # and the gradient result.
    print('\nheld-out validation (seeds never used in the search):')
    val = {}
    for tag, sc in [('scale0', 0.0), ('scale1', 1.0),
                    ('gradient', scale)]:
        trs = []
        pains = []
        for k in range(a.val_reps):
            _, tr, pa = evaluate(theta, sc, a.val_runs,
                                 a.val_seed + k, pool=pool,
                                 workers=a.workers, **kw)
            trs.append(tr)
            pains.append(pa)
        arr = np.concatenate(trs)
        pain = np.concatenate(pains)
        val[tag] = {
            'scale': float(sc),
            'mean_deg': float(arr.mean()),
            'p50_deg': float(np.percentile(arr, 50)),
            'p90_deg': float(np.percentile(arr, 90)),
            'max_deg': float(arr.max()),
            'n': int(arr.size),
            'point_ang_rms_mean': float(pain.mean()),
        }
        print(f"  {tag:8s} scale={sc:.4f}  mean={arr.mean():.6f}  "
              f"p50={np.percentile(arr, 50):.6f}  "
              f"p90={np.percentile(arr, 90):.6f}")

    if pool is not None:
        pool.shutdown(wait=True)
        pool = None

    d = json.load(open(a.imu_vector))
    out = {
        'filter': 'qraukf',
        'variant': 'hybrid_ff_v2',
        'base': 'current_two_head_roll_imu_dt02',
        'imu_vector': os.path.relpath(a.imu_vector, ROOT),
        'params': dict(zip(space('hybrid_ff')[0],
                           [float(x) for x in theta])),
        'torque_scale': scale,
        'objective': 'mean est_att_rms_track [deg]',
        'search': {'runs': a.runs, 'seed': a.seed, 'steps': a.steps,
                   'workers': a.workers,
                   'lr': a.lr, 'h': a.h, 'start': a.start,
                   'bounds': [a.lo, a.hi],
                   'maneuver_t0_s': a.maneuver_t0,
                   'maneuver_t2_s': a.maneuver_t2,
                   'roll': not a.no_roll,
                   'dt_s': 0.2, 'two_heads': True,
                   'imu_model': 2, 'ctrl_use_est': True},
        'validation': val,
        'history': hist,
        'imu_bank': d.get('params', {}),
    }
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, 'w') as fh:
        json.dump(out, fh, indent=2)
    print(f'\nwritten: {a.out}')


if __name__ == '__main__':
    main()