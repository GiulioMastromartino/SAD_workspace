"""CMA-ES tuning of QRAUKF in the cascade controller's closed loop.

The controller is held fixed at the angle seed + cascade K=3.  The filter is
tuned against the truth ground-distance p50/p95 objective, using the intended
two-head / 90 deg roll / 0.2 s / manoeuvre scenario.

Usage:
    env/bin/python3.11 -m SAD_Project.optimization.qraukf_cascade_tune \
        --generations 20 --popsize 8 --N 5 --workers 4
"""
import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import cma
import numpy as np

import sad_py
from SAD_Project.core import config as C
from SAD_Project.optimization.objective import build_batch_params, reduce_costs
from SAD_Project.optimization.params import PARAM_NAMES as CONTROL_NAMES
from SAD_Project.optimization.qraukf_optimizer import apply_theta
from SAD_Project.optimization.qraukf_params import space, tuned_theta

ROOT = os.path.join(os.path.dirname(__file__), '..')
ANGLE_FILE = os.path.join(ROOT, 'results_opt', 'opt_result_truth_angle.json')
DEFAULT_VARIANT = 'imu'
TWO_HEAD_CANT = 53.5
TWO_HEAD_AZIM = 145.0
TWO_HEAD2_CANT = 100.0
TWO_HEAD2_AZIM = 180.0


def control_theta():
    d = json.load(open(ANGLE_FILE))['params']
    return np.array([d[n] for n in CONTROL_NAMES], float)


def scenario(bp):
    """Two-head catalogue tracker, IMU2, 90 deg roll, 0.2 s, manoeuvres."""
    bp.track_dt = 0.2
    bp.imu_model = 2
    bp.star_tracker_model = 2
    bp.st_mount_cant_deg = TWO_HEAD_CANT
    bp.st_mount_azim_deg = TWO_HEAD_AZIM
    bp.st_secondary = 2
    bp.st2_mount_cant_deg = TWO_HEAD2_CANT
    bp.st2_mount_azim_deg = TWO_HEAD2_AZIM
    bp.qraukf_n_st_heads = 2
    bp.est_bank_n = 4
    bp.point_roll_avoid = True
    bp.point_roll_max_deg = 90.0
    bp.point_roll_rate_deg_s = 2.0
    bp.maneuver_t0_s = 600.0
    bp.maneuver_t2_s = 6840.0
    bp.point_ground_cone_deg = 1.0
    bp.point_error_mode = 2
    bp.cascade_outer_K = 3.0
    bp.cascade_outer_P = 0.0
    bp.cascade_outer_Ki = 0.0


def make_bp(qtheta, variant, record_history=False):
    bp, _ = build_batch_params(control_theta(), disperse=True, timing=False,
                               estimator=True, point_error_mode=2)
    bp.record_history = bool(record_history)
    scenario(bp)
    apply_theta(bp, qtheta, variant, ctrl_use_est=True)
    # apply_theta writes its own sensor/roll defaults; restore the intended
    # two-head 90 deg roll scenario after it.
    scenario(bp)
    bp.est_qraukf = True
    bp.att_ukf = True
    bp.ctrl_use_est = True
    bp.ctrl_use_est_rate = False
    bp.ctrl_predict = False
    bp.lqg_ordering = True
    return bp


def evaluate(qtheta, variant, N, seed):
    bp = make_bp(qtheta, variant, record_history=False)
    res = sad_py.run_mission_batch(N, int(seed), bp)
    costs, rd = reduce_costs(res, floor=True)
    cost = float(np.mean(costs))
    p50 = float(np.mean([r['ground_p50_m'] for r in rd]))
    p95 = float(np.mean([r['ground_p95_m'] for r in rd]))
    return cost, p50, p95


def validate(qtheta, variant, N, reps, seed):
    costs, p50s, p95s = [], [], []
    for k in range(reps):
        c, p50, p95 = evaluate(qtheta, variant, N, seed + k)
        costs.append(c); p50s.append(p50); p95s.append(p95)
    return {
        'cost_mean': float(np.mean(costs)),
        'cost_sem': float(np.std(costs, ddof=1) / np.sqrt(len(costs))),
        'p50_mean': float(np.mean(p50s)),
        'p95_mean': float(np.mean(p95s)),
        'costs': [float(x) for x in costs],
    }


def main(generations=20, popsize=8, N=5, workers=4, seed=42,
         variant=DEFAULT_VARIANT, val_reps=4, val_N=20, start_file=None,
         tag=''):
    C.POINT_COST_MODE = 'ground'
    C.EARTH_POINT_GROUND_P50_LIMIT_M = 5.0
    C.EARTH_POINT_GROUND_LIMIT_M = 50.0
    C.TRACK_DT = 0.2

    names, bounds, defaults = space(variant)
    lb = np.array([b[0] for b in bounds])
    ub = np.array([b[1] for b in bounds])
    lb_log, ub_log = np.log(lb), np.log(ub)
    if start_file:
        payload = json.load(open(start_file))
        theta = np.array([payload['qraukf_params'][n] for n in names], float)
    else:
        theta = np.array(defaults, float)
    x0 = np.log(np.clip(theta, lb, ub))
    crn = int(seed)
    t0 = time.perf_counter()

    def job(x):
        t = time.perf_counter()
        c, p50, p95 = evaluate(np.exp(np.clip(x, lb_log, ub_log)), variant, N, crn)
        return c, p50, p95, time.perf_counter() - t

    pool = ThreadPoolExecutor(max_workers=workers) if workers > 1 else None
    history = []
    best_cost, best_x = float('inf'), x0.copy()
    try:
        es = cma.CMAEvolutionStrategy(list(x0), 0.2, inopts={
            'bounds': [list(lb_log), list(ub_log)],
            'popsize': int(popsize), 'seed': int(seed), 'verbose': -9,
            'tolx': 1e-5, 'tolfun': 1e-8,
        })
        gen = 0
        while gen < generations and not es.stop():
            xs = es.ask()
            thetas = [np.exp(np.clip(x, lb_log, ub_log)) for x in xs]
            ts = time.perf_counter()
            if pool is None:
                results = [job(x) for x in xs]
            else:
                futs = {pool.submit(job, x): i for i, x in enumerate(xs)}
                results = [None] * len(xs)
                for f in as_completed(futs):
                    results[futs[f]] = f.result()
            vals = [r[0] for r in results]
            for x, v in zip(xs, vals):
                if v < best_cost:
                    best_cost, best_x = float(v), x.copy()
            es.tell(xs, vals)
            gen += 1
            rec = {'gen': gen, 'best': float(min(vals)),
                   'mean': float(np.mean(vals)), 'seconds': time.perf_counter() - ts,
                   'sigma': float(es.sigma)}
            history.append(rec)
            print(f"gen {gen}: best={rec['best']:.6f} mean={rec['mean']:.6f} "
                  f"sigma={rec['sigma']:.4f} ({rec['seconds']:.1f}s)", flush=True)
    finally:
        if pool is not None:
            pool.shutdown(wait=True)

    theta_opt = np.exp(np.clip(best_x, lb_log, ub_log))
    val = validate(theta_opt, variant, val_N, val_reps, 100042)
    out = {
        'filter': 'qraukf',
        'variant': variant,
        'controller': 'angle_seed_cascade_k3_two_head_90roll_0.2',
        'control_params': dict(zip(CONTROL_NAMES, control_theta().tolist())),
        'qraukf_params': dict(zip(names, theta_opt.tolist())),
        'search_best_cost': float(best_cost),
        'validation': val,
        'generations': len(history),
        'popsize': int(popsize),
        'N': int(N),
        'seed': int(seed),
        'time_s': time.perf_counter() - t0,
        'history': history,
        'objective': {'p50_limit_m': 5.0, 'p95_limit_m': 50.0,
                      'mode': 'ground_floor'},
    }
    stem = 'qraukf_result_cascade' + (('_' + tag) if tag else '')
    path = os.path.join(ROOT, 'results_opt', stem + '.json')
    os.makedirs(os.path.dirname(path), exist_ok=True)
    json.dump(out, open(path, 'w'), indent=2)
    print(json.dumps({k: out[k] for k in ('search_best_cost', 'validation',
                                          'generations', 'time_s')}, indent=2))
    print('written', path)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--generations', type=int, default=20)
    ap.add_argument('--popsize', type=int, default=8)
    ap.add_argument('--N', type=int, default=5)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--variant', default=DEFAULT_VARIANT)
    ap.add_argument('--val-reps', type=int, default=4)
    ap.add_argument('--val-N', type=int, default=20)
    ap.add_argument('--start-file', default=None)
    ap.add_argument('--tag', default='')
    args = ap.parse_args()
    main(generations=args.generations, popsize=args.popsize, N=args.N,
         workers=args.workers, seed=args.seed, variant=args.variant,
         val_reps=args.val_reps, val_N=args.val_N,
         start_file=args.start_file, tag=args.tag)