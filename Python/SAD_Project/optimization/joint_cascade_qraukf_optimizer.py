"""Joint CMA-ES tuning of the cascade controller and QRAUKF filter.

Unlike ``optimizer.py`` (controller only, truth feedback) and
``qraukf_cascade_tune.py`` (filter only, controller frozen), this harness puts
both parameter sets in one vector and evaluates the closed loop:

    controls (11) + cascade outer K (1) + cascade outer Ki (1)
    + QRAUKF imu parameters (7) + 5 boolean filter/hand-off switches

The filter is always enabled and always used by the controller; this harness
does not search truth/observer arms.  The boolean switches are the remaining
hand-off options.

The controller is the angle-seed cascade (``point_error_mode=2``), and the
filter is QRAUKF with the two-head / 90 deg roll / 0.2 s / manoeuvre
configuration.  The score is the WGS84 ground p50/p95 floor objective.

The boolean switches are CMA dimensions in [0, 1] thresholded at 0.5:
ctrl_use_est_rate, ctrl_predict, lqg_ordering, est_track_only, qraukf_adapt.

Usage:
    env/bin/python3.11 -m SAD_Project.optimization.joint_cascade_qraukf_optimizer \
        --generations 20 --popsize 10 --N 5 --workers 4

Pass --single-run to evaluate each CMA population member with one mission
instead of a Monte-Carlo batch.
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
from SAD_Project.optimization.params import (PARAM_NAMES as CONTROL_NAMES,
                                             BOUNDS as CONTROL_BOUNDS)
from SAD_Project.optimization.qraukf_optimizer import apply_theta
from SAD_Project.optimization.qraukf_params import space, tuned_theta

ROOT = os.path.join(os.path.dirname(__file__), '..')
ANGLE_FILE = os.path.join(ROOT, 'results_opt', 'opt_result_truth_angle.json')
VARIANT = 'imu'
CASCADE_K_BOUNDS = (0.2, 20.0)       # expanded: previous optimum pinned at 5
CASCADE_KI_BOUNDS = (1.0e-8, 5.0)    # CMA can drive the integral toward zero
# In ground mode the continuous floor cost can legitimately exceed 50.  A
# failed/non-finite candidate must not rank ahead of a valid but poor one, so
# use a penalty above any realistic ground-floor cost.
GROUND_HARD_COST = 1.0e8
BOOL_NAMES = [
    'ctrl_use_est_rate', 'ctrl_predict', 'lqg_ordering',
    'est_track_only', 'qraukf_adapt',
]
BOOL_START = [0.1, 0.1, 0.9, 0.1, 0.9]
N_CONT = len(CONTROL_NAMES) + 2 + len(space(VARIANT)[0])


def load_start():
    d = json.load(open(ANGLE_FILE))['params']
    control = np.array([d[n] for n in CONTROL_NAMES], float)
    qraukf = tuned_theta(VARIANT)
    return control, 3.0, 1.0e-8, qraukf


def scenario(bp):
    """The intended filter/controller scenario: two heads, roll, 0.2 s."""
    bp.track_dt = 0.2
    bp.imu_model = 2
    bp.star_tracker_model = 2
    bp.st_mount_cant_deg = 53.5
    bp.st_mount_azim_deg = 145.0
    bp.st_secondary = 2
    bp.st2_mount_cant_deg = 100.0
    bp.st2_mount_azim_deg = 180.0
    bp.qraukf_n_st_heads = 2
    # The two-head QRAUKF does not need the four-member filter bank.  A
    # single bank member is the fast/validated operating point for this
    # harness; the old 4-member default made each run ~2x slower.
    bp.est_bank_n = 1
    bp.qraukf_skip_zero_predict = True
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


def make_bp(control, cascade_k, cascade_ki, qraukf, flags=None,
            record_history=False):
    flags = default_flags() if flags is None else dict(flags)
    bp, _ = build_batch_params(np.asarray(control, float), disperse=True,
                               timing=False, estimator=True,
                               point_error_mode=2)
    bp.record_history = bool(record_history)
    scenario(bp)
    apply_theta(bp, qraukf, VARIANT, ctrl_use_est=True)
    # apply_theta resets sensor/roll defaults; restore the two-head scenario.
    scenario(bp)
    bp.cascade_outer_K = float(cascade_k)
    bp.cascade_outer_P = 0.0
    bp.cascade_outer_Ki = float(cascade_ki)
    # This harness is always a closed-loop filter run.
    bp.est_qraukf = True
    bp.att_ukf = True
    bp.ctrl_use_est = True
    bp.ctrl_use_est_rate = bool(flags['ctrl_use_est_rate'])
    bp.ctrl_predict = bool(flags['ctrl_predict'])
    bp.lqg_ordering = bool(flags['lqg_ordering'])
    bp.est_track_only = bool(flags['est_track_only'])
    bp.qraukf_adapt = bool(flags['qraukf_adapt'])
    return bp


def default_flags():
    return dict(zip(BOOL_NAMES, [bool(v > 0.5) for v in BOOL_START]))


def decode(x):
    """Split the mixed CMA vector: log-positive parameters then booleans."""
    x = np.asarray(x, float)
    n = len(CONTROL_NAMES)
    cont = np.exp(x[:N_CONT])
    control = cont[:n]
    cascade_k = float(cont[n])
    cascade_ki = float(cont[n + 1])
    qraukf = cont[n + 2:]
    flags = {name: bool(v > 0.5)
             for name, v in zip(BOOL_NAMES, x[N_CONT:])}
    return control, cascade_k, cascade_ki, qraukf, flags


def evaluate(x, N, seed):
    control, cascade_k, cascade_ki, qraukf, flags = decode(x)
    bp = make_bp(control, cascade_k, cascade_ki, qraukf, flags)
    res = sad_py.run_mission_batch(N, int(seed), bp)
    costs, rd = reduce_costs(res, floor=True)
    costs = np.asarray(costs, float).copy()
    # Ground-floor costs can be thousands.  Do not let the legacy 50-unit
    # hard penalty make a failed/invalid candidate look like the best one.
    for i, r in enumerate(rd):
        if (r['why'] in ('failed', 'box', 'not_reached')
                or not np.isfinite(costs[i])):
            costs[i] = GROUND_HARD_COST
    cost = float(np.mean(costs))
    p50 = float(np.mean([r['ground_p50_m'] for r in rd]))
    p95 = float(np.mean([r['ground_p95_m'] for r in rd]))
    return cost, p50, p95


def split_vector(x):
    return decode(x)


def validate(x, N, reps, seed):
    costs, p50s, p95s = [], [], []
    for k in range(reps):
        c, p50, p95 = evaluate(x, N, seed + k)
        costs.append(c); p50s.append(p50); p95s.append(p95)
    return {
        'cost_mean': float(np.mean(costs)),
        'cost_sem': float(np.std(costs, ddof=1) / np.sqrt(len(costs))),
        'p50_mean': float(np.mean(p50s)),
        'p95_mean': float(np.mean(p95s)),
        'costs': [float(c) for c in costs],
    }


def main(generations=20, popsize=10, N=5, workers=4, seed=42,
         val_reps=4, val_N=20, p50_limit=5.0, p95_limit=50.0,
         start_file=None, tag='', wall_budget_s=None, single_run=False,
         random_init=False, sigma0=0.2):
    C.POINT_COST_MODE = 'ground'
    C.EARTH_POINT_GROUND_P50_LIMIT_M = float(p50_limit)
    C.EARTH_POINT_GROUND_LIMIT_M = float(p95_limit)
    C.TRACK_DT = 0.2
    if single_run:
        N = 1
        val_N = 1

    control0, k0, ki0, q0 = load_start()
    flags0 = default_flags()
    if start_file:
        d = json.load(open(start_file))
        control0 = np.array([d['control_params'][n] for n in CONTROL_NAMES], float)
        k0 = float(d['cascade_outer_K'])
        ki0 = float(d.get('cascade_outer_Ki', 1.0e-8))
        q0 = np.array([d['qraukf_params'][n]
                       for n in space(VARIANT)[0]], float)
        flags0.update(d.get('filter_flags', {}))
    names_q = space(VARIANT)[0]
    ctrl_lb = np.array([b[0] for b in CONTROL_BOUNDS])
    ctrl_ub = np.array([b[1] for b in CONTROL_BOUNDS])
    # Expand any controller range whose seed is within 25% of its upper bound.
    ctrl_ub = np.where(control0 >= 0.75 * ctrl_ub, ctrl_ub * 2.0, ctrl_ub)
    qnames, qbounds, _ = space(VARIANT)
    q_lb = np.array([b[0] for b in qbounds])
    q_ub = np.array([b[1] for b in qbounds])
    # Same rule for filter ranges; this expands q_bias in the current best.
    q_ub = np.where(q0 >= 0.75 * q_ub, q_ub * 4.0, q_ub)
    lb_cont = np.log(np.concatenate([ctrl_lb, [CASCADE_K_BOUNDS[0]],
                                     [CASCADE_KI_BOUNDS[0]], q_lb]))
    ub_cont = np.log(np.concatenate([ctrl_ub, [CASCADE_K_BOUNDS[1]],
                                     [CASCADE_KI_BOUNDS[1]], q_ub]))
    lb = np.concatenate([lb_cont, np.zeros(len(BOOL_NAMES))])
    ub = np.concatenate([ub_cont, np.ones(len(BOOL_NAMES))])
    bool0 = np.array([0.9 if flags0[n] else 0.1 for n in BOOL_NAMES], float)
    if random_init:
        rng = np.random.default_rng(int(seed) + 0x5EED)
        cont0 = rng.uniform(lb_cont, ub_cont)
        bool0 = rng.integers(0, 2, size=len(BOOL_NAMES)).astype(float)
        x0 = np.concatenate([cont0, bool0])
    else:
        x0 = np.concatenate([
            np.log(np.clip(np.concatenate([control0, [k0], [ki0], q0]),
                           np.exp(lb_cont), np.exp(ub_cont))),
            bool0,
        ])
    crn = int(seed)
    timing = {'start': time.perf_counter()}
    deadline = (timing['start'] + float(wall_budget_s)
                if wall_budget_s is not None and wall_budget_s > 0 else None)

    # Evaluate the supplied controller/filter point so a restarted run can
    # never report a result worse than its seed.
    c0, p500, p950 = evaluate(x0, N, crn)
    best_cost, best_x = float(c0), x0.copy()
    print(f"anchor: cost={c0:.6f} p50={p500:.3f} p95={p950:.3f}", flush=True)

    def job(x):
        t = time.perf_counter()
        c, p50, p95 = evaluate(np.clip(x, lb, ub), N, crn)
        return c, p50, p95, time.perf_counter() - t

    pool = ThreadPoolExecutor(max_workers=workers) if workers > 1 else None
    history = []
    try:
        es = cma.CMAEvolutionStrategy(list(x0), float(sigma0), inopts={
            'bounds': [list(lb), list(ub)], 'popsize': int(popsize),
            'seed': int(seed), 'verbose': -9, 'tolx': 1e-5,
            'tolfun': 1e-8,
        })
        gen = 0
        while (gen < generations and not es.stop()
               and (deadline is None or time.perf_counter() < deadline)):
            xs = es.ask()
            t0 = time.perf_counter()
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
                   'mean': float(np.mean(vals)), 'sigma': float(es.sigma),
                   'seconds': time.perf_counter() - t0}
            history.append(rec)
            print(f"gen {gen}: best={rec['best']:.6f} mean={rec['mean']:.6f} "
                  f"sigma={rec['sigma']:.4f} ({rec['seconds']:.1f}s)", flush=True)
    finally:
        if pool is not None:
            pool.shutdown(wait=True)

    xopt = np.clip(best_x, lb, ub)
    control, k, ki, q, flags = split_vector(xopt)
    val = validate(xopt, val_N, val_reps, 100042)
    out = {
        'filter': 'qraukf',
        'variant': VARIANT,
        'controller': 'cascade_angle_seed_two_head_90roll_0.2',
        'control_params': dict(zip(CONTROL_NAMES, control.tolist())),
        'cascade_outer_K': float(k),
        'cascade_outer_Ki': float(ki),
        'qraukf_params': dict(zip(names_q, q.tolist())),
        'filter_flags': {n: bool(flags[n]) for n in BOOL_NAMES},
        'search_best_cost': float(best_cost),
        'validation': val,
        'objective': {'p50_limit_m': float(p50_limit),
                      'p95_limit_m': float(p95_limit),
                      'mode': 'ground_floor'},
        'population_mode': 'single_run' if single_run else 'monte_carlo',
        'initialization': 'random' if random_init else 'seed',
        'population_runs': int(N),
        'validation_runs_per_rep': int(val_N),
        'generations': len(history),
        'popsize': int(popsize), 'N': int(N), 'seed': int(seed),
        'sigma0': float(sigma0),
        'time_s': time.perf_counter() - timing['start'],
        'wall_budget_s': (None if wall_budget_s is None else float(wall_budget_s)),
        'history': history,
    }
    stem = 'joint_cascade_qraukf_result' + (('_' + tag) if tag else '')
    path = os.path.join(ROOT, 'results_opt', stem + '.json')
    os.makedirs(os.path.dirname(path), exist_ok=True)
    json.dump(out, open(path, 'w'), indent=2)
    print(json.dumps({k: out[k] for k in ('search_best_cost', 'validation',
                                          'generations', 'time_s')}, indent=2))
    print('written', path)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--generations', type=int, default=20)
    ap.add_argument('--popsize', type=int, default=10)
    ap.add_argument('--N', type=int, default=5)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--sigma0', type=float, default=0.2,
                    help='initial CMA-ES step size')
    ap.add_argument('--val-reps', type=int, default=4)
    ap.add_argument('--val-N', type=int, default=20)
    ap.add_argument('--p50-limit-m', type=float, default=5.0)
    ap.add_argument('--p95-limit-m', type=float, default=50.0)
    ap.add_argument('--start-file', default=None)
    ap.add_argument('--random-init', action='store_true',
                    help='sample the initial vector log-uniformly in bounds '
                         'instead of starting from the angle seed')
    ap.add_argument('--single-run', action='store_true',
                    help='evaluate each population member with one mission '
                         '(N=1, validation N=1) instead of a Monte-Carlo batch')
    ap.add_argument('--wall-budget-s', type=float, default=None,
                    help='stop the search loop after this wall time [s]')
    ap.add_argument('--tag', default='')
    args = ap.parse_args()
    main(generations=args.generations, popsize=args.popsize, N=args.N,
         workers=args.workers, seed=args.seed, val_reps=args.val_reps,
         val_N=args.val_N, p50_limit=args.p50_limit_m,
         p95_limit=args.p95_limit_m, start_file=args.start_file, tag=args.tag,
         wall_budget_s=args.wall_budget_s, single_run=args.single_run,
         random_init=args.random_init, sigma0=args.sigma0)