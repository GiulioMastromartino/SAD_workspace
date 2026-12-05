"""CMA-ES over the attitude filter bank (Lab 2 Task 6 pattern for estimators).

One vector holds everything: the four members' QRAUKF tunings and the
schedule's thresholds.  The score is the mission attitude error of the
*published* estimate (0.5 track + 0.5 settle + 0.25 max, the same shape as the
single-filter drivers) plus the star-tracker duty penalty, so the bank is
tuned end to end -- no member and no threshold is set by hand.

    python -m SAD_Project.optimization.bank_optimizer --generations 25 --popsize 25 --N 25

Writes results_opt/bank_result_<tag>.json.
"""
import json
import math
import os
import sys
import time

import numpy as np
import cma

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'python'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'Python'))

import SAD_Project.core.config as C
from SAD_Project.optimization import bank_params as BP
from SAD_Project.optimization import st_mounting as SM
from SAD_Project.optimization.objective import VIOLATION_COST, build_batch_params
from SAD_Project.optimization.params import DEFAULTS as MISSION_DEFAULTS
import sad_py

EST_MAX_ERR_DEG = 1.0
MOUNT_CANT, MOUNT_AZIM = 53.5, 145.0        # cost-sweep optimum (duty knee + accuracy)


def _bp(theta, n_total, catalogue, two_head=False, st_performance=None):
    bp, _ = build_batch_params(np.array(MISSION_DEFAULTS, float),
                               disperse=True, timing=False, estimator=True)
    bp.att_ukf = True
    bp.est_qraukf = True
    bp.est_variant = 1
    BP.apply(bp, theta, n_total)
    # Cadence override for the whole toolchain: the filter should run at the
    # measurement cadence (5 Hz frames -> 0.2 s), and the tuning is
    # cadence-specific, so the re-tune and every comparison must agree on it.
    _ovr = os.environ.get('SAD_TRACK_DT')
    if _ovr:
        bp.track_dt = float(_ovr)
    if catalogue:
        bp.star_tracker_model = 2
        bp.st_mount_cant_deg = MOUNT_CANT
        bp.st_mount_azim_deg = MOUNT_AZIM
    if two_head:
        # The fused design point from the roll-aware placement CMA
        # (results_opt/st_pair_result_roll.json): primary 59.9/99.2,
        # secondary 97.3/193.1, and the near-zero roll budget the fuel term
        # chose (n 2, 63 deg, 0.04 deg/s, dwell 44 s).  The flight mode above
        # stays the single-head 53.5/145.
        bp.st_secondary = 2
        bp.st_mount_cant_deg = 59.8798
        bp.st_mount_azim_deg = 99.2498
        bp.st2_mount_cant_deg = 97.3300
        bp.st2_mount_azim_deg = 193.1053
        bp.qraukf_n_st_heads = 2
        bp.point_roll_avoid = True
        bp.point_roll_max_deg = 63.4421
        bp.point_roll_rate_deg_s = 0.043164
        bp.point_roll_n = 2
        bp.point_roll_dwell_s = 44.4112
        if not os.environ.get('SAD_TRACK_DT'):
            bp.track_dt = 0.2
    if st_performance:
        from SAD_Project.optimization import st_performance as SP
        SP.apply(bp, st_performance)
    return bp


def evaluate(theta, n_total=4, N=25, seed=7, catalogue=True, two_head=False):
    """Score one bank vector: the published estimate's mission error [deg]."""
    bp = _bp(theta, n_total, catalogue, two_head)
    res = sad_py.run_mission_batch(N, seed, bp)
    track = np.array(res['est_att_rms_track'], float)
    settle = np.array(res['est_att_rms_settle'], float)
    failed = np.array(res['failed'], int)
    reached = np.array(res['reached_track'], int)
    pen = SM.cost(res) if catalogue else 0.0
    if failed.sum() > 0 or reached.sum() < N:
        return VIOLATION_COST + 1e3 + pen, 1e3, pen
    mean_err = 0.5 * float(np.mean(track)) + 0.5 * float(np.mean(settle)) \
        + 0.25 * float(np.max(track))
    if not np.isfinite(mean_err):
        return VIOLATION_COST + 1e3 + pen, mean_err, pen
    if mean_err > EST_MAX_ERR_DEG:
        return VIOLATION_COST + mean_err + pen, mean_err, pen
    return mean_err + pen, mean_err, pen


def run(generations=25, popsize=25, N=25, workers=4, seed=7, n_total=4,
        sigma0=0.4, tag='bank4', catalogue=True, start=None, two_head=False):
    t0 = time.perf_counter()
    names, bounds, defaults = BP.space(n_total)
    lb = np.array([b[0] for b in bounds])
    ub = np.array([b[1] for b in bounds])
    # A warm start refines the incumbent instead of re-exploring from the
    # module defaults: with a 32-D space and a transient-dominated score the
    # cold search reliably lands *worse* than the vector it should be improving.
    base = np.array(defaults, float)
    if start is not None:
        base = np.array([float(start.get(n, defaults[i])) for i, n in enumerate(names)])
    x0 = np.log(np.clip(base, lb, ub))
    lb_log, ub_log = np.log(lb), np.log(ub)

    master = np.random.default_rng(seed)
    gen_seeds = [int(s) for s in master.integers(0, 2**31 - 1, size=generations)]

    from concurrent.futures import ThreadPoolExecutor
    pool = ThreadPoolExecutor(max_workers=workers) if workers > 1 else None
    history = []
    es = cma.CMAEvolutionStrategy(list(x0), float(sigma0), inopts={
        'popsize': int(popsize), 'verbose': -9, 'seed': int(seed)})
    best_cost, best_theta = 1e18, x0.copy()
    try:
        for gen in range(generations):
            xs = es.ask()
            thetas = [np.exp(np.clip(np.array(x), lb_log, ub_log)) for x in xs]
            st = int(gen_seeds[gen])
            if pool is not None:
                futs = [pool.submit(evaluate, th, n_total, N, st, catalogue,
                                    two_head) for th in thetas]
                res = [f.result() for f in futs]
            else:
                res = [evaluate(th, n_total, N, st, catalogue, two_head)
                       for th in thetas]
            costs = [r[0] for r in res]
            es.tell(xs, costs)
            j = int(np.argmin(costs))
            if costs[j] < best_cost:
                best_cost, best_theta = float(costs[j]), thetas[j].copy()
            history.append({'gen': gen + 1, 'best': float(np.min(costs)),
                            'mean': float(np.mean(costs))})
            print('gen %2d  best %9.4f  mean %9.4f  (err %.4f deg, pen %.3f)'
                  % (gen + 1, min(costs), float(np.mean(costs)),
                     res[j][1], res[j][2]), flush=True)
    finally:
        if pool is not None:
            pool.shutdown()

    # held-out validation
    costs, errs, pens = [], [], []
    for k in range(4):
        c, e, p = evaluate(best_theta, n_total, 30, 100000 + seed + k,
                           catalogue, two_head)
        costs.append(c); errs.append(e); pens.append(p)
    # What the mounting and the sensor actually buy, reported next to the
    # score so "achieved vs floor" is visible in every stored result.
    probe = sad_py.run_mission_batch(
        2, 987654, _bp(best_theta, n_total, catalogue, two_head))
    out = {
        'filter': 'bank', 'members': n_total, 'catalogue': bool(catalogue),
        'two_head': bool(two_head),
        'effective_floor_as': 3600.0 * SM.floor_deg(probe),
        'st_frame_rms_as': 3600.0 * SM.frame_error_deg(probe),
        'mounting_cost_deg': SM.cost(probe),
        'st_duty': float(np.nanmean(np.asarray(probe.get('st_geom_frac', [np.nan]), float))),
        'disturbances': 'default',
        'params': dict(zip(names, [float(x) for x in best_theta])),
        'best_cost': float(best_cost),
        'val_err_deg': float(np.mean(errs)),
        'val_err_sem': float(np.std(errs, ddof=1) / math.sqrt(len(errs))),
        'val_penalty_deg': float(np.mean(pens)),
        'generations': generations, 'popsize': popsize, 'N': N,
        'workers': workers, 'seed': seed, 'sigma0': sigma0,
        'history': history, 'time_s': time.perf_counter() - t0,
    }
    path = os.path.join(os.path.dirname(__file__), '..', 'results_opt',
                        'bank_result_%s.json' % tag)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        json.dump(out, f, indent=2)
    print('\nbest cost %.4f, held-out error %.4f +- %.4f deg -> %s'
          % (best_cost, out['val_err_deg'], out['val_err_sem'], path))
    print('effective floor %.1f arcsec (frame %.1f arcsec), mounting cost %.4f deg, duty %.2f%%'
          % (out['effective_floor_as'], out['st_frame_rms_as'],
             out['mounting_cost_deg'], 100.0 * out['st_duty']))
    for n, v in zip(names, best_theta):
        print('  %-14s %12.6g' % (n, v))
    return out


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser(description='CMA-ES over the attitude filter bank')
    ap.add_argument('--generations', type=int, default=25)
    ap.add_argument('--popsize', type=int, default=25)
    ap.add_argument('--N', type=int, default=25)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--seed', type=int, default=7)
    ap.add_argument('--members', type=int, default=4)
    ap.add_argument('--sigma0', type=float, default=0.4)
    ap.add_argument('--tag', default='bank4')
    ap.add_argument('--start-vector', default=None,
                    help='JSON with a "params" dict to refine (warm start)')
    ap.add_argument('--basilisk', action='store_true',
                    help='score on the simple tracker instead of the catalogue')
    ap.add_argument('--two-head', action='store_true',
                    help='score the fused design point (two heads, per-head '
                         'filter, 0.2 s) instead of the flight mission')
    a = ap.parse_args()
    start = None
    if a.start_vector:
        start = json.load(open(a.start_vector))['params']
    run(generations=a.generations, popsize=a.popsize, N=a.N, workers=a.workers,
        seed=a.seed, n_total=a.members, sigma0=a.sigma0, tag=a.tag,
        catalogue=not a.basilisk, start=start, two_head=a.two_head)