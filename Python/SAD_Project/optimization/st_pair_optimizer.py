"""TESTING ONLY: CMA-ES over the free placement of two star trackers (fusion).

Four continuous parameters -- cant1, azim1, cant2, azim2 [deg] -- scored on the
same mounting cost as the grid sweeps: the mission attitude RMS plus the drift
the longest blind gap would cause.  The two heads are fused (`st_secondary = 2`),
so this is the true upper bound the hardware could reach, not a selection trick.

The objective is made *deterministic* in the parameters by fixing the
dispersion seeds (common random numbers), which is what CMA needs on a noisy
surface; the winner is then re-scored on held-out seeds.

    python -m SAD_Project.optimization.st_pair_optimizer --generations 60
"""
import argparse
import json
import math
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import cma

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'python'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'Python'))

import SAD_Project.optimization.bank_optimizer as B
import SAD_Project.optimization.bank_params as BP
import SAD_Project.optimization.st_mounting as SM
import sad_py

NAMES = ['cant1_deg', 'azim1_deg', 'cant2_deg', 'azim2_deg']
BOUNDS = [(20.0, 160.0), (0.0, 360.0), (20.0, 160.0), (0.0, 360.0)]
DEFAULTS = [100.0, 100.0, 100.0, 180.0]      # the joint grid optimum


def theta(path):
    J = json.load(open(path))
    names, _, _ = BP.space(4)
    return np.array([J['params'][n] for n in names], float)


def evaluate(th, x, seeds, runs=1, fusion=True):
    c1, z1, c2, z2 = (float(v) for v in x)
    c1 = min(max(c1, 20.0), 160.0)
    c2 = min(max(c2, 20.0), 160.0)
    z1 = z1 % 360.0
    z2 = z2 % 360.0
    scores, rms, gap, coast = [], [], [], []
    for sd in seeds:
        bp = B._bp(th, 4, True)
        bp.st_secondary = 2 if fusion else 0
        bp.st_mount_cant_deg = c1
        bp.st_mount_azim_deg = z1
        bp.st2_mount_cant_deg = c2
        bp.st2_mount_azim_deg = z2
        r = sad_py.run_mission_batch(int(runs), int(sd), bp)
        g = lambda k: float(np.nanmean(np.asarray(r[k], float)))
        g_gap = g('st_max_outage_s')
        drift = float(getattr(SM, 'MOUNT_DRIFT_DEG_S', 0.004))
        allow = float(getattr(SM, 'MOUNT_OUTAGE_ALLOW_S', 150.0))
        w = float(getattr(SM, 'MOUNT_W_OUTAGE', 0.25))
        scores.append(g('est_att_rms') + w * drift * max(g_gap - allow, 0.0))
        rms.append(g('est_att_rms')); gap.append(g_gap); coast.append(g('est_att_rms_coast'))
    return float(np.mean(scores)), dict(rms=float(np.mean(rms)), gap=float(np.mean(gap)),
                                        coast=float(np.mean(coast)),
                                        rms_max=float(np.max(rms)), gap_max=float(np.max(gap)))


def main():
    here = os.path.dirname(__file__)
    ap = argparse.ArgumentParser()
    ap.add_argument('--result', default=os.path.join(here, '..', 'results_opt',
                                                     'bank_current.json'))
    ap.add_argument('--generations', type=int, default=60)
    ap.add_argument('--popsize', type=int, default=10)
    ap.add_argument('--sigma0', type=float, default=15.0)
    ap.add_argument('--seed', type=int, default=7)
    ap.add_argument('--search-seeds', nargs='+', type=int, default=[4242, 91])
    ap.add_argument('--val-seeds', nargs='+', type=int, default=[4242, 91, 2024, 777, 31337, 5])
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--start', nargs=4, type=float, default=DEFAULTS)
    ap.add_argument('--tag', default='st_pair')
    a = ap.parse_args()

    th = theta(a.result)
    lo = [b[0] for b in BOUNDS]
    hi = [b[1] for b in BOUNDS]
    es = cma.CMAEvolutionStrategy(list(a.start), float(a.sigma0), inopts={
        'bounds': [lo, hi], 'popsize': int(a.popsize), 'seed': int(a.seed),
        'verbose': -9})
    pool = ThreadPoolExecutor(max_workers=max(1, a.workers))
    t0 = time.perf_counter()
    best_x, best_score, history = np.array(a.start, float), float('inf'), []
    try:
        for gen in range(a.generations):
            xs = es.ask()
            futs = [pool.submit(evaluate, th, np.array(x, float), a.search_seeds) for x in xs]
            res = [f.result() for f in futs]
            costs = [r[0] for r in res]
            es.tell(xs, costs)
            k = int(np.argmin(costs))
            if costs[k] < best_score:
                best_score, best_x = float(costs[k]), np.array(xs[k], float)
            history.append(dict(gen=gen + 1, best=float(np.min(costs)),
                                mean=float(np.mean(costs))))
            if (gen + 1) % 10 == 0 or gen == 0:
                print('gen %2d  best %.4f  mean %.4f  x = [%5.1f %5.1f %5.1f %5.1f]'
                      % (gen + 1, min(costs), float(np.mean(costs)), *xs[k]), flush=True)
    finally:
        pool.shutdown()

    # held-out validation, and the same pair without the second head
    val_score, val = evaluate(th, best_x, a.val_seeds)
    one_score, one = evaluate(th, best_x, a.val_seeds, fusion=False)
    print('\nCMA optimum: cant1 %.1f azim1 %.1f  cant2 %.1f azim2 %.1f'
          % tuple(best_x))
    print('  search score %.4f (2 fixed seeds), held-out %.4f' % (best_score, val_score))
    print('  held-out: rms %.4f  gap %.0f s  coast %.3f' % (val['rms'], val['gap'], val['coast']))
    print('  one head at the same cant1/azim1: rms %.4f  gap %.0f s' % (one['rms'], one['gap']))
    print('  time %.1f s' % (time.perf_counter() - t0))

    out = os.path.join(here, '..', 'results_opt', 'st_pair_result_%s.json' % a.tag)
    with open(out, 'w') as f:
        json.dump({'note': 'TESTING ONLY, two heads, fusion, CMA over both placements',
                   'params': dict(zip(NAMES, [float(v) for v in best_x])),
                   'search_score': best_score, 'val_score': val_score,
                   'val': val, 'one_head': one,
                   'generations': a.generations, 'popsize': a.popsize,
                   'sigma0': a.sigma0, 'seed': a.seed,
                   'search_seeds': a.search_seeds, 'val_seeds': a.val_seeds,
                   'history': history}, f, indent=2)
    print('wrote %s' % out)


if __name__ == '__main__':
    main()