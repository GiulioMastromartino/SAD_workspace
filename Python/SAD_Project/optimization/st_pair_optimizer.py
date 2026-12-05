"""CMA-ES over the placement of two star trackers + the roll-manoeuvre budget.

Continuous parameters:

  cant1, azim1, cant2, azim2 [deg]   the two head placements
  roll_n                            bias engagements the roll-avoid law may make
                                    (0 = unlimited / old continuous law)
  roll_amp_deg                      |bias| clamp [deg]
  roll_rate_deg_s                   bias slew limit [deg/s]
  roll_dwell_s                      dwell between engagements [s]

During the mission the payload constrains only +X, so rolling about it sweeps
the canted tracker boresight out of the Earth-limb keep-out and shortens the
blind gap.  The roll costs propellant, so the score is

    est_att_rms + w_outage * max(gap - allow, 0) + fuel_weight * fuel_used

The two heads are fused (`st_secondary = 2`).  The objective is deterministic
in the parameters (fixed dispersion seeds, common random numbers); the winner
is re-scored on held-out seeds.

    python -m SAD_Project.optimization.st_pair_optimizer --generations 60 \
        --fuel-weight 100
    # reference without the roll law:
    ... --no-roll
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

NAMES = ['cant1_deg', 'azim1_deg', 'cant2_deg', 'azim2_deg',
         'roll_n', 'roll_amp_deg', 'roll_rate_deg_s', 'roll_dwell_s']
BOUNDS = [(20.0, 160.0), (0.0, 360.0), (20.0, 160.0), (0.0, 360.0),
          (0.0, 12.0), (0.0, 90.0), (0.02, 3.0), (0.0, 300.0)]
# joint grid optimum + the old continuous roll law
DEFAULTS = [100.0, 100.0, 100.0, 180.0, 0.0, 60.0, 1.0, 0.0]

FUEL_WEIGHT_DEG_PER_KG = 100.0   # objective deg per kg of propellant


def theta(path):
    J = json.load(open(path))
    names, _, _ = BP.space(4)
    return np.array([J['params'][n] for n in names], float)


def evaluate(th, x, seeds, runs=1, fusion=True,
             fuel_weight=FUEL_WEIGHT_DEG_PER_KG, roll=True):
    c1, z1, c2, z2, rn, ramp, rrate, rdwell = (float(v) for v in x)
    c1 = min(max(c1, 20.0), 160.0)
    c2 = min(max(c2, 20.0), 160.0)
    z1 = z1 % 360.0
    z2 = z2 % 360.0
    rn = int(round(max(0.0, rn)))
    ramp = min(max(ramp, 0.0), 90.0)
    rrate = max(0.02, rrate)
    rdwell = max(0.0, rdwell)

    scores, rms, gap, coast, fuel = [], [], [], [], []
    for sd in seeds:
        bp = B._bp(th, 4, True)
        bp.st_secondary = 2 if fusion else 0
        bp.qraukf_n_st_heads = 2 if fusion else 1
        bp.st_mount_cant_deg = c1
        bp.st_mount_azim_deg = z1
        bp.st2_mount_cant_deg = c2
        bp.st2_mount_azim_deg = z2
        bp.point_roll_avoid = bool(roll)
        bp.point_roll_max_deg = ramp
        bp.point_roll_rate_deg_s = rrate
        bp.point_roll_n = rn
        bp.point_roll_dwell_s = rdwell
        r = sad_py.run_mission_batch(int(runs), int(sd), bp)
        g = lambda k: float(np.nanmean(np.asarray(r[k], float)))
        g_gap = g('st_max_outage_s')
        g_fuel = g('fuel_used')
        drift = float(getattr(SM, 'MOUNT_DRIFT_DEG_S', 0.004))
        allow = float(getattr(SM, 'MOUNT_OUTAGE_ALLOW_S', 150.0))
        w = float(getattr(SM, 'MOUNT_W_OUTAGE', 0.25))
        os_pen = w * drift * max(g_gap - allow, 0.0)
        scores.append(g('est_att_rms') + os_pen + float(fuel_weight) * g_fuel)
        rms.append(g('est_att_rms'))
        gap.append(g_gap)
        coast.append(g('est_att_rms_coast'))
        fuel.append(g_fuel)
    return float(np.mean(scores)), dict(
        rms=float(np.mean(rms)), gap=float(np.mean(gap)),
        coast=float(np.mean(coast)), fuel=float(np.mean(fuel)),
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
    ap.add_argument('--start', nargs=8, type=float, default=DEFAULTS)
    ap.add_argument('--fuel-weight', type=float, default=FUEL_WEIGHT_DEG_PER_KG,
                    help='objective deg per kg of propellant')
    ap.add_argument('--no-roll', dest='roll', action='store_false',
                    help='disable the roll-avoid law (reference)')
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
            futs = [pool.submit(evaluate, th, np.array(x, float), a.search_seeds,
                               1, True, a.fuel_weight, a.roll) for x in xs]
            res = [f.result() for f in futs]
            costs = [r[0] for r in res]
            es.tell(xs, costs)
            k = int(np.argmin(costs))
            if costs[k] < best_score:
                best_score, best_x = float(costs[k]), np.array(xs[k], float)
            history.append(dict(gen=gen + 1, best=float(np.min(costs)),
                                mean=float(np.mean(costs))))
            if (gen + 1) % 10 == 0 or gen == 0:
                print('gen %2d  best %.4f  mean %.4f  x = [%5.1f %5.1f %5.1f %5.1f '
                      'n%2d %4.1f %4.2f %5.1f]'
                      % (gen + 1, min(costs), float(np.mean(costs)), *xs[k]),
                      flush=True)
    finally:
        pool.shutdown()

    val_score, val = evaluate(th, best_x, a.val_seeds, 1, True, a.fuel_weight, a.roll)
    one_score, one = evaluate(th, best_x, a.val_seeds, 1, False, a.fuel_weight, a.roll)
    print('\nCMA optimum: cant1 %.1f azim1 %.1f  cant2 %.1f azim2 %.1f  '
          'roll n %d amp %.1f rate %.2f dwell %.1f'
          % tuple(best_x))
    print('  search score %.4f (2 fixed seeds), held-out %.4f' % (best_score, val_score))
    print('  held-out: rms %.4f  gap %.0f s  coast %.3f  fuel %.5f kg'
          % (val['rms'], val['gap'], val['coast'], val['fuel']))
    print('  one head at the same placement/roll: rms %.4f  gap %.0f s  fuel %.5f kg'
          % (one['rms'], one['gap'], one['fuel']))
    print('  fuel weight %.1f deg/kg   roll %s' % (a.fuel_weight, a.roll))
    print('  time %.1f s' % (time.perf_counter() - t0))

    out = os.path.join(here, '..', 'results_opt', 'st_pair_result_%s.json' % a.tag)
    with open(out, 'w') as f:
        json.dump({'note': 'TESTING ONLY, two heads, fusion, CMA over both placements '
                           'and the roll-manoeuvre budget; fuel-penalised',
                   'params': dict(zip(NAMES, [float(v) for v in best_x])),
                   'search_score': best_score, 'val_score': val_score,
                   'val': val, 'one_head': one,
                   'fuel_weight_deg_per_kg': a.fuel_weight, 'roll': bool(a.roll),
                   'generations': a.generations, 'popsize': a.popsize,
                   'sigma0': a.sigma0, 'seed': a.seed,
                   'search_seeds': a.search_seeds, 'val_seeds': a.val_seeds,
                   'history': history}, f, indent=2)
    print('wrote %s' % out)


if __name__ == '__main__':
    main()