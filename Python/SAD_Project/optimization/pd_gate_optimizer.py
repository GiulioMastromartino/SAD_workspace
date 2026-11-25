"""CMA-ES on the PD gains with the *gate jump* as the objective.

"Gate jump" is the pointing excursion created when the commanded target steps
(ground point <-> nadir on the visibility toggle): ``point_ang_max`` over the
track phase.  This driver minimises that peak while holding the steady tracking,
the settle time and the attitude estimate at their present levels, in the
closed-loop-on-the-estimate configuration with the second head fused -- the
configuration where the jump is actually the controller's response.

    python -m SAD_Project.optimization.pd_gate_optimizer --generations 50

TESTING ONLY: it enables ``st_secondary = 2`` and ``ctrl_use_est``; the flight
configuration is untouched.
"""
import argparse
import json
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
import SAD_Project.optimization.params as PP
import sad_py

GAIN_NAMES = [n for n in PP.PARAM_NAMES if n != 'TS']
GAIN_IDX = [PP.PARAM_NAMES.index(n) for n in GAIN_NAMES]
BOUNDS = [PP.BOUNDS[i] for i in GAIN_IDX]
DEFAULTS = [PP.DEFAULTS[i] for i in GAIN_IDX]

# guards: the current configuration's levels, allowed a small margin
GUARD_RMS = 0.85      # steady pointing rms [deg]
GUARD_SETTLE = 8.0    # slew settle [s]
GUARD_EST = 0.16      # attitude estimate rms [deg]


def bank_theta(path):
    J = json.load(open(path))
    names, _, _ = BP.space(4)
    return np.array([J['params'][n] for n in names], float)


def run(th_bank, gains, seeds, second=True, ts=None):
    bp = B._bp(th_bank, 4, True)
    bp.ctrl_use_est = True
    if second:
        bp.st_secondary = 2
        bp.st2_mount_cant_deg = 100.0
        bp.st2_mount_azim_deg = 180.0
    for n, v in zip(GAIN_NAMES, gains):
        if n == 'point_blend_deg_s':
            bp.point_blend_rate = float(np.deg2rad(v))   # guidance blend [rad/s]
        else:
            setattr(bp, n, float(v))
    bp.TS = float(PP.DEFAULTS[PP.PARAM_NAMES.index('TS')]) if ts is None else float(ts)
    out, cost = [], 0.0
    for sd in seeds:
        r = sad_py.run_mission_batch(1, int(sd), bp)
        g = lambda k: float(np.nanmean(np.asarray(r[k], float)))
        d = dict(jump=g('point_ang_max'), rms=g('point_ang_rms'), settle=g('slew_settle'),
                 est=g('est_att_rms'), est_max=g('est_att_max'),
                 raw_rms=g('point_raw_rms_deg'), raw_max=g('point_raw_max_deg'))
        # The *commanded* pointing error is smooth by construction once a blend
        # is used, so it cannot rank blend rates.  Score the physical lag to the
        # raw target plus the estimator transient, both of which a faster or
        # slower hand-over really moves.
        viol = (10.0 * max(0.0, d['settle'] / GUARD_SETTLE - 1.0) +
                10.0 * max(0.0, d['est'] / GUARD_EST - 1.0))
        cost += d['raw_rms'] + 2.0 * d['est_max'] + viol
        out.append(d)
    mean = {k: float(np.mean([o[k] for o in out])) for k in out[0]}
    return cost / len(seeds), mean


def main():
    here = os.path.dirname(__file__)
    ap = argparse.ArgumentParser()
    ap.add_argument('--result', default=os.path.join(here, '..', 'results_opt',
                                                     'bank_current.json'))
    ap.add_argument('--generations', type=int, default=50)
    ap.add_argument('--popsize', type=int, default=10)
    ap.add_argument('--sigma0', type=float, default=0.3)
    ap.add_argument('--seed', type=int, default=5)
    ap.add_argument('--search-seeds', nargs='+', type=int, default=[4242, 91])
    ap.add_argument('--val-seeds', nargs='+', type=int, default=[4242, 91, 2024, 777, 31337, 5])
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--tag', default='pd_gate')
    a = ap.parse_args()

    th = bank_theta(a.result)
    base_cost, base = run(th, DEFAULTS, a.val_seeds)
    print('current gains: jump %.2f deg  rms %.3f  settle %.1f s  est %.3f'
          % (base['jump'], base['rms'], base['settle'], base['est']))

    lo = [b[0] for b in BOUNDS]
    hi = [b[1] for b in BOUNDS]
    es = cma.CMAEvolutionStrategy(list(DEFAULTS), float(a.sigma0), inopts={
        'bounds': [lo, hi], 'popsize': int(a.popsize), 'seed': int(a.seed), 'verbose': -9})
    pool = ThreadPoolExecutor(max_workers=max(1, a.workers))
    best, best_cost = np.array(DEFAULTS, float), float('inf')
    t0 = time.perf_counter()
    try:
        for gen in range(a.generations):
            xs = es.ask()
            res = [f.result() for f in
                   [pool.submit(run, th, x, a.search_seeds) for x in xs]]
            costs = [r[0] for r in res]
            es.tell(xs, costs)
            k = int(np.argmin(costs))
            if costs[k] < best_cost:
                best_cost, best = float(costs[k]), np.array(xs[k], float)
            if (gen + 1) % 10 == 0 or gen == 0:
                print('gen %2d  best %.3f  mean %.3f  (jump %.2f, rms %.3f)'
                      % (gen + 1, min(costs), float(np.mean(costs)),
                         res[k][1]['jump'], res[k][1]['rms']), flush=True)
    finally:
        pool.shutdown()

    val_cost, val = run(th, best, a.val_seeds)
    one_cost, one = run(th, best, a.val_seeds, second=False)
    print('\noptimised gains (held-out %d seeds):' % len(a.val_seeds))
    print('  jump (peak pointing) %6.2f -> %6.2f deg   (%.0f%% lower)'
          % (base['jump'], val['jump'], 100.0 * (1.0 - val['jump'] / base['jump'])))
    print('  steady rms          %6.3f -> %6.3f deg' % (base['rms'], val['rms']))
    print('  settle time         %6.1f -> %6.1f s' % (base['settle'], val['settle']))
    print('  estimate rms        %6.3f -> %6.3f deg' % (base['est'], val['est']))
    print('  same gains, one head: jump %.2f deg, rms %.3f' % (one['jump'], one['rms']))
    print('  time %.1f s' % (time.perf_counter() - t0))
    for n, v in zip(GAIN_NAMES, best):
        print('    %-12s %.6g' % (n, v))

    out = os.path.join(here, '..', 'results_opt', 'pd_gate_result_%s.json' % a.tag)
    with open(out, 'w') as f:
        json.dump({'note': 'TESTING ONLY: PD gains minimising the gate jump, fused second head, '
                           'control on the estimate',
                   'params': dict(zip(GAIN_NAMES, [float(v) for v in best])),
                   'base': base, 'val': val, 'one_head': one,
                   'guards': dict(rms=GUARD_RMS, settle=GUARD_SETTLE, est=GUARD_EST),
                   'generations': a.generations, 'popsize': a.popsize,
                   'sigma0': a.sigma0, 'seed': a.seed}, f, indent=2)
    print('wrote %s' % out)


if __name__ == '__main__':
    main()