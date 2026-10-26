"""Characterise the cost landscape the CMA-ES actually sees.

Samples the 10-D search box log-uniformly, scores every sample, and reports the
distribution of costs.  The question: is the landscape a smooth surface the
optimiser can follow, or a cliff (success ~ constant cost, failure ~ 50)?
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'python'))
import numpy as np
import sad_py
from SAD_Project.optimization.objective import build_batch_params, reduce_costs
from SAD_Project.optimization.params import BOUNDS, PARAM_NAMES, DEFAULTS

LB = np.array([b[0] for b in BOUNDS])
UB = np.array([b[1] for b in BOUNDS])
LOGL = np.log(LB)
LOGU = np.log(UB)


def cost(theta, seed=42, n=20):
    bp, _ = build_batch_params(theta, disperse=True, timing=False)
    res = sad_py.run_mission_batch(n, seed, bp)
    costs, _ = reduce_costs(res)
    return float(np.mean(costs))


rng = np.random.default_rng(7)
M = 60
pts = np.exp(rng.uniform(LOGL, LOGU, size=(M, len(LB))))
costs = np.array([cost(p) for p in pts])

# the same points re-scored at a different MC seed (a different "generation")
costs2 = np.array([cost(p, seed=77) for p in pts])

ok = costs < 10.0
print(f'{M} log-uniform random points in the search box')
print(f'  "success" (cost < 10)     : {ok.sum()}/{M}')
print(f'  "failure" (cost >= 10)    : {(~ok).sum()}/{M}')
print()
if ok.sum() > 1:
    print(f'  among successes: cost min {costs[ok].min():.6f}  max {costs[ok].max():.6f}  '
          f'std {costs[ok].std():.6f}  (relative spread '
          f'{100*(costs[ok].max()-costs[ok].min())/costs[ok].mean():.2f}%)')
    print(f'  among successes: same points at MC seed 77 -> std {costs2[ok].std():.6f}')
    d = costs[ok] - costs2[ok]
    print(f'  seed-to-seed change for the SAME point: std {d.std():.6f}  '
          f'max|change| {np.abs(d).max():.6f}')
    print()
    print(f'  >>> within the successful region the cost spread is '
          f'{costs[ok].std():.6f},')
    print(f'      while re-scoring the same point with a different MC seed moves it by '
          f'{d.std():.6f}.')
    print(f'      ratio (seed noise / gain signal) = {d.std()/max(costs[ok].std(),1e-12):.2f}x')
print()
order = np.argsort(costs)
print('  10 lowest-cost random points:')
for i in order[:10]:
    print(f'    cost {costs[i]:9.5f} (seed77: {costs2[i]:9.5f})  '
          + ' '.join(f'{n}={v:.4g}' for n, v in zip(PARAM_NAMES, pts[i])))
