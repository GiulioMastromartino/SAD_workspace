"""How big is the feasible island?

The 250-generation production run started from the hand-tuned DEFAULTS.  This
script probes the neighbourhood of DEFAULTS in log space to find how far the
parameters can move before the mission fails, i.e. the size of the region the
CMA-ES was actually searching.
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
LOGL, LOGU = np.log(LB), np.log(UB)
x0 = np.log(np.array(DEFAULTS, float))


def cost(theta, seed=42, n=20):
    bp, _ = build_batch_params(theta, disperse=True, timing=False)
    res = sad_py.run_mission_batch(n, seed, bp)
    costs, _ = reduce_costs(res)
    return float(np.mean(costs))


rng = np.random.default_rng(3)
print('success rate vs log-space sigma around DEFAULTS (60 samples each):')
print('  sigma 0 = the DEFAULTS point itself')
for sigma in (0.0, 0.1, 0.2, 0.3, 0.4, 0.6, 0.8, 1.0):
    if sigma == 0.0:
        c = cost(np.exp(x0))
        print(f'    sigma {sigma:4.1f}: cost {c:9.5f}  (success: {c < 10})')
        continue
    ok = 0
    cs = []
    for _ in range(60):
        d = rng.normal(0.0, sigma, size=len(x0))
        th = np.exp(np.clip(x0 + d, LOGL, LOGU))
        c = cost(th)
        cs.append(c)
        if c < 10.0:
            ok += 1
    cs = np.array(cs)
    print(f'    sigma {sigma:4.1f}: success {ok:2d}/60   cost median {np.median(cs):9.4f}  '
          f'min {cs.min():9.4f}')

print()
print('per-parameter sensitivity: move ONE parameter over its whole range,')
print('others at DEFAULTS (cost < 10 means the mission still succeeds):')
for i, n in enumerate(PARAM_NAMES):
    row = []
    for frac in (0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0):
        v = np.exp(LOGL[i] + frac * (LOGU[i] - LOGL[i]))
        th = np.array(DEFAULTS, float).copy()
        th[i] = v
        c = cost(th)
        row.append((frac, v, c))
    ok_fracs = [f for f, v, c in row if c < 10.0]
    print(f'  {n:12s} feasible over {min(ok_fracs)*100 if ok_fracs else 0:.0f}%-'
          f'{max(ok_fracs)*100 if ok_fracs else 0:.0f}% of its log range'
          if ok_fracs else f'  {n:12s} never feasible')
    for f, v, c in row:
        print(f'      {f*100:5.0f}%  {n}={v:<12.5g} cost={c:10.4f}{"" if c < 10 else "   FAIL"}')
