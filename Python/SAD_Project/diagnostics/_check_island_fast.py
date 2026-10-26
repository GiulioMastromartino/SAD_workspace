"""Feasible-island probe around DEFAULTS (reduced MC budget for runtime).

Answers the report's P1 claim: "sigma<=0.2 in log space ~100% success,
sigma=0.4 -> 50%" and the per-parameter feasibility windows.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'python'))
import numpy as np
import sad_py
from SAD_Project.optimization.objective import build_batch_params, reduce_costs, VIOLATION_COST
from SAD_Project.optimization.params import BOUNDS, PARAM_NAMES, DEFAULTS

LB = np.array([b[0] for b in BOUNDS]); UB = np.array([b[1] for b in BOUNDS])
LOGL, LOGU = np.log(LB), np.log(UB)
x0 = np.log(np.array(DEFAULTS, float))
N = int(os.environ.get('MC_N', '8'))
NSAMP = int(os.environ.get('NSAMP', '30'))

def cost(theta, seed=42, n=None):
    bp, _ = build_batch_params(theta, disperse=True, timing=False)
    res = sad_py.run_mission_batch(n or N, seed, bp)
    costs, _ = reduce_costs(res)
    return float(np.mean(costs))

print(f'success rate vs log-space sigma around DEFAULTS ({NSAMP} samples each, N={N}):')
rng = np.random.default_rng(3)
for sigma in (0.0, 0.1, 0.2, 0.3, 0.4, 0.6):
    if sigma == 0.0:
        c = cost(np.exp(x0)); print(f'    sigma {sigma:4.1f}: cost {c:9.5f}  (success: {c < VIOLATION_COST})'); continue
    ok = 0; cs = []
    for _ in range(NSAMP):
        th = np.exp(np.clip(x0 + rng.normal(0.0, sigma, size=len(x0)), LOGL, LOGU))
        c = cost(th); cs.append(c)
        if c < VIOLATION_COST: ok += 1
    cs = np.array(cs)
    print(f'    sigma {sigma:4.1f}: success {ok:2d}/{NSAMP}   cost median {np.median(cs):9.4f}  min {cs.min():9.4f}')

print()
print('per-parameter sweep (one parameter moved over its log range, others at DEFAULTS):')
for i, nm in enumerate(PARAM_NAMES):
    row = []
    for frac in (0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0):
        v = np.exp(LOGL[i] + frac*(LOGU[i]-LOGL[i]))
        th = np.array(DEFAULTS, float).copy(); th[i] = v
        row.append((frac, v, cost(th)))
    okf = [f for f, v, c in row if c < VIOLATION_COST]
    span = f'{min(okf)*100:.0f}%-{max(okf)*100:.0f}%' if okf else 'never'
    print(f'  {nm:12s} feasible over {span} of its log range')
    for f, v, c in row:
        print(f'      {f*100:5.0f}%  {nm}={v:<12.5g} cost={c:10.4f}{"" if c < VIOLATION_COST else "   FAIL"}')
