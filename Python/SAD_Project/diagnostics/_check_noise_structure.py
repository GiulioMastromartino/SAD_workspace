"""Characterise the noise in the optimizer's objective.

The optimizer scores a candidate with ``run_mission_batch(N, seed + gen, bp)``.
The report says this noise is "24x the signal".  Before changing it we need to
know WHAT the noise is:

  A) is it Gaussian at all?
  B) which cost term carries the variance?
  C) how does the score's spread scale with N?
  D) how much of it is the heavy tail of failed runs?
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'python'))
import numpy as np
import sad_py
from SAD_Project.core import config as C
from SAD_Project.optimization.objective import build_batch_params, reduce_costs, threshold_cost
from SAD_Project.optimization.params import PARAM_NAMES, DEFAULTS

RES = os.path.join(os.path.dirname(__file__), '..', 'results_opt', 'opt_result.json')
with open(RES) as f:
    d = json.load(f) if False else None
import json
with open(RES) as f:
    d = json.load(f)
theta = np.array([d['params'][n] for n in PARAM_NAMES], float)

def batch(N, seed):
    bp, _ = build_batch_params(theta, disperse=True, timing=False)
    res = sad_py.run_mission_batch(N, seed, bp)
    costs, run_data = reduce_costs(res)
    return np.array(costs, float), res, run_data

print('=' * 78)
print('A) per-run cost distribution at the production optimum (N=300, seed 42)')
print('=' * 78)
c, res, rd = batch(300, 42)
box = np.array(res['box_max'], float)
cone = np.array(res['track_ang_max'], float)
rate = np.array(res['final_rate'], float)
failed = np.array(res['failed'])
reached = np.array(res['reached_track'])
box_c = np.array([threshold_cost(b, C.ORBIT_BOX_KM, C.COST_BOX_WEIGHT, C.COST_EXP_RATE) for b in box])
cone_c = np.array([threshold_cost(x, C.SUN_KEEP_IN_CONE_DEG, C.COST_CONE_WEIGHT, C.COST_EXP_RATE) for x in cone])
print(f'  cost   : mean {c.mean():.6f}  std {c.std(ddof=1):.6f}  min {c.min():.6f}  max {c.max():.6f}')
print(f'  failures {int(failed.sum())}/{len(c)}   not-reached {int((reached==0).sum())}')
print(f'  box_cost : mean {box_c.mean():.6f}  std {box_c.std(ddof=1):.6f}   ({100*box_c.std(ddof=1)/c.std(ddof=1):.0f}% of the total std)')
print(f'  cone_cost: mean {cone_c.mean():.6f}  std {cone_c.std(ddof=1):.6f}')
print(f'  final_rate: mean {rate.mean():.3e}  std {rate.std(ddof=1):.3e}')
print(f'  box_max  : mean {box.mean():.3f} km  std {box.std(ddof=1):.3f}  min {box.min():.3f}  max {box.max():.3f}')
print()
print('  quantiles of the per-run cost:')
qs = [0, 1, 5, 25, 50, 75, 95, 99, 100]
print('   ', '  '.join(f'p{q}={np.percentile(c,q):.5f}' for q in qs))
mu, sd = c.mean(), c.std(ddof=1)
z = (c - mu)/sd
print(f'  Gaussianity: skew {float(((c-mu)**3).mean()/sd**3):+.3f}  '
      f'excess kurtosis {float(((c-mu)**4).mean()/sd**4 - 3):+.3f}  '
      f'frac |z|>2: {np.mean(np.abs(z)>2):.3f} (Gaussian: 0.046)')
print()
print('  variance decomposition (per-run):')
parts = {'box': box_c, 'cone': cone_c, 'rate': rate}
tot = sum(p.var() for p in parts.values())
for k, v in parts.items():
    print(f'    {k:5s} var {v.var():.6e}   ({100*v.var()/tot:.1f}% of the term variance)')
print()

print('=' * 78)
print('B) how does the score (batch mean) spread scale with N?')
print('=' * 78)
print(f'  {"N":>5} {"std over 12 seeds":>18} {"predicted std/sqrt(N)":>21} {"ratio":>7}')
for N in (2, 5, 10, 20, 50, 100):
    vals = []
    for s in range(42, 54):
        cc, _, _ = batch(N, s)
        vals.append(cc.mean())
    vals = np.array(vals)
    pred = sd/np.sqrt(N)
    print(f'  {N:5d} {vals.std(ddof=1):18.6f} {pred:21.6f} {vals.std(ddof=1)/pred:7.3f}')
print()

print('=' * 78)
print('C) the same, but with the box term removed (score = cone + rate only)')
print('=' * 78)
def batch_nobox(N, seed):
    bp, _ = build_batch_params(theta, disperse=True, timing=False)
    res = sad_py.run_mission_batch(N, seed, bp)
    rate = np.array(res['final_rate'], float)
    cone = np.array(res['track_ang_max'], float)
    reached = np.array(res['reached_track'])
    failed = np.array(res['failed'])
    cc = np.array([threshold_cost(x, C.SUN_KEEP_IN_CONE_DEG, C.COST_CONE_WEIGHT, C.COST_EXP_RATE) for x in cone])
    out = rate + np.where(reached == 0, 10.0, 0.0) + cc
    out = np.where(failed == 1, 50.0, out)
    return out
for N in (5, 20, 50):
    vals = np.array([batch_nobox(N, s).mean() for s in range(42, 54)])
    print(f'   N={N:3d}: std over 12 seeds = {vals.std(ddof=1):.6f}   (mean {vals.mean():.6f})')
print()

print('=' * 78)
print('D) how heavy is the failure tail?  (cost = 50 for a failed run)')
print('=' * 78)
print('  per-run failure probability implied by the observed spread:')
print(f'    at the production optimum: p_fail ~ {sd/ (50-mu):.2e}  (0 failures in 300 runs)')
print('  spread of the batch mean when p_fail is not negligible (N=20):')
for pf in (0.0, 0.005, 0.01, 0.05, 0.10):
    # binomial count of failures, cost contribution 50 each
    rng = np.random.default_rng(0)
    k = rng.binomial(20, pf, size=20000)
    print(f'    p_fail={pf:5.3f} -> std of the batch mean = {np.std(k*50/20):8.4f}')
