"""Signal-to-noise of the CMA-ES search.

The optimizer scores every candidate with the MC seed of its generation
(seed + gen), so the score of a FIXED point changes from generation to
generation.  If that shift is as large as the spread between good and bad
candidates, the search is mostly following noise.

This script measures:
  A) the score of one fixed point across many MC seeds (generation-to-gen drift)
  B) the score spread across very different candidate points at one fixed seed
"""
import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'python'))
import numpy as np
import sad_py
from SAD_Project.optimization.objective import build_batch_params, reduce_costs
from SAD_Project.optimization.params import PARAM_NAMES, DEFAULTS, BOUNDS

RES = os.path.join(os.path.dirname(__file__), '..', 'results_opt', 'opt_result.json')
with open(RES) as f:
    d = json.load(f)
theta_best = np.array([d['params'][n] for n in PARAM_NAMES], float)


def cost(theta, seed, n=20):
    bp, _ = build_batch_params(theta, disperse=True, timing=False)
    res = sad_py.run_mission_batch(n, seed, bp)
    costs, _ = reduce_costs(res)
    return float(np.mean(costs))


SEEDS = list(range(42, 54))
N = 20

print('A) fixed optimizer-best point, scored over 11 generation seeds')
vals = [cost(theta_best, s, N) for s in SEEDS]
for s, v in zip(SEEDS, vals):
    print(f'    seed {s}: cost = {v:.6f}')
a_mean, a_std = float(np.mean(vals)), float(np.std(vals))
print(f'    mean = {a_mean:.6f}   std = {a_std:.6f}   range = {max(vals)-min(vals):.6f}')

print()
print('B) very different candidate points, scored at one fixed seed (42)')
pts = {
    'optimizer best': theta_best,
    'DEFAULTS': np.array(DEFAULTS, float),
    'track_P at 50 (bound)': np.concatenate([theta_best[:7], [50.0], theta_best[8:]]),
    'track_P at 5': np.concatenate([theta_best[:7], [5.0], theta_best[8:]]),
    'track_K at 20 (bound)': np.concatenate([theta_best[:6], [20.0], theta_best[7:]]),
    'track_K at 0.01 (bound)': np.concatenate([theta_best[:6], [0.01], theta_best[7:]]),
    'detumble_K at 0.001 (bound)': np.concatenate([[0.001], theta_best[1:]]),
    'detumble_K at 10 (bound)': np.concatenate([[10.0], theta_best[1:]]),
    'TS at 600 (bound)': np.concatenate([theta_best[:9], [600.0]]),
    'TS at 60 (bound)': np.concatenate([theta_best[:9], [60.0]]),
}
b = {}
for tag, th in pts.items():
    b[tag] = cost(th, 42, N)
    print(f'    {tag:30s} cost = {b[tag]:.6f}')
bvals = np.array(list(b.values()))
print(f'    spread across candidates: min {bvals.min():.6f}  max {bvals.max():.6f}  '
      f'std {bvals.std():.6f}')

print()
print('=== verdict ===')
print(f'  generation-to-generation drift (A) std : {a_std:.6f}')
print(f'  candidate-to-candidate spread (B) std  : {bvals.std():.6f}')
ratio = a_std / bvals.std() if bvals.std() > 0 else float('inf')
print(f'  ratio drift/spread = {ratio:.2f}')
print('  (ratio > ~0.5 means the seed noise is a large fraction of the signal)')
