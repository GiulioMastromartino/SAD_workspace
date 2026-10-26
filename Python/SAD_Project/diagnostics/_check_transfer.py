"""Do the gains the optimizer selected transfer to the real closed loop?

The optimizer (SAD_Project/optimization/optimizer.py) scores candidates with
objective.py, which hardcodes bp.track_embedded = True.  This script re-scores
the optimizer's own best point with the embedded path and with the full
closed-loop path, and reports both costs.
"""
import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'python'))
import numpy as np
import sad_py
from SAD_Project.optimization.objective import build_batch_params, reduce_costs
from SAD_Project.optimization.params import DEFAULTS, PARAM_NAMES

HERE = os.path.dirname(__file__)
RES = os.path.join(HERE, '..', 'results_opt', 'opt_result.json')


def score(theta, embedded, n=20, seed=42):
    bp, p = build_batch_params(theta, disperse=True, timing=False)
    bp.track_embedded = embedded
    res = sad_py.run_mission_batch(n, seed, bp)
    costs, run_data = reduce_costs(res)
    return {
        'cost': float(np.mean(costs)),
        'fuel': float(np.mean(res['fuel_used'])),
        'final_rate': float(np.mean(res['final_rate'])),
        'box_max': float(np.mean(res['box_max'])),
        'track_ang_max': float(np.mean(res['track_ang_max'])),
        'reached': int(np.sum(res['reached_track'])),
        'failed': int(np.sum(res['failed'])),
        'n': n,
    }


def show(tag, r):
    print(f'  {tag}')
    print(f'    cost (optimizer metric) = {r["cost"]:.6f}')
    print(f'    mean fuel              = {r["fuel"]:.6e} kg')
    print(f'    mean final rate        = {r["final_rate"]:.6e} rad/s')
    print(f'    mean box_max           = {r["box_max"]:.4f} km  (limit 5)')
    print(f'    mean track_ang_max     = {r["track_ang_max"]:.4f} deg (limit 15)')
    print(f'    reached / failed       = {r["reached"]}/{r["failed"]} of {r["n"]}')


theta_opt = None
if os.path.exists(RES):
    with open(RES) as f:
        d = json.load(f)
    theta_opt = np.array([d['params'][n] for n in PARAM_NAMES], float)
    print(f'optimizer best point from {RES}:')
    for n, v in zip(PARAM_NAMES, theta_opt):
        print(f'    {n:12s} = {v:.6g}')
    print(f'    reported cost = {d["cost"]:.6f}')
    print()

cases = [('optimizer best point', theta_opt),
         ('DEFAULTS', np.array(DEFAULTS, float))]

for tag, th in cases:
    if th is None:
        continue
    print(f'=== {tag} ===')
    e = score(th, True)
    c = score(th, False)
    show('embedded path (what the optimizer sees)', e)
    show('closed loop  (the real spacecraft)', c)
    print(f'    >>> cost ratio closed/embedded = {c["cost"] / max(e["cost"], 1e-12):.3f}x'
          f'   fuel ratio = {c["fuel"] / max(e["fuel"], 1e-12):.3f}x')
    print()
