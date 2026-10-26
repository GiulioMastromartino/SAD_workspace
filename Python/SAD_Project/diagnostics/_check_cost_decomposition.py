"""What does the optimizer's cost function actually respond to?

Decomposes the per-run cost of the optimizer's best point into its terms:
  final_rate + 10*(not reached) + box_cost + cone_cost
so it is visible which requirement dominates the landscape.
"""
import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'python'))
import numpy as np
import sad_py
from SAD_Project.core import config as C
from SAD_Project.optimization.objective import build_batch_params, threshold_cost
from SAD_Project.optimization.params import PARAM_NAMES

RES = os.path.join(os.path.dirname(__file__), '..', 'results_opt', 'opt_result.json')
with open(RES) as f:
    d = json.load(f)
theta = np.array([d['params'][n] for n in PARAM_NAMES], float)

bp, _ = build_batch_params(theta, disperse=True, timing=False)
res = sad_py.run_mission_batch(50, 42, bp)

box = np.array(res['box_max'], float)
cone = np.array(res['track_ang_max'], float)
rate = np.array(res['final_rate'], float)
reached = np.array(res['reached_track'])
failed = np.array(res['failed'])

box_c = np.array([threshold_cost(b, C.ORBIT_BOX_KM, C.COST_BOX_WEIGHT, C.COST_EXP_RATE)
                  for b in box])
cone_c = np.array([threshold_cost(c, C.SUN_KEEP_IN_CONE_DEG, C.COST_CONE_WEIGHT,
                                  C.COST_EXP_RATE) for c in cone])

total = np.where(failed == 1, 50.0,
                 rate + np.where(reached == 0, 10.0, 0.0) + box_c + cone_c)
total = np.minimum(total, 50.0)

print('cost decomposition over 50 MC runs (optimizer best point):')
print(f'  mean total cost      = {total.mean():.6f}')
print(f'    from final_rate     = {rate.mean():.3e}')
print(f'    from "not reached"  = {np.where(reached == 0, 10.0, 0.0).mean():.3e}')
print(f'    from box term       = {box_c.mean():.6f}   ({100*box_c.mean()/total.mean():.1f}% of cost)')
print(f'    from cone term      = {cone_c.mean():.6f}   ({100*cone_c.mean()/total.mean():.1f}% of cost)')
print()
print(f'  box_max  : mean {box.mean():.3f} km   max {box.max():.3f} km   (limit {C.ORBIT_BOX_KM})')
print(f'  cone     : mean {cone.mean():.3f} deg  max {cone.max():.3f} deg  (limit {C.SUN_KEEP_IN_CONE_DEG})')
print(f'  failures : {int(failed.sum())}/{len(failed)}')
print()
print('  => the cone (sun-keeping) requirement contributes '
      f'{100*cone_c.mean()/total.mean():.1f}% of the cost,')
print('     so the optimizer has almost no signal on the sun-pointing requirement.')
print()
print('  sensitivity: cost if the pointing error were 10x worse')
box_c2 = box_c
cone_c2 = np.array([threshold_cost(min(c * 10, 1e3), C.SUN_KEEP_IN_CONE_DEG,
                                   C.COST_CONE_WEIGHT, C.COST_EXP_RATE) for c in cone])
tot2 = np.minimum(rate + np.where(reached == 0, 10.0, 0.0) + box_c2 + cone_c2, 50.0)
print(f'     mean cost now  = {total.mean():.6f}   with 10x pointing error = {tot2.mean():.6f} '
      f'(+{100*(tot2.mean()-total.mean())/total.mean():.2f}%)')
