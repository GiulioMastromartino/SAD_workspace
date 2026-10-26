"""Compare the embedded (Heyoka) track path used by the optimizer against the
full closed-loop track path the optimizer is supposed to approximate.

objective.py hardcodes bp.track_embedded = True, so the CMA-ES gains are tuned
against the embedded Taylor model.  This script runs the same gains through
both paths and reports the gap.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'python'))
import numpy as np
import sad_py
from SAD_Project.optimization.objective import build_batch_params
from SAD_Project.optimization.params import DEFAULTS, BOUNDS, PARAM_NAMES

theta = np.array(DEFAULTS, float)
bp, p = build_batch_params(theta, disperse=True, timing=False)

rows = []
for embedded in (True, False):
    bp.track_embedded = embedded
    res = sad_py.run_mission_batch(5, 42, bp)
    rows.append((embedded, res))

keys = ('final_rate', 'fuel_used', 'detumble_settle', 'slew_settle',
        'box_max', 'track_ang_mean', 'track_ang_max', 'reached_track', 'failed')

for k in keys:
    emb = np.asarray(rows[0][1][k], dtype=float)
    clo = np.asarray(rows[1][1][k], dtype=float)
    print(f'--- {k}')
    print(f'    embedded : {np.array2string(emb, precision=6)}')
    print(f'    closedloop: {np.array2string(clo, precision=6)}')
    d = clo - emb
    print(f'    gap (closed - embedded): {np.array2string(d, precision=6)}')

# Relative fuel gap is the headline number.
fe = float(np.mean(rows[0][1]['fuel_used']))
fc = float(np.mean(rows[1][1]['fuel_used']))
print()
print(f'mean fuel  embedded={fe:.6e} kg   closed-loop={fc:.6e} kg   '
      f'rel gap={(fc - fe) / fe * 100.0:+.2f}%')
ae = float(np.mean(rows[0][1]['track_ang_max']))
ac = float(np.mean(rows[1][1]['track_ang_max']))
print(f'mean track_ang_max  embedded={ae:.4f} deg   closed-loop={ac:.4f} deg   '
      f'gap={ac - ae:+.4f} deg')
be = float(np.mean(rows[0][1]['box_max']))
bc = float(np.mean(rows[1][1]['box_max']))
print(f'mean box_max  embedded={be:.4f} km   closed-loop={bc:.4f} km   '
      f'gap={bc - be:+.4f} km')
