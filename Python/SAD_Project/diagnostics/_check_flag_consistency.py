"""Flag-consistency checks for the embedded (Heyoka) track path.

objective.py hardcodes bp.track_embedded = True, so the CMA-ES sees ONLY the
embedded model.  These checks ask whether the embedded path honours the same
BatchParams switches the closed-loop path honours.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'python'))
import numpy as np
import sad_py
from SAD_Project.optimization.objective import build_batch_params
from SAD_Project.optimization.params import DEFAULTS

theta = np.array(DEFAULTS, float)


def run(**over):
    bp, _ = build_batch_params(theta, disperse=True, timing=False)
    for k, v in over.items():
        setattr(bp, k, v)
    res = sad_py.run_mission_batch(4, 42, bp)
    return {k: np.asarray(res[k], dtype=float) for k in
            ('final_rate', 'fuel_used', 'box_max', 'track_ang_max')}


def cmp(tag, a, b, keys=('final_rate', 'fuel_used', 'track_ang_max')):
    print(f'  {tag}')
    for k in keys:
        d = b[k] - a[k]
        rel = ''
        if np.all(np.abs(a[k]) > 1e-12):
            rel = f'  (rel {np.max(np.abs(d) / np.abs(a[k])) * 100:.2f}%)'
        print(f'    {k:16s} max|delta| = {np.max(np.abs(d)):.6e}{rel}')


print('=== 1. implicit_pd flag: does the embedded path honour it? ===')
emb_on = run(implicit_pd=True, track_embedded=True)
emb_off = run(implicit_pd=False, track_embedded=True)
cmp('embedded, implicit_pd True vs False', emb_on, emb_off)
clo_on = run(implicit_pd=True, track_embedded=False)
clo_off = run(implicit_pd=False, track_embedded=False)
cmp('closedloop, implicit_pd True vs False', clo_on, clo_off)

print()
print('=== 2. thruster_mode flag: does the embedded path honour it? ===')
e0 = run(thruster_mode=0, track_embedded=True)
e2 = run(thruster_mode=2, track_embedded=True)
cmp('embedded, thruster_mode 0 vs 2', e0, e2)
c0 = run(thruster_mode=0, track_embedded=False)
c2 = run(thruster_mode=2, track_embedded=False)
cmp('closedloop, thruster_mode 0 vs 2', c0, c2)

print()
print('=== 3. baseline model gap (embedded vs closed loop, default flags) ===')
cmp('embedded vs closedloop', emb_on, clo_on)
