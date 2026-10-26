"""REQ-001 evidence: the orbit radius box under a given injection spec.

Runs the Monte-Carlo ensemble and reports the radius error distribution and
the violation probability against the 5 km limit.  Used to
  * establish the baseline (the production +/-1 km / +/-0.5 m/s spec violates
    the requirement),
  * verify the tightened REQ-001(c) spec (>= 30 000 runs, 0 violations),
  * size the in-flight hold (option b).

Usage:
    env/bin/python3.11 SAD_Project/diagnostics/_check_box_spec.py --runs 30000
"""
import sys, os, json, argparse
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'python'))
import numpy as np
import sad_py
from SAD_Project.core import config as C
from SAD_Project.optimization.objective import build_batch_params
from SAD_Project.optimization.params import DEFAULTS

LIMIT_KM = C.ORBIT_BOX_KM


def box_stats(N, seed=7, dr=None, dv=None, orbit_hold=None, theta=None, flat=None):
    bp, _ = build_batch_params(np.array(DEFAULTS if theta is None else theta, float),
                                disperse=True, timing=False)
    if dr is not None: bp.disp_r_m = dr
    if dv is not None: bp.disp_v_mps = dv
    if orbit_hold is not None: bp.orbit_hold = bool(orbit_hold)
    if flat is not None: bp.disp_flat = bool(flat)
    res = sad_py.run_mission_batch(N, seed, bp)
    box = np.array(res['box_max'], float)
    fuel = np.array(res['fuel_used'], float)
    failed = np.array(res['failed'])
    return box, fuel, failed


def report(tag, box, fuel, failed, N):
    viol = int(np.sum(box > LIMIT_KM))
    p = viol / N
    # 95% upper bound on p when no violation is seen (rule of three)
    ub = 3.0 / N if viol == 0 else float('nan')
    print(f'  {tag}')
    print(f'    radius error : mean {box.mean():.3f} km  std {box.std():.3f}  max {box.max():.3f}')
    print(f'    P(box > {LIMIT_KM:.1f} km) = {p:.6f}  ({viol}/{N} violations)'
          + (f'   95% upper bound {ub:.2e}' if viol == 0 else ''))
    print(f'    propellant   : mean {fuel.mean()*1000:.3f} g  max {fuel.max()*1000:.3f} g')
    print(f'    mission failures: {int(failed.sum())}/{N}')
    return viol


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', type=int, default=6000)
    ap.add_argument('--seed', type=int, default=7)
    args = ap.parse_args()

    print('REQ-001 evidence -- orbit radius box')
    print(f'  spec in use : DISP_R_KM = {C.DISP_R_KM}   DISP_V_MPS = {C.DISP_V_MPS}'
          f'   (limit {LIMIT_KM} km)')
    print(f'  runs        : {args.runs}   seed {args.seed}')
    print()
    results = {}
    for tag, hold, flat in (('injection spec only (no in-flight hold)', False, False),
                            ('production configuration (spec + in-flight hold)', None, False),
                            ('conservative bracket: flat law, no in-flight hold', False, True),
                            ('conservative bracket: flat law, with in-flight hold', None, True)):
        # The full-size run is the acceptance evidence; the two bracket cases
        # are a sensitivity check on the law, so they use a smaller sample.
        n = args.runs if not flat else max(1, args.runs // 5)
        box, fuel, failed = box_stats(n, args.seed, orbit_hold=hold, flat=flat)
        report(tag, box, fuel, failed, n)
        results[tag] = {'runs': n, 'mean_km': float(box.mean()), 'std_km': float(box.std()),
                        'max_km': float(box.max()),
                        'violations': int(np.sum(box > LIMIT_KM)),
                        'fuel_g_mean': float(fuel.mean() * 1000.0),
                        'fuel_g_max': float(fuel.max() * 1000.0),
                        'failed': int(np.sum(failed)),
                        'law': 'flat (uniform)' if flat else '3-sigma Gaussian'}
        print()

    out = {
        'runs': args.runs, 'seed': args.seed,
        'disp_r_km': C.DISP_R_KM, 'disp_v_mps': C.DISP_V_MPS,
        'limit_km': LIMIT_KM, 'cases': results,
    }
    path = os.path.join(os.path.dirname(__file__), '..', 'results_diagnostics', 'req001_box_spec.json')
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        json.dump(out, f, indent=2)
    print()
    print('  written:', path)


if __name__ == '__main__':
    main()
