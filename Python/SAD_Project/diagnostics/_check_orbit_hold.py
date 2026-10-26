"""REQ-001 option (b): the in-flight orbit hold.

Measures, against the same Monte-Carlo ensemble, what the in-flight hold buys:
the radius violation probability and the propellant it costs.  Also sweeps the
gains so the defaults are not guesses.

Usage:
    env/bin/python3.11 SAD_Project/diagnostics/_check_orbit_hold.py [--runs 4000]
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


def run(N, seed=7, hold=False, gains=None, dr=None, dv=None):
    bp, _ = build_batch_params(np.array(DEFAULTS, float), disperse=True, timing=False)
    bp.track_embedded = False
    if dr is not None: bp.disp_r_m = dr
    if dv is not None: bp.disp_v_mps = dv
    bp.orbit_hold = bool(hold)
    if hold and gains:
        for k, v in gains.items():
            setattr(bp, k, v)
    res = sad_py.run_mission_batch(N, seed, bp)
    return (np.array(res['box_max'], float),
            np.array(res['fuel_used'], float),
            np.array(res['failed'], float),
            np.array(res['track_ang_max'], float))


def report(tag, box, fuel, failed, ang, N):
    viol = int(np.sum(box > LIMIT_KM))
    print(f'  {tag}')
    print(f'    radius error : mean {box.mean():.3f} km  std {box.std():.3f}  max {box.max():.3f}')
    print(f'    P(box > {LIMIT_KM:.1f} km) = {viol/N:.6f}  ({viol}/{N})')
    print(f'    propellant   : mean {fuel.mean()*1000:.3f} g  max {fuel.max()*1000:.3f} g'
          f'   (+{(fuel.mean()*1000 - 0.64):+.3f} g vs the no-hold baseline)')
    print(f'    pointing     : {ang.mean():.4f} deg max    failures {int(failed.sum())}/{N}')
    return viol


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', type=int, default=4000)
    ap.add_argument('--seed', type=int, default=7)
    ap.add_argument('--sweep', action='store_true')
    args = ap.parse_args()
    N = args.runs

    print('REQ-001 option (b) -- in-flight orbit hold')
    print(f'  spec: DISP_R_KM={C.DISP_R_KM}  DISP_V_MPS={C.DISP_V_MPS}  limit {LIMIT_KM} km')
    print(f'  runs {N}, seed {args.seed}, allocator thruster_mode=3 (L1)')
    print()

    box, fuel, failed, ang = run(N, args.seed)
    report('no hold (P1 spec only)', box, fuel, failed, ang, N)
    print()

    # gain sweep: energy servo only, then energy + radial
    cands = [
        ('energy only, k_a=1e-4, a_db=200 m',
         dict(orbit_hold_k_a=1e-4, orbit_hold_a_deadband_m=200.0,
              orbit_hold_k_x=0.0, orbit_hold_k_xd=0.0, orbit_hold_deadband_m=0.0)),
        ('energy only, k_a=3e-4, a_db=200 m',
         dict(orbit_hold_k_a=3e-4, orbit_hold_a_deadband_m=200.0,
              orbit_hold_k_x=0.0, orbit_hold_k_xd=0.0, orbit_hold_deadband_m=0.0)),
        ('energy only, k_a=1e-4, a_db=1000 m',
         dict(orbit_hold_k_a=1e-4, orbit_hold_a_deadband_m=1000.0,
              orbit_hold_k_x=0.0, orbit_hold_k_xd=0.0, orbit_hold_deadband_m=0.0)),
        ('energy+radial, k_a=1e-4, db=1000 m',
         dict(orbit_hold_k_a=1e-4, orbit_hold_a_deadband_m=200.0,
              orbit_hold_k_x=1e-6, orbit_hold_k_xd=2e-3, orbit_hold_deadband_m=1000.0)),
    ]
    results = {}
    for tag, g in cands:
        b, f, fl, a = run(N, args.seed, hold=True, gains=g)
        v = report(tag, b, f, fl, a, N)
        results[tag] = {'violations': v, 'max_km': float(b.max()),
                         'fuel_g_mean': float(f.mean()*1000), 'fuel_g_max': float(f.max()*1000)}
        print()

    out = {'runs': N, 'seed': args.seed, 'limit_km': LIMIT_KM,
           'disp_r_km': C.DISP_R_KM, 'disp_v_mps': C.DISP_V_MPS, 'cases': results}
    path = os.path.join(os.path.dirname(__file__), '..', 'results_diagnostics', 'req001_orbit_hold.json')
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as fh:
        json.dump(out, fh, indent=2)
    print('  written:', path)


if __name__ == '__main__':
    main()
