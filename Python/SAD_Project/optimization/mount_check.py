"""Does the star-tracker placement still hold with the corrected sensor?

``st_mounting.cost`` has three terms: geometric duty, in-band frame accuracy, and
the outage drift.  The accuracy term is built from the catalogue tracker's frame
error, which was 131" (9x its datasheet) before the k_N fix in the tracker.  With
that corrected the accuracy term is ~9x smaller, so the optimum can move toward
the placement that minimises the outage instead of the one that maximises the
frame accuracy.

Single head, coarse grid, two runs per point, then a refinement around the best
and a check of the two-head pair that goes with it.

    python -m SAD_Project.optimization.mount_check
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'python'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'Python'))

import SAD_Project.optimization.bank_optimizer as B
import SAD_Project.optimization.bank_params as BP
import SAD_Project.optimization.st_mounting as SM
import sad_py

ADOPTED = (53.5, 145.0)
SECOND = (100.0, 180.0)


def theta(path):
    J = json.load(open(path))
    names, _, _ = BP.space(4)
    return np.array([J['params'][n] for n in names], float)


def run(th, cant, azim, runs, seed, second=None):
    bp = B._bp(th, 4, True)
    bp.st_mount_cant_deg = float(cant)
    bp.st_mount_azim_deg = float(azim)
    if second is not None:
        bp.st_secondary = 2
        bp.st2_mount_cant_deg = float(second[0])
        bp.st2_mount_azim_deg = float(second[1])
    r = sad_py.run_mission_batch(int(runs), int(seed), bp)
    return dict(cost=SM.cost(r),
                duty=float(np.nanmean(np.asarray(r['st_geom_frac'], float))),
                frame=3600.0 * SM.frame_error_deg(r),
                gap=float(np.nanmean(np.asarray(r['st_max_outage_s'], float))),
                rms=float(np.nanmean(np.asarray(r['est_att_rms'], float))),
                quiet=3600.0 * float(np.nanmean(np.asarray(r['est_att_rms_quiet'], float))))


def main():
    here = os.path.dirname(__file__)
    ap = argparse.ArgumentParser()
    ap.add_argument('--vector', default=os.path.join(here, '..', 'results_opt',
                                                     'bank_current.json'))
    ap.add_argument('--runs', type=int, default=2)
    ap.add_argument('--step', type=float, default=20.0)
    ap.add_argument('--seed', type=int, default=4242)
    ap.add_argument('--workers', type=int, default=4)
    a = ap.parse_args()

    th = theta(a.vector)
    cants = np.arange(20.0, 161.0, a.step)
    azims = np.arange(0.0, 360.0, a.step)
    pts = [(c, z) for c in cants for z in azims]
    print('grid %d points x %d runs' % (len(pts), a.runs))

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        res = list(pool.map(
            lambda p: (p, run(th, p[0], p[1], a.runs, a.seed)), pts))
    print('coarse pass %.0f s' % (time.perf_counter() - t0))

    res.sort(key=lambda t: t[1]['cost'])
    print('\nbest 8 (single head):')
    print('%-12s %8s %7s %9s %7s' % ('cant/azim', 'cost', 'duty%', 'frame"', 'gap s'))
    for p, d in res[:8]:
        print('%-12s %8.4f %7.1f %9.1f %7.0f'
              % ('%.0f/%.0f' % p, d['cost'], 100 * d['duty'], d['frame'], d['gap']))

    # the adopted point and its representative
    dadopt = run(th, *ADOPTED, a.runs, a.seed)
    rank = 1 + sum(1 for _, d in res if d['cost'] < dadopt['cost'])
    print('\nadopted %.1f/%.1f: cost %.4f (duty %.1f%%, frame %.1f", gap %.0f s) '
          '-> rank %d of %d' % (*ADOPTED, dadopt['cost'], 100 * dadopt['duty'],
                                dadopt['frame'], dadopt['gap'], rank, len(res)))

    # what the best pair does when paired with the adopted second head
    bc, bz = res[0][0]
    two = run(th, bc, bz, max(a.runs, 3), a.seed, second=SECOND)
    two_adopt = run(th, *ADOPTED, max(a.runs, 3), a.seed, second=SECOND)
    print('\ntwo heads, second at %.0f/%.0f:' % SECOND)
    for lbl, d in (('best single-head + second', two), ('adopted pair', two_adopt)):
        print('  %-26s cost %.4f  duty %.1f%%  frame %.1f"  gap %.0f s  quiet %.0f"'
              % (lbl, d['cost'], 100 * d['duty'], d['frame'], d['gap'], d['quiet']))

    json.dump([{'cant': p[0], 'azim': p[1], **{k: float(v) for k, v in d.items()}}
               for p, d in res],
              open(os.path.join(here, '..', 'results_opt', 'mount_check.json'), 'w'),
              indent=1)
    print('\nwrote results_opt/mount_check.json')


if __name__ == '__main__':
    main()