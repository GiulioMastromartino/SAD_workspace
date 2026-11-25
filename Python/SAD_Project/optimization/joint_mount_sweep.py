"""TESTING ONLY: joint placement of two star trackers, fusion mode.

Both heads are free (cant/azim each) and the filter fuses their frames as two
sequential updates per epoch (``st_secondary = 2``).  The search is

  1. a coarse 4-D grid, every pair of (head 1, head 2) placements;
  2. an alternating local refinement of each head with the other fixed;
  3. a higher-repetition re-score of the winner.

The score is the mounting cost the optimiser already uses -- mission attitude
RMS plus the drift the longest blind gap would cause -- so a placement cannot
win by being accurate but blind for a whole orbit.

    python -m SAD_Project.optimization.joint_mount_sweep --step1 30 --runs1 2
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'python'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'Python'))

import SAD_Project.optimization.bank_optimizer as B
import SAD_Project.optimization.bank_params as BP
import SAD_Project.optimization.st_mounting as SM
import sad_py


def theta(path):
    J = json.load(open(path))
    names, _, _ = BP.space(4)
    return np.array([J['params'][n] for n in names], float)


def evaluate(th, c1, z1, c2, z2, runs, seed):
    bp = B._bp(th, 4, True)
    bp.st_secondary = 2                      # fusion
    bp.st_mount_cant_deg = float(c1)
    bp.st_mount_azim_deg = float(z1)
    bp.st2_mount_cant_deg = float(c2)
    bp.st2_mount_azim_deg = float(z2)
    r = sad_py.run_mission_batch(int(runs), int(seed), bp)
    g = lambda k: float(np.nanmean(np.asarray(r[k], float)))
    rms = g('est_att_rms')
    gap = g('st_max_outage_s')
    drift = float(getattr(SM, 'MOUNT_DRIFT_DEG_S', 0.004))
    allow = float(getattr(SM, 'MOUNT_OUTAGE_ALLOW_S', 150.0))
    w = float(getattr(SM, 'MOUNT_W_OUTAGE', 0.25))
    return dict(rms=rms, gap=gap, coast=g('est_att_rms_coast'),
                duty=g('st_geom_frac'),
                frame_as=3600.0 * SM.frame_error_deg(r),
                score=rms + w * drift * max(gap - allow, 0.0))


def main():
    here = os.path.dirname(__file__)
    ap = argparse.ArgumentParser()
    ap.add_argument('--result', default=os.path.join(here, '..', 'results_opt',
                                                     'bank_current.json'))
    ap.add_argument('--step1', type=float, default=30.0)
    ap.add_argument('--runs1', type=int, default=2)
    ap.add_argument('--window', type=float, default=20.0)
    ap.add_argument('--step2', type=float, default=10.0)
    ap.add_argument('--rounds', type=int, default=2)
    ap.add_argument('--runs2', type=int, default=3)
    ap.add_argument('--runs-final', type=int, default=6)
    ap.add_argument('--seed', type=int, default=4242)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--out', default=os.path.join(here, '..', 'results_opt',
                                                  'fig_joint_mount.png'))
    a = ap.parse_args()

    th = theta(a.result)
    cants = np.arange(30.0, 150.0 + 1e-9, a.step1)
    azims = np.arange(0.0, 360.0 - 1e-9, a.step1)

    def axis_grid(c0, z0, c1, z1, step):
        cs = np.unique(np.clip(np.arange(c0, c1 + 1e-9, step), 20.0, 160.0))
        zs = np.mod(np.arange(z0, z1 + 1e-9, step), 360.0)
        return cs, zs

    # ---- stage 1: every pair on the coarse grid -----------------------------
    pairs = [(c1, z1, c2, z2)
             for c1 in cants for z1 in azims for c2 in cants for z2 in azims]
    print('joint grid: %d pairs (%d head-1 x %d head-2)' % (len(pairs), len(cants) * len(azims),
                                                            len(cants) * len(azims)))
    t0 = time.perf_counter()
    results = {}

    def one(p):
        c1, z1, c2, z2 = p
        return p, evaluate(th, c1, z1, c2, z2, a.runs1, a.seed + int(c1 * 7 + z1 * 3))

    done = 0
    with ThreadPoolExecutor(max_workers=max(1, a.workers)) as pool:
        for p, r in pool.map(one, pairs):
            results[p] = r
            done += 1
            if done % 150 == 0:
                best = min(results.values(), key=lambda d: d['score'])
                print('  %d/%d  best score %.4f (rms %.4f, gap %.0f s)'
                      % (done, len(pairs), best['score'], best['rms'], best['gap']), flush=True)
    print('stage 1: %.1f s' % (time.perf_counter() - t0))

    best_p = min(results, key=lambda p: results[p]['score'])
    best = results[best_p]
    print('  best pair: head1 %.0f/%.0f  head2 %.0f/%.0f -> rms %.4f  gap %.0f s  score %.4f'
          % (*best_p, best['rms'], best['gap'], best['score']))

    # ---- stage 2: alternating local refinement -----------------------------
    c1, z1, c2, z2 = best_p
    for rnd in range(a.rounds):
        cs, zs = axis_grid(c1 - a.window, z1 - a.window, c1 + a.window, z1 + a.window, a.step2)
        cand = [(c, z, c2, z2) for c in cs for z in zs]
        with ThreadPoolExecutor(max_workers=max(1, a.workers)) as pool:
            out = list(pool.map(lambda p: (p, evaluate(th, *p, a.runs2, a.seed + 17)), cand))
        p1, r1 = min(out, key=lambda t: t[1]['score'])
        c1, z1 = p1[0], p1[1]

        cs, zs = axis_grid(c2 - a.window, z2 - a.window, c2 + a.window, z2 + a.window, a.step2)
        cand = [(c1, z1, c, z) for c in cs for z in zs]
        with ThreadPoolExecutor(max_workers=max(1, a.workers)) as pool:
            out = list(pool.map(lambda p: (p, evaluate(th, *p, a.runs2, a.seed + 29)), cand))
        p2, r2 = min(out, key=lambda t: t[1]['score'])
        c2, z2 = p2[2], p2[3]
        print('  round %d: head1 %.0f/%.0f  head2 %.0f/%.0f  score %.4f'
              % (rnd + 1, c1, z1, c2, z2, min(r1['score'], r2['score'])))

    final = evaluate(th, c1, z1, c2, z2, a.runs_final, a.seed)
    one_head = evaluate(th, c1, z1, c1 + 90.0, z1 + 180.0, a.runs_final, a.seed)
    bp = B._bp(th, 4, True)
    bp.st_secondary = 0
    r = sad_py.run_mission_batch(a.runs_final, a.seed, bp)
    g = lambda k: float(np.nanmean(np.asarray(r[k], float)))
    single = dict(rms=g('est_att_rms'), gap=g('st_max_outage_s'), coast=g('est_att_rms_coast'),
                  score=g('est_att_rms') + 0.25 * 0.004 * max(g('st_max_outage_s') - 150.0, 0.0))
    print('\njoint optimum: head1 %.0f/%.0f  head2 %.0f/%.0f' % (c1, z1, c2, z2))
    print('  two heads fused : rms %.4f  gap %.0f s  coast %.3f  score %.4f'
          % (final['rms'], final['gap'], final['coast'], final['score']))
    print('  two heads (1+1) : rms %.4f  gap %.0f s' % (one_head['rms'], one_head['gap']))
    print('  one head        : rms %.4f  gap %.0f s  score %.4f'
          % (single['rms'], single['gap'], single['score']))

    # ---- figure: for each head-1 placement, the best head-2 can do ---------
    def surface(key, agg=min):
        z = np.full((len(cants), len(azims)), np.nan)
        for i, c1 in enumerate(cants):
            for j, z1 in enumerate(azims):
                vals = [results[p][key] for p in results if p[0] == c1 and p[1] == z1]
                if vals:
                    z[i, j] = agg(vals)
        return z

    fig, axs = plt.subplots(1, 3, figsize=(17.0, 5.0), constrained_layout=True)
    for ax, key, title, unit, agg in (
            (axs[0], 'rms', 'best achievable mission RMS [deg]', 'deg', min),
            (axs[1], 'gap', 'best achievable longest gap [s]', 's', min),
            (axs[2], 'frame_as', 'frame error of that pair [arcsec]', 'arcsec', min)):
        z = surface(key, agg)
        cs = ax.pcolormesh(azims, cants, z, shading='nearest', cmap='viridis')
        fig.colorbar(cs, ax=ax, label=unit)
        ax.plot(z1, c1, '*', ms=18, color='#ff3355')
        ax.plot(53.5, 145.0, 'o', ms=10, mfc='none', mec='w', mew=2.0)
        ax.set_xlabel('head-1 azimuth [deg]')
        ax.set_ylabel('head-1 cant [deg]')
        ax.set_title(title)
    fig.suptitle('TESTING ONLY - joint placement, two heads, fusion '
                 '(star: joint optimum, circle: current single head)')
    fig.savefig(a.out, dpi=145)
    print('wrote %s' % a.out)

    out = os.path.join(os.path.dirname(a.out), 'joint_mount_sweep.json')
    with open(out, 'w') as f:
        json.dump({'note': 'TESTING ONLY, two heads, fusion, joint placement',
                   'best': {'cant1': float(c1), 'azim1': float(z1),
                            'cant2': float(c2), 'azim2': float(z2)},
                   'final': final, 'one_head': single,
                   'grid': {'cant': cants.tolist(), 'azim': azims.tolist(),
                            'runs': a.runs1}}, f, indent=1)
    print('wrote %s' % out)


if __name__ == '__main__':
    main()