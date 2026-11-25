"""TESTING ONLY: what would a second, independently mounted star tracker buy?

The production configuration has one head.  This sweep mounts a second
catalogue tracker (ScenarioSpec::st_secondary, selection fusion: the valid
frame with the smaller sigma wins) at every (cant, azim) and measures

  * the longest remaining blind gap (the quantity the outage drill was about),
  * the mission attitude RMS and its coasting part,
  * the in-band frame error (unchanged: two heads do not average here).

    python -m SAD_Project.optimization.st2_sweep --runs 2

Nothing here touches the flight configuration: the flag defaults off.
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

PRIMARY = (53.5, 145.0)


def theta(path):
    J = json.load(open(path))
    names, _, _ = BP.space(4)
    return np.array([J['params'][n] for n in names], float)


def run_one(th, cant, azim, runs, seed, mode=2):
    bp = B._bp(th, 4, True)
    bp.st_secondary = int(mode)
    bp.st2_mount_cant_deg = float(cant)
    bp.st2_mount_azim_deg = float(azim)
    r = sad_py.run_mission_batch(int(runs), int(seed), bp)
    g = lambda k: float(np.nanmean(np.asarray(r[k], float)))
    return dict(rms=g('est_att_rms'), coast=g('est_att_rms_coast'), max=g('est_att_max'),
                gap=g('st_max_outage_s'), duty=g('st_geom_frac'),
                frame_as=3600.0 * SM.frame_error_deg(r))


def main():
    here = os.path.dirname(__file__)
    ap = argparse.ArgumentParser()
    ap.add_argument('--result', default=os.path.join(here, '..', 'results_opt',
                                                     'bank_current.json'))
    ap.add_argument('--cant', default='20:160:10')
    ap.add_argument('--azim', default='0:350:10')
    ap.add_argument('--runs', type=int, default=2)
    ap.add_argument('--mode', type=int, default=2, choices=(1, 2),
                    help='1 = selection, 2 = fusion (default)')
    ap.add_argument('--seed', type=int, default=4242)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--out', default=os.path.join(here, '..', 'results_opt',
                                                  'fig_second_head.png'))
    a = ap.parse_args()

    def axis(spec):
        lo, hi, st = (float(x) for x in spec.split(':'))
        return np.arange(lo, hi + 1e-9, st)

    cant, azim = axis(a.cant), axis(a.azim)
    th = theta(a.result)
    base = run_one(th, 0, 0, a.runs, a.seed, mode=0)
    print('one head (production): rms %.4f  coast %.3f  max %.2f  gap %.0f s  frame %.0f"'
          % (base['rms'], base['coast'], base['max'], base['gap'], base['frame_as']))

    t0 = time.perf_counter()
    gap = np.full((len(cant), len(azim)), np.nan)
    rms = np.full_like(gap, np.nan)
    coast = np.full_like(gap, np.nan)
    frame = np.full_like(gap, np.nan)
    cells = [(i, j) for i in range(len(cant)) for j in range(len(azim))]

    def one(ij):
        i, j = ij
        return ij, run_one(th, cant[i], azim[j], a.runs, a.seed + i * 37 + j, mode=a.mode)

    done = 0
    with ThreadPoolExecutor(max_workers=max(1, a.workers)) as pool:
        for (i, j), r in pool.map(one, cells):
            gap[i, j] = r['gap']
            rms[i, j] = r['rms']
            coast[i, j] = r['coast']
            frame[i, j] = r['frame_as']
            done += 1
            if done % 100 == 0:
                print('  %d/%d cells, best rms %.4f' % (done, len(cells), np.nanmin(rms)),
                      flush=True)
    print('sweep %d cells in %.1f s' % (len(cells), time.perf_counter() - t0))

    i, j = np.unravel_index(np.nanargmin(rms), rms.shape)
    print('\nbest second mounting: cant %.0f azim %.0f -> rms %.4f  coast %.3f  max %.2f  '
          'gap %.0f s (one head: %.4f, gap %.0f s)'
          % (cant[i], azim[j], rms[i, j], coast[i, j], base['max'], gap[i, j],
             base['rms'], base['gap']))
    print('frame error: %.0f" vs %.0f" one head (selection fusion, no averaging)'
          % (frame[i, j], base['frame_as']))
    for lbl, thr in (('gap < 100 s', 100), ('gap < 200 s', 200), ('gap < 412 s', 412)):
        print('  mountings with %s: %d of %d (%.0f %%)'
              % (lbl, int(np.nansum(gap < thr)), gap.size, 100 * np.nanmean(gap < thr)))

    fig, axs = plt.subplots(1, 3, figsize=(17.5, 5.0), constrained_layout=True)
    for ax, z, title, unit in (
            (axs[0], gap, 'longest remaining blind gap [s]', 's'),
            (axs[1], rms, 'mission attitude RMS [deg]', 'deg'),
            (axs[2], coast, 'coasting RMS [deg]', 'deg')):
        cs = ax.pcolormesh(azim, cant, z, shading='nearest', cmap='inferno')
        fig.colorbar(cs, ax=ax, label=unit)
        ax.plot(PRIMARY[1], PRIMARY[0], 'o', ms=10, mfc='none', mec='w', mew=2.0,
                label='primary head' if ax is axs[0] else None)
        ax.plot(azim[j], cant[i], '*', ms=17, color='#33dd66',
                label='best second mounting' if ax is axs[0] else None)
        ax.set_xlabel('second-head azimuth [deg]')
        ax.set_ylabel('second-head cant [deg]')
        ax.set_title(title)
    axs[0].legend(loc='lower right', fontsize=8.5)
    fig.suptitle('TESTING ONLY - second star tracker, %s (primary 53.5/145 fixed)'
                 % ('fusion' if a.mode == 2 else 'selection'))
    fig.savefig(a.out, dpi=145)
    print('wrote %s' % a.out)

    out = os.path.join(os.path.dirname(a.out), 'second_head_sweep.json')
    with open(out, 'w') as f:
        json.dump({'note': 'TESTING ONLY, st_secondary flag, mode %d (%s)'
                           % (a.mode, 'fusion' if a.mode == 2 else 'selection'),
                   'cant': cant.tolist(), 'azim': azim.tolist(), 'runs': a.runs,
                   'gap_s': gap.tolist(), 'rms': rms.tolist(), 'coast': coast.tolist(),
                   'frame_as': frame.tolist(), 'one_head': base,
                   'best': {'cant': float(cant[i]), 'azim': float(azim[j])}}, f, indent=1)
    print('wrote %s' % out)


if __name__ == '__main__':
    main()