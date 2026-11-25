"""Star-tracker mounting: duty cycle vs the measurement error it buys.

The mounting optimiser used to score only availability (`st_geom_frac`).  With
the catalogue sensor, where the boresight points also decides the star geometry
inside the 20 deg field of view, i.e. the per-frame attitude error and therefore
the floor the attitude filter can reach.  This sweep maps both terms on the
(cant, azim) sphere of the two mounting knobs, using the tuned filter bank, and
marks the optimum of

    cost = duty_penalty(geom_frac) + 1.9 * frame_error        [deg]

    python -m SAD_Project.optimization.mount_floor_sweep --runs 2 --workers 4 \
        --cant 20:140:2.5 --azim 0:357.5:2.5

A second, much denser pass can be aimed at the viable band around the optimum
with `--zoom cant=lo:hi:step azim=lo:hi:step`, written to `--out2`.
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
from matplotlib.colors import LogNorm

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'python'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'Python'))

import SAD_Project.optimization.bank_optimizer as B
import SAD_Project.optimization.bank_params as BP
import SAD_Project.optimization.st_mounting as SM
import sad_py

OPT_CANT, OPT_AZIM = 53.5, 145.0              # adopted mounting, for the marker


def tuned_theta(result):
    J = json.load(open(result))
    names, _, _ = BP.space(4)
    return np.array([J['params'][n] for n in names], float)


def evaluate(theta, cant, azim, runs, seed):
    bp = B._bp(theta, 4, True)
    bp.st_mount_cant_deg = float(cant)
    bp.st_mount_azim_deg = float(azim)
    res = sad_py.run_mission_batch(int(runs), int(seed), bp)
    return {
        'duty': float(np.nanmean(np.asarray(res['st_geom_frac'], float))),
        'frame_rms_as': 3600.0 * SM.frame_error_deg(res),
        'floor_as': 3600.0 * SM.floor_deg(res),
        'gap_s': SM.outage_s(res),
        'out_pen': SM.outage_penalty(res),
        'cost': SM.cost(res),
        'mission_deg': float(np.nanmean(np.asarray(res['est_att_rms_track'], float))),
        'duty_pen': SM.penalty(res.get('st_geom_frac', [])),
        'acc_pen': SM.accuracy(res),
    }


def axis(spec):
    lo, hi, st = (float(x) for x in spec.split(':'))
    return np.arange(lo, hi + 1e-9, st)


def sweep(theta, cant, azim, runs, seed, workers=4, label=''):
    duty = np.full((len(cant), len(azim)), np.nan)
    frame = np.full_like(duty, np.nan)
    floor = np.full_like(duty, np.nan)
    cost = np.full_like(duty, np.nan)
    gap = np.full_like(duty, np.nan)
    mission = np.full_like(duty, np.nan)
    cells = [(i, j) for i in range(len(cant)) for j in range(len(azim))]

    def one(ij):
        i, j = ij
        return ij, evaluate(theta, cant[i], azim[j], runs, seed + i * 131 + j)

    done = 0
    with ThreadPoolExecutor(max_workers=max(1, int(workers))) as pool:
        for (i, j), r in pool.map(one, cells):
            duty[i, j] = r['duty']
            frame[i, j] = r['frame_rms_as']
            floor[i, j] = r['floor_as']
            cost[i, j] = r['cost']
            gap[i, j] = r['gap_s']
            mission[i, j] = r['mission_deg']
            done += 1
            if done % 400 == 0:
                print('  %s %d/%d cells, best cost %.4f'
                      % (label, done, len(cells), np.nanmin(cost)), flush=True)
    return dict(duty=duty, frame=frame, floor=floor, cost=cost, gap=gap,
                mission=mission)


def plot(cant, azim, d, out, title, cap_cost=None):
    fig, axs = plt.subplots(2, 3, figsize=(19.5, 10.0), constrained_layout=True)
    panels = [
        (axs[0, 0], d['duty'] * 100.0, 'geometric duty [%]', 'viridis', None, None),
        (axs[0, 1], d['frame'], 'in-band frame error [arcsec]', 'magma', None, None),
        (axs[0, 2], d['gap'], 'longest blind gap [s]', 'inferno', None, None),
        (axs[1, 0], d['floor'], 'effective floor  (Q R)^(1/4)  [arcsec]', 'cividis', None, None),
        (axs[1, 1], d['mission'], 'mission attitude RMS [deg]', 'turbo_r', None, None),
        (axs[1, 2], d['cost'], 'total mounting cost [deg]', 'turbo', None,
         LogNorm(vmin=np.nanpercentile(d['cost'], 1), vmax=np.nanmax(d['cost']))),
    ]
    i, j = np.unravel_index(np.nanargmin(d['cost']), d['cost'].shape)
    for ax, z, lbl, cmap, _, norm in panels:
        mesh = ax.pcolormesh(azim, cant, z, shading='nearest', cmap=cmap, norm=norm)
        fig.colorbar(mesh, ax=ax, label=lbl)
        ax.plot(OPT_AZIM, OPT_CANT, 'o', ms=11, mfc='none', mec='w', mew=2.2,
                label='tuned mounting' if ax is axs[0, 0] else None)
        ax.plot(azim[j], cant[i], '*', ms=17, color='#ff3355',
                label='grid optimum' if ax is axs[0, 0] else None)
        ax.set_xlabel('azimuth [deg]')
        ax.set_ylabel('cant [deg]')
        ax.set_title(lbl)
        if len(azim) < 60:                      # zoom: show the cell edges
            ax.set_xticks(np.arange(np.ceil(azim[0] / 2) * 2, azim[-1] + 0.1, 2))
    # the duty breakpoints, so the penalty regime is readable on the cost panel
    ax = axs[1, 2]
    ax.contour(azim, cant, d['duty'] * 100.0, levels=[90.0, 98.0], colors='w',
               linewidths=0.9, linestyles=['--', '-'])
    axs[0, 0].legend(loc='lower right', fontsize=9)
    fig.suptitle(title)
    fig.savefig(out, dpi=150)
    print('wrote %s' % out)


def summarise(name, cant, azim, d):
    i, j = np.unravel_index(np.nanargmin(d['cost']), d['cost'].shape)
    print('%s: %d x %d = %d mountings' % (name, len(cant), len(azim), len(cant) * len(azim)))
    print('  frame error  min %.0f  p25 %.0f  median %.0f  p75 %.0f  max %.0f arcsec'
          % (np.nanmin(d['frame']), *np.nanpercentile(d['frame'], [25, 50, 75]),
             np.nanmax(d['frame'])))
    print('  floor        min %.1f  max %.1f arcsec' % (np.nanmin(d['floor']), np.nanmax(d['floor'])))
    print('  duty         min %.1f%%  max %.1f%%' % (100 * np.nanmin(d['duty']), 100 * np.nanmax(d['duty'])))
    print('  longest gap  min %.0f s  median %.0f s  max %.0f s'
          % (np.nanmin(d['gap']), np.nanmedian(d['gap']), np.nanmax(d['gap'])))
    print('  grid optimum cant %.2f azim %.2f -> cost %.4f  (frame %.1f arcsec, floor %.1f arcsec, duty %.2f%%)'
          % (cant[i], azim[j], d['cost'][i, j], d['frame'][i, j], d['floor'][i, j],
             100 * d['duty'][i, j]))
    return cant[i], azim[j]


def main():
    here = os.path.dirname(__file__)
    ap = argparse.ArgumentParser()
    ap.add_argument('--result', default=os.path.join(here, '..', 'results_opt',
                                                     'bank_current.json'))
    ap.add_argument('--cant', default='20:140:2.5')
    ap.add_argument('--azim', default='0:357.5:2.5')
    ap.add_argument('--runs', type=int, default=2)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--seed', type=int, default=11)
    ap.add_argument('--zoom', default='', help='cant=lo:hi:step,azim=lo:hi:step')
    ap.add_argument('--zoom-runs', type=int, default=4)
    ap.add_argument('--out', default=os.path.join(here, '..', 'results_opt',
                                                  'fig_mount_floor.png'))
    ap.add_argument('--out2', default=os.path.join(here, '..', 'results_opt',
                                                   'fig_mount_floor_zoom.png'))
    a = ap.parse_args()

    theta = tuned_theta(a.result)
    cant, azim = axis(a.cant), axis(a.azim)
    t0 = time.perf_counter()
    full = sweep(theta, cant, azim, a.runs, a.seed, a.workers, 'full')
    print('full sweep %d cells, %.1f s wall' % (len(cant) * len(azim), time.perf_counter() - t0))
    best_full = summarise('full', cant, azim, full)
    plot(cant, azim, full, a.out,
         'Mounting scored on duty + measurement accuracy — %.1f deg grid, %d runs/cell'
         % ((cant[1] - cant[0]), a.runs))

    out = os.path.join(os.path.dirname(a.out), 'mount_floor_sweep.json')
    with open(out, 'w') as f:
        json.dump({'cant': cant.tolist(), 'azim': azim.tolist(), 'runs': a.runs,
                   'duty': full['duty'].tolist(), 'frame_rms_as': full['frame'].tolist(),
                   'floor_as': full['floor'].tolist(), 'cost': full['cost'].tolist(),
                   'gap_s': full['gap'].tolist(),
                   'mission_deg': full['mission'].tolist(),
                   'grid_optimum': {'cant': best_full[0], 'azim': best_full[1]},
                   'schema': 'duty + 1.9*frame_error [deg]'}, f, indent=1)
    print('wrote %s' % out)

    if a.zoom:
        zc, za = a.zoom.split(',')
        zc, za = axis(zc.split('=')[1]), axis(za.split('=')[1])
        t1 = time.perf_counter()
        z = sweep(theta, zc, za, a.zoom_runs, a.seed + 7, a.workers, 'zoom')
        print('zoom sweep %d cells, %.1f s wall' % (len(zc) * len(za), time.perf_counter() - t1))
        zb = summarise('zoom', zc, za, z)
        plot(zc, za, z, a.out2,
             'Mounting cost zoom — %.1f deg grid, %d runs/cell' % (zc[1] - zc[0], a.zoom_runs))
        out2 = os.path.join(os.path.dirname(a.out2), 'mount_floor_sweep_zoom.json')
        with open(out2, 'w') as f:
            json.dump({'cant': zc.tolist(), 'azim': za.tolist(), 'runs': a.zoom_runs,
                       'duty': z['duty'].tolist(), 'frame_rms_as': z['frame'].tolist(),
                       'floor_as': z['floor'].tolist(), 'cost': z['cost'].tolist(),
                       'mission_deg': z['mission'].tolist(),
                       'grid_optimum': {'cant': zb[0], 'azim': zb[1]},
                       'schema': 'duty + 1.9*frame_error [deg]'}, f, indent=1)
        print('wrote %s' % out2)


if __name__ == '__main__':
    main()