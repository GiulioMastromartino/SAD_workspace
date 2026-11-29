"""Calibrate the performance star-tracker replica from the catalogue model.

Runs version 2 (``star_tracker_model = 2``, catalogue/Wahba) once per seed,
records the per-head frame error, the drawn per-run bias, the validity and the
outage, and writes the parameter document consumed by version 3.

    python -m SAD_Project.diagnostics.calibrate_st_performance --runs 6

No physical star field is stored: only the measured output performance.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'python'))

import SAD_Project.optimization.bank_optimizer as B
import SAD_Project.optimization.bank_params as BP
import SAD_Project.optimization.st_performance as SP
import sad_py


def _theta(path):
    J = json.load(open(path))
    names, _, _ = BP.space(4)
    return np.array([J['params'][n] for n in names], float)


def main():
    here = os.path.dirname(__file__)
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', type=int, default=6,
                    help='missions; one per seed (default 6)')
    ap.add_argument('--seed', type=int, default=7000)
    ap.add_argument('--vector', default=os.path.join(
        here, '..', 'results_opt', 'bank_result_bank4_twohead_v2.json'))
    ap.add_argument('--dt', type=float, default=0.2,
                    help='filter/control step [s] (the tracker frames at 5 Hz)')
    ap.add_argument('--secondary', action='store_true', default=True,
                    help='include the second head at 100/180 (default on)')
    ap.add_argument('--no-secondary', dest='secondary', action='store_false')
    ap.add_argument('--cant', type=float, default=100.0)
    ap.add_argument('--azim', type=float, default=180.0)
    ap.add_argument('--catalogue-hz', type=float, default=5.0)
    ap.add_argument('--rate-gate', type=float, default=3.0)
    ap.add_argument('--sigma', type=float, default=1e-4,
                    help='reported frame sigma [rad] (the catalogue 20.6")')
    ap.add_argument('--out', default=os.path.join(
        here, '..', 'results_opt', 'st_performance_v2.json'))
    a = ap.parse_args()

    th = _theta(a.vector)
    bp = B._bp(th, 4, True)                  # catalogue model 2
    bp.track_dt = float(a.dt)
    bp.record_history = True
    if a.secondary:
        bp.st_secondary = 2
        bp.st2_mount_cant_deg = float(a.cant)
        bp.st2_mount_azim_deg = float(a.azim)

    seeds = [a.seed + i for i in range(a.runs)]
    runs = []
    print('catalogue calibration: model=%d dt=%.2f s secondary=%s runs=%d'
          % (bp.star_tracker_model, bp.track_dt, a.secondary, len(seeds)))
    for i, sd in enumerate(seeds):
        r = sad_py.run_mission_batch(1, sd, bp)
        runs.append(r)
        e = np.asarray(r.get('hist_st_err1_deg', []), float)
        e = e[np.isfinite(e)]
        print('  %d/%d seed %d: frames %d, median %.1f"'
              % (i + 1, len(seeds), sd, e.size,
                 3600.0 * np.median(e) if e.size else float('nan')),
              flush=True)

    source = dict(
        model=2,
        vector=os.path.abspath(a.vector),
        seeds=seeds,
        dt_s=float(bp.track_dt),
        mounts_deg=dict(
            primary=dict(cant=float(bp.st_mount_cant_deg),
                         azim=float(bp.st_mount_azim_deg)),
            secondary=dict(cant=float(a.cant), azim=float(a.azim))
            if a.secondary else None),
        catalogue_hz=float(a.catalogue_hz),
        rate_gate_deg_s=float(a.rate_gate),
        sigma_rad=float(a.sigma),
        note='version-3 replica calibration from the corrected catalogue; '
             'the star field is not stored',
    )
    perf = SP.extract(runs, source)
    path = SP.save(perf, a.out)

    ev = perf['evidence']
    f1, f2 = ev['frame']['primary'], ev['frame']['secondary']
    b1 = ev['bias']['primary']
    av = ev['availability']
    print('\nframe primary   : n=%d median %.1f" rms %.1f" sigma_axis %.1f"'
          % (f1['n'], 3600*f1['median'], 3600*f1['rms'],
             3600*f1['sigma_axis_deg']))
    if f2['n']:
        print('frame secondary : n=%d median %.1f" rms %.1f"'
              % (f2['n'], 3600*f2['median'], 3600*f2['rms']))
    print('bias primary    : max %.1f", std [%.1f %.1f %.1f]"'
          % (3600*b1['max_norm_deg'], *[3600*x for x in b1['std_deg']]))
    print('head frame corr : %.3f' % ev['frame']['head_corr'])
    print('availability    : valid %.3f, outage p50/p90/max %.0f/%.0f/%.0f s'
          % (av['valid_fraction'], av['outage_s']['p50'],
             av['outage_s']['p90'], av['outage_s']['max']))
    print('white residual  : %.1f" (one-axis, bias removed)'
          % (3600.0 * perf['model']['white_sigma_deg']['primary']))
    print('wrote %s' % path)


if __name__ == '__main__':
    main()