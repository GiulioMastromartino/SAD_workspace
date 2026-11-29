"""Validate the version-3 performance replica against the version-2 evidence.

Runs the replica with the calibrated parameter document and compares the frame
median/RMS/sigma, the per-run bias and the availability against the catalogue
runs that produced the document.  No catalogue stars are generated here.

    python -m SAD_Project.diagnostics.validate_st_performance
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


def _fmt(name, a, b, unit='"'):
    d = b - a if (np.isfinite(a) and np.isfinite(b)) else np.nan
    print('%-28s v2 %8.1f%s   v3 %8.1f%s   delta %+8.1f'
          % (name, a, unit, b, unit, d))


def main():
    here = os.path.dirname(__file__)
    ap = argparse.ArgumentParser()
    ap.add_argument('--perf', default=os.path.join(
        here, '..', 'results_opt', 'st_performance_v2.json'))
    ap.add_argument('--runs', type=int, default=0,
                    help='0 = the seeds recorded in the calibration')
    ap.add_argument('--vector', default=os.path.join(
        here, '..', 'results_opt', 'bank_result_bank4_twohead_v2.json'))
    ap.add_argument('--dt', type=float, default=0.2)
    ap.add_argument('--out', default='')
    a = ap.parse_args()

    perf = SP.load(a.perf)
    src = perf['source']
    seeds = list(src.get('seeds', []))
    if a.runs:
        base = seeds[0] if seeds else 7000
        seeds = [base + i for i in range(a.runs)]

    th = _theta(a.vector)
    bp = B._bp(th, 4, True, st_performance=perf)
    bp.track_dt = float(a.dt)
    bp.record_history = True
    mount = src.get('mounts_deg') or {}
    sec = mount.get('secondary')
    if sec:
        bp.st_secondary = 2
        bp.st2_mount_cant_deg = float(sec['cant'])
        bp.st2_mount_azim_deg = float(sec['azim'])

    print('version-3 replica: %d runs, dt=%.2f s, secondary=%s'
          % (len(seeds), bp.track_dt, bool(sec)))
    runs = []
    for i, sd in enumerate(seeds):
        runs.append(sad_py.run_mission_batch(1, sd, bp))
        e = np.asarray(runs[-1].get('hist_st_err1_deg', []), float)
        e = e[np.isfinite(e)]
        print('  %d/%d seed %d: median %.1f"'
              % (i + 1, len(seeds), sd, np.median(e) if e.size else np.nan),
              flush=True)

    got = SP.extract(runs, dict(src, model=3))
    if a.out:
        SP.save(got, a.out)

    e2 = perf['evidence']
    e3 = got['evidence']
    f2, f3 = e2['frame']['primary'], e3['frame']['primary']
    b2, b3 = e2['bias']['primary'], e3['bias']['primary']
    a2, a3 = e2['availability'], e3['availability']

    print('\nframe (primary)')
    _fmt('median', 3600*f2['median'], 3600*f3['median'], '"')
    _fmt('RMS', 3600*f2['rms'], 3600*f3['rms'], '"')
    _fmt('sigma one-axis', 3600*f2['sigma_axis_deg'],
         3600*f3['sigma_axis_deg'], '"')
    print('bias (primary, arcsec)')
    _fmt('max norm', b2['max_norm_deg'] * 3600, b3['max_norm_deg'] * 3600, '"')
    print('availability')
    _fmt('valid fraction', a2['valid_fraction'] * 100,
         a3['valid_fraction'] * 100, '%')
    _fmt('outage p50 [s]', a2['outage_s']['p50'], a3['outage_s']['p50'], '')
    _fmt('outage max [s]', a2['outage_s']['max'], a3['outage_s']['max'], '')
    print('head frame corr            v2 %.3f   v3 %.3f'
          % (e2['frame']['head_corr'], e3['frame']['head_corr']))


if __name__ == '__main__':
    main()