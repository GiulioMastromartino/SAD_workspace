"""Tune the hybrid-FF v2 torque scale against the pointing map metric.

The previous gradient used the filter's track RMS; the figure's KPI is the
pointing-angle p50.  This is a cheap 1-D coordinate scan at the exact figure
point: six seeds, roll 90, two-head catalogue, 0.2 s, calibration blocks at
600/6840 s.  It reuses the same ``run``/pass/line-of-sight as
``pointing_map.py`` so the printed p50 is the panel number.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, '..')
sys.path.insert(0, os.path.join(HERE, '..', '..'))
sys.path.insert(0, os.path.join(HERE, '..', 'python'))

import SAD_Project.core.config as C
import SAD_Project.optimization.pointing_map as PM

V2 = os.path.join(ROOT, 'results_opt', 'qraukf_result_hybrid_ff_v2.json')
OUT = os.path.join(ROOT, 'results_opt', 'hybrid_ff_v2_pointing_scan.json')


def _angle_p50(scales, seed, runs=6, t0=600.0, t2=6840.0):
    bins = {s: {0: [], 1: []} for s in scales}
    for k in range(runs):
        for s in scales:
            t, q, rv, vis, keep = PM.run(
                None, dt=0.2, seed=seed + k, ctrl_est=True, two=True, imu=2,
                maneuver_t0=t0, maneuver_t2=t2, roll=True,
                variant='hybrid_ff', torque_scale=float(s))
            lab, wins = PM.passes(t, vis)
            los = PM.los_unit(t, rv)
            for pr in range(min(2, len(wins))):
                for i in np.flatnonzero((lab == pr) & keep):
                    bx = PM.body_x(q[i])
                    ang = np.degrees(np.arccos(
                        np.clip(float(np.dot(bx, los[i])), -1.0, 1.0))) * 3600.0
                    bins[s][pr].append(ang)
    out = {}
    for s in scales:
        p1 = np.percentile(bins[s][0], 50) if bins[s][0] else np.nan
        p2 = np.percentile(bins[s][1], 50) if bins[s][1] else np.nan
        out[float(s)] = {'p50_pass1_as': float(p1),
                         'p50_pass2_as': float(p2),
                         'mean_as': float(np.nanmean([p1, p2]))}
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scales', default='0.7,0.8,0.9,0.95,1.0,1.05,1.1,1.2,1.3,1.5')
    ap.add_argument('--seed', type=int, default=990000)
    ap.add_argument('--runs', type=int, default=6)
    ap.add_argument('--maneuver-t0', type=float, default=600.0)
    ap.add_argument('--maneuver-t2', type=float, default=6840.0)
    ap.add_argument('--out', default=OUT)
    a = ap.parse_args()
    # The figure's CLI sets --filter-heads 2; importing the module does not
    # run main(), so set the same two-head state explicitly.
    PM.NST = 2
    scales = [float(x) for x in a.scales.split(',') if x.strip()]
    res = _angle_p50(scales, a.seed, a.runs, a.maneuver_t0, a.maneuver_t2)
    best = min(res, key=lambda s: res[s]['mean_as'])
    print('scale   p50 pass1 [arcsec]   p50 pass2 [arcsec]   mean [arcsec]')
    for s in scales:
        r = res[s]
        print(f'{s:5.2f}   {r["p50_pass1_as"]:18.2f}   '
              f'{r["p50_pass2_as"]:18.2f}   {r["mean_as"]:12.2f}')
    print(f'best scale = {best:.3f}')
    with open(a.out, 'w') as f:
        json.dump({'scan': res, 'best_scale': best,
                   'config': {'seed': a.seed, 'runs': a.runs,
                              'maneuver_t0_s': a.maneuver_t0,
                              'maneuver_t2_s': a.maneuver_t2,
                              'vector': V2}}, f, indent=2)
    print('written:', a.out)


if __name__ == '__main__':
    main()