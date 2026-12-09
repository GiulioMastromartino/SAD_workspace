"""Scan the first-order torque-command lead at the hybrid-FF v2 point.

The lead is ``qraukf_torque_lead``: tau(t + lead*dt) is approximated by
tau(t) + lead * (tau(t) - tau(t-dt)).  This reuses the figure's exact
pointing-angle p50 and six/twenty-four seed protocol.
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

import SAD_Project.optimization.pointing_map as PM

V2 = os.path.join(ROOT, 'results_opt', 'qraukf_result_hybrid_ff_v2.json')
OUT = os.path.join(ROOT, 'results_opt', 'hybrid_ff_v2_lead_scan.json')


def _scan(leads, scale, seed, runs, t0, t2):
    bins = {float(l): {0: [], 1: []} for l in leads}
    for k in range(runs):
        for lead in leads:
            t, q, rv, vis, keep = PM.run(
                None, dt=0.2, seed=seed + k, ctrl_est=True, two=True, imu=2,
                maneuver_t0=t0, maneuver_t2=t2, roll=True,
                variant='hybrid_ff', torque_scale=scale,
                torque_lead=float(lead))
            lab, wins = PM.passes(t, vis)
            los = PM.los_unit(t, rv)
            for pr in range(min(2, len(wins))):
                for i in np.flatnonzero((lab == pr) & keep):
                    bx = PM.body_x(q[i])
                    ang = np.degrees(np.arccos(
                        np.clip(float(np.dot(bx, los[i])), -1.0, 1.0))) * 3600.0
                    bins[float(lead)][pr].append(ang)
    out = {}
    for lead in leads:
        p1 = np.percentile(bins[float(lead)][0], 50)
        p2 = np.percentile(bins[float(lead)][1], 50)
        out[float(lead)] = {'p50_pass1_as': float(p1),
                            'p50_pass2_as': float(p2),
                            'mean_as': float(0.5 * (p1 + p2))}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--leads', default='0.0,0.5,1.0')
    ap.add_argument('--scale', type=float, default=None)
    ap.add_argument('--seed', type=int, default=990000)
    ap.add_argument('--runs', type=int, default=24)
    ap.add_argument('--maneuver-t0', type=float, default=600.0)
    ap.add_argument('--maneuver-t2', type=float, default=6840.0)
    ap.add_argument('--out', default=OUT)
    a = ap.parse_args()
    PM.NST = 2
    scale = (float(json.load(open(V2)).get('torque_scale', 1.0))
             if a.scale is None else a.scale)
    leads = [float(x) for x in a.leads.split(',') if x.strip()]
    res = _scan(leads, scale, a.seed, a.runs, a.maneuver_t0, a.maneuver_t2)
    best = min(res, key=lambda l: res[l]['mean_as'])
    print(f'scale={scale:.3f}  leads={leads}')
    print('lead    p50 pass1 [as]   p50 pass2 [as]   mean [as]')
    for lead in leads:
        r = res[lead]
        print(f'{lead:5.2f}   {r["p50_pass1_as"]:16.3f}   '
              f'{r["p50_pass2_as"]:16.3f}   {r["mean_as"]:9.3f}')
    print(f'best lead = {best:.3f}')
    with open(a.out, 'w') as f:
        json.dump({'scan': res, 'best_lead': best, 'scale': scale,
                   'config': {'seed': a.seed, 'runs': a.runs,
                              'maneuver_t0_s': a.maneuver_t0,
                              'maneuver_t2_s': a.maneuver_t2,
                              'vector': V2}}, f, indent=2)
    print('written:', a.out)


if __name__ == '__main__':
    main()