"""Control-on-estimate performance after a gyro-calibrated tracker bias.

This is the closed-loop performance companion to the gyro calibration study
(``docs/GYRO_BIAS_CALIBRATION.md``).  It runs the 12-state two-head QRAUKF with
``ctrl_use_est=True`` and compares three cases:

  baseline          no calibration, production per-head gauge
  calibrated        the truth-seeded attitude + per-head bias at the end of
                    the first 570 s calibration block (600 -> 1170 s)
  calibrated+roll   the same, plus the 90 deg roll-avoid at 2 deg/s

The truth seed is the *ideal* calibration: it sets the attitude and both bias
blocks from the truth, so its 0.2" bias error is an upper bound.  The realistic
DMU41-02 calibration carries ~6.1" (1 block), ~4.0" (2 blocks), ~3.2" (4) of
bias error and does not reset the attitude.  The mission's IMU profile is
unchanged; the DMU41-02 is the calibration model's gyro.  The in-mission
maneuver (closed-loop guidance through the blocks) is the next step.

Run:
    python -m SAD_Project.diagnostics.perf_calibrated_control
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
import sad_py


def _theta(path):
    J = json.load(open(path))
    names, _, _ = BP.space(4)
    return np.array([J['params'][n] for n in names], float)


def one_run(th, seed, seed_t, roll, heads=2, dt=0.2):
    bp = B._bp(th, 4, True)
    bp.ctrl_use_est = True
    bp.track_dt = float(dt)
    bp.qraukf_n_st_heads = int(heads)
    if heads == 2:
        bp.st_secondary = 2
        bp.st2_mount_cant_deg = 100.0
        bp.st2_mount_azim_deg = 180.0
    else:
        bp.st_secondary = 0
    bp.record_history = True
    bp.qraukf_seed_truth_t_s = float(seed_t)
    bp.qraukf_disable_gauge = bool(seed_t) and heads == 2
    if roll:
        bp.point_roll_avoid = True
        bp.point_roll_max_deg = 90.0
        bp.point_roll_rate_deg_s = 2.0
    r = sad_py.run_mission_batch(1, seed, bp)
    t = np.asarray(r['hist_t'], float)
    pt = np.asarray(r['hist_point_raw_ang_deg'], float)          # deg
    vis = np.asarray(r['hist_point_vis'], float) > 0.5
    est = np.asarray(r['hist_est_err_deg'], float) * 3600.0      # arcsec
    w = np.asarray(r['hist_w'], float).reshape(len(t), 3)
    wn = np.linalg.norm(w, axis=1) * 180.0 / np.pi
    keep = vis & np.isfinite(pt) & (pt <= 1.0) & (t >= 600.0)
    q = np.isfinite(est) & (wn < 0.16)
    bh = np.asarray(r['est_st_bias_hat'], float).reshape(-1, 3)
    bd = np.asarray(r['est_st_bias_drawn'], float).reshape(-1, 3)
    return dict(
        inpass50=float(np.median(pt[keep]) * 3600.0),
        inpass90=float(np.percentile(pt[keep], 90) * 3600.0),
        quiet50=float(np.median(est[q])),
        quiet_rms=float(np.sqrt(np.mean(est[q] ** 2))),
        bias_as=float(np.degrees(np.linalg.norm(bh[0] - bd[0])) * 3600.0),
    )


def main():
    here = os.path.dirname(__file__)
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', default='7100,7101')
    ap.add_argument('--seed-t', type=float, default=1170.0,
                    help='truth-seed epoch [s]; 0 = no calibration (baseline). '
                         '1170 = end of the first 570 s block from 600 s')
    ap.add_argument('--roll', action='store_true')
    ap.add_argument('--heads', type=int, default=2, choices=(1, 2),
                    help='1 = the single-head 9-state; 2 = the 12-state design')
    ap.add_argument('--vector', default=os.path.join(
        here, '..', 'results_opt', 'bank_result_bank4_twohead_v2.json'))
    ap.add_argument('--out', default='')
    a = ap.parse_args()

    th = _theta(a.vector)
    seeds = [int(x) for x in a.seeds.split(',') if x.strip()]
    if not a.out:
        suffix = '_1head' if a.heads == 1 else ''
        a.out = os.path.join(here, '..', 'results_diagnostics',
                             'perf_calibrated_control%s.json' % suffix)
    cases = [
        ('baseline (no cal, gauge on)', 0.0, False),
        ('calibrated (truth seed %.0f s)' % a.seed_t, a.seed_t, False),
        ('calibrated + roll 90', a.seed_t, True),
    ]
    out = dict(seeds=seeds, seed_t=a.seed_t, heads=a.heads, cases={})
    print('heads=%d  seeds=%s  seed_t=%.0f'
          % (a.heads, seeds, a.seed_t))
    print('%-34s %9s %9s %9s %9s %9s'
          % ('case', 'inp50', 'inp90', 'quiet50', 'q_rms', 'bias'))
    for name, st, roll in cases:
        rows = [one_run(th, sd, st, roll, heads=a.heads) for sd in seeds]
        m = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
        out['cases'][name] = dict(mean=m, runs=rows)
        print('%-34s %9.1f %9.1f %9.1f %9.1f %9.1f'
              % (name, m['inpass50'], m['inpass90'], m['quiet50'],
                 m['quiet_rms'], m['bias_as']), flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, 'w', encoding='utf-8') as f:
        json.dump(out, f, indent=2)
    print('wrote %s' % a.out)


if __name__ == '__main__':
    main()