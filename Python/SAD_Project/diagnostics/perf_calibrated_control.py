"""Control-on-estimate performance after a tracker-bias calibration.

Closed-loop companion to the gyro calibration study
(``docs/GYRO_BIAS_CALIBRATION.md``).  It runs the QRAUKF with
``ctrl_use_est=True`` and compares:

  baseline          no calibration, production per-head gauge
  calibrated        the truth-seeded attitude + per-head bias at the end of
                    the first 570 s calibration block (600 -> 1170 s)
  calibrated+roll   the same, plus the 90 deg roll-avoid at 2 deg/s

The truth seed is the *ideal* calibration: it sets the attitude and both bias
blocks from the truth, so its 0.2" bias error is an upper bound.  The realistic
DMU41-02 calibration carries ~6.1" (1 block), ~4.0" (2 blocks), ~3.2" (4) of
bias error and does not reset the attitude.  The mission's IMU profile is
unchanged; the DMU41-02 is the calibration model's gyro.

The truth-free variant flies the closed-loop maneuver instead:

  python -m SAD_Project.diagnostics.perf_calibrated_control \\
      --maneuver-t0 600 --maneuver-t2 6840 --imu-model 2 --seeds 7100,7101

With ``--maneuver-t0`` the default case list becomes the production gauge and
the gauge-disabled per-head filter (the two rows of the sibling pointing map);
``--seed-t > 0`` adds the truth-seeded oracle for contrast.  Nothing is seeded
in the no-truth cases: ``qraukf_seed_truth_t*`` stays 0 and truth is only the
score.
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
import SAD_Project.optimization.pointing_map as PM
import SAD_Project.core.config as C
import sad_py


def _theta(path):
    J = json.load(open(path))
    names, _, _ = BP.space(4)
    return np.array([J['params'][n] for n in names], float)


def _pass_metrics(t, q, rv, pt, keep, lab, pr):
    """Pointing-angle and ground-radius percentiles for one pass."""
    sel = (lab == pr) & keep
    if not sel.any():
        return dict(n=0, p50=float('nan'), p90=float('nan'),
                    r68=float('nan'), r95=float('nan'))
    idx = np.flatnonzero(sel)
    lat0 = float(C.EARTH_TARGET_LAT_DEG)
    lon0 = float(C.EARTH_TARGET_LON_DEG)
    rad = []
    for i in idx:
        bx = PM.body_x(q[i])
        p = PM.ellipsoid_hit(rv[i], bx)
        if p is None:
            continue
        th = PM.OMEGA_E * t[i]; ct, st = np.cos(th), np.sin(th)
        pe = np.array([ct * p[0] + st * p[1], -st * p[0] + ct * p[1], p[2]])
        la, lo = PM.geodetic(pe)
        e, n = PM.enu_km(lat0, lon0, la, lo)
        rad.append(np.hypot(e, n) * 1e3)
    ang = pt[idx] * 3600.0
    return dict(n=int(sel.sum()), p50=float(np.median(ang)),
                p90=float(np.percentile(ang, 90)),
                r68=float(np.percentile(rad, 68.3)) if rad else float('nan'),
                r95=float(np.percentile(rad, 95.5)) if rad else float('nan'))


def one_run(th, seed, seed_t, roll, heads=2, dt=0.2, imu=0,
            maneuver_t0=0.0, maneuver_t2=0.0, gauge=None, seed_t2=0.0):
    bp = B._bp(th, 4, True)
    bp.ctrl_use_est = True
    bp.track_dt = float(dt)
    bp.imu_model = int(imu)
    bp.qraukf_n_st_heads = int(heads)
    if heads == 2:
        bp.st_secondary = 2
        bp.st2_mount_cant_deg = 100.0
        bp.st2_mount_azim_deg = 180.0
    else:
        bp.st_secondary = 0
    bp.record_history = True
    bp.history_run = 0
    bp.qraukf_seed_truth_t_s = float(seed_t)
    bp.qraukf_seed_truth_t2_s = float(seed_t2)
    if gauge is None:
        bp.qraukf_disable_gauge = bool(seed_t) and heads == 2
    else:
        bp.qraukf_disable_gauge = bool(gauge)
    bp.maneuver_t0_s = float(maneuver_t0)
    bp.maneuver_t2_s = float(maneuver_t2)
    if roll:
        bp.point_roll_avoid = True
        bp.point_roll_max_deg = 90.0
        bp.point_roll_rate_deg_s = 2.0
    r = sad_py.run_mission_batch(1, seed, bp)
    t = np.asarray(r['hist_t'], float)
    q = np.asarray(r['hist_q'], float).reshape(len(t), 4)
    rv = np.asarray(r['hist_r'], float).reshape(len(t), 3)
    pt = np.asarray(r['hist_point_raw_ang_deg'], float)          # deg
    vis = np.asarray(r['hist_point_vis'], float) > 0.5
    est = np.asarray(r['hist_est_err_deg'], float) * 3600.0      # arcsec
    stv = np.asarray(r['hist_st_valid'], float).ravel() > 0.5
    w = np.asarray(r['hist_w'], float).reshape(len(t), 3)
    wn = np.linalg.norm(w, axis=1) * 180.0 / np.pi
    keep = vis & np.isfinite(pt) & (pt <= 1.0) & (t >= 600.0)
    quiet = stv & np.isfinite(est) & (wn < 0.16)
    bh = np.asarray(r['est_st_bias_hat'], float).reshape(-1, 3)
    bd = np.asarray(r['est_st_bias_drawn'], float).reshape(-1, 3)
    b2 = np.asarray(r['est_st_bias2_hat'], float).reshape(-1, 3)
    d2 = np.asarray(r['est_st_bias2_drawn'], float).reshape(-1, 3)
    lab, _wins = PM.passes(t, vis)

    out = dict(
        seed=int(seed),
        inpass50=float(np.median(pt[keep]) * 3600.0),
        inpass90=float(np.percentile(pt[keep], 90) * 3600.0),
        quiet50=float(np.median(est[quiet])),
        quiet_rms=float(np.sqrt(np.mean(est[quiet] ** 2))),
        bias_as=float(np.degrees(np.linalg.norm(bh[0] - bd[0])) * 3600.0),
        bias_axes_as=[float(x) for x in np.degrees(bh[0] - bd[0]) * 3600.0],
        st_bias_hat_as=[float(x) for x in np.degrees(bh[0]) * 3600.0],
        st_bias_drawn_as=[float(x) for x in np.degrees(bd[0]) * 3600.0],
        st_bias2_hat_as=[float(x) for x in np.degrees(b2[0]) * 3600.0],
        st_bias2_drawn_as=[float(x) for x in np.degrees(d2[0]) * 3600.0],
        bias_err_rms_as=float(np.degrees(r['est_st_bias_err_rms'][0]) * 3600.0),
        bias_diff_err_rms_as=float(
            np.degrees(r['est_st_bias_diff_err_rms'][0]) * 3600.0),
        # Common mode: only meaningful with two heads.  It is the quantity
        # the declared gauge holds at zero and no measurement can move.
        bias_mean_hat_as=float(
            np.degrees(np.linalg.norm((bh[0] + b2[0]) / 2.0)) * 3600.0)
        if heads == 2 else float('nan'),
        bias_mean_drawn_as=float(
            np.degrees(np.linalg.norm((bd[0] + d2[0]) / 2.0)) * 3600.0)
        if heads == 2 else float('nan'),
    )
    for pr in range(2):
        m = _pass_metrics(t, q, rv, pt, keep, lab, pr)
        out['pass%d_p50' % (pr + 1)] = m['p50']
        out['pass%d_p90' % (pr + 1)] = m['p90']
        out['pass%d_r68' % (pr + 1)] = m['r68']
        out['pass%d_r95' % (pr + 1)] = m['r95']
        out['pass%d_n' % (pr + 1)] = m['n']
    return out


def main():
    here = os.path.dirname(__file__)
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', default='7100,7101')
    ap.add_argument('--seed-t', type=float, default=1170.0,
                    help='truth-seed epoch [s]; 0 = no calibration (baseline). '
                         '1170 = end of the first 570 s block from 600 s')
    ap.add_argument('--seed-t2', type=float, default=0.0,
                    help='second truth-seed epoch [s]; 7410 = end of the '
                         '6840 s block, the last before pass 2')
    ap.add_argument('--roll', action='store_true')
    ap.add_argument('--imu-model', type=int, default=0, choices=(0, 1, 2))
    ap.add_argument('--maneuver-t0', type=float, default=0.0,
                    help='truth-free calibration maneuver start [s]; 0 = off')
    ap.add_argument('--maneuver-t2', type=float, default=0.0,
                    help='second truth-free block start [s]; 0 = off, '
                         '6840 = pre-pass-2 (ends 7410 s)')
    ap.add_argument('--gauge', choices=('on', 'off'), default=None,
                    help='override the per-head gauge (maneuver cases default '
                         'to both rows when this is omitted)')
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
        if a.maneuver_t0 > 0.0:
            suffix += '_maneuver'
        a.out = os.path.join(here, '..', 'results_diagnostics',
                             'perf_calibrated_control%s.json' % suffix)
    if a.maneuver_t0 > 0.0:
        if a.heads == 1:
            cases = [('maneuver 1 head (no gauge)', 0.0, a.roll,
                      None, a.maneuver_t0, a.maneuver_t2, 0.0)]
        elif a.gauge is not None:
            cases = [('maneuver gauge %s' % a.gauge, 0.0, a.roll,
                      a.gauge == 'off', a.maneuver_t0, a.maneuver_t2, 0.0)]
        else:
            cases = [('maneuver, gauge on (no cal)', 0.0, a.roll,
                      False, a.maneuver_t0, a.maneuver_t2, 0.0),
                     ('maneuver, gauge off (absolute)', 0.0, a.roll,
                      True, a.maneuver_t0, a.maneuver_t2, 0.0)]
        if a.seed_t > 0.0 and a.heads == 2:
            cases.append(('maneuver + truth seed (oracle)',
                          a.seed_t, a.roll, True, a.maneuver_t0,
                          a.maneuver_t2, a.seed_t2))
    else:
        cases = [
            ('baseline (no cal, gauge on)', 0.0, False, None, 0.0, 0.0, 0.0),
            ('calibrated (truth seed %.0f s)' % a.seed_t,
             a.seed_t, False, None, 0.0, 0.0, 0.0),
            ('calibrated + roll 90', a.seed_t, True, None, 0.0, 0.0, 0.0),
        ]
    out = dict(seeds=seeds, seed_t=a.seed_t, seed_t2=a.seed_t2, heads=a.heads,
               imu_model=a.imu_model, maneuver_t0=a.maneuver_t0,
               maneuver_t2=a.maneuver_t2, roll=bool(a.roll), cases={})
    print('heads=%d  imu=%d  maneuver_t0=%.0f  maneuver_t2=%.0f  roll=%s  '
          'seed_t=%.0f  seed_t2=%.0f  seeds=%s'
          % (a.heads, a.imu_model, a.maneuver_t0, a.maneuver_t2,
             a.roll, a.seed_t, a.seed_t2, seeds))
    print('%-40s %7s %7s %7s %7s %7s %7s %7s %7s %7s %7s'
          % ('case', 'bias', 'diff', 'mean', 'inp50', 'inp90', 'p2_r68',
             'p2_r95', 'quiet50', 'q_rms', 'biasRMS'))
    for name, st, roll, gauge, mt0, mt2, st2 in cases:
        rows = [one_run(th, sd, st, roll, heads=a.heads,
                        imu=a.imu_model, maneuver_t0=mt0, maneuver_t2=mt2,
                        gauge=gauge, seed_t2=st2)
                for sd in seeds]
        m = {k: (float(np.mean([r[k] for r in rows]))
                 if isinstance(rows[0][k], (int, float)) else None)
             for k in rows[0]}
        out['cases'][name] = dict(mean=m, runs=rows)
        print('%-40s %7.2f %7.2f %7.2f %7.1f %7.1f %7.0f %7.0f %7.1f %7.1f %7.2f'
              % (name, m['bias_as'], m['bias_diff_err_rms_as'],
                 m['bias_mean_hat_as'], m['inpass50'], m['inpass90'],
                 m['pass2_r68'], m['pass2_r95'], m['quiet50'],
                 m['quiet_rms'], m['bias_err_rms_as']), flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, 'w', encoding='utf-8') as f:
        json.dump(out, f, indent=2)
    print('wrote %s' % a.out)


if __name__ == '__main__':
    main()