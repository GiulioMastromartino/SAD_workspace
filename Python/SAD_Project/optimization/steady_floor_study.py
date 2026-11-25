"""Steady-state exploration: can the filter beat every source on its own?

The star tracker delivers a frame with ~130" error, the gyro carries the
attitude between frames, and the actuators are the disturbance path.  A filter
that fuses them should do better than *one* frame: the steady-state floor is
(Q*R)^(1/4), i.e. averaging ~sqrt(R/Q) frames.

This script measures where the adopted vector actually sits and sweeps the two
knobs that set the averaging -- the measurement variance ``q_obs`` and the
process-noise scale ``gamma`` -- to find how low the quiet-band error can go.

    python -m SAD_Project.optimization.steady_floor_study

Reported per point: quiet-band median/RMS, the frame median/RMS from the same
run, the (Q R)^(1/4) floor built from the *measured* frame variance, and the
consistency (NIS mean, NEES-attitude 95 % coverage).
"""
import argparse
import json
import os
import sys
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
import sad_py

AS = 3600.0 * 180.0 / np.pi      # arcsec per radian


def evaluate(th, q_obs, gamma, seeds, w_lo):
    est, frame, quiet, quiet_rms, nis, cov, rms = [], [], [], [], [], [], []
    for sd in seeds:
        bp = B._bp(th, 4, True)
        # member 0 is the primary (qraukf_*), members 1..3 are bank objects
        bp.qraukf_q_obs = float(q_obs)
        bp.qraukf_gamma = float(gamma)
        for bm in (bp.bank1, bp.bank2, bp.bank3):
            bm.q_obs = float(q_obs)
            bm.gamma = float(gamma)
        bp.record_history = True
        r = sad_py.run_mission_batch(1, int(sd), bp)
        t = np.array(r['hist_t'])
        e = np.array(r['hist_est_err_deg'], float) * 3600.0
        w = np.array(r['hist_w']).reshape(len(t), 3)
        wn = np.linalg.norm(w, axis=1) * 180.0 / np.pi
        ok = np.isfinite(e) & (wn < w_lo)
        g = lambda k: float(np.nanmean(np.asarray(r.get(k, [np.nan]), float)))
        quiet.append(np.median(e[ok])); quiet_rms.append(np.sqrt(np.mean(e[ok] ** 2)))
        frame.append(np.median(np.array(r['hist_st_err_deg'], float)[np.isfinite(
            np.array(r['hist_st_err_deg'], float))]) * 3600.0)
        nis.append(g('est_nis_mean')); cov.append(g('est_nees_att_cover95'))
        rms.append(g('est_att_rms'))
    return dict(quiet=float(np.mean(quiet)), quiet_rms=float(np.mean(quiet_rms)),
                frame=float(np.mean(frame)), nis=float(np.mean(nis)),
                cov=float(np.mean(cov)), rms=float(np.mean(rms)))


def main():
    here = os.path.dirname(__file__)
    ap = argparse.ArgumentParser()
    ap.add_argument('--result', default=os.path.join(here, '..', 'results_opt',
                                                     'bank_current.json'))
    ap.add_argument('--seeds', nargs='+', type=int, default=[4242, 91])
    ap.add_argument('--q-obs', default='1e-9,1e-8,1e-7,1e-6,1e-5')
    ap.add_argument('--gamma', default='1,3,10,30')
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--out', default=os.path.join(here, '..', 'results_opt',
                                                  'fig_steady_floor.png'))
    a = ap.parse_args()

    J = json.load(open(a.result))
    names, _, _ = BP.space(4)
    th = np.array([J['params'][n] for n in names], float)
    w_lo = float(J['params'].get('w_lo', 0.16))
    q_list = [float(x) for x in a.q_obs.split(',')]
    g_list = [float(x) for x in a.gamma.split(',')]

    base = evaluate(th, J['params']['m0_q_obs'], J['params']['m0_gamma'], a.seeds, w_lo)
    q_g = float(J['params']['m0_q_gyro'])
    floor = lambda var_as: float((q_g * (var_as / AS) ** 2) ** 0.25 * AS)
    print('adopted vector: quiet median %.0f"  frame median %.0f"  (Q R)^(1/4) %.0f"  '
          'NIS %.2f cov %.2f  mission rms %.3f deg'
          % (base['quiet'], base['frame'], floor(base['frame']), base['nis'],
             base['cov'], base['rms']))

    grid = [(q, g) for q in q_list for g in g_list]
    with ThreadPoolExecutor(max_workers=max(1, a.workers)) as pool:
        out = list(pool.map(lambda qg: (qg, evaluate(th, qg[0], qg[1], a.seeds, w_lo)), grid))
    res = {qg: r for qg, r in out}

    print('\n%-10s %6s %9s %8s %7s %6s %6s %9s'
          % ('q_obs', 'gamma', 'quiet_med', 'quiet_rms', 'floor', 'NIS', 'cov', 'rms[deg]'))
    for q in q_list:
        for g in g_list:
            r = res[(q, g)]
            print('%-10.1e %6.1f %9.0f %8.0f %7.0f %6.2f %6.2f %9.4f'
                  % (q, g, r['quiet'], r['quiet_rms'], floor(r['frame']), r['nis'],
                     r['cov'], r['rms']))

    best = min(res.items(), key=lambda kv: kv[1]['quiet'])
    print('\nlowest quiet-band median: q_obs %.1e gamma %.1f -> %.0f" '
          '(frame %.0f", floor %.0f", mission rms %.4f deg)'
          % (*best[0], best[1]['quiet'], best[1]['frame'],
             floor(best[1]['frame']), best[1]['rms']))

    fig, axs = plt.subplots(1, 2, figsize=(14.0, 5.2), constrained_layout=True)
    for g in g_list:
        vals = [res[(q, g)]['quiet'] for q in q_list]
        axs[0].plot(q_list, vals, 'o-', label='gamma %.0f' % g)
    axs[0].axhline(base['frame'], ls='--', color='#4a6d8c',
                   label='one frame median (%.0f")' % base['frame'])
    axs[0].axhline(floor(base['frame']), ls=':', color='#1e7f4f',
                   label='(Q R)^(1/4) floor (%.0f")' % floor(base['frame']))
    axs[0].set_xscale('log'); axs[0].set_yscale('log')
    axs[0].set_xlabel('q_obs  [rad^2]  (measurement variance)')
    axs[0].set_ylabel('quiet-band median error [arcsec]')
    axs[0].set_title('Steady state vs measurement variance', fontsize=10.5)
    axs[0].legend(fontsize=8); axs[0].grid(alpha=0.25, which='both')

    for g in g_list:
        vals = [res[(q, g)]['rms'] for q in q_list]
        axs[1].plot(q_list, vals, 'o-', label='gamma %.0f' % g)
    axs[1].set_xscale('log')
    axs[1].set_xlabel('q_obs  [rad^2]')
    axs[1].set_ylabel('mission attitude RMS [deg]')
    axs[1].set_title('Mission error vs measurement variance', fontsize=10.5)
    axs[1].legend(fontsize=8); axs[1].grid(alpha=0.25, which='both')

    fig.suptitle('Steady-state exploration: how far below one frame can the bank go?',
                 fontsize=12)
    fig.savefig(a.out, dpi=145)
    print('wrote %s' % a.out)


if __name__ == '__main__':
    main()