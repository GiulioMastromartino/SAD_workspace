"""Error budget of the attitude filter bank: where the mission RMS comes from.

    python -m SAD_Project.optimization.plot_error_budget --result <json> --out <png>

Three panels, all in arcseconds on a log scale where it matters:

  1. estimate error and star-tracker frame error against time, with the
     manoeuvre windows (|w| above the bank's w_hi) shaded -- shows that the
     mission RMS is set by a handful of fast slews and by the frame noise;
  2. the share of the squared error by rate band, so the RMS can be attributed;
  3. the ladder from the datasheet sigma to the achieved error, so "theoretical
     floor" and "measured floor" cannot be confused again.
"""
import argparse
import json
import os
import sys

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

AS = 3600.0 * 180.0 / np.pi


def load(result, members):
    J = json.load(open(result))
    names, _, _ = BP.space(members)
    theta = np.array([J['params'][n] for n in names], float)
    bp = B._bp(theta, members, True)
    bp.record_history = True
    r = sad_py.run_mission_batch(1, 4242, bp)
    t = np.array(r['hist_t'])
    est = np.array(r['hist_est_err_deg'], float) * 3600.0
    st = np.array(r['hist_st_err_deg'], float) * 3600.0
    w = np.array(r['hist_w']).reshape(len(t), 3)
    wn = np.linalg.norm(w, axis=1) * 180.0 / np.pi
    w_lo = J['params'].get('w_lo', 0.5)
    w_hi = J['params'].get('w_hi', 3.0)
    return J, t, est, st, wn, w_lo, w_hi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--result', default=os.path.join(
        os.path.dirname(__file__), '..', 'results_opt', 'bank_current.json'))
    ap.add_argument('--members', type=int, default=4)
    ap.add_argument('--out', default=os.path.join(
        os.path.dirname(__file__), '..', 'results_opt', 'fig_error_budget.png'))
    a = ap.parse_args()

    J, t, est, st, wn, w_lo, w_hi = load(a.result, a.members)
    ok = np.isfinite(est)
    mst = np.isfinite(st)
    overall_as = np.sqrt(np.mean(est[ok] ** 2))          # arcsec
    overall = overall_as / 3600.0                        # deg

    fig = plt.figure(figsize=(13.6, 9.2))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.35, 1.0], hspace=0.36, wspace=0.46)

    # ---- 1. time line ----------------------------------------------------
    ax = fig.add_subplot(gs[0, :])
    ax.plot(t, np.where(mst, st, np.nan), '.', ms=2.0, color='#7a8fa6',
            alpha=0.55, label='star-tracker frame error')
    ax.plot(t, np.where(ok, est, np.nan), lw=1.0, color='#c2302b',
            label='estimate error (published member)')
    # manoeuvre windows: |w| above the bank's blind band
    fast = wn > w_hi
    edges = np.flatnonzero(np.diff(np.r_[0, fast.view(np.int8), 0]))
    for i in range(0, len(edges), 2):
        if i + 1 < len(edges):
            ax.axvspan(t[min(edges[i], len(t) - 1)], t[min(edges[i + 1], len(t) - 1)],
                       color='#e8b04b', alpha=0.30, lw=0)
    ax.scatter([], [], marker='s', s=60, color='#e8b04b', alpha=0.5,
               label='manoeuvre  |w| > %.2f deg/s' % w_hi)
    for y, lbl, col in ((np.median(est[ok]), 'estimate median %.0f arcsec' % np.median(est[ok]), '#c2302b'),
                        (np.median(st[mst]), 'frame median %.0f arcsec' % np.median(st[mst]), '#4a6d8c')):
        ax.axhline(y, ls='--', lw=0.9, color=col)
        ax.annotate(lbl, (t[-1], y), xytext=(-4, 4), textcoords='offset points',
                    ha='right', va='bottom', fontsize=8.5, color=col)
    ax.set_yscale('log')
    ax.set_xlim(t[0], t[-1])
    ax.set_ylim(3, 1.1e5)
    ax.set_xlabel('mission time [s]')
    ax.set_ylabel('attitude error [arcsec]  (log)')
    ax.set_title('Where the error is: quiet tracking is at the frame noise, '
                 'the RMS is set by four fast slews', fontsize=11)
    ax.grid(alpha=0.25, which='both')
    ax.legend(loc='upper left', fontsize=8.5, ncol=3, frameon=True)

    # ---- 2. budget by rate band -----------------------------------------
    ax2 = fig.add_subplot(gs[1, 0])
    bands = [('quiet\n|w| < %.2f' % w_lo, ok & (wn < w_lo)),
             ('mid\n%.2f..%.2f' % (w_lo, w_hi), ok & (wn >= w_lo) & (wn < w_hi)),
             ('slew\n|w| > %.2f' % w_hi, ok & (wn >= w_hi))]
    tot = np.sum(est[ok] ** 2)
    shares, rmss, labels = [], [], []
    for lbl, m in bands:
        labels.append(lbl)
        shares.append(100.0 * np.sum(est[m] ** 2) / tot)
        rmss.append(np.sqrt(np.mean(est[m] ** 2)) if m.sum() else np.nan)
    bars = ax2.bar(labels, shares, color=['#4a7a5a', '#c9a227', '#c2302b'])
    for b, sh, rm, (lbl, m) in zip(bars, shares, rmss, bands):
        ax2.annotate('%.1f %%\nof the variance\n(%.0f %% of samples)\nrms %.0f arcsec'
                     % (sh, 100.0 * m.mean(), rm),
                     (b.get_x() + b.get_width() / 2, sh), xytext=(0, 6),
                     textcoords='offset points', ha='center', fontsize=8.5)
    ax2.set_ylim(0, max(shares) * 1.45)
    ax2.set_ylabel('share of the squared error [%]')
    ax2.set_title('Error budget by rate band', fontsize=10.5)
    ax2.grid(axis='y', alpha=0.25)

    # ---- 3. ladder to the floor -----------------------------------------
    ax3 = fig.add_subplot(gs[1, 1])
    quiet = est[ok & (wn < w_lo)]
    q_gyro = J['params'].get('m0_q_gyro', 1.6e-9)
    frame_rms = np.sqrt(np.mean(st[mst] ** 2)) / AS
    floor = (q_gyro * frame_rms ** 2) ** 0.25 * AS
    items = [('datasheet 1-sigma\n(0.567 arcsec)', 0.567, '#8aa9c0'),
             ('sensor model sigma\n(1e-4 rad)', 1e-4 * AS, '#8aa9c0'),
             ('frame median', np.median(st[mst]), '#4a6d8c'),
             ('frame rms', frame_rms * AS, '#4a6d8c'),
             ('(Q R)^(1/4) with the\ndelivered frame rms', floor, '#4a7a5a'),
             ('quiet estimate median', np.median(quiet), '#c9a227'),
             ('mission rms', overall_as, '#c2302b')]
    ys = np.arange(len(items))[::-1]
    for y, (lbl, val, col) in zip(ys, items):
        ax3.barh(y, val, color=col, height=0.62)
        ax3.annotate(('%.1f arcsec  (%.4f deg)' % (val, val / 3600.0)) if val < 3000
                     else ('%.0f arcsec  (%.3f deg)' % (val, val / 3600.0)),
                     (val, y), xytext=(4, 0), textcoords='offset points',
                     va='center', fontsize=8.5)
    ax3.set_yticks(ys)
    ax3.set_yticklabels([lbl for lbl, _, _ in items], fontsize=8.5)
    ax3.set_xscale('log')
    ax3.set_xlim(0.4, 3.0e4)
    ax3.set_xlabel('one-axis error [arcsec]  (log)')
    ax3.set_title('Ladder from the datasheet to the achieved error', fontsize=10.5)
    ax3.grid(axis='x', alpha=0.25, which='both')

    fig.suptitle('Attitude filter bank: error budget on the canonical mission '
                 '(528 km SSO, catalogue tracker, optimised mounting)', fontsize=12)
    fig.savefig(a.out, dpi=145, bbox_inches='tight')
    print('wrote %s' % a.out)
    # numbers for the report
    print('overall rms %.4f deg, quiet median %.0f arcsec, frame median %.0f arcsec'
          % (overall, np.median(quiet), np.median(st[mst])))
    for (lbl, m), sh, rm in zip(bands, shares, rmss):
        print('  %-22s %5.1f %% of variance, %5.2f %% of samples, rms %.0f arcsec'
              % (lbl.replace('\n', ' '), sh, 100.0 * m.mean(), rm))


if __name__ == '__main__':
    main()