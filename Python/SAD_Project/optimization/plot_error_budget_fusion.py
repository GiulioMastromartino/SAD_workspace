"""Error budget with and without the second (fused) star tracker.

TESTING ONLY: the second head is the ``st_secondary = 2`` experiment (fusion),
default off.  The same three views as ``plot_error_budget.py``, but paired so
the effect of the second head is visible directly:

  top    estimate error against time, one head vs two fused, with the frame
         error of the primary underneath;
  left   share of the squared error by rate band, grouped;
  right  the ladder from the datasheet to the achieved error, paired.

    python -m SAD_Project.optimization.plot_error_budget_fusion \
        --secondary-cant 100 --secondary-azim 180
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
import SAD_Project.optimization.st_mounting as SM
import sad_py

AS = 3600.0 * 180.0 / np.pi


def load(path, secondary=None, cant=100.0, azim=180.0, seed=4242, heads=1):
    J = json.load(open(path))
    names, _, _ = BP.space(4)
    th = np.array([J['params'][n] for n in names], float)
    bp = B._bp(th, 4, True)
    if secondary is not None:
        bp.st_secondary = int(secondary)
        bp.st2_mount_cant_deg = float(cant)
        bp.st2_mount_azim_deg = float(azim)
    bp.qraukf_n_st_heads = int(heads)
    bp.track_dt = 0.2
    bp.record_history = True
    r = sad_py.run_mission_batch(1, seed, bp)
    t = np.array(r['hist_t'])
    est = np.array(r['hist_est_err_deg'], float) * 3600.0
    st = np.array(r['hist_st_err_deg'], float) * 3600.0
    w = np.array(r['hist_w']).reshape(len(t), 3)
    wn = np.linalg.norm(w, axis=1) * 180.0 / np.pi
    return dict(t=t, est=est, st=st, wn=wn, res=r,
                w_lo=float(J['params'].get('w_lo', 0.5)),
                w_hi=float(J['params'].get('w_hi', 3.0)),
                frame_as=3600.0 * SM.frame_error_deg(r),
                floor_as=3600.0 * SM.floor_deg(r),
                gap=float(np.nanmean(np.asarray(r['st_max_outage_s'], float))),
                q_gyro=float(J['params'].get('m0_q_gyro', 1.6e-9)))


def stats(d):
    ok = np.isfinite(d['est'])
    tot = np.sum(d['est'][ok] ** 2)
    bands = [('quiet\n|w| < %.2f' % d['w_lo'], ok & (d['wn'] < d['w_lo'])),
             ('mid\n%.2f..%.2f' % (d['w_lo'], d['w_hi']),
              ok & (d['wn'] >= d['w_lo']) & (d['wn'] < d['w_hi'])),
             ('slew\n|w| > %.2f' % d['w_hi'], ok & (d['wn'] >= d['w_hi']))]
    shares = [100.0 * np.sum(d['est'][m] ** 2) / tot for _, m in bands]
    rmss = [np.sqrt(np.mean(d['est'][m] ** 2)) for _, m in bands]
    fracs = [100.0 * np.mean(m) for _, m in bands]
    return bands, shares, rmss, fracs, np.sqrt(np.mean(d['est'][ok] ** 2))


def main():
    here = os.path.dirname(__file__)
    ap = argparse.ArgumentParser()
    ap.add_argument('--result', default=os.path.join(here, '..', 'results_opt',
                                                     'bank_result_bank4_twohead_v2.json'))
    ap.add_argument('--secondary-cant', type=float, default=100.0)
    ap.add_argument('--secondary-azim', type=float, default=180.0)
    ap.add_argument('--seed', type=int, default=4242)
    ap.add_argument('--out', default=os.path.join(here, '..', 'results_opt',
                                                  'fig_error_budget_fusion.png'))
    a = ap.parse_args()

    one = load(a.result, None, seed=a.seed, heads=1)
    two = load(a.result, 2, a.secondary_cant, a.secondary_azim, seed=a.seed, heads=2)
    s1 = stats(one)
    s2 = stats(two)

    fig = plt.figure(figsize=(13.6, 9.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.35, 1.0], hspace=0.34, wspace=0.38)

    # ---- 1. time line ----------------------------------------------------
    ax = fig.add_subplot(gs[0, :])
    ax.plot(one['t'], np.where(np.isfinite(one['st']), one['st'], np.nan), '.', ms=1.6,
            color='#9fb0c0', alpha=0.5, label='primary frame error')
    ax.plot(one['t'], np.where(np.isfinite(one['est']), one['est'], np.nan), lw=1.0,
            color='#c2302b', alpha=0.85, label='estimate, one head')
    ax.plot(two['t'], np.where(np.isfinite(two['est']), two['est'], np.nan), lw=1.0,
            color='#1e7f4f', label='estimate, two heads fused')
    fast = one['wn'] > one['w_hi']
    edges = np.flatnonzero(np.diff(np.r_[0, fast.view(np.int8), 0]))
    for i in range(0, len(edges), 2):
        if i + 1 < len(edges):
            ax.axvspan(one['t'][min(edges[i], len(one['t']) - 1)],
                       one['t'][min(edges[i + 1], len(one['t']) - 1)],
                       color='#e8b04b', alpha=0.25, lw=0)
    for d, lbl, col in ((one, 'one head', '#c2302b'), (two, 'two fused', '#1e7f4f')):
        okd = np.isfinite(d['est'])
        ax.axhline(np.median(d['est'][okd]), ls='--', lw=0.9, color=col)
        ax.annotate('%s median %.0f arcsec' % (lbl, np.median(d['est'][okd])),
                    (d['t'][-1], np.median(d['est'][okd])), xytext=(-4, 3),
                    textcoords='offset points', ha='right', va='bottom',
                    fontsize=8.5, color=col)
    ax.set_yscale('log')
    ax.set_xlim(one['t'][0], one['t'][-1])
    ax.set_ylim(3, 1.1e5)
    ax.set_xlabel('mission time [s]')
    ax.set_ylabel('attitude error [arcsec]  (log)')
    ax.set_title('Error budget with the second head fused (gap %.0f s vs %.0f s)'
                 % (two['gap'], one['gap']), fontsize=11)
    ax.grid(alpha=0.25, which='both')
    ax.legend(loc='upper left', fontsize=8.5, ncol=3)

    # ---- 2. budget by band ----------------------------------------------
    ax2 = fig.add_subplot(gs[1, 0])
    x = np.arange(3)
    bw = 0.38
    for off, s, lbl, col in ((-bw / 2, s1, 'one head', '#c2302b'),
                             (bw / 2, s2, 'two fused', '#1e7f4f')):
        bars = ax2.bar(x + off, s[1], bw, color=col, label=lbl)
        for b, sh, rm, fr in zip(bars, s[1], s[2], s[3]):
            txt = ('%.0f%%\n%.0f"' % (sh, rm)) if np.isfinite(rm) else 'no samples'
            ax2.annotate(txt,
                         (b.get_x() + b.get_width() / 2, sh), xytext=(0, 4),
                         textcoords='offset points', ha='center', fontsize=7.5)
    ax2.set_xticks(x)
    ax2.set_xticklabels([lbl for lbl, _ in s1[0]])
    ax2.set_ylim(0, max(max(s1[1]), max(s2[1])) * 1.5)
    ax2.set_ylabel('share of the squared error [%]')
    ax2.set_title('Error budget by rate band', fontsize=10.5)
    ax2.legend(fontsize=8.5)
    ax2.grid(axis='y', alpha=0.25)

    # ---- 3. ladder, paired ----------------------------------------------
    ax3 = fig.add_subplot(gs[1, 1])
    quiet1 = one['est'][np.isfinite(one['est']) & (one['wn'] < one['w_lo'])]
    quiet2 = two['est'][np.isfinite(two['est']) & (two['wn'] < two['w_lo'])]
    q_g = one['q_gyro']

    def floor_as(frame_arcsec, factor):
        r = (frame_arcsec / AS) ** 2 * factor
        return float((q_g * r) ** 0.25 * AS)

    items = [
        ('datasheet 1-sigma', 0.567, 0.567),
        ('sensor sigma (1e-4 rad)', 1e-4 * AS, 1e-4 * AS),
        ('frame median', np.median(one['st'][np.isfinite(one['st'])]),
         np.median(two['st'][np.isfinite(two['st'])])),
        ('frame rms', one['frame_as'], two['frame_as']),
        ('(Q R)^1/4  (R/2 fused)', floor_as(one['frame_as'], 1.0),
         floor_as(two['frame_as'], 0.5)),
        ('quiet estimate median', np.median(quiet1), np.median(quiet2)),
        ('mission rms', s1[4], s2[4]),
    ]
    ys = np.arange(len(items))[::-1]
    for y, (lbl, v1, v2) in zip(ys, items):
        ax3.barh(y + 0.19, v1, height=0.36, color='#c2302b')
        ax3.barh(y - 0.19, v2, height=0.36, color='#1e7f4f')
        ax3.annotate('%.1f' % v1, (v1, y + 0.19), xytext=(3, 0),
                     textcoords='offset points', va='center', fontsize=8)
        ax3.annotate('%.1f' % v2, (v2, y - 0.19), xytext=(3, 0),
                     textcoords='offset points', va='center', fontsize=8)
    ax3.set_yticks(ys)
    ax3.set_yticklabels([lbl for lbl, _, _ in items], fontsize=8.5)
    ax3.set_xscale('log')
    ax3.set_xlim(0.4, 6e4)
    ax3.set_xlabel('one-axis error [arcsec]  (log)')
    ax3.set_title('Ladder: one head (red) vs two fused (green)', fontsize=10.5)
    ax3.grid(axis='x', alpha=0.25, which='both')

    fig.suptitle('TESTING ONLY - second star tracker fused (12-state, cant %.0f, azim %.0f): '
                 'error budget' % (a.secondary_cant, a.secondary_azim), fontsize=12)
    fig.savefig(a.out, dpi=145, bbox_inches='tight')
    print('wrote %s' % a.out)
    print('one head : mission rms %.4f deg, quiet median %.0f", frame %.0f", gap %.0f s'
          % (s1[4] / 3600.0, np.median(quiet1), one['frame_as'], one['gap']))
    print('two fused: mission rms %.4f deg, quiet median %.0f", frame %.0f", gap %.0f s'
          % (s2[4] / 3600.0, np.median(quiet2), two['frame_as'], two['gap']))


if __name__ == '__main__':
    main()