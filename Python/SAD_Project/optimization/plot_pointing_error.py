"""Pointing (tracking-to-target) error, one head vs two fused heads.

The production loop controls on the truth (``ctrl_use_est = false``), so the
pointing error is identical between sensor configurations: the estimator is a
telemetry observer there.  To see what the second head is worth *in pointing*,
the same two configurations are re-run with ``ctrl_use_est = true`` (closed loop
on the estimate), which is the mode where attitude knowledge becomes pointing
performance.

Two panels: pointing error to the commanded target against time, with the
requirement line and the statistics (RMS, median, p95, worst, share of samples
outside the tolerance).

    python -m SAD_Project.optimization.plot_pointing_error

TESTING ONLY for the second head (``st_secondary = 2``), default off.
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


def run(path, secondary, cant, azim, ctrl_est, seed, heads=1):
    J = json.load(open(path))
    names, _, _ = BP.space(4)
    th = np.array([J['params'][n] for n in names], float)
    bp = B._bp(th, 4, True)
    bp.ctrl_use_est = bool(ctrl_est)
    if secondary:
        bp.st_secondary = 2
        bp.st2_mount_cant_deg = float(cant)
        bp.st2_mount_azim_deg = float(azim)
    bp.qraukf_n_st_heads = int(heads)
    bp.track_dt = 0.2
    bp.record_history = True
    r = sad_py.run_mission_batch(1, seed, bp)
    t = np.array(r['hist_t'])
    pe = np.array(r['hist_point_raw_ang_deg'], float)
    return t, pe, r


def stats(pe, t=None, t_min=600.0, cone=None):
    ok = np.isfinite(pe)
    if t is not None:
        ok = ok & (t >= t_min)
    if cone is not None:
        ok = ok & (pe <= cone)
    if not ok.any():
        return dict(rms=np.nan, med=np.nan, p95=np.nan, mx=np.nan, over=np.nan)
    v = pe[ok]
    return dict(rms=float(np.sqrt(np.mean(v ** 2))), med=float(np.median(v)),
                p95=float(np.percentile(v, 95)), mx=float(np.max(v)),
                over=float(100.0 * np.mean(v > 1.0)))


def main():
    here = os.path.dirname(__file__)
    ap = argparse.ArgumentParser()
    ap.add_argument('--result', default=os.path.join(here, '..', 'results_opt',
                                                     'bank_result_bank4_twohead_v2.json'))
    ap.add_argument('--secondary-cant', type=float, default=100.0)
    ap.add_argument('--secondary-azim', type=float, default=180.0)
    ap.add_argument('--seed', type=int, default=4242)
    ap.add_argument('--cone', type=float, default=None,
                    help='visibility/tracking cone [deg]; default EARTH_POINT_CONE_DEG')
    ap.add_argument('--out', default=os.path.join(here, '..', 'results_opt',
                                                  'fig_pointing_error.png'))
    a = ap.parse_args()

    if a.cone is None:
        from SAD_Project.core import config as C
        a.cone = float(getattr(C, 'EARTH_POINT_CONE_DEG', 1.0))
    cases = []
    for ctrl_est, title in ((False, 'control on the truth (production)'),
                            (True, 'control on the estimate (closed loop)')):
        one = run(a.result, False, 0, 0, ctrl_est, a.seed, heads=1)
        two = run(a.result, True, a.secondary_cant, a.secondary_azim, ctrl_est, a.seed, heads=2)
        cases.append((title, ctrl_est, one, two))
        for lbl, (t, pe, _) in (('one head', one), ('two fused', two)):
            s_all = stats(pe)
            s = stats(pe, t, cone=a.cone)
            print('%-34s %-10s (inside %.2f deg cone, t>600 s) rms %.4f  median %.4f  p95 %.4f  '
                  'worst %.3f   [whole run rms %.3f, worst %.1f]'
                  % (title, lbl, a.cone, s['rms'], s['med'], s['p95'], s['mx'],
                     s_all['rms'], s_all['mx']))

    fig, axs = plt.subplots(3, 1, figsize=(13.6, 11.0), sharex=True,
                            gridspec_kw=dict(height_ratios=[1.0, 1.0, 0.55]),
                            constrained_layout=True)
    for ax, (title, ctrl_est, one, two) in zip(axs[:2], cases):
        t1, p1, _ = one
        t2, p2, _ = two
        def inside(t, pe):
            ok = np.isfinite(pe) & (pe <= a.cone) & (t >= 600.0)
            return t[ok]

        span = np.r_[inside(t1, p1), inside(t2, p2)]
        x0, x1 = float(np.min(span)), float(np.max(span))
        ax.axvspan(t1[0], x0, color='#dddddd', alpha=0.6, lw=0)
        # Every sample is plotted.  Earlier versions blanked the trace outside
        # the cone, which hid the pass hand-over exactly where it happens; the
        # axis is limited to the requirement instead, so excursions are clipped
        # visually but not removed.
        m1 = np.isfinite(p1)
        m2 = np.isfinite(p2)
        ax.plot(t1, np.where(m1, p1, np.nan), lw=0.8, color='#c2302b',
                label='one head  (in-cone rms %.3f deg, all samples %.3f deg)'
                      % (stats(p1, t1, cone=a.cone)['rms'], stats(p1)['rms']))
        ax.plot(t2, np.where(m2, p2, np.nan), lw=0.8, color='#1e7f4f', alpha=0.85,
                label='two fused  (in-cone rms %.3f deg, all samples %.3f deg)'
                      % (stats(p2, t2, cone=a.cone)['rms'], stats(p2)['rms']))
        ax.set_xlim(x0, x1)
        # vertical markers: start/end of every in-cone stretch (the tracking
        # window boundaries), taken from the union of both configurations so the
        # two panels agree.
        # solid markers: the start and end of the tracked window (the plotted
        # span); dotted markers: every interior exit / re-entry of the cone.
        ax.axvline(x0, color='#333333', ls='-', lw=1.5, alpha=0.9,
                   label='tracking cone start / end')
        ax.axvline(x1, color='#333333', ls='-', lw=1.5, alpha=0.9)
        ax.annotate('cone start', (x0, a.cone), xytext=(4, -10),
                    textcoords='offset points', ha='left', va='top',
                    fontsize=8, color='#333333')
        ax.annotate('cone end', (x1, a.cone), xytext=(-4, -10),
                    textcoords='offset points', ha='right', va='top',
                    fontsize=8, color='#333333')
        inside_any = (np.isfinite(p1) & (p1 <= a.cone) & (t1 >= x0)) | \
                     (np.isfinite(p2) & (p2 <= a.cone) & (t2 >= x0))
        edges = np.flatnonzero(np.diff(np.r_[0, inside_any.astype(np.int8), 0]))
        for e in edges:
            tt = float(t1[min(e, len(t1) - 1)])
            if x0 + 5.0 < tt < x1 - 5.0:
                ax.axvline(tt, color='#777777', ls=':', lw=1.0, alpha=0.85)
        ax.axhline(a.cone, ls='--', lw=1.0, color='#333333',
                   label='%.2f deg requirement (axis limited, samples clipped)'
                         % a.cone)
        ax.set_yscale('log')
        ax.set_ylim(5e-3, 1.4 * a.cone)
        ax.set_ylabel('pointing error to target [deg]')
        ax.set_title('%s — pointing error to the command, every sample (t > 600 s), '
                     'log scale clipped at the %.2f deg requirement'
                     % (title, a.cone), fontsize=10.5)
        ax.grid(alpha=0.25, which='both')
        ax.legend(loc='lower right', fontsize=8.5, ncol=2)
    # ---- third panel: where is the fused curve actually higher? -----------
    ax = axs[2]
    title, ctrl_est, one, two = cases[1]
    t1, p1, _ = one
    t2, p2, _ = two
    bin_s = 200.0
    edges = np.arange(max(t1[0], t2[0]), min(t1[-1], t2[-1]) + bin_s, bin_s)
    dm, dmed = [], []
    for lo in edges[:-1]:
        hi = lo + bin_s
        m1 = np.isfinite(p1) & (p1 <= a.cone) & (t1 >= lo) & (t1 < hi)
        m2 = np.isfinite(p2) & (p2 <= a.cone) & (t2 >= lo) & (t2 < hi)
        if m1.sum() > 5 and m2.sum() > 5:
            dm.append(0.5 * (hi + lo))
            dmed.append(np.median(p2[m2]) - np.median(p1[m1]))
    dm, dmed = np.array(dm), np.array(dmed)
    ax.bar(dm, dmed, width=bin_s * 0.9,
           color=np.where(dmed > 0, '#1e7f4f', '#c2302b'))
    ax.axhline(0.0, color='#333333', lw=1.0)
    ax.set_xlim(x0, x1)   # the bars above re-autoscaled the shared axis
    ax.set_ylabel('median(fused) - median(one)\n[deg]  green = fused worse', fontsize=8.5)
    ax.set_title('Closed loop: where the fused curve is above the single-head one '
                 '(%.0f s bins, positive = fused worse)' % bin_s, fontsize=10.5)
    ax.grid(axis='y', alpha=0.25)
    frac_worse = 100.0 * np.mean(dmed > 0)
    print('bins where fused median is the higher one: %.0f %% of %d bins, '
          'median difference %+0.4f deg' % (frac_worse, len(dmed), float(np.median(dmed))))
    ax.set_xlabel('mission time [s]')
    fig.suptitle('Tracking error to the commanded target, one head vs two fused heads '
                 '(same seed, same mission)', fontsize=12)
    fig.savefig(a.out, dpi=145, bbox_inches='tight')
    print('wrote %s' % a.out)


if __name__ == '__main__':
    main()