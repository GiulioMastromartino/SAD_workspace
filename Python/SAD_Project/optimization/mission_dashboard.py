"""Mission dashboard, Monte-Carlo percentile bands, organised around the passes.

As the old acquisition dashboard: the median as a line and the 68.3 / 95.5 /
99.7 percentile bands as shaded gradients across the runs, so a panel shows not
one trajectory but the spread of the campaign.  Unlike the old one, every panel
carries information and the axis that matters is the *pass*:

  A  estimate error against time (log) with the quantile bands, the one-frame
     error underneath, the two orbital passes shaded and the per-pass medians
  B  pointing error inside the tolerance cone, same bands
  C  body rate with the star-tracker rate gate
  D  per-pass quiet-band statistics across runs (median with the 68 % band)
  E  distribution of the per-run quiet median, one frame vs the filters

    python -m SAD_Project.optimization.mission_dashboard --runs 100
"""
import argparse
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'python'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'Python'))

import SAD_Project.optimization.bank_optimizer as B
import SAD_Project.optimization.bank_params as BP
import SAD_Project.core.config as C
import sad_py

BANDS = [(68.3, 0.42), (95.5, 0.28), (99.7, 0.16)]
Q_REF = 0.16          # quiet band, deg/s


def theta(path):
    J = json.load(open(path))
    names, _, _ = BP.space(4)
    return np.array([J['params'][n] for n in names], float)


def one_run(th, two_heads, dt, seed):
    bp = B._bp(th, 4, True)
    bp.track_dt = float(dt)
    if two_heads:
        bp.st_secondary = 2
        bp.st2_mount_cant_deg = 100.0
        bp.st2_mount_azim_deg = 180.0
    bp.record_history = True
    r = sad_py.run_mission_batch(1, seed, bp)
    t = np.array(r['hist_t'])
    e = np.array(r['hist_est_err_deg'], float) * 3600.0      # deg -> arcsec
    st = np.array(r['hist_st_err_deg'], float) * 3600.0
    w = np.array(r['hist_w']).reshape(len(t), 3)
    wn = np.linalg.norm(w, axis=1) * 180.0 / np.pi
    pt = np.array(r['hist_point_ang_deg'], float)
    return t, e, st, wn, pt


def track_start(t, wn):
    """First track-phase sample: where the settle slew has ended.

    The settle runs at tens of deg/s; the first sample below 5 deg/s (after the
    first 2 s of detumble) is the hand-over to tracking.  Using the *last* fast
    sample would now catch the guidance hand-over inside the passes, which also
    exceeds 5 deg/s -- that is why this looks forward, not backward.
    """
    slow = np.flatnonzero((wn < 5.0) & (t > 2.0))
    return float(t[slow[0]]) if slow.size else float(t[0])


def percentile_bands(stack, axis=0):
    q = [0.5]
    for b, _ in BANDS:
        lo, hi = 50 - b / 2, 50 + b / 2
        q += [lo / 100.0, hi / 100.0]
    return np.nanpercentile(stack, [x * 100.0 for x in q], axis=axis)


def draw_bands(ax, x, stack, color, label):
    qs = percentile_bands(stack)
    med = qs[0]
    ax.plot(x, med, lw=0.9, color=color, label=label)
    for i, (b, alpha) in enumerate(BANDS):
        lo, hi = qs[1 + 2 * i], qs[2 + 2 * i]
        ax.fill_between(x, lo, hi, color=color, alpha=alpha, lw=0)
    return med, qs


def main():
    here = os.path.dirname(__file__)
    ap = argparse.ArgumentParser()
    ap.add_argument('--flight', default=os.path.join(here, '..', 'results_opt',
                                                     'bank_current.json'))
    ap.add_argument('--two-head', default=os.path.join(here, '..', 'results_opt',
                                                       'bank_two_head.json'))
    ap.add_argument('--dt-two-head', type=float, default=0.2)
    ap.add_argument('--runs', type=int, default=100)
    ap.add_argument('--seed', type=int, default=600000)
    ap.add_argument('--cone', type=float, default=None)
    ap.add_argument('--out', default=os.path.join(here, '..', 'results_opt',
                                                  'fig_mission_dashboard.png'))
    a = ap.parse_args()
    if a.cone is None:
        a.cone = float(getattr(C, 'EARTH_POINT_CONE_DEG', 1.0))

    th1 = theta(a.flight)
    th2 = theta(a.two_head) if a.two_head and os.path.exists(a.two_head) else th1
    seeds = [a.seed + i for i in range(a.runs)]

    E1, S1, W1, P1, E2, S2, W2, P2, perpass = [], [], [], [], [], [], [], [], []
    t_ref = None
    for i, sd in enumerate(seeds):
        t, e, st, wn, pt = one_run(th1, False, 1.0, sd)
        if t_ref is None:
            t_ref = t
        E1.append(e); S1.append(st); W1.append(wn); P1.append(pt)
        t2, e2, st2, wn2, pt2 = one_run(th2, True, a.dt_two_head, sd)
        E2.append(e2); S2.append(st2); W2.append(wn2); P2.append(pt2)
        if (i + 1) % 25 == 0:
            print('  %d/%d runs' % (i + 1, len(seeds)), flush=True)

    E1, S1, W1, P1 = map(np.vstack, (E1, S1, W1, P1))
    E2, S2, W2, P2 = map(np.vstack, (E2, S2, W2, P2))
    t = t_ref
    t0 = track_start(t, np.nanmedian(W1, axis=0))
    edges = np.linspace(t0, t[-1], 3)
    ps = [(edges[k], edges[k + 1]) for k in range(2)]

    def quiet(stack, wn):
        return np.isfinite(stack) & (wn < Q_REF)

    fig = plt.figure(figsize=(15.5, 12.4))
    gs = GridSpec(3, 2, figure=fig, height_ratios=[1.3, 1.0, 1.0],
                  hspace=0.42, wspace=0.26)

    # ---- A ---------------------------------------------------------------
    ax = fig.add_subplot(gs[0, :])
    ax.axvspan(t[0], t0, color='#f2e2d0', lw=0, zorder=0)
    ax.annotate('settle + acquisition', (t[0] + 0.02 * (t0 - t[0]), 3.2e4),
                ha='left', va='top', fontsize=8.5, color='#8a6d3b')
    for k, (a0, b0) in enumerate(ps):
        ax.axvspan(a0, b0, color='#eef3f8' if k % 2 == 0 else '#fafafa', lw=0, zorder=0)
        m1 = quiet(E1, W1) & (t >= a0) & (t <= b0)
        med = np.nanmedian(E1[m1])
        ax.annotate('pass %d\nmedian %.0f"' % (k + 1, med),
                    ((a0 + b0) / 2, 3.2e4), ha='center', va='top', fontsize=9,
                    color='#33506b')
    sf = np.nanpercentile(S1, 50, axis=0)
    ax.plot(t, sf, '.', ms=1.4, color='#9fb0c0', alpha=0.45, label='one frame (median)')
    draw_bands(ax, t, E1, '#c2302b', 'flight — one head, 1 s')
    if E2.shape == E1.shape:
        draw_bands(ax, t, E2, '#1e7f4f', 'two heads fused, %.1f s' % a.dt_two_head)
    else:
        # the finer cadence has its own time grid: map it onto the same span
        draw_bands(ax, np.linspace(t[0], t[-1], E2.shape[1]), E2, '#1e7f4f',
                   'two heads fused, %.1f s' % a.dt_two_head)
    ax.set_yscale('log'); ax.set_ylim(3, 6e4)
    ax.set_xlabel('mission time [s]')
    ax.set_ylabel('attitude error [arcsec] (log)')
    ax.set_title('A — tracking error during the passes: median and 68.3/95.5/99.7 %% bands '
                 '(%d runs)' % a.runs, fontsize=10.5)
    ax.grid(alpha=0.22, which='both')
    ax.legend(loc='lower left', fontsize=8.5, ncol=3, framealpha=0.92)

    # ---- B ---------------------------------------------------------------
    ax = fig.add_subplot(gs[1, 0])
    for a0, b0 in ps:
        ax.axvspan(a0, b0, color='#eef3f8', lw=0, zorder=0)
    P1c = np.where(P1 <= a.cone, P1, np.nan)
    med1, q1 = draw_bands(ax, t, P1c, '#4a6d8c', 'pointing, median')
    ax.axhline(a.cone, ls='--', lw=1.0, color='#333333',
               label='%.2f deg requirement' % a.cone)
    ax.set_yscale('log')
    ax.set_ylim(max(1e-3, 0.3 * np.nanmedian(med1)), 1.6 * a.cone)
    ax.set_xlabel('mission time [s]')
    ax.set_ylabel('pointing error [deg] (log)')
    ax.set_title('B — pointing inside the cone, same bands', fontsize=10.5)
    ax.legend(fontsize=8); ax.grid(alpha=0.22, which='both')

    # ---- C ---------------------------------------------------------------
    ax = fig.add_subplot(gs[1, 1])
    gap = np.nanmedian(W1, axis=0) * 0 + (np.nanmean(W1 > 0, axis=0) < 0.5)
    for a0, b0 in ps:
        ax.axvspan(a0, b0, color='#eef3f8', lw=0, zorder=0)
    # where the tracker is invalid for the majority of the runs
    inv = np.nanmean((W1 > 0) & (np.abs(W1) >= 0), axis=0) * 0  # placeholder shape
    inv_frac = np.nanmean(~np.isfinite(E1) | (E1 > 1e3), axis=0)
    ax.fill_between(t, 1e-4, 1e3, where=inv_frac > 0.5, color='#f4b942', alpha=0.35,
                    lw=0, label='tracker invalid (majority of runs)')
    draw_bands(ax, t, np.maximum(W1, 1e-4), '#444444', 'body rate')
    ax.axhline(3.0, ls='--', lw=1.0, color='#c2302b', label='tracker rate gate')
    ax.set_yscale('log'); ax.set_ylim(1e-4, 1e3)
    ax.set_xlabel('mission time [s]')
    ax.set_ylabel('body rate [deg/s] (log)')
    ax.set_title('C — body rate and the rate gate', fontsize=10.5)
    ax.legend(fontsize=8, loc='lower right'); ax.grid(alpha=0.22, which='both')

    # ---- D: per-pass statistics across runs -----------------------------
    ax = fig.add_subplot(gs[2, 0])
    x = np.arange(len(ps)); bw = 0.26
    for k, (lbl, col, E, W) in enumerate((('flight', '#c2302b', E1, W1),
                                          ('two heads', '#1e7f4f', E2, W2))):
        meds, lo, hi = [], [], []
        tt = t if E is E1 or E.shape == E1.shape else np.linspace(t[0], t[-1], E.shape[1])
        for a0, b0 in ps:
            per_run = []
            for r in range(E.shape[0]):
                m = np.isfinite(E[r]) & (W[r] < Q_REF) & (tt >= a0) & (tt <= b0)
                if m.any():
                    per_run.append(np.median(E[r][m]))
            per_run = np.array(per_run)
            meds.append(np.median(per_run))
            lo.append(np.percentile(per_run, 15.85)); hi.append(np.percentile(per_run, 84.15))
        ax.bar(x + (k - 0.5) * bw, meds, bw, color=col, label='%s: median of runs' % lbl)
        ax.errorbar(x + (k - 0.5) * bw, meds, yerr=[np.array(meds) - np.array(lo),
                                                    np.array(hi) - np.array(meds)],
                    fmt='none', ecolor='#333333', elinewidth=1.0, capsize=3)
    ax.set_xticks(x); ax.set_xticklabels(['pass %d' % (k + 1) for k in range(len(ps))])
    ax.set_yscale('log')
    ax.set_ylabel('quiet-band median [arcsec] (log)')
    ax.set_title('D — per-pass statistics across runs (bar: median, whisker: 68 %%)',
                 fontsize=10.5)
    ax.legend(fontsize=8); ax.grid(axis='y', alpha=0.22)

    # ---- E: run-to-run distribution -------------------------------------
    ax = fig.add_subplot(gs[2, 1])
    for lbl, S, Wt, col in (('one frame', S1, W1, '#9fb0c0'),
                            ('flight', E1, W1, '#c2302b'),
                            ('two heads', E2, W2, '#1e7f4f')):
        m = quiet(S, Wt)
        per_run = np.array([np.median(S[r][m[r]]) for r in range(S.shape[0])
                            if m[r].any()])
        if per_run.size:
            ax.hist(per_run, bins=22, histtype='step', lw=1.3, color=col,
                    label='%s (median %.0f", spread %.0f")'
                          % (lbl, np.median(per_run), np.std(per_run, ddof=1)))
    ax.set_xscale('log')
    ax.set_xlabel('per-run quiet median [arcsec] (log)')
    ax.set_ylabel('runs')
    ax.set_title('E — run-to-run distribution of the quiet-band median', fontsize=10.5)
    ax.legend(fontsize=8); ax.grid(alpha=0.22)

    fig.suptitle('Mission dashboard — canonical SSO, catalogue star tracker, %d runs, '
                 'percentile bands 68.3/95.5/99.7 %%' % a.runs, fontsize=12)
    fig.savefig(a.out, dpi=140, bbox_inches='tight')
    print('wrote %s' % a.out)
    for k, (a0, b0) in enumerate(ps):
        m1 = quiet(E1, W1) & (t >= a0) & (t <= b0)
        print('pass %d [%.0f..%.0f]: quiet median across runs %.0f"'
              % (k + 1, a0, b0, np.nanmedian(E1[m1])))


if __name__ == '__main__':
    main()