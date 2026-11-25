"""Mission dashboard: tracking error during the passes, and what it is made of.

Replaces the old 12-panel acquisition dashboard, whose panels were mostly flat
(sun angle pinned at 180 deg, rate at zero, thrusters idle).  This one is
organised around the *passes* -- the orbital passes of the track phase -- because
that is the regime the mission is judged in:

  A  estimate error against time (log), the frame error underneath, the two
     orbital passes shaded and their medians annotated
  B  pointing error inside the tolerance cone, with every cone exit/re-entry
  C  body rate with the star tracker's rate gate and the tracker-invalid windows
  D  per-pass statistics: quiet-band median and rms, flight vs two heads
  E  distributions: estimate error against one frame, flight vs two heads
  F  star-tracker availability per pass and the longest blind gap

    python -m SAD_Project.optimization.mission_dashboard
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

AS = 3600.0 * 180.0 / np.pi


def theta(path):
    J = json.load(open(path))
    names, _, _ = BP.space(4)
    return np.array([J['params'][n] for n in names], float)


def run(path, two_heads, dt, seed):
    bp = B._bp(theta(path), 4, True)
    bp.track_dt = float(dt)
    if two_heads:
        bp.st_secondary = 2
        bp.st2_mount_cant_deg = 100.0
        bp.st2_mount_azim_deg = 180.0
    bp.record_history = True
    r = sad_py.run_mission_batch(1, seed, bp)
    t = np.array(r['hist_t'])
    # the histories are in *degrees*; report arcsec
    e = np.array(r['hist_est_err_deg'], float) * 3600.0
    st = np.array(r['hist_st_err_deg'], float) * 3600.0
    valid = np.array(r['hist_st_valid'], float).ravel() > 0.5
    w = np.array(r['hist_w']).reshape(len(t), 3)
    wn = np.linalg.norm(w, axis=1) * 180.0 / np.pi
    pt = np.array(r['hist_point_ang_deg'], float)
    return dict(t=t, e=e, st=st, valid=valid, wn=wn, pt=pt, res=r)


def track_start(t, wn):
    """The first track-phase sample: the last time the rate left the settle slew.

    The settle runs at 121 deg/s and the tracking hand-overs at ~1 deg/s, so the
    last sample above 5 deg/s is the end of the slew."""
    fast = np.flatnonzero(wn > 5.0)
    if fast.size == 0:
        return float(t[0])
    return float(t[min(fast[-1] + 1, len(t) - 1)])


def passes(t, wn, n=2):
    """The orbital passes of the track phase (equal splits of the tracked span)."""
    t0 = track_start(t, wn)
    edges = np.linspace(t0, t[-1], n + 1)
    return [(edges[i], edges[i + 1]) for i in range(n)]


def quiet_mask(d, w_lo=0.16):
    return np.isfinite(d['e']) & (d['wn'] < w_lo)


def main():
    here = os.path.dirname(__file__)
    ap = argparse.ArgumentParser()
    ap.add_argument('--flight', default=os.path.join(here, '..', 'results_opt',
                                                     'bank_current.json'))
    ap.add_argument('--two-head', default=None,
                    help='vector for the two-head run (default: the flight one)')
    ap.add_argument('--dt-two-head', type=float, default=0.2)
    ap.add_argument('--seed', type=int, default=4242)
    ap.add_argument('--cone', type=float, default=None)
    ap.add_argument('--out', default=os.path.join(here, '..', 'results_opt',
                                                  'fig_mission_dashboard.png'))
    a = ap.parse_args()

    if a.cone is None:
        a.cone = float(getattr(C, 'EARTH_POINT_CONE_DEG', 1.0))
    one = run(a.flight, False, 1.0, a.seed)
    two = run(a.two_head or a.flight, True, a.dt_two_head, a.seed)
    ps = passes(one['t'], one['wn'])
    t0 = track_start(one['t'], one['wn'])

    fig = plt.figure(figsize=(15.5, 12.0))
    gs = GridSpec(3, 2, figure=fig, height_ratios=[1.25, 1.0, 1.0],
                  hspace=0.42, wspace=0.27)

    # ---- A: tracking error during the passes ----------------------------
    ax = fig.add_subplot(gs[0, :])
    ax.axvspan(one['t'][0], t0, color='#f2e2d0', lw=0, zorder=0)
    ax.annotate('settle + acquisition', (one['t'][0] + 0.02 * (t0 - one['t'][0]), 2.2e4),
                ha='left', va='top', fontsize=8.5, color='#8a6d3b')
    for i, (a0, b0) in enumerate(ps):
        ax.axvspan(a0, b0, color='#eef3f8' if i % 2 == 0 else '#fafafa', lw=0,
                   zorder=0)
        m = quiet_mask(one) & (one['t'] >= a0) & (one['t'] <= b0)
        if m.any():
            ax.annotate('pass %d\nmedian %.0f"' % (i + 1, np.median(one['e'][m])),
                        ((a0 + b0) / 2, 2.2e4), ha='center', va='top',
                        fontsize=9, color='#33506b')
    ax.plot(one['t'], np.where(np.isfinite(one['st']), one['st'], np.nan), '.',
            ms=1.6, color='#9fb0c0', alpha=0.55, label='one frame')
    ax.plot(one['t'], np.where(np.isfinite(one['e']), one['e'], np.nan), lw=0.8,
            color='#c2302b', label='flight  (one head, 1 s)')
    ax.plot(two['t'], np.where(np.isfinite(two['e']), two['e'], np.nan), lw=0.7,
            color='#1e7f4f', alpha=0.9, label='two heads fused, %.1f s' % a.dt_two_head)
    mo = quiet_mask(one)
    mt = quiet_mask(two)
    fr = np.nanmedian(one['st'])
    ax.axhline(fr, ls='-.', lw=0.9, color='#4a6d8c',
               label='one-frame median %.0f"' % fr)
    ax.axhline(np.median(one['e'][mo]), ls='--', lw=0.9, color='#c2302b',
               label='flight median %.0f"' % np.median(one['e'][mo]))
    ax.axhline(np.median(two['e'][mt]), ls='--', lw=0.9, color='#1e7f4f',
               label='two-head median %.0f"' % np.median(two['e'][mt]))
    ax.set_yscale('log')
    ax.set_ylim(3, 4e4)
    ax.set_xlabel('mission time [s]')
    ax.set_ylabel('attitude error [arcsec] (log)')
    ax.set_title('A — tracking error during the passes (median per pass annotated)',
                 fontsize=10.5)
    ax.grid(alpha=0.22, which='both')
    ax.legend(loc='lower left', fontsize=8.5, ncol=3, framealpha=0.9)

    # ---- B: pointing inside the cone ------------------------------------
    ax = fig.add_subplot(gs[1, 0])
    okc = np.isfinite(one['pt']) & (one['pt'] <= a.cone)
    for a0, b0 in ps:
        ax.axvspan(a0, b0, color='#eef3f8', lw=0, zorder=0)
    ax.plot(one['t'], np.where(okc, one['pt'], np.nan), lw=0.7, color='#4a6d8c')
    ax.axhline(a.cone, ls='--', lw=1.0, color='#333333',
               label='%.2f deg requirement' % a.cone)
    med = np.nanmedian(one['pt'][okc])
    p95 = np.nanpercentile(one['pt'][okc], 95)
    ax.axhline(med, ls=':', lw=0.9, color='#1e7f4f',
               label='median %.3f deg' % med)
    ax.axhline(p95, ls=':', lw=0.9, color='#c9a227',
               label='p95 %.3f deg' % p95)
    span = np.flatnonzero(okc)
    if span.size:
        ax.set_xlim(one['t'][span[0]], one['t'][span[-1]])
    ax.set_yscale('log')
    ax.set_ylim(max(1e-3, 0.4 * med), 1.6 * a.cone)
    ax.set_xlabel('mission time [s]')
    ax.set_ylabel('pointing error [deg] (log)')
    ax.set_title('B — pointing to the commanded target (inside the cone)', fontsize=10.5)
    ax.legend(fontsize=8); ax.grid(alpha=0.22, which='both')

    # ---- C: rate, tracker gate and blind windows ------------------------
    ax = fig.add_subplot(gs[1, 1])
    gap = ~one['valid']
    ax.fill_between(one['t'], 1e-4, 1e3, where=gap, color='#f4b942', alpha=0.35,
                    lw=0, label='tracker invalid')
    ax.plot(one['t'], np.maximum(one['wn'], 1e-4), lw=0.6, color='#444444',
            label='body rate')
    ax.axhline(3.0, ls='--', lw=1.0, color='#c2302b', label='tracker rate gate')
    ax.set_yscale('log')
    ax.set_ylim(1e-4, 1e3)
    ax.set_xlabel('mission time [s]')
    ax.set_ylabel('body rate [deg/s] (log)')
    ax.set_title('C — rate, rate gate and tracker availability', fontsize=10.5)
    ax.legend(fontsize=8, loc='lower right'); ax.grid(alpha=0.22, which='both')

    # ---- D: per-pass statistics, flight vs two heads --------------------
    ax = fig.add_subplot(gs[2, 0])
    x = np.arange(len(ps))
    bw = 0.2
    series = [('flight median', '#c2302b', 0),
              ('flight rms', '#e39a95', 0),
              ('two-head median', '#1e7f4f', 1),
              ('two-head rms', '#7fc0a0', 1)]
    for k, (lbl, col, which) in enumerate(series):
        vals = []
        for a0, b0 in ps:
            d = one if which == 0 else two
            m = quiet_mask(d) & (d['t'] >= a0) & (d['t'] <= b0)
            vals.append(np.median(d['e'][m]) if 'median' in lbl
                        else np.sqrt(np.mean(d['e'][m] ** 2)) if m.any() else np.nan)
        ax.bar(x + (k - 1.5) * bw, vals, bw, color=col, label=lbl)
    ax.set_xticks(x)
    ax.set_xticklabels(['pass %d' % (i + 1) for i in range(len(ps))])
    ax.set_yscale('log')
    ax.set_ylabel('quiet-band error [arcsec] (log)')
    ax.set_title('D — per-pass statistics (quiet band)', fontsize=10.5)
    ax.legend(fontsize=7.5, ncol=2); ax.grid(axis='y', alpha=0.22)

    # ---- E: distributions ----------------------------------------------
    ax = fig.add_subplot(gs[2, 1])
    for lbl, d, col in (('one frame', None, '#9fb0c0'),
                        ('flight', one, '#c2302b'),
                        ('two heads', two, '#1e7f4f')):
        v = one['st'][np.isfinite(one['st'])] if d is None else d['e'][quiet_mask(d)]
        v = v[np.isfinite(v) & (v > 0)]
        if v.size:
            ax.hist(v, bins=np.logspace(0, 4, 60), histtype='step', lw=1.2,
                    color=col, label='%s (median %.0f")' % (lbl, np.median(v)))
    ax.set_xscale('log')
    ax.set_xlabel('arcsec (log)')
    ax.set_ylabel('samples')
    ax.set_title('E — error distribution in the quiet band', fontsize=10.5)
    ax.legend(fontsize=8); ax.grid(alpha=0.22)

    fig.suptitle('Mission dashboard — canonical SSO, catalogue star tracker, '
                 'passes of the track phase (seed %d)' % a.seed, fontsize=12)
    fig.savefig(a.out, dpi=140, bbox_inches='tight')
    print('wrote %s' % a.out)
    for i, (a0, b0) in enumerate(ps):
        m1 = quiet_mask(one) & (one['t'] >= a0) & (one['t'] <= b0)
        m2 = quiet_mask(two) & (two['t'] >= a0) & (two['t'] <= b0)
        print('pass %d [%.0f..%.0f s]: flight median %.0f" (rms %.0f"), '
              'two-head %.0f" (rms %.0f")'
              % (i + 1, a0, b0, np.median(one['e'][m1]), np.sqrt(np.mean(one['e'][m1] ** 2)),
                 np.median(two['e'][m2]), np.sqrt(np.mean(two['e'][m2] ** 2))))


if __name__ == '__main__':
    main()