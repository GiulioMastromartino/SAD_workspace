"""Guidance audit: what actually happens during a pass.

The reported pointing KPI is accumulated only while the error is inside the
cone, so the pass hand-over -- the part of the pass spent slewing onto the
target -- is invisible to it.  This driver measures the honest thing:

  * the error to the *raw* target (before the guidance blend), every step;
  * per visibility window ("pass"), the time from the rise until the error
    settles, and the fraction of the window spent off target;
  * the estimator error, to see whether the hand-over also costs accuracy.

Variants:

  hold    hold nadir while occluded, no lead, blend 1 deg/s (the flight case)
  hard    same, blend disabled (an instant step)
  leadNN  hold nadir, predictive hand-over with an NN s lead
  follow  never hold nadir: the command is always the ground LOS

    python -m SAD_Project.optimization.guidance_audit --runs 5
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'python'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'Python'))

import SAD_Project.optimization.bank_optimizer as B
import SAD_Project.optimization.bank_params as BP
import sad_py

THRESH = (0.2, 0.5, 1.0)     # deg


def theta(path):
    J = json.load(open(path))
    names, _, _ = BP.space(4)
    return np.array([J['params'][n] for n in names], float)


def run(th, seed, hold=None, lead=None, blend=None, settle=None):
    """None means 'take it from the configuration' (i.e. production)."""
    bp = B._bp(th, 4, True)
    if hold is not None:
        bp.point_hold_nadir = bool(hold)
    if lead is not None:
        bp.point_lead_s = float(lead)
    if settle is not None:
        bp.point_blend_settle_s = float(settle)
    if blend is not None:
        bp.point_blend_rate = float(blend) * np.pi / 180.0
    bp.record_history = True
    r = sad_py.run_mission_batch(1, seed, bp)
    return r


def windows(vis):
    """Contiguous True runs of the visibility flag."""
    v = np.asarray(vis, float) > 0.5
    if not v.any():
        return []
    d = np.diff(np.r_[0, v.astype(int), 0])
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def audit(r):
    t = np.array(r['hist_t'])
    raw = np.array(r['hist_point_raw_ang_deg'], float)
    vis = np.array(r['hist_point_vis'], float) > 0.5
    e = np.array(r['hist_est_err_deg'], float) * 3600.0
    w = np.array(r['hist_w']).reshape(len(t), 3)
    wn = np.linalg.norm(w, axis=1) * 180.0 / np.pi

    ws = windows(vis)
    out = dict(kpi_raw_rms=float(r['point_raw_rms_deg'][0]),
               kpi_raw_max=float(r['point_raw_max_deg'][0]),
               kpi_ang_rms=float(r['point_ang_rms'][0]) * 180.0 / np.pi,
               kpi_ang_max=float(r['point_ang_max'][0]) * 180.0 / np.pi,
               vis_frac=float(r['point_visible_frac'][0]),
               est_track=3600.0 * float(r['est_att_rms_track'][0]),
               est_quiet=3600.0 * float(r['est_att_rms_quiet'][0]),
               rate_max=float(wn.max()))
    # honest error over the visible samples only (no cone conditioning)
    m = vis & np.isfinite(raw)
    out['pass_rms'] = float(np.sqrt(np.mean(raw[m] ** 2))) if m.any() else np.nan
    out['pass_med'] = float(np.median(raw[m])) if m.any() else np.nan
    out['pass_max'] = float(np.max(raw[m])) if m.any() else np.nan
    out['pass_n'] = int(m.sum())
    for th in THRESH:
        out['frac_gt_%.1f' % th] = float(np.mean(raw[m] > th)) if m.any() else np.nan
    # per window: acquisition time and the slew angle the hand-over had to cover
    acq, worst, dur = [], [], []
    for i0, i1 in ws:
        if i1 - i0 < 5:
            continue
        seg = raw[i0:i1]
        ok = np.flatnonzero(seg < 0.2)
        acq.append(t[i0 + ok[0]] - t[i0] if ok.size else np.nan)
        worst.append(np.nanmax(seg))
        dur.append(t[i1 - 1] - t[i0])
    out['win_n'] = len(dur)
    out['win_dur_med'] = float(np.median(dur)) if dur else np.nan
    out['acq_med'] = float(np.nanmedian(acq)) if acq else np.nan
    out['acq_max'] = float(np.nanmax(acq)) if acq else np.nan
    out['win_worst_max'] = float(np.nanmax(worst)) if worst else np.nan
    # cost of the transient inside the pass, in degrees-seconds
    out['off_target_deg_s'] = float(np.sum(raw[m] * np.gradient(t)[m]))
    # Propellant, and its track-phase share (the settle/detumble is identical
    # across the guidance variants, so the share is what the guidance costs).
    out['fuel_mg'] = 1e3 * float(r['fuel_used'][0])
    thr = np.array(r['hist_thr'], float)
    nthr = thr.size // len(t)
    if nthr > 0:
        on = thr.reshape(len(t), nthr).sum(axis=1)
        share = on[t >= 20.0].sum() / on.sum() if on.sum() > 0 else np.nan
        out['fuel_track_mg'] = out['fuel_mg'] * share
    else:
        out['fuel_track_mg'] = np.nan
    return out


def figure(th, seed, out, runs=8):
    """Two panels: one pass, before and after the guidance fix.

    Panel (a) is one seed (a trace needs one), panel (b) averages `runs` seeds,
    because the propellant is dominated by the one-off detumble and a single
    seed cannot resolve the difference between two guidance laws.
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    cases = [('hold nadir, blend 1 deg/s (before)', dict(hold=True, lead=0.0,
                                                          blend=1.0, settle=0.0),
              '#c2302b'),
             ('lead 60 s, settle 30 s (adopted)',
              dict(hold=True, lead=60.0, blend=1.0, settle=30.0), '#1e7f4f')]
    plt.rcParams.update({'font.size': 11.5, 'axes.titlesize': 12,
                         'axes.labelsize': 11.5, 'xtick.labelsize': 10.5,
                         'ytick.labelsize': 10.5, 'legend.fontsize': 10})
    fig, axs = plt.subplots(1, 2, figsize=(12.6, 5.0),
                            gridspec_kw=dict(width_ratios=[1.65, 1.0]))
    ax = axs[0]
    stats = []
    for lbl, kw, col in cases:
        r = run(th, seed, **kw)
        t = np.array(r['hist_t'])
        raw = np.array(r['hist_point_raw_ang_deg'], float)
        vis = np.array(r['hist_point_vis'], float) > 0.5
        ws = [w for w in windows(vis) if w[1] - w[0] > 50]
        i0, i1 = ws[0]
        seg = slice(i0, i1)
        ax.plot(t[seg] - t[i0], raw[seg], lw=1.1, color=col, label=lbl)
        acc = [audit(run(th, seed + k, **kw)) for k in range(runs)]
        st = {k: float(np.nanmean([x[k] for x in acc])) for k in acc[0]}
        stats.append((lbl, st))
    ax.set_yscale('log')
    ax.set_ylim(0.1, 90)
    ax.axhline(1.0, ls='--', lw=1.0, color='#333333')
    ax.text(0.99, 1.15, '1 deg requirement', ha='right', fontsize=8,
            color='#333333', transform=ax.get_yaxis_transform())
    ax.set_xlabel('time since the rise [s]')
    ax.set_ylabel('error to the raw target [deg] (log)')
    ax.set_title('a — the first pass, from the rise')
    ax.grid(alpha=0.22, which='both')
    ax.legend(fontsize=9.5, loc='upper right')

    ax = axs[1]
    x = np.arange(len(stats))
    vals = [st['off_target_deg_s'] for _, st in stats]
    ax.bar(x, vals, 0.55, color=[c for _, _, c in cases])
    for xi, v, (lbl, st) in zip(x, vals, stats):
        ax.annotate('%.0f deg s' % v, (xi, v), ha='center', va='bottom', fontsize=10)
        ax.annotate('rms %.2f deg\nmax %.1f deg\ntrack fuel %.3f mg'
                    % (st['pass_rms'], st['pass_max'], st['fuel_track_mg']),
                    (xi, 0.62 * max(vals)), ha='center', va='center', fontsize=9.5,
                    color='#333333',
                    bbox=dict(fc='white', ec='none', alpha=0.75, pad=1.5))
    ax.set_xticks(x)
    ax.set_xticklabels(['before', 'adopted'], fontsize=9)
    ax.set_ylabel('off-target error inside the passes [deg s]')
    ax.set_title('b — what a pass costs in pointing')
    ax.grid(axis='y', alpha=0.22)

    fig.suptitle('Guidance hand-over into a pass (canonical SSO, seed %d)' % seed,
                 fontsize=11.5)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out, dpi=150, bbox_inches='tight')
    print('wrote %s' % out)
    for lbl, st in stats:
        print('%-46s in-pass rms %6.2f deg  max %5.1f  acq %5.1f s  off-target %7.0f deg s'
              '  fuel %.3f mg (track %.3f, %d seeds)'
              % (lbl, st['pass_rms'], st['pass_max'], st['acq_med'],
                 st['off_target_deg_s'], st['fuel_mg'], st['fuel_track_mg'], runs))


def main():
    here = os.path.dirname(__file__)
    ap = argparse.ArgumentParser()
    ap.add_argument('--vector', default=os.path.join(here, '..', 'results_opt',
                                                     'bank_current.json'))
    ap.add_argument('--runs', type=int, default=5)
    ap.add_argument('--seed', type=int, default=700000)
    ap.add_argument('--json', default=None)
    ap.add_argument('--figure', default=None)
    a = ap.parse_args()

    th = theta(a.vector)
    if a.figure:
        figure(th, a.seed, a.figure, runs=a.runs)
        return
    variants = [('flight (config)', dict()),
                # every variant states all three knobs: omitting one silently
                # inherits the configuration, which is how an earlier version of
                # this table ended up measuring 'no lead but settle 30'.
                ('hold nadir, no lead', dict(hold=True, lead=0.0, blend=1.0,
                                             settle=0.0)),
                ('no blend, no lead', dict(hold=True, lead=0.0, blend=0.0,
                                           settle=0.0)),
                ('lead 60, blend 1', dict(hold=True, lead=60.0, blend=1.0)),
                ('lead 20, settle 5', dict(hold=True, lead=20.0, blend=1.0, settle=5.0)),
                ('lead 30, settle 15', dict(hold=True, lead=30.0, blend=1.0, settle=15.0)),
                ('follow (no hold)', dict(hold=False, lead=0.0, blend=1.0,
                                          settle=0.0))]

    rows = {}
    for name, kw in variants:
        acc = []
        for k in range(a.runs):
            acc.append(audit(run(th, a.seed + k, **kw)))
        keys = acc[0].keys()
        rows[name] = {k: float(np.nanmean([x[k] for x in acc])) for k in keys}

    hdr = ('variant', 'pass rms', 'max', 'acq', 'off', 'fuel', 'fuel track',
           'est track')
    print('\n%-22s %8s %7s %6s %7s %8s %10s %9s'
          % hdr)
    print('-' * 84)
    for name, r in rows.items():
        print('%-22s %8.2f %7.1f %6.1f %7.0f %7.3f %10.3f %8.0f"'
              % (name, r['pass_rms'], r['pass_max'], r['acq_med'],
                 r['off_target_deg_s'], r['fuel_mg'], r['fuel_track_mg'],
                 r['est_track']))
    print('\n%-22s %9s %9s %9s %9s'
          % ('variant', 'KPI raw', 'KPI blend', 'windows', 'win dur'))
    print('-' * 72)
    for name, r in rows.items():
        print('%-22s %9.2f %9.3f %9d %9.0f'
              % (name, r['kpi_raw_rms'], r['kpi_ang_rms'], r['win_n'],
                 r['win_dur_med']))
    print('\n(acq = seconds from the rise until the raw error is below 0.2 deg;'
          '  deg*s = integral of the off-target error inside the visible windows)')
    if a.json:
        json.dump(rows, open(a.json, 'w'), indent=1)
        print('wrote %s' % a.json)


if __name__ == '__main__':
    main()