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
import warnings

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
# Share of runs that must be inside the pointing requirement for a time step to
# be kept in the B panels.  0.5 leaves the median of a bimodal hand-over
# distribution (half the runs mid-slew), which is unreadable; 0.8 keeps only the
# seconds where the pointing is in requirement for essentially every run.
KEEP_FRAC = 0.8


def theta(path):
    J = json.load(open(path))
    names, _, _ = BP.space(4)
    return np.array([J['params'][n] for n in names], float)


# roll-avoidance override, set from the command line (None = take the config)
ROLL = dict(avoid=None, max_deg=None, rate=None)


def dashboard_batch_params(th, two_heads, dt, ctrl_est=False,
                           ctrl_predict_truth=False, lab10=False, release_rate=False):
    if lab10:
        from SAD_Project.diagnostics.mc_bank2 import make_bp
        bp = make_bp(theta=th)
        bp.ctrl_use_est = ctrl_est
        bp.st_secondary = 2 if two_heads else 0
        bp.qraukf_n_st_heads = 2 if two_heads else 1
    else:
        bp = B._bp(th, 4, True)
    bp.track_dt = float(dt)
    if ctrl_predict_truth:
        bp.ctrl_predict_truth = True
    if ROLL['avoid'] is not None:
        bp.point_roll_avoid = bool(ROLL['avoid'])
    if ROLL['max_deg'] is not None:
        bp.point_roll_max_deg = float(ROLL['max_deg'])
    if ROLL['rate'] is not None:
        bp.point_roll_rate_deg_s = float(ROLL['rate'])
    if ctrl_est:
        bp.ctrl_use_est = True
    if two_heads and not lab10:
        bp.st_secondary = 2
        bp.st2_mount_cant_deg = 100.0
        bp.st2_mount_azim_deg = 180.0
        bp.qraukf_n_st_heads = 2
    if lab10:
        bp.lab10_detumble = True
        bp.lab10_pointing = True
    if release_rate:
        bp.initial_body_rate = np.deg2rad([3.0, -2.0, 4.0])
    return bp


def one_run(th, two_heads, dt, seed, ctrl_est=False, ctrl_predict_truth=False,
            lab10=False, release_rate=False, run_offset=0):
    bp = dashboard_batch_params(th, two_heads, dt, ctrl_est, ctrl_predict_truth,
                                lab10=lab10, release_rate=release_rate)
    bp.record_history = True
    bp.run_offset = run_offset
    r = sad_py.run_mission_batch(1, seed, bp)
    t = np.array(r['hist_t'])
    e = np.array(r['hist_est_err_deg'], float) * 3600.0      # deg -> arcsec
    st = np.array(r['hist_st_err_deg'], float) * 3600.0
    w = np.array(r['hist_w']).reshape(len(t), 3)
    wn = np.linalg.norm(w, axis=1) * 180.0 / np.pi
    # the *physical* pointing error: the angle to the raw target, not to the
    # blended command.  The blended metric is smooth by construction and can
    # rank a lagging loop above a tight one; the report's guidance audit uses
    # the raw angle for exactly that reason.
    pt = np.array(r['hist_point_raw_ang_deg'], float)
    vis = np.array(r['hist_point_vis'], float) > 0.5
    trace = (t, e, st, wn, pt, vis)
    if lab10:
        completed = not r['failed'][0] and bool(r['reached_track'][0])
        return trace, completed, float(r['slew_settle'][0]), np.asarray(r['hist_st_valid']) > 0.5
    return trace


def align_lab10_runs(results, dt):
    """Align the surviving trajectories on common absolute mission times."""
    counts = np.sum([[case[1] for case in seed] for seed in results], axis=0)
    if not np.all(counts):
        raise ValueError(f'No completed Lab 10 dashboard runs in arm(s) {np.flatnonzero(counts == 0)}')
    end = max(case[0][0][-1] for seed in results for case in seed if case[1])
    time = np.arange(0.0, end, dt)
    aligned = []
    tracker = []
    for seed in results:
        traces = []
        for arm, (trace, completed, _, st_valid) in enumerate(seed):
            if not completed:
                missing = np.full(time.shape, np.nan)
                traces.append((time, missing, missing, missing, missing,
                               np.zeros(time.shape, dtype=bool)))
                continue
            t, e, st, wn, pt, vis = trace
            idx = np.clip(np.searchsorted(t, time, side='right') - 1, 0, len(t) - 1)
            live = (time >= t[0]) & (time <= t[-1])
            err, rate, pointing = (np.interp(time, t, v, left=np.nan, right=np.nan)
                                   for v in (e, wn, pt))
            traces.append((time, err, np.where(live, st[idx], np.nan),
                           rate, pointing, live & vis[idx]))
            if arm == 0:
                tracker.append(np.where(live, st_valid[idx], np.nan))
        aligned.append(traces)
    track_entry = np.median([seed[0][2] for seed in results if seed[0][1]])
    return aligned, counts, track_entry, np.vstack(tracker)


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
    with warnings.catch_warnings():
        # an all-NaN column (no run in requirement at that instant) is expected
        warnings.simplefilter('ignore', RuntimeWarning)
        return np.nanpercentile(stack, [x * 100.0 for x in q], axis=axis)


def compressed_time_axis(t, keep, weight=0.90, smooth_s=40.0, min_keep_s=30.0):
    """Piecewise-linear time axis: the `keep` seconds take `weight` of the width.

    Kept seconds get weight 1/T_keep per second and the rest 1/T_gap, so the
    passes fill `weight` of the axis and the coast between them is squeezed into
    the remainder -- instead of 11 % of the width being pass data, as on a
    linear axis.  The mask is smoothed first so one-sample flicker does not
    allocate width to nothing.
    """
    dt = np.gradient(t)
    k = keep.astype(float)
    win = max(1, int(round(smooth_s / max(np.median(dt), 1e-9))))
    if win > 1:
        k = np.convolve(k, np.ones(win), mode='same') / np.convolve(
            np.ones_like(k), np.ones(win), mode='same')
    k = k > 0.5
    # a kept stretch shorter than min_keep_s is not a pass: merge it into the
    # coast, otherwise two-sample stubs get a share of the axis
    min_len = max(2, int(round(min_keep_s / max(np.median(dt), 1e-9))))
    d = np.flatnonzero(np.diff(np.r_[0, k.astype(np.int8), 0]))
    for s0, e0 in zip(d[::2], d[1::2]):
        if e0 - s0 < min_len:
            k[s0:e0] = False
    t_keep = max(float(np.sum(dt * k)), 1e-9)
    t_gap = max(float(np.sum(dt * (1 - k))), 1e-9)
    w = np.where(k, weight / t_keep, (1.0 - weight) / t_gap) * dt
    x = np.r_[0.0, np.cumsum(0.5 * (w[1:] + w[:-1]))]
    x -= x[0]
    if x[-1] > 0:
        x *= 100.0 / x[-1]                    # axis in per cent of the width
    return x, k


def draw_bands(ax, x, stack, color, label):
    qs = percentile_bands(stack)
    med = qs[0]
    # widest band first: painting the narrow band last is what makes the stack
    # read as a gradient instead of one uniform wash
    for i in reversed(range(len(BANDS))):
        b, alpha = BANDS[i]
        lo, hi = qs[1 + 2 * i], qs[2 + 2 * i]
        ax.fill_between(x, lo, hi, color=color, alpha=alpha, lw=0, zorder=2)
    ax.plot(x, med, lw=0.9, color=color, label=label, zorder=3)
    return med, qs


def main():
    here = os.path.dirname(__file__)
    ap = argparse.ArgumentParser()
    ap.add_argument('--flight', default=os.path.join(here, '..', 'results_opt',
                                                     'bank_current.json'))
    ap.add_argument('--two-head', default=os.path.join(here, '..', 'results_opt',
                                                       'bank_result_bank4_twohead_v2.json'))
    ap.add_argument('--dt-two-head', type=float, default=0.2)
    ap.add_argument('--dt-floor', type=float, default=0.1,
                    help='step for the truth-loop floor overlay [s]')
    ap.add_argument('--floor-no-predict', action='store_true',
                    help='drop the floor\'s one-step prediction: it then carries '
                         'the 0.1 s hold and reads ~67 arcsec instead of ~4')
    ap.add_argument('--runs', type=int, default=100)
    ap.add_argument('--workers', type=int, default=4,
                    help='per-seed threads (the C++ kernel releases the GIL)')
    ap.add_argument('--seed', type=int, default=600000)
    ap.add_argument('--cone', type=float, default=None)
    ap.add_argument('--roll-avoid', action='store_true',
                    help='roll about +X to keep the tracker off the Earth limb')
    ap.add_argument('--roll-max', type=float, default=None, help='roll clamp [deg]')
    ap.add_argument('--roll-rate', type=float, default=None, help='bias slew [deg/s]')
    ap.add_argument('--lab10', action='store_true',
                    help='use Lab 10 controllers and the dispersed Lab 10 release rate')
    ap.add_argument('--out', default=os.path.join(here, '..', 'results_opt',
                                                  'fig_mission_dashboard.png'))
    a = ap.parse_args()
    if a.cone is None:
        a.cone = float(getattr(C, 'EARTH_POINT_CONE_DEG', 1.0))
    a.floor_predict = False   # the predictor overshoots a current measurement (67.6" vs 0.6")
    ROLL['avoid'] = True if a.roll_avoid else None
    ROLL['max_deg'] = a.roll_max
    ROLL['rate'] = a.roll_rate

    th1 = theta(a.flight)
    th2 = theta(a.two_head) if a.two_head and os.path.exists(a.two_head) else th1
    seeds = [a.seed + i for i in range(a.runs)]

    E1, S1, W1, P1, V1 = [], [], [], [], []
    E2, S2, W2, P2, perpass = [], [], [], [], []
    PE1, PE2 = [], []          # pointing with the loop closed on the estimate
    PF, VF = [], []            # truth loop at the fine step: the control floor
    t_ref = None
    t2_ref = None
    tf_ref = None
    def one_seed(sd):
        case = dict(lab10=a.lab10, release_rate=a.lab10)
        if a.lab10:
            case['run_offset'] = sd - a.seed
            sd = a.seed
        # Fair baseline: same vector and cadence as the two-head design point.
        r1 = one_run(th2, False, a.dt_two_head, sd, **case)
        r2 = one_run(th2, True, a.dt_two_head, sd, **case)
        # the estimate-closed loop: the only one with a run-to-run pointing
        # spread, and the only one where the head count changes the pointing
        r3 = one_run(th2, False, a.dt_two_head, sd, ctrl_est=True, **case)
        r4 = one_run(th2, True, a.dt_two_head, sd, ctrl_est=True, **case)
        # The floor: the same attitude loop closed on the truth, integrated and
        # control-updated at a roll-free fine step, so it does not carry the
        # one-step hold that the 1 s truth loop has.  Head count is irrelevant
        # here -- with the loop on the truth the estimator never enters -- so
        # one run serves both panels.  --floor-no-predict drops the prediction.
        r5 = one_run(th1, False, a.dt_floor, sd,
                     ctrl_predict_truth=a.floor_predict, **case)
        return r1, r2, r3, r4, r5

    workers = max(1, int(a.workers))
    if workers > 1:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(one_seed, seeds))
    else:
        results = [one_seed(sd) for sd in seeds]
    if a.lab10:
        results, counts, lab_track_entry, tracker = align_lab10_runs(results, a.dt_two_head)
        print(f'Lab 10 completed out of {a.runs} per arm '
              f'(truth 1/2 heads, estimate 1/2 heads, truth floor): {counts.tolist()}',
              flush=True)
    for i, (r1, r2, r3, r4, r5) in enumerate(results):
        t, e, st, wn, pt, vis = r1
        if t_ref is None:
            t_ref = t
        E1.append(e); S1.append(st); W1.append(wn); P1.append(pt); V1.append(vis)
        t2, e2, st2, wn2, pt2, _ = r2
        if t2_ref is None:
            t2_ref = t2
        E2.append(e2); S2.append(st2); W2.append(wn2); P2.append(pt2)
        _, _, _, _, pt_est, _ = r3
        PE1.append(pt_est)
        _, _, _, _, pt_est2, _ = r4
        PE2.append(pt_est2)
        tf, _, _, _, pt_floor, vis_floor = r5
        PF.append(pt_floor)
        VF.append(vis_floor)
        if tf_ref is None:
            tf_ref = tf
        if (i + 1) % 25 == 0:
            print('  %d/%d runs' % (i + 1, len(seeds)), flush=True)

    E1, S1, W1, P1 = map(np.vstack, (E1, S1, W1, P1))
    V1 = np.vstack(V1)
    E2, S2, W2, P2 = map(np.vstack, (E2, S2, W2, P2))
    t = t_ref
    # The 0.2 s run has its own time base (0.1 s through the settle, 0.2 s in
    # track), so mapping it by index warps it.  Resample onto the flight grid
    # once, here, and every panel can share the x axis.
    if t2_ref is not None and len(t2_ref) != len(t):
        E2 = np.vstack([np.interp(t, t2_ref, r) for r in E2])
        S2 = np.vstack([np.interp(t, t2_ref, r) for r in S2])
        W2 = np.vstack([np.interp(t, t2_ref, r) for r in W2])
        P2 = np.vstack([np.interp(t, t2_ref, r) for r in P2])
    PE1 = np.vstack(PE1)
    PE2 = np.vstack(PE2)
    PF, VF = np.vstack(PF), np.vstack(VF)
    if tf_ref is not None and len(tf_ref) != len(t):
        PF = np.vstack([np.interp(t, tf_ref, r.astype(float)) for r in PF])
        VF = np.vstack([np.interp(t, tf_ref, r.astype(float)) for r in VF])
    if t2_ref is not None and len(t2_ref) != len(t):
        PE2 = np.vstack([np.interp(t, t2_ref, r) for r in PE2])
    t0 = lab_track_entry if a.lab10 else track_start(t, np.nanmedian(W1, axis=0))
    edges = np.linspace(t0, t[-1], 3)
    ps = [(edges[k], edges[k + 1]) for k in range(2)]

    def quiet(stack, wn):
        return np.isfinite(stack) & (wn < Q_REF)

    fig = plt.figure(figsize=(15.5, 12.4))
    gs = GridSpec(3, 6, figure=fig, height_ratios=[1.3, 1.0, 1.0],
                  hspace=0.46, wspace=0.55)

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
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        sf = np.nanmedian(S1, axis=0)
    ax.plot(t, sf, '.', ms=1.4, color='#9fb0c0', alpha=0.45, label='one frame (median)')
    draw_bands(ax, t, E1, '#c2302b', 'one head, %.1f s' % a.dt_two_head)
    draw_bands(ax, t, E2, '#1e7f4f', 'two heads fused, %.1f s' % a.dt_two_head)
    ax.set_yscale('log'); ax.set_ylim(3, 6e4)
    ax.set_xlabel('mission time [s]')
    ax.set_ylabel('attitude error [arcsec] (log)')
    ax.set_title('A — tracking error during the passes: median and 68.3/95.5/99.7 %% bands '
                 '(%d runs)' % a.runs, fontsize=10.5)
    ax.grid(alpha=0.22, which='both')
    ax.legend(loc='lower left', fontsize=8.5, ncol=3, framealpha=0.92)

    # ---- B1 / B2: the passes on an expanded axis -------------------------
    # The x axis is piecewise linear: the seconds that count (in pass, and
    # pointing inside the requirement for the typical run) fill 90 % of the
    # width, the coast between passes is squeezed into 10 %.  The plotted bands
    # are the full run-to-run distribution at each of those instants -- no
    # median-only curve and no per-sample masking.
    vis_major = np.mean(V1[np.isfinite(W1).any(axis=1)], axis=0) > 0.5
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        keep = vis_major & (np.nanmedian(P1, axis=0) <= a.cone)
    xc, keep_s = compressed_time_axis(t, keep)
    for sub, (Pk, col, lbl) in enumerate((
            (PE1, '#4a6d8c', 'one head, %.1f s' % a.dt_two_head),
            (PE2, '#1e7f4f', 'two heads fused, %.1f s' % a.dt_two_head))):
        ax = fig.add_subplot(gs[1, 2 * sub:2 * sub + 2])
        shown = np.where(keep_s[None, :], 3600.0 * Pk, np.nan)   # deg -> arcsec
        med, _ = draw_bands(ax, xc, shown, col,
                            'median and 68.3/95.5/99.7 % bands')
        # the floor: truth loop at the fine step (no one-step hold).  Its 68.3 %
        # band is drawn so the two distributions can be compared, and the gap to
        # the estimate-loop median is the estimator's cost.
        # the floor run sees the target set a fraction of a second before the
        # 1 s run's smoothed visibility mask does; intersecting with its own flag
        # keeps the 64 deg "pointing at nadir because the target is gone"
        # samples out, which otherwise drag the curve up at the pass edges
        keep_floor = keep_s & (np.nanmean(VF, axis=0) > 0.5)
        truth = np.where(keep_floor[None, :], 3600.0 * PF, np.nan)
        tq = percentile_bands(truth)
        tmed = tq[0]
        lo, hi = tq[1], tq[2]
        ax.fill_between(xc, lo, hi, color='#111111', alpha=0.16, lw=0,
                        label='floor, truth loop @ %.2f s (68.3 %%)' % a.dt_floor,
                        zorder=2)
        ax.plot(xc, tmed, ls='--', lw=1.2, color='#111111',
                label='floor median, truth loop @ %.2f s' % a.dt_floor, zorder=4)
        ax.fill_between(xc, tmed, med, where=np.isfinite(tmed) & np.isfinite(med),
                        color='#c2302b', alpha=0.12, lw=0,
                        label='cost of closing on the estimate', zorder=1)
        # the median inverts on purpose: the estimate loop forward-predicts the
        # filter state by one step (ctrl_predict), which cancels most of the
        # zero-order-hold lag the truth loop carries, and pays for it in the tail
        me = np.nanmedian(shown)
        print('B%d %s: in-pass median %.0f"'
              % (sub + 1, lbl, me), flush=True)
        mt = np.nanmedian(truth)
        ax.annotate('median:  estimate loop %.0f"   floor %.1f"   (x%.0f)'
                    % (me, mt, me / max(mt, 1e-9)),
                    (0.03, 0.34), xycoords='axes fraction', fontsize=7.5,
                    color='#333333', va='top',
                    bbox=dict(fc='white', ec='none', alpha=0.85, pad=1.5))
        ax.axhline(3600.0 * a.cone, ls='--', lw=1.0, color='#333333',
                   label='%.2f deg requirement (%d\")'
                         % (a.cone, round(3600.0 * a.cone)))
        # the compressed stretches: mark them so nobody reads the axis as linear
        d = np.flatnonzero(np.diff(np.r_[0, keep_s.astype(np.int8), 0]))
        keep_run = list(zip(d[::2], d[1::2]))           # kept stretches
        for s0, e0 in keep_run:                          # pass boundaries
            ax.axvline(xc[s0], color='#bbbbbb', lw=0.8, ls=':')
        # the compressed stretches between the passes, labelled with the time
        # they actually represent
        gaps = []
        prev = 0
        for s0, e0 in keep_run:
            if s0 > prev:
                gaps.append((prev, s0))
            prev = e0
        if prev < len(t) - 1:
            gaps.append((prev, len(t) - 1))
        for g0, g1 in gaps:
            if t[g1] - t[g0] < 300.0:
                continue
            xm = 0.5 * (xc[g0] + xc[g1])
            ax.annotate('%.1f ks' % ((t[g1] - t[g0]) / 1000.0), (xm, 0.55),
                        xycoords=ax.get_xaxis_transform(), ha='center',
                        va='center', fontsize=8, color='#888888', rotation=90)
        duty = 100.0 * np.mean(keep_s)
        ax.set_title('B$_{%d}$ — %s\nestimate loop vs the %.2f s truth floor · %.1f %% in req.'
                     % (sub + 1,
                        'one head, %.1f s' % a.dt_two_head if sub == 0
                        else 'two heads fused, %.1f s' % a.dt_two_head,
                        a.dt_floor,
                        100.0 * np.nanmean(np.where(np.isfinite(Pk), Pk <= a.cone, np.nan))), fontsize=9.5)

        ax.set_yscale('log')
        flo = np.nanmedian(np.where(keep_s[None, :], 3600.0 * PF, np.nan))
        ax.set_ylim(max(0.5, 0.4 * flo), 1.25 * 3600.0 * a.cone)
        ax.set_xlim(0, 100)
        # the axis is not a time axis any more: label a few positions inside
        # each expanded stretch with the mission time they correspond to
        tk, tl = [], []
        for s0, e0 in zip(d[::2], d[1::2]):
            if e0 - s0 < 60:
                continue
            for frac in (0.08, 0.5, 0.92):
                i = int(s0 + frac * (e0 - s0))
                i = min(max(i, 0), len(t) - 1)
                tk.append(xc[i]); tl.append('%.1f' % (t[i] / 1000.0))
        ax.set_xticks(tk)
        ax.set_xticklabels(tl, fontsize=8)
        ax.set_xlabel('mission time, passes expanded to 90 %% of the axis')
        ax.set_ylabel('pointing error [arcsec] (log)')

        ax.legend(fontsize=8, loc='upper right'); ax.grid(alpha=0.22)

    # ---- C ---------------------------------------------------------------
    ax = fig.add_subplot(gs[1, 4:6])
    for a0, b0 in ps:
        ax.axvspan(a0, b0, color='#eef3f8', lw=0, zorder=0)
    # where the tracker is invalid for the majority of the runs
    if a.lab10:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            inv_frac = 1.0 - np.nanmean(tracker, axis=0)
    else:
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
    ax = fig.add_subplot(gs[2, 0:3])
    x = np.arange(len(ps)); bw = 0.26
    for k, (lbl, col, E, W) in enumerate((('one head', '#c2302b', E1, W1),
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
    ax = fig.add_subplot(gs[2, 3:6])
    for lbl, S, Wt, col in (('one frame', S1, W1, '#9fb0c0'),
                            ('one head', E1, W1, '#c2302b'),
                            ('two heads', E2, W2, '#1e7f4f')):
        m = quiet(S, Wt)
        per_run = np.array([np.median(S[r][m[r]]) for r in range(S.shape[0])
                            if m[r].any()])
        if per_run.size:
            print('E %s: median %.0f" std %.0f" n=%d'
                  % (lbl, np.median(per_run), np.std(per_run, ddof=1),
                     per_run.size), flush=True)
            ax.hist(per_run, bins=22, histtype='step', lw=1.3, color=col,
                    label='%s (median %.0f", spread %.0f")'
                          % (lbl, np.median(per_run), np.std(per_run, ddof=1)))
    ax.set_xscale('log')
    ax.set_xlabel('per-run quiet median [arcsec] (log)')
    ax.set_ylabel('runs')
    ax.set_title('E — run-to-run distribution of the quiet-band median', fontsize=10.5)
    ax.legend(fontsize=8); ax.grid(alpha=0.22)

    roll_txt = (' — roll about +X to %.0f deg' % a.roll_max
                if a.roll_avoid and a.roll_max is not None else '')
    fig.suptitle('Mission dashboard — canonical SSO, catalogue star tracker, %d runs, '
                 'percentile bands 68.3/95.5/99.7 %%%s' % (a.runs, roll_txt),
                 fontsize=12)
    if a.lab10:
        fig.suptitle(
            f'Lab 10 mission dashboard — retuned QRAUKF bank · {a.runs} held-out seeds{roll_txt}\n'
            f'Completed: truth 1/2 heads {counts[0]}/{counts[1]}, '
            f'estimate 1/2 heads {counts[2]}/{counts[3]}, truth floor {counts[4]} '
            f'(out of {a.runs} each)', fontsize=12)
    fig.savefig(a.out, dpi=140, bbox_inches='tight')
    print('wrote %s' % a.out)
    for k, (a0, b0) in enumerate(ps):
        m1 = quiet(E1, W1) & (t >= a0) & (t <= b0)
        print('pass %d [%.0f..%.0f]: quiet median across runs %.0f"'
              % (k + 1, a0, b0, np.nanmedian(E1[m1])))


if __name__ == '__main__':
    main()