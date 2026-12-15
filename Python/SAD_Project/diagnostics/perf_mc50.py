"""Performance figure of the two-head variant, from one 50-run Monte Carlo.

Part A (mission, 50 runs, common seed -> paired): per-run track-phase estimate
RMS for
    * one head  (9 states)
    * two heads (12 states), adaptation off
    * two heads (12 states), adaptation on
The configuration is the design point of docs/R_ADAPT_PROPOSAL.md (single
QRAUKF member, 0.2 s frames, catalogue tracker, closed loop on the estimate,
second head at cant 100 / azim 180), so the numbers compare directly with the
tables there.

Part B (filter kernel, 50 seeds x 1500 joint frames): the differential R
estimator against a known true noise, reported sigma held fixed.  The curve for
a true multiplier m should settle on m while m is inside the target clamp
[0.25, 4] x the reported sigma, and pin on the clamp outside it.

    python -m SAD_Project.diagnostics.perf_mc50 --runs 50 --seeds 50
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'python'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'Python'))

import SAD_Project.optimization.bank_optimizer as B
import SAD_Project.optimization.bank_params as BP
import sad_py

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams.update({'font.size': 9.0, 'axes.titlesize': 9.5,
                     'axes.labelsize': 9.0, 'xtick.labelsize': 8.5,
                     'ytick.labelsize': 8.5})

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
RESULTS = os.path.join(HERE, '..', 'results_diagnostics')
FIGS = os.path.join(ROOT, 'Report', 'Figures')
VECTOR = os.path.join(HERE, '..', 'results_opt', 'bank_result_bank4_twohead_v2.json')

AS = 206264.80624709636        # arcsec per radian
D2A = 3600.0                   # arcsec per degree


def design_point_params():
    J = json.load(open(VECTOR))
    names, _, _ = BP.space(4)
    return np.array([J['params'][n] for n in names], float)


def mission_bp(th, heads, adapt):
    """The R_ADAPT_PROPOSAL design point (exactly run_mission there)."""
    bp = B._bp(th, 4, True)
    bp.est_bank_n = 1
    bp.track_dt = 0.2
    bp.ctrl_use_est = True
    bp.record_history = False
    bp.record_filter_diag = False
    bp.st_secondary = 2
    bp.st2_mount_cant_deg = 100.0
    bp.st2_mount_azim_deg = 180.0
    bp.st_bias_max = 0.0
    bp.qraukf_n_st_heads = int(heads)
    bp.qraukf_adapt = bool(adapt)
    return bp


CASES = [
    ('one head', 1, False),
    ('two heads', 2, False),
    ('two heads, R adapt', 2, True),
]


def run_mission_suite(th, runs, seed):
    out = {}
    for label, heads, adapt in CASES:
        bp = mission_bp(th, heads, adapt)
        t0 = time.perf_counter()
        r = sad_py.run_mission_batch(int(runs), int(seed), bp)
        el = time.perf_counter() - t0
        track = np.array(r['est_att_rms_track'], float) * D2A
        worst = np.array(r['est_att_max'], float) * D2A
        point = np.array(r['track_ang_mean'], float) * D2A
        nd = np.array(r['est_nis_diff_per_dof'], float)
        nc = np.array(r['est_nis_common_per_dof'], float)
        out[label] = dict(
            heads=heads, adapt=adapt, elapsed_s=el,
            track_as=track, worst_as=worst, point_as=point,
            nis_diff=nd, nis_common=nc,
            failed=int(np.sum(np.array(r['failed'], int))),
            reached=int(np.sum(np.array(r['reached_track'], int))),
        )
        print(f"{label:22s} {el:7.1f} s  "
              f"track p50 {np.nanpercentile(track,50):6.2f}  "
              f"p90 {np.nanpercentile(track,90):7.2f}  "
              f"point p50 {np.nanpercentile(point,50):6.2f} arcsec")
        sys.stdout.flush()
    return out


def q_of(r):
    a = np.linalg.norm(r)
    if a < 1e-14:
        return np.array([0.0, 0.0, 0.0, 1.0])
    s = np.sin(0.5 * a) / a
    return np.array([r[0] * s, r[1] * s, r[2] * s, np.cos(0.5 * a)])


def qmul(a, b):
    return np.array([
        a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
        a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
        a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
        a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2]])


def synthetic_trace(mult, reported_arc, n, seed, rho=0.1):
    """Per-sample estimated sigma [arcsec] with a true noise = mult * reported."""
    sig_r = reported_arc / AS
    sig_t = mult * sig_r
    p = sad_py.QraUkfParams()
    p.enabled = True
    p.alpha, p.beta, p.kappa = 0.05, 2.0, 0.0
    p.gamma = 30.0
    p.q_obs = 0.0
    p.q_gyro, p.q_bias = 1e-8, 1e-10
    p.p0_att, p.p0_bias = 1e-8, 1e-8
    p.p0_st = (10.0 / AS) ** 2
    p.n_st_heads = 2
    p.adapt = True
    p.rho = float(rho)
    p.gate_sigma = p.gate_bias_sigma = 0.0
    p.huber_delta = 0.0
    p.rate_source = sad_py.QraRateSource.Imu
    st = sad_py.QraUkfState()
    sad_py.qraukf_init(st, p)
    st.reset_after = 10
    rng = np.random.default_rng(int(seed))
    q = np.array([0.0, 0.0, 0.0, 1.0])
    tr = np.empty(n)
    for i in range(n):
        inp = sad_py.QraUkfInput()
        inp.q_meas = qmul(q, q_of(rng.normal(0.0, sig_t, 3)))
        inp.meas_sigma = sig_r
        inp.q_meas2 = qmul(q, q_of(rng.normal(0.0, sig_t, 3)))
        inp.meas_sigma2 = sig_r
        inp.q_valid = True
        inp.q_valid2 = True
        inp.st_head, inp.st_head2 = 0, 1
        inp.dt = 0.0
        o = sad_py.QraUkfOutput()
        sad_py.qraukf_step(inp, st, o, 0.0)
        tr[i] = np.sqrt(float(np.array(st.r_diag)[0])) * AS
    return tr


def run_kernel_suite(seeds, n, reported_arc, rho):
    mults = [0.5, 1.0, 2.0, 4.0, 8.0]
    out = {}
    for m in mults:
        t0 = time.perf_counter()
        tr = np.array([synthetic_trace(m, reported_arc, n, 1000 + s, rho)
                       for s in range(seeds)])
        out[m] = (tr / reported_arc)
        print(f"kernel m={m:4.2f}: {time.perf_counter()-t0:5.2f} s  "
              f"final median x{np.median(out[m][:, -20:])/m:.3f} of truth")
        sys.stdout.flush()
    return out, mults


def pct(a, q):
    return float(np.nanpercentile(a, q))


def boxes(ax, data, labels, colors, fmt='{:.1f}\u2033', widths=0.52):
    rng = np.random.default_rng(7)
    for i, d in enumerate(data):
        d = np.asarray(d, float)
        d = d[np.isfinite(d)]
        if not len(d):
            continue
        pos = i + 1
        ax.boxplot([d], positions=[pos], widths=widths, showfliers=False,
                   patch_artist=True,
                   boxprops=dict(facecolor='none', edgecolor=colors[i], lw=1.1),
                   whiskerprops=dict(color=colors[i], lw=1.0),
                   capprops=dict(color=colors[i], lw=1.0),
                   medianprops=dict(color=colors[i], lw=1.6))
        ax.scatter(pos + rng.uniform(-0.16, 0.16, len(d)), d, s=9,
                   color=colors[i], alpha=0.45, lw=0)
        ax.annotate(fmt.format(np.nanmedian(d)),
                    xy=(pos, np.nanmax(d)),
                    ha='center', va='bottom', fontsize=9.5,
                    xytext=(0, 3), textcoords='offset points')
    ax.set_xticks(range(1, len(labels) + 1))
    ax.set_xticklabels(labels, fontsize=9.5)
    ax.grid(axis='y', alpha=0.25, lw=0.6)
    ax.set_axisbelow(True)


def make_figure(mission, kernel, mults, n, reported_arc, path, runs):
    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(9.4, 2.95),
        gridspec_kw=dict(width_ratios=[1.0, 0.95, 1.7]))

    # ---- panel A: mission MC, per-run track estimate RMS -------------------
    labels = ['1 head', '2 heads', '2 heads\n+ adapt']
    data = [mission[c[0]]['track_as'] for c in CASES]
    colors = ['#4c72b0', '#c44e52', '#55a868']
    boxes(ax1, data, labels, colors)
    ax1.set_yscale('log')
    ax1.set_ylim(np.nanmin([np.nanmin(d) for d in data]) * 0.80,
                 np.nanmax([np.nanmax(d) for d in data]) * 1.65)
    ax1.set_ylabel('track estimate RMS [arcsec]')
    ax1.set_title(f'(a) mission MC, {runs} runs', fontsize=9.5)

    # ---- panel B: per-run consistency plane --------------------------------
    off = mission[CASES[1][0]]
    on = mission[CASES[2][0]]
    for lab, d, c, mk in (('adapt off', off, '#c44e52', 'o'),
                          ('adapt on', on, '#55a868', 's')):
        x = np.asarray(d['nis_common'], float)
        y = np.asarray(d['nis_diff'], float)
        ok = np.isfinite(x) & np.isfinite(y)
        ax2.scatter(x[ok], y[ok], s=16, facecolor='none', edgecolor=c,
                    lw=0.9, marker=mk, alpha=0.75, label=lab)
        ax2.scatter([np.median(x[ok])], [np.median(y[ok])], s=55, color=c,
                    marker='*', lw=0, zorder=5)
        ax2.annotate(f'({np.median(x[ok]):.2f}, {np.median(y[ok]):.2f})',
                     xy=(np.median(x[ok]), np.median(y[ok])),
                     xytext=(6, -9), textcoords='offset points',
                     fontsize=7.5, color=c)
    ax2.axhline(1.0, color='0.55', lw=0.8, ls='--')
    ax2.axvline(1.0, color='0.55', lw=0.8, ls='--')
    ax2.annotate('calibrated', xy=(1.02, 1.02), fontsize=9.5, color='0.35',
                 va='bottom', ha='left')
    ax2.set_xscale('log')
    ax2.set_yscale('log')
    ax2.set_xlim(0.055, 2.4)
    ax2.set_ylim(0.09, 2.4)
    ax2.set_xlabel(r'$NIS_c$ (common mode, per dof)')
    ax2.set_ylabel(r'$NIS_d$ (differential mode, per dof)')
    ax2.set_title('(b) consistency', fontsize=9.5)
    ax2.grid(alpha=0.25, lw=0.6)
    ax2.set_axisbelow(True)
    ax2.legend(fontsize=7.5, loc='lower right', framealpha=0.95,
               handletextpad=0.4, borderpad=0.4, borderaxespad=0.4)

    # ---- panel C: kernel MC, R estimate vs true multiplier -----------------
    xs = np.arange(1, n + 1)
    cmap = plt.get_cmap('viridis')
    ends = []
    for k, m in enumerate(mults):
        tr = kernel[m]
        med = np.median(tr, axis=0)
        lo68 = np.percentile(tr, 16, axis=0)
        hi68 = np.percentile(tr, 84, axis=0)
        c = cmap(k / max(1, len(mults) - 1))
        ax3.fill_between(xs, lo68, hi68, color=c, alpha=0.13, lw=0)
        ax3.plot(xs, med, color=c, lw=1.3)
        ends.append((float(med[-1]), float(m), c))
    # one label per distinct settling level (4x and 8x pin on the same clamp)
    ends.sort()
    groups = []
    for y, m, c in ends:
        if groups and abs(np.log(y) - np.log(groups[-1][0])) < 0.12:
            groups[-1][1].append(m)
        else:
            groups.append([y, [m], c])
    for y, ms, c in groups:
        txt = ', '.join(f'{m:g}' for m in ms) + '\u00d7'
        if len(ms) > 1:
            txt = f'{ms[0]:g}\u2013{ms[-1]:g}\u00d7' + ('\n(pinned)' if y > 3 else '')
        dy = -24 if len(ms) > 1 else 7
        ax3.annotate(txt, xy=(xs[-1], y), xytext=(5, dy),
                     textcoords='offset points', fontsize=9.5, color=c,
                     va='center' if dy == 0 else 'top')
    for yv in (0.25, 4.0):
        ax3.axhline(yv, color='0.35', lw=0.9, ls='--')
    ax3.axvline(64, color='0.55', lw=0.8, ls=':')
    ax3.annotate('target clamp 4', xy=(xs[-1] * 0.42, 4.0), fontsize=7.5,
                 color='0.3', va='bottom')
    ax3.annotate('target clamp 0.25', xy=(xs[-1] * 0.55, 0.235), fontsize=7.5,
                 color='0.3', va='top')
    ax3.annotate('first estimate', xy=(64, 0.105), xytext=(70, 0.105),
                 fontsize=7.5, color='0.35', va='center')
    ax3.set_xlim(1, n * 1.18)
    ax3.set_yscale('log')
    ax3.set_ylim(0.085, 6.2)
    ax3.set_xlabel('joint 6-D frames since the first fix')
    ax3.set_ylabel(r'$\hat\sigma_R/\sigma_{\rm reported}$')
    ax3.set_title(f'(c) R estimator, {kernel[mults[0]].shape[0]} seeds',
                  fontsize=9.5)
    ax3.grid(alpha=0.25, lw=0.6)
    ax3.set_axisbelow(True)

    fig.tight_layout(pad=0.35)
    fig.savefig(path, bbox_inches='tight')
    fig.savefig(path.replace('.pdf', '.png'), dpi=150, bbox_inches='tight')
    print('wrote', path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', type=int, default=50)
    ap.add_argument('--seeds', type=int, default=50)
    ap.add_argument('--kernel-frames', type=int, default=1500)
    ap.add_argument('--seed', type=int, default=4242)
    ap.add_argument('--reported-arcsec', type=float, default=19.9)
    ap.add_argument('--rho', type=float, default=0.1)
    ap.add_argument('--skip-mission', action='store_true')
    ap.add_argument('--out', default=os.path.join(
        RESULTS, 'perf_mc50.json'))
    ap.add_argument('--figure', default=os.path.join(
        FIGS, 'fig_qraukf_perf_mc50.pdf'))
    a = ap.parse_args()

    th = design_point_params()
    t0 = time.perf_counter()
    if a.skip_mission:
        mission = json.load(open(a.out))['mission']
        for k, v in mission.items():
            for kk in ('track_as', 'worst_as', 'point_as', 'nis_diff',
                       'nis_common'):
                v[kk] = np.array(v[kk], float)
    else:
        mission = run_mission_suite(th, a.runs, a.seed)
    kernel, mults = run_kernel_suite(a.seeds, a.kernel_frames,
                                     a.reported_arcsec, a.rho)

    summary = dict(
        runs=a.runs, seeds=a.seeds, kernel_frames=a.kernel_frames,
        seed=a.seed, reported_arcsec=a.reported_arcsec, rho=a.rho,
        mission={}, kernel={},
    )
    for label, _, _ in CASES:
        d = mission[label]
        summary['mission'][label] = dict(
            track_p50=pct(d['track_as'], 50), track_p90=pct(d['track_as'], 90),
            track_mean=float(np.nanmean(d['track_as'])),
            track_sem=float(np.nanstd(d['track_as'], ddof=1)
                            / np.sqrt(len(d['track_as']))),
            worst_p50=pct(d['worst_as'], 50), worst_p90=pct(d['worst_as'], 90),
            point_p50=pct(d['point_as'], 50), point_p90=pct(d['point_as'], 90),
            nis_diff=float(np.nanmedian(d['nis_diff'])),
            nis_common=float(np.nanmedian(d['nis_common'])),
            failed=d['failed'], reached=d['reached'],
        )
    base = np.array(mission['one head']['track_as'], float)
    for label, heads, _ in CASES[1:]:
        dv = np.array(mission[label]['track_as'], float) - base
        ok = np.isfinite(dv)
        summary['mission'][label]['paired_delta_p50'] = float(
            np.median(dv[ok]))
        summary['mission'][label]['paired_delta_ci95'] = [
            float(np.percentile(dv[ok], 2.5)),
            float(np.percentile(dv[ok], 97.5))]
    for m in mults:
        tr = kernel[m]
        summary['kernel'][str(m)] = dict(
            final_median=float(np.median(tr[:, -20:])),
            final_p16=float(np.percentile(tr[:, -20:], 16)),
            final_p84=float(np.percentile(tr[:, -20:], 84)),
            sample300=float(np.median(tr[:, 299])),
        )

    with open(a.out, 'w') as f:
        json.dump(dict(summary=summary,
                       mission={k: {kk: (np.asarray(vv).tolist()
                                         if isinstance(vv, np.ndarray) else vv)
                                    for kk, vv in v.items()}
                                for k, v in mission.items()},
                       total_s=time.perf_counter() - t0), f, indent=1)
    print(json.dumps(summary['mission'], indent=1))
    print(json.dumps(summary['kernel'], indent=1))
    make_figure(mission, kernel, mults, a.kernel_frames,
                a.reported_arcsec, a.figure,
                len(mission[CASES[0][0]]['track_as']))


if __name__ == '__main__':
    main()
