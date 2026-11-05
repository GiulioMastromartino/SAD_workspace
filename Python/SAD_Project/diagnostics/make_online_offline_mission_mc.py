"""Make on-line vs off-line mission-MC figures mirroring the drift figures.

Reads ``results_opt/online_mission_N1000.json`` (the no-replay 1000-run MC)
and writes, per variant:

* ``Report/Figures/fig_online_offline_<variant>_mission_mc.png``
* ``results_opt/fig_online_offline_<variant>_mission_mc.json``

The layout echoes ``diagnostics/make_online_offline.py`` (2x2 grid, broken
axis, same colour palette, same fonts) but the panels show distribution
comparisons (off-line preset vs on-line loop) from the MC summary instead of
time-series error curves.
"""
import json
import os

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
RESULTS = os.path.join(ROOT, 'results_opt')
FIG_DIR = os.path.abspath(os.path.join(ROOT, '..', '..', 'Report', 'Figures'))

DEG_TO_ARCSEC = 3600.0

COLOURS = {
    'offline': '#1f77b4',
    'online': '#d94801',
}
VARLABEL = {'imu': 'IMU', 'actuator': 'actuator', 'hybrid': 'hybrid'}


def _noise_floor_arcsec():
    from SAD_Project.core import config as C
    return float(C.TERMA_STAR_SIGMA_STATIC) * (180.0 / np.pi) * DEG_TO_ARCSEC


def load_mc(path):
    with open(path) as f:
        return json.load(f)


def _summary(d):
    out = {}
    for key in ('est_att_rms_track', 'est_att_rms_settle', 'est_att_max'):
        a = np.asarray(d[key], dtype=float) * DEG_TO_ARCSEC
        out[key] = {
            'best': float(np.min(a)),
            'p10': float(np.percentile(a, 10)),
            'p50': float(np.median(a)),
            'p90': float(np.percentile(a, 90)),
            'worst': float(np.max(a)),
        }
    return out


def build_payload(variant, mc):
    off = mc['offline']
    on = mc['online']
    track_ratio = on['est_att_rms_track']['p50'] / off['est_att_rms_track']['p50']
    settle_ratio = on['est_att_rms_settle']['p50'] / off['est_att_rms_settle']['p50']
    max_ratio = on['est_att_max']['p50'] / off['est_att_max']['p50']
    return {
        'variant': variant,
        'scenario': 'mission_mc',
        'N': int(mc['N']),
        'seed': int(mc['seed']),
        'horizon': int(mc['horizon']),
        'j_norm': mc['j_norm'],
        'sensors': 'realistic',
        'theta0': mc['theta0'],
        'theta_online0': mc['theta_online0'],
        'offline': off,
        'online': on,
        'ratio_track_p50': track_ratio,
        'ratio_settle_p50': settle_ratio,
        'ratio_max_p50': max_ratio,
        'relaunches_per_run': mc['relaunches_per_run'],
        'changes_per_run': mc['changes_per_run'],
        'failed': mc['failed'],
        'per_run_track_offline': mc['per_run']['offline']['est_att_rms_track'],
        'per_run_track_online': mc['per_run']['online']['est_att_rms_track'],
    }


def make_figure(out_png, payload):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import LogLocator, NullFormatter

    variant = payload['variant']
    vlabel = VARLABEL[variant]
    off = payload['offline']
    on = payload['online']

    # --- layout mirrors make_online_offline.py -------------------------------
    fig = plt.figure(figsize=(11.5, 7.0))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.0, 3.4],
                          hspace=0.10, wspace=0.07,
                          left=0.085, right=0.985, top=0.845, bottom=0.10)
    ax_tl = fig.add_subplot(gs[0, 0])   # offline track RMS
    ax_tr = fig.add_subplot(gs[0, 1], sharey=ax_tl)  # online track RMS
    ax_bl = fig.add_subplot(gs[1, 0], sharex=None)   # settle RMS
    ax_br = fig.add_subplot(gs[1, 1], sharex=None)   # max RMS

    for ax in (ax_tl, ax_tr, ax_bl, ax_br):
        ax.grid(True, which='major', alpha=0.30)
        ax.grid(True, which='minor', alpha=0.12)
        ax.set_yscale('log')
        ax.yaxis.set_major_locator(LogLocator(base=10.0))
        ax.yaxis.set_minor_formatter(NullFormatter())

    def _track_panel(ax, s, title, colour):
        p50 = s['est_att_rms_track']['p50']
        p10 = s['est_att_rms_track']['p10']
        p90 = s['est_att_rms_track']['p90']
        best = s['est_att_rms_track']['best']
        worst = s['est_att_rms_track']['worst']
        ax.bar([0], [p50], width=0.5, color=colour, alpha=0.9, zorder=3)
        ax.errorbar([0], [p50], yerr=[[p50 - p10], [p90 - p50]],
                    fmt='none', ecolor='k', elinewidth=1.0, capsize=4, zorder=4)
        ax.plot([0, 0], [best, worst], color='k', lw=1.0, zorder=2,
                solid_capstyle='butt')
        ax.scatter([0, 0], [best, worst], color='k', s=14, zorder=5)
        ax.set_xticks([0])
        ax.set_xticklabels([title], fontsize=8)
        ax.set_ylabel('track RMS  [arcsec]', fontsize=9)
        ax.tick_params(axis='y', labelsize=8)

        # noise-floor reference: Terma T1 1-sigma static noise
        nf = _noise_floor_arcsec()
        ax.axhline(nf, color='0.25', lw=1.0, ls='--', zorder=1,
                   label='Terma T1 $1\\sigma$ floor (%.2f$^{\\prime\\prime}$)' % nf)
        ax.set_ylim(min(best * 0.7, nf * 0.5), worst * 1.45)

    _track_panel(ax_tl, off, 'off-line\n(TUNED preset)', COLOURS['offline'])
    _track_panel(ax_tr, on, 'on-line\n(tuning loop)', COLOURS['online'])

    # --- settle & max: side-by-side offline vs online -----------------------
    def _pair_panel(ax, key_off, key_on, ylabel, yratio):
        keys = ('est_att_rms_settle', 'est_att_max')
        labels = ('settle', 'max')
        x = np.arange(2)
        w = 0.34
        o_p50 = [off[k]['p50'] for k in keys]
        o_lo = [off[k]['p10'] for k in keys]
        o_hi = [off[k]['p90'] for k in keys]
        n_p50 = [on[k]['p50'] for k in keys]
        n_lo = [on[k]['p10'] for k in keys]
        n_hi = [on[k]['p90'] for k in keys]
        ax.bar(x - w / 2, o_p50, width=w, color=COLOURS['offline'],
               alpha=0.9, label='off-line', zorder=3)
        ax.bar(x + w / 2, n_p50, width=w, color=COLOURS['online'],
               alpha=0.9, label='on-line', zorder=3)
        ax.errorbar(x - w / 2, o_p50,
                    yerr=[[o_p50[i] - o_lo[i] for i in range(2)],
                          [o_hi[i] - o_p50[i] for i in range(2)]],
                    fmt='none', ecolor='k', elinewidth=1.0, capsize=4, zorder=4)
        ax.errorbar(x + w / 2, n_p50,
                    yerr=[[n_p50[i] - n_lo[i] for i in range(2)],
                          [n_hi[i] - n_p50[i] for i in range(2)]],
                    fmt='none', ecolor='k', elinewidth=1.0, capsize=4, zorder=4)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8)
        ax.set_ylabel(ylabel, fontsize=9)
        ax.tick_params(axis='y', labelsize=8)
        ax.legend(fontsize=7.5, frameon=True, loc='upper left')
        allv = o_p50 + n_p50 + o_lo + n_lo + o_hi + n_hi
        ax.set_ylim(min(allv) * 0.7, max(allv) * 1.5)

    _pair_panel(ax_bl, 'est_att_rms_settle', 'est_att_rms_settle',
                'settle / max RMS  [arcsec]', None)
    _pair_panel(ax_br, 'est_att_max', 'est_att_max', 'settle / max RMS  [arcsec]', None)

    # broken-axis marks between left/right columns (echoes drift figure)
    d = 0.018
    kw = dict(transform=ax_tl.transAxes, color='k', clip_on=False, lw=0.9)
    ax_tl.plot((1 - d, 1 + d), (-d, +d), **kw)
    ax_tl.plot((1 - d, 1 + d), (1 - d, 1 + d), **kw)
    kw = dict(transform=ax_tr.transAxes, color='k', clip_on=False, lw=0.9)
    ax_tr.plot((-d * 0.3, +d * 0.3), (-d, +d), **kw)
    ax_tr.plot((-d * 0.3, +d * 0.3), (1 - d, 1 + d), **kw)
    kw = dict(transform=ax_bl.transAxes, color='k', clip_on=False, lw=0.9)
    ax_bl.plot((1 - d, 1 + d), (-d, +d), **kw)
    ax_bl.plot((1 - d, 1 + d), (1 - d, 1 + d), **kw)
    kw = dict(transform=ax_br.transAxes, color='k', clip_on=False, lw=0.9)
    ax_br.plot((-d * 0.3, +d * 0.3), (-d, +d), **kw)
    ax_br.plot((-d * 0.3, +d * 0.3), (1 - d, 1 + d), **kw)

    # track-phase scorecard (bottom-right), mirrors drift figure text box
    tr = payload['ratio_track_p50']
    sr = payload['ratio_settle_p50']
    mr = payload['ratio_max_p50']
    txt = ('track RMS p50\n'
           'off-line  %6.2f''\n'
           'on-line   %6.2f''  (%.3f x)\n'
           'settle p50\n'
           'off-line  %6.2f''\n'
           'on-line   %6.2f''  (%.3f x)\n'
           'max p50\n'
           'off-line  %6.2f''\n'
           'on-line   %6.2f''  (%.3f x)'
           % (off['est_att_rms_track']['p50'],
              on['est_att_rms_track']['p50'], tr,
              off['est_att_rms_settle']['p50'],
              on['est_att_rms_settle']['p50'], sr,
              off['est_att_max']['p50'],
              on['est_att_max']['p50'], mr))
    ax_br.text(0.012, 0.97, txt, transform=ax_br.transAxes, ha='left',
               va='top', fontsize=7.6, family='monospace',
               bbox=dict(facecolor='white', alpha=0.85, edgecolor='0.7',
                         pad=3.0))

    handles, hlabels = ax_bl.get_legend_handles_labels()
    nf_line = ax_tl.get_lines()
    if nf_line:
        handles.append(nf_line[-1])
        hlabels.append('Terma T1 $1\\sigma$ noise floor (%.2f$^{\\prime\\prime}$)'
                       % _noise_floor_arcsec())
    fig.legend(handles, hlabels, loc='upper center', ncol=3, fontsize=8.5,
               frameon=True, bbox_to_anchor=(0.5, 0.972))

    n_relax = np.mean(payload['relaunches_per_run'])
    n_chg = np.mean(payload['changes_per_run'])
    fig.suptitle('On-line vs off-line QRAUKF, %s configuration (Terma T1 + '
                 'Safran STIM277H): mission Monte Carlo, N=%d, seed=%d, '
                 '%.1f relaunch%s/run, %.1f param change%s/run'
                 % (vlabel, int(payload['N']), int(payload['seed']),
                    n_relax, '' if n_relax == 1 else 'es',
                    n_chg, '' if n_chg == 1 else 's'),
                 y=0.998, fontsize=11)

    fig.savefig(out_png, dpi=200)
    plt.close(fig)


def main():
    mc_path = os.path.join(RESULTS, 'online_mission_N1000.json')
    mc = load_mc(mc_path)
    os.makedirs(FIG_DIR, exist_ok=True)
    os.makedirs(RESULTS, exist_ok=True)

    for variant in ('imu', 'actuator', 'hybrid'):
        payload = build_payload(variant, mc[variant])
        stem = 'fig_online_offline_%s_mission_mc' % variant
        png = os.path.join(FIG_DIR, stem + '.png')
        js = os.path.join(RESULTS, stem + '.json')
        make_figure(png, payload)
        with open(js, 'w') as f:
            json.dump(payload, f, indent=2, allow_nan=True)
        print('written:', png)
        print('written:', js)


if __name__ == '__main__':
    main()
