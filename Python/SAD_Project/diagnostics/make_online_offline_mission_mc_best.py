"""Mission Monte Carlo on-line vs off-line figures.

Mirrors ``diagnostics/make_online_offline.py`` (2x2 broken-axis layout, same
colours/fonts/scorecard) but for a single best-seed mission run re-captured with
per-update history, comparing off-line preset vs on-line tuning loop.

Reads ``results_opt/mission_mc_<variant>_best.json`` (produced by
``collect_mission_mc_best.py``) and writes:

* ``Report/Figures/fig_online_offline_<variant>_mission_mc.png``
* ``results_opt/fig_online_offline_<variant>_mission_mc.json``
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
PYTHON = os.path.join(ROOT, 'python')
sys.path.insert(0, PYTHON)
sys.path.insert(0, ROOT)
from SAD_Project.core import config as C  # noqa: E402

RESULTS = os.path.join(ROOT, 'results_opt')
FIG_DIR = os.path.abspath(os.path.join(ROOT, '..', '..', 'Report', 'Figures'))

DEG_TO_ARCSEC = 3600.0

# Settle/detumble+slew budget (BatchParams.TS).  The mission batch does not
# record per-step phase, so the settle/track split is drawn here.
TS_SETTLE_S = 300.0

COLOURS = {
    'offline': '#1f77b4',
    'online': '#d94801',
}
VARLABEL = {'imu': 'IMU', 'actuator': 'actuator', 'hybrid': 'hybrid'}


def load_best(variant):
    path = os.path.join(RESULTS, 'mission_mc_%s_best.json' % variant)
    with open(path) as f:
        return json.load(f)


def _rms(a):
    a = np.asarray(a, float)
    a = a[np.isfinite(a)]
    return float(np.sqrt(np.mean(a ** 2))) if a.size else float('nan')


def make_figure(out_png, out_js, variant, data):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import LogLocator, NullFormatter

    t = np.asarray(data['offline']['hist_t'], float)
    e_off = np.asarray(data['offline']['hist_est_err_deg'], float)
    e_on = np.asarray(data['online']['hist_est_err_deg'], float)

    # settle / track split at the settle budget (mission batch records no phase)
    t_split = TS_SETTLE_S

    t_end = float(t[-1])
    sigma_rad = C.TERMA_STAR_SIGMA_STATIC
    floor_arcsec = sigma_rad * (180.0 / np.pi) * DEG_TO_ARCSEC

    fig = plt.figure(figsize=(11.5, 7.0))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.0, 3.4],
                          hspace=0.10, wspace=0.07,
                          left=0.085, right=0.985, top=0.845, bottom=0.10)
    ax0l = fig.add_subplot(gs[0, 0])   # settle absolute
    ax0r = fig.add_subplot(gs[0, 1], sharey=ax0l)  # track absolute
    ax1l = fig.add_subplot(gs[1, 0], sharex=ax0l)  # settle normalised
    ax1r = fig.add_subplot(gs[1, 1], sharex=ax0r, sharey=ax1l)  # track normalised

    for ax in (ax0l, ax0r, ax1l, ax1r):
        ax.grid(True, which='major', alpha=0.30)
        ax.grid(True, which='minor', alpha=0.12)
        ax.set_yscale('log')
        ax.yaxis.set_major_locator(LogLocator(base=10.0))
        ax.yaxis.set_minor_formatter(NullFormatter())

    def _style(ax, left, right_end):
        ax.axvspan(0.0, right_end, color='#e8f0fe', zorder=0, linewidth=0)
        if not left:
            ax.axvspan(t_split, t_end, color='#e9f7ef', zorder=0, linewidth=0)
        if left:
            ax.axvline(t_split, color='0.65', lw=0.8, ls='--', zorder=1)
        ax.tick_params(labelleft=left)

    for ax, left in ((ax0l, True), (ax0r, False),
                     (ax1l, True), (ax1r, False)):
        _style(ax, left, t_split if left else t_end)

    style = {
        'offline': dict(lw=2.8, alpha=0.45, zorder=2),
        'online': dict(lw=0.8, alpha=0.95, ls='-', zorder=4),
    }
    for ax in (ax0l, ax0r):
        ax.plot(t, np.maximum(e_off, 1e-3), color=COLOURS['offline'],
                label='off-line QRAUKF (TUNED preset, fixed)', **style['offline'])
        ax.plot(t, np.maximum(e_on, 1e-3), color=COLOURS['online'],
                label='on-line QRAUKF (NLL objective)', **style['online'])
        ax.axhline(3600.0, color='k', lw=0.9, ls=':',
                   label='1\u00b0 mission gate (3600\u2032\u2032)')
        ax.axhline(floor_arcsec, color='0.35', lw=1.0, ls='-.',
                   label='Terma T1 1\u03c3 floor (%.2f\u2032\u2032)' % floor_arcsec)
    for ax in (ax1l, ax1r):
        maxima = max(float(np.nanmax(e_off)), float(np.nanmax(e_on)), 1e-12)
        ax.plot(t, np.maximum(e_off / maxima, 1e-6),
                color=COLOURS['offline'], **style['offline'])
        ax.plot(t, np.maximum(e_on / maxima, 1e-6),
                color=COLOURS['online'], **style['online'])
        ax.axhline(1.0, color='k', lw=0.9, ls=':')

    # track-phase best-run marks not applicable (single run); use vertical split line only
    ax0l.set_xlim(0.0, t_split)
    ax0r.set_xlim(t_split, t_end)
    ax1l.set_ylim(1e-3, 2.0)

    lo = min(min(float(np.nanmin(e_off)), float(np.nanmin(e_on))),
             floor_arcsec * 0.6)
    hi = max(max(float(np.nanmax(e_off)), float(np.nanmax(e_on))),
             3600.0 * 1.3)
    ax0l.set_ylim(10.0 ** np.floor(np.log10(max(lo * 0.6, 1e-3))), hi * 1.35)

    ax0l.set_ylabel('absolute error vs truth  [arcsec]')
    ax1l.set_ylabel('normalised error  [$e/\\max e$]')
    ax1l.set_xlabel('time since launcher separation  [s]')
    ax0l.set_title('settle phase', fontsize=9, color='0.35', pad=4)
    ax0r.set_title('track phase  (settle/track split at %g s)' % t_split,
                   fontsize=9, color='0.35', pad=4)

    # scorecard (authoritative C++ KPIs, not a hist recompute with a guessed split)
    off_k = data['offline']
    on_k = data['online']
    r_off_track = off_k['est_att_rms_track'] * DEG_TO_ARCSEC
    r_on_track = on_k['est_att_rms_track'] * DEG_TO_ARCSEC
    r_off_settle = off_k['est_att_rms_settle'] * DEG_TO_ARCSEC
    r_on_settle = on_k['est_att_rms_settle'] * DEG_TO_ARCSEC
    r_off_max = off_k['est_att_max'] * DEG_TO_ARCSEC
    r_on_max = on_k['est_att_max'] * DEG_TO_ARCSEC
    txt = ('track RMS (best run %d)\n'
           'off-line  %6.2f\u2032\u2032\n'
           'on-line   %6.2f\u2032\u2032  (%.3f x)\n'
           'settle RMS\n'
           'off-line  %6.2f\u2032\u2032\n'
           'on-line   %6.2f\u2032\u2032\n'
           'max RMS\n'
           'off-line  %6.2f\u2032\u2032\n'
           'on-line   %6.2f\u2032\u2032'
           % (data['best_run_index'],
              r_off_track, r_on_track, r_on_track / max(r_off_track, 1e-12),
              r_off_settle, r_on_settle,
              r_off_max, r_on_max))
    ax1r.text(0.012, 0.97, txt, transform=ax1r.transAxes, ha='left',
              va='top', fontsize=7.6, family='monospace',
              bbox=dict(facecolor='white', alpha=0.85, edgecolor='0.7',
                        pad=3.0))

    # broken-axis marks
    d = 0.018
    kw = dict(transform=ax0l.transAxes, color='k', clip_on=False, lw=0.9)
    ax0l.plot((1 - d, 1 + d), (-d, +d), **kw)
    ax0l.plot((1 - d, 1 + d), (1 - d, 1 + d), **kw)
    kw = dict(transform=ax0r.transAxes, color='k', clip_on=False, lw=0.9)
    ax0r.plot((-d * 0.3, +d * 0.3), (-d, +d), **kw)
    ax0r.plot((-d * 0.3, +d * 0.3), (1 - d, 1 + d), **kw)
    kw = dict(transform=ax1l.transAxes, color='k', clip_on=False, lw=0.9)
    ax1l.plot((1 - d, 1 + d), (-d, +d), **kw)
    ax1l.plot((1 - d, 1 + d), (1 - d, 1 + d), **kw)
    kw = dict(transform=ax1r.transAxes, color='k', clip_on=False, lw=0.9)
    ax1r.plot((-d * 0.3, +d * 0.3), (-d, +d), **kw)
    ax1r.plot((-d * 0.3, +d * 0.3), (1 - d, 1 + d), **kw)

    handles, hlabels = ax0l.get_legend_handles_labels()
    fig.legend(handles, hlabels, loc='upper center', ncol=2, fontsize=8.5,
               frameon=True, bbox_to_anchor=(0.5, 0.972))

    vlabel = VARLABEL[variant]
    fig.suptitle('On-line vs off-line QRAUKF, %s configuration (Terma T1 + '
                 'Safran STIM277H): mission best run %d, seed=%d, '
                 'track_dt=1.0 s, %d history samples'
                 % (vlabel, data['best_run_index'], data['seed'],
                    len(data['offline']['hist_t'])),
                 y=0.998, fontsize=11)

    fig.savefig(out_png, dpi=200)
    plt.close(fig)

    payload = {
        'variant': variant,
        'scenario': 'mission_mc_best_run',
        'best_run_index': int(data['best_run_index']),
        'seed': int(data['seed']),
        'track_dt': 1.0,
        't_split_s': t_split,
        'track_rms_arcsec': {
            'offline': r_off_track,
            'online': r_on_track,
            'ratio_online_over_offline': r_on_track / max(r_off_track, 1e-12),
        },
        'settle_rms_arcsec': {
            'offline': r_off_settle,
            'online': r_on_settle,
        },
        'max_rms_arcsec': {
            'offline': r_off_max,
            'online': r_on_max,
        },
        'kpis_deg': {
            'offline': {
                'est_att_rms_track': data['offline']['est_att_rms_track'],
                'est_att_rms_settle': data['offline']['est_att_rms_settle'],
                'est_att_max': data['offline']['est_att_max'],
            },
            'online': {
                'est_att_rms_track': data['online']['est_att_rms_track'],
                'est_att_rms_settle': data['online']['est_att_rms_settle'],
                'est_att_max': data['online']['est_att_max'],
            },
        },
        'n_history_samples': int(len(data['offline']['hist_t'])),
    }
    with open(out_js, 'w') as f:
        json.dump(payload, f, indent=2, allow_nan=True)


def main():
    os.makedirs(FIG_DIR, exist_ok=True)
    os.makedirs(RESULTS, exist_ok=True)
    C.STAR_TRACKER_MODEL = 'terma'
    C.IMU_MODEL = 'safran'
    for variant in ('imu', 'actuator', 'hybrid'):
        print('figuring %s ...' % variant, flush=True)
        data = load_best(variant)
        stem = 'fig_online_offline_%s_mission_mc' % variant
        png = os.path.join(FIG_DIR, stem + '.png')
        js = os.path.join(RESULTS, stem + '.json')
        make_figure(png, js, variant, data)
        print('written:', png)
        print('written:', js)


if __name__ == '__main__':
    main()
