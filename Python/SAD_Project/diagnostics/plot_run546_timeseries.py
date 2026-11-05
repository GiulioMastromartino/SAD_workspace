"""Plot per-timestep absolute error for run #546: off-line WP5 optimum vs
on-line QRAUKF estimation, same seed/config.  Reuses the series already saved
in results_opt/compare_offline_online_run546_actuator.json so no re-run is
needed.  Writes Report/Figures/fig_online_offline_actuator_mission_mc.png.
"""
import json
import os

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
RESULTS = os.path.join(ROOT, 'results_opt')
FIG_DIR = os.path.abspath(os.path.join(ROOT, '..', '..', 'Report', 'Figures'))

DEG_TO_ARCSEC = 3600.0
MISSION_GATE_ARCSEC = 1.0 * DEG_TO_ARCSEC


def main():
    from SAD_Project.core import config as C  # noqa: E402
    floor = float(C.TERMA_STAR_SIGMA_STATIC) * (180.0 / np.pi) * DEG_TO_ARCSEC

    src = os.path.join(RESULTS, 'compare_offline_online_run546_actuator.json')
    with open(src) as f:
        d = json.load(f)

    off = d['series']['offline']
    on = d['series']['online']
    t_off = np.asarray(off['t']); e_off = np.asarray(off['error_arcsec'])
    t_on = np.asarray(on['t']); e_on = np.asarray(on['error_arcsec'])

    o = d['offline']; n = d['online']
    t_det = o['detumble_settle_s']; t_slew = o['slew_settle_s']
    t_split = 10.0
    t_end = max(float(t_off[-1]), float(t_on[-1]))

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import LogLocator, NullFormatter

    fig = plt.figure(figsize=(11.5, 7.0))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.0, 3.4],
                          hspace=0.08, wspace=0.06,
                          left=0.085, right=0.985, top=0.86, bottom=0.10)
    ax0l = fig.add_subplot(gs[0, 0]); ax0r = fig.add_subplot(gs[0, 1], sharey=ax0l)
    ax1l = fig.add_subplot(gs[1, 0], sharex=ax0l)
    ax1r = fig.add_subplot(gs[1, 1], sharex=ax0r, sharey=ax1l)

    phases = [(0.0, t_det, 'detumble', '#e8f0fe'),
              (t_det, t_slew, 'slew', '#fff4e5'),
              (t_slew, t_split, 'track', '#e9f7ef')]

    def _style(ax, left):
        for a, b, _, color in phases:
            if left:
                ax.axvspan(a, b, color=color, zorder=0, linewidth=0)
        for a in (t_det, t_slew):
            if left:
                ax.axvline(a, color='0.65', lw=0.8, ls='--', zorder=1)
        ax.grid(True, which='major', alpha=0.30)
        ax.grid(True, which='minor', alpha=0.12)
        ax.set_yscale('log')
        ax.yaxis.set_major_locator(LogLocator(base=10.0))
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.tick_params(labelleft=left)

    _style(ax0l, True); _style(ax0r, False); _style(ax1l, True); _style(ax1r, False)

    for ax in (ax0l, ax0r):
        ax.plot(t_off, np.maximum(e_off, 1e-3), color='#1f77b4', lw=1.15,
                label='off-line WP5 optimum (run %d)' % d['run_index'])
        ax.plot(t_on, np.maximum(e_on, 1e-3), color='#d94801', lw=1.15,
                label='on-line QRAUKF (run %d)' % d['run_index'])
        ax.axhline(MISSION_GATE_ARCSEC, color='k', lw=0.9, ls=':',
                   label='1$^\\circ$ mission gate (3600$^{\\prime\\prime}$)')
        ax.axhline(floor, color='0.25', lw=1.0, ls='--',
                   label='Terma T1 $1\\sigma$ noise floor (%.2f$^{\\prime\\prime}$)' % floor)
    for ax in (ax1l, ax1r):
        e_off_n = e_off / max(float(np.nanmax(e_off)), 1e-12)
        e_on_n = e_on / max(float(np.nanmax(e_on)), 1e-12)
        ax.plot(t_off, np.maximum(e_off_n, 1e-6), color='#1f77b4', lw=1.05)
        ax.plot(t_on, np.maximum(e_on_n, 1e-6), color='#d94801', lw=1.05)
        ax.axhline(1.0, color='k', lw=0.9, ls=':')

    ax0l.set_xlim(0.0, t_split); ax0r.set_xlim(t_split, t_end)
    ax1l.set_ylim(1e-3, 2.0)

    lo = min(float(np.nanmin(e_off)), float(np.nanmin(e_on)), floor * 0.6)
    hi = max(float(np.nanmax(e_off)), float(np.nanmax(e_on)),
             MISSION_GATE_ARCSEC * 1.3)
    ylo = 10.0 ** np.floor(np.log10(max(lo * 0.6, 1e-3)))
    ax0l.set_ylim(ylo, hi * 1.35)

    ax0l.set_ylabel('absolute error vs truth  [arcsec]')
    ax1l.set_ylabel('normalised error  [$e/\\max e$]')
    ax1l.set_xlabel('time since launcher separation  [s]')
    ax0l.set_title('settle phase', fontsize=9, color='0.35', pad=4)
    ax0r.set_title('track phase (Sun-hold)', fontsize=9, color='0.35', pad=4)

    ytxt = 0.94
    for a, b, label, _ in phases:
        if b - a > 0.6:
            ax0l.text(0.5 * (a + b), ytxt, label,
                      transform=ax0l.get_xaxis_transform(),
                      ha='center', va='top', fontsize=7.5, color='0.35',
                      bbox=dict(facecolor='white', alpha=0.75,
                                edgecolor='none', pad=1.0))

    dmark = .018
    kw = dict(transform=ax0l.transAxes, color='k', clip_on=False, lw=0.9)
    ax0l.plot((1 - dmark, 1 + dmark), (-dmark, +dmark), **kw)
    ax0l.plot((1 - dmark, 1 + dmark), (1 - dmark, 1 + dmark), **kw)
    kw = dict(transform=ax0r.transAxes, color='k', clip_on=False, lw=0.9)
    ax0r.plot((-dmark * 0.3, +dmark * 0.3), (-dmark, +dmark), **kw)
    ax0r.plot((-dmark * 0.3, +dmark * 0.3), (1 - dmark, 1 + dmark), **kw)

    r_off = _rms(e_off[t_off >= t_slew])
    r_on = _rms(e_on[t_on >= t_slew])
    txt = ('track RMS\n'
           'off-line  %6.2f$^{\\prime\\prime}$\n'
           'on-line   %6.2f$^{\\prime\\prime}$  (%.3f$\\times$)\n'
           'max err\n'
           'off-line  %6.1f$^{\\prime\\prime}$\n'
           'on-line   %6.1f$^{\\prime\\prime}$'
           % (r_off, r_on, (r_on / r_off if r_off else float('nan')),
              o['max_arcsec'], n['max_arcsec']))
    ax1r.text(0.012, 0.97, txt, transform=ax1r.transAxes, ha='left',
              va='top', fontsize=7.6, family='monospace',
              bbox=dict(facecolor='white', alpha=0.85, edgecolor='0.7',
                        pad=3.0))

    handles, hlabels = ax0l.get_legend_handles_labels()
    fig.legend(handles, hlabels, loc='upper center', ncol=3, fontsize=8.5,
               frameon=True, bbox_to_anchor=(0.5, 0.945))
    fig.suptitle('Run #%d, %s configuration (Terma T1 + Safran STIM277H): '
                 'absolute error vs truth at each timestep — off-line WP5 '
                 'optimum vs on-line QRAUKF, seed %d'
                 % (d['run_index'], d['variant'], d['seed']),
                 y=0.995, fontsize=12)

    os.makedirs(FIG_DIR, exist_ok=True)
    out = os.path.join(FIG_DIR, 'fig_online_offline_actuator_mission_mc.png')
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print('written:', out)


def _rms(a):
    a = np.asarray(a, dtype=float)
    a = a[np.isfinite(a)]
    return float(np.sqrt(np.mean(a * a))) if a.size else float('nan')


if __name__ == '__main__':
    main()
