"""On-line vs off-line QRAUKF figure, in the style of the golden-run panels.

``make_golden_run.py`` compares the UKF with the shipped QRAUKF on the mission
batch.  This script compares the *on-line* QRAUKF loop with the same filter
held at its off-line optimum, which is the QRAUKF-002 question.  The on-line
loop only runs in the estimator kernel (it needs a recorded sensor stream to
replay), so the rig here is the kernel, not the mission batch: 600 s at 10 Hz
with truth recorded, common random numbers across the three curves.

Three curves:

  * **off-line** -- ``qraukf_params.TUNED``, the shipped preset, never changes.
  * **on-line**  -- ``OnlineQraUkf``, relaunching at horizon ends and on NIS
    gate trips.  The small triangles mark the relaunches that actually moved
    theta.
  * **off-line oracle** -- the CMA-ES optimum found with truth in hand on the
    same scenario (read from the WP5 bench JSON when it exists).  This is the
    ceiling, not something a flight filter can do.

Usage (from ``Python/``)::

    env/bin/python3.11 -m SAD_Project.diagnostics.make_online_offline \
        --variant hybrid --scenario drift --drift 3.0

    # all three variants at once
    env/bin/python3.11 -m SAD_Project.diagnostics.make_online_offline --all
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'python'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import sad_py
from SAD_Project.core import config as C
from SAD_Project.optimization.est_kernel_optimizer import make_batch_params
from SAD_Project.optimization.online_qraukf_bench import (
    _oracle, _run_online, _scenario_options, _stream)
from SAD_Project.optimization.qraukf_params import space, tuned_theta

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
RESULTS = os.path.join(ROOT, 'results_opt')
FIG_DIR = os.path.abspath(os.path.join(ROOT, '..', '..', 'Report', 'Figures'))

DEG_TO_ARCSEC = 3600.0
MISSION_GATE_ARCSEC = 1.0 * DEG_TO_ARCSEC      # 1 deg settle gate

# colours follow the golden-run figure: blue for the reference, orange for the
# QRAUKF family, green for the ceiling.
COLOURS = {
    'offline': '#1f77b4',
    'online': '#d94801',
    'oracle': '#2ca02c',
}


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------
def _bench_json(variant, scenario):
    path = os.path.join(RESULTS, 'online_bench_%s_%s.json'
                        % (variant, scenario))
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return None


def _oracle_theta(variant, scenario, sensors, duration, dt, drift,
                  anomaly_at, anomaly_duration, anomaly_scale, seed,
                  generations, popsize, N, trust_region):
    """Reuse the WP5 oracle if it is on disk, otherwise run it now."""
    bench = _bench_json(variant, scenario)
    names, _, _ = space(variant)
    if bench is not None and 'oracle_params' in bench:
        return np.array([bench['oracle_params'][n] for n in names], float), \
            'reused from online_bench_%s_%s.json' % (variant, scenario)
    opt = _scenario_options(scenario, drift, anomaly_at, anomaly_scale,
                            anomaly_duration=anomaly_duration,
                            duration=duration, dt=dt, record_history=False)
    theta = _oracle(variant, sensors, opt, seed, generations, popsize, N,
                    trust_region)
    return theta, 'recomputed (%d generations)' % generations


def collect(variant='hybrid', scenario='drift', drift=3.0, anomaly_at=300.0,
            anomaly_duration=60.0, anomaly_scale=1.0, duration=600.0,
            dt=0.1, seed=42, sensors='realistic', horizon=2500, popsize=6,
            N=2, oracle_generations=12, oracle_N=2, trust_region=2.0):
    """Run the three configurations on one common-random-number stream."""
    opt = _scenario_options(scenario, drift, anomaly_at, anomaly_scale,
                            anomaly_duration=anomaly_duration,
                            duration=duration, dt=dt, record_history=True)

    # 1. off-line: the shipped preset, fixed for the whole run.  Its history is
    #    also the sensor stream the on-line loop replays.
    bp = make_batch_params(tuned_theta(variant), 'qraukf', variant, sensors)
    res_off = sad_py.run_estimator_kernel(1, seed, bp, opt)
    stream = _stream(res_off)

    # 2. on-line: same stream, theta moves at relaunch points.
    loop, err_on = _run_online(stream, variant, dt, {
        'horizon': int(horizon), 'popsize': int(popsize), 'seed': int(seed),
        'trust_region': float(trust_region)})

    # 3. off-line oracle: truth-scored CMA-ES optimum on the same scenario.
    theta_or, oracle_src = _oracle_theta(
        variant, scenario, sensors, duration, dt, drift, anomaly_at,
        anomaly_duration, anomaly_scale, seed, oracle_generations, popsize,
        oracle_N, trust_region)
    bp_or = make_batch_params(theta_or, 'qraukf', variant, sensors)
    res_or = sad_py.run_estimator_kernel(1, seed, bp_or, opt)

    t = stream['t']
    series = {
        'offline': np.asarray(res_off['hist_err_deg'], float),
        'online': np.asarray(err_on, float),
        'oracle': np.asarray(res_or['hist_err_deg'], float),
    }

    # Relaunches that actually moved theta.  The tuner records no wall-clock
    # time: a horizon relaunch fires after `horizon` fused updates, which at a
    # fixed dt is `horizon * dt` seconds after the previous one.
    marks = [float(min(n * horizon * dt, t[-1]))
             for n, h in enumerate(loop.tuner.history, start=1)
             if h.get('changed')]

    return {
        't': t,
        'series': series,
        'phase': stream['phase'],
        'marks': marks,
        'relaunches': loop.tuner.history,
        'fallbacks': loop.fallbacks,
        'j_norm': loop.tuner.j_norm,
        'online_params': dict(zip(space(variant)[0],
                                  [float(x) for x in loop.tuner.best_theta])),
        'oracle_params': dict(zip(space(variant)[0],
                                  [float(x) for x in theta_or])),
        'oracle_source': oracle_src,
        'variant': variant,
        'scenario': scenario,
        'drift': float(drift),
        'duration': float(duration),
        'seed': int(seed),
        'sensors': sensors,
    }


# ---------------------------------------------------------------------------
# figure
# ---------------------------------------------------------------------------
def _rms(a):
    a = np.asarray(a, float)
    a = a[np.isfinite(a)]
    return float(np.sqrt(np.mean(a ** 2))) if a.size else float('nan')


def make_figure(out_png, data):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import LogLocator, NullFormatter

    t = data['t']
    e = data['series']
    variant = data['variant']
    vlabel = {'hybrid': 'hybrid', 'actuator': 'actuator', 'imu': 'IMU'}[variant]
    sensor_label = (' (Terma T1 + Safran STIM277H)'
                    if data['sensors'] == 'realistic' else '')
    sigma_rad = (C.TERMA_STAR_SIGMA_STATIC if data['sensors'] == 'realistic'
                 else C.STAR_SIGMA)
    floor_arcsec = sigma_rad * (180.0 / np.pi) * DEG_TO_ARCSEC

    # phase boundaries straight from the recorded truth phases
    ph = np.asarray(data['phase'], int)
    t_det = float(t[int(np.argmax(ph >= 1))]) if np.any(ph >= 1) else 0.0
    t_slew = float(t[int(np.argmax(ph >= 2))]) if np.any(ph >= 2) else t_det
    t_split = t_slew
    t_end = float(t[-1])

    labels = {
        'offline': 'off-line QRAUKF (TUNED preset, fixed)',
        'online': 'on-line QRAUKF (%s objective)' % data['j_norm'].upper(),
        'oracle': 'off-line oracle (truth-scored ceiling)',
    }

    fig = plt.figure(figsize=(11.5, 7.0))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.0, 3.4],
                          hspace=0.08, wspace=0.06,
                          left=0.085, right=0.985, top=0.845, bottom=0.10)
    ax0l = fig.add_subplot(gs[0, 0])
    ax0r = fig.add_subplot(gs[0, 1], sharey=ax0l)
    ax1l = fig.add_subplot(gs[1, 0], sharex=ax0l)
    ax1r = fig.add_subplot(gs[1, 1], sharex=ax0r, sharey=ax1l)

    phases = [
        (0.0, t_det, 'detumble', '#e8f0fe'),
        (t_det, t_slew, 'slew', '#fff4e5'),
    ]

    maxima = {k: max(float(np.nanmax(v)), 1e-12) for k, v in e.items()}

    def _style(ax, left):
        for a, b, _, color in phases:
            if left:
                ax.axvspan(a, b, color=color, zorder=0, linewidth=0)
        if not left:
            ax.axvspan(t_split, t_end, color='#e9f7ef', zorder=0,
                       linewidth=0)
        for a in (t_det, t_slew):
            if left:
                ax.axvline(a, color='0.65', lw=0.8, ls='--', zorder=1)
        ax.grid(True, which='major', alpha=0.30)
        ax.grid(True, which='minor', alpha=0.12)
        ax.set_yscale('log')
        ax.yaxis.set_major_locator(LogLocator(base=10.0))
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.tick_params(labelleft=left)

    for ax, left in ((ax0l, True), (ax0r, False),
                     (ax1l, True), (ax1r, False)):
        _style(ax, left)

    # The three curves coincide wherever the on-line loop does not move theta,
    # so the reference is drawn wide and translucent and the two movers are
    # thin on top -- otherwise the last one plotted hides the others.
    style = {
        'offline': dict(lw=2.8, alpha=0.45, zorder=2),
        'oracle': dict(lw=0.9, alpha=0.90, ls='--', zorder=3),
        'online': dict(lw=0.8, alpha=0.95, ls='-', zorder=4),
    }
    order = ('offline', 'oracle', 'online')
    for ax in (ax0l, ax0r):
        for k in order:
            ax.plot(t, np.maximum(e[k], 1e-3), color=COLOURS[k],
                    label=labels[k], **style[k])
        ax.axhline(MISSION_GATE_ARCSEC, color='k', lw=0.9, ls=':',
                   label='1$^\\circ$ mission gate (3600$^{\\prime\\prime}$)')
        ax.axhline(floor_arcsec, color='0.35', lw=1.0, ls='-.',
                   label='Terma T1 $1\\sigma$ floor (%.2f$^{\\prime\\prime}$)'
                         % floor_arcsec)
    for ax in (ax1l, ax1r):
        for k in order:
            ax.plot(t, np.maximum(e[k] / maxima[k], 1e-6),
                    color=COLOURS[k], **style[k])
        ax.axhline(1.0, color='k', lw=0.9, ls=':')

    # relaunches that moved theta
    ymark = 0.985
    for m in data['marks']:
        if t_split < m < t_end:
            ax0r.axvline(m, color=COLOURS['online'], lw=0.9, ls='--',
                         alpha=0.55, zorder=1)
            ax1r.axvline(m, color=COLOURS['online'], lw=0.9, ls='--',
                         alpha=0.55, zorder=1)
            ax0r.plot([m], [ymark], marker='v', ms=5,
                      color=COLOURS['online'], transform=ax0r.get_xaxis_transform(),
                      clip_on=False, zorder=5)

    ax0l.set_xlim(0.0, t_split)
    ax0r.set_xlim(t_split, t_end)
    ax1l.set_ylim(1e-3, 2.0)

    lo = min(min(float(np.nanmin(v)) for v in e.values()),
             floor_arcsec * 0.6)
    hi = max(max(float(np.nanmax(v)) for v in e.values()),
             MISSION_GATE_ARCSEC * 1.3)
    ax0l.set_ylim(10.0 ** np.floor(np.log10(max(lo * 0.6, 1e-3))), hi * 1.35)

    ax0l.set_ylabel('absolute error vs truth  [arcsec]')
    ax1l.set_ylabel('normalised error  [$e/\\max e$]')
    ax1l.set_xlabel('time since launcher separation  [s]')
    ax0l.set_title('settle phase', fontsize=9, color='0.35', pad=4)
    ax0r.set_title('track phase (tracker drift ramps to %g$\\times$)'
                   % data['drift'], fontsize=9, color='0.35', pad=4)

    for a, b, label, _ in phases:
        if b - a > 0.02 * t_split:
            ax0l.text(0.5 * (a + b), 0.94, label,
                      transform=ax0l.get_xaxis_transform(),
                      ha='center', va='top', fontsize=7.5, color='0.35',
                      bbox=dict(facecolor='white', alpha=0.75,
                                edgecolor='none', pad=1.0))

    # broken-axis marks
    d = .018
    kw = dict(transform=ax0l.transAxes, color='k', clip_on=False, lw=0.9)
    ax0l.plot((1 - d, 1 + d), (-d, +d), **kw)
    ax0l.plot((1 - d, 1 + d), (1 - d, 1 + d), **kw)
    kw = dict(transform=ax0r.transAxes, color='k', clip_on=False, lw=0.9)
    ax0r.plot((-d * 0.3, +d * 0.3), (-d, +d), **kw)
    ax0r.plot((-d * 0.3, +d * 0.3), (1 - d, 1 + d), **kw)

    # track-phase scorecard
    track = ph == 2
    r_off = _rms(e['offline'][track]) * DEG_TO_ARCSEC
    r_on = _rms(e['online'][track]) * DEG_TO_ARCSEC
    r_or = _rms(e['oracle'][track]) * DEG_TO_ARCSEC
    txt = ('track RMS\n'
           'off-line  %6.2f$^{\\prime\\prime}$\n'
           'on-line   %6.2f$^{\\prime\\prime}$  (%.3f$\\times$)\n'
           'oracle    %6.2f$^{\\prime\\prime}$  (%.3f$\\times$)'
           % (r_off, r_on, r_on / r_off, r_or, r_or / r_off))
    ax1r.text(0.012, 0.97, txt, transform=ax1r.transAxes, ha='left',
              va='top', fontsize=7.6, family='monospace',
              bbox=dict(facecolor='white', alpha=0.85, edgecolor='0.7',
                        pad=3.0))

    handles, hlabels = ax0l.get_legend_handles_labels()
    fig.legend(handles, hlabels, loc='upper center', ncol=3, fontsize=8.5,
               frameon=True, bbox_to_anchor=(0.5, 0.972))
    fig.suptitle('On-line vs off-line QRAUKF, %s configuration%s: %s, '
                 '%d relaunch%s, %d s at 10 Hz'
                 % (vlabel, sensor_label, data['scenario'],
                    len(data['relaunches']),
                    '' if len(data['relaunches']) == 1 else 'es',
                    int(data['duration'])), y=0.998, fontsize=12)

    fig.savefig(out_png, dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--variant', choices=('hybrid', 'actuator', 'imu'),
                    default='hybrid')
    ap.add_argument('--all', action='store_true',
                    help='one figure per variant')
    ap.add_argument('--scenario',
                    choices=('nominal', 'drift', 'anomaly', 'both'),
                    default='drift')
    ap.add_argument('--drift', type=float, default=3.0)
    ap.add_argument('--anomaly-at', type=float, default=300.0)
    ap.add_argument('--anomaly-duration', type=float, default=60.0)
    ap.add_argument('--anomaly-scale', type=float, default=1.0)
    ap.add_argument('--duration', type=float, default=600.0)
    ap.add_argument('--dt', type=float, default=0.1)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--sensors', choices=('realistic', 'basilisk'),
                    default='realistic')
    ap.add_argument('--horizon', type=int, default=2500)
    ap.add_argument('--popsize', type=int, default=6)
    ap.add_argument('--N', type=int, default=2)
    ap.add_argument('--oracle-generations', type=int, default=12)
    ap.add_argument('--oracle-N', type=int, default=2)
    ap.add_argument('--trust-region', type=float, default=2.0)
    ap.add_argument('--fig-dir', default='')
    ap.add_argument('--json-dir', default='')
    args = ap.parse_args()

    fig_dir = args.fig_dir or FIG_DIR
    json_dir = args.json_dir or RESULTS
    os.makedirs(fig_dir, exist_ok=True)
    os.makedirs(json_dir, exist_ok=True)

    variants = (('imu', 'actuator', 'hybrid') if args.all else (args.variant,))
    for variant in variants:
        print('collecting %s / %s ...' % (variant, args.scenario), flush=True)
        data = collect(
            variant=variant, scenario=args.scenario, drift=args.drift,
            anomaly_at=args.anomaly_at, anomaly_duration=args.anomaly_duration,
            anomaly_scale=args.anomaly_scale, duration=args.duration,
            dt=args.dt, seed=args.seed, sensors=args.sensors,
            horizon=args.horizon, popsize=args.popsize, N=args.N,
            oracle_generations=args.oracle_generations, oracle_N=args.oracle_N,
            trust_region=args.trust_region)

        stem = 'fig_online_offline_%s_%s' % (variant, args.scenario)
        png = os.path.join(fig_dir, stem + '.png')
        js = os.path.join(json_dir, stem + '.json')
        make_figure(png, data)

        payload = {
            'variant': variant, 'scenario': args.scenario,
            'drift': data['drift'], 'duration': data['duration'],
            'seed': data['seed'], 'sensors': data['sensors'],
            'j_norm': data['j_norm'],
            'oracle_source': data['oracle_source'],
            'online_params': data['online_params'],
            'oracle_params': data['oracle_params'],
            'relaunches': data['relaunches'],
            'fallbacks': data['fallbacks'],
            'track_rms_arcsec': {
                'offline': _rms(data['series']['offline'][data['phase'] == 2])
                * DEG_TO_ARCSEC,
                'online': _rms(data['series']['online'][data['phase'] == 2])
                * DEG_TO_ARCSEC,
                'oracle': _rms(data['series']['oracle'][data['phase'] == 2])
                * DEG_TO_ARCSEC,
            },
        }
        with open(js, 'w') as f:
            json.dump(payload, f, indent=2, allow_nan=True)
        print('written:', png)
        print('written:', js)


if __name__ == '__main__':
    main()
