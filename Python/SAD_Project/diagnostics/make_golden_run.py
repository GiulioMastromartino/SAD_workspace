"""Golden-run extraction from the 1000-run Monte-Carlo campaigns.

For each filter (production UKF and QRAUKF) and each rate-source variant
(hybrid or actuator) the script

  1. runs the same 1000-run held-out batch used by the report
     (``seed = 100042``, common random numbers),
  2. selects the run with the smallest mission-wide worst-case attitude
     error (the "golden run"),
  3. re-runs the batch with history recording enabled for that run only and
     extracts the estimate-vs-truth time series,
  4. writes the data (JSON + NPZ) and the two-panel figure used in the
     report: absolute error in arcsec (log scale) and error normalised by the
     run maximum.

Two sensor sets are supported: the Basilisk defaults and the realistic
Terma T1 + Safran STIM277H pair.  The realistic case uses the fixed EST-001
UKF tuning and the variant-specific Terma-tuned QRAUKF optimum.

Usage (from Python/):
    env/bin/python3.11 -m SAD_Project.diagnostics.make_golden_run --variant hybrid
    env/bin/python3.11 -m SAD_Project.diagnostics.make_golden_run --variant actuator --sensors realistic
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
from SAD_Project.optimization.objective import build_batch_params
from SAD_Project.optimization.params import DEFAULTS
from SAD_Project.optimization.qraukf_optimizer import apply_theta
from SAD_Project.optimization.qraukf_params import (space, tuned_theta,
                                                    VARIANT_CODE)

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
RESULTS = os.path.join(ROOT, 'results_opt')
FIG_DIR = os.path.abspath(os.path.join(ROOT, '..', '..', 'Report', 'Figures'))

SEED = 100042          # same validation seed as the 1000-run report tables
N_RUNS = 1000
VARIANT = 'hybrid'
SENSORS = 'default'
DEG_TO_ARCSEC = 3600.0
MISSION_GATE_ARCSEC = 1.0 * DEG_TO_ARCSEC  # 1 deg settle gate
# Star-tracker per-axis 1-sigma noise in arcsec (the attitude-error floor).
# Overwritten in main() from the selected sensor set.
BASELINE_ARCSEC = C.STAR_SIGMA * (180.0 / np.pi) * DEG_TO_ARCSEC


# ---------------------------------------------------------------------------
# filter configurations
# ---------------------------------------------------------------------------
def _load(name):
    with open(os.path.join(RESULTS, name)) as f:
        return json.load(f)


def _ukf_params():
    """UKF parameters for the selected sensor set.

    For the default sensors, ``diagnostics/check_qraukf.py`` uses the
    variant-specific ``est_result_<variant>.json`` optimum, which is the
    configuration behind the report.  For the realistic Terma/Safran set the
    report uses the fixed EST-001 tuning stored in ``core/config.py``;
    returning ``None`` lets ``build_batch_params`` apply it unchanged.
    """
    if SENSORS == 'realistic':
        return None
    return _load('est_result_%s.json' % VARIANT)['params']


def _qraukf_theta():
    """Shipped QRAUKF optimum for the selected sensor set.

    Default sensors use ``qraukf_params.TUNED[variant]`` (the point behind
    the baseline report tables).  Realistic sensors use the corresponding
    Terma-T1 CMA-ES optimum in
    ``results_opt/qraukf_result_<variant>_terma_<variant>.json``.
    """
    if SENSORS == 'realistic':
        d = _load('qraukf_result_%s_terma_%s.json' % (VARIANT, VARIANT))
        names, _, _ = space(VARIANT)
        return np.array([d['params'][n] for n in names], dtype=float)
    return tuned_theta(VARIANT)


def make_batch(qraukf=False, record_history=False, history_run=0):
    bp, _ = build_batch_params(np.array(DEFAULTS, float), disperse=True,
                               timing=False, estimator=True)
    bp.att_ukf = True
    bp.est_qraukf = bool(qraukf)
    bp.est_variant = VARIANT_CODE[VARIANT]
    if qraukf:
        apply_theta(bp, _qraukf_theta(), VARIANT)
    else:
        p = _ukf_params()
        if p is not None:
            bp.ukf_gamma = p['gamma']
            bp.ukf_alpha = p['alpha']
            bp.ukf_q_obs = p['q_obs']
            if VARIANT == 'imu':
                bp.ukf_q_gyro = p['q_gyro']
                bp.ukf_q_bias = p['q_bias']
            else:
                bp.ukf_q_rate = p['q_rate']
                bp.ukf_q_att = p['q_att']
                if VARIANT == 'hybrid':
                    bp.ukf_r_rate = p['r_rate']
    if record_history:
        bp.record_history = True
        bp.history_run = int(history_run)
    return bp


# ---------------------------------------------------------------------------
# quaternion utilities (scalar-last convention)
# ---------------------------------------------------------------------------
def _qmul(a, b):
    w1, x1, y1, z1 = a.T
    w2, x2, y2, z2 = b.T
    return np.stack([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ], axis=1)


def _qconj(q):
    return np.column_stack([q[:, 0], -q[:, 1:]])
 

def _attitude_error_deg(q_truth, q_hat):
    """Shortest-path rotation angle between truth and estimate, in degrees."""
    qe = _qmul(q_truth, _qconj(q_hat))
    return 2.0 * np.arctan2(np.linalg.norm(qe[:, 1:], axis=1),
                            np.abs(qe[:, 0])) * 180.0 / np.pi


def _extract_history(res):
    t = np.asarray(res['hist_t'], dtype=float)
    valid = np.asarray(res.get('hist_est_valid', np.ones(len(t))),
                       dtype=bool)
    if 'hist_est_err_deg' in res:
        # error evaluated at the filter time step, against the truth the filter
        # actually saw (no plant/estimate time offset).
        err = np.asarray(res['hist_est_err_deg'], dtype=float)
    else:
        q = np.asarray(res['hist_q'], dtype=float).reshape(-1, 4)
        qh = np.asarray(res['hist_qhat'], dtype=float).reshape(-1, 4)
        err = _attitude_error_deg(q, qh)
    err = np.where(valid & np.isfinite(err), err, np.nan)
    return t, err, valid


def _run_history(qraukf, run_idx):
    """Re-run the batch and keep the history of one selected run."""
    bp = make_batch(qraukf=qraukf, record_history=True, history_run=run_idx)
    res = sad_py.run_mission_batch(run_idx + 1, SEED, bp)
    if not res.get('has_history'):
        raise RuntimeError('no history recorded for run %d' % run_idx)
    t, err, valid = _extract_history(res)
    return t, err, valid, res


def _golden_index(qraukf):
    bp = make_batch(qraukf=qraukf)
    res = sad_py.run_mission_batch(N_RUNS, SEED, bp)
    max_err = np.asarray(res['est_att_max'], dtype=float)
    track = np.asarray(res['est_att_rms_track'], dtype=float)
    settle = np.asarray(res['est_att_rms_settle'], dtype=float)
    idx = int(np.argmin(max_err))
    return idx, {
        'run_index': idx,
        'max_err_arcsec': float(max_err[idx] * DEG_TO_ARCSEC),
        'track_rms_arcsec': float(track[idx] * DEG_TO_ARCSEC),
        'settle_rms_arcsec': float(settle[idx] * DEG_TO_ARCSEC),
        'batch_max_err_p50_arcsec': float(np.median(max_err) * DEG_TO_ARCSEC),
        'batch_settle_p50_arcsec': float(np.median(settle) * DEG_TO_ARCSEC),
        'batch_track_p50_arcsec': float(np.median(track) * DEG_TO_ARCSEC),
        'batch_max_err_max_arcsec': float(np.max(max_err) * DEG_TO_ARCSEC),
    }


# ---------------------------------------------------------------------------
# figure
# ---------------------------------------------------------------------------
def make_figure(out_png, t_ukf, e_ukf, t_q, e_q, meta, variant):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import LogLocator, NullFormatter

    # Broken time axis: the 0-10 s window keeps the detumble/slew transient
    # visible, the right panel carries the two-orbit Sun-hold phase.
    t_split = 10.0
    t_end = max(float(t_ukf[-1]), float(t_q[-1]))
    vlabel = {'hybrid': 'hybrid', 'actuator': 'actuator',
              'imu': 'IMU'}[variant]
    if SENSORS == 'realistic':
        sensor_label = ' (Terma T1 + Safran STIM277H)'
        baseline_label = ('Terma T1 $1\\sigma$ floor (%.2f$^{\\prime\\prime}$)'
                          % BASELINE_ARCSEC)
    else:
        sensor_label = ''
        baseline_label = ('star-tracker $1\\sigma$ noise floor '
                          '(%.1f$^{\\prime\\prime}$)' % BASELINE_ARCSEC)

    fig = plt.figure(figsize=(11.5, 7.0))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.0, 3.4],
                          hspace=0.08, wspace=0.06,
                          left=0.085, right=0.985, top=0.86, bottom=0.10)
    ax0l = fig.add_subplot(gs[0, 0])
    ax0r = fig.add_subplot(gs[0, 1], sharey=ax0l)
    ax1l = fig.add_subplot(gs[1, 0], sharex=ax0l)
    ax1r = fig.add_subplot(gs[1, 1], sharex=ax0r, sharey=ax1l)

    # phase boundaries (detumble -> slew -> track) from the golden UKF run
    t_det = float(meta['ukf']['detumble_settle_s'])
    t_slew = float(meta['ukf']['slew_settle_s'])
    phases = [
        (0.0, t_det, 'detumble', '#e8f0fe'),
        (t_det, t_slew, 'slew', '#fff4e5'),
        (t_slew, t_split, 'track', '#e9f7ef'),
    ]

    e_ukf_n = e_ukf / max(float(np.nanmax(e_ukf)), 1e-12)
    e_q_n = e_q / max(float(np.nanmax(e_q)), 1e-12)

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

    _style(ax0l, True)
    _style(ax0r, False)
    _style(ax1l, True)
    _style(ax1r, False)

    for ax in (ax0l, ax0r):
        ax.plot(t_ukf, np.maximum(e_ukf, 1e-3), color='#1f77b4', lw=1.15,
                label='UKF (golden run %d)' % meta['ukf']['run_index'])
        ax.plot(t_q, np.maximum(e_q, 1e-3), color='#d94801', lw=1.15,
                label='QRAUKF (golden run %d)' % meta['qraukf']['run_index'])
        ax.axhline(MISSION_GATE_ARCSEC, color='k', lw=0.9, ls=':',
                   label='1$^\\circ$ mission gate (3600$^{\prime\prime}$)')
        ax.axhline(BASELINE_ARCSEC, color='0.35', lw=1.0, ls='-.',
                   label=baseline_label)
    for ax in (ax1l, ax1r):
        ax.plot(t_ukf, np.maximum(e_ukf_n, 1e-6), color='#1f77b4', lw=1.05)
        ax.plot(t_q, np.maximum(e_q_n, 1e-6), color='#d94801', lw=1.05)
        ax.axhline(1.0, color='k', lw=0.9, ls=':')

    ax0l.set_xlim(0.0, t_split)
    ax0r.set_xlim(t_split, t_end)
    ax1l.set_ylim(1e-3, 2.0)

    # both panels share a log axis that keeps the gate and the data visible
    lo = min(float(np.nanmin(e_ukf)), float(np.nanmin(e_q)),
             BASELINE_ARCSEC * 0.6)
    hi = max(float(np.nanmax(e_ukf)), float(np.nanmax(e_q)),
             MISSION_GATE_ARCSEC * 1.3)
    ylo = 10.0 ** np.floor(np.log10(max(lo * 0.6, 1e-3)))
    yhi = hi * 1.35
    ax0l.set_ylim(ylo, yhi)

    ax0l.set_ylabel('absolute error vs truth  [arcsec]')
    ax1l.set_ylabel('normalised error  [$e/\\max e$]')
    ax1l.set_xlabel('time since launcher separation  [s]')
    ax0r.set_title('Sun-hold (track) phase', fontsize=9, color='0.35', pad=4)
    ax0l.set_title('settle phase', fontsize=9, color='0.35', pad=4)

    # phase labels in the settle window
    ytxt = 0.94
    for a, b, label, _ in phases:
        if b - a > 0.6:
            ax0l.text(0.5 * (a + b), ytxt, label,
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

    handles, labels = ax0l.get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=3, fontsize=8.5,
               frameon=True, bbox_to_anchor=(0.5, 0.945))
    fig.suptitle('Golden run, %s configuration%s: best of 1000 Monte-Carlo '
                 'simulations per filter' % (vlabel, sensor_label),
                 y=0.995, fontsize=12)

    fig.savefig(out_png, dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------------------
def main():
    global VARIANT, SENSORS, BASELINE_ARCSEC
    ap = argparse.ArgumentParser()
    ap.add_argument('--variant', choices=('hybrid', 'actuator', 'imu'),
                    default='hybrid')
    ap.add_argument('--sensors', choices=('default', 'realistic'),
                    default='default',
                    help='default = Basilisk models; realistic = Terma T1 + '
                         'Safran STIM277H')
    ap.add_argument('--fig', default='')
    ap.add_argument('--json', default='')
    ap.add_argument('--npz', default='')
    args = ap.parse_args()
    VARIANT = args.variant
    SENSORS = args.sensors

    if SENSORS == 'realistic':
        C.STAR_TRACKER_MODEL = 'terma'
        C.IMU_MODEL = 'safran'
        SIGMA_RAD = C.TERMA_STAR_SIGMA_STATIC
    else:
        C.STAR_TRACKER_MODEL = 'basilisk'
        C.IMU_MODEL = 'basilisk'
        SIGMA_RAD = C.STAR_SIGMA
    BASELINE_ARCSEC = SIGMA_RAD * (180.0 / np.pi) * DEG_TO_ARCSEC

    fig_path = args.fig or os.path.join(
        FIG_DIR, 'fig_golden_run_%s.png' % VARIANT)
    json_path = args.json or os.path.join(
        RESULTS, 'golden_run_%s.json' % VARIANT)
    npz_path = args.npz or os.path.join(
        RESULTS, 'golden_run_%s.npz' % VARIANT)

    if SENSORS == 'realistic':
        ukf_tuning = 'fixed EST-001 (core/config.py)'
        qraukf_tuning = ('qraukf_result_%s_terma_%s.json'
                         % (VARIANT, VARIANT))
    else:
        ukf_tuning = 'est_result_%s.json' % VARIANT
        qraukf_tuning = "qraukf_params.TUNED['%s']" % VARIANT

    meta = {'config': {'seed': SEED, 'N': N_RUNS, 'variant': VARIANT,
                       'sensors': SENSORS,
                       'star_tracker_model': C.STAR_TRACKER_MODEL,
                       'imu_model': C.IMU_MODEL,
                       'ukf_tuning': ukf_tuning,
                       'qraukf_tuning': qraukf_tuning,
                       'selection': 'minimum mission-wide max attitude error',
                       'normalization': 'error divided by the run max error',
                       'mission_gate_arcsec': MISSION_GATE_ARCSEC,
                       'baseline_noise_arcsec': float(BASELINE_ARCSEC),
                       'baseline_noise_sigma_rad': float(SIGMA_RAD)}}
    data = {}

    for name, q in (('ukf', False), ('qraukf', True)):
        print('selecting golden run for %s (%s) ...' % (name, VARIANT),
              flush=True)
        idx, info = _golden_index(q)
        print('  run %d: max %.2f arcsec, track %.2f, settle %.2f'
              % (idx, info['max_err_arcsec'], info['track_rms_arcsec'],
                 info['settle_rms_arcsec']), flush=True)
        t, err_deg, valid, res = _run_history(q, idx)
        err = err_deg * DEG_TO_ARCSEC
        info['detumble_settle_s'] = float(res['detumble_settle'][idx])
        info['slew_settle_s'] = float(res['slew_settle'][idx])
        info['n_samples'] = int(len(t))
        info['n_valid'] = int(np.sum(valid))
        info['valid_from_s'] = float(t[np.argmax(valid)]) if np.any(valid) else None
        meta[name] = info
        data['t_' + name] = t
        data['err_' + name] = err
        data['valid_' + name] = valid
        data['norm_' + name] = err / max(float(np.nanmax(err)), 1e-12)

    os.makedirs(os.path.dirname(json_path), exist_ok=True)
    os.makedirs(os.path.dirname(fig_path), exist_ok=True)

    payload = dict(meta)
    payload['series'] = {
        'ukf': _json_series(data['t_ukf'], data['err_ukf'],
                            data['norm_ukf']),
        'qraukf': _json_series(data['t_qraukf'], data['err_qraukf'],
                               data['norm_qraukf']),
    }
    with open(json_path, 'w') as f:
        json.dump(payload, f, indent=2)
    np.savez(npz_path, t_ukf=data['t_ukf'], err_ukf=data['err_ukf'],
             t_qraukf=data['t_qraukf'], err_qraukf=data['err_qraukf'],
             **_flatten_meta(meta))

    make_figure(fig_path, data['t_ukf'], data['err_ukf'],
                data['t_qraukf'], data['err_qraukf'], meta, VARIANT)
    print('written:', json_path)
    print('written:', npz_path)
    print('written:', fig_path)


def _flatten_meta(meta):
    out = {}
    for name in ('ukf', 'qraukf'):
        for k, v in meta[name].items():
            out['%s_%s' % (name, k)] = v
    return out


def _json_series(t, err, norm):
    """JSON-safe series: missing (uninitialised) samples become null."""
    def vals(a):
        return [None if not np.isfinite(x) else float(x) for x in a]
    return {'t': t.tolist(), 'error_arcsec': vals(err),
            'normalized_error': vals(norm)}


if __name__ == '__main__':
    main()
