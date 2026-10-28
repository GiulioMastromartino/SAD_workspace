"""NIS/NEES consistency audit for the attitude-filter tuning.

The tuning cost functions are deliberately untouched.  This script runs the
same paired Monte-Carlo batch for a *before* and an *after* parameter set and
reports, alongside the usual accuracy metrics,

  * NIS  -- Normalized Innovation Squared, 3 DOF, no truth required.  It tests
            whether the innovation covariance S = H P H' + R matches the
            innovation actually seen.  Expected mean: 3.
  * NEES -- Normalized Estimation Error Squared, 3-DOF attitude and 6-DOF full
            state.  It tests whether the filter covariance P matches the true
            state error.  Expected mean: 3 (attitude) / 6 (full state).

For a consistent filter the 95 % chi-square bounds are 7.815 (3 DOF) and
12.592 (6 DOF), and about 95 % of the samples should fall below them.

Outputs default to /tmp/sad_nis_nees (the user asked for temporary artefacts):
  summary.json
  raw_<variant>.npz
  fig_nis_nees_<variant>.png
  fig_accuracy_precision_<variant>.png

Usage (from Python/):
  env/bin/python3.11 -m SAD_Project.diagnostics.check_consistency \
      --variants hybrid actuator --sensors realistic --N 200
"""
import argparse
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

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
DEFAULT_OUT = '/tmp/sad_nis_nees'
SEED = 100042
CHI2_3_95 = 7.814727903251179
CHI2_6_95 = 12.591587243743977

CONFIGS = [
    ('ukf_default', 'UKF default'),
    ('ukf_tuned', 'UKF EST-001'),
    ('qraukf_start', 'QRAUKF start'),
    ('qraukf_tuned', 'QRAUKF tuned'),
]
COLORS = {
    'ukf_default': '#7f7f7f',
    'ukf_tuned': '#111111',
    'qraukf_start': '#e6862a',
    'qraukf_tuned': '#1f6fb4',
}


def _load(name):
    with open(os.path.join(RESULTS, name)) as f:
        return json.load(f)


def _theta_from_params(variant, params):
    names, _, _ = space(variant)
    return np.array([params[n] for n in names], dtype=float)


def _set_sensors(sensors):
    if sensors == 'realistic':
        C.STAR_TRACKER_MODEL = 'terma'
        C.IMU_MODEL = 'safran'
    else:
        C.STAR_TRACKER_MODEL = 'basilisk'
        C.IMU_MODEL = 'basilisk'


def _make_batch(variant, config, sensors):
    bp, _ = build_batch_params(np.array(DEFAULTS, float), disperse=True,
                               timing=False, estimator=True)
    bp.att_ukf = True
    bp.est_qraukf = config.startswith('qraukf')
    bp.est_variant = VARIANT_CODE[variant]

    if config == 'ukf_tuned':
        p = _load('est_result_%s.json' % variant)['params']
        bp.ukf_gamma = p['gamma']
        bp.ukf_alpha = p['alpha']
        bp.ukf_q_obs = p['q_obs']
        if variant == 'imu':
            bp.ukf_q_gyro = p['q_gyro']
            bp.ukf_q_bias = p['q_bias']
        else:
            bp.ukf_q_rate = p['q_rate']
            bp.ukf_q_att = p['q_att']
            if variant == 'hybrid':
                bp.ukf_r_rate = p['r_rate']
    elif config == 'qraukf_start':
        _, _, defaults = space(variant)
        apply_theta(bp, np.array(defaults, float), variant)
    elif config == 'qraukf_tuned':
        if sensors == 'realistic':
            p = _load('qraukf_result_%s_terma_%s.json'
                      % (variant, variant))['params']
            apply_theta(bp, _theta_from_params(variant, p), variant)
        else:
            apply_theta(bp, tuned_theta(variant), variant)
    return bp


def _finite(a):
    a = np.asarray(a, float)
    return a[np.isfinite(a)]


def _median(a):
    a = _finite(a)
    return float(np.median(a)) if a.size else float('nan')


def _mean(a):
    a = _finite(a)
    return float(np.mean(a)) if a.size else float('nan')


def _clean(x):
    if isinstance(x, dict):
        return {k: _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if isinstance(x, (np.floating, float)):
        return float(x) if np.isfinite(x) else None
    if isinstance(x, (np.integer, int)):
        return int(x)
    return x


def _run_one(variant, config, sensors, N, seed, record_history=False,
             history_run=0):
    bp = _make_batch(variant, config, sensors)
    bp.record_history = bool(record_history)
    bp.history_run = int(history_run)
    return sad_py.run_mission_batch(N, seed, bp)


def _median_index(arr):
    a = np.asarray(arr, float)
    ok = np.isfinite(a)
    if not ok.any():
        return 0
    idx = np.flatnonzero(ok)
    order = idx[np.argsort(a[idx])]
    return int(order[len(order) // 2])


def _metrics(res):
    track = np.asarray(res['est_att_rms_track'], float)
    settle = np.asarray(res['est_att_rms_settle'], float)
    mx = np.asarray(res['est_att_max'], float)
    out = {
        'n_runs': int(len(track)),
        'track_rms_mean': _mean(track),
        'track_rms_p50': _median(track),
        'settle_rms_mean': _mean(settle),
        'settle_rms_p50': _median(settle),
        'max_err_p50': _median(mx),
        'nis_mean': _mean(res['est_nis_mean']),
        'nis_track_mean': _mean(res['est_nis_track_mean']),
        'nis_track_median': _median(res['est_nis_track_mean']),
        'nis_cover95': _mean(res['est_nis_cover95']),
        'nees_mean': _mean(res['est_nees_mean']),
        'nees_track_mean': _mean(res['est_nees_track_mean']),
        'nees_track_median': _median(res['est_nees_track_mean']),
        'nees_cover95': _mean(res['est_nees_cover95']),
        'nees_att_mean': _mean(res['est_nees_att_mean']),
        'nees_att_track_mean': _mean(res['est_nees_att_track_mean']),
        'nees_att_track_median': _median(res['est_nees_att_track_mean']),
        'nees_att_cover95': _mean(res['est_nees_att_cover95']),
    }
    return out


def _time_series(res, key):
    t = np.asarray(res.get('hist_cons_t', []), float)
    y = np.asarray(res.get(key, []), float)
    n = min(t.size, y.size)
    return t[:n], y[:n]


def _plot_variant(variant, raw, metrics, out_dir):
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.2))
    ax_nis, ax_nees, ax_acc = axes[0]
    ax_nis_d, ax_nees_d, ax_prec = axes[1]
    labels = {k: lab for k, lab in CONFIGS}
    order = [k for k, _ in CONFIGS]
    show = ['qraukf_start', 'qraukf_tuned', 'ukf_default']

    # ---- NIS / NEES time histories (median-consistency run) -------------
    for cfg in show:
        r = raw[cfg + '_hist']
        t, nis = _time_series(r, 'hist_nis')
        _, nees = _time_series(r, 'hist_nees_att')
        t = np.where(t <= 0.0, 1e-3, t)
        ax_nis.plot(t, nis, color=COLORS[cfg], lw=1.1, label=labels[cfg],
                    alpha=0.9 if cfg != 'ukf_default' else 0.7,
                    ls='-' if cfg != 'ukf_default' else '--')
        ax_nees.plot(t, nees, color=COLORS[cfg], lw=1.1, label=labels[cfg],
                     alpha=0.9 if cfg != 'ukf_default' else 0.7,
                     ls='-' if cfg != 'ukf_default' else '--')
    for ax, exp, bound, title in (
            (ax_nis, 3.0, CHI2_3_95, 'NIS (3 DOF, no truth needed)'),
            (ax_nees, 3.0, CHI2_3_95, 'Attitude NEES (3 DOF)')):
        ax.axhline(exp, color='0.2', lw=1.0, ls=':', label='expected')
        ax.axhline(bound, color='0.2', lw=1.0, ls='--', label='95% bound')
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_xlabel('measurement time [s]')
        ax.set_title(title, fontsize=10)
        ax.grid(True, which='both', alpha=0.25)
        ax.legend(fontsize=7, ncol=2, loc='best')
    ax_nis.set_ylabel('NIS')
    ax_nees.set_ylabel('NEES')

    # Phase boundaries from the representative tuned run.
    hidx = raw['_hist_idx']['qraukf_tuned']
    det = float(raw['qraukf_tuned_hist']['detumble_settle'][hidx])
    slew = float(raw['qraukf_tuned_hist']['slew_settle'][hidx])
    for x in (det, slew):
        if np.isfinite(x) and x > 0:
            ax_nis.axvline(max(x, 1e-3), color='0.55', lw=0.8, ls='-.')

    # ---- accuracy bars ---------------------------------------------------
    x = np.arange(len(order))
    w = 0.36
    track = [metrics[k]['track_rms_p50'] for k in order]
    settle = [metrics[k]['settle_rms_p50'] for k in order]
    ax_acc.bar(x - w / 2, track, w, color='#4c72b0', label='track RMS p50')
    ax_acc.bar(x + w / 2, settle, w, color='#dd8452', label='settle RMS p50')
    ax_acc.set_yscale('log')
    ax_acc.set_xticks(x)
    ax_acc.set_xticklabels([labels[k] for k in order], rotation=18, ha='right',
                           fontsize=8)
    ax_acc.set_ylabel('attitude error [deg]')
    ax_acc.set_title('Accuracy (lower is better)', fontsize=10)
    ax_acc.grid(True, axis='y', which='both', alpha=0.25)
    ax_acc.legend(fontsize=7)

    # ---- per-run distributions ------------------------------------------
    box_nis = [_finite(raw[k]['est_nis_track_mean']) for k in order]
    box_nees = [_finite(raw[k]['est_nees_att_track_mean']) for k in order]
    flier = dict(marker='.', markersize=2.5, alpha=0.35,
                 markerfacecolor='0.25', markeredgecolor='none')
    bp1 = ax_nis_d.boxplot(box_nis, positions=x, widths=0.55,
                           patch_artist=True, showfliers=True,
                           flierprops=flier)
    bp2 = ax_nees_d.boxplot(box_nees, positions=x, widths=0.55,
                            patch_artist=True, showfliers=True,
                            flierprops=flier)
    for patch, k in zip(bp1['boxes'], order):
        patch.set_facecolor(COLORS[k])
        patch.set_alpha(0.45)
    for patch, k in zip(bp2['boxes'], order):
        patch.set_facecolor(COLORS[k])
        patch.set_alpha(0.45)
    for ax, exp, title in ((ax_nis_d, 3.0, 'Per-run track NIS mean'),
                           (ax_nees_d, 3.0,
                            'Per-run track attitude NEES mean')):
        ax.axhline(exp, color='0.2', lw=1.0, ls=':')
        ax.set_yscale('log')
        ax.set_xticks(x)
        ax.set_xticklabels([labels[k] for k in order], rotation=18,
                           ha='right', fontsize=8)
        ax.set_title(title, fontsize=10)
        ax.grid(True, axis='y', which='both', alpha=0.25)

    # ---- precision summary ----------------------------------------------
    nis = [metrics[k]['nis_track_median'] for k in order]
    nees = [metrics[k]['nees_att_track_median'] for k in order]
    ax_prec.bar(x - w / 2, nis, w, color='#55a868', label='track NIS median')
    ax_prec.bar(x + w / 2, nees, w, color='#c44e52',
                label='track attitude NEES median')
    ax_prec.axhline(3.0, color='0.2', lw=1.0, ls=':')
    ax_prec.set_yscale('log')
    ax_prec.set_xticks(x)
    ax_prec.set_xticklabels([labels[k] for k in order], rotation=18,
                            ha='right', fontsize=8)
    ax_prec.set_ylabel('mean statistic (expected 3)')
    ax_prec.set_title('Precision / consistency (closer to 3 is better)',
                      fontsize=10)
    ax_prec.grid(True, axis='y', which='both', alpha=0.25)
    ax_prec.legend(fontsize=7)

    fig.suptitle('NIS/NEES consistency audit, %s configuration (%s sensors)'
                 % (variant, raw['_sensors']), fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    path = os.path.join(out_dir, 'fig_nis_nees_%s.png' % variant)
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def _plot_summary(all_metrics, out_dir, sensors):
    variants = list(all_metrics)
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.3))
    order = [k for k, _ in CONFIGS]
    labels = [lab for _, lab in CONFIGS]
    x = np.arange(len(order))
    w = 0.2
    for j, variant in enumerate(variants):
        m = all_metrics[variant]
        axes[0].bar(x + (j - 0.5 * (len(variants) - 1)) * w,
                    [m[k]['track_rms_p50'] for k in order], w,
                    label=variant, alpha=0.8)
        axes[1].bar(x + (j - 0.5 * (len(variants) - 1)) * w,
                    [m[k]['nis_track_median'] for k in order], w,
                    label=variant, alpha=0.8)
        axes[2].bar(x + (j - 0.5 * (len(variants) - 1)) * w,
                    [m[k]['nees_att_track_median'] for k in order], w,
                    label=variant, alpha=0.8)
    axes[0].set_yscale('log')
    axes[0].set_ylabel('track RMS p50 [deg]')
    axes[0].set_title('Accuracy')
    axes[1].set_yscale('log')
    axes[1].axhline(3.0, color='0.2', lw=1.0, ls=':')
    axes[1].set_ylabel('track NIS median')
    axes[1].set_title('NIS (expected 3)')
    axes[2].set_yscale('log')
    axes[2].axhline(3.0, color='0.2', lw=1.0, ls=':')
    axes[2].set_ylabel('track attitude NEES median')
    axes[2].set_title('NEES (expected 3)')
    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=18, ha='right', fontsize=8)
        ax.grid(True, axis='y', which='both', alpha=0.25)
        ax.legend(fontsize=7)
    fig.suptitle('Tuning before/after: accuracy and covariance consistency '
                 '(%s sensors)' % sensors, fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    path = os.path.join(out_dir, 'fig_accuracy_precision.png')
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--variants', nargs='+', default=['hybrid', 'actuator'],
                    choices=('imu', 'hybrid', 'actuator'))
    ap.add_argument('--sensors', choices=('default', 'realistic'),
                    default='realistic')
    ap.add_argument('--N', type=int, default=200)
    ap.add_argument('--seed', type=int, default=SEED)
    ap.add_argument('--out', default=DEFAULT_OUT)
    args = ap.parse_args()

    _set_sensors(args.sensors)
    os.makedirs(args.out, exist_ok=True)

    raw_all = {}
    metrics = {}
    for variant in args.variants:
        raw = {'_sensors': args.sensors}
        m = {}
        print('=== %s (%s sensors) ===' % (variant, args.sensors))
        for cfg, label in CONFIGS:
            print('  running %-14s ...' % cfg, end='', flush=True)
            r = _run_one(variant, cfg, args.sensors, args.N, args.seed)
            raw[cfg] = r
            m[cfg] = _metrics(r)
            print(' track p50 %.4g deg, NIS %.3g, NEESatt %.3g'
                  % (m[cfg]['track_rms_p50'], m[cfg]['nis_track_mean'],
                     m[cfg]['nees_att_track_mean']))
        # Second pass: record the paired trajectory whose track NEES is at
        # the median of the batch, so the time series is representative.
        raw['_hist_idx'] = {}
        for cfg, _ in CONFIGS:
            idx = _median_index(raw[cfg]['est_nees_att_track_mean'])
            raw['_hist_idx'][cfg] = idx
            raw[cfg + '_hist'] = _run_one(
                variant, cfg, args.sensors, idx + 1, args.seed,
                record_history=True, history_run=idx)
        raw_all[variant] = raw
        metrics[variant] = m

        npz = os.path.join(args.out, 'raw_%s.npz' % variant)
        payload = {}
        for cfg, _ in CONFIGS:
            for key in ('est_att_rms_track', 'est_att_rms_settle',
                        'est_att_max', 'est_nis_mean', 'est_nis_track_mean',
                        'est_nis_cover95', 'est_nees_mean',
                        'est_nees_track_mean', 'est_nees_cover95',
                        'est_nees_att_mean', 'est_nees_att_track_mean',
                        'est_nees_att_cover95'):
                payload['%s__%s' % (cfg, key)] = np.asarray(raw[cfg][key])
            for key in ('hist_cons_t', 'hist_nis', 'hist_nees',
                        'hist_nees_att'):
                payload['%s__%s' % (cfg, key)] = np.asarray(
                    raw[cfg + '_hist'][key])
            payload['%s__hist_idx' % cfg] = raw['_hist_idx'][cfg]
        np.savez_compressed(npz, **payload)

        p1 = _plot_variant(variant, raw, m, args.out)
        print('  wrote %s' % p1)

    summary = {
        'config': {'seed': args.seed, 'N': args.N, 'sensors': args.sensors,
                   'variants': args.variants,
                   'expected_nis': 3.0, 'expected_nees_att': 3.0,
                   'expected_nees_full': 6.0,
                   'chi2_3_95': CHI2_3_95, 'chi2_6_95': CHI2_6_95,
                   'note': 'cost functions unchanged; NIS/NEES are diagnostics'},
        'metrics': metrics,
    }
    path = os.path.join(args.out, 'summary.json')
    with open(path, 'w') as f:
        json.dump(_clean(summary), f, indent=2)
    p2 = _plot_summary(metrics, args.out, args.sensors)
    print('wrote %s' % path)
    print('wrote %s' % p2)


if __name__ == '__main__':
    main()
