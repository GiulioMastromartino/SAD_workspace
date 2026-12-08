"""Validate the optimised QRAUKF parameter files, off-line and on-line, N=1000.

Every variant is run on the *same* mission Monte Carlo (same seed, same
initial-condition dispersion, common random numbers):

  offline  the static QRAUKF held at the parameters stored in
           ``results_opt/qraukf_result_<variant>.json``
  online   the QRAUKF-002 on-line tuning loop started from those same
           parameters (``OnlineCMAES`` inside ``run_mission_batch``)

The default mission disturbance (gravity gradient + magnetic dipole) is used,
which is the scenario the parameters were optimised on.  Pass ``--full-dist``
for the five-source disturbance budget.

The batch is chunked across processes when ``--workers`` > 1: one seed per
chunk (``seed + i``) and ``N / workers`` runs per chunk.  Off-line and
on-line use the *same* chunk seeds, so the paired comparison is preserved.

Usage::

    cd Python
    PYTHONPATH=.:SAD_Project/python env/bin/python \\
        SAD_Project/diagnostics/validate_offline_online_1000mc.py \\
        --N 1000 --seed 42 --workers 8
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # SAD_Project
_PY = os.path.dirname(_ROOT)                                        # Python
sys.path.insert(0, _ROOT)
sys.path.insert(0, _PY)
sys.path.insert(0, os.path.join(_ROOT, 'python'))

import sad_py  # noqa: E402

from SAD_Project.optimization.objective import build_batch_params  # noqa: E402
from SAD_Project.optimization.params import DEFAULTS as MISSION_DEFAULTS  # noqa: E402
from SAD_Project.optimization.qraukf_optimizer import apply_theta  # noqa: E402
from SAD_Project.optimization.qraukf_params import space  # noqa: E402
from SAD_Project.optimization.online_mission import run_online  # noqa: E402

RESULTS = os.path.join(_ROOT, 'results_opt')
VARIANTS = ('imu', 'actuator', 'hybrid')
DEG_TO_ARCSEC = 3600.0


def load_theta(variant, result_tag=''):
    """Parameter vector from the optimiser artefact, in variant order."""
    stem = 'qraukf_result_%s' % variant
    if result_tag:
        stem += '_' + result_tag
    path = os.path.join(RESULTS, stem + '.json')
    with open(path) as f:
        cfg = json.load(f)
    names, _, _ = space(variant)
    theta = np.array([float(cfg['params'][n]) for n in names], dtype=float)
    return theta, cfg['params'], path


def make_bp(theta, variant, full_dist, att_error_form=0,
             track_entry_gate_deg=0.0, track_entry_hold_s=0.0,
             track_entry_rate_tol=0.0, feedforward_mag=False,
             ctrl_use_est=False):
    bp, _ = build_batch_params(np.array(MISSION_DEFAULTS, dtype=float),
                               disperse=True, timing=False, estimator=True)
    apply_theta(bp, theta, variant, ctrl_use_est=ctrl_use_est)
    if full_dist:
        bp.disturbance = sad_py.prefire_disturbance_params()
    # The controller runs on truth (ctrl_use_est=False); these settings only
    # shape the truth trajectory and the control KPI.
    bp.att_error_form = int(att_error_form)
    bp.track_entry_gate_deg = float(track_entry_gate_deg)
    bp.track_entry_hold_s = float(track_entry_hold_s)
    bp.track_entry_rate_tol = float(track_entry_rate_tol)
    bp.feedforward_mag = bool(feedforward_mag)
    return bp


# Fields that ``run_mission_batch`` returns as one value per run.  Chunks are
# reduced to these so the worker payload stays small and picklable.
_KEYS = (
    'est_att_rms_track', 'est_att_rms_settle', 'est_att_max', 'est_bias_rms',
    'failed', 'reached_track', 'jae_faults', 'est_nis_mean',
    'est_nees_att_mean',
    'point_ang_rms', 'point_ang_mean', 'point_ang_max',
    'point_cone_rms', 'point_cone_max', 'point_cone_frac', 'point_visible_frac',
)


def _chunk_offline(args):
    (variant, theta, seed, n, full_dist, att_error_form,
     gate_deg, gate_hold, gate_rate, feedforward_mag,
     ctrl_use_est) = args
    bp = make_bp(np.asarray(theta, dtype=float), variant, full_dist,
                 att_error_form=att_error_form,
                 track_entry_gate_deg=gate_deg,
                 track_entry_hold_s=gate_hold,
                 track_entry_rate_tol=gate_rate,
                 feedforward_mag=feedforward_mag,
                 ctrl_use_est=ctrl_use_est)
    bp.online_tune = False
    res = sad_py.run_mission_batch(int(n), int(seed), bp)
    return {k: np.asarray(res[k]).tolist() for k in _KEYS if k in res}


def _chunk_online(args):
    (variant, theta, seed, n, full_dist, horizon, j_norm,
     att_error_form, gate_deg, gate_hold, gate_rate, feedforward_mag,
     ctrl_use_est) = args
    theta = np.asarray(theta, dtype=float)
    bp = make_bp(theta, variant, full_dist,
                 att_error_form=att_error_form,
                 track_entry_gate_deg=gate_deg,
                 track_entry_hold_s=gate_hold,
                 track_entry_rate_tol=gate_rate,
                 feedforward_mag=feedforward_mag,
                 ctrl_use_est=ctrl_use_est)
    res, logs = run_online(variant, N=int(n), seed=int(seed), bp=bp,
                           theta0=theta, horizon=int(horizon),
                           j_norm=j_norm)
    return {
        'res': {k: np.asarray(res[k]).tolist() for k in _KEYS if k in res},
        'relaunches': [len(logs.get(r, [])) for r in range(int(n))],
        'changes': [sum(1 for h in logs.get(r, []) if h.get('changed'))
                    for r in range(int(n))],
        'disables': [sum(1 for h in logs.get(r, [])
                         if h.get('reason') == 'disable')
                     for r in range(int(n))],
    }


def _chunk_sizes(N, workers):
    """Split N into ``workers`` near-equal chunks."""
    workers = max(1, min(int(workers), int(N)))
    base, extra = divmod(int(N), workers)
    return [base + (1 if i < extra else 0) for i in range(workers)]


def _combine(parts):
    return {k: np.concatenate([np.asarray(p[k]) for p in parts])
            for k in _KEYS if all(k in p for p in parts)}


def _pct(a, q):
    return float(np.percentile(np.asarray(a, dtype=float), q))


def _point_summary(res, key, is_angle=True):
    """Percentile summary for a pointing field, skipping NaN (not visible)."""
    vals = np.asarray(res.get(key, []), dtype=float)
    finite = vals[np.isfinite(vals)]
    if len(finite) == 0:
        return {'p50': None, 'p90': None, 'mean': None, 'n': 0}
    factor = DEG_TO_ARCSEC if is_angle else 1.0
    return {
        'p50': _pct(finite, 50) * factor,
        'p90': _pct(finite, 90) * factor,
        'mean': float(np.mean(finite)) * factor,
        'n': int(len(finite)),
    }


def summarize(res, N):
    track = np.asarray(res['est_att_rms_track'], dtype=float)
    settle = np.asarray(res['est_att_rms_settle'], dtype=float)
    mx = np.asarray(res['est_att_max'], dtype=float)
    bias = np.asarray(res['est_bias_rms'], dtype=float)
    failed = np.asarray(res['failed'], dtype=int)
    reached = np.asarray(res['reached_track'], dtype=int)
    jae = np.asarray(res['jae_faults'], dtype=int)
    return {
        'N': int(N),
        'track_rms_arcsec': {
            'p50': _pct(track, 50) * DEG_TO_ARCSEC,
            'p90': _pct(track, 90) * DEG_TO_ARCSEC,
            'p99': _pct(track, 99) * DEG_TO_ARCSEC,
            'worst': float(np.max(track)) * DEG_TO_ARCSEC,
            'mean': float(np.mean(track)) * DEG_TO_ARCSEC,
            'std': float(np.std(track, ddof=1)) * DEG_TO_ARCSEC,
        },
        'track_rms_deg': {
            'p50': _pct(track, 50),
            'p90': _pct(track, 90),
            'p99': _pct(track, 99),
            'worst': float(np.max(track)),
            'mean': float(np.mean(track)),
            'std': float(np.std(track, ddof=1)),
        },
        'settle_rms_arcsec': {
            'p50': _pct(settle, 50) * DEG_TO_ARCSEC,
            'p90': _pct(settle, 90) * DEG_TO_ARCSEC,
            'mean': float(np.mean(settle)) * DEG_TO_ARCSEC,
        },
        'settle_rms_deg': {
            'p50': _pct(settle, 50),
            'p90': _pct(settle, 90),
            'mean': float(np.mean(settle)),
        },
        'max_error_arcsec': {
            'p50': _pct(mx, 50) * DEG_TO_ARCSEC,
            'p90': _pct(mx, 90) * DEG_TO_ARCSEC,
            'worst': float(np.max(mx)) * DEG_TO_ARCSEC,
        },
        'bias_rms_rad_s': {
            'p50': _pct(bias, 50),
            'mean': float(np.mean(bias)),
        },
        'point_ang_rms_arcsec': _point_summary(res, 'point_ang_rms'),
        'point_ang_mean_arcsec': _point_summary(res, 'point_ang_mean'),
        'point_ang_max_arcsec': _point_summary(res, 'point_ang_max'),
        'point_cone_rms_arcsec': _point_summary(res, 'point_cone_rms'),
        'point_cone_max_arcsec': _point_summary(res, 'point_cone_max'),
        'point_cone_frac': _point_summary(res, 'point_cone_frac', is_angle=False),
        'point_visible_frac': _point_summary(res, 'point_visible_frac', is_angle=False),
        'nis_mean': (float(np.nanmean(np.asarray(res['est_nis_mean'], float)))
                     if 'est_nis_mean' in res else None),
        'nees_att_mean': (float(np.nanmean(np.asarray(res['est_nees_att_mean'],
                                                      float)))
                          if 'est_nees_att_mean' in res else None),
        'reached_track': int(np.sum(reached)),
        'failed': int(np.sum(failed != 0)),
        'jae_faults': int(np.sum(jae)),
        'per_run_track_deg': [float(x) for x in track],
    }


def run_variant(variant, N=1000, seed=42, full_dist=False, horizon=1000,
                j_norm='nll', workers=1, result_tag='',
                att_error_form=0, track_entry_gate_deg=0.0,
                track_entry_hold_s=0.0, track_entry_rate_tol=0.0,
                feedforward_mag=False, ctrl_use_est=False):
    theta, params, src = load_theta(variant, result_tag=result_tag)
    dist = 'all_five' if full_dist else 'gravity_gradient_only'
    sizes = _chunk_sizes(N, workers)
    seeds = [int(seed) + i for i in range(len(sizes))]
    theta_list = [float(x) for x in theta]

    print(f'\n{"=" * 62}\n{variant.upper()}  N={N}  seed={seed}  '
          f'disturbance={dist}  workers={len(sizes)}\n{"=" * 62}',
          flush=True)
    print('params from: %s' % src, flush=True)
    print('  ' + '  '.join('%s=%.6g' % (k, v) for k, v in params.items()),
          flush=True)

    def _map(fn, payload):
        if len(sizes) == 1:
            return [fn(payload[0])]
        with ProcessPoolExecutor(max_workers=len(sizes)) as pool:
            return list(pool.map(fn, payload))

    # ---- off-line (chunks the same way as on-line, same seeds) ---------
    t0 = time.perf_counter()
    off_parts = _map(_chunk_offline, [
        (variant, theta_list, s, n, full_dist, att_error_form,
         track_entry_gate_deg, track_entry_hold_s, track_entry_rate_tol,
         feedforward_mag, ctrl_use_est)
        for s, n in zip(seeds, sizes)])
    t_off = time.perf_counter() - t0
    off = summarize(_combine(off_parts), N)
    print(f'  offline done in {t_off:.1f} s '
          f'({1000.0 * t_off / N:.2f} ms/run): '
          f'track p50 {off["track_rms_arcsec"]["p50"]:.3f} arcsec, '
          f'settle p50 {off["settle_rms_arcsec"]["p50"]:.2f} arcsec, '
          f'failed {off["failed"]}/{N}', flush=True)

    # ---- on-line (same chunks/seeds, tuning starts at the same theta) --
    t0 = time.perf_counter()
    on_parts = _map(_chunk_online, [
        (variant, theta_list, s, n, full_dist, horizon, j_norm,
         att_error_form, track_entry_gate_deg, track_entry_hold_s,
         track_entry_rate_tol, feedforward_mag, ctrl_use_est)
        for s, n in zip(seeds, sizes)])
    t_on = time.perf_counter() - t0
    on = summarize(_combine([p['res'] for p in on_parts]), N)
    relaunches = [x for p in on_parts for x in p['relaunches']]
    changes = [x for p in on_parts for x in p['changes']]
    fallbacks = sum(sum(p['disables']) for p in on_parts)
    on['relaunches_per_run'] = float(np.mean(relaunches)) if N else 0.0
    on['changes_per_run'] = float(np.mean(changes)) if N else 0.0
    on['disable_events'] = int(fallbacks)
    print(f'  online  done in {t_on:.1f} s '
          f'({1000.0 * t_on / N:.2f} ms/run): '
          f'track p50 {on["track_rms_arcsec"]["p50"]:.3f} arcsec, '
          f'settle p50 {on["settle_rms_arcsec"]["p50"]:.2f} arcsec, '
          f'failed {on["failed"]}/{N}, '
          f'relaunches/run {on["relaunches_per_run"]:.1f}, '
          f'changes/run {on["changes_per_run"]:.1f}', flush=True)

    out = {
        'variant': variant,
        'disturbances': dist,
        'N': int(N),
        'seed': int(seed),
        'chunk_seeds': seeds,
        'workers': len(sizes),
        'horizon': int(horizon),
        'j_norm': j_norm,
        'att_error_form': int(att_error_form),
        'track_entry_gate_deg': float(track_entry_gate_deg),
        'track_entry_hold_s': float(track_entry_hold_s),
        'track_entry_rate_tol': float(track_entry_rate_tol),
        'params_source': src,
        'params': {k: float(v) for k, v in params.items()},
        'theta_start': [float(x) for x in theta],
        'offline': off,
        'online': on,
        'runtime_s': {'offline': t_off, 'online': t_on},
        'ratios_online_vs_offline_p50': {
            'track': (on['track_rms_arcsec']['p50']
                      / off['track_rms_arcsec']['p50']),
            'settle': (on['settle_rms_arcsec']['p50']
                       / off['settle_rms_arcsec']['p50']),
            'max': (on['max_error_arcsec']['p50']
                    / off['max_error_arcsec']['p50']),
        },
    }
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--N', type=int, default=1000)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--horizon', type=int, default=1000)
    ap.add_argument('--j-norm', default='nll', choices=('nll', 'S', 'R'))
    ap.add_argument('--variants', nargs='+', default=list(VARIANTS),
                    choices=VARIANTS)
    ap.add_argument('--workers', type=int, default=1,
                    help='processes; each gets one seed and N/workers runs')
    ap.add_argument('--full-dist', action='store_true')
    ap.add_argument('--tag', default='')
    ap.add_argument('--result-tag', default='',
                    help='read qraukf_result_<variant>_<result-tag>.json')
    ap.add_argument('--error-form', type=int, default=0, choices=(0, 1, 2),
                    help='controller attitude error form (default 0)')
    ap.add_argument('--track-gate-deg', type=float, default=0.0,
                    help='track-KPI entry gate cone [deg]; 0 disables')
    ap.add_argument('--track-gate-hold', type=float, default=0.0,
                    help='seconds the sun angle must stay inside the gate')
    ap.add_argument('--track-gate-rate', type=float, default=0.0,
                    help='rate condition for the gate [rad/s]; 0 ignores it')
    ap.add_argument('--feedforward-mag', action='store_true')
    ap.add_argument('--ctrl-use-est', action='store_true')
    a = ap.parse_args(argv)

    tag = a.tag or (('fulldist' if a.full_dist else 'gg')
                    + (('_' + a.result_tag) if a.result_tag else ''))
    all_out = {}
    for variant in a.variants:
        out = run_variant(variant, N=a.N, seed=a.seed,
                          full_dist=a.full_dist, horizon=a.horizon,
                          j_norm=a.j_norm, workers=a.workers,
                          result_tag=a.result_tag,
                          att_error_form=a.error_form,
                          track_entry_gate_deg=a.track_gate_deg,
                          track_entry_hold_s=a.track_gate_hold,
                          track_entry_rate_tol=a.track_gate_rate,
                          feedforward_mag=a.feedforward_mag,
                          ctrl_use_est=a.ctrl_use_est)
        path = os.path.join(
            RESULTS, 'qraukf_validation_offline_online_%s_%s_N%d.json'
            % (variant, tag, a.N))
        with open(path, 'w') as f:
            json.dump(out, f, indent=2)
        print('  written:', path, flush=True)
        all_out[variant] = out

    combined = os.path.join(
        RESULTS, 'qraukf_validation_offline_online_all_%s_N%d.json'
        % (tag, a.N))
    with open(combined, 'w') as f:
        json.dump(all_out, f, indent=2)
    print('\ncombined:', combined)
    return all_out


if __name__ == '__main__':
    main()
