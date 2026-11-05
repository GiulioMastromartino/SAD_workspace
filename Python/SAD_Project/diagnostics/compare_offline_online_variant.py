"""Off-line WP5 optimum vs on-line QRAUKF for one run, any variant."""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
PYTHON = os.path.join(ROOT, 'python')
sys.path.insert(0, PYTHON)
sys.path.insert(0, ROOT)

import sad_py  # noqa: E402
from SAD_Project.core import config as C  # noqa: E402
from SAD_Project.optimization.online_mission import (  # noqa: E402
    run_offline, run_online, default_bp)
from SAD_Project.optimization.qraukf_params import space  # noqa: E402

RESULTS = os.path.join(ROOT, 'results_opt')
SEED = 100042
DEG_TO_ARCSEC = 3600.0


def _wp5_theta(variant):
    with open(os.path.join(RESULTS, 'qraukf_result_%s_terma_%s.json'
                             % (variant, variant))) as f:
        d = json.load(f)
    names, _, _ = space(variant)
    return np.array([d['params'][n] for n in names], dtype=float), d


def _set_wp5(bp, theta, variant):
    from SAD_Project.optimization.qraukf_optimizer import apply_theta  # noqa: E402
    apply_theta(bp, theta, variant)
    return bp


def _extract_hist(res):
    t = np.asarray(res['hist_t'], dtype=float)
    err = np.asarray(res['hist_est_err_deg'], dtype=float)
    return t, err


def _kpis(res, idx):
    return {
        'track_deg': float(res['est_att_rms_track'][idx]),
        'settle_deg': float(res['est_att_rms_settle'][idx]),
        'max_deg': float(res['est_att_max'][idx]),
        'detumble_settle_s': float(res['detumble_settle'][idx]),
        'slew_settle_s': float(res['slew_settle'][idx]),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--variant', required=True)
    ap.add_argument('--run-index', type=int, required=True)
    ap.add_argument('--seed', type=int, default=SEED)
    a = ap.parse_args()

    C.STAR_TRACKER_MODEL = 'terma'
    C.IMU_MODEL = 'safran'

    variant = a.variant
    run_index = a.run_index
    seed = a.seed
    n_runs = run_index + 1

    theta, wp5 = _wp5_theta(variant)

    # ---------- off-line ----------
    bp_off = default_bp(variant)
    _set_wp5(bp_off, theta, variant)
    bp_off.record_history = True
    bp_off.history_run = run_index
    bp_off.online_tune = False
    res_off = sad_py.run_mission_batch(n_runs, seed, bp_off)
    off_kpis = _kpis(res_off, run_index)
    t_off, err_off = _extract_hist(res_off)

    # ---------- on-line ----------
    bp_on = default_bp(variant)
    _set_wp5(bp_on, theta, variant)
    bp_on.record_history = True
    bp_on.history_run = run_index
    res_on, logs = run_online(variant, N=n_runs, seed=seed, bp=bp_on,
                              theta0=theta, horizon=1000, j_norm='nll')
    on_kpis = _kpis(res_on, run_index)
    t_on, err_on = _extract_hist(res_on)

    out = {
        'variant': variant, 'seed': seed, 'run_index': run_index,
        'n_runs': n_runs, 'horizon': 1000, 'j_norm': 'nll',
        'sensors': 'realistic',
        'wp5_params': {n: float(v) for n, v in
                       zip(space(variant)[0], theta)},
        'wp5_source': 'qraukf_result_%s_terma_%s.json' % (variant, variant),
        'offline': {**off_kpis,
                    'track_arcsec': off_kpis['track_deg'] * DEG_TO_ARCSEC,
                    'settle_arcsec': off_kpis['settle_deg'] * DEG_TO_ARCSEC,
                    'max_arcsec': off_kpis['max_deg'] * DEG_TO_ARCSEC},
        'online': {**on_kpis,
                   'track_arcsec': on_kpis['track_deg'] * DEG_TO_ARCSEC,
                   'settle_arcsec': on_kpis['settle_deg'] * DEG_TO_ARCSEC,
                   'max_arcsec': on_kpis['max_deg'] * DEG_TO_ARCSEC,
                   'relaunches': len(logs.get(run_index, [])),
                   'changes': sum(1 for h in logs.get(run_index, [])
                                  if h.get('changed')),
                   'relaunches_detail': logs.get(run_index, [])},
        'series': {
            'offline': {'t': [float(x) for x in t_off],
                        'error_arcsec': [float(x) * DEG_TO_ARCSEC
                                         for x in err_off]},
            'online': {'t': [float(x) for x in t_on],
                       'error_arcsec': [float(x) * DEG_TO_ARCSEC
                                        for x in err_on]},
        },
    }
    os.makedirs(RESULTS, exist_ok=True)
    out_path = os.path.join(RESULTS,
                            'compare_offline_online_run%d_%s.json'
                            % (run_index, variant))
    with open(out_path, 'w') as f:
        json.dump(out, f, indent=2, allow_nan=True)
    print('written:', out_path)
    print('offline track %.2f max %.2f | online track %.2f max %.2f | '
          'relaunches %d changes %d' % (
              out['offline']['track_arcsec'], out['offline']['max_arcsec'],
              out['online']['track_arcsec'], out['online']['max_arcsec'],
              out['online']['relaunches'], out['online']['changes']))


if __name__ == '__main__':
    main()
