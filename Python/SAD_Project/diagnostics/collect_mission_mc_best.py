"""Re-run each variant's best on-line mission run with per-update history.

For each variant (imu / actuator / hybrid), loads the best run index from
``results_opt/mission_mc_best_runs.json`` (selected by minimum online track RMS
in ``online_mission_N1000.json``), then re-runs the closed-loop mission batch
with ``N = best_run_index + 1``, ``seed = 100042``, ``record_history = True``
and ``history_run = best_run_index``:

* off-line  (``online_tune = False``) -- the same run held at the off-line preset
* on-line   (``online_tune = True`` with the TunerHook from online_mission.py)  --
  the same run with the on-line tuning loop active

Because the batch uses a single CRN seed, the first ``best_run_index + 1`` runs
of a fresh batch reproduce the original MC runs 0..best_run_index, so the
recorded history for run ``best_run_index`` matches the original MC run.

Writes ``results_opt/mission_mc_<variant>_best.json`` containing ``hist_t`` and
``hist_est_err_deg`` for both configurations plus the track/settle/max RMS KPIs.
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

import sad_py  # noqa: E402
from SAD_Project.core import config as C  # noqa: E402
from SAD_Project.optimization.online_mission import (  # noqa: E402
    run_offline, run_online, default_bp)

RESULTS = os.path.join(ROOT, 'results_opt')
SEED = 100042


def collect(variant, best_index):
    bp = default_bp(variant)
    bp.record_history = True
    bp.history_run = int(best_index)

    # Off-line history for the best run.
    bp_off = default_bp(variant)
    bp_off.record_history = True
    bp_off.history_run = int(best_index)
    bp_off.online_tune = False
    res_off = sad_py.run_mission_batch(int(best_index) + 1, SEED, bp_off)
    off_hist = _extract_hist(res_off)

    # On-line history for the best run (same CRN, tuner active).
    res_on, _logs = run_online(variant, N=int(best_index) + 1, seed=SEED,
                               bp=bp, horizon=1000)
    on_hist = _extract_hist(res_on)

    return {
        'variant': variant,
        'best_run_index': int(best_index),
        'seed': SEED,
        'offline': {
            'hist_t': [float(x) for x in off_hist['t']],
            'hist_est_err_deg': [float(x) for x in off_hist['err']],
            'est_att_rms_track': float(res_off['est_att_rms_track'][best_index]),
            'est_att_rms_settle': float(res_off['est_att_rms_settle'][best_index]),
            'est_att_max': float(res_off['est_att_max'][best_index]),
        },
        'online': {
            'hist_t': [float(x) for x in on_hist['t']],
            'hist_est_err_deg': [float(x) for x in on_hist['err']],
            'est_att_rms_track': float(res_on['est_att_rms_track'][best_index]),
            'est_att_rms_settle': float(res_on['est_att_rms_settle'][best_index]),
            'est_att_max': float(res_on['est_att_max'][best_index]),
        },
    }


def _extract_hist(res):
    t = np.asarray(res['hist_t'], dtype=float)
    err = np.asarray(res['hist_est_err_deg'], dtype=float)
    return {'t': t, 'err': err}


def main():
    with open(os.path.join(RESULTS, 'mission_mc_best_runs.json')) as f:
        best = json.load(f)
    os.makedirs(RESULTS, exist_ok=True)
    C.STAR_TRACKER_MODEL = 'terma'
    C.IMU_MODEL = 'safran'
    for entry in best:
        variant = entry['variant']
        print(f'collecting {variant} best run {entry["best_run_index"]} ...',
              flush=True)
        data = collect(variant, entry['best_run_index'])
        out_path = os.path.join(RESULTS,
                                'mission_mc_%s_best.json' % variant)
        with open(out_path, 'w') as f:
            json.dump(data, f, indent=2, allow_nan=True)
        print('written:', out_path)
        print('  offline  track=%.4f settle=%.4f max=%.4f deg' % (
            data['offline']['est_att_rms_track'],
            data['offline']['est_att_rms_settle'],
            data['offline']['est_att_max']))
        print('  online   track=%.4f settle=%.4f max=%.4f deg' % (
            data['online']['est_att_rms_track'],
            data['online']['est_att_rms_settle'],
            data['online']['est_att_max']))
        print('  hist t: %d samples, err: %d samples' % (
            len(data['offline']['hist_t']), len(data['offline']['hist_est_err_deg'])))


if __name__ == '__main__':
    main()
