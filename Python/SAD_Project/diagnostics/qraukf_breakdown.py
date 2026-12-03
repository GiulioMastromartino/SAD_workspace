"""Break `qraukf_step` down into its components, from the kernel timing registry.

The filter is 85-93 % of the two-head kernel, so the mission-level
`qraukf_step` slot hides where the time actually goes.  The filter now records
its internals with the same ``SAD_TIME`` registry:

    qraukf_sigma_meas   build_sigma (LLT + sigma points) for the update
    qraukf_meas_model   per-sigma quaternion measurement residuals
    qraukf_meas_cov     innovation mean, S and Pxz accumulation, R0
    qraukf_meas_solve   gate, NIS, LDLT gain, state/covariance update
    qraukf_adapt        on-line R adaptation window
    qraukf_gauge        declared per-head gauge projection
    qraukf_sigma_pred   build_sigma for the time update
    qraukf_predict      sigma propagation, tangent mean, Pbar
    qraukf_noise        process-noise injection + symmetrisation
    qraukf_coast        dropout covariance inflation
    qraukf_rate_model   nominal-rate torque model (non-IMU rate sources)
    qraukf_rate_meas    IMU-vs-model rate measurement (hybrid source)

This driver runs three configurations so the aggregate is separated:

  full     the design point: four-member bank, two heads (1 x 12-state
           primary + 3 x 9-state members);
  primary  the 12-state primary alone (one filter call per step);
  single   the 9-state single-head filter alone.

    PYTHONPATH=.:SAD_Project/python env/bin/python \
        -m SAD_Project.diagnostics.qraukf_breakdown

Writes ``results_diagnostics/qraukf_components.json``.

Caveat: each component costs two clock reads, so the absolute milliseconds are
~8-10 % higher than an untimed run and the smallest slots (adapt/gauge/coast)
are over-weighted.  The share of the large slots is the number to quote.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'python'))

import SAD_Project.optimization.bank_optimizer as B
import SAD_Project.optimization.bank_params as BP
import SAD_Project.optimization.st_performance as SP
import sad_py

HERE = os.path.dirname(__file__)
ROOT = os.path.join(HERE, '..')
DEFAULT_VECTOR = os.path.join(ROOT, 'results_opt',
                              'bank_result_bank4_twohead_v2.json')
DEFAULT_OUT = os.path.join(ROOT, 'results_diagnostics',
                           'qraukf_components.json')

CHILDREN = [
    'qraukf_sigma_meas', 'qraukf_meas_model', 'qraukf_meas_cov',
    'qraukf_meas_solve', 'qraukf_adapt', 'qraukf_gauge',
    'qraukf_sigma_pred', 'qraukf_predict', 'qraukf_noise',
    'qraukf_coast', 'qraukf_rate_model', 'qraukf_rate_meas',
]
# Sub-slots are subsets of the children above, not additional cost; print
# them but keep them out of the sum.  zero_predict is a duplicate view of the
# dt==0 time updates (already inside sigma_pred/predict/noise).
NESTED = [
    'qraukf_build_llt', 'qraukf_build_points',
    'qraukf_solve_gate', 'qraukf_solve_factor', 'qraukf_solve_gain',
    'qraukf_solve_cov', 'qraukf_zero_predict',
]

CONFIGS = [
    ('full', 4, 2, 'four-member bank, two heads (design point)'),
    ('primary', 1, 2, '12-state primary only'),
    ('single', 1, 1, '9-state single head only'),
]


def _theta(path):
    J = json.load(open(path))
    names, _, _ = BP.space(4)
    return np.array([J['params'][n] for n in names], float)


def _run(th, perf, seed, bank_n, heads, tangent):
    if perf is None:
        bp = B._bp(th, 4, True)
    else:
        bp = B._bp(th, 4, True, st_performance=perf)
    bp.track_dt = 0.2
    bp.imu_model = 2
    bp.est_bank_n = int(bank_n)
    bp.qraukf_n_st_heads = int(heads)
    if heads >= 2:
        bp.st_secondary = 2
        bp.st2_mount_cant_deg = 100.0
        bp.st2_mount_azim_deg = 180.0
    else:
        bp.st_secondary = 0
    bp.ctrl_use_est = True
    bp.qraukf_tangent_predict = bool(tangent)
    bp.timing = True
    return sad_py.run_mission_batch(1, seed, bp)


def _aggregate(th, perf, seeds, bank_n, heads, tangent=False):
    runs = [_run(th, perf, s, bank_n, heads, tangent) for s in seeds]
    ns, calls = {}, {}
    for r in runs:
        for k, v in r['timing']['ns'].items():
            kk = k.strip()
            ns[kk] = ns.get(kk, 0.0) + v
        for k, v in r['timing']['calls'].items():
            kk = k.strip()
            calls[kk] = calls.get(kk, 0) + int(v)
    n = len(runs)
    steps = sum(r['timing']['steps'] for r in runs) / n
    batch = sum(r['timing']['batch_ms'] for r in runs) / n
    q_ms = ns['qraukf_step'] / 1e6 / n
    q_calls = calls['qraukf_step'] / n
    rows = []
    for k in CHILDREN + NESTED:
        ms = ns.get(k, 0.0) / 1e6 / n
        c = calls.get(k, 0) / n
        c_tot = calls.get(k, 0)
        rows.append(dict(slot=k, ms=ms,
                         pct=100.0 * ms / q_ms if q_ms else 0.0,
                         calls_per_run=c,
                         calls_per_step=c / steps if steps else 0.0,
                         ns_per_call=(ns.get(k, 0.0) / c_tot) if c_tot else 0.0))
    child_ms = sum(r['ms'] for r in rows if r['slot'] in CHILDREN)
    return dict(bank_n=bank_n, heads=heads, seeds=[int(s) for s in seeds],
                steps_per_run=steps, qraukf_ms=q_ms, batch_ms=batch,
                qraukf_pct=100.0 * q_ms / batch if batch else 0.0,
                calls_per_step=q_calls / steps if steps else 0.0,
                child_ms=child_ms,
                unattributed_ms=q_ms - child_ms, rows=rows)


def _print(label, desc, d):
    print('\n=== %s: %s ===' % (label, desc))
    print('qraukf_step %.1f ms/run (%.1f%% of batch %.1f), %.2f calls/step'
          % (d['qraukf_ms'], d['qraukf_pct'], d['batch_ms'],
             d['calls_per_step']))
    print('%-22s %9s %7s %11s %10s'
          % ('component', 'ms/run', '% step', 'calls/step', 'ns/call'))
    for r in d['rows']:
        tag = '  ' if r['slot'] in NESTED else ''
        print('%s%-22s %9.3f %6.1f%% %11.3f %10.1f'
              % (tag, r['slot'], r['ms'], r['pct'], r['calls_per_step'],
                 r['ns_per_call']))
    print('%-22s %9.3f %6.1f%%' % ('sum children', d['child_ms'],
                                   100.0 * d['child_ms'] / d['qraukf_ms']))
    print('%-22s %9.3f %6.1f%%' % ('unattributed', d['unattributed_ms'],
                                   100.0 * d['unattributed_ms'] / d['qraukf_ms']))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--vector', default=DEFAULT_VECTOR)
    ap.add_argument('--seeds', default='7000,7001,7002,7003,7004,7005')
    ap.add_argument('--sensor', choices=('v2', 'v3'), default='v3',
                    help='v3 = performance replica (faster, same filter cost)')
    ap.add_argument('--la', action='store_true',
                    help='use the experimental tangent-space predict')
    ap.add_argument('--out', default=DEFAULT_OUT)
    a = ap.parse_args()

    seeds = [int(x) for x in a.seeds.split(',') if x.strip()]
    th = _theta(a.vector)
    perf = SP.load() if a.sensor == 'v3' else None

    out = dict(sensor=a.sensor, vector=os.path.abspath(a.vector),
               tangent_predict=bool(a.la), configs={})
    for label, bank_n, heads, desc in CONFIGS:
        d = _aggregate(th, perf, seeds, bank_n, heads, a.la)
        d['description'] = desc
        out['configs'][label] = d
        _print(label, desc, d)

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, 'w', encoding='utf-8') as f:
        json.dump(out, f, indent=2)
    print('\nwrote %s' % a.out)


if __name__ == '__main__':
    main()