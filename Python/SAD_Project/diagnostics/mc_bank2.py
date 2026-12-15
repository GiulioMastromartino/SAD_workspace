"""MC kernel with the 2-member {m0 low, m3 coast} bank.

The four-member design point is effectively two members in flight: m0 is
published 95 % of the mission, m3 (coast) 5 %, and m1/m2 (mid/high rate) are
never selected at the 0.2 s track cadence.  This script rebuilds the bank as
{n_members=2, bank1 <- m3}; `resolve()` clamps mid/high/coast to the last
member, so m3 covers all standby bands.

    PYTHONPATH=.:SAD_Project/python env/bin/python \
        -m SAD_Project.diagnostics.mc_bank2 --runs 1000 --workers 4 --skip

Writes ``results_diagnostics/mc1000_bank2_skip.json`` (or --out).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = os.path.dirname(__file__)
ROOT = os.path.join(HERE, '..', '..')
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(HERE, '..', 'python'))

VECTOR = os.path.join(HERE, '..', 'results_opt',
                      'bank_result_bank4_twohead_v2.json')
FIELDS = ('kind', 'alpha', 'gamma', 'q_obs', 'q_gyro', 'q_bias', 'rho',
          'delta', 'gate_sigma', 'rate_source')
KEYS = ('est_att_rms_track', 'est_att_max', 'est_att_rms_quiet',
        'est_att_max_track', 'est_nis_mean', 'est_nis_cover95',
        'est_nees_att_mean', 'est_st_bias_diff_err_rms',
        'est_st_bias_err_rms', 'point_raw_rms_deg', 'final_rate',
        'fuel_used', 'failed', 'reached_track')


def select_low_and_coast(bp):
    bp.est_bank_n = 2
    for field in FIELDS:
        setattr(bp.bank1, field, getattr(bp.bank3, field))


def make_bp(sensor='v3', skip=True, theta=None):
    import SAD_Project.optimization.bank_optimizer as B
    import SAD_Project.optimization.bank_params as BP
    import SAD_Project.optimization.st_performance as SP
    if theta is None:
        with open(VECTOR) as stream:
            params = json.load(stream)['params']
        names, _, _ = BP.space(4)
        theta = np.array([params[x] for x in names], float)
    if sensor == 'v3':
        bp = B._bp(theta, 4, True, two_head=True, st_performance=SP.load())
    else:
        bp = B._bp(theta, 4, True, two_head=True)
    bp.track_dt = 0.2
    bp.imu_model = 2
    bp.st_secondary = 2
    bp.qraukf_n_st_heads = 2
    # the primary/secondary placement and the roll budget come from _bp's
    # two_head block (the roll-aware CMA, results_opt/st_pair_result_roll.json)
    bp.ctrl_use_est = True
    bp.qraukf_skip_zero_predict = bool(skip)
    select_low_and_coast(bp)
    bp.record_history = False
    return bp


def run_chunk(args):
    seed, n, sensor, skip = args
    import sad_py
    bp = make_bp(sensor, skip)
    t0 = time.perf_counter()
    r = sad_py.run_mission_batch(n, seed, bp)
    wall = time.perf_counter() - t0
    out = {k: np.asarray(r[k], float).tolist() for k in KEYS}
    pub = np.asarray(r['bank_pub'], float).reshape(-1, 4)
    out['bank_pub'] = pub.mean(axis=0).tolist()
    out['wall'] = wall
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', type=int, default=1000)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--sensor', choices=('v2', 'v3'), default='v3')
    ap.add_argument('--skip', action='store_true', default=True)
    ap.add_argument('--no-skip', dest='skip', action='store_false')
    ap.add_argument('--seed', type=int, default=700000)
    ap.add_argument('--out', default=os.path.join(
        HERE, '..', 'results_diagnostics', 'mc1000_bank2_skip.json'))
    a = ap.parse_args()

    t0 = time.perf_counter()
    chunk = max(1, a.runs // a.workers)
    args = [(a.seed + i * chunk, chunk, a.sensor, a.skip)
            for i in range(a.workers)]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        parts = list(pool.map(run_chunk, args))
    wall = time.perf_counter() - t0

    data = {k: np.concatenate([np.asarray(p[k], float) for p in parts])
            for k in KEYS}
    pub = np.mean([np.asarray(p['bank_pub'], float) for p in parts], axis=0)

    def st(v):
        v = v[np.isfinite(v)]
        return dict(n=int(v.size), mean=float(v.mean()),
                    std=float(v.std(ddof=1)) if v.size > 1 else 0.0,
                    p50=float(np.percentile(v, 50)),
                    p90=float(np.percentile(v, 90)),
                    worst=float(np.max(v)))

    summary = {k: st(data[k]) for k in KEYS}
    summary['failures'] = int(np.sum(data['failed']))
    summary['reached'] = int(np.sum(data['reached_track']))
    summary['publish'] = [float(x) for x in pub]
    summary['wall_s'] = wall
    summary['runs_per_s'] = a.runs / wall

    print('2-member {m0,m3} + skip=%s, N=%d, %d workers: wall %.1f s  '
          '%.2f runs/s' % (a.skip, a.runs, a.workers, wall,
                           a.runs / wall))
    print('failures %d  reached %d  publish %s'
          % (summary['failures'], summary['reached'],
             [round(x, 3) for x in summary['publish']]))
    print('%-26s %10s %10s %10s %10s %10s'
          % ('metric', 'mean', 'std', 'p50', 'p90', 'worst'))
    for k in ('est_att_rms_track', 'est_att_max', 'est_att_rms_quiet',
              'est_nis_mean', 'est_nis_cover95', 'est_nees_att_mean',
              'est_st_bias_diff_err_rms', 'point_raw_rms_deg',
              'final_rate', 'fuel_used'):
        s = summary[k]
        print('%-26s %10.3g %10.3g %10.3g %10.3g %10.3g'
              % (k, s['mean'], s['std'], s['p50'], s['p90'], s['worst']))

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, 'w', encoding='utf-8') as f:
        json.dump(dict(summary=summary,
                       rows={k: data[k].tolist() for k in KEYS}), f,
                  indent=2)
    print('wrote %s' % a.out)


if __name__ == '__main__':
    main()