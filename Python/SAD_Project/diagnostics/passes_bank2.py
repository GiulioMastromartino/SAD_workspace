"""Per-pass 1000-run MC on the 2-member {m0,m3} + skip design point.

Same seeds / geometry as ``mc_bank2.py`` (``--seed`` default 700000), but
each run records its history and the in-pass p50/r68/r95 are computed, so the
per-pass lead (``POINT_LEAD_S=10``, ``POINT_LEAD2_S=60``) can be compared
against ``passes1000_bank2_skip.json``.

    PYTHONPATH=.:SAD_Project/python env/bin/python \
        -m SAD_Project.diagnostics.passes_bank2 --runs 1000 --workers 4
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

from SAD_Project.diagnostics.mc_bank2 import make_bp  # noqa: E402
from SAD_Project.diagnostics.perf_calibrated_control import (  # noqa: E402
    _pass_metrics)
import SAD_Project.optimization.pointing_map as PM  # noqa: E402

METRICS = ('p50', 'r68', 'r95')


def one(seed, sensor, skip, lead1=None, lead2=None):
    import sad_py
    bp = make_bp(sensor, skip)
    if lead1 is not None:
        bp.point_lead_s = float(lead1)
    if lead2 is not None:
        bp.point_lead2_s = float(lead2)
    bp.record_history = True
    bp.history_run = 0
    r = sad_py.run_mission_batch(1, seed, bp)
    t = np.asarray(r['hist_t'], float)
    q = np.asarray(r['hist_q'], float).reshape(len(t), 4)
    rv = np.asarray(r['hist_r'], float).reshape(len(t), 3)
    pt = np.asarray(r['hist_point_raw_ang_deg'], float)
    vis = np.asarray(r['hist_point_vis'], float) > 0.5
    keep = vis & np.isfinite(pt) & (pt <= 1.0) & (t >= 600.0)
    lab, _ = PM.passes(t, vis)
    out = dict(seed=int(seed),
               fail=int(np.asarray(r['failed'])[0]),
               est=float(np.asarray(r['est_att_rms_track'])[0]),
               prms=float(np.asarray(r['point_raw_rms_deg'])[0]))
    for pr in range(2):
        m = _pass_metrics(t, q, rv, pt, keep, lab, pr)
        for k in METRICS:
            out['p%d_%s' % (pr + 1, k)] = m[k]
    return out


def run_chunk(args):
    seed0, n, sensor, skip, lead1, lead2 = args
    return [one(seed0 + i, sensor, skip, lead1, lead2) for i in range(n)]


def st(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    return dict(n=int(v.size), mean=float(v.mean()),
                std=float(v.std(ddof=1)) if v.size > 1 else 0.0,
                p50=float(np.percentile(v, 50)),
                p90=float(np.percentile(v, 90)),
                worst=float(np.max(v)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', type=int, default=1000)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--sensor', choices=('v2', 'v3'), default='v3')
    ap.add_argument('--skip', action='store_true', default=True)
    ap.add_argument('--no-skip', dest='skip', action='store_false')
    ap.add_argument('--seed', type=int, default=700000)
    ap.add_argument('--lead1', type=float, default=None)
    ap.add_argument('--lead2', type=float, default=None)
    ap.add_argument('--out', default=os.path.join(
        HERE, '..', 'results_diagnostics',
        'passes1000_bank2_skip_pp1060.json'))
    a = ap.parse_args()

    t0 = time.perf_counter()
    chunk = max(1, a.runs // a.workers)
    args = [(a.seed + i * chunk, chunk, a.sensor, a.skip, a.lead1, a.lead2)
            for i in range(a.workers)]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        parts = list(pool.map(run_chunk, args))
    wall = time.perf_counter() - t0

    rows = [x for p in parts for x in p]
    summary = dict(
        wall_s=wall,
        runs=len(rows),
        failures=int(sum(r['fail'] for r in rows)),
        seed=a.seed,
        skip=a.skip,
        passes={})
    for pr in (1, 2):
        summary['passes']['pass%d' % pr] = {
            k: st([r['p%d_%s' % (pr, k)] for r in rows]) for k in METRICS}
    summary['est'] = st([r['est'] for r in rows])
    summary['point_raw_rms_deg'] = st([r['prms'] for r in rows])

    print('per-pass MC, %d runs, %d workers: wall %.1f s  %.2f runs/s  '
          'failures %d' % (len(rows), a.workers, wall,
                           len(rows) / wall, summary['failures']))
    for pr in (1, 2):
        for k in METRICS:
            s = summary['passes']['pass%d' % pr][k]
            print('  pass%d %-4s mean %9.2f  p50 %9.2f  p90 %9.2f  worst %9.2f'
                  % (pr, k, s['mean'], s['p50'], s['p90'], s['worst']))
    print('  est mean %.2f"  point_raw_rms mean %.1f"'
          % (3600 * summary['est']['mean'],
             3600 * summary['point_raw_rms_deg']['mean']))

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, 'w', encoding='utf-8') as f:
        json.dump(dict(summary=summary, rows=rows), f, indent=2)
    print('wrote %s' % a.out)


if __name__ == '__main__':
    main()