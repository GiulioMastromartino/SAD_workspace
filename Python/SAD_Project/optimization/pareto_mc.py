"""Paired MC of several bank vectors: the steady-state / consistency trade.

    python -m SAD_Project.optimization.pareto_mc --runs 1000

Runs every vector in --vectors on the same seed block (paired), at the testing
configuration (0.2 s cadence, second head fused) and reports, per vector, the
per-run quiet-band error, the mission RMS and the NIS, with the paired
difference against the first vector and its standard error.
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'python'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'Python'))

import SAD_Project.optimization.bank_optimizer as B
import SAD_Project.optimization.bank_params as BP
import SAD_Project.optimization.quiet_tune as QT
import sad_py

DEFAULT_VECTORS = [
    ('old (1 s vec)', 'bank_current.json', None),
    ('cadence', 'bank_result_bank4_dt02.json', None),
    ('tight (NIS 5)', 'bank_result_quiet.json', None),
    ('mid (NIS ~3.9)', 'bank_result_bank4_dt02.json', (0.52, 0.91, 0.88)),
]


def main():
    here = os.path.dirname(__file__)
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', type=int, default=1000)
    ap.add_argument('--threads', type=int, default=6)
    ap.add_argument('--dt', type=float, default=0.2)
    ap.add_argument('--seed', type=int, default=300000)
    ap.add_argument('--cant', type=float, default=100.0)
    ap.add_argument('--azim', type=float, default=180.0)
    ap.add_argument('--out', default=os.path.join(here, '..', 'results_opt',
                                                  'pareto_mc.json'))
    a = ap.parse_args()

    ro = os.path.join(here, '..', 'results_opt')
    vectors = []
    for lbl, f, mult in DEFAULT_VECTORS:
        th = QT.theta(os.path.join(ro, f))
        if mult is not None:
            th = QT.apply(th, mult)
        vectors.append((lbl, th))

    chunk = int(np.ceil(a.runs / a.threads))
    seeds = [a.seed + i for i in range(a.runs)]
    chunks = [seeds[i:i + chunk] for i in range(0, len(seeds), chunk)]
    tasks = [(vi, ci, c) for vi in range(len(vectors)) for ci, c in enumerate(chunks)]
    print('MC: %d vectors x %d runs, dt %.1f s, %d threads'
          % (len(vectors), a.runs, a.dt, a.threads))

    res = {vi: [None] * len(chunks) for vi in range(len(vectors))}

    def one(t):
        vi, ci, c = t
        lbl, th = vectors[vi]
        bp = B._bp(th, 4, True)
        bp.track_dt = a.dt
        bp.st_secondary = 2
        bp.st2_mount_cant_deg, bp.st2_mount_azim_deg = a.cant, a.azim
        r = sad_py.run_mission_batch(len(c), int(c[0]), bp)
        g = lambda k: np.asarray(r.get(k, np.full(len(c), np.nan)), float)
        return vi, ci, dict(quiet=g('est_att_rms_quiet') * 3600.0,
                            mission=g('est_att_rms') * 3600.0,
                            nis=g('est_nis_mean'))

    t0 = time.perf_counter()
    done = 0
    with ThreadPoolExecutor(max_workers=max(1, a.threads)) as pool:
        for vi, ci, d in pool.map(one, tasks):
            res[vi][ci] = d
            done += 1
            if done % 4 == 0:
                print('  %d/%d chunks (%.0f s)' % (done, len(tasks),
                                                   time.perf_counter() - t0), flush=True)
    wall = time.perf_counter() - t0

    data = {}
    for vi, (lbl, _) in enumerate(vectors):
        data[lbl] = {k: np.concatenate([r[k] for r in res[vi]])
                     for k in ('quiet', 'mission', 'nis')}

    base = data[vectors[0][0]]
    print('\n%-16s %10s %10s %7s %12s' % ('vector', 'quiet["]', 'mission["]', 'NIS',
                                          'dquiet vs old'))
    summary = {}
    for lbl, _ in vectors:
        d = data[lbl]
        ok = np.isfinite(d['quiet']) & np.isfinite(base['quiet'])
        dq = d['quiet'][ok] - base['quiet'][ok]
        sem = float(np.std(dq, ddof=1) / np.sqrt(ok.sum()))
        print('%-16s %10.2f %10.2f %7.2f %12.2f  (sem %.2f, %.0f sigma, wins %d/%d)'
              % (lbl, np.nanmean(d['quiet']), np.nanmean(d['mission']),
                 np.nanmean(d['nis']), dq.mean(), sem,
                 abs(dq.mean()) / max(sem, 1e-12), int((dq < 0).sum()), ok.sum()))
        summary[lbl] = dict(quiet=float(np.nanmean(d['quiet'])),
                            mission=float(np.nanmean(d['mission'])),
                            nis=float(np.nanmean(d['nis'])),
                            dquiet=float(dq.mean()), sem=sem,
                            wins=int((dq < 0).sum()), n=int(ok.sum()))
    print('\nwall %.0f s for %d runs' % (wall, len(vectors) * a.runs))
    with open(a.out, 'w') as f:
        json.dump(dict(runs=a.runs, dt=a.dt, vectors=[v[0] for v in vectors],
                       summary=summary), f, indent=2)
    print('wrote %s' % a.out)


if __name__ == '__main__':
    main()