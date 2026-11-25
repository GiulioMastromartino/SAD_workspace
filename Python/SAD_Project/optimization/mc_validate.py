"""Monte-Carlo validation of two bank vectors, 10 000 runs each.

The paired 6-seed comparison showed a 3.7" quiet-band difference whose paired
error was only 0.2", i.e. the incumbent looked better on the steady state while
the re-tuned vector looked better on the mission RMS and on consistency.  This
settles it on a large sample: the same seed set for both vectors (so the
comparison stays paired), split over threads because the batch kernel is
single-threaded.

    python -m SAD_Project.optimization.mc_validate --runs 10000 --threads 7

Each run reports the per-run quiet-band estimate error (added for this study),
the mission RMS and the NIS, so the means carry a real standard error.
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
import sad_py

AS = 3600.0 * 180.0 / np.pi


def theta(path):
    J = json.load(open(path))
    names, _, _ = BP.space(4)
    return np.array([J['params'][n] for n in names], float)


def batch(path, seeds, dt, fused, cant, azim):
    bp = B._bp(theta(path), 4, True)
    bp.track_dt = float(dt)
    if fused:
        bp.st_secondary = 2
        bp.st2_mount_cant_deg = float(cant)
        bp.st2_mount_azim_deg = float(azim)
    r = sad_py.run_mission_batch(len(seeds), int(seeds[0]), bp)
    g = lambda k: np.asarray(r.get(k, np.full(len(seeds), np.nan)), float)
    # both are reported in *degrees* by the kernel -> arcsec
    return dict(quiet=g('est_att_rms_quiet') * 3600.0,
                mission=g('est_att_rms') * 3600.0, nis=g('est_nis_mean'))


def main():
    here = os.path.dirname(__file__)
    ap = argparse.ArgumentParser()
    ap.add_argument('--old', default=os.path.join(here, '..', 'results_opt',
                                                  'bank_current.json'))
    ap.add_argument('--new', default=os.path.join(here, '..', 'results_opt',
                                                  'bank_result_bank4_dt02.json'))
    ap.add_argument('--runs', type=int, default=10000)
    ap.add_argument('--threads', type=int, default=7)
    ap.add_argument('--dt', type=float, default=0.2)
    ap.add_argument('--fused', action='store_true', default=True)
    ap.add_argument('--seed', type=int, default=200000)
    ap.add_argument('--cant', type=float, default=100.0)
    ap.add_argument('--azim', type=float, default=180.0)
    ap.add_argument('--out', default=os.path.join(here, '..', 'results_opt',
                                                  'mc_validation.json'))
    a = ap.parse_args()

    # identical seed sets for both vectors keeps the comparison paired
    chunk = int(np.ceil(a.runs / a.threads))
    seeds = [a.seed + i for i in range(a.runs)]
    chunks = [seeds[i:i + chunk] for i in range(0, len(seeds), chunk)]
    print('MC: %d runs per vector, %d chunks of <=%d, dt %.1f s, fused %s'
          % (a.runs, len(chunks), chunk, a.dt, a.fused))

    # One task per (vector, chunk): the batch kernel is single-threaded, so a
    # task per chunk is what actually fills the cores.  (Submitting one task per
    # *vector* left only two threads busy -- the chunks then ran sequentially.)
    tasks = [(0, i, c) for i, c in enumerate(chunks)] + \
            [(1, i, c) for i, c in enumerate(chunks)]
    t0 = time.perf_counter()
    results = {0: [None] * len(chunks), 1: [None] * len(chunks)}

    def one(task):
        which, idx, c = task
        path = a.old if which == 0 else a.new
        return which, idx, batch(path, c, a.dt, a.fused, a.cant, a.azim)

    done = 0
    with ThreadPoolExecutor(max_workers=max(1, a.threads)) as pool:
        for which, idx, res in pool.map(one, tasks):
            results[which][idx] = res
            done += 1
            if done % 2 == 0:
                print('  %d/%d chunks done (%.0f s)'
                      % (done, len(tasks), time.perf_counter() - t0), flush=True)
    wall = time.perf_counter() - t0
    old = {k: np.concatenate([r[k] for r in results[0]]) for k in results[0][0]}
    new = {k: np.concatenate([r[k] for r in results[1]]) for k in results[1][0]}
    t_old = t_new = wall / 2.0

    print('\n%-14s %12s %12s %13s %8s' % ('metric', 'old (1 s vec)', 'retuned',
                                          'paired diff', 'wins'))
    summary = {}
    for lbl, key in (('quiet rms ["]', 'quiet'), ('mission rms ["]', 'mission'),
                     ('NIS', 'nis')):
        o, n = old[key], new[key]
        ok = np.isfinite(o) & np.isfinite(n)
        d = n[ok] - o[ok]
        sem = float(np.std(d, ddof=1) / np.sqrt(ok.sum()))
        summary[key] = dict(old_mean=float(o[ok].mean()), new_mean=float(n[ok].mean()),
                            diff=float(d.mean()), diff_sem=sem,
                            wins=int((d < 0).sum()), n=int(ok.sum()))
        print('%-14s %12.2f %12.2f %13.2f %8d/%d  (diff sem %.2f, %.1f sigma)'
              % (lbl, o[ok].mean(), n[ok].mean(), d.mean(), (d < 0).sum(), ok.sum(),
                 sem, abs(d.mean()) / max(sem, 1e-12)))
    print('\nwall time %.0f s for %d runs (%.1f runs/s aggregate, %d threads)'
          % (wall, 2 * a.runs, 2 * a.runs / max(wall, 1e-9), a.threads))
    with open(a.out, 'w') as f:
        json.dump(dict(runs=a.runs, dt=a.dt, fused=a.fused, seed=a.seed, summary=summary),
                  f, indent=2)
    print('wrote %s' % a.out)


if __name__ == '__main__':
    main()