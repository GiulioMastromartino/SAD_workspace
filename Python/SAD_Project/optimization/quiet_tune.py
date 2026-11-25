"""Tighten the cadence vector against the *steady-state* metric, NIS >= 2.

The MC verdict was a trade: the 1 s-tuned vector is 6 % more precise in quiet
tracking (61.9" vs 65.6", 408 sigma, 2000/2000 runs) while the cadence vector
wins the mission RMS and is consistent (NIS 2.49 against the ideal 3).  The
cadence vector therefore has ~1.5 NIS units of headroom before it becomes
over-confident -- that is the margin this pass spends on precision.

Three global multipliers scale the whole bank (so the per-member structure the
cadence search found is preserved):

    k_gamma, k_qgyro, k_qbias      (log-space, 0.05 .. 20)

Objective: quiet-band RMS + penalties for NIS outside [2, 5] + a light mission
term, so precision cannot be bought with transients.

    python -m SAD_Project.optimization.quiet_tune --generations 25
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import cma

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'python'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'Python'))

import SAD_Project.optimization.bank_optimizer as B
import SAD_Project.optimization.bank_params as BP
import sad_py

NAMES = ['k_gamma', 'k_qgyro', 'k_qbias']
BOUNDS = [(0.05, 20.0)] * 3
X0 = [1.0, 1.0, 1.0]
NIS_LO, NIS_HI = 2.0, 5.0


def theta(path):
    J = json.load(open(path))
    names, _, _ = BP.space(4)
    return np.array([J['params'][n] for n in names], float)


def apply(base_theta, k):
    """Scale gamma / q_gyro / q_bias of every member by k[0..2]."""
    names, _, _ = BP.space(4)
    th = np.array(base_theta, float)
    for i, n in enumerate(names):
        if n.endswith('gamma'):
            th[i] *= k[0]
        elif n.endswith('q_gyro'):
            th[i] *= k[1]
        elif n.endswith('q_bias'):
            th[i] *= k[2]
    return th


def run(th, seeds, runs, dt, fused, cant, azim):
    quiet, mission, nis = [], [], []
    for sd in seeds:
        bp = B._bp(th, 4, True)
        bp.track_dt = float(dt)
        if fused:
            bp.st_secondary = 2
            bp.st2_mount_cant_deg = float(cant)
            bp.st2_mount_azim_deg = float(azim)
        r = sad_py.run_mission_batch(int(runs), int(sd), bp)
        g = lambda key: np.asarray(r.get(key, [np.nan]), float)
        quiet.append(np.nanmean(g('est_att_rms_quiet')) * 3600.0)
        mission.append(np.nanmean(g('est_att_rms')) * 3600.0)
        nis.append(np.nanmean(g('est_nis_mean')))
    return float(np.mean(quiet)), float(np.mean(mission)), float(np.mean(nis))


def cost(q, m, n):
    pen = 10.0 * max(0.0, NIS_LO - n) + 10.0 * max(0.0, n - NIS_HI)
    return q + pen + 0.2 * m


def main():
    here = os.path.dirname(__file__)
    ap = argparse.ArgumentParser()
    ap.add_argument('--base', default=os.path.join(here, '..', 'results_opt',
                                                   'bank_result_bank4_dt02.json'))
    ap.add_argument('--generations', type=int, default=25)
    ap.add_argument('--popsize', type=int, default=8)
    ap.add_argument('--sigma0', type=float, default=0.35)
    ap.add_argument('--seed', type=int, default=3)
    ap.add_argument('--seeds', nargs='+', type=int, default=[4242, 91])
    ap.add_argument('--runs', type=int, default=12)
    ap.add_argument('--dt', type=float, default=0.2)
    ap.add_argument('--fused', action='store_true', default=True)
    ap.add_argument('--cant', type=float, default=100.0)
    ap.add_argument('--azim', type=float, default=180.0)
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--tag', default='quiet')
    a = ap.parse_args()

    base = theta(a.base)
    q0, m0, n0 = run(base, a.seeds, a.runs, a.dt, a.fused, a.cant, a.azim)
    print('baseline (cadence vector): quiet %.1f"  mission %.1f"  NIS %.2f' % (q0, m0, n0))

    lo = [np.log(b[0]) for b in BOUNDS]
    hi = [np.log(b[1]) for b in BOUNDS]
    es = cma.CMAEvolutionStrategy([np.log(v) for v in X0], float(a.sigma0), inopts={
        'bounds': [lo, hi], 'popsize': int(a.popsize), 'seed': int(a.seed), 'verbose': -9})
    pool = ThreadPoolExecutor(max_workers=max(1, a.workers))
    best_k, best_cost, best_val = np.ones(3), np.inf, (q0, m0, n0)
    t0 = time.perf_counter()
    try:
        for gen in range(a.generations):
            xs = es.ask()
            ks = [np.exp(np.array(x)) for x in xs]
            res = [f.result() for f in
                   [pool.submit(run, apply(base, k), a.seeds, a.runs, a.dt,
                                a.fused, a.cant, a.azim) for k in ks]]
            costs = [cost(*r) for r in res]
            es.tell(xs, costs)
            j = int(np.argmin(costs))
            if costs[j] < best_cost:
                best_cost, best_k, best_val = float(costs[j]), ks[j].copy(), res[j]
            if (gen + 1) % 5 == 0 or gen == 0:
                print('gen %2d  best %.1f  (k %s -> quiet %.1f"  NIS %.2f)'
                      % (gen + 1, min(costs), np.round(ks[j], 2), res[j][0], res[j][2]),
                      flush=True)
    finally:
        pool.shutdown()

    print('\nbest multipliers: k_gamma %.2f  k_qgyro %.2f  k_qbias %.2f'
          % tuple(best_k))
    print('  quiet %.1f" -> %.1f"   mission %.1f" -> %.1f"   NIS %.2f -> %.2f'
          % (q0, best_val[0], m0, best_val[1], n0, best_val[2]))
    print('  time %.1f s' % (time.perf_counter() - t0))

    th_best = apply(base, best_k)
    names, _, _ = BP.space(4)
    out = os.path.join(here, '..', 'results_opt', 'bank_result_%s.json' % a.tag)
    J = json.load(open(a.base))
    J['params'] = {n: float(v) for n, v in zip(names, th_best)}
    J['note'] = ('tightened against the steady-state metric with NIS >= 2 (quiet tune): '
                 'multipliers gamma x%.2f, q_gyro x%.2f, q_bias x%.2f on %s'
                 % (*best_k, os.path.basename(a.base)))
    with open(out, 'w') as f:
        json.dump(J, f, indent=2)
    print('wrote %s' % out)


if __name__ == '__main__':
    main()