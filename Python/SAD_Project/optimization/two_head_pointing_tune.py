"""Re-tune the track-phase PD for the fused pair, with a 50 arcsec target.

The 100'' requirement was written for the single-head, 1 s configuration, whose
pointing is lag-limited at ``rate x 1.03 s`` (700-950'').  The fused pair at 0.2 s
already measures 43'' (pass 1) and 19'' (pass 2), so 50'' is reachable and the
question becomes: how much margin can the *controller* give on top of what the
existing gains -- tuned for the 1 s flight -- already deliver?

Objective: 0.5 median + 0.5 p90 of the in-pass pointing error of the fused pair
(closed on the estimate, 0.2 s), averaged over seeds.  Guards keep the settle
time, the attitude estimate and the peak rate where they are, so the search
cannot buy pointing with a slower or noisier vehicle.

    python -m SAD_Project.optimization.two_head_pointing_tune --generations 20

TESTING ONLY: enables ``st_secondary = 2`` and ``ctrl_use_est``.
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

# only the track-phase gains: the settle is a different phase and is guarded, not
# tuned, so a change here cannot hide behind a slower slew
NAMES = ['track_K', 'track_P', 'track_Ki']
BOUNDS = [(1e-3, 30.0), (1e-2, 120.0), (1e-9, 0.01)]
X0 = [9.1388, 7.2295, 0.0]

GUARD_SETTLE_S = 12.0
GUARD_EST_DEG = 0.20
GUARD_RATE_DEG_S = 2.5
TARGET_ARCSEC = 50.0


def bank_theta(path):
    J = json.load(open(path))
    names, _, _ = BP.space(4)
    return np.array([J['params'][n] for n in names], float)


def make_bp(th, gains, seed):
    bp = B._bp(th, 4, True)
    bp.track_dt = 0.2
    bp.ctrl_use_est = True
    bp.st_secondary = 2
    bp.st2_mount_cant_deg = 100.0
    bp.st2_mount_azim_deg = 180.0
    for n, v in zip(NAMES, gains):
        setattr(bp, n, float(v))
    bp.record_history = True
    return bp


def one_run(th, gains, seed):
    r = sad_py.run_mission_batch(1, int(seed), make_bp(th, gains, seed))
    t = np.array(r['hist_t'])
    raw = np.array(r['hist_point_raw_ang_deg'], float) * 3600.0
    vis = np.array(r['hist_point_vis'], float) > 0.5
    m = vis & np.isfinite(raw) & (raw <= 3600.0)
    settle = float(r['slew_settle'][0])
    est = 3600.0 * float(r['est_att_rms_track'][0])
    w = np.array(r['hist_w'], float).reshape(len(t), 3)
    wn = np.linalg.norm(w, axis=1) * 180.0 / np.pi
    rate = float(np.max(wn[t > 600.0]))          # track phase: the detumble is 40 deg/s
    if m.sum() < 50:
        return np.nan, settle, est, rate
    v = raw[m]
    return 0.5 * np.median(v) + 0.5 * np.percentile(v, 90), settle, est, rate


def evaluate(th, gains, seeds):
    loc = dict(NAMES=NAMES, BOUNDS=BOUNDS)
    def job(s):
        return one_run(th, gains, s)
    with ThreadPoolExecutor(max_workers=len(seeds)) as ex:
        res = list(ex.map(job, seeds))
    score = float(np.mean([r[0] for r in res]))
    pen = 0.0
    for _, settle, est, rate in res:
        if settle > GUARD_SETTLE_S:
            pen += 100.0 * (settle - GUARD_SETTLE_S)
        if est > GUARD_EST_DEG * 3600.0:
            pen += 0.5 * (est - GUARD_EST_DEG * 3600.0)
        if rate > GUARD_RATE_DEG_S:
            pen += 100.0 * (rate - GUARD_RATE_DEG_S)
    return score + pen, score, [r[0] for r in res]


def main():
    here = os.path.dirname(__file__)
    ap = argparse.ArgumentParser()
    ap.add_argument('--vector', default=os.path.join(here, '..', 'results_opt',
                                                     'bank_current.json'))
    ap.add_argument('--generations', type=int, default=20)
    ap.add_argument('--popsize', type=int, default=7)
    ap.add_argument('--seeds', type=int, default=3)
    ap.add_argument('--sigma0', type=float, default=0.35)
    ap.add_argument('--seed', type=int, default=990000)
    a = ap.parse_args()

    th = bank_theta(a.vector)
    seeds = [a.seed + 10 * i for i in range(a.seeds)]
    lo = np.array([b[0] for b in BOUNDS])
    hi = np.array([b[1] for b in BOUNDS])

    def to_x(v):
        return np.clip(np.asarray(v, float), lo, hi)

    # log-parameterisation keeps the gains positive
    def from_z(z):
        return to_x(np.exp(z))

    def to_z(v):
        return np.log(to_x(v))

    t0 = time.perf_counter()
    f0, s0, per0 = evaluate(th, X0, seeds)
    print('start: objective %.1f" (raw %.1f")  per-seed %s  [%.1f s]'
          % (f0, s0, np.round(per0, 0), time.perf_counter() - t0))
    if s0 <= TARGET_ARCSEC:
        print('NOTE: already inside the %.0f" target before tuning' % TARGET_ARCSEC)

    es = cma.CMAEvolutionStrategy(to_z(X0), a.sigma0, {'popsize': a.popsize, 'verbose': -9,
                                        'bounds': [to_z(lo), to_z(hi)]})
    best = (f0, s0, list(X0))
    for g in range(a.generations):
        tg = time.perf_counter()
        cand = [from_z(z) for z in es.ask()]
        vals = []
        for x in cand:
            f, s, per = evaluate(th, x, seeds)
            vals.append(f)
            if f < best[0]:
                best = (f, s, list(x))
                print('  gen %2d  new best: obj %.1f"  raw %.1f"  gains %s  [%.1f s]'
                      % (g, f, s, np.round(x, 4), time.perf_counter() - tg))
        es.tell([list(z) for z in es.ask()] if False else
                [to_z(c) for c in cand], vals)
        print('gen %2d  best-so-far obj %.1f"  raw %.1f"' % (g, best[0], best[1]))

    print('\nbest gains:')
    for n, v in zip(NAMES, best[2]):
        print('  %-10s %.6g' % (n, v))
    print('in-pass pointing: %.1f"  (target %.0f", was 43"' % (best[1], TARGET_ARCSEC))
    json.dump({'names': NAMES, 'values': list(best[2]), 'objective': best[0],
               'raw': best[1], 'target': TARGET_ARCSEC,
               'seeds': seeds, 'generations': a.generations},
              open(os.path.join(here, '..', 'results_opt',
                                'two_head_pointing_tune.json'), 'w'), indent=1)
    print('wrote results_opt/two_head_pointing_tune.json')


if __name__ == '__main__':
    main()