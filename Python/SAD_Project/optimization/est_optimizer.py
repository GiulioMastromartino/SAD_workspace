"""CMA-ES tuning of the attitude estimator.

Two variants share the machinery:

    --variant imu       the star tracker + the IMU (the validated design).
    --variant actuator  the star tracker *only*: there is no IMU in the loop,
                        and the rate comes from the control output (the
                        commanded body torque) propagated through the
                        rigid-body model by the filter itself.  The filter
                        is told the *commanded* torque, not the applied one, so
                        the difference between them is a model error the
                        filter has to absorb.

Same machinery as the mission optimizer (common random numbers, an explicit
white-Gaussian perturbation, a held-out validation), but the objective is the
*estimation* error instead of the mission score, and the parameter vector is
the filter's tuning parameters instead of the control gains.

The score is the attitude-estimation RMS error over the track phase, in
degrees.  A run whose error exceeds ``EST_MAX_ERR_DEG`` is a hard violation
(the filter is not fit for flight) and costs ``VIOLATION_COST``.

Usage:
    env/bin/python3.11 -m SAD_Project.optimization.est_optimizer --generations 40
"""
import sys, os, json, time, math
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'python'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import cma
from concurrent.futures import ThreadPoolExecutor, as_completed
from SAD_Project.core import config as C
from SAD_Project.optimization import st_mounting
from SAD_Project.optimization.est_params import space, VARIANT_CODE
from SAD_Project.optimization.objective import VIOLATION_COST, build_batch_params
from SAD_Project.optimization.params import DEFAULTS as MISSION_DEFAULTS
from SAD_Project.optimization.optimizer import WhiteGaussianNoise

# A filter that cannot hold the attitude better than this is not fit for
# flight: the mission's pointing requirement is 15 deg and the current
# (unfiltered) tracking error is ~1.3 deg.
EST_MAX_ERR_DEG = 1.0


def evaluate_est(theta, N=5, seed=123, mission_theta=None, variant='imu',
                 score='track'):
    """Score the estimator tunables: the attitude RMS error [deg].

    ``score='track'`` (the historical score) uses the track phase only.  It
    is blind to the regime where the estimator variants differ most: during
    the high-rate manoeuvre the star tracker is blind, and that is where the
    control input has to earn its place.  ``score='both'`` adds the settle
    phase, so the tuning sees the whole mission.
    """
    names, _, _ = space(variant)
    p = dict(zip(names, [float(x) for x in theta]))
    bp, _ = build_batch_params(np.array(MISSION_DEFAULTS if mission_theta is None
                                        else mission_theta, float),
                               disperse=True, timing=False)
    st_mounting.apply(bp, p)
    bp.att_ukf = True
    bp.ukf_gamma = p['gamma']
    bp.ukf_alpha = p['alpha']
    bp.ukf_q_obs = p['q_obs']
    bp.est_variant = VARIANT_CODE[variant]
    if variant == 'imu':
        bp.ukf_q_gyro = p['q_gyro']
        bp.ukf_q_bias = p['q_bias']
    elif variant == 'actuator':
        # No IMU: the rate comes from the control output.
        bp.ukf_q_rate = p['q_rate']
        bp.ukf_q_att = p['q_att']
    else:
        # The hybrid: the torque model plus the IMU's rate measurement.
        bp.ukf_q_rate = p['q_rate']
        bp.ukf_q_att = p['q_att']
        bp.ukf_r_rate = p['r_rate']
    res = sad_py_run(N, seed, bp)
    err = np.array(res['est_att_rms_track'], float)
    settle = np.array(res['est_att_rms_settle'], float)
    bias = np.array(res['est_bias_rms'], float)
    mean_err = float(np.mean(err))
    if score == 'both':
        # The settle phase counts too: it is where the tracker is blind and
        # where the variants separate.  A filter that is fit for flight must
        # hold up in both regimes.
        mean_err = 0.5 * (mean_err + float(np.mean(settle)))
    # Star-tracker mounting cost (linear above 98 %, quadratic 90-98 %,
    # exponential below 90 % of the geometric duty cycle); 0 unless the
    # catalogue sensor runs.
    pen = st_mounting.cost(res)
    if not np.isfinite(mean_err) or mean_err > EST_MAX_ERR_DEG:
        return VIOLATION_COST + pen, mean_err, float(np.mean(bias))
    return mean_err + pen, mean_err, float(np.mean(bias))


def sad_py_run(N, seed, bp):
    import sad_py
    return sad_py.run_mission_batch(N, seed, bp)


def main(generations=30, popsize=10, sigma0=0.4, seed=42, N=5, workers=1,
         sigma_e=0.0, val_reps=8, val_N=50, crn_seed=None, variant='imu',
         score='both', tag=''):
    t0 = time.perf_counter()
    names, bounds, defaults = space(variant)
    lb = np.array([b[0] for b in bounds])
    ub = np.array([b[1] for b in bounds])
    lb_log, ub_log = np.log(lb), np.log(ub)
    theta0_log = np.log(np.clip(np.array(defaults, float), lb, ub))

    crn = int(seed if crn_seed is None else crn_seed)
    noise = WhiteGaussianNoise(seed, sigma_e)

    def eval_one(theta):
        t = time.perf_counter()
        cost, err, bias = evaluate_est(theta, N=N, seed=crn, variant=variant,
                                           score=score)
        return cost, err, bias, time.perf_counter() - t

    best_cost, best_theta = 1e18, theta0_log.copy()
    history = []
    pool = ThreadPoolExecutor(max_workers=workers) if workers > 1 else None
    try:
        es = cma.CMAEvolutionStrategy(list(theta0_log), float(sigma0), inopts={
            "bounds": [list(lb_log), list(ub_log)],
            "popsize": int(popsize), "seed": int(seed), "verbose": -9,
            "tolx": 1e-4, "tolfun": 1e-8,
        })
        gen = 0
        while gen < generations and not es.stop():
            xs = es.ask()
            thetas = [np.exp(np.clip(x, lb_log, ub_log)) for x in xs]
            if pool is None:
                res = [eval_one(t) for t in thetas]
            else:
                futs = {pool.submit(eval_one, t): i for i, t in enumerate(thetas)}
                res = [None] * len(thetas)
                for fut in as_completed(futs):
                    res[futs[fut]] = fut.result()
            vals = [r[0] + noise.perturb() for r in res]
            errs = [r[1] for r in res]
            for x, v in zip(xs, vals):
                if v < best_cost:
                    best_cost, best_theta = float(v), x.copy()
            es.tell(xs, vals)
            gen += 1
            print(f"gen {gen}: best_err={min(errs):.6f} deg  mean_err={np.mean(errs):.6f} deg  "
                  f"sigma={es.sigma:.4f}", flush=True)
            history.append({'gen': gen, 'best_err_deg': float(min(errs)),
                            'mean_err_deg': float(np.mean(errs)),
                            'sigma': float(es.sigma)})
    finally:
        if pool is not None:
            pool.shutdown(wait=True)

    theta_opt = np.exp(np.clip(best_theta, lb_log, ub_log))

    # ---- held-out validation (seeds never used in the search) --------------
    val = []
    for k in range(val_reps):
        _, err, bias = evaluate_est(theta_opt, N=val_N, seed=100000 + seed + k,
                                    variant=variant, score=score)
        val.append((err, bias))
    errs = np.array([v[0] for v in val])
    base = []
    for k in range(val_reps):
        _, err, bias = evaluate_est(np.array(defaults, float), N=val_N,
                                    seed=100000 + seed + k, variant=variant,
                                    score=score)
        base.append((err, bias))
    berrs = np.array([v[0] for v in base])

    print()
    print('held-out validation (seeds never used in the search):')
    print(f"   estimation RMS   {errs.mean():.6f} +/- {errs.std(ddof=1)/math.sqrt(len(errs)):.6f} deg")
    print(f"   start-point baseline {berrs.mean():.6f} deg")
    print(f"   paired difference {np.mean(errs-berrs):+.6f} deg  "
          f"(wins {int(np.sum(errs<berrs))}/{len(errs)})")
    for n, v in zip(names, theta_opt):
        print(f"   {n:10s} = {v:.6g}")

    out = {
        'variant': variant, 'score': score,
        'params': dict(zip(names, [float(x) for x in theta_opt])),
        'est_rms_deg': float(errs.mean()),
        'est_rms_sem': float(errs.std(ddof=1) / math.sqrt(len(errs))),
        'baseline_rms_deg': float(berrs.mean()),
        'generations': len(history),
        'history': history,
        'config': {'variant': variant, 'score': score, 'popsize': popsize, 'sigma0': sigma0,
                   'seed': seed, 'crn_seed': crn,
                   'N': N, 'workers': workers, 'sigma_e': float(sigma_e),
                   'val_reps': val_reps, 'val_N': val_N,
                   'max_err_deg': EST_MAX_ERR_DEG},
        'time_s': time.perf_counter() - t0,
    }
    path = os.path.join(os.path.dirname(__file__), '..', 'results_opt',
                        'est_result_%s%s.json' % (variant, ('_' + tag) if tag else ''))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        json.dump(out, f, indent=2)
    print('written:', path)


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser(description='CMA-ES tuning of the attitude estimator')
    ap.add_argument('--generations', type=int, default=30)
    ap.add_argument('--popsize', type=int, default=10)
    ap.add_argument('--sigma0', type=float, default=0.4)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--N', type=int, default=5)
    ap.add_argument('--workers', type=int, default=1)
    ap.add_argument('--sigma-e', type=float, default=0.0)
    ap.add_argument('--val-reps', type=int, default=8)
    ap.add_argument('--val-N', type=int, default=50)
    ap.add_argument('--variant', choices=('imu', 'actuator', 'hybrid'), default='imu',
                    help="the rate source: the IMU, the control output, or both")
    ap.add_argument('--score', choices=('track', 'both'), default='both',
                    help="the score: the whole mission (the production criterion) "
                         "or the track phase only")
    ap.add_argument('--tag', default='',
                    help="suffix for the result file (e.g. 'both')")
    args = ap.parse_args()
    main(generations=args.generations, popsize=args.popsize, sigma0=args.sigma0,
         seed=args.seed, N=args.N, workers=args.workers, sigma_e=args.sigma_e,
         val_reps=args.val_reps, val_N=args.val_N, variant=args.variant,
         score=args.score, tag=args.tag)
