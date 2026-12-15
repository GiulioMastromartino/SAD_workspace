"""CMA-ES tuning of the QRAUKF attitude estimator (QRAUKF-001).

The skeleton is deliberately the same as ``est_optimizer.py``:

    * common random numbers for the whole optimisation,
    * an optional, declared white-Gaussian perturbation of the score,
    * a held-out validation on seeds never used by the search,
    * the mission-wide score (track + settle) as the production criterion.

The only difference is the parameter mapping: the vector is written into the
``qraukf_*`` fields of ``BatchParams`` and the filter is selected with
``bp.est_qraukf = True``.

Usage:
    env/bin/python3.11 -m SAD_Project.optimization.qraukf_optimizer \
        --generations 40 --variant imu --score both
"""
import sys, os, json, time, math
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'python'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import cma
from concurrent.futures import ThreadPoolExecutor, as_completed
from SAD_Project.optimization import st_mounting
from SAD_Project.optimization.qraukf_params import space, VARIANT_CODE
from SAD_Project.optimization.objective import VIOLATION_COST, build_batch_params
from SAD_Project.optimization.params import DEFAULTS as MISSION_DEFAULTS
from SAD_Project.optimization.optimizer import WhiteGaussianNoise

# Same fitness gate as EST-001: a filter that cannot hold the attitude is not
# a filter, and must be rejected by the score.
EST_MAX_ERR_DEG = 1.0
_ST_PERF = None


def apply_theta(bp, theta, variant='imu', ctrl_use_est=False):
    global _ST_PERF
    """Write a QRAUKF parameter vector into a BatchParams object."""
    names, _, _ = space(variant)
    p = dict(zip(names, [float(x) for x in theta]))
    bp.att_ukf = True
    bp.est_qraukf = True
    bp.est_variant = VARIANT_CODE[variant]
    bp.qraukf_alpha = p['alpha']
    bp.qraukf_beta = 2.0
    bp.qraukf_kappa = 0.0
    bp.qraukf_gamma = p['gamma']
    bp.qraukf_q_obs = p['q_obs']
    bp.qraukf_rho = p['rho']
    bp.qraukf_huber_delta = p['delta']
    bp.qraukf_adapt = True
    bp.ctrl_use_est = ctrl_use_est
    # The filter already predicts one step forward (update then time-update),
    # so q_hat is one step ahead.  Predicting again in the controller
    # double-advances it and destabilises the closed loop (worst for the
    # model-rate actuator/hybrid variants).
    bp.ctrl_predict = False
    bp.lqg_ordering = ctrl_use_est  # Proper LQG ordering
    if variant in ('imu', 'hybrid_ff'):
        bp.qraukf_q_gyro = p['q_gyro']
        bp.qraukf_q_bias = p['q_bias']
        if variant == 'hybrid_ff':
            # Two-head v3/IMU-v2 design point, no roll: IMU rate source and
            # the actuator only as the commanded-torque midpoint feedforward.
            # 0.2 s cadence, primary 53.5/145, secondary 100/180.
            bp.est_variant = 4
            bp.qraukf_torque_midpoint = 1
            bp.track_dt = 0.2
            bp.qraukf_n_st_heads = 2
            bp.st_secondary = 2
            bp.st2_mount_cant_deg = 100.0
            bp.st2_mount_azim_deg = 180.0
            bp.imu_model = 2
            bp.est_bank_n = 1
            bp.point_roll_avoid = False
            bp.point_roll_n = 0
            bp.point_roll_dwell_s = 0.0
            from SAD_Project.optimization import st_performance as _SP
            if _ST_PERF is None:
                _ST_PERF = _SP.load()
            _SP.apply(bp, _ST_PERF)
    elif variant == 'actuator':
        bp.qraukf_q_rate = p['q_rate']
        bp.qraukf_q_att = p['q_att']
    else:
        bp.qraukf_q_rate = p['q_rate']
        bp.qraukf_q_att = p['q_att']
        bp.qraukf_r_rate = p['r_rate']
    st_mounting.apply(bp, p)
    return bp


def evaluate_qraukf(theta, N=5, seed=123, mission_theta=None, variant='imu',
                    score='both', return_runs=False, ctrl_use_est=False,
                    maneuver_t0=0.0, maneuver_t2=0.0,
                    ctrl_cost='legacy'):
    """Score the QRAUKF tunables: the attitude RMS error [deg].

    If ``return_runs`` is True, also return the per-run track and settle
    error arrays (length N) so percentile statistics can be computed over a
    large held-out Monte-Carlo batch.
    """
    bp, _ = build_batch_params(
        np.array(MISSION_DEFAULTS if mission_theta is None else mission_theta,
                 float),
        disperse=True, timing=False, estimator=True)
    apply_theta(bp, theta, variant, ctrl_use_est=ctrl_use_est)
    if maneuver_t0 > 0.0:
        bp.maneuver_t0_s = float(maneuver_t0)
        bp.maneuver_t2_s = float(max(0.0, maneuver_t2))
    res = sad_py_run(N, seed, bp)
    track = np.array(res['est_att_rms_track'], float)
    settle = np.array(res['est_att_rms_settle'], float)
    detumble = np.array(res['est_att_rms_detumble'], float)
    slew = np.array(res['est_att_rms_slew'], float)
    bias = np.array(res['est_bias_rms'], float)
    fuel = np.array(res['fuel_used'], float)
    final_rate = np.array(res['final_rate'], float)
    track_ang = np.array(res['track_ang_max'], float)
    failed = np.array(res['failed'], int)
    reached = np.array(res['reached_track'], int)

    if failed.sum() > 0 or reached.sum() < N:
        cost = VIOLATION_COST + 1e3
        if return_runs:
            return cost, 1e3, 0.0, track, settle
        return cost, 1e3, 0.0

    if ctrl_use_est:
        mean_fuel = float(np.mean(fuel))
        mean_rate = float(np.mean(final_rate))
        mean_track = float(np.mean(track_ang))
        if ctrl_cost == 'track':
            # Filter-only retune: minimise the mean track RMS [deg x 1e3],
            # not the mission-max pointing transient that the legacy control
            # cost uses (the latter is flat through the calibration blocks).
            score_val = 1e3 * float(np.mean(track))
        else:
            score_val = mean_fuel * 1e3 + mean_rate * 1e5 + mean_track
        if not np.isfinite(score_val):
            if return_runs:
                return VIOLATION_COST + 1e3, score_val, float(np.mean(bias)), track, settle
            return VIOLATION_COST + 1e3, score_val, float(np.mean(bias))
        if return_runs:
            return score_val, score_val, float(np.mean(bias)), track, settle
        return score_val, score_val, float(np.mean(bias))

    # Star-tracker mounting cost: a geometric duty cycle below 98 % is
    # penalised (linear 98-100 %, quadratic 90-98 %, exponential below 90 %).
    # Inert (0) unless the catalogue sensor runs, and skipped in the
    # ctrl_use_est branch, whose cost already contains the estimate quality.
    pen = st_mounting.cost(res)

    arr = None
    if score == 'track':
        arr = track
    elif score == 'settle':
        arr = settle
    elif score == 'detumble':
        arr = detumble
    elif score == 'slew':
        arr = slew
    mean_err = float(np.mean(track))
    if arr is not None:
        mean_err = float(np.mean(arr))
    if score == 'both':
        mean_err = 0.5 * (float(np.mean(track)) + float(np.mean(settle)))
    if not np.isfinite(mean_err):
        if return_runs:
            return VIOLATION_COST + 1e3 + pen, mean_err, float(np.mean(bias)), track, settle
        return VIOLATION_COST + 1e3 + pen, mean_err, float(np.mean(bias))
    if mean_err > EST_MAX_ERR_DEG:
        if return_runs:
            return VIOLATION_COST + mean_err + pen, mean_err, float(np.mean(bias)), track, settle
        return VIOLATION_COST + mean_err + pen, mean_err, float(np.mean(bias))
    if return_runs:
        return mean_err + pen, mean_err, float(np.mean(bias)), track, settle
    return mean_err + pen, mean_err, float(np.mean(bias))


def sad_py_run(N, seed, bp):
    import sad_py
    return sad_py.run_mission_batch(N, seed, bp)


def bounded_cma_rounds(evaluate, x0, lower, upper, *, generations, popsize,
                       sigma0, seed, workers, perturb=None):
    """Run the bounded log-space CMA search with the caller's mission score."""
    es = cma.CMAEvolutionStrategy(list(x0), float(sigma0), inopts={
        "bounds": [list(lower), list(upper)],
        "popsize": int(popsize), "seed": int(seed), "verbose": -9,
        "tolx": 1e-4, "tolfun": 1e-8,
    })
    pool = ThreadPoolExecutor(max_workers=workers) if workers > 1 else None
    try:
        for generation in range(1, generations + 1):
            if es.stop():
                break
            xs = es.ask()
            vectors = [np.exp(np.clip(x, lower, upper)) for x in xs]
            if pool is None:
                results = [evaluate(vector) for vector in vectors]
            else:
                futures = {pool.submit(evaluate, vector): i for i, vector in enumerate(vectors)}
                results = [None] * len(vectors)
                for future in as_completed(futures):
                    results[futures[future]] = future.result()
            costs = [r[0] + (perturb() if perturb is not None else 0.) for r in results]
            es.tell(xs, costs)
            yield generation, vectors, results, costs, float(es.sigma)
    finally:
        if pool is not None:
            pool.shutdown(wait=True)


def main(generations=30, popsize=10, sigma0=0.4, seed=42, N=5, workers=1,
         sigma_e=0.0, val_reps=8, val_N=50, crn_seed=None, variant='imu',
         score='both', tag='', ctrl_use_est=False, init_theta=None,
         maneuver_t0=0.0, maneuver_t2=0.0, ctrl_cost='legacy'):
    t0 = time.perf_counter()
    names, bounds, defaults = space(variant)
    lb = np.array([b[0] for b in bounds])
    ub = np.array([b[1] for b in bounds])
    lb_log, ub_log = np.log(lb), np.log(ub)
    theta_init = np.array(defaults, float) if init_theta is None else np.array(init_theta, float)
    theta0_log = np.log(np.clip(theta_init, lb, ub))

    crn = int(seed if crn_seed is None else crn_seed)
    noise = WhiteGaussianNoise(seed, sigma_e)

    def eval_one(theta):
        t = time.perf_counter()
        cost, err, bias = evaluate_qraukf(theta, N=N, seed=crn,
                                          variant=variant, score=score,
                                          ctrl_use_est=ctrl_use_est,
                                          maneuver_t0=maneuver_t0,
                                          maneuver_t2=maneuver_t2,
                                          ctrl_cost=ctrl_cost)
        return cost, err, bias, time.perf_counter() - t

    best_cost, theta_opt = 1e18, np.exp(theta0_log)
    history = []
    for gen, vectors, res, vals, sigma in bounded_cma_rounds(
            eval_one, theta0_log, lb_log, ub_log, generations=generations,
            popsize=popsize, sigma0=sigma0, seed=seed, workers=workers, perturb=noise.perturb):
        errs = [r[1] for r in res]
        for vector, value in zip(vectors, vals):
            if value < best_cost:
                best_cost, theta_opt = float(value), vector.copy()
        print(f"gen {gen}: best_err={min(errs):.6f} deg  "
              f"mean_err={np.mean(errs):.6f} deg  sigma={sigma:.4f}", flush=True)
        history.append({'gen': gen, 'best_err_deg': float(min(errs)),
                        'mean_err_deg': float(np.mean(errs)), 'sigma': sigma})

    # ---- held-out validation (seeds never used in the search) --------------
    val_tracks = []
    val_settles = []
    val_biases = []
    for k in range(val_reps):
        _, err, bias, tr, se = evaluate_qraukf(theta_opt, N=val_N,
                                               seed=100000 + seed + k,
                                               variant=variant, score=score,
                                               return_runs=True,
                                               ctrl_use_est=ctrl_use_est,
                                               maneuver_t0=maneuver_t0,
                                               maneuver_t2=maneuver_t2,
                                               ctrl_cost=ctrl_cost)
        val_tracks.append(tr)
        val_settles.append(se)
        val_biases.append(bias)
    val_tracks = np.concatenate(val_tracks)
    val_settles = np.concatenate(val_settles)
    errs = np.array([float(np.mean(tr)) for tr in np.array_split(val_tracks, val_reps)])
    base = []
    for k in range(val_reps):
        _, err, bias = evaluate_qraukf(np.array(defaults, float), N=val_N,
                                       seed=100000 + seed + k, variant=variant,
                                       score=score, ctrl_use_est=ctrl_use_est,
                                       maneuver_t0=maneuver_t0,
                                       maneuver_t2=maneuver_t2,
                                       ctrl_cost=ctrl_cost)
        base.append((err, bias))
    berrs = np.array([v[0] for v in base])

    def _percentiles(arr):
        return {
            'p50': float(np.percentile(arr, 50)),
            'p90': float(np.percentile(arr, 90)),
            'p99': float(np.percentile(arr, 99)),
            'mean': float(np.mean(arr)),
            'std': float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
            'n': int(len(arr)),
        }

    track_percentiles = _percentiles(val_tracks)
    settle_percentiles = _percentiles(val_settles)

    print()
    print('held-out validation (seeds never used in the search):')
    print(f"   estimation RMS   {errs.mean():.6f} +/- "
          f"{errs.std(ddof=1)/math.sqrt(len(errs)):.6f} deg")
    print(f"   track   p50={track_percentiles['p50']:.6f}  p90={track_percentiles['p90']:.6f}  "
          f"p99={track_percentiles['p99']:.6f}  n={track_percentiles['n']}")
    print(f"   settle  p50={settle_percentiles['p50']:.6f}  p90={settle_percentiles['p90']:.6f}  "
          f"p99={settle_percentiles['p99']:.6f}  n={settle_percentiles['n']}")
    print(f"   start-point baseline {berrs.mean():.6f} deg")
    print(f"   paired difference {np.mean(errs-berrs):+.6f} deg  "
          f"(wins {int(np.sum(errs<berrs))}/{len(errs)})")
    for n, v in zip(names, theta_opt):
        print(f"   {n:10s} = {v:.6g}")

    out = {
        'filter': 'qraukf',
        'variant': variant, 'score': score,
        'params': dict(zip(names, [float(x) for x in theta_opt])),
        'est_rms_deg': float(errs.mean()),
        'est_rms_sem': float(errs.std(ddof=1) / math.sqrt(len(errs))),
        'baseline_rms_deg': float(berrs.mean()),
        'track_percentiles': track_percentiles,
        'settle_percentiles': settle_percentiles,
        'generations': len(history),
        'history': history,
        'config': {'filter': 'qraukf', 'variant': variant, 'score': score,
                   'popsize': popsize, 'sigma0': sigma0, 'seed': seed,
                   'crn_seed': crn, 'N': N, 'workers': workers,
                   'sigma_e': float(sigma_e), 'val_reps': val_reps,
                   'val_N': val_N, 'max_err_deg': EST_MAX_ERR_DEG,
                   'ctrl_use_est': bool(ctrl_use_est),
                   'maneuver_t0_s': float(maneuver_t0),
                   'maneuver_t2_s': float(maneuver_t2),
                   'ctrl_cost': ctrl_cost},
        'time_s': time.perf_counter() - t0,
    }
    path = os.path.join(os.path.dirname(__file__), '..', 'results_opt',
                        'qraukf_result_%s%s.json' % (variant, ('_' + tag) if tag else ''))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        json.dump(out, f, indent=2)
    print('written:', path)
    return out


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser(
        description='CMA-ES tuning of the QRAUKF attitude estimator')
    ap.add_argument('--generations', type=int, default=30)
    ap.add_argument('--popsize', type=int, default=10)
    ap.add_argument('--sigma0', type=float, default=0.4)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--N', type=int, default=5)
    ap.add_argument('--workers', type=int, default=1)
    ap.add_argument('--sigma-e', type=float, default=0.0)
    ap.add_argument('--val-reps', type=int, default=8)
    ap.add_argument('--val-N', type=int, default=50)
    ap.add_argument('--variant',
                    choices=('imu', 'actuator', 'hybrid', 'hybrid_ff'),
                    default='imu')
    ap.add_argument('--score', choices=('track', 'both'), default='both')
    ap.add_argument('--ctrl-use-est', action='store_true',
                    help='Tune for estimator-driven control (closed loop)')
    ap.add_argument('--init-json', default=None,
                    help='QRAUKF result JSON whose params seed the CMA-ES mean')
    ap.add_argument('--tag', default='')
    ap.add_argument('--maneuver-t0', type=float, default=0.0,
                    help='truth-free calibration maneuver start [s]; 0 = off')
    ap.add_argument('--maneuver-t2', type=float, default=0.0,
                    help='second truth-free block start [s]; 0 = off')
    ap.add_argument('--ctrl-cost', choices=('legacy', 'track'), default='legacy',
                    help='closed-loop cost: legacy fuel/rate/max or track RMS')
    args = ap.parse_args()
    init_theta = None
    if args.init_json:
        d = json.load(open(args.init_json))['params']
        names, _, defaults = space(args.variant)
        init_theta = np.array([float(d.get(n, defaults[i]))
                               for i, n in enumerate(names)], float)
    main(generations=args.generations, popsize=args.popsize,
         sigma0=args.sigma0, seed=args.seed, N=args.N, workers=args.workers,
         sigma_e=args.sigma_e, val_reps=args.val_reps, val_N=args.val_N,
         variant=args.variant, score=args.score, tag=args.tag,
         ctrl_use_est=args.ctrl_use_est, init_theta=init_theta,
         maneuver_t0=args.maneuver_t0, maneuver_t2=args.maneuver_t2,
         ctrl_cost=args.ctrl_cost)
