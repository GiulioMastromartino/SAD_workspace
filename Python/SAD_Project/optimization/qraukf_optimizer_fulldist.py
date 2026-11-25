"""Full CMA-ES retune of QRAUKF with all 5 disturbances active.

Uses the same config as the existing qraukf_result_*.json files
(popsize=8, sigma0=0.4, seed=7, N=20) but enables the full PREFIRE-like
disturbance budget (gravity gradient + drag + magnetic + third body + SRP).

Runs one variant at a time.  Results written to
results_opt/qraukf_result_<variant>_fulldist.json.
"""
import sys, os, json, time, math
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'python'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, '/Users/giuliomastromartino/Documents/Polimi/MAGISTRALE/SAD/Project/Python')
import cma
from concurrent.futures import ThreadPoolExecutor, as_completed
from SAD_Project.optimization import st_mounting
from SAD_Project.optimization.qraukf_params import space, VARIANT_CODE, TUNED, DEFAULTS as QRAUKF_DEFAULTS
from SAD_Project.optimization.objective import VIOLATION_COST, build_batch_params
from SAD_Project.optimization.params import DEFAULTS as MISSION_DEFAULTS
from SAD_Project.optimization.optimizer import WhiteGaussianNoise
import sad_py

EST_MAX_ERR_DEG = 1.0


def apply_theta(bp, theta, variant='imu', ctrl_use_est=False):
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
    # See qraukf_optimizer.apply_theta: the filter output is already one step
    # ahead, so an extra controller prediction double-advances the attitude.
    bp.ctrl_predict = False
    bp.lqg_ordering = ctrl_use_est
    if variant == 'imu':
        bp.qraukf_q_gyro = p['q_gyro']
        bp.qraukf_q_bias = p['q_bias']
    elif variant == 'actuator':
        bp.qraukf_q_rate = p['q_rate']
        bp.qraukf_q_att = p['q_att']
    else:
        bp.qraukf_q_rate = p['q_rate']
        bp.qraukf_q_att = p['q_att']
        bp.qraukf_r_rate = p['r_rate']
    st_mounting.apply(bp, p)
    return bp


def evaluate_qraukf_full_dist(theta, N=5, seed=123, variant='imu',
                              score='both', return_runs=False,
                              ctrl_use_est=False, att_error_form=0,
                              track_entry_gate_deg=0.0,
                              track_entry_hold_s=0.0,
                              track_entry_rate_tol=0.0,
                              feedforward_mag=False):
    """Score QRAUKF tunables with ALL 5 disturbances active."""
    bp, _ = build_batch_params(
        np.array(MISSION_DEFAULTS, float),
        disperse=True, timing=False, estimator=True,
        att_error_form=att_error_form,
        track_entry_gate_deg=track_entry_gate_deg,
        track_entry_hold_s=track_entry_hold_s,
        track_entry_rate_tol=track_entry_rate_tol)
    apply_theta(bp, theta, variant, ctrl_use_est=ctrl_use_est)
    # Enable all 5 disturbances (PREFIRE-like preset)
    bp.disturbance = sad_py.prefire_disturbance_params()
    bp.feedforward_mag = bool(feedforward_mag)
    # The per-step truth-vs-estimate history is only needed for validation
    # runs; recording it for every optimizer candidate would waste memory
    # and time.
    bp.record_history = bool(return_runs)
    res = sad_py.run_mission_batch(N, seed, bp)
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
    # Per-step attitude error (est vs truth) from the first run.
    per_step = np.array(res.get('hist_est_err_deg', []), float).tolist()

    if failed.sum() > 0 or reached.sum() < N:
        cost = VIOLATION_COST + 1e3
        if return_runs:
            return cost, 1e3, 0.0, track, settle, per_step
        return cost, 1e3, 0.0

    if ctrl_use_est:
        mean_fuel = float(np.mean(fuel))
        mean_rate = float(np.mean(final_rate))
        mean_track = float(np.mean(track_ang))
        score_val = mean_fuel * 1e3 + mean_rate * 1e5 + mean_track
        if not np.isfinite(score_val):
            if return_runs:
                return VIOLATION_COST + 1e3, score_val, float(np.mean(bias)), track, settle, per_step
            return VIOLATION_COST + 1e3, score_val, float(np.mean(bias))
        if return_runs:
            return score_val, score_val, float(np.mean(bias)), track, settle, per_step
        return score_val, score_val, float(np.mean(bias))

    # Star-tracker mounting cost (linear above 98 %, quadratic 90-98 %,
    # exponential below 90 % of the geometric duty cycle); 0 unless the
    # catalogue sensor runs, and skipped in the ctrl_use_est branch.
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
        # Score = mean track + mean settle + max-error penalty (targets
        # acquisition transients and worst-case outliers).
        max_err = float(np.max(track)) if track.size else 0.0
        mean_err = 0.5 * mean_err + 0.5 * float(np.mean(settle)) + 0.25 * max_err
    if not np.isfinite(mean_err):
        if return_runs:
            return VIOLATION_COST + 1e3 + pen, mean_err, float(np.mean(bias)), track, settle, per_step
        return VIOLATION_COST + 1e3 + pen, mean_err, float(np.mean(bias))
    if mean_err > EST_MAX_ERR_DEG:
        if return_runs:
            return VIOLATION_COST + mean_err + pen, mean_err, float(np.mean(bias)), track, settle, per_step
        return VIOLATION_COST + mean_err + pen, mean_err, float(np.mean(bias))
    if return_runs:
        return mean_err + pen, mean_err, float(np.mean(bias)), track, settle, per_step
    return mean_err + pen, mean_err, float(np.mean(bias))


def run_retune(variant='imu', generations=60, popsize=8, sigma0=0.4, seed=7,
               N=20, workers=4, val_reps=4, val_N=30, score='both', tag='fulldist',
               att_error_form=0, track_entry_gate_deg=0.0,
               track_entry_hold_s=0.0, track_entry_rate_tol=0.0,
               feedforward_mag=False, ctrl_use_est=False):
    t0 = time.perf_counter()
    names, bounds, defaults = space(variant)
    lb = np.array([b[0] for b in bounds])
    ub = np.array([b[1] for b in bounds])
    lb_log, ub_log = np.log(lb), np.log(ub)
    theta0_log = np.log(np.clip(np.array(defaults, float), lb, ub))

    # One distinct seed per generation (25 seeds for 25 generations), drawn
    # from a master RNG so the sequence is reproducible but not fixed.
    master_rng = np.random.default_rng(seed)
    gen_seeds = [int(s) for s in master_rng.integers(0, 2**31 - 1, size=generations)]
    noise = WhiteGaussianNoise(seed, 0.0)

    def eval_one(theta, gen_seed):
        cost, err, bias, *_ = evaluate_qraukf_full_dist(theta, N=N, seed=gen_seed,
                                                   variant=variant, score=score,
                                                   ctrl_use_est=ctrl_use_est,
                                                   att_error_form=att_error_form,
                                                   track_entry_gate_deg=track_entry_gate_deg,
                                                   track_entry_hold_s=track_entry_hold_s,
                                                   track_entry_rate_tol=track_entry_rate_tol,
                                                   feedforward_mag=feedforward_mag)
        return cost, err, bias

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
            gen_seed = gen_seeds[gen]
            if pool is None:
                res = [eval_one(t, gen_seed) for t in thetas]
            else:
                futs = {pool.submit(eval_one, t, gen_seed): i for i, t in enumerate(thetas)}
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
            print(f"[{variant}] gen {gen}: best_err={min(errs):.6f} deg  "
                  f"mean_err={np.mean(errs):.6f} deg  sigma={es.sigma:.4f}",
                  flush=True)
            history.append({'gen': gen, 'best_err_deg': float(min(errs)),
                            'mean_err_deg': float(np.mean(errs)),
                            'sigma': float(es.sigma)})
    finally:
        if pool is not None:
            pool.shutdown(wait=True)

    theta_opt = np.exp(np.clip(best_theta, lb_log, ub_log))

    # ---- held-out validation (seeds never used in the search) --------------
    val_tracks = []
    val_settles = []
    val_biases = []
    val_per_step = []
    for k in range(val_reps):
        _, err, bias, tr, se, ps = evaluate_qraukf_full_dist(theta_opt, N=val_N,
                                                          seed=100000 + seed + k,
                                                          variant=variant, score=score,
                                                          return_runs=True,
                                                          ctrl_use_est=ctrl_use_est,
                                                          att_error_form=att_error_form,
                                                          track_entry_gate_deg=track_entry_gate_deg,
                                                          track_entry_hold_s=track_entry_hold_s,
                                                          track_entry_rate_tol=track_entry_rate_tol,
                                                          feedforward_mag=feedforward_mag)
        val_tracks.append(tr)
        val_settles.append(se)
        val_biases.append(bias)
        if k == 0:
            val_per_step = ps
    val_tracks = np.concatenate(val_tracks)
    val_settles = np.concatenate(val_settles)
    errs = np.array([float(np.mean(tr)) for tr in np.array_split(val_tracks, val_reps)])
    base = []
    for k in range(val_reps):
        _, err, bias, *_ = evaluate_qraukf_full_dist(np.array(defaults, float), N=val_N,
                                                 seed=100000 + seed + k, variant=variant,
                                                 score=score, ctrl_use_est=ctrl_use_est,
                                                 att_error_form=att_error_form,
                                                 track_entry_gate_deg=track_entry_gate_deg,
                                                 track_entry_hold_s=track_entry_hold_s,
                                                 track_entry_rate_tol=track_entry_rate_tol,
                                                 feedforward_mag=feedforward_mag)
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
    print(f'[{variant}] held-out validation (seeds never used in the search):')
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
        'disturbances': 'all_five',
        'params': dict(zip(names, [float(x) for x in theta_opt])),
        'est_rms_deg': float(errs.mean()),
        'est_rms_sem': float(errs.std(ddof=1) / math.sqrt(len(errs))),
        'baseline_rms_deg': float(berrs.mean()),
        'track_percentiles': track_percentiles,
        'settle_percentiles': settle_percentiles,
        'per_step_att_err_deg': val_per_step,
        'generations': len(history),
        'history': history,
        'config': {'filter': 'qraukf', 'variant': variant, 'score': score,
                   'popsize': popsize, 'sigma0': sigma0, 'seed': seed,
                   'gen_seeds': gen_seeds, 'N': N, 'workers': workers,
                   'sigma_e': 0.0, 'val_reps': val_reps,
                   'val_N': val_N, 'max_err_deg': EST_MAX_ERR_DEG,
                   'att_error_form': int(att_error_form),
                   'track_entry_gate_deg': float(track_entry_gate_deg),
                   'track_entry_hold_s': float(track_entry_hold_s),
                   'track_entry_rate_tol': float(track_entry_rate_tol)},
        'time_s': time.perf_counter() - t0,
    }
    path = os.path.join(os.path.dirname(__file__), '..', 'results_opt',
                        f'qraukf_result_{variant}_{tag}.json')
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        json.dump(out, f, indent=2)
    print(f'[{variant}] written: {path}')
    return out


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser(
        description='Full CMA-ES retune of QRAUKF with all disturbances active')
    ap.add_argument('--variant', choices=('imu', 'actuator', 'hybrid'),
                    default='imu')
    ap.add_argument('--generations', type=int, default=60)
    ap.add_argument('--popsize', type=int, default=8)
    ap.add_argument('--sigma0', type=float, default=0.4)
    ap.add_argument('--seed', type=int, default=7)
    ap.add_argument('--N', type=int, default=20)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--val-reps', type=int, default=4)
    ap.add_argument('--val-N', type=int, default=30)
    ap.add_argument('--score', choices=('track', 'both'), default='both')
    ap.add_argument('--tag', default='fulldist')
    ap.add_argument('--error-form', type=int, default=2, choices=(0, 1, 2))
    ap.add_argument('--track-gate-deg', type=float, default=0.0)
    ap.add_argument('--track-gate-hold', type=float, default=0.0)
    ap.add_argument('--track-gate-rate', type=float, default=0.0)
    ap.add_argument('--feedforward-mag', action='store_true')
    ap.add_argument('--ctrl-use-est', action='store_true')
    args = ap.parse_args()
    run_retune(variant=args.variant, generations=args.generations,
               popsize=args.popsize, sigma0=args.sigma0, seed=args.seed,
               N=args.N, workers=args.workers, val_reps=args.val_reps,
               val_N=args.val_N, score=args.score, tag=args.tag,
               att_error_form=args.error_form,
               track_entry_gate_deg=args.track_gate_deg,
               track_entry_hold_s=args.track_gate_hold,
               track_entry_rate_tol=args.track_gate_rate,
               feedforward_mag=args.feedforward_mag,
               ctrl_use_est=args.ctrl_use_est)
