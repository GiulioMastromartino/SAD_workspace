"""CMA-ES optimization of SAD_Project control parameters (cubesat_12u_sim pattern).

Instrumentation added:
  * per-generation wall-time split into ask / dispatch+map / tell
  * sum of worker evaluation time and the resulting parallel efficiency
  * optional C++ timing registry aggregation (``timing=True``)
  * everything dumped to results_opt/opt_result.json for later analysis

Noise model (P3 of REQ-001):

  The score of a candidate used to drift from generation to generation because
  the Monte-Carlo seed was ``seed + gen``.  With the seed noise 17x larger
  than the signal between candidates, that made the search chase noise and
  made the reported "best" the luckiest of thousands of draws.

  Three explicit pieces replace it:

  1. **Common random numbers.**  One fixed dispersion field (``crn_seed``) is
     used for the whole optimisation.  The objective becomes a deterministic
     function of the parameters: there is no generation-to-generation drift,
     the run is exactly reproducible, and candidate-to-candidate comparisons
     are paired (the injection dispersion cancels).
  2. **Explicit white Gaussian noise** (``sigma_e``).  Any residual
     stochasticity of the mission is injected as a declared, zero-mean,
     flat-spectrum Gaussian perturbation drawn from a stream that is
     independent of the Monte-Carlo seed, so that E[score] is unbiased for
     every candidate.  ``sigma_e = 0`` (default) means a fully deterministic
     objective.
  3. **Honest reporting.**  The reported number is not the minimum of the
     noisy evaluations.  The selected point is re-scored on held-out seeds
     that were never used during the search, and the report carries the mean,
     its standard error and the failure rate.
"""
import sys, os, json, time, math, threading
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'python'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import cma
from concurrent.futures import ThreadPoolExecutor, as_completed
from SAD_Project.optimization.params import (BOUNDS, DEFAULTS, OPTIMIZED,
                                      REFERENCE, PARAM_NAMES)
from SAD_Project.core import config as C
from SAD_Project.optimization.objective import evaluate as _eval_single


class WhiteGaussianNoise:
    """Declared, zero-mean, flat-spectrum perturbation of the score.

    Independent of the candidate and of the Monte-Carlo seed, so E[score] is
    the same for every candidate and the CMA-ES ranking stays unbiased.  With
    sigma = 0 the objective is deterministic (common random numbers only).
    """

    def __init__(self, seed, sigma=0.0):
        self.sigma = float(sigma)
        self.rng = np.random.Generator(np.random.PCG64(
            np.random.SeedSequence([int(seed), 0xA17C])))
        self.draws = 0

    def perturb(self):
        if self.sigma <= 0.0:
            return 0.0
        self.draws += 1
        return self.sigma * float(self.rng.standard_normal())


def _init_worker():
    # ensure imports in worker
    import sys, os
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'python'))
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))


def _eval_one(args):
    """Worker task. Returns cost, run_data, wall_seconds, cpp_timing, thread id."""
    (theta, seed, N, want_timing, full_dist, floor, att_error_form,
     point_error_mode) = args
    t0 = time.perf_counter()
    # The attitude estimator is a telemetry observer: it does not feed the
    # controller, so it is switched off here (it would cost 2.5x the runtime).
    if want_timing:
        cost, run_data, timing = _eval_single(theta, N=N, seed=seed, return_timing=True,
                                              estimator=False, full_dist=full_dist,
                                              floor=floor,
                                              att_error_form=att_error_form,
                                              point_error_mode=point_error_mode)
    else:
        cost, run_data = _eval_single(theta, N=N, seed=seed, estimator=False,
                                      full_dist=full_dist, floor=floor,
                                      att_error_form=att_error_form,
                                      point_error_mode=point_error_mode)
        timing = None
    return cost, run_data, time.perf_counter() - t0, timing, threading.get_ident()


def _accumulate_timing(acc, timing):
    """Merge a C++ timing dict into a running accumulator."""
    if not timing or not timing.get('enabled'):
        return
    for k, v in timing['ns'].items():
        acc['ns'][k] = acc['ns'].get(k, 0.0) + float(v)
    for k, v in timing['calls'].items():
        acc['calls'][k] = acc['calls'].get(k, 0) + int(v)
    for k, vec in timing['phase_ns'].items():
        cur = acc['phase_ns'].setdefault(k, [0.0, 0.0, 0.0])
        for i in range(3):
            cur[i] += float(vec[i])
    acc['steps'] += int(timing.get('steps', 0))
    ps = acc['phase_steps']
    for i in range(3):
        ps[i] += int(timing.get('phase_steps', [0, 0, 0])[i])
    acc['batch_ms'] += float(timing.get('batch_ms', 0.0))
    acc['evals'] += 1


def _make_es(x0, sigma0, popsize, cma_seed, lb_log, ub_log):
    inopts = {
        "bounds": [list(lb_log), list(ub_log)],
        "popsize": int(popsize),
        "seed": int(cma_seed),
        "verbose": -9,
        "tolx": 1e-4,
        "tolfun": 1e-6,
    }
    return cma.CMAEvolutionStrategy(list(x0), float(sigma0), inopts=inopts)


def _validate(theta, N=50, reps=8, seed=100000, label='validation',
              full_dist=False, floor=False, att_error_form=0,
              point_error_mode=0):
    """Re-score a point on held-out seeds that were never used in the search.

    Returns the mean cost, its standard error and the failure/violation
    counts.  This is the number that belongs in the report -- the minimum of
    the search evaluations is biased low by selection on noise.
    """
    costs, fuels, cones, p50s, boxes, fails, viols = [], [], [], [], [], [], []
    for k in range(reps):
        c, rd = _eval_single(theta, N=N, seed=seed + k, estimator=False,
                             full_dist=full_dist, floor=floor,
                             att_error_form=att_error_form,
                             point_error_mode=point_error_mode)
        costs.append(float(c))
        fuels.append(float(np.mean([r['fuel'] for r in rd])))
        cones.append(float(np.mean([r['cone_deg'] for r in rd])))
        p50s.append(float(np.nanmean([r.get('ground_p50_m', float('nan')) for r in rd])))
        boxes.append(float(np.max([r['box_km'] for r in rd])))
        fails.append(int(sum(1 for r in rd if r['why'] == 'failed')))
        viols.append(int(sum(1 for r in rd if r['why'] != '')))
    costs = np.array(costs, dtype=float)
    n = len(costs)
    mean = float(np.mean(costs))
    sem = float(np.std(costs, ddof=1) / math.sqrt(n)) if n > 1 else float('nan')
    return {
        'label': label, 'reps': n, 'N': N, 'seed_base': int(seed),
        'cost_mean': mean, 'cost_sem': sem,
        'cost_min': float(np.min(costs)), 'cost_max': float(np.max(costs)),
        'fuel_g_mean': float(np.mean(fuels)), 'fuel_g_max': float(np.max(fuels)),
        'cone_deg_mean': float(np.mean(cones)),
        'ground_p50_m_mean': float(np.nanmean(p50s)),
        'ground_p95_m_mean': float(np.mean(cones)),
        'box_km_max': float(np.max(boxes)),
        'failed_runs': int(np.sum(fails)), 'violating_runs': int(np.sum(viols)),
        'costs': costs.tolist(),
    }


def _paired_comparison(theta_a, theta_b, N=50, reps=16, seed=100000,
                       full_dist=False, floor=False, att_error_form=0,
                       point_error_mode=0):
    """Score two points on the SAME held-out seeds (paired).

    The paired difference is far less noisy than the difference of the two
    means, which is what makes it possible to state an improvement with a
    confidence interval.
    """
    da, db = [], []
    for k in range(reps):
        ca, _ = _eval_single(theta_a, N=N, seed=seed + k, estimator=False,
                             full_dist=full_dist, floor=floor,
                             att_error_form=att_error_form,
                             point_error_mode=point_error_mode)
        cb, _ = _eval_single(theta_b, N=N, seed=seed + k, estimator=False,
                             full_dist=full_dist, floor=floor,
                             att_error_form=att_error_form,
                             point_error_mode=point_error_mode)
        da.append(float(ca)); db.append(float(cb))
    da = np.array(da); db = np.array(db)
    diff = da - db
    return {
        'reps': reps, 'N': N, 'seed_base': int(seed),
        'a_mean': float(da.mean()),
        'a_sem': float(da.std(ddof=1) / math.sqrt(len(da))) if len(da) > 1 else float('nan'),
        'b_mean': float(db.mean()),
        'b_sem': float(db.std(ddof=1) / math.sqrt(len(db))) if len(db) > 1 else float('nan'),
        'diff_mean': float(diff.mean()),
        'diff_sem': float(diff.std(ddof=1) / math.sqrt(len(diff))) if len(diff) > 1 else float('nan'),
        'wins': int(np.sum(diff < 0)), 'losses': int(np.sum(diff > 0)),
    }


def main(generations=8, popsize=12, sigma0=0.6, seed=42, N=5, workers=1,
         timing=False, sigma_e=0.0, val_reps=8, val_N=50, crn_seed=None,
         start='defaults', full_dist=False, tag='', floor=False,
         att_error_form=0, track_entry_gate_deg=None,
         track_entry_hold_s=None, track_entry_rate_tol=None,
         feedforward_mag=None, start_file=None, point_error_mode=0,
         track_dt=None, point_cost='angle', ground_limit_m=120.0,
         ground_p50_limit_m=10.0, cascade_outer_k=None,
         cascade_outer_p=None, cascade_outer_ki=None):
    t0 = time.perf_counter()
    if track_dt is not None:
        C.TRACK_DT = float(track_dt)
    C.POINT_COST_MODE = str(point_cost).lower()
    C.EARTH_POINT_GROUND_LIMIT_M = float(ground_limit_m)
    C.EARTH_POINT_GROUND_P50_LIMIT_M = float(ground_p50_limit_m)
    if cascade_outer_k is not None:
        C.CASCADE_OUTER_K = float(cascade_outer_k)
    if cascade_outer_p is not None:
        C.CASCADE_OUTER_P = float(cascade_outer_p)
    if cascade_outer_ki is not None:
        C.CASCADE_OUTER_KI = float(cascade_outer_ki)
    if track_entry_gate_deg is not None:
        C.TRACK_ENTRY_GATE_DEG = float(track_entry_gate_deg)
    if track_entry_hold_s is not None:
        C.TRACK_ENTRY_HOLD_S = float(track_entry_hold_s)
    if track_entry_rate_tol is not None:
        C.TRACK_ENTRY_RATE_TOL = float(track_entry_rate_tol)
    if feedforward_mag is not None:
        C.FEEDFORWARD_MAG = bool(feedforward_mag)
    lb = np.array([b[0] for b in BOUNDS])
    ub = np.array([b[1] for b in BOUNDS])
    lb_log = np.log(lb)
    ub_log = np.log(ub)
    x0 = np.array(OPTIMIZED if start == 'optimized' else DEFAULTS, float)
    if start_file:
        import json as _json
        with open(start_file) as _f:
            _payload = _json.load(_f)
        x0 = np.array([float(_payload['params'][n]) for n in PARAM_NAMES], float)
    theta0_log = np.log(np.clip(x0, lb, ub))

    # Common random numbers: one fixed dispersion field for the whole run.
    # (The old schedule used seed + gen, which made the score drift from
    # generation to generation by far more than the candidates differ.)
    crn = int(seed if crn_seed is None else crn_seed)
    noise = WhiteGaussianNoise(seed, sigma_e)

    best_cost = 1e9
    best_theta = theta0_log.copy()
    all_history = []
    all_run_data = []
    timing_acc = {'ns': {}, 'calls': {}, 'phase_ns': {}, 'steps': 0,
                  'phase_steps': [0, 0, 0], 'batch_ms': 0.0, 'evals': 0}

    pool = ThreadPoolExecutor(max_workers=workers) if workers > 1 else None
    try:
        es = _make_es(theta0_log, sigma0, popsize, seed, lb_log, ub_log)
        gen = 0
        while gen < generations and not es.stop():
            t_gen = time.perf_counter()

            t_ask = time.perf_counter()
            xs = es.ask()
            thetas = [np.exp(np.clip(x, lb_log, ub_log)) for x in xs]
            # Every candidate in the generation sees the SAME dispersion draws
            # (common random numbers), and the same draws in every generation.
            args_list = [(th, crn, N, timing, full_dist, floor, att_error_form,
                          point_error_mode) for th in thetas]
            ask_s = time.perf_counter() - t_ask

            t_map = time.perf_counter()
            completion = []
            if pool is None:
                results = []
                for i, a in enumerate(args_list):
                    rr = _eval_one(a)
                    results.append(rr)
                    completion.append({'task': i, 'worker': rr[4], 'eval_s': rr[2],
                                       'done_at_s': time.perf_counter() - t_map,
                                       'cost': float(rr[0])})
            else:
                futs = {pool.submit(_eval_one, a): i for i, a in enumerate(args_list)}
                results = [None] * len(args_list)
                for fut in as_completed(futs):
                    i = futs[fut]
                    rr = fut.result()
                    results[i] = rr
                    completion.append({'task': i, 'worker': rr[4], 'eval_s': rr[2],
                                       'done_at_s': time.perf_counter() - t_map,
                                       'cost': float(rr[0])})
            map_s = time.perf_counter() - t_map

            # ---- per-worker accounting ----
            # The old code keyed this on os.getpid(), which is the same for
            # every thread of a ThreadPoolExecutor: the table always showed a
            # single "process" and the utilisation exceeded 100%.
            worker_stats = {}
            for c in completion:
                w = worker_stats.setdefault(c['worker'], {'tasks': 0, 'busy_s': 0.0,
                                                         'first_done_s': None,
                                                         'last_done_s': 0.0})
                w['tasks'] += 1
                w['busy_s'] += c['eval_s']
                if w['first_done_s'] is None:
                    w['first_done_s'] = c['done_at_s']
                w['last_done_s'] = max(w['last_done_s'], c['done_at_s'])
            n_workers = max(1, len(worker_stats))
            for wid, w in worker_stats.items():
                w['idle_s'] = max(0.0, map_s - w['busy_s'])
                w['util_pct'] = 100.0 * w['busy_s'] / (map_s * n_workers) if map_s > 0 else 0.0

            vals = [rr[0] for rr in results]
            worker_eval_s = float(sum(rr[2] for rr in results))
            for rr in results:
                all_run_data.extend(rr[1])
                _accumulate_timing(timing_acc, rr[3])
            # the explicit white-Gaussian perturbation of the score
            vals = [v + noise.perturb() for v in vals]
            for x, cost in zip(xs, vals):
                cost = float(cost)
                if cost < best_cost:
                    best_cost = cost
                    best_theta = x.copy()

            t_tell = time.perf_counter()
            es.tell(xs, vals)
            tell_s = time.perf_counter() - t_tell

            gen += 1
            gen_s = time.perf_counter() - t_gen
            # parallel efficiency: useful work / (wall * workers)
            parallel_eff = (worker_eval_s / (map_s * n_workers)) if (n_workers > 1 and map_s > 0) else 1.0
            # evaluations per second (NOT "runs/s": a candidate that fails
            # early used to be counted as a full N-run evaluation)
            eval_rate = len(xs) / gen_s if gen_s > 0 else 0.0
            print(
                f"gen {gen}: best={min(vals):.6f} mean={np.mean(vals):.6f} "
                f"sigma={es.sigma:.4f} ({gen_s:.1f}s) "
                f"[ask {ask_s*1e3:.0f}ms | map {map_s:.1f}s | tell {tell_s*1e3:.0f}ms | "
                f"worker_sum {worker_eval_s:.1f}s | par_eff {parallel_eff*100:.0f}% | "
                f"{eval_rate:.2f} evals/s]",
                flush=True,
            )
            if worker_stats:
                print(f"    workers ({len(worker_stats)}/{n_workers}): "
                      f"{'thread':>18s} {'tasks':>5s} {'busy s':>8s} {'idle s':>8s} {'util':>6s}")
                for wid, w in sorted(worker_stats.items(), key=lambda kv: -kv[1]['busy_s']):
                    print(f"    {'':>16s} {wid:>18d} {w['tasks']:>5d} {w['busy_s']:>8.2f} "
                          f"{w['idle_s']:>8.2f} {w['util_pct']:>5.0f}%")

            gt = {
                "cma_seed": int(seed), "popsize": int(popsize),
                "gen": gen, "global_gen": gen,
                "best": float(min(vals)), "mean": float(np.mean(vals)),
                "sigma": float(es.sigma), "gen_s": gen_s,
                "ask_ms": ask_s * 1e3, "map_s": map_s, "tell_ms": tell_s * 1e3,
                "worker_eval_sum_s": worker_eval_s, "parallel_efficiency": parallel_eff,
                "evals_per_s": eval_rate, "n_tasks": len(xs), "N": N,
                "workers": {
                    str(wid): {"tasks": w["tasks"], "busy_s": w["busy_s"],
                               "idle_s": w["idle_s"], "util_pct": w["util_pct"],
                               "last_done_s": w["last_done_s"]}
                    for wid, w in sorted(worker_stats.items())},
                "tasks": sorted(completion, key=lambda c: c["task"]),
            }
            all_history.append(gt)
    finally:
        if pool is not None:
            pool.shutdown(wait=True)

    total_generations = gen

    # ---------------- cost map ----------------
    os.makedirs(os.path.join(os.path.dirname(__file__), '..', 'results_cost_map'), exist_ok=True)
    fuels = np.array([d['fuel'] for d in all_run_data])
    times = np.array([d['time'] for d in all_run_data])
    costs = np.array([d['cost'] for d in all_run_data])
    stem = 'cost_map' + (('_' + tag) if tag else '')
    np.savez(os.path.join(os.path.dirname(__file__), '..', 'results_cost_map', stem + '.npz'),
             fuel=fuels, time=times, cost=costs)
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        n_pts = len(all_run_data)
        marker = 20 if n_pts <= 50000 else 6
        alpha = 0.6 if n_pts <= 50000 else 0.35
        fig, ax = plt.subplots(figsize=(8, 6))
        sc = ax.scatter(fuels, times, c=costs, cmap='viridis_r', s=marker,
                        edgecolors='none', alpha=alpha)
        plt.colorbar(sc, ax=ax, label='Cost')
        ax.set_xlabel('Fuel consumption (kg)')
        ax.set_ylabel('Total time detumble+slew (s)')
        ax.set_title(f'Cost surface (optimizer, {n_pts} points)')
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join(os.path.dirname(__file__), '..', 'results_cost_map', stem + '.png'), dpi=150)
        plt.close(fig)
        print('cost map saved:', n_pts, 'points')
    except Exception as e:
        print('cost map generation failed:', e)

    theta_opt = np.exp(np.clip(best_theta, lb_log, ub_log))
    # ---- honest number: re-score on held-out seeds -----------------------
    validation = _validate(theta_opt, N=val_N, reps=val_reps, seed=100000 + seed,
                          point_error_mode=point_error_mode,
                            label='held-out validation', full_dist=full_dist,
                            floor=floor, att_error_form=att_error_form)
    baseline = _validate(np.array(REFERENCE, float), N=val_N, reps=val_reps,
                          point_error_mode=point_error_mode,
                         seed=100000 + seed, label='pre-P3 reference baseline',
                         full_dist=full_dist, floor=floor,
                         att_error_form=att_error_form)
    paired = _paired_comparison(theta_opt, np.array(REFERENCE, float), N=val_N,
                                  point_error_mode=point_error_mode,
                                reps=val_reps, seed=100000 + seed,
                                full_dist=full_dist, floor=floor,
                                att_error_form=att_error_form)
    print()
    print('held-out validation (seeds never used in the search):')
    print(f"   cost  {validation['cost_mean']:.6f} +/- {validation['cost_sem']:.6f} (sem, "
          f"{validation['reps']} reps x N={validation['N']})")
    print(f"   fuel  {validation['fuel_g_mean']*1000:.3f} g mean   "
          f"cone {validation['cone_deg_mean']:.4f} deg   "
          f"box {validation['box_km_max']:.3f} km max")
    print(f"   violating runs {validation['violating_runs']}  failed runs {validation['failed_runs']}")
    print(f"   pre-P3 reference baseline cost {baseline['cost_mean']:.6f} "
          f"+/- {baseline['cost_sem']:.6f}")
    print(f"   paired difference (optimized - reference) = {paired['diff_mean']:.6f} "
          f"+/- {paired['diff_sem']:.6f}   wins {paired['wins']}/{paired['reps']}")

    out = {
        "params": dict(zip(PARAM_NAMES, [float(x) for x in theta_opt])),
        "cost": validation['cost_mean'],
        "cost_search_best": float(best_cost),
        "validation": validation,
        "validation_baseline": baseline,
        "paired_vs_baseline": paired,
        "generations": total_generations,
        "time_s": time.perf_counter() - t0,
        "history": all_history,
        "timing": timing_acc if timing else None,
        "config": {"popsize": popsize, "sigma0": sigma0, "seed": seed,
                   "point_error_mode": int(point_error_mode),
                   "point_cost": str(getattr(C, 'POINT_COST_MODE', 'angle')),
                   "ground_limit_m": float(getattr(C, 'EARTH_POINT_GROUND_LIMIT_M', 120.0)),
                   "ground_p50_limit_m": float(getattr(C, 'EARTH_POINT_GROUND_P50_LIMIT_M', 10.0)),
                   "cascade_outer_K": float(getattr(C, 'CASCADE_OUTER_K', 3.0)),
                   "cascade_outer_P": float(getattr(C, 'CASCADE_OUTER_P', 0.0)),
                   "cascade_outer_Ki": float(getattr(C, 'CASCADE_OUTER_KI', 0.0)),
                   "track_dt_s": float(C.TRACK_DT),
                   "crn_seed": crn, "sigma_e": float(sigma_e),
                   "N": N, "workers": workers, "timing": timing,
                   "n_thrusters": len(C.THRUSTER_POS),
                   "tau_max": float(getattr(C, 'ACS_TAU_MAX', 0.1)),
                   "track_dt": float(getattr(C, 'TRACK_DT',)),
                   "implicit_pd": bool(getattr(C, 'IMPLICIT_PD', True)),
                   "implicit_track_only": bool(getattr(C, 'IMPLICIT_TRACK_ONLY', False)),
                   "thruster_mode": 3,
                   "track_embedded": False,
                   "orbit_hold": bool(getattr(C, 'ORBIT_HOLD', True)),
                   "box_km": float(getattr(C, 'ORBIT_BOX_KM', 5.0)),
                   "cone_deg": float(getattr(C, 'SUN_KEEP_IN_CONE_DEG', 15.0)),
                   "disp_r_km": float(getattr(C, 'DISP_R_KM', 1.0)),
                   "disp_v_mps": float(getattr(C, 'DISP_V_MPS', 0.5)),
                   "full_dist": bool(full_dist), "tag": tag,
                   "floor": bool(floor),
                   "att_error_form": int(att_error_form),
                   "track_entry_gate_deg": float(getattr(C, 'TRACK_ENTRY_GATE_DEG', 0.0)),
                   "track_entry_hold_s": float(getattr(C, 'TRACK_ENTRY_HOLD_S', 0.0)),
                   "track_entry_rate_tol": float(getattr(C, 'TRACK_ENTRY_RATE_TOL', 0.0)),
                   "cost_mode": "control-cost + hard requirement penalties"},
    }
    os.makedirs(os.path.join(os.path.dirname(__file__), '..', 'results_opt'), exist_ok=True)
    out_name = 'opt_result%s.json' % (('_' + tag) if tag else '')
    with open(os.path.join(os.path.dirname(__file__), '..', 'results_opt', out_name), 'w') as f:
        json.dump(out, f, indent=2)
    print(json.dumps({k: out[k] for k in ('params', 'cost', 'cost_search_best',
                                          'generations', 'time_s')}, indent=2))


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser(description='CMA-ES gain/TS optimizer (C++ batch kernel)')
    ap.add_argument('--generations', type=int, default=8)
    ap.add_argument('--popsize', type=int, default=12)
    ap.add_argument('--sigma0', type=float, default=0.6)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--N', type=int, default=5, help='MC runs per candidate')
    ap.add_argument('--workers', type=int, default=1)
    ap.add_argument('--sigma-e', type=float, default=0.0,
                    help='declared white-Gaussian score perturbation sigma (0 = deterministic)')
    ap.add_argument('--crn-seed', type=int, default=None,
                    help='dispersion seed used for every candidate and generation')
    ap.add_argument('--start', choices=('defaults', 'optimized'), default='defaults',
                    help='starting point: the reference DEFAULTS or the P3 optimum')
    ap.add_argument('--val-reps', type=int, default=8)
    ap.add_argument('--val-N', type=int, default=50)
    ap.add_argument('--timing', action='store_true',
                    help='collect the C++ timing registry (slow; diagnostics only)')
    ap.add_argument('--full-dist', action='store_true',
                    help='all five PREFIRE-like disturbances (default: GG only)')
    ap.add_argument('--tag', default='',
                    help='suffix for opt_result_<tag>.json and the cost map')
    ap.add_argument('--floor', action='store_true',
                    help='diagnostic: score a cone violation by actual cone '
                         'instead of the flat VIOLATION_COST')
    ap.add_argument('--error-form', type=int, default=0,
                    choices=(0, 1, 2, 3),
                    help='attitude error: 0 quaternion shortest path, '
                         '1 MRP, 2 continuous long-path quaternion')
    ap.add_argument('--track-gate-deg', type=float, default=None,
                    help='track-KPI entry gate cone [deg]; 0 disables')
    ap.add_argument('--track-gate-hold', type=float, default=None,
                    help='seconds the sun angle must stay inside the gate')
    ap.add_argument('--track-gate-rate', type=float, default=None,
                    help='rate condition for the gate [rad/s]; 0 ignores it')
    ap.add_argument('--feedforward-mag', action='store_true',
                    help='enable magnetic-torque feedforward in the controller')
    ap.add_argument('--track-dt', type=float, default=None,
                    help='override C.TRACK_DT (e.g. 0.2)')
    ap.add_argument('--point-error-mode', type=int, default=0, choices=(0, 1, 2),
                    help='0 = attitude-angle PID, 1 = distance-conditioned PID, '
                         '2 = angle->distance cascade')
    ap.add_argument('--point-cost', default='angle', choices=('angle', 'ground'),
                    help='pointing cost: angle cone (default) or ground-distance '
                         'p50+p95 from the WGS84 KPI')
    ap.add_argument('--ground-limit-m', '--ground-p95-limit-m',
                    dest='ground_limit_m', type=float, default=120.0,
                    help='ground p95 limit [m] when --point-cost ground')
    ap.add_argument('--ground-p50-limit-m', type=float, default=10.0,
                    help='ground p50 limit [m] when --point-cost ground')
    ap.add_argument('--cascade-outer-k', type=float, default=None,
                    help='outer angle loop gain for point-error-mode 2')
    ap.add_argument('--cascade-outer-p', type=float, default=None)
    ap.add_argument('--cascade-outer-ki', type=float, default=None)
    ap.add_argument('--start-file', default=None,
                    help='JSON result file to use as the starting point')
    args = ap.parse_args()
    main(generations=args.generations, popsize=args.popsize, sigma0=args.sigma0,
         seed=args.seed, N=args.N, workers=args.workers, timing=args.timing,
         sigma_e=args.sigma_e, val_reps=args.val_reps, val_N=args.val_N,
         crn_seed=args.crn_seed, start=args.start, full_dist=args.full_dist,
         tag=args.tag, floor=args.floor,
         att_error_form=args.error_form,
         track_entry_gate_deg=args.track_gate_deg,
         track_entry_hold_s=args.track_gate_hold,
         track_entry_rate_tol=args.track_gate_rate,
         feedforward_mag=args.feedforward_mag,
         start_file=args.start_file, point_error_mode=args.point_error_mode,
         track_dt=args.track_dt, point_cost=args.point_cost,
         ground_limit_m=args.ground_limit_m,
         ground_p50_limit_m=args.ground_p50_limit_m,
         cascade_outer_k=args.cascade_outer_k,
         cascade_outer_p=args.cascade_outer_p,
         cascade_outer_ki=args.cascade_outer_ki)
