"""Paired native-kernel MC for PID angle, distance weighting and outer P."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import json
from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from SAD_Project.diagnostics import mc_bank2

PROJECT = Path(__file__).resolve().parents[3]
MODES = {0: 'Angle PID', 1: 'Distance-weighted PID', 3: 'Bounded outer P', 4: 'Rotating valley P', 5: 'Predictive valley P', 6: 'PID rollout', 7: 'Distance-weighted rollout', 8: 'Tuned distance-weighted rollout', 9: 'Lab 10'}
COLORS = {0: '#176d84', 1: '#c86b27', 3: '#468047', 4: '#824f9a', 5: '#bd4355', 6: '#3175db', 7: '#943540', 8: '#087f62', 9: '#b94f2d'}
FIELDS = ('failed', 'reached_track', 'fuel_used', 'ground_pass_r95_m',
          'ground_pass_coverage', 'ground_pass_visible')


def lab10_theta():
    from SAD_Project.optimization import bank_params
    path = Path(mc_bank2.VECTOR).with_name('bank_result_lab10_mc.json')
    params = json.loads(path.read_text())['params']
    return np.array([params[k] for k in bank_params.space(4)[0]])


def run_chunk(task):
    est, mode, start, count, seed, requirement, gain, lead, est_rate, *weights = task
    import sad_py

    bp = mc_bank2.make_bp(theta=lab10_theta() if mode == 9 else None)
    if mode == 9:
        bp.lab10_detumble = True
        bp.lab10_pointing = True
    bp.run_offset = start
    bp.ctrl_use_est = est
    bp.initial_body_rate = np.deg2rad([3.0, -2.0, 4.0])
    bp.point_error_mode = {8: 7, 9: 0}.get(mode, mode)
    if mode == 8:
        bp.ground_pass2_weight = weights[0]
    bp.ground_outer_gain = gain
    bp.ctrl_use_est_rate = est and est_rate
    if mode in (5, 6, 7, 8):
        bp.ground_prediction_s = lead
    bp.ground_requirement_m = requirement
    result = sad_py.run_mission_batch(count, seed, bp)
    return (est, mode), start, {k: np.asarray(result[k]) for k in FIELDS}


def stats(result, pass_index):
    reached = (result['failed'] == 0) & (result['reached_track'] == 1)
    r = result['ground_pass_r95_m'][:, pass_index]
    finite = r[reached & np.isfinite(r)]
    cover = result['ground_pass_coverage'][:, pass_index]
    return {
        'runs_with_r95': len(finite),
        'median_r95_m': float(np.median(finite)) if finite.size else None,
        'p90_r95_m': float(np.percentile(finite, 90)) if finite.size else None,
        'median_coverage_pct': float(100 * np.median(cover)),
        'mean_coverage_pct': float(100 * np.mean(cover)),
        'runs_with_visibility': int(np.count_nonzero(result['ground_pass_visible'][:, pass_index])),
    }


def paired_stats(results, reference=0):
    comparisons = {}
    for est in (False, True):
        base = results[est, reference]
        candidates = {1: (7, 8), 4: (5,), 5: (6,), 6: (7, 8), 7: (8,), 9: (8,)}
        for mode in candidates.get(reference, (1, 3, 4, 5, 6, 7, 8)):
            if (est, mode) not in results:
                continue
            alt = results[est, mode]
            passes = []
            for pi in range(2):
                dr = alt['ground_pass_r95_m'][:, pi] - base['ground_pass_r95_m'][:, pi]
                valid = np.isfinite(dr) & (alt['failed'] == 0) & (base['failed'] == 0)
                dc = 100.0 * (alt['ground_pass_coverage'][:, pi] - base['ground_pass_coverage'][:, pi])
                delta = float(dc.mean())
                half_ci = 1.96 * float(dc.std(ddof=1)) / np.sqrt(len(dc)) if len(dc) > 1 else None
                passes.append(dict(
                    paired_r95_runs=int(valid.sum()),
                    median_delta_r95_m=float(np.median(dr[valid])) if valid.any() else None,
                    mean_delta_coverage_pct_points=delta,
                    coverage_delta_ci95_pct_points=[delta - half_ci, delta + half_ci]
                    if half_ci is not None else None))
            comparisons[f'{"estimate" if est else "truth"} · {MODES[mode]} minus {MODES[reference]}'] = passes
    return comparisons


def render(results, path, runs, requirement):
    fig, axes = plt.subplots(2, 3, figsize=(14, 8), layout='constrained')
    modes = [mode for mode in MODES if (False, mode) in results]
    for row, est in enumerate((False, True)):
        for pi, ax in enumerate(axes[row, :2]):
            for mode in modes:
                name = MODES[mode]
                data = results[est, mode]
                completed = (data['failed'] == 0) & (data['reached_track'] == 1)
                r = data['ground_pass_r95_m'][:, pi]
                x = np.sort(r[completed & np.isfinite(r)])
                if x.size:
                    ax.step(x, np.arange(1, x.size + 1) / runs, where='post',
                            color=COLORS[mode], label=name, lw=1.7)
            ax.axvline(requirement, color='#333333', ls=':', label=f'{requirement:g} m requirement')
            ax.set(xscale='log', ylim=(0, 1.03), xlabel='Per-run ground r95 [m]',
                   ylabel='Fraction of all runs', title=f'{"Estimate" if est else "Truth"} · pass {pi + 1}')
            ax.grid(alpha=0.25)
        ax = axes[row, 2]
        width = 0.7 / len(modes)
        for i, mode in enumerate(modes):
            coverage = 100.0 * results[est, mode]['ground_pass_coverage'].mean(axis=0)
            bars = ax.bar(np.arange(2) + width * (i - (len(modes) - 1) / 2),
                          coverage, width=0.95 * width,
                          color=COLORS[mode])
            ax.bar_label(bars, fmt='%.1f', fontsize=8, padding=2, rotation=90)
        ax.set(xticks=[0, 1], xticklabels=['Pass 1', 'Pass 2'], ylim=(0, 108),
               ylabel='Mean visible time within requirement [%]',
               title=f'{"Estimate" if est else "Truth"} · {requirement:g} m coverage')
        ax.grid(axis='y', alpha=0.25)
    axes[0, 0].legend(fontsize=8, loc='lower right')
    fig.suptitle(f'Ground pointing · {runs:,} matched C++ Monte Carlo cases per arm')
    fig.savefig(path, dpi=175)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', type=int, default=1000)
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--seed', type=int, default=700000)
    parser.add_argument('--requirement-m', type=float, default=200.0)
    parser.add_argument('--outer-gain', type=float, default=0.35)
    parser.add_argument('--valley-gain', type=float, help='include the rotating-valley outer loop with this gain')
    parser.add_argument('--prediction-s', type=float, help='include predictive valley with this lead in seconds')
    parser.add_argument('--rollout', action='store_true', help='include the spacecraft and PID forecast')
    parser.add_argument('--est-rate', action='store_true', help='use estimated angular rates in estimate arms')
    parser.add_argument('--combined-baseline', type=Path,
                        help='reuse a matched 1000-seed summary and runs.csv directory for modes 0, 1 and 6')
    parser.add_argument('--pass2-weight', type=float,
                        help='include tuned rollout against saved full-weight rollout')
    parser.add_argument('--lab10', action='store_true',
                        help='compare tuned rollout with Lab 10 using their respective filter banks')
    parser.add_argument('--out', type=Path,
                        default=PROJECT / 'Python/SAD_Project/results_diagnostics/ground_outer_p')
    parser.add_argument('--figure', type=Path,
                        default=PROJECT / 'Report/Figures/fig_ground_outer_p_mc.png')
    args = parser.parse_args()
    if args.runs < 1 or args.workers < 1 or args.requirement_m <= 0:
        parser.error('runs, workers and requirement must be positive')
    args.out.mkdir(parents=True, exist_ok=True)
    modes = (0, 1, 3, 4) if args.valley_gain is not None else (0, 1, 3)
    if args.prediction_s is not None:
        if args.valley_gain is None or not np.isfinite(args.prediction_s) or args.prediction_s < 0:
            parser.error('prediction requires --valley-gain and a finite nonnegative lead')
        modes += (5,)
    if args.rollout:
        if args.prediction_s is None:
            parser.error('--rollout requires --prediction-s')
        modes += (6,)
    results = {}
    if args.combined_baseline:
        saved = json.loads((args.combined_baseline / 'summary.json').read_text())
        requested = dict(runs_per_arm=args.runs, seed=args.seed, requirement_m=args.requirement_m,
                         valley_gain=args.valley_gain, prediction_s=args.prediction_s,
                         estimated_rate=args.est_rate)
        if args.prediction_s is None or any(saved.get(k) != v for k, v in requested.items()):
            parser.error('combined comparison requires matching baseline settings')
        modes = (0, 1, 6, 7, 8) if args.pass2_weight is not None else (0, 1, 6, 7)
        with (args.combined_baseline / 'runs.csv').open() as stream:
            rows = list(csv.DictReader(stream))
        for est in (False, True):
            for mode in modes[:-1]:
                arm = sorted((row for row in rows
                              if row['state'] == ('estimate' if est else 'truth')
                              and row['controller'] == MODES[mode]), key=lambda row: int(row['seed']))
                if [int(row['seed']) for row in arm] != list(range(args.seed, args.seed + args.runs)):
                    parser.error('baseline seeds must be unique and match the requested seed range')
                cols = [('failed',), ('reached_track',), ('fuel_kg',),
                        ('pass1_r95_m', 'pass2_r95_m'), ('pass1_coverage', 'pass2_coverage'),
                        ('pass1_visible_samples', 'pass2_visible_samples')]
                results[est, mode] = {
                    field: np.asarray([[float(row[c]) for c in col] for row in arm]).reshape(
                        args.runs, *(() if len(col) == 1 else (len(col),)))
                    for field, col in zip(FIELDS, cols)}
    if args.pass2_weight is not None and (
            not (args.combined_baseline or args.lab10) or not 0 <= args.pass2_weight <= 1):
        parser.error('--pass2-weight requires a comparison mode and a weight in [0, 1]')
    if args.lab10:
        if args.combined_baseline or args.pass2_weight is None or args.prediction_s is None:
            parser.error('--lab10 requires --pass2-weight and --prediction-s with no saved baseline')
        modes = (8, 9)
    run_modes = modes[-1:] if args.combined_baseline else modes
    jobs = [(est, mode, start, min(25, args.runs - start), args.seed,
             args.requirement_m, args.valley_gain if mode in (4, 5, 6, 7, 8) else args.outer_gain,
             args.prediction_s, args.est_rate, args.pass2_weight)
            for start in range(0, args.runs, 25) for est in (False, True) for mode in run_modes]
    t0 = perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(run_chunk, job) for job in jobs]
        for i, future in enumerate(as_completed(futures), 1):
            arm, start, chunk = future.result()
            target = results.setdefault(arm, {})
            for key, values in chunk.items():
                if key not in target:
                    target[key] = np.empty((args.runs, *values.shape[1:]))
                target[key][start:start + len(values)] = values
            if i % 12 == 0 or i == len(jobs):
                print(f'MC batches {i}/{len(jobs)} · {perf_counter() - t0:.0f} s', flush=True)

    summary = dict(runs_per_arm=args.runs, seed=args.seed, requirement_m=args.requirement_m,
                   outer_gain=args.outer_gain, valley_gain=args.valley_gain, prediction_s=args.prediction_s, estimated_rate=args.est_rate, wall_s=perf_counter() - t0, arms={})
    with (args.out / 'runs.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['state', 'controller', 'seed', 'failed', 'reached_track', 'fuel_kg',
                         'pass1_r95_m', 'pass2_r95_m', 'pass1_coverage', 'pass2_coverage',
                         'pass1_visible_samples', 'pass2_visible_samples'])
        for (est, mode), result in sorted(results.items()):
            state = 'estimate' if est else 'truth'
            summary['arms'][f'{state} · {MODES[mode]}'] = {
                'failed': int(result['failed'].sum()),
                'reached_track': int(result['reached_track'].sum()),
                'passes': [stats(result, pi) for pi in range(2)],
            }
            for i in range(args.runs):
                writer.writerow([state, MODES[mode], args.seed + i, result['failed'][i],
                                 result['reached_track'][i], result['fuel_used'][i],
                                 *result['ground_pass_r95_m'][i],
                                 *result['ground_pass_coverage'][i],
                                 *result['ground_pass_visible'][i]])
    if 0 in modes:
        summary['paired_vs_angle_pid'] = paired_stats(results)
    if 9 in modes:
        summary['paired_vs_lab10'] = paired_stats(results, 9)
        summary['lab10_estimator'] = 'bank_result_lab10_mc.json'
    if 5 in modes:
        summary['paired_vs_rotating'] = paired_stats(results, 4)
    if 5 in modes and 6 in modes:
        summary['paired_vs_geometry_prediction'] = paired_stats(results, 5)
    if 7 in modes:
        summary['baseline_directory'] = str(args.combined_baseline.resolve())
        summary['paired_vs_distance_weighted'] = paired_stats(results, 1)
        summary['paired_vs_pid_rollout'] = paired_stats(results, 6)
    if 8 in modes:
        summary['pass2_weight'] = args.pass2_weight
        if 7 in modes:
            summary['paired_vs_full_weight_rollout'] = paired_stats(results, 7)
    (args.out / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
    args.figure.parent.mkdir(parents=True, exist_ok=True)
    render(results, args.figure, args.runs, args.requirement_m)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
