"""Paired C++ mission MC and the Lab 10 sister to the PID ground map.

Both MC arms use the two-member bank and the Lab 10 release-rate nominal.
The sister map uses the original PID figure's settings and seeds instead.

From Python/: env/bin/python -m SAD_Project.diagnostics.compare_lab10_controllers
"""
from __future__ import annotations

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from SAD_Project.diagnostics import mc_bank2

PROJECT = Path(__file__).resolve().parents[3]
ARMS = ('Project quaternion PID', 'Lab 10 detumbling + pointing')
METRICS = {
    'detumble_settle': ('Detumble exit time [s]', 1),
    'slew_settle': ('Track entry time [s]', 1),
    'point_cone_rms': ('In-cone boresight RMS [arcsec]', 3600),
    'point_ground_p95_m': ('Ground offset p95 [m]', 1),
    'fuel_used': ('Propellant used [kg]', 1),
}
FIELDS = (*METRICS, 'point_raw_rms_deg', 'failed', 'reached_track', 'point_visible_frac', 'point_cone_frac')


def run_chunk(task):
    arm, seed, start, count = task
    import sad_py

    bp = mc_bank2.make_bp()
    bp.run_offset = start
    bp.initial_body_rate = np.deg2rad([3.0, -2.0, 4.0])
    if arm == 1:
        bp.lab10_detumble = True
        bp.lab10_pointing = True
    result = sad_py.run_mission_batch(count, seed, bp)
    return arm, start, {key: np.asarray(result[key]) for key in FIELDS}


def completed(data):
    return (data['failed'] == 0) & (data['reached_track'] == 1)


def paired_mc(runs, workers, seed, out, figures):
    tasks = [(arm, seed, start, min(25, runs - start))
             for arm in range(2) for start in range(0, runs, 25)]
    data = [{key: np.empty(runs) for key in FIELDS} for _ in ARMS]
    start_time = perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, (arm, start, chunk) in enumerate(pool.map(run_chunk, tasks), 1):
            for key, values in chunk.items():
                data[arm][key][start:start + len(values)] = values
            if i % 8 == 0 or i == len(tasks):
                print(f'MC batches received {i}/{len(tasks)}', flush=True)

    paired = completed(data[0]) & completed(data[1])
    summary = {'initial_body_rate_deg_s': [3, -2, 4], 'runs_per_arm': runs, 'seed_start': seed, 'seed_end': seed + runs - 1,
               'both_completed': int(paired.sum()), 'wall_s': perf_counter() - start_time,
               'controllers': {}}
    for arm, result in zip(ARMS, data):
        values = {'failed': int(result['failed'].sum()),
                  'reached_track': int(result['reached_track'].sum())}
        for key, (label, scale) in METRICS.items():
            valid = paired & np.isfinite(data[0][key]) & np.isfinite(data[1][key])
            samples = result[key][valid] * scale
            if len(samples):
                p50, p90, p99 = np.percentile(samples, [50, 90, 99])
                values[label] = dict(n=len(samples), p50=p50, p90=p90, p99=p99)
        summary['controllers'][arm] = values
    out.mkdir(parents=True, exist_ok=True)
    (out / 'lab10_controller_mc_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    with (out / 'lab10_controller_mc.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['seed', *(f'{name}_{key}' for name in ('project', 'lab10') for key in FIELDS)])
        for i in range(runs):
            writer.writerow([seed + i, *(arm[key][i] for arm in data for key in FIELDS)])
    comparison_figure(data, paired, figures / 'fig_lab10_controller_mc.png', runs)
    print(json.dumps(summary, indent=2), flush=True)


def comparison_figure(data, paired, path, runs):
    fig, grid = plt.subplots(2, 3, figsize=(13.5, 7.6), layout='constrained')
    axes = list(grid.flat)
    colors = ('#137382', '#b94f2d')
    for ax, (key, (label, scale)) in zip(axes, METRICS.items()):
        valid = paired & np.isfinite(data[0][key]) & np.isfinite(data[1][key])
        for i, arm in enumerate(data):
            x = np.sort(arm[key][valid] * scale)
            if x.size:
                ax.step(x, np.arange(1, x.size + 1) / x.size, where='post',
                        label=ARMS[i], color=colors[i], lw=1.8)
        if key in ('point_ground_p95_m', 'fuel_used') and valid.any():
            if all(np.all(arm[key][valid] > 0) for arm in data):
                ax.set_xscale('log')
        ax.set(xlabel=label, ylabel='Empirical cumulative fraction', ylim=(0, 1.03))
        ax.grid(alpha=0.25)
        if not valid.any():
            ax.text(0.5, 0.5, 'No paired observations', ha='center', transform=ax.transAxes)
    ax = axes[-1]
    metrics = ('Reached track', 'Failed')
    for i, arm in enumerate(data):
        counts = [arm['reached_track'].sum(), arm['failed'].sum()]
        bars = ax.bar(np.arange(2) + (i - 0.5) * 0.34, counts, width=0.34,
                      color=colors[i], label=ARMS[i])
        ax.bar_label(bars, padding=3, fmt='%.0f')
    ax.set(xticks=range(2), xticklabels=metrics, ylabel='Runs', ylim=(0, runs * 1.12))
    ax.legend(loc='upper right', fontsize=8)
    fig.suptitle(f'Controller Monte Carlo comparison · {runs:,} matched seeds\n'
                 f'Distributions use {paired.sum():,} pairs that completed both missions')
    fig.savefig(path, dpi=180)
    plt.close(fig)


def sister_map(figures):
    from SAD_Project.optimization import pointing_map as pm

    params = json.loads(Path(mc_bank2.VECTOR).read_text())['params']
    names = pm.BP.space(4)[0]
    theta = np.array([params[k] for k in names])
    tuned_path = Path(mc_bank2.VECTOR).with_name('bank_result_lab10_mc.json')
    tuned = json.loads(tuned_path.read_text())['params']
    tuned_theta = np.array([tuned[k] for k in names])
    common = dict(dt=0.2, two=True, imu=2, maneuver_t0=600.0, maneuver_t2=6840.0,
                  roll=True, lab10=True)
    rows = [('Lab 10 on truth', dict(common, ctrl_est=False)),
            ('Lab 10 on retuned estimate',
             dict(common, ctrl_est=True, bank2=True, row_theta=tuned_theta))]
    pm._ground_log_rows(
        theta, 6, 990000, rows,
        'Ground offset from the target, LOG radial axis\n'
        '6 matched runs, truth-free calibration at 600 + 6840 s — Lab 10 truth vs estimate',
        '0.2 s, IMU model 2, two heads, catalogue 53.5°/145° + 100°/180°, '
        'roll 90° @ 2°/s, seeds 990000–990005',
        figures / 'fig_pointing_map_ground_log_maneuver_lab10_truth.png')
    plt.close('all')


def tuned_ground_maps(figures):
    """Regenerate matched six-seed maps in the historical calibration scenario."""
    from SAD_Project.diagnostics.compare_ground_outer_p import lab10_theta
    from SAD_Project.optimization import pointing_map as pm

    pm.NST = 2
    params = json.loads(Path(mc_bank2.VECTOR).read_text())['params']
    theta = np.array([params[k] for k in pm.BP.space(4)[0]])
    common = dict(dt=0.2, two=True, imu=2, maneuver_t0=600.0, maneuver_t2=6840.0,
                  roll=True, bank2=True, ctrl_est_rate=True)
    variants = [
        ('Tuned spacecraft predictor', 'tuned_rollout', theta,
         dict(error_mode=7, outer_gain=1.0, prediction_s=1.6, pass2_weight=0.25)),
        ('Lab 10', 'lab10_aligned_rate', lab10_theta(), dict(lab10=True)),
    ]
    for name, tag, vector, settings in variants:
        rows = [(f'{name} on truth', dict(common, **settings, ctrl_est=False)),
                (f'{name} on estimate', dict(common, **settings, ctrl_est=True))]
        pm._ground_log_rows(
            vector, 6, 990000, rows,
            f'Ground offset from the target, LOG radial axis\n'
            f'{name} · 6 matched runs with calibration at 600 + 6840 s',
            '0.2 s, IMU model 2, two heads, roll 90° @ 2°/s, seeds 990000–990005',
            figures / f'fig_pointing_map_ground_log_maneuver_{tag}.png')
        plt.close('all')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', type=int, default=1000)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--seed', type=int, default=700000)
    parser.add_argument('--out', type=Path, default=PROJECT / 'Python/SAD_Project/results_diagnostics')
    parser.add_argument('--figures', type=Path, default=PROJECT / 'Report/Figures')
    parser.add_argument('--only', choices=('mc', 'map', 'tuned-maps'))
    args = parser.parse_args()
    if args.runs < 1 or args.workers < 1:
        parser.error('--runs and --workers must be positive')
    args.figures.mkdir(parents=True, exist_ok=True)
    if args.only == 'tuned-maps':
        tuned_ground_maps(args.figures)
        return
    if args.only != 'map':
        paired_mc(args.runs, args.workers, args.seed, args.out, args.figures)
    if args.only != 'mc':
        sister_map(args.figures)


if __name__ == '__main__':
    main()
