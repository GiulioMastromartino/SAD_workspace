"""Compare three controllers under the original ground map's feedback."""
import csv
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from SAD_Project.diagnostics.compare_ground_outer_p import PROJECT, FIELDS, stats
from SAD_Project.diagnostics.mc_bank2 import VECTOR


CONTROLLERS = ('Original PID', 'Tuned predictor', 'Lab 10')
METHODS = {
    'Original PID': 0,
    'Distance-weighted PID': 1,
    'Bounded outer P': 3,
    'Rotating valley P': 4,
    'Geometry prediction': 5,
    'Spacecraft predictor': 6,
    'Distance-weighted predictor': 7,
    'Tuned predictor': 7,
    'Lab 10': 0,
}
CSV_FIELDS = {
    'failed': ('failed',),
    'reached_track': ('reached_track',),
    'fuel_used': ('fuel_kg',),
    'ground_pass_r95_m': ('pass1_r95_m', 'pass2_r95_m'),
    'ground_pass_coverage': ('pass1_coverage', 'pass2_coverage'),
    'ground_pass_visible': ('pass1_visible_samples', 'pass2_visible_samples'),
}
SEED = 990000
RUNS = 1000


def build_pointing_batch(controller, truth=False, requirement_m=200., estimated_rate=False,
                         command_midpoint=False):
    from SAD_Project.optimization import pointing_map as pm

    params = json.loads(Path(VECTOR).read_text())['params']
    theta = np.array([params[k] for k in pm.BP.space(4)[0]])
    bp = pm.B._bp(theta, 4, True)
    bp.track_dt = 0.2
    bp.ctrl_use_est = not truth
    bp.ctrl_predict = False
    bp.ctrl_use_est_rate = estimated_rate and not truth
    bp.imu_model = 2
    bp.maneuver_t0_s = 600.0
    bp.maneuver_t2_s = 6840.0
    bp.point_roll_avoid = True
    bp.point_roll_max_deg = 90.0
    bp.point_roll_rate_deg_s = 2.0
    bp.st_secondary = 2
    bp.st2_mount_cant_deg = 100.0
    bp.st2_mount_azim_deg = 180.0
    bp.qraukf_n_st_heads = 2
    bp.point_ground_cone_deg = float(getattr(pm.C, 'EARTH_POINT_CONE_DEG', 1.0))
    bp.est_command_midpoint = command_midpoint
    bp.ground_requirement_m = requirement_m
    bp.record_history = False
    bp.point_error_mode = METHODS.get(controller, 0)
    if controller == 'Direct ground intercept':
        bp.point_controller = 2
    elif controller == 'Low-elevation intercept':
        bp.point_controller = 3
        bp.point_lead_s = 60.0
        bp.point_lead2_s = 60.0
    elif controller not in METHODS:
        raise ValueError(f'Unsupported controller {controller}')
    if bp.point_error_mode >= 4:
        bp.ground_outer_gain = 1.0
        bp.ground_prediction_s = 1.6
    if controller == 'Tuned predictor':
        bp.ground_pass2_weight = 0.25
    if controller == 'Lab 10':
        bp.lab10_detumble = True
        bp.lab10_pointing = True
    return bp


def run_chunk(controller, start, truth=False, requirement_m=200., estimated_rate=False,
              command_midpoint=False):
    import sad_py

    bp = build_pointing_batch(controller, truth, requirement_m, estimated_rate, command_midpoint)
    bp.run_offset = start
    result = sad_py.run_mission_batch(25, SEED, bp)
    return controller, start, {k: np.asarray(result[k]) for k in FIELDS}


def paired(a, b):
    rng = np.random.default_rng(20261214)
    complete = ((a['failed'] == 0) & (b['failed'] == 0)
                & (a['reached_track'] == 1) & (b['reached_track'] == 1))
    deltas = 100 * (a['ground_pass_coverage'] - b['ground_pass_coverage'])
    output = {}
    for label, sample in [('all_seeds', deltas), ('both_tracked', deltas[complete])]:
        if not len(sample):
            continue
        means = np.concatenate([
            sample[rng.integers(len(sample), size=(500, len(sample)))].mean(axis=1)
            for _ in range(40)])
        output[label] = dict(n=len(sample), mean_delta_pp=sample.mean(axis=0).tolist(),
                             ci95_pp=np.quantile(means, [.025, .975], axis=0).T.tolist())
    return output


def plot(results, path, runs=RUNS, title=None, requirement_m=200.):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.legend_handler import HandlerTuple

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5), layout='constrained')
    many = len(results) > 3
    width = .82 / len(results)
    colors = ('#005A9C', '#D99800', '#624498', '#292929', '#478CC3',
              '#8058A6', '#767676', '#004E66', '#50505A')
    styles = ('-', '--', '-.', ':', '-', '--', '-.', ':', '-')
    markers = ('o', 's', '^', 'D', 'v', 'P', 'X', 'h', '*')
    hatches = ('', '//', 'xx', '..', '\\', '++', 'oo', '--', '**')
    swatches = []
    for i, (name, data) in enumerate(results.items()):
        color = colors[i]
        for p in (0, 1):
            values = np.sort(data['ground_pass_r95_m'][:, p])
            values = values[np.isfinite(values)]
            axes[p].step(values, np.arange(1, len(values) + 1) / runs, where='post',
                         label=name, color=color, linestyle=styles[i],
                         marker=markers[i], markersize=4, markevery=(i * 8 + 20, 125),
                         linewidth=1.6)
        bars = axes[2].bar(np.arange(2) + width * (i - (len(results) - 1) / 2),
                           100 * data['ground_pass_coverage'].mean(axis=0),
                           width=.95 * width, color=color, hatch=hatches[i],
                           edgecolor='#171717', linewidth=.5)
        swatches.append(bars[0])
        for bar in bars:
            bar.set_hatch_linewidth(.8)
        axes[2].bar_label(bars, fmt='%.1f', fontsize=8, rotation=90 if many else 0)
    for p, ax in enumerate(axes[:2]):
        ax.set(title=f'Pass {p + 1}', xscale='log', xlabel='Per-run ground r95 [m]',
               ylabel='Fraction of all seeds', ylim=(0, 1.03))
        ax.grid(alpha=.25)
    if many:
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(list(zip(handles, swatches)), labels, loc='outside lower center',
                   ncols=3, fontsize=9, handlelength=4,
                   handler_map={tuple: HandlerTuple(ndivide=None)})
    else:
        axes[0].legend(fontsize=8)
    axes[2].set(xticks=[0, 1], xticklabels=['Pass 1', 'Pass 2'], ylim=(0, 108),
                ylabel=f'Visible time within {requirement_m:g} m [%]')
    axes[2].grid(axis='y', alpha=.25)
    fig.suptitle(title or f'Original feedback · estimated attitude and truth angular rate · {runs:,} matched seeds')
    fig.savefig(path, dpi=175)
    plt.close(fig)


def main(all_methods=False):
    baseline = PROJECT / 'Python/SAD_Project/results_diagnostics/ground_original_feedback_1000'
    out = baseline.with_name('ground_original_feedback_all_1000') if all_methods else baseline
    out.mkdir(parents=True, exist_ok=True)
    controllers = tuple(METHODS) if all_methods else CONTROLLERS
    results = {name: {} for name in controllers}
    if all_methods:
        saved = json.loads((baseline / 'summary.json').read_text())
        if (saved['seed'], saved['runs_per_controller'], saved['shared_bank'],
            saved['calibration_s'], saved['requirement_m'], saved['feedback']) != (
                SEED, RUNS, Path(VECTOR).name, [600, 6840], 200, 'estimated attitude, truth rate'):
            raise ValueError('Saved controller runs use different evaluation settings')
        with (baseline / 'runs.csv').open() as stream:
            rows = list(csv.DictReader(stream))
        for name in CONTROLLERS:
            arm = sorted((row for row in rows if row['controller'] == name),
                         key=lambda row: int(row['seed']))
            if [int(row['seed']) for row in arm] != list(range(SEED, SEED + RUNS)):
                raise ValueError(f'Saved seed range does not match for {name}')
            for field, columns in CSV_FIELDS.items():
                values = np.array([[float(row[c]) for c in columns] for row in arm])
                results[name][field] = values[:, 0] if len(columns) == 1 else values
    pending = tuple(name for name in controllers if not results[name])
    with ProcessPoolExecutor(max_workers=8) as pool:
        jobs = [pool.submit(run_chunk, name, start)
                for start in range(0, RUNS, 25) for name in pending]
        for i, done in enumerate(as_completed(jobs), 1):
            name, start, chunk = done.result()
            target = results[name]
            for field, values in chunk.items():
                target.setdefault(field, np.empty((RUNS, *values.shape[1:]), dtype=values.dtype))
                target[field][start:start + len(values)] = values
            if i % 12 == 0 or i == len(jobs):
                print(f'MC batches {i}/{len(jobs)}', flush=True)
    summary = dict(seed=SEED, runs_per_controller=RUNS, feedback='estimated attitude, truth rate',
                   shared_bank=Path(VECTOR).name, calibration_s=[600, 6840], requirement_m=200,
                   arms={}, paired_coverage={})
    with (out / 'runs.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['controller', 'seed', 'failed', 'reached_track', 'fuel_kg',
                         'pass1_r95_m', 'pass2_r95_m', 'pass1_coverage', 'pass2_coverage',
                         'pass1_visible_samples', 'pass2_visible_samples'])
        for name, result in results.items():
            summary['arms'][name] = dict(failed=int(result['failed'].sum()),
                                         reached_track=int(result['reached_track'].sum()),
                                         passes=[stats(result, i) for i in range(2)])
            for i in range(RUNS):
                writer.writerow([name, SEED+i, result['failed'][i], result['reached_track'][i],
                                 result['fuel_used'][i], *result['ground_pass_r95_m'][i],
                                 *result['ground_pass_coverage'][i], *result['ground_pass_visible'][i]])
    for name in controllers:
        if name != 'Original PID':
            summary['paired_coverage'][f'{name} minus Original PID'] = paired(
                results[name], results['Original PID'])
    summary['paired_coverage']['Tuned predictor minus Lab 10'] = paired(
        results['Tuned predictor'], results['Lab 10'])
    if all_methods:
        summary['reused_controllers'] = list(CONTROLLERS)
        summary['outer_gain'] = {'Bounded outer P': .35, 'valley_and_predictor_methods': 1.0}
        summary['prediction_s'] = 1.6
        summary['tuned_pass2_weight'] = .25
    (out / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
    suffix = 'all_1000' if all_methods else '1000'
    plot(results, PROJECT / 'Report/Figures' / f'fig_ground_original_feedback_{suffix}_mc.png')


def ground_maps():
    """Render the original six-seed ground-map layout for each controller."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from SAD_Project.optimization import pointing_map as pm

    params = json.loads(Path(VECTOR).read_text())['params']
    theta = np.array([params[k] for k in pm.BP.space(4)[0]])
    pm.NST = 2
    common = dict(dt=.2, two=True, imu=2, maneuver_t0=600., maneuver_t2=6840.,
                  roll=True, ctrl_est_rate=False)
    variants = [
        ('Original PID', 'pid', {}),
        ('Tuned predictor', 'tuned', dict(error_mode=7, outer_gain=1.,
                                         prediction_s=1.6, pass2_weight=.25)),
        ('Lab 10', 'lab10', dict(lab10=True)),
    ]
    for name, tag, controller in variants:
        rows = [(f'{name} on truth', dict(common, **controller, ctrl_est=False)),
                (f'{name} on estimate', dict(common, **controller, ctrl_est=True))]
        pm._ground_log_rows(
            theta, 6, SEED, rows,
            f'{name} · Ground offset from target, log radial axis\n'
            'Original feedback · same two-head filter bank and calibration',
            'Seeds 990000–990005 · calibration at 600 + 6840 s · truth angular rate in both rows',
            PROJECT / 'Report/Figures' / f'fig_ground_original_feedback_{tag}_map.png')
        plt.close('all')


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--maps', action='store_true', help='render the six-seed ground maps')
    parser.add_argument('--all-methods', action='store_true',
                        help='compare all methods and reuse the three original-feedback baselines')
    args = parser.parse_args()
    if args.maps:
        ground_maps()
    else:
        main(all_methods=args.all_methods)
