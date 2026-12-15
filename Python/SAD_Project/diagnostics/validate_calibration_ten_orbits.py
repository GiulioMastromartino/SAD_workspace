"""Check persistence of the staged calibration over ten nominal orbit periods."""
import csv
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from SAD_Project.diagnostics.compare_original_feedback import PROJECT, SEED, build_pointing_batch
from SAD_Project.diagnostics.joint_ground_calibration import BLOCKS, fit_joint

ORBIT_COUNT = 10
RUNS = 6
NAMES = ('No correction', 'Staged calibration')


def summarize(result, period, reference_radius=None):
    t = np.asarray(result['hist_t'])
    visible = np.asarray(result['hist_point_vis'], dtype=bool)
    distance = np.asarray(result['hist_point_ground_m'])
    valid = np.isfinite(distance)
    err = 3600*np.asarray(result['hist_est_err_deg'])
    spans = np.diff(np.r_[0., t])
    nominal_orbit = np.floor(t / period).astype(int)
    rows = []
    for orbit in range(ORBIT_COUNT):
        sel = visible & (nominal_orbit == orbit)
        hits = sel & valid
        vis_s = float(spans[sel].sum())
        rows.append(dict(
            orbit=orbit+1, visible_s=vis_s,
            coverage_pct=float(100*spans[hits & (distance <= 50)].sum()/vis_s) if vis_s else None,
            r95_m=float(np.percentile(distance[hits], 95)) if hits.any() else None,
            uncorrected_filter_error_median_arcsec=(
                float(np.median(err[sel & np.isfinite(err)])) if (sel & np.isfinite(err)).any() else None)))
    summary = dict(reached=int(result['reached_track'][0]), failed=int(result['failed'][0]),
                   end_s=float(t[-1]), orbits=rows, fuel_kg=float(result['fuel_used'][0]))
    if reference_radius is not None:
        radius = np.linalg.norm(np.asarray(result['hist_r']).reshape(-1, 3), axis=1)
        summary['max_radius_above_reference_m'] = float(np.max(radius - reference_radius))
        summary['max_abs_radius_excursion_m'] = float(np.max(abs(radius - reference_radius)))
    return summary


def run(offset):
    import sad_py

    bp = build_pointing_batch('Low-elevation intercept', False, 50., True, True)
    bp.run_offset = offset
    bp.record_history = True
    period = float(2*np.pi*np.sqrt(bp.R_ORBIT**3/bp.MU))
    # Fit using the unchanged two-orbit replay. Both lead settings are equal,
    # so extending the track duration does not shift acquisition guidance.
    short = sad_py.run_mission_batch(1, SEED, bp)
    first, _ = fit_joint(short, BLOCKS[:1])
    bp.ctrl_st_common_bias_epoch_s = BLOCKS[0][1]
    bp.ctrl_st_common_bias = first.tolist() if first is not None else [0.] * 3
    if first is not None:
        del short
        short = sad_py.run_mission_batch(1, SEED, bp)
    joint, _ = fit_joint(short, BLOCKS)
    del short
    bp.track_duration_s = ORBIT_COUNT * period
    staged_first = bp.ctrl_st_common_bias
    bp.ctrl_st_common_bias = [0.] * 3
    baseline = summarize(sad_py.run_mission_batch(1, SEED, bp), period)
    bp.ctrl_st_common_bias = staged_first
    if joint is not None:
        bp.ctrl_st_common_bias_second_epoch_s = BLOCKS[1][1]
        bp.ctrl_st_common_bias_second = joint.tolist()
    staged = summarize(sad_py.run_mission_batch(1, SEED, bp), period)
    return dict(seed=SEED+offset, period_s=period, first_fit=first is not None,
                second_fit=joint is not None, arms=dict(zip(NAMES, (baseline, staged))))


def main():
    out = PROJECT / 'Python/SAD_Project/results_diagnostics/ground_calibration_ten_orbits'
    out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=3) as pool:
        runs = []
        for r in pool.map(run, range(RUNS)):
            runs.append(r)
            print(f'Ten-orbit matched seeds completed {len(runs)}/{RUNS}', flush=True)
    summary = dict(runs=RUNS, orbit_count=ORBIT_COUNT, period_s=runs[0]['period_s'],
                   no_recalibration_after_s=BLOCKS[-1][1], arms={}, per_seed=runs)
    for name in NAMES:
        arms = [r['arms'][name] for r in runs]
        orbit_rows = []
        for orbit in range(ORBIT_COUNT):
            rows = [arm['orbits'][orbit] for arm in arms]
            coverage = [r['coverage_pct'] for r in rows if r['coverage_pct'] is not None]
            radii = [r['r95_m'] for r in rows if r['r95_m'] is not None]
            orbit_rows.append(dict(orbit=orbit+1, visible_runs=len(coverage),
                                   mean_coverage_pct=float(np.mean(coverage)) if coverage else None,
                                   median_r95_m=float(np.median(radii)) if radii else None,
                                   seeds_meeting_90_pct=sum(c >= 90. for c in coverage)))
        summary['arms'][name] = dict(reached=sum(arm['reached'] for arm in arms),
                                    failed=sum(arm['failed'] for arm in arms), orbits=orbit_rows)
    with (out / 'runs.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['seed', 'case', *runs[0]['arms'][NAMES[0]]['orbits'][0]])
        writer.writeheader()
        for r in runs:
            for name in NAMES:
                for row in r['arms'][name]['orbits']:
                    writer.writerow(dict(seed=r['seed'], case=name, **row))
    (out / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 4), layout='constrained')
    for name, color, marker, style in zip(NAMES, ('#555555', '#005A9C'), ('s', 'o'), ('--', '-')):
        rows = summary['arms'][name]['orbits']
        ax.plot([row['orbit'] for row in rows], [row['mean_coverage_pct'] for row in rows],
                label=name, color=color, marker=marker, linestyle=style)
    ax.axhline(90, color='#252525', linestyle=':', label='90% coverage goal')
    ax.set(xticks=range(1, ORBIT_COUNT+1), ylim=(0, 100), xlabel='Nominal orbit number',
           ylabel='Visible time within 50 m [%]',
           title=f'Calibration persistence · {RUNS} matched seeds · gaps indicate no visible target')
    ax.legend()
    ax.grid(alpha=.22)
    fig.savefig(PROJECT / 'Report/Figures/fig_ground_calibration_ten_orbits.png', dpi=180)


if __name__ == '__main__':
    main()
