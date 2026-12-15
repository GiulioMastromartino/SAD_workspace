"""Plan one calibration per orbit and replay each update when data are available."""
import csv
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from SAD_Project.diagnostics.compare_original_feedback import PROJECT, SEED, build_pointing_batch
from SAD_Project.diagnostics.joint_ground_calibration import ARCSEC, BLOCKS, fit_joint
from SAD_Project.diagnostics.validate_calibration_ten_orbits import ORBIT_COUNT, RUNS, summarize

NAMES = ('Maneuvers, correction off', 'Maneuvers, correction every orbit')
HISTORY = ('hist_t', 'hist_q1', 'hist_q2', 'hist_omega_imu')


def plan():
    import sad_py

    bp = build_pointing_batch('Low-elevation intercept', False, 50., True, True)
    period = float(2*np.pi*np.sqrt(bp.R_ORBIT**3/bp.MU))
    duration = 6*bp.maneuver_slew_s + 7*bp.maneuver_hold_s
    bp.track_duration_s = ORBIT_COUNT*period
    bp.record_history = True
    nominal = sad_py.run_mission_batch(1, SEED, bp)
    t = np.asarray(nominal['hist_t'])
    visible_t = t[np.asarray(nominal['hist_point_vis'], dtype=bool)]
    starts = [block[0] for block in BLOCKS]
    # Prefer the start at +600 s within each orbit. If it overlaps nominal
    # access, use an earlier feasible slot, then the earliest later slot.
    for i in range(2, ORBIT_COUNT):
        lo, hi = i*period, (i+1)*period
        candidates = np.ceil((lo + np.arange(60., period-duration-60., 30.))/.2)*.2
        viable = [float(s) for s in candidates
                  if not np.any((visible_t >= s-90.) & (visible_t <= min(s+duration+90., hi+90.)))]
        if not viable:
            raise RuntimeError(f'No clear calibration slot in orbit {i+1}')
        starts.append(min(viable, key=lambda s: abs(s-(lo+600.))))
    return period, [(start, start+duration) for start in starts]


def log_block(result, begin, end):
    sampled = np.asarray(result['hist_t']) - .2
    keep = (sampled >= begin) & (sampled < end)
    return {k: np.asarray(result[k]).reshape(len(sampled), -1)[keep] for k in HISTORY}


def run(offset, period, windows, phase_offset=0., corrections_only=False,
        phase_start_s=120., phase_end_s=None):
    import sad_py

    bp = build_pointing_batch('Low-elevation intercept', False, 50., True, True)
    bp.run_offset = offset
    bp.maneuver_t0_s = bp.maneuver_t2_s = 0.
    bp.maneuver_starts_s = [w[0] for w in windows]
    bp.record_history = True
    bp.phase_semimajor_offset_m = phase_offset
    if phase_offset:
        bp.phase_start_s = phase_start_s
        bp.phase_end_s = 3.*period if phase_end_s is None else phase_end_s
    bp.track_duration_s = ORBIT_COUNT * period
    baseline = None if corrections_only else summarize(
        sad_py.run_mission_batch(1, SEED, bp), period, bp.R_ORBIT)

    epochs, corrections, logs, scored = [], [], [], []
    usable_windows = []
    correction = np.zeros(3)
    for orbit, (begin, end) in enumerate(windows, 1):
        bp.track_duration_s = end + .4
        transient = sad_py.run_mission_batch(1, SEED, bp)
        block = log_block(transient, begin, end)
        drawn = .5 * (np.asarray(transient['est_st_bias_drawn']) +
                      np.asarray(transient['est_st_bias2_drawn']))
        del transient
        pair = np.isfinite(block['hist_q1']).all(axis=1) & np.isfinite(block['hist_q2']).all(axis=1)
        # Keep a block for the joint fit only if it can contribute two
        # distinct 5 s nodes with observations.
        node_count = len(np.unique(np.floor((block['hist_t'][pair, 0]-begin)/5.)))
        if node_count >= 2:
            trial_logs = [*logs, block]
            merged = {k: np.concatenate([r[k] for r in trial_logs]) for k in HISTORY}
            fit, sigma = fit_joint(merged, [*usable_windows, (begin, end)])
        else:
            fit, sigma = None, None
        if fit is not None:
            logs.append(block)
            usable_windows.append((begin, end))
            correction = fit
            epochs.append(end)
            corrections.append(correction.tolist())
            bp.common_bias_update_epochs_s = epochs
            bp.common_bias_updates = corrections
        scored.append(dict(orbit=orbit, start_s=begin, correction_epoch_s=end,
                           accepted=fit is not None, paired_frames=int(pair.sum()),
                           fit_sigma_arcsec=sigma,
                           residual_arcsec=float(np.linalg.norm(drawn-correction)/ARCSEC)))
        if offset == 0:
            print(f'First seed: orbit {orbit} fit accepted={fit is not None}, '
                  f'paired frames={int(pair.sum())}', flush=True)
    bp.track_duration_s = ORBIT_COUNT * period
    staged = summarize(sad_py.run_mission_batch(1, SEED, bp), period, bp.R_ORBIT)
    return dict(seed=SEED+offset, calibration=scored, arms=dict(zip(NAMES, (baseline, staged))))


def main():
    out = PROJECT / 'Python/SAD_Project/results_diagnostics/ground_calibration_each_orbit'
    out.mkdir(parents=True, exist_ok=True)
    period, windows = plan()
    print('Calibration schedule', windows, flush=True)
    runs = []
    with ProcessPoolExecutor(max_workers=3) as pool:
        for record in pool.map(run, range(RUNS), [period]*RUNS, [windows]*RUNS):
            runs.append(record)
            print(f'Matched seeds completed {len(runs)}/{RUNS}', flush=True)
    observations = []
    for i, (start, end) in enumerate(windows):
        c = [r['calibration'][i] for r in runs]
        row = dict(orbit=i+1, maneuver_start_s=start, correction_epoch_s=end,
                   accepted_updates=sum(s['accepted'] for s in c),
                   median_paired_frames=float(np.median([s['paired_frames'] for s in c])),
                   median_residual_arcsec=float(np.median([s['residual_arcsec'] for s in c])),
                   arms={})
        for name in NAMES:
            a = [r['arms'][name]['orbits'][i] for r in runs]
            coverage = [s['coverage_pct'] for s in a if s['coverage_pct'] is not None]
            radii = [s['r95_m'] for s in a if s['r95_m'] is not None]
            row['arms'][name] = dict(visible_seeds=len(coverage),
                                    mean_coverage_pct=float(np.mean(coverage)) if coverage else None,
                                    median_r95_m=float(np.median(radii)) if radii else None,
                                    seeds_meeting_90_pct=sum(s >= 90. for s in coverage))
        observations.append(row)
    summary = dict(runs=RUNS, period_s=period, orbits=observations, per_seed=runs)
    (out / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
    with (out / 'runs.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['seed', 'orbit', 'start_s', 'correction_epoch_s', 'fit_accepted',
                         'paired_frames', 'residual_arcsec', 'case', 'visible_s', 'coverage_pct', 'r95_m'])
        for r in runs:
            for i, c in enumerate(r['calibration']):
                for name in NAMES:
                    g = r['arms'][name]['orbits'][i]
                    writer.writerow([r['seed'], i+1, c['start_s'], c['correction_epoch_s'],
                                     c['accepted'], c['paired_frames'], c['residual_arcsec'], name,
                                     g['visible_s'], g['coverage_pct'], g['r95_m']])

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4), layout='constrained')
    orbit = np.arange(1, ORBIT_COUNT+1)
    a.plot(orbit, [r['median_residual_arcsec'] for r in observations],
           color='#005A9C', marker='o')
    a.set(ylabel='Median residual common bias [arcsec]', title='After each calibration')
    for name, color, marker, style in zip(NAMES, ('#555555', '#005A9C'), ('s', 'o'), ('--', '-')):
        b.plot(orbit, [r['arms'][name]['mean_coverage_pct'] for r in observations],
               label=name, color=color, marker=marker, linestyle=style)
    b.axhline(90, color='#252525', linestyle=':', label='90% coverage goal')
    b.set(ylim=(0, 100), ylabel='Mean visible time within 50 m [%]', title='Gaps indicate no target access')
    b.legend(fontsize=8, loc='upper left', bbox_to_anchor=(0, .86))
    for ax in (a, b):
        ax.set(xticks=orbit, xlabel='Nominal orbit number')
        ax.grid(alpha=.22)
    fig.suptitle(f'One calibration per orbit · {RUNS} matched seeds')
    fig.savefig(PROJECT / 'Report/Figures/fig_ground_calibration_each_orbit.png', dpi=180)


if __name__ == '__main__':
    main()
