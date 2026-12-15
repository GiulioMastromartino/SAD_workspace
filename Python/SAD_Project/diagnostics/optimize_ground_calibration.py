"""Screen closed calibration maneuvers and validate a separate paired seed set."""
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass

import numpy as np

from SAD_Project.diagnostics.calibrate_ground_common_bias import ARCSEC, estimate_common_bias
from SAD_Project.diagnostics.compare_original_feedback import (
    PROJECT, SEED, build_pointing_batch, paired, plot,
)

PILOT_SEED = 991000
PILOT_RUNS = 8
VALIDATION_RUNS = 50
ENDS = (1170., 7410.)
KEYS = ('failed', 'reached_track', 'ground_pass_r95_m', 'ground_pass_coverage', 'fuel_used')


@dataclass(frozen=True)
class Schedule:
    axes: tuple[int, int, int] = (1, -2, 3)
    angle_deg: float = 90.
    slew_s: float = 60.
    hold_s: float = 30.

    @property
    def windows(self):
        duration = 6 * self.slew_s + 7 * self.hold_s
        return tuple((end - duration, end) for end in ENDS)


CANDIDATES = (
    Schedule(), Schedule((-1, 2, -3)), Schedule((1, 3, -2)),
    Schedule((2, -3, 1)), Schedule((-2, 1, 3)), Schedule((3, -1, 2)),
    Schedule((-3, 2, 1)), Schedule((1, -2, 3), 75., 50., 38.),
    Schedule((-1, 2, -3), 75., 50., 38.), Schedule((2, -3, 1), 75., 50., 38.),
    Schedule((3, -1, 2), 60., 40., 46.), Schedule((1, 3, -2), 60., 40., 46.),
    Schedule((1, -2, 3), 105., 70., 21.), Schedule((-1, 2, -3), 105., 70., 21.),
    Schedule((2, -3, 1), 105., 70., 21.), Schedule((3, -1, 2), 105., 70., 21.),
    Schedule((1, -2, 3), 120., 80., 13.), Schedule((-1, 2, -3), 120., 80., 13.),
)



def task(schedule, seed, offset, replay):
    import sad_py

    assert 1.5 * schedule.angle_deg / schedule.slew_s <= 2.25
    bp = build_pointing_batch('Low-elevation intercept', False, 50., True, True)
    bp.maneuver_axes = schedule.axes
    bp.maneuver_angle_deg = schedule.angle_deg
    bp.maneuver_slew_s = schedule.slew_s
    bp.maneuver_hold_s = schedule.hold_s
    bp.maneuver_t0_s = schedule.windows[0][0]
    bp.maneuver_t2_s = schedule.windows[1][0]
    bp.run_offset = offset
    bp.record_history = True
    baseline = sad_py.run_mission_batch(1, seed, bp)
    estimate, windows = estimate_common_bias(baseline, schedule.windows)
    # Use the drawn bias only to score schedules offline. No truth goes into
    # the fit or into either controller's feedback.
    bias = .5 * (np.asarray(baseline['est_st_bias_drawn']) +
                 np.asarray(baseline['est_st_bias2_drawn']))
    correction = estimate if estimate is not None else np.zeros(3)
    corrected = None
    if replay:
        bp.record_history = False
        bp.ctrl_st_common_bias_epoch_s = ENDS[-1]
        bp.ctrl_st_common_bias = correction.tolist()
        corrected = sad_py.run_mission_batch(1, seed, bp)
    return dict(
        prior_arcsec=float(np.linalg.norm(bias) / ARCSEC),
        residual_arcsec=float(np.linalg.norm(bias - correction) / ARCSEC),
        fitted=estimate is not None, windows=windows,
        baseline={k: baseline[k] for k in KEYS},
        corrected={k: corrected[k] for k in KEYS} if replay else None,
    )


def main():
    out = PROJECT / 'Python/SAD_Project/results_diagnostics/ground_optimized_calibration_50m'
    out.mkdir(parents=True, exist_ok=True)
    pilot_path = out / 'pilot.json'
    cached = {}
    if pilot_path.exists():
        saved = json.loads(pilot_path.read_text())
        if saved['seed'] == PILOT_SEED and saved['runs_per_schedule'] == PILOT_RUNS:
            cached = {Schedule(tuple(row['schedule']['axes']), row['schedule']['angle_deg'],
                               row['schedule']['slew_s'], row['schedule']['hold_s']): row
                      for row in saved['scores']}
    with ProcessPoolExecutor(max_workers=8) as pool:
        trials = {schedule: [pool.submit(task, schedule, PILOT_SEED, i, False)
                              for i in range(PILOT_RUNS)] for schedule in CANDIDATES
                  if schedule not in cached}
        scores = []
        for schedule in CANDIDATES:
            if schedule in cached:
                scores.append(cached[schedule])
                continue
            jobs = trials[schedule]
            cases = [job.result() for job in jobs]
            residual = np.array([row['residual_arcsec'] for row in cases])
            scores.append(dict(
                schedule=asdict(schedule), windows_s=schedule.windows,
                fits=sum(row['fitted'] for row in cases),
                failures=sum(int(row['baseline']['failed'][0] or
                                 not row['baseline']['reached_track'][0]) for row in cases),
                rms_residual_arcsec=float(np.sqrt(np.mean(residual**2))),
                median_residual_arcsec=float(np.median(residual)),
                mean_paired_windows=np.mean([row['windows'] for row in cases], axis=0).tolist()))
            print(f'Pilot schedules completed {len(scores)}/{len(CANDIDATES)}', flush=True)
        best = min(range(len(scores)), key=lambda i: (scores[i]['failures'],
                                                     scores[i]['rms_residual_arcsec']))
        selected = CANDIDATES[best]
        (out / 'pilot.json').write_text(json.dumps(dict(seed=PILOT_SEED, runs_per_schedule=PILOT_RUNS,
                                                       scores=scores, selected=best), indent=2) + '\n')
        print('Selected', scores[best], flush=True)
        jobs = [pool.submit(task, selected, SEED, i, True) for i in range(VALIDATION_RUNS)]
        records = []
        for i, job in enumerate(jobs, 1):
            records.append(job.result())
            if i % 10 == 0:
                print(f'Validation seeds completed {i}/{VALIDATION_RUNS}', flush=True)

    def combine(arm):
        return {key: np.concatenate([r[arm][key] for r in records]) for key in KEYS}

    baseline, corrected = combine('baseline'), combine('corrected')
    np.testing.assert_array_equal(baseline['ground_pass_coverage'][:, 0],
                                  corrected['ground_pass_coverage'][:, 0])
    summary = dict(
        seed=SEED, runs=VALIDATION_RUNS, schedule=asdict(selected), windows_s=selected.windows,
        correction_epoch_s=ENDS[-1], accepted_fits=sum(r['fitted'] for r in records),
        median_drawn_bias_arcsec=float(np.median([r['prior_arcsec'] for r in records])),
        median_residual_bias_arcsec=float(np.median([r['residual_arcsec'] for r in records])),
        paired_coverage=paired(corrected, baseline), arms={},
    )
    arms = {'Selected maneuver, correction off': baseline, 'Selected maneuver, correction on': corrected}
    for name, result in arms.items():
        coverage = result['ground_pass_coverage']
        summary['arms'][name] = dict(
            reached=int(result['reached_track'].sum()), failed=int(result['failed'].sum()),
            mean_coverage_pct=(100*coverage.mean(axis=0)).tolist(),
            meets_both=int(np.all(coverage >= .9, axis=1).sum()),
            median_fuel_kg=float(np.median(result['fuel_used'])))
    (out / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
    with (out / 'runs.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['seed', 'fit_accepted', 'windows_1', 'windows_2', 'prior_bias_arcsec',
                         'residual_bias_arcsec', 'off_pass1_coverage', 'off_pass2_coverage',
                         'on_pass1_coverage', 'on_pass2_coverage'])
        for i, r in enumerate(records):
            writer.writerow([SEED+i, r['fitted'], *r['windows'], r['prior_arcsec'],
                             r['residual_arcsec'], *baseline['ground_pass_coverage'][i],
                             *corrected['ground_pass_coverage'][i]])
    plot(arms, PROJECT / 'Report/Figures/fig_ground_optimized_calibration_50m.png',
         runs=VALIDATION_RUNS, requirement_m=50,
         title='Selected calibration maneuver · 50 held-out seeds')
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
