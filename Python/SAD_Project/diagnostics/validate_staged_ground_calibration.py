"""Replay causal first- and second-maneuver calibrations on matched seeds."""
import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

from SAD_Project.diagnostics.compare_original_feedback import (
    PROJECT, SEED, build_pointing_batch, paired, plot,
)
from SAD_Project.diagnostics.joint_ground_calibration import ARCSEC, BLOCKS, FIELDS, fit_joint

ARMS = ('No correction', 'First maneuver only', 'First and second maneuvers')
COLUMNS = ('failed', 'reached_track', 'pass1_r95_m', 'pass2_r95_m',
           'pass1_coverage', 'pass2_coverage')


def run(offset):
    import sad_py

    bp = build_pointing_batch('Low-elevation intercept', False, 50., True, True)
    bp.run_offset = offset
    bp.record_history = True
    baseline = sad_py.run_mission_batch(1, SEED, bp)
    first, sigma1 = fit_joint(baseline, BLOCKS[:1])
    drawn = .5 * (np.asarray(baseline['est_st_bias_drawn']) +
                  np.asarray(baseline['est_st_bias2_drawn']))
    correction1 = np.zeros(3) if first is None else first
    bp.ctrl_st_common_bias_epoch_s = BLOCKS[0][1]
    bp.ctrl_st_common_bias = correction1.tolist()
    # The second block must see the actual first-corrected trajectory.
    interim = sad_py.run_mission_batch(1, SEED, bp) if first is not None else baseline
    joint, sigma2 = fit_joint(interim, BLOCKS)
    correction2 = correction1 if joint is None else joint
    bp.record_history = False
    if joint is not None:
        bp.ctrl_st_common_bias_second_epoch_s = BLOCKS[1][1]
        bp.ctrl_st_common_bias_second = correction2.tolist()
        staged = sad_py.run_mission_batch(1, SEED, bp)
    else:
        staged = interim
    arms = []
    for r in (baseline, interim, staged):
        arms.append([r['failed'][0], r['reached_track'][0],
                     *r['ground_pass_r95_m'][0], *r['ground_pass_coverage'][0]])
    calibration = [int(first is not None), int(joint is not None),
                   np.nan if sigma1 is None else sigma1, np.nan if sigma2 is None else sigma2,
                   np.linalg.norm(drawn)/ARCSEC, np.linalg.norm(drawn-correction1)/ARCSEC,
                   np.linalg.norm(drawn-correction2)/ARCSEC]
    return offset, np.array(arms, dtype=float), np.array(calibration, dtype=float)


def group(offsets):
    return [run(i) for i in offsets]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', type=int, default=1000)
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    if args.runs < 1 or args.workers < 1:
        parser.error('runs and workers must be positive')
    out = PROJECT / 'Python/SAD_Project/results_diagnostics' / f'ground_staged_calibration_50m_{args.runs}'
    out.mkdir(parents=True, exist_ok=True)
    checkpoint = out / 'checkpoint.npz'
    records = {}
    if checkpoint.exists():
        with np.load(checkpoint) as saved:
            records.update({int(i): (a, c) for i, a, c in zip(
                saved['offsets'], saved['arms'], saved['calibration'])})
        print(f'Resuming with {len(records)} completed matched seeds', flush=True)
    missing = [i for i in range(args.runs) if i not in records]
    batches = [missing[j:j+5] for j in range(0, len(missing), 5)]
    saved_count = len(records)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(group, batch) for batch in batches]
        for future in as_completed(futures):
            for i, arms, cal in future.result():
                records[i] = (arms, cal)
            if len(records) >= saved_count + 25 or len(records) == args.runs:
                offsets = sorted(records)
                pending = out / 'checkpoint_new.npz'
                np.savez(pending, offsets=offsets,
                         arms=np.stack([records[i][0] for i in offsets]),
                         calibration=np.stack([records[i][1] for i in offsets]))
                pending.replace(checkpoint)
                saved_count = len(records)
                print(f'Matched seeds completed {len(records)}/{args.runs}', flush=True)

    values = np.stack([records[i][0] for i in range(args.runs)])
    cals = np.stack([records[i][1] for i in range(args.runs)])
    np.testing.assert_array_equal(values[:, 1, 4], values[:, 2, 4])
    results = {name: dict(zip(FIELDS, [values[:, j, 0], values[:, j, 1],
                                      values[:, j, 2:4], values[:, j, 4:6]]))
               for j, name in enumerate(ARMS)}
    summary = dict(seed=SEED, runs=args.runs, requirement_m=50, windows=BLOCKS,
                   fits_accepted=dict(first=int(cals[:, 0].sum()), both=int(cals[:, 1].sum())),
                   median_bias_residual_arcsec=dict(zip(
                       ('uncorrected', 'first', 'both'), np.median(cals[:, 4:7], axis=0).tolist())),
                   arms={}, paired_coverage={})
    for j, (name, r) in enumerate(results.items()):
        cover = r['ground_pass_coverage']
        summary['arms'][name] = dict(
            reached=int(r['reached_track'].sum()), failed=int(r['failed'].sum()),
            mean_coverage_pct=(100*cover.mean(axis=0)).tolist(),
            meets_both=int(np.all(cover >= .9, axis=1).sum()))
        if j:
            summary['paired_coverage'][f'{name} minus baseline'] = paired(r, results[ARMS[0]])
    summary['paired_coverage']['Second update relative to first only'] = paired(
        results[ARMS[2]], results[ARMS[1]])
    (out / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
    with (out / 'runs.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['seed', 'first_fit_accepted', 'joint_fit_accepted',
                         'first_sigma_arcsec', 'joint_sigma_arcsec', 'prior_bias_arcsec',
                         'first_residual_arcsec', 'joint_residual_arcsec',
                         *(f'{name}_{column}' for name in ARMS for column in COLUMNS)])
        for i in range(args.runs):
            writer.writerow([SEED+i, *cals[i], *values[i].ravel()])
    plot(results, PROJECT / 'Report/Figures' / f'fig_ground_staged_calibration_50m_{args.runs}.png',
         runs=args.runs, requirement_m=50,
         title=f'Causal staged calibration · estimated feedback · {args.runs:,} matched seeds')
    checkpoint.unlink(missing_ok=True)
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
