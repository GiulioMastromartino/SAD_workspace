"""Run a 50-seed native-kernel truth-feedback pilot for direct intercept."""
import csv
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from SAD_Project.diagnostics.compare_original_feedback import (
    CSV_FIELDS, PROJECT, SEED, paired, plot, run_chunk, stats,
)


def main(requirement_m=200., low_elevation=False, estimated=False, truth_rate=False):
    names = ('Original PID', 'Distance-weighted PID', 'Direct ground intercept')
    out = PROJECT / 'Python/SAD_Project/results_diagnostics/ground_direct_truth'
    if requirement_m != 200.:
        out = out.with_name(f'{out.name}_{requirement_m:g}m')
    if low_elevation:
        names += ('Low-elevation intercept',)
        out = out.with_name(f'{out.name}_low_elevation')
    if estimated:
        state = 'estimate_truth_rate' if truth_rate else 'estimate'
        feedback = ('estimated attitude and truth rate' if truth_rate
                    else 'estimated attitude and time-aligned estimated rate')
        out = out.with_name(out.name.replace('ground_direct_truth', f'ground_direct_{state}'))
    else:
        state = 'truth'
        feedback = 'truth attitude and rate'
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(name, start, not estimated, requirement_m, estimated and not truth_rate) for name in names for start in (0, 25)]
    with ProcessPoolExecutor(max_workers=8) as pool:
        runs = [pool.submit(run_chunk, *job) for job in jobs]
        chunks = [future.result() for future in runs]
    results = {
        name: {key: np.concatenate([data[key] for method, _, data in chunks if method == name])
               for key in CSV_FIELDS}
        for name in names
    }
    summary = dict(seed=SEED, runs_per_controller=50, feedback=feedback,
                   requirement_m=requirement_m, horizon_s=1., capture_radius_m=25., arms={},
                   paired_coverage={})
    with (out / 'runs.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['controller', 'seed', *(c for cols in CSV_FIELDS.values() for c in cols)])
        for name, result in results.items():
            summary['arms'][name] = dict(
                failed=int(result['failed'].sum()), reached_track=int(result['reached_track'].sum()),
                passes=[stats(result, i) for i in range(2)],
                seeds_meeting_90_pct_both=int(np.all(
                    result['ground_pass_coverage'] >= .9, axis=1).sum()))
            for j in range(50):
                writer.writerow([name, SEED+j, *(entry for key in CSV_FIELDS
                                for entry in np.atleast_1d(result[key][j]))])
    if low_elevation:
        summary['low_elevation'] = dict(acquisition_lead_s=60, horizon_s=.5, capture_radius_m=10)
    for name in names[:-1]:
        summary['paired_coverage'][f'{names[-1]} minus {name}'] = paired(
            results[names[-1]], results[name])
    (out / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
    suffix = '' if requirement_m == 200. else f'_{requirement_m:g}m'
    if low_elevation:
        suffix += '_low_elevation'
    plot(results, PROJECT / 'Report/Figures' / f'fig_ground_direct_{state}{suffix}_mc.png',
         runs=50, requirement_m=requirement_m,
         title=f'Direct ground intercept · {feedback} · 50 matched seeds')
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--requirement-m', type=float, default=200.)
    parser.add_argument('--low-elevation', action='store_true')
    parser.add_argument('--estimated', action='store_true',
                        help='use estimated attitude and time-aligned estimated angular rate')
    parser.add_argument('--truth-rate', action='store_true',
                        help='pair estimated attitude with simulated truth rate')
    args = parser.parse_args()
    if args.truth_rate and not args.estimated:
        parser.error('--truth-rate requires --estimated')
    if not np.isfinite(args.requirement_m) or args.requirement_m <= 0.:
        parser.error('requirement must be finite and positive')
    main(args.requirement_m, args.low_elevation, args.estimated, args.truth_rate)
