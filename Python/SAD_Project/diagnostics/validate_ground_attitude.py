"""50 m attitude propagation using commanded torque and the nominal model."""
import csv
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from SAD_Project.diagnostics.compare_original_feedback import (
    CSV_FIELDS, PROJECT, SEED, paired, plot, run_chunk, stats,
)


def main():
    root = PROJECT / 'Python/SAD_Project/results_diagnostics'
    out = root / 'ground_command_midpoint_50m'
    out.mkdir(parents=True, exist_ok=True)
    cases = {
        'Commanded rate alignment only': (False,),
        'Commanded rate and attitude midpoint': (True,),
    }
    results = {}
    with ProcessPoolExecutor(max_workers=8) as pool:
        jobs = {name: [pool.submit(run_chunk, 'Low-elevation intercept', start,
                                  False, 50., True, *settings) for start in (0, 25)]
                for name, settings in cases.items()}
        for name, futures in jobs.items():
            chunks = [future.result()[2] for future in futures]
            results[name] = {key: np.concatenate([chunk[key] for chunk in chunks])
                             for key in CSV_FIELDS}
    summary = dict(seed=SEED, runs_per_controller=50, requirement_m=50, arms={},
                   paired_coverage={}, torque_model='commanded torque with nominal inertia',
                   sensor_errors='original', disturbances='original')
    with (out / 'runs.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['case', 'seed', *(c for cols in CSV_FIELDS.values() for c in cols)])
        for name, result in results.items():
            summary['arms'][name] = dict(
                failed=int(result['failed'].sum()), reached_track=int(result['reached_track'].sum()),
                passes=[stats(result, i) for i in range(2)],
                seeds_meeting_90_pct_both=int(np.all(
                    result['ground_pass_coverage'] >= .9, axis=1).sum()))
            for i in range(50):
                writer.writerow([name, SEED+i, *(value for key in CSV_FIELDS
                                for value in np.atleast_1d(result[key][i]))])
    summary['paired_coverage']['Attitude midpoint minus rate alignment only'] = paired(
        results['Commanded rate and attitude midpoint'], results['Commanded rate alignment only'])
    (out / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
    plot(results, PROJECT / 'Report/Figures/fig_ground_command_midpoint_50m.png',
         runs=50, requirement_m=50,
         title='Commanded-torque attitude propagation · estimated feedback · 50 matched seeds')


if __name__ == '__main__':
    main()
