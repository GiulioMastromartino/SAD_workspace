"""Check longer gyro-transported QRAUKF feedback windows on matched seeds."""
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np

from SAD_Project.diagnostics.compare_optical_throughput_bands import PROJECT
from SAD_Project.diagnostics.validate_disturbance_rejection_mc import interval
from SAD_Project.diagnostics.validate_inertia_torque_pointing import SEPARATED_OFFSETS, run_case
from SAD_Project.diagnostics.validate_qraukf_attitude_window import feedback_errors

SEED, RUNS = 998100, 12
WINDOWS = (5.,8.,12.,20.,30.)
INTERCEPT = dict(intercept_horizon_s=.75, intercept_low_horizon_s=.4,
                 intercept_capture_m=5., intercept_low_capture_m=2.)


def job(args):
    offset, window = args
    errors = []

    def audit(h, period):
        errors.extend(feedback_errors(h, period))

    row = run_case(offset, True, coast_offsets=SEPARATED_OFFSETS, seed=SEED, audit=True,
                   attitude_window_s=window, attitude_window_rate=True, intercept=INTERCEPT,
                   audit_history=audit)
    if row['status'] != [0,1]:
        raise RuntimeError(f'Tracking failed at seed offset {offset}, window {window}')
    return dict(seed_base=SEED, seed_offset=offset, feedback_errors=errors, **row)


def summarize(rows, baseline):
    result = {}
    for key in ('inplane_rms_arcsec','inplane_jitter_arcsec','inplane_mean_arcsec',
                'pointing_inplane_rms_arcsec'):
        values = np.array([[r[key] for r in row['feedback_errors']] for row in rows])
        result[key] = (abs(values) if key=='inplane_mean_arcsec' else values).mean(axis=0).tolist()
        if key=='inplane_rms_arcsec':
            result['seeds_under_2_arcsec'] = (values < 2.).sum(axis=0).tolist()
    coverage = np.array([r['ground_50m_coverage_pct'] for r in rows])
    old = np.array([r['ground_50m_coverage_pct'] for r in baseline])
    result['coverage_pct'] = coverage.mean(axis=0).tolist()
    result['paired_coverage_delta'] = [interval(d) for d in (coverage-old).T]
    result['pass_tb'] = np.mean([r['pass_tb'] for r in rows],axis=0).tolist()
    return result


def main():
    with ProcessPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(job, product(range(RUNS), WINDOWS)))
    cases = {s:results[i::len(WINDOWS)] for i,s in enumerate(WINDOWS)}
    summary = {s:summarize(rows,cases[5.]) for s,rows in cases.items()}
    path = PROJECT/'Python/SAD_Project/results_diagnostics/long_attitude_windows_12_mc.json'
    path.write_text(json.dumps(dict(seed_base=SEED,runs=RUNS,summary=summary,per_window=cases),
                               indent=2,allow_nan=False)+'\n')
    print(json.dumps(summary,indent=2))


if __name__ == '__main__':
    main()
