"""Sensitivity of the active QRAUKF tuning, with unchanged sensor and plant errors."""
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np

from SAD_Project.diagnostics.compare_original_feedback import (
    PROJECT, SEED, build_pointing_batch, paired,
)

RUNS = 16
STEP = 8
CASES = {
    'Current tuning': (1., 1.),
    'Attitude Q / 10': (.1, 1.),
    'Attitude Q / 100': (.01, 1.),
    'Gyro bias Q / 100': (1., .01),
    'Both Q blocks / 100': (.01, .01),
}
FIELDS = ('failed', 'reached_track', 'ground_pass_coverage', 'ground_pass_r95_m',
          'est_att_rms_obs', 'est_att_rms_coast', 'est_nis_diff_per_dof',
          'est_nis_common_per_dof', 'bank_pub')


def run(name, start):
    import sad_py

    bp = build_pointing_batch('Low-elevation intercept', False, 50., True, True)
    bp.run_offset = start
    attitude, bias = CASES[name]
    bp.qraukf_q_gyro *= attitude
    bp.qraukf_q_bias *= bias
    r = sad_py.run_mission_batch(STEP, SEED, bp)
    return name, {key: np.asarray(r[key]) for key in FIELDS}


def main():
    out = PROJECT / 'Python/SAD_Project/results_diagnostics/qraukf_tuning_audit'
    out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(run, name, start)
                   for name, start in product(CASES, range(0, RUNS, STEP))]
        chunks = [future.result() for future in futures]
    results = {name: {k: np.concatenate([r[k] for tag, r in chunks if tag == name])
                      for k in FIELDS} for name in CASES}
    summary = dict(seed=SEED, runs_per_case=RUNS, arms={}, paired_coverage={})
    baseline = results['Current tuning']
    for name, r in results.items():
        summary['arms'][name] = dict(
            primary_q_multipliers=CASES[name],
            reached=int(r['reached_track'].sum()), failed=int(r['failed'].sum()),
            mean_coverage_pct=(100*r['ground_pass_coverage'].mean(axis=0)).tolist(),
            median_r95_m=np.nanmedian(r['ground_pass_r95_m'], axis=0).tolist(),
            median_observed_att_rms_arcsec=float(3600*np.nanmedian(r['est_att_rms_obs'])),
            median_coast_att_rms_arcsec=float(3600*np.nanmedian(r['est_att_rms_coast'])),
            median_diff_nis_per_dof=float(np.nanmedian(r['est_nis_diff_per_dof'])),
            median_common_nis_per_dof=float(np.nanmedian(r['est_nis_common_per_dof'])),
            bank_publish_pct=(100*r['bank_pub'].reshape(-1,4).mean(axis=0)).tolist())
        if name != 'Current tuning':
            summary['paired_coverage'][name] = paired(r, baseline)['all_seeds']
    (out / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
