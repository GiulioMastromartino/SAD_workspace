"""Compare unit, static, and dynamic actuator predictors on four matched seeds."""
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from SAD_Project.diagnostics.compare_optical_throughput_bands import PROJECT, SEED
from SAD_Project.diagnostics.validate_inertia_torque_pointing import RUNS, run_case


def run(offset):
    return dict(seed=SEED+offset, off=run_case(offset, False),
                static=run_case(offset, True), dynamic=run_case(offset, True, dynamic=True))


def main():
    with ProcessPoolExecutor(max_workers=RUNS) as pool:
        records = list(pool.map(run, range(RUNS)))
    keys = ('angle_median_arcsec', 'ground_r95_m', 'ground_50m_coverage_pct', 'pass_tb')
    summary = {k:{arm:np.mean([r[arm][k] for r in records], axis=0).tolist()
                  for arm in ('off','static','dynamic')} for k in keys}
    summary['heldout_rms_arcsec_s'] = {
        arm:float(np.sqrt(np.mean([r['dynamic']['fits'][1][f'heldout_{arm}_rms_arcsec_s']**2
                                  for r in records])))
        for arm in ('static','dynamic')
    }
    path = PROJECT/'Python/SAD_Project/results_diagnostics/dynamic_torque_pointing_4_mc.json'
    path.write_text(json.dumps(dict(summary=summary, per_seed=records),
                               indent=2, allow_nan=False)+'\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
