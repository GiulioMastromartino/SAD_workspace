"""Isolate attitude and rate uses of the gyro disturbance observer."""
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from SAD_Project.diagnostics.compare_optical_throughput_bands import PROJECT
from SAD_Project.diagnostics.validate_disturbance_observer import SEED, RUNS, TAU_S, net_rmse
from SAD_Project.diagnostics.validate_nis_torque_calibration import run

ARMS = {
    'off': {},
    'attitude_only': dict(observer_tau_s=TAU_S),
    'aligned': dict(observer_tau_s=TAU_S, observer_rate=True),
    'rate_only': dict(observer_tau_s=TAU_S, observer_rate=True, observer_attitude=False),
}


def evaluate(job):
    seed, name = job
    return run(seed, (0.,0.), **ARMS[name])


def main():
    with ProcessPoolExecutor(max_workers=8) as pool:
        values = list(pool.map(evaluate, [(s,a) for s in range(SEED,SEED+RUNS) for a in ARMS]))
    cases = {arm:values[i::len(ARMS)] for i,arm in enumerate(ARMS)}
    summary = {}
    for arm, rows in cases.items():
        stats = {k:np.mean([[f[k] for f in r['passes']] for r in rows],axis=0).tolist()
                 for k in ('feedback_rate_rmse_arcsec_s','truth_pointing_rms_arcsec',
                           'attitude_nees_per_dof','postpass_nis')}
        for k in ('ground_50m_coverage_pct','ground_r95_m'):
            stats[k] = np.mean([r['pointing'][k] for r in rows],axis=0).tolist()
        stats['pass_tb'] = np.mean([r['pass_tb'] for r in rows],axis=0).tolist()
        stats['net_torque_vector_rmse_uNm'] = net_rmse(rows)
        summary[arm] = stats
    path = PROJECT/'Python/SAD_Project/results_diagnostics/observer_feedback_alignment_4_mc.json'
    path.write_text(json.dumps(dict(seed=SEED, runs=RUNS, summary=summary, per_seed=cases),
                               indent=2, allow_nan=False)+'\n')
    print(json.dumps(summary,indent=2))


if __name__ == '__main__':
    main()
