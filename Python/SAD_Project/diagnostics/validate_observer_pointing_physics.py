"""Isolate the attitude-kinematics error and disturbance feedforward effects."""
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from SAD_Project.diagnostics.compare_optical_throughput_bands import PROJECT
from SAD_Project.diagnostics.validate_disturbance_observer import SEED, RUNS, TAU_S, net_rmse
from SAD_Project.diagnostics.validate_nis_torque_calibration import run

ARMS = {
    'off': {},
    'previous_attitude_only': dict(observer_tau_s=TAU_S),
    'rigid_command_only': dict(rigid_body_midpoint=True),
    'rigid_net_torque': dict(observer_tau_s=TAU_S, rigid_body_midpoint=True),
    'rigid_net_aligned': dict(observer_tau_s=TAU_S, rigid_body_midpoint=True, observer_rate=True),
    'rigid_net_feedforward': dict(observer_tau_s=TAU_S, rigid_body_midpoint=True,
                                  observer_rate=True, disturbance_rejection=True),
    'feedforward_without_attitude_correction': dict(
        observer_tau_s=TAU_S, rigid_body_midpoint=True, observer_rate=True,
        observer_attitude=False, disturbance_rejection=True),
}


def evaluate(job):
    seed, name = job
    return run(seed, (0.,0.), diagnose_increment=True, **ARMS[name])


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
        stats['truth_initialized_increment_rms_arcsec'] = {
            k:np.mean([[f['truth_initialized_increment_rms_arcsec'][k] for f in r['passes']]
                        for r in rows],axis=0).tolist()
            for k in rows[0]['passes'][0]['truth_initialized_increment_rms_arcsec']
        }
        summary[arm] = stats
    path = PROJECT/'Python/SAD_Project/results_diagnostics/observer_pointing_physics_4_mc.json'
    path.write_text(json.dumps(dict(seed=SEED, runs=RUNS, summary=summary, per_seed=cases),
                               indent=2, allow_nan=False)+'\n')
    print(json.dumps(summary,indent=2))


if __name__ == '__main__':
    main()
