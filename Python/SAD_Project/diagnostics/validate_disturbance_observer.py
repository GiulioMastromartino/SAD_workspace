"""Test the gyro-based disturbance observer on four new matched seeds."""
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from SAD_Project.diagnostics.compare_optical_throughput_bands import PROJECT
from SAD_Project.diagnostics.validate_nis_torque_calibration import run, summarize

SEED = 998000
RUNS = 4
TAU_S = 15.


def run_pair(seed):
    return [run(seed, (0.,0.), observer_tau_s=tau) for tau in (0.,TAU_S)]


def net_rmse(rows):
    values = np.asarray([[f['model_vs_net_torque_rmse_nm'] for f in r['passes']]
                         for r in rows])
    return (1e6*np.sqrt(np.mean(np.sum(values**2,axis=2),axis=0))).tolist()


def main():
    with ProcessPoolExecutor(max_workers=RUNS) as pool:
        off, on = zip(*pool.map(run_pair, range(SEED, SEED+RUNS)))
    summary = {k:dict(summarize(rows), net_torque_vector_rmse_uNm=net_rmse(rows))
               for k,rows in [('off',off),('on',on)]}
    result = dict(seed=SEED, runs=RUNS, observer_tau_s=TAU_S,
                  summary=summary, per_seed={'off':off,'on':on})
    path = PROJECT/'Python/SAD_Project/results_diagnostics/disturbance_observer_4_mc.json'
    path.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    print(json.dumps({arm:{k:v for k,v in values.items() if k in (
        'postpass_nis','attitude_nees_per_dof','truth_pointing_rms_arcsec',
        'coverage_50m_pct','net_torque_vector_rmse_uNm','pass_tb')}
        for arm,values in summary.items()}, indent=2))


if __name__ == '__main__':
    main()
