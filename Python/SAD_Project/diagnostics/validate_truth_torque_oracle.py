"""Small matched comparison using simulator net torque as a diagnostic oracle."""
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from SAD_Project.diagnostics.compare_optical_throughput_bands import (
    PROJECT, build, optical_samples, period_of, waveform,
)
from SAD_Project.diagnostics.joint_ground_calibration import BLOCKS, fit_joint
from SAD_Project.diagnostics.validate_calibrated_torque_response import nominal_inertia
from SAD_Project.diagnostics.validate_inertia_torque_pointing import EXPERIMENT_OFFSETS

SEED, RUNS = 998000, 4
ARMS = ('Commanded torque', 'True net torque')


def run(seed, oracle):
    import sad_py

    bp = build('Low-elevation intercept', True, 0)
    bp.record_torque_diag = True
    bp.est_rigid_body_midpoint = True
    bp.est_disturbance_observer_epoch_s = BLOCKS[0][1]
    bp.diagnostic_truth_net_torque = oracle
    bp.inertia_coast_start_s = [start+delta for start,_ in BLOCKS for delta in EXPERIMENT_OFFSETS]

    def calibrate(index, history):
        return dict(mount_bias=fit_joint(history,BLOCKS[:index+1])[0],
                    inertia=nominal_inertia(bp),torque_gain=np.ones(3))

    h = sad_py.run_mission_batch(1,seed,bp,calibration_epochs=[end for _,end in BLOCKS],
                                 calibration=calibrate)
    if h['failed'][0] or not h['reached_track'][0]:
        raise RuntimeError(f'Tracking failed on seed {seed}')
    period = period_of(bp)
    _, volume = waveform(h,period)
    time = np.asarray(h['hist_t'])
    range_time, _, position, _, earth, _ = optical_samples(h,period)
    from SAD_Project.optimization.pointing_map import TGT
    slant = np.linalg.norm(earth.apply(TGT)-position,axis=1)/1000.
    idx = np.searchsorted(time,range_time)
    ground = np.asarray(h['hist_point_ground_m'])[idx]
    mask = ground <= 50.
    under = [slant[mask & choose] for choose in (range_time < period,range_time >= period)]
    vis_range = [[float(x.min()),float(x.max())] if x.size else None for x in under]
    true = h['hist_net_tau'].reshape(-1,3)
    pred = h['hist_model_tau'].reshape(-1,3)
    visible = np.asarray(h['hist_point_vis'], dtype=bool)
    masks = (visible & (time<period),visible & (time>=period) & (time<2*period))
    return dict(seed=seed, coverage_pct=(100*np.asarray(h['ground_pass_coverage'][0])).tolist(),
                slant_range_under_50m_km=vis_range, pass_tb=volume.tolist(),
                net_torque_vector_rmse_uNm=[float(1e6*np.sqrt(np.mean(np.sum(
                    (true[use]-pred[use])**2,axis=1)))) for use in masks])


def pair(seed):
    return [run(seed,oracle) for oracle in (False,True)]


def main():
    with ProcessPoolExecutor(max_workers=RUNS) as pool:
        values=list(pool.map(pair,range(SEED,SEED+RUNS)))
    cases = dict(zip(ARMS,zip(*values)))
    summary = {}
    for arm,rows in cases.items():
        coverage=np.array([r['coverage_pct'] for r in rows])
        summary[arm]=dict(mean_coverage_pct=coverage.mean(axis=0).tolist(),
                          coverage_min_max_pct=np.stack([coverage.min(axis=0),coverage.max(axis=0)]).T.tolist(),
                          seeds_over_90pct=(coverage>=90.).sum(axis=0).tolist(),
                          mean_pass_tb=np.mean([r['pass_tb'] for r in rows],axis=0).tolist(),
                          max_net_torque_rmse_uNm=np.max([r['net_torque_vector_rmse_uNm'] for r in rows],axis=0).tolist())
    path=PROJECT/'Python/SAD_Project/results_diagnostics/truth_torque_oracle_4_mc.json'
    path.write_text(json.dumps(dict(summary=summary,per_seed=cases),indent=2,allow_nan=False)+'\n')
    print(json.dumps(summary,indent=2))


if __name__ == '__main__':
    main()
