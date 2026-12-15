"""Audit the remaining 5 s attitude error and test estimator hypotheses."""
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np

from SAD_Project.diagnostics.compare_optical_throughput_bands import PROJECT
from SAD_Project.diagnostics.validate_inertia_torque_pointing import SEPARATED_OFFSETS, run_case
from SAD_Project.diagnostics.validate_long_attitude_windows import INTERCEPT, SEED, RUNS, summarize
from SAD_Project.diagnostics.validate_qraukf_attitude_window import feedback_errors

CASES = {
    'Reference': {},
    'Gyro process noise ×0.03': dict(process_noise_scale=.03),
    'Gyro process noise ×0.2': dict(process_noise_scale=.2),
    'Gyro process noise ×3': dict(process_noise_scale=3.),
    'Mount fit trusts gyro more': dict(mount_fit_options=dict(gyro_arw=.5)),
    'Mount fit trusts gyro less': dict(mount_fit_options=dict(gyro_arw=3.)),
}


def job(args):
    seed, i, name = args
    captured = []
    row = run_case(i, True, coast_offsets=SEPARATED_OFFSETS, seed=seed, audit=True,
                   attitude_window_s=5., attitude_window_rate=True, intercept=INTERCEPT,
                   audit_history=lambda h, p: captured.append((h,p)), **CASES[name])
    if row['status'] != [0,1]:
        raise RuntimeError(f'Tracking failed on {seed}+{i}')
    h,period = captured.pop()
    row['feedback_errors'] = feedback_errors(h,period)
    mount = np.array([h['est_st_bias_drawn'],h['est_st_bias2_drawn']]).reshape(2,3).mean(axis=0)
    applied = np.zeros(3)
    correction = []
    for fit in row['mount_fits']:
        if fit['accepted']:
            applied = np.asarray(fit['applied_rad'])
        correction.append(mount-applied)
    row['ideal_mount'] = feedback_errors(h,period,mount_delta=correction)
    return row


def batch(pool, seed, labels):
    flat = list(pool.map(job,product([seed],range(RUNS),labels)))
    rows = {name:flat[i::len(labels)] for i,name in enumerate(labels)}
    out = {}
    for name,arm in rows.items():
        stats = summarize(arm,rows['Reference'])
        stats['ideal_mount_rms_arcsec'] = np.mean(
            [[a['inplane_rms_arcsec'] for a in v['ideal_mount']] for v in arm],axis=0).tolist()
        stats['median_mount_residual_arcsec'] = np.median(
            [[a['residual_arcsec'] for a in v['mount_fits']] for v in arm],axis=0).tolist()
        out[name] = stats
    return rows,out


def main():
    with ProcessPoolExecutor(max_workers=8) as pool:
        _,trial = batch(pool, SEED, tuple(CASES))
        selected = min(CASES,key=lambda key: max(trial[key]['inplane_rms_arcsec']))
        print('Sweep',json.dumps(trial),'selected',selected,flush=True)
        labels = tuple(dict.fromkeys(('Reference',selected,'Gyro process noise ×3')))
        rows,test = batch(pool,998200,labels)
    path=PROJECT/'Python/SAD_Project/results_diagnostics/attitude_bias_jitter_12_mc.json'
    path.write_text(json.dumps(dict(trial_seed=SEED,validation_seed=998200,runs=RUNS,
                                    selected=selected,trial=trial,validation=test,per_seed=rows),
                               indent=2,allow_nan=False)+'\n')
    print(json.dumps(test,indent=2))


if __name__ == '__main__':
    main()
