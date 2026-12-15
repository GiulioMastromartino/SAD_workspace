"""Select mounting maneuver axes at fixed 5 s window and 2.5 s decay."""
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np

from SAD_Project.diagnostics.compare_optical_throughput_bands import PROJECT
from SAD_Project.diagnostics.validate_inertia_torque_pointing import SEPARATED_OFFSETS, run_case
from SAD_Project.diagnostics.validate_long_attitude_windows import INTERCEPT, RUNS, summarize
from SAD_Project.diagnostics.validate_qraukf_attitude_window import feedback_errors

CASES = {
    'Reference': (1,-2,3),
    'Reverse first turn': (-1,-2,3),
    'Reverse second turn': (1,2,3),
    'Reverse third turn': (1,-2,-3),
    'Yaw first': (3,-2,1),
    'Pitch first': (-2,3,1),
}


def job(args):
    seed, offset, label = args
    errors = []
    row = run_case(offset, True, seed=seed, coast_offsets=SEPARATED_OFFSETS,
                   attitude_window_s=5., attitude_window_rate=True, attitude_weight_tau_s=2.5,
                   intercept=INTERCEPT, mount_axes=CASES[label], audit=True,
                   audit_history=lambda h,p: errors.extend(feedback_errors(h,p)))
    if row['status'] != [0,1]:
        raise RuntimeError(f'Tracking failed at seed offset {offset}, sequence {label}')
    return dict(row, feedback_errors=errors)


def batch(pool,seed,names):
    vals = list(pool.map(job,product([seed],range(RUNS),names)))
    arms = {k:vals[i::len(names)] for i,k in enumerate(names)}
    summary = {}
    for key,rows in arms.items():
        stats=summarize(rows,arms['Reference'])
        stats['accepted_mount_fits'] = np.sum([[m['accepted'] for m in r['mount_fits']]
                                               for r in rows],axis=0).tolist()
        stats['median_mount_residual_arcsec'] = np.median(
            [[m['residual_arcsec'] for m in r['mount_fits']] for r in rows],axis=0).tolist()
        summary[key]=stats
    return summary,arms


def main():
    with ProcessPoolExecutor(max_workers=8) as pool:
        training,_=batch(pool,998500,tuple(CASES))
        name=min(CASES,key=lambda k:max(training[k]['inplane_rms_arcsec']))
        validation,arms=batch(pool,998600,tuple(dict.fromkeys(('Reference',name))))
    out=PROJECT/'Python/SAD_Project/results_diagnostics/mount_axes_weighted_12_mc.json'
    out.write_text(json.dumps(dict(train_seed=998500,test_seed=998600,runs=RUNS,axes=CASES,
                                   selected=name,training=training,validation=validation,per_seed=arms),
                              indent=2,allow_nan=False)+'\n')
    print(json.dumps(dict(selected=name,validation=validation),indent=2))


if __name__ == '__main__':
    main()
