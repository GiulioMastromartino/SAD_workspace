"""Small matched test of model-aided gyro transport and mounting-fit cadence."""
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np

from SAD_Project.diagnostics.compare_optical_throughput_bands import PROJECT
from SAD_Project.diagnostics.validate_inertia_torque_pointing import SEPARATED_OFFSETS, run_case
from SAD_Project.diagnostics.validate_long_attitude_windows import INTERCEPT, RUNS, summarize
from SAD_Project.diagnostics.validate_qraukf_attitude_window import feedback_errors

SEEDS = (998300,998400)
BASE = (0.,5.)
CASES = (BASE,(0.,2.),(0.,10.),(.05,5.),(.15,5.),(.3,5.),(.05,10.),(.15,10.),(.3,10.))


def job(args):
    seed,offset,(tau,node) = args
    errors = []

    def audit(h,period):
        errors.extend(feedback_errors(h,period))

    row = run_case(offset,True,seed=seed,coast_offsets=SEPARATED_OFFSETS,
                   attitude_window_s=5.,attitude_window_rate=True,intercept=INTERCEPT,
                   transport_tau_s=tau,mount_fit_options=dict(node_s=node),audit=True,
                   audit_history=audit)
    if row['status'] != [0,1]:
        raise RuntimeError(f'Tracking failed for {seed}+{offset}')
    row['feedback_errors']=errors
    return row


def batch(pool,seed,cases):
    v=list(pool.map(job,product([seed],range(RUNS),cases)))
    arms={f'{tau:g}/{node:g}':v[i::len(cases)] for i,(tau,node) in enumerate(cases)}
    out={}
    for key,rows in arms.items():
        stats=summarize(rows,arms['0/5'])
        stats['median_mount_residual_arcsec']=np.median(
            [[a['residual_arcsec'] for a in r['mount_fits']] for r in rows],axis=0).tolist()
        stats['accepted_mount_fits']=np.sum(
            [[a['accepted'] for a in r['mount_fits']] for r in rows],axis=0).tolist()
        stats['seeds_under_2_arcsec_both']=int(sum(all(
            f['inplane_rms_arcsec']<2. for f in r['feedback_errors']) for r in rows))
        out[key]=stats
    return arms,out


def main():
    with ProcessPoolExecutor(max_workers=8) as pool:
        _,trial=batch(pool,SEEDS[0],CASES)
        selected=min(CASES,key=lambda c: max(trial[f'{c[0]:g}/{c[1]:g}']['inplane_rms_arcsec']))
        rows,test=batch(pool,SEEDS[1],tuple(dict.fromkeys((BASE,selected))))
    p=PROJECT/'Python/SAD_Project/results_diagnostics/improved_attitude_transport_12_mc.json'
    p.write_text(json.dumps(dict(training_seed=SEEDS[0],validation_seed=SEEDS[1],runs=RUNS,
                                 keys='transport time constant / mounting attitude knot spacing [s]',
                                 selected=selected,trial=trial,validation=test,per_seed=rows),
                            indent=2,allow_nan=False)+'\n')
    print(json.dumps(test,indent=2))


if __name__ == '__main__':
    main()
