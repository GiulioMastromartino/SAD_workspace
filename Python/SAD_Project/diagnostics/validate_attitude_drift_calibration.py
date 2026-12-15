"""Test drift-aware output smoothing and additional independent mount maneuvers."""
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np

from SAD_Project.diagnostics.compare_optical_throughput_bands import PROJECT
from SAD_Project.diagnostics.joint_ground_calibration import BLOCKS
from SAD_Project.diagnostics.validate_inertia_torque_pointing import SEPARATED_OFFSETS, run_case
from SAD_Project.diagnostics.validate_long_attitude_windows import INTERCEPT, SEED, RUNS, summarize
from SAD_Project.diagnostics.validate_qraukf_attitude_window import feedback_errors

EXTRA = (BLOCKS[0], (1290.,1860.), (4300.,4870.), BLOCKS[1])
CASES = {
    '5 s reference': (5.,False,BLOCKS),
    '8 s drift fit': (8.,True,BLOCKS),
    '12 s drift fit': (12.,True,BLOCKS),
    '20 s drift fit': (20.,True,BLOCKS),
    '5 s, extra mount maneuvers': (5.,False,EXTRA),
    '12 s drift fit, extra mount maneuvers': (12.,True,EXTRA),
}


def job(args):
    offset, label = args
    window,linear,blocks = CASES[label]
    errors=[]
    def audit(h, period):
        errors.extend(feedback_errors(h, period))
    row = run_case(offset, True, coast_offsets=SEPARATED_OFFSETS, seed=SEED, audit=True,
                   attitude_window_s=window, attitude_window_rate=True, attitude_window_linear=linear,
                   mount_blocks=blocks, intercept=INTERCEPT, audit_history=audit)
    if row['status'] != [0,1]:
        raise RuntimeError(f'Tracking failed at seed offset {offset}, arm {label}')
    return dict(seed_base=SEED,seed_offset=offset,feedback_errors=errors,**row)


def main():
    with ProcessPoolExecutor(max_workers=8) as pool:
        values=list(pool.map(job,product(range(RUNS),CASES)))
    arms = {k:values[i::len(CASES)] for i,k in enumerate(CASES)}
    summary = {}
    for key,rows in arms.items():
        stats = summarize(rows,arms['5 s reference'])
        order = (1,3) if CASES[key][2] == EXTRA else (0,1)
        stats['median_mount_residual_arcsec'] = np.median(
            [[r['mount_fits'][i]['residual_arcsec'] for i in order] for r in rows],axis=0).tolist()
        stats['accepted_mount_fits'] = np.sum([[r['mount_fits'][i]['accepted'] for i in order]
                                               for r in rows],axis=0).tolist()
        summary[key]=stats
    path = PROJECT/'Python/SAD_Project/results_diagnostics/attitude_drift_calibration_12_mc.json'
    path.write_text(json.dumps(dict(seed_base=SEED,runs=RUNS,summary=summary,per_arm=arms),
                               indent=2,allow_nan=False)+'\n')
    print(json.dumps(summary,indent=2))


if __name__ == '__main__':
    main()
