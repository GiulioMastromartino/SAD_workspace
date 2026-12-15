"""Diagnose and tune the controller with the 5 s QRAUKF output window."""
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np

from SAD_Project.diagnostics.compare_optical_throughput_bands import PROJECT
from SAD_Project.diagnostics.validate_disturbance_rejection_mc import interval
from SAD_Project.diagnostics.validate_inertia_torque_pointing import SEPARATED_OFFSETS, run_case
from SAD_Project.diagnostics.validate_qraukf_attitude_window import SEED, RUNS, feedback_errors

ARMS = {
    'Raw QRAUKF': (0.,False,1.,1.),
    '5 s, original feedback rate': (5.,False,1.,1.),
    '5 s, consistent rate': (5.,True,1.,1.),
    '5 s, consistent rate, softer damping': (5.,True,1.,.6),
    '5 s, consistent rate, stiffer position': (5.,True,1.5,1.),
    '5 s, consistent rate, softer position': (5.,True,.6,1.),
}


def run(args):
    offset, arm = args
    window,rate,k,p = ARMS[arm]
    errors = []
    def audit(h, period):
        errors.extend(feedback_errors(h,period))
    row = run_case(offset,True,coast_offsets=SEPARATED_OFFSETS,seed=SEED,audit=True,
                   attitude_window_s=window,attitude_window_rate=rate,
                   track_gain_scale=(k,p),audit_history=audit)
    if row['status'] != [0,1]:
        raise RuntimeError(f'Tracking failed at seed offset {offset}, arm {arm}')
    return dict(seed_base=SEED,seed_offset=offset,feedback_errors=errors,**row)


def main():
    with ProcessPoolExecutor(max_workers=8) as pool:
        values=list(pool.map(run,product(range(RUNS),ARMS)))
    rows={arm:values[i::len(ARMS)] for i,arm in enumerate(ARMS)}
    summary={}
    base=np.array([r['ground_50m_coverage_pct'] for r in rows['Raw QRAUKF']])
    for arm,records in rows.items():
        coverage=np.array([r['ground_50m_coverage_pct'] for r in records])
        stats={k:np.mean([[f[k] for f in r['feedback_errors']] for r in records],axis=0).tolist()
               for k in ('inplane_rms_arcsec','inplane_jitter_arcsec','pointing_inplane_rms_arcsec')}
        for k in ('inplane_mean_arcsec','pointing_inplane_mean_arcsec'):
            stats[k.replace('mean','abs_mean')]=np.mean(
                np.abs([[f[k] for f in r['feedback_errors']] for r in records]),axis=0).tolist()
        summary[arm]=dict(stats,coverage_pct=coverage.mean(axis=0).tolist(),
                          coverage_delta=[interval(d) for d in (coverage-base).T],
                          pass_tb=np.mean([r['pass_tb'] for r in records],axis=0).tolist())
    out=PROJECT/'Python/SAD_Project/results_diagnostics/smoothed_feedback_control_12_mc.json'
    out.write_text(json.dumps(dict(seed_base=SEED,runs=RUNS,summary=summary,per_arm=rows),
                               indent=2,allow_nan=False)+'\n')
    print(json.dumps(summary,indent=2))


if __name__ == '__main__':
    main()
