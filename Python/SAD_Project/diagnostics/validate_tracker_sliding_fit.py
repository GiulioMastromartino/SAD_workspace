"""Compare causal tracker/gyro sliding fit and adaptive mounting on fresh seeds."""
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np

from SAD_Project.diagnostics.compare_optical_throughput_bands import PROJECT
from SAD_Project.diagnostics.validate_inertia_torque_pointing import SEPARATED_OFFSETS, run_case
from SAD_Project.diagnostics.validate_long_attitude_windows import INTERCEPT, RUNS, summarize
from SAD_Project.diagnostics.validate_qraukf_attitude_window import feedback_errors

SEED = 999000
ARMS = {
    'QRAUKF 5 s output average': {},
    'Sliding fit, common mount': dict(tracker_fit=True),
    'Sliding fit, per-head mount': dict(tracker_fit=True,per_head_mount=True),
    'Sliding fit, adaptive per-head mount': dict(
        tracker_fit=True,per_head_mount=True,
        mount_fit_options=dict(adaptive_tracker=True,huber=2.5)),
}


def job(args):
    offset,name=args
    errors=[]
    row=run_case(offset,True,seed=SEED,coast_offsets=SEPARATED_OFFSETS,
                 attitude_window_s=5.,attitude_window_rate=True,attitude_weight_tau_s=2.5,
                 intercept=INTERCEPT,audit=True,audit_history=lambda h,p: errors.extend(
                     feedback_errors(h,p)),**ARMS[name])
    if row['status'] != [0,1]:
        raise RuntimeError(f'Tracking failed at offset {offset}, {name}')
    return dict(row,feedback_errors=errors,seed_offset=offset)


def plot(summary):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig,axes=plt.subplots(1,2,figsize=(10,3.8),layout='constrained')
    x=np.arange(len(summary))
    for ax,key,axis in zip(axes,('inplane_rms_arcsec','coverage_pct'),
                           ('In-plane attitude RMS [arcsec]','Visible time within 50 m [%]')):
        for j,c in enumerate(('#005A9C','#624498')):
            bars=ax.bar(x+(j-.5)*.34,[v[key][j] for v in summary.values()],.34,
                        color=c,label=f'Pass {j+1}')
            ax.bar_label(bars,fmt='%.2f',padding=2,fontsize=7)
        ax.set(xticks=x,xticklabels=['QRAUKF\naverage','Sliding fit\ncommon','Sliding fit\nper head',
                                     'Sliding fit\nadaptive'],ylabel=axis)
        ax.set_ylim(0,ax.get_ylim()[1]*1.14)
        ax.grid(axis='y',alpha=.2)
    axes[0].axhline(2,color='.25',ls=':',label='2 arcsec target')
    axes[0].legend(fontsize=8)
    fig.savefig(PROJECT/'Report/Figures/fig_tracker_sliding_fit_12_mc.png',dpi=180)


def main():
    with ProcessPoolExecutor(max_workers=8) as pool:
        data=list(pool.map(job,product(range(RUNS),ARMS)))
    cases={name:data[i::len(ARMS)] for i,name in enumerate(ARMS)}
    summary={}
    for name,rows in cases.items():
        stats=summarize(rows,cases[next(iter(ARMS))])
        stats['mount_fits_accepted']=np.sum([[f['accepted'] for f in r['mount_fits']]
                                             for r in rows],axis=0).tolist()
        stats['median_mount_residual_arcsec']=np.median(
            [[f['residual_arcsec'] for f in r['mount_fits']] for r in rows],axis=0).tolist()
        summary[name]=stats
    path=PROJECT/'Python/SAD_Project/results_diagnostics/tracker_sliding_fit_12_mc.json'
    path.write_text(json.dumps(dict(seed_base=SEED,runs=RUNS,summary=summary,per_seed=cases),
                               indent=2,allow_nan=False)+'\n')
    plot(summary)
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    main()
