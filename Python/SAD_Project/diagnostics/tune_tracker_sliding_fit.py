"""Tune the causal 5 s tracker fit and validate on independent seeds."""
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np

from SAD_Project.diagnostics.compare_optical_throughput_bands import PROJECT
from SAD_Project.diagnostics.validate_inertia_torque_pointing import SEPARATED_OFFSETS, run_case
from SAD_Project.diagnostics.validate_long_attitude_windows import INTERCEPT, RUNS, summarize
from SAD_Project.diagnostics.validate_qraukf_attitude_window import feedback_errors

SEEDS = (999000,999030)
CASES = {
    'QRAUKF average': (None,False),
    'Original sliding fit': ((6.5,0.),False),
    '3.5 arcsec pair': ((3.5,0.),False),
    '12 arcsec pair': ((12.,0.),False),
    '6.5 arcsec pair + drift': ((6.5,.7),False),
    '12 arcsec pair + drift': ((12.,.7),False),
    '6.5 arcsec pair, adaptive mount': ((6.5,0.),True),
    '12 arcsec pair, adaptive mount': ((12.,0.),True),
}


def job(args):
    seed,i,key=args
    noise,adaptive=CASES[key]
    captured=[]
    row=run_case(i,True,seed=seed,coast_offsets=SEPARATED_OFFSETS,audit=True,
                 attitude_window_s=5.,attitude_window_rate=True,attitude_weight_tau_s=2.5,
                 tracker_fit=noise is not None,per_head_mount=noise is not None,
                 tracker_fit_noise=noise or (6.5,0.),intercept=INTERCEPT,
                 mount_fit_options=dict(adaptive_tracker=True,huber=2.5) if adaptive else None,
                 audit_history=lambda h,p:captured.append((h,p)))
    if row['status']!=[0,1]:
        raise RuntimeError(f'Tracking failed at {seed}+{i}, {key}')
    h,period=captured.pop()
    row['feedback_errors']=feedback_errors(h,period)
    actual=.5*(np.asarray(h['est_st_bias_drawn']).reshape(3)+
               np.asarray(h['est_st_bias2_drawn']).reshape(3))
    delta=[]
    applied=np.zeros(3)
    for f in row['mount_fits']:
        if f['accepted']:
            applied=np.asarray(f['applied_rad'])
        delta.append(actual-applied)
    row['exact_common_mount_offline']=feedback_errors(h,period,mount_delta=delta)
    return row


def batch(pool,seed,keys):
    values=list(pool.map(job,product([seed],range(RUNS),keys)))
    arms={k:values[i::len(keys)] for i,k in enumerate(keys)}
    stats={}
    for k,rows in arms.items():
        out=summarize(rows,arms['QRAUKF average'])
        out['exact_common_mount_offline_rms_arcsec']=np.mean(
            [[f['inplane_rms_arcsec'] for f in r['exact_common_mount_offline']]
             for r in rows],axis=0).tolist()
        stats[k]=out
    return arms,stats


def plot(stats):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig,axes=plt.subplots(1,2,figsize=(9.4,3.8),layout='constrained')
    x=np.arange(len(stats))
    for ax,key,unit in zip(axes,('inplane_rms_arcsec','coverage_pct'),
                           ('In-plane attitude RMS [arcsec]','Visible time within 50 m [%]')):
        for j,c in enumerate(('#005A9C','#624498')):
            b=ax.bar(x+(j-.5)*.33,[s[key][j] for s in stats.values()],.33,
                     color=c,label=f'Pass {j+1}')
            ax.bar_label(b,fmt='%.2f',fontsize=8,padding=3)
        ax.set(xticks=x,xticklabels=['QRAUKF','Original fit','Tuned fit'][:len(stats)],ylabel=unit)
        ax.set_ylim(0,ax.get_ylim()[1]*1.16)
        ax.grid(axis='y',alpha=.2)
    axes[0].axhline(2,color='.25',ls=':',label='Target')
    axes[0].legend(fontsize=8)
    fig.savefig(PROJECT/'Report/Figures/fig_tuned_tracker_sliding_fit_12_mc.png',dpi=180)


def main():
    with ProcessPoolExecutor(max_workers=8) as pool:
        _,trial=batch(pool,SEEDS[0],tuple(CASES))
        selected=min(tuple(CASES)[1:],key=lambda k:max(trial[k]['inplane_rms_arcsec']))
        print('Selected',selected,flush=True)
        rows,test=batch(pool,SEEDS[1],tuple(dict.fromkeys(('QRAUKF average','Original sliding fit',selected))))
    p=PROJECT/'Python/SAD_Project/results_diagnostics/tuned_tracker_sliding_fit_12_mc.json'
    p.write_text(json.dumps(dict(training_seed=SEEDS[0],validation_seed=SEEDS[1],runs=RUNS,
                                 selected=selected,trial=trial,validation=test,per_seed=rows),
                            indent=2,allow_nan=False)+'\n')
    plot(test)
    print(json.dumps(test,indent=2))


if __name__=='__main__':
    main()
