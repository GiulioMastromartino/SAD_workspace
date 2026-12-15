"""Measure gyro transport error versus age and test a recency-weighted window."""
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np
from scipy.spatial.transform import Rotation

from SAD_Project.diagnostics.compare_optical_throughput_bands import PROJECT
from SAD_Project.diagnostics.validate_inertia_torque_pointing import SEPARATED_OFFSETS, run_case
from SAD_Project.diagnostics.validate_long_attitude_windows import INTERCEPT, RUNS, summarize
from SAD_Project.diagnostics.validate_qraukf_attitude_window import AS, feedback_errors

SEED = 998500
TAUS = (0.,1.5,2.5)
AGES = (1.,2.,5.)
DT = .2


def transport_by_age(h,period):
    time = np.asarray(h['hist_t'])[:-1]
    truth = Rotation.from_quat(np.asarray(h['hist_q']).reshape(-1,4)[:-1])
    transport = Rotation.from_quat(h['hist_window_gyro_q'].reshape(-1,4)[1:])
    count = h['hist_window_samples'][1:]
    valid = np.asarray(h['hist_point_vis'],dtype=bool)[1:]
    gyro = np.asarray(h['hist_omega_imu']).reshape(-1,3)[1:]
    rate = np.asarray(h['hist_w']).reshape(-1,3)[:-1]
    gyro_error = gyro-rate
    result=[]
    for mask in (valid & (time<period),valid & (time>=period) & (time<2*period)):
        # Truth-only error floor: remove the pass-average gyro offset, then
        # integrate the observed residual. Never feed this back into control.
        residual = gyro_error-gyro_error[mask].mean(axis=0)
        prefix = np.vstack((np.zeros(3), np.cumsum(DT*residual,axis=0)))
        ages = []
        for age in AGES:
            n = round(age/DT)
            end = np.flatnonzero(mask & (count>n))
            start = end-n
            continuous = np.isclose(time[end]-time[start],age,atol=1.e-7)
            end,start=end[continuous],start[continuous]
            plant_delta=truth[start].inv()*truth[end]
            gyro_delta=transport[start].inv()*transport[end]
            e=(plant_delta.inv()*gyro_delta).as_rotvec()*AS
            noise=AS*(prefix[end]-prefix[start])
            ages.append(dict(age_s=age,samples=len(e),
                             transport_rms=float(np.sqrt(np.mean(np.sum(e*e,axis=1)))),
                             transport_offset=float(np.linalg.norm(e.mean(axis=0))),
                             bias_removed_gyro_rms=float(np.sqrt(np.mean(np.sum(noise*noise,axis=1))))))
        result.append(ages)
    return result


def job(args):
    offset,tau=args
    measured,transport=[],[]

    def audit(h,period):
        measured.extend(feedback_errors(h,period))
        if tau==0.:
            transport.extend(transport_by_age(h,period))

    row=run_case(offset,True,seed=SEED,coast_offsets=SEPARATED_OFFSETS,intercept=INTERCEPT,
                 attitude_window_s=5.,attitude_window_rate=True,attitude_weight_tau_s=tau,
                 audit=True,audit_history=audit)
    if row['status'] != [0,1]:
        raise RuntimeError(f'Tracking failed for {SEED}+{offset}')
    return dict(row,feedback_errors=measured,transport_by_age=transport)


def plot(summary,ages):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig,ax=plt.subplots(1,2,figsize=(10,3.8),layout='constrained')
    for j,color in enumerate(('#005A9C','#624498')):
        ax[0].plot(AGES,[d['transport_rms'] for d in ages[j]],'-o',color=color,
                   label=f'Pass {j+1}, flight transport')
        ax[0].plot(AGES,[d['bias_removed_gyro_rms'] for d in ages[j]],'--',color=color,
                   label=f'Pass {j+1}, offset removed')
        ax[1].plot(range(len(TAUS)),[d['inplane_rms_arcsec'][j] for d in summary.values()],
                   '-o',color=color,label=f'Pass {j+1}')
    ax[0].set(xlabel='Transport age [s]',ylabel='Rotation RMS [arcsec]')
    ax[1].set(xticks=range(len(TAUS)),xticklabels=['Uniform','1.5 s decay','2.5 s decay'],
              ylabel='In-plane attitude RMS [arcsec]')
    ax[1].axhline(2,color='.3',ls=':',label='Target')
    for a in ax:
        a.grid(alpha=.22)
        a.legend(fontsize=8)
    fig.savefig(PROJECT/'Report/Figures/fig_age_weighted_transport_12_mc.png',dpi=180)
    plt.close(fig)


def main():
    with ProcessPoolExecutor(max_workers=8) as pool:
        v=list(pool.map(job,product(range(RUNS),TAUS)))
    cases={tau:v[i::len(TAUS)] for i,tau in enumerate(TAUS)}
    summary={tau:summarize(rows,cases[0.]) for tau,rows in cases.items()}
    ages=[]
    for j in range(2):
        ages.append([dict(age_s=age,**{
            k:float(np.mean([r['transport_by_age'][j][i][k] for r in cases[0.]]))
            for k in ('transport_rms','transport_offset','bias_removed_gyro_rms')})
            for i,age in enumerate(AGES)])
    p=PROJECT/'Python/SAD_Project/results_diagnostics/age_weighted_transport_12_mc.json'
    p.write_text(json.dumps(dict(seed=SEED,runs=RUNS,summary=summary,age_audit=ages,
                                 per_window=cases),indent=2,allow_nan=False)+'\n')
    plot(summary,ages)
    print(json.dumps(dict(summary=summary,age_audit=ages),indent=2))


if __name__=='__main__':
    main()
