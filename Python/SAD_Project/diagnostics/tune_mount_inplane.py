"""Tune mounting correction weights against line-of-sight in-plane error."""
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np
from scipy.optimize import minimize

from SAD_Project.diagnostics.compare_optical_throughput_bands import PROJECT
from SAD_Project.diagnostics.validate_inertia_torque_pointing import SEPARATED_OFFSETS, run_case
from SAD_Project.diagnostics.validate_long_attitude_windows import INTERCEPT, RUNS, summarize
from SAD_Project.diagnostics.validate_qraukf_attitude_window import feedback_errors

TRAIN_SEED, TEST_SEED, TRAIN_N = 998700, 998800, 24


def record(seed, offset, scales=None):
    captured = []
    row = run_case(offset, True, seed=seed, coast_offsets=SEPARATED_OFFSETS,
                   attitude_window_s=5., attitude_window_rate=True, attitude_weight_tau_s=2.5,
                   intercept=INTERCEPT, audit=True, mount_scale=scales,
                   audit_history=lambda h,p:captured.append((h,p)))
    if row['status'] != [0,1]:
        raise RuntimeError(f'Tracking failed on {seed}+{offset}')
    return row, *captured.pop()


def train(offset):
    row,h,period=record(TRAIN_SEED,offset)
    applied=[]
    active=np.zeros(3)
    for fit in row['mount_fits']:
        if fit['accepted']:
            active=np.asarray(fit['applied_rad'])
        applied.append(active)
    applied=np.array(applied)

    def cost(step):
        return np.array([x['inplane_rms_arcsec']**2
                         for x in feedback_errors(h,period,applied*step)])

    # For these arcsecond corrections, the in-plane projection is linear
    # to first order. Recover the per-pass squared-RMS quadratic on the
    # same visible trajectory; test the selected weights in closed loop.
    origin=cost(np.zeros(3))
    q=np.zeros((2,3,3))
    slope=np.zeros((2,3))
    basis=np.eye(3)
    for i,e in enumerate(basis):
        plus,minus=cost(e),cost(-e)
        slope[:,i]=.5*(plus-minus)
        q[:,i,i]=.5*(plus+minus)-origin
        for j in range(i):
            cross=.5*(cost(e+basis[j])-cost(e)-cost(basis[j])+origin)
            q[:,i,j]=q[:,j,i]=cross
    return origin,slope,q


def select(quadratics):
    origin,slope,q=(np.stack(x) for x in zip(*quadratics))
    weights=[]
    for j in range(2):
        def objective(step):
            power=origin[:,j]+slope[:,j]@step+np.einsum('i,nij,j->n',step,q[:,j],step)
            return np.sqrt(np.maximum(power,1.e-9)).mean()
        fit=minimize(objective,np.zeros(3),bounds=[(-1.,.5)]*3,method='L-BFGS-B')
        if not fit.success:
            raise RuntimeError(f'Mounting weight optimization failed: {fit.message}')
        weights.append((1.+fit.x).tolist())
    return weights


def validate(args):
    offset,scales=args
    row,h,period=record(TEST_SEED,offset,scales)
    return dict(row,feedback_errors=feedback_errors(h,period),seed_offset=offset)


def plot(result):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(8.6,3.6),layout='constrained')
    x=np.arange(2)
    for j,(label,color) in enumerate((('Reference','#005A9C'),('In-plane tuned','#624498'))):
        for a,key in zip(axes,('inplane_rms_arcsec','coverage_pct')):
            a.bar(x+(j-.5)*.35,result[label][key],.35,color=color,label=label)
    for a in axes:
        a.set(xticks=x,xticklabels=['Pass 1','Pass 2'])
        a.legend()
        a.grid(axis='y',alpha=.2)
    axes[0].axhline(2,color='.25',ls=':')
    axes[0].set_ylabel('In-plane attitude RMS [arcsec]')
    axes[1].set_ylabel('Visible time within 50 m [%]')
    fig.savefig(PROJECT/'Report/Figures/fig_mount_inplane_tuning_12_mc.png',dpi=180)


def main():
    with ProcessPoolExecutor(max_workers=8) as pool:
        weights=select(list(pool.map(train,range(TRAIN_N))))
        print('Selected mounting scales',weights,flush=True)
        values=list(pool.map(validate,product(range(RUNS),(None,weights))))
    cases=dict(zip(('Reference','In-plane tuned'),(values[::2],values[1::2])))
    summary={name:summarize(rows,cases['Reference']) for name,rows in cases.items()}
    path=PROJECT/'Python/SAD_Project/results_diagnostics/mount_inplane_tuning_12_mc.json'
    path.write_text(json.dumps(dict(train_seed=TRAIN_SEED,train_n=TRAIN_N,validation_seed=TEST_SEED,
                                    runs=RUNS,mount_scale_xyz=weights,summary=summary,per_seed=cases),
                               indent=2,allow_nan=False)+'\n')
    plot(summary)
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    main()
