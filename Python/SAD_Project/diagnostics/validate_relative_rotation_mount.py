"""Fit tracker mounting from relative rotations and compare on fresh seeds."""
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from SAD_Project.diagnostics.compare_optical_throughput_bands import PROJECT
from SAD_Project.diagnostics.joint_ground_calibration import (
    ARCSEC, BLOCKS, GYRO_ARW, MOUNT_SIGMA, integrate_gyro, split_blocks,
)
from SAD_Project.diagnostics.validate_inertia_torque_pointing import SEPARATED_OFFSETS, run_case
from SAD_Project.diagnostics.validate_long_attitude_windows import INTERCEPT, RUNS, summarize
from SAD_Project.diagnostics.validate_qraukf_attitude_window import feedback_errors

SEED = 998900
LABELS = ('Joint attitude knots','Relative rotations')


def make_pairs(time, gyro, heads):
    integration = integrate_gyro(.5*(gyro[1:]+gyro[:-1])*np.diff(time)[:,None])
    nodes = np.unique(np.searchsorted(time,np.arange(time[0]+2,time[-1]-2,5.)))
    local = []
    for head in heads:
        values = []
        for i in nodes:
            frames=np.flatnonzero((abs(time-time[i])<=2.) & np.isfinite(head).all(axis=1))
            values.append((Rotation.from_quat(head[frames])*
                           (integration[frames].inv()*integration[i])).mean().as_quat()
                          if len(frames)>=4 else np.full(4,np.nan))
        local.append(np.array(values))
    groups=[]
    for head,values in enumerate(local):
        for stride in (3,7):
            valid=np.isfinite(values).all(axis=1)
            i=np.flatnonzero(valid[:-stride]&valid[stride:])
            j=i+stride
            a,b=nodes[i],nodes[j]
            move=integration[a].inv()*integration[b]
            keep=move.magnitude()>np.deg2rad(4.)
            a,b,i,j=a[keep],b[keep],i[keep],j[keep]
            if len(a):
                y=Rotation.from_quat(values[i]).inv()*Rotation.from_quat(values[j])
                # Shared endpoints and overlapping gyro increments limit
                # independent information. Inflate the pair uncertainties.
                sigma=np.sqrt(2*5.**2+GYRO_ARW**2*(time[b]-time[a]))*np.sqrt(2*stride)
                groups.append((head,a,b,y,sigma))
    return groups


def relative_fit(record, windows=BLOCKS, *, diagnostics=None):
    raw=split_blocks(record,windows)
    if any(len(time)<30 or np.any(np.diff(time)<=0) for time,_,_ in raw):
        return None,None,None
    blocks=[(time,gyro,make_pairs(time,gyro,heads)) for time,gyro,heads in raw]
    if any(not groups for _,_,groups in blocks):
        return None,None,None

    def residual(x):
        mounts=Rotation.from_rotvec(x[:6].reshape(2,3)*ARCSEC)
        errors=[x[:6]/MOUNT_SIGMA]
        for i,(time,gyro,groups) in enumerate(blocks):
            rate=gyro-x[6+3*i:9+3*i]*ARCSEC
            path=integrate_gyro(.5*(rate[1:]+rate[:-1])*np.diff(time)[:,None])
            for head,a,b,y,sigma in groups:
                # q_tracker = q_body * inverse(mount), hence
                # Delta_tracker = mount * Delta_body * inverse(mount).
                predicted=mounts[head]*(path[a].inv()*path[b])*mounts[head].inv()
                errors.append(((predicted.inv()*y).as_rotvec()/ARCSEC/sigma[:,None]).ravel())
        return np.concatenate(errors)

    fit=least_squares(residual,np.zeros(6+3*len(blocks)),loss='soft_l1',max_nfev=30,
                      diff_step=1.e-3)
    gyro=fit.x[6:].reshape(-1,3)*ARCSEC
    common=fit.x[:6].reshape(2,3).mean(axis=0)
    selector=np.zeros((len(fit.x),3))
    selector[:3]=selector[3:6]=.5*np.eye(3)
    try:
        sigma=float(np.sqrt(np.trace(selector.T @ np.linalg.solve(fit.jac.T@fit.jac,selector))/3))
    except np.linalg.LinAlgError:
        return None,None,gyro
    magnitude=float(np.linalg.norm(common))
    if diagnostics is not None:
        diagnostics.update(raw_mount_magnitude_arcsec=magnitude,
                           pair_count=sum(len(g[1]) for _,_,groups in blocks for g in groups))
    if not fit.success or sigma>=MOUNT_SIGMA/np.sqrt(2.) or magnitude>30.:
        return None,sigma,gyro
    return common*ARCSEC,sigma,gyro


def job(args):
    offset,label=args
    errors=[]
    options={} if label==LABELS[0] else dict(mount_fitter=relative_fit)
    row=run_case(offset,True,seed=SEED,coast_offsets=SEPARATED_OFFSETS,
                 attitude_window_s=5.,attitude_window_rate=True,attitude_weight_tau_s=2.5,
                 intercept=INTERCEPT,audit=True,**options,
                 audit_history=lambda h,p:errors.extend(feedback_errors(h,p)))
    if row['status'] != [0,1]:
        raise RuntimeError(f'Mission failed on seed offset {offset}')
    return dict(row,feedback_errors=errors,seed_offset=offset)


def main():
    with ProcessPoolExecutor(max_workers=8) as pool:
        vals=list(pool.map(job,product(range(RUNS),LABELS)))
    cases={k:vals[i::len(LABELS)] for i,k in enumerate(LABELS)}
    summary={}
    for k,rows in cases.items():
        stats=summarize(rows,cases[LABELS[0]])
        stats['accepted_mount_fits']=np.sum([[f['accepted'] for f in r['mount_fits']]
                                             for r in rows],axis=0).tolist()
        stats['median_mount_residual_arcsec']=np.median(
            [[f['residual_arcsec'] for f in r['mount_fits']] for r in rows],axis=0).tolist()
        summary[k]=stats
    p=PROJECT/'Python/SAD_Project/results_diagnostics/relative_rotation_mount_12_mc.json'
    p.write_text(json.dumps(dict(seed_base=SEED,runs=RUNS,summary=summary,per_seed=cases),
                            indent=2,allow_nan=False)+'\n')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    main()
