"""Mount-fit A/B and truth-only transport decomposition with the 5 s window."""
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np
from scipy.spatial.transform import Rotation

from SAD_Project.diagnostics.compare_optical_throughput_bands import PROJECT
from SAD_Project.diagnostics.validate_inertia_torque_pointing import SEPARATED_OFFSETS, run_case
from SAD_Project.diagnostics.validate_long_attitude_windows import INTERCEPT, RUNS, summarize
from SAD_Project.diagnostics.validate_qraukf_attitude_window import feedback_errors

SEEDS = (998200, 998300)
CASES = {'Reference': None, 'Huber 1.5': 1.5, 'Huber 2.5': 2.5}


def aligned_mean(quats, counts):
    signs = np.where(quats[:,3] < 0., -1., 1.)
    accum = np.vstack((np.zeros(4), np.cumsum(quats*signs[:,None], axis=0)))
    end = np.arange(1,len(quats)+1)
    result = accum[end] - accum[end-counts]
    good = np.linalg.norm(result,axis=1) > 1e-10
    result[~good] = [0.,0.,0.,1.]
    return Rotation.from_quat(result), good


def transport_audit(h, period, mount_delta):
    truth = Rotation.from_quat(np.asarray(h['hist_q']).reshape(-1,4)[:-1])
    raw = Rotation.from_quat(h['hist_window_raw_q'].reshape(-1,4)[1:])
    count = h['hist_window_samples'][1:].astype(int)
    count = np.minimum(count,np.arange(1,len(count)+1))
    inertial_mean, good = aligned_mean((raw*truth.inv()).as_quat(),count)
    exact = (inertial_mean*truth).as_quat()
    original = h['hist_feedback_q'].reshape(-1,4)
    output = dict(h)
    result = {}
    for name,q,bias in (
        ('flight_gyro_exact_mount', original[1:], mount_delta),
        ('exact_transport',exact,None), ('exact_transport_exact_mount',exact,mount_delta)):
        output['hist_feedback_q'] = np.vstack((original[:1],np.where(good[:,None],q,original[1:])))
        result[name] = feedback_errors(output,period,mount_delta=bias)
    mounts = np.array([h['est_st_bias_drawn'],h['est_st_bias2_drawn']]).reshape(2,3)
    heads = np.array([h['hist_q1'],h['hist_q2']]).reshape(2,-1,4)[:,1:]
    sums = np.zeros((len(count),4))
    for k in range(2):
        valid = np.isfinite(heads[k]).all(axis=1)
        q = Rotation.from_quat(heads[k,valid])*Rotation.from_rotvec(mounts[k])
        error = (q*truth[valid].inv()).as_quat()
        sums[valid] += error*np.where(error[:,3]<0.,-1.,1.)[:,None]
    mean, has_frames = aligned_mean(sums,count)
    output['hist_feedback_q'] = np.vstack((original[:1],(mean*truth).as_quat()))
    visible = np.asarray(h['hist_point_vis'],dtype=bool).copy()
    visible[1:] &= has_frames
    output['hist_point_vis'] = visible
    result['tracker_only_exact_mount_and_transport'] = feedback_errors(output,period)
    return result


def job(args):
    seed,i,label,offline = args
    captured=[]
    row=run_case(i,True,seed=seed,coast_offsets=SEPARATED_OFFSETS,audit=True,
                 attitude_window_s=5.,attitude_window_rate=True,intercept=INTERCEPT,
                 mount_fit_options=dict(huber=CASES[label]),
                 audit_history=lambda h,p:captured.append((h,p)))
    if row['status'] != [0,1]:
        raise RuntimeError(f'Tracking failed for {seed}+{i}')
    h,period=captured.pop()
    row['feedback_errors']=feedback_errors(h,period)
    if offline:
        truth = .5*(np.asarray(h['est_st_bias_drawn']).reshape(3)+
                    np.asarray(h['est_st_bias2_drawn']).reshape(3))
        active=np.zeros(3)
        delta=[]
        for f in row['mount_fits']:
            if f['accepted']:
                active=np.asarray(f['applied_rad'])
            delta.append(truth-active)
        row['offline']=transport_audit(h,period,delta)
    return row


def batch(pool,seed,labels,offline):
    values=list(pool.map(job,product([seed],range(RUNS),labels,[offline])))
    arms={k:values[i::len(labels)] for i,k in enumerate(labels)}
    out={}
    for k,rows in arms.items():
        stats=summarize(rows,arms['Reference'])
        stats['median_mount_residual_arcsec']=np.median(
            [[a['residual_arcsec'] for a in r['mount_fits']] for r in rows],axis=0).tolist()
        stats['mount_fits_accepted']=np.sum(
            [[a['accepted'] for a in r['mount_fits']] for r in rows],axis=0).tolist()
        if offline:
            stats['offline_inplane_rms_arcsec']={
                n:np.mean([[a['inplane_rms_arcsec'] for a in r['offline'][n]]
                           for r in rows],axis=0).tolist() for n in rows[0]['offline']}
        out[k]=stats
    return arms,out


def main():
    with ProcessPoolExecutor(max_workers=8) as pool:
        _,trial=batch(pool,SEEDS[0],tuple(CASES),False)
        chosen=min(('Huber 1.5','Huber 2.5'),key=lambda k:
                   max(trial[k]['median_mount_residual_arcsec']))
        rows,validation=batch(pool,SEEDS[1],('Reference',chosen),True)
    p=PROJECT/'Python/SAD_Project/results_diagnostics/robust_mount_transport_12_mc.json'
    p.write_text(json.dumps(dict(training_seed=SEEDS[0],validation_seed=SEEDS[1],runs=RUNS,
                                 chosen=chosen,training=trial,validation=validation,
                                 per_seed=rows),indent=2,allow_nan=False)+'\n')
    print(json.dumps(validation,indent=2))


if __name__=='__main__':
    main()
