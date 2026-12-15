"""Validate disturbance rejection with aligned attitude and rate on matched seeds."""
import csv
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from time import perf_counter

import numpy as np

from SAD_Project.diagnostics.compare_optical_throughput_bands import (
    PROJECT, SEED, QUANTILES, build, period_of, plot_bands, waveform,
)
from SAD_Project.diagnostics.joint_ground_calibration import BLOCKS, fit_joint
from SAD_Project.diagnostics.validate_disturbance_observer import TAU_S
from SAD_Project.diagnostics.validate_inertia_torque_pointing import EXPERIMENT_OFFSETS
from SAD_Project.diagnostics.validate_calibrated_torque_response import nominal_inertia

RUNS = 1000
OUT = PROJECT/'Python/SAD_Project/results_diagnostics/disturbance_rejection_1000_mc'
ARMS = ('Observer off', 'Aligned predictor + disturbance rejection')


def evaluate(offset, fixed, *, seed=SEED, rejection_gain=1., torque_diagnostics=False,
             audit_history=None):
    import sad_py

    bp = build('Low-elevation intercept', True, offset)
    bp.record_torque_diag = torque_diagnostics
    bp.inertia_coast_start_s = [start+delta for start,_ in BLOCKS for delta in EXPERIMENT_OFFSETS]
    if fixed:
        bp.est_disturbance_observer_tau_s = TAU_S
        bp.est_disturbance_observer_epoch_s = BLOCKS[0][1]
        bp.est_disturbance_observer_rate = True
        bp.est_rigid_body_midpoint = True
        bp.ctrl_disturbance_rejection = True
        bp.ctrl_disturbance_rejection_gain = rejection_gain

    def calibrate(index, history):
        mount, _ = fit_joint(history, BLOCKS[:index+1])
        # Match the pilot's explicit nominal model reset for all bank members.
        return dict(mount_bias=mount, inertia=nominal_inertia(bp), torque_gain=np.ones(3))

    h = sad_py.run_mission_batch(1, seed, bp, calibration_epochs=[end for _,end in BLOCKS],
                                 calibration=calibrate)
    period = period_of(bp)
    signal, volume = waveform(h, period)
    t = np.asarray(h['hist_t'])
    visible = np.asarray(h['hist_point_vis'], dtype=bool)
    angle = np.asarray(h['hist_point_raw_ang_deg'])*3600.
    masks = (visible & (t < period), visible & (t >= period) & (t < 2*period))
    median = [np.median(angle[use]) if use.any() else np.nan for use in masks]
    rms = [np.sqrt(np.mean(angle[use]**2)) if use.any() else np.nan for use in masks]
    metrics = np.array([100*np.asarray(h['ground_pass_coverage'][0]),
                        h['ground_pass_r95_m'][0], median, rms, volume])
    if torque_diagnostics:
        command = np.asarray(h['hist_tau_cmd']).reshape(-1,3)
        estimate = h['hist_model_tau'].reshape(-1,3) - command
        truth = h['hist_net_tau'].reshape(-1,3) - command
        def magnitude_rms(x, use):
            return 1e6*np.sqrt(np.mean(np.sum(x[use]**2,axis=1)))
        # Compare residuals on the same closed-loop history. A negative
        # projection means full rejection would push in the wrong direction.
        extra = [[magnitude_rms(x,use) for use in masks]
                 for x in (truth, estimate, estimate-truth)]
        for stat in (np.sum(estimate*truth,axis=1), np.sum(estimate**2,axis=1)):
            extra.append([1e12*np.mean(stat[use]) for use in masks])
        metrics = np.vstack((metrics,extra))
    if audit_history is not None:
        audit_history(h, masks)
    return signal, metrics, [h['failed'][0],h['reached_track'][0]]


def run_group(start):
    group = [[evaluate(offset, fixed) for fixed in (False,True)]
             for offset in range(start,min(start+5,RUNS))]
    return tuple(np.stack([[arm[i] for arm in pair] for pair in group]) for i in range(3))


def interval(delta):
    from scipy.stats import t
    mean = float(np.mean(delta))
    radius = float(t.ppf(.975,len(delta)-1)*np.std(delta,ddof=1)/np.sqrt(len(delta)))
    return dict(mean=mean, paired_95_ci=[mean-radius,mean+radius])


def report(signal, metrics, statuses, elapsed):
    names = ('coverage_50m_pct', 'ground_r95_m', 'pointing_median_arcsec',
             'pointing_rms_arcsec', 'pass_tb')
    summary = dict(runs=RUNS, start_seed=SEED, validation_wall_s=elapsed,
                   statuses={label:dict(failed=int(stat[:,0].sum()), reached=int(stat[:,1].sum()))
                             for label,stat in zip(ARMS,statuses.transpose(1,0,2))},
                   per_pass={}, throughput_delta_gb={}, arms=ARMS)
    for i,name in enumerate(names):
        base, tuned = metrics[:,:,i,:].transpose(1,0,2)
        summary['per_pass'][name] = dict(
            baseline=np.nanmean(base,axis=0).tolist(),
            fix=np.nanmean(tuned,axis=0).tolist(),
            paired_delta=[interval(d[np.isfinite(d)]) for d in (tuned-base).T])
    delta = 1000*(metrics[:,1,-1,:]-metrics[:,0,-1,:]).sum(axis=1)
    summary['throughput_delta_gb'] = dict(interval(delta), wins=int((delta>0).sum()))
    with (OUT/'runs.csv').open('w',newline='') as stream:
        writer=csv.writer(stream)
        writer.writerow(['seed','arm','failed','reached_track',
                         *(f'{name}_pass{p}' for name in names for p in (1,2))])
        for offset in range(RUNS):
            for j,label in enumerate(ARMS):
                writer.writerow([SEED+offset,label,*statuses[offset,j],*metrics[offset,j].ravel()])
    bands = np.stack([np.percentile(signal[:,j],QUANTILES,axis=0) for j in range(len(ARMS))])
    plot_bands(bands, np.mean(metrics[:,:,-1,:],axis=0),
               period_of(build('Low-elevation intercept',True,0)),RUNS,
               PROJECT/'Report/Figures/fig_disturbance_rejection_throughput_1000.png',labels=ARMS)
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    print(json.dumps(summary,indent=2),flush=True)


def main():
    start_time=perf_counter()
    cache = OUT/'chunks'
    cache.mkdir(parents=True,exist_ok=True)
    paths = {i:cache/f'{i:04}.npz' for i in range(0,RUNS,5)}
    pending = [i for i,path in paths.items() if not path.exists()]
    done = RUNS - 5*len(pending)
    with ProcessPoolExecutor(max_workers=8) as pool:
        futures = {pool.submit(run_group,i): paths[i] for i in pending}
        for f in as_completed(futures):
            path = futures[f]
            temp = path.with_suffix('.tmp.npz')
            signal, data, status = f.result()
            np.savez(temp,signal=signal,data=data,status=status)
            temp.replace(path)
            done += len(data)
            if done%50 == 0:
                print(f'{done}/{RUNS} matched seeds',flush=True)
    grouped = [[],[],[]]
    for path in paths.values():
        with np.load(path) as arrays:
            for group,key in zip(grouped,('signal','data','status')):
                group.append(arrays[key])
    report(*(np.concatenate(g) for g in grouped),perf_counter()-start_time)


if __name__ == '__main__':
    main()
