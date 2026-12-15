"""Compare four controller/feedback combinations on a common optical time grid."""
import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict

import numpy as np
from scipy.special import ndtr
from scipy.spatial.transform import Rotation

from SAD_Project.diagnostics.compare_original_feedback import PROJECT, SEED, build_pointing_batch
from SAD_Project.diagnostics.joint_ground_calibration import BLOCKS, fit_joint
from SAD_Project.diagnostics.score_optical_link import PROFILES, link_terms
from SAD_Project.optimization import pointing_map as pm

RATE_GBPS = 200.
SECONDS_PER_BIN = 1.
LINK = PROFILES['Reference']
CASES = (
    ('Low-elevation intercept', True, 'Low-elevation intercept + calibration · estimate'),
    ('Low-elevation intercept', False, 'Low-elevation intercept · truth'),
    ('Lab 10', True, 'Lab 10 · estimate'),
    ('Lab 10', False, 'Lab 10 · truth'),
)
QUANTILES = [10, 25, 50, 75, 90]


def build(controller, estimated, offset):
    bp = build_pointing_batch(controller, not estimated, 50., estimated, True)
    bp.run_offset = offset
    bp.record_history = True
    return bp


def period_of(bp):
    return float(2*np.pi*np.sqrt(bp.R_ORBIT**3/bp.MU))


def optical_samples(result, period):
    """Return visible samples and modeled downlink rate on the native time grid."""
    t = np.asarray(result['hist_t'])
    weights = np.diff(np.r_[0., t])
    eligible = np.asarray(result['hist_point_vis'], dtype=bool) & (t < 2*period)
    r = np.asarray(result['hist_r']).reshape(-1, 3)[eligible]
    q = np.asarray(result['hist_q']).reshape(-1, 4)[eligible]
    time = t[eligible]
    earth = Rotation.from_rotvec(np.column_stack((0*time, 0*time, pm.OMEGA_E*time)))
    target = earth.apply(pm.TGT)
    lat, lon = np.deg2rad([pm.C.EARTH_TARGET_LAT_DEG, pm.C.EARTH_TARGET_LON_DEG])
    up = earth.apply([np.cos(lat)*np.cos(lon), np.cos(lat)*np.sin(lon), np.sin(lat)])
    los = target-r
    distance = np.linalg.norm(los, axis=1)
    los /= distance[:, None]
    sine = -np.einsum('ij,ij->i', los, up)
    above = sine > 0.
    bore = Rotation.from_quat(q[above]).apply([1., 0., 0.])
    look = los[above]
    angle = np.arctan2(np.linalg.norm(np.cross(bore, look), axis=1),
                      np.einsum('ij,ij->i', bore, look))
    margin, pointing = link_terms(distance[above], sine[above], angle, LINK)
    rate = RATE_GBPS*ndtr((margin-pointing)/LINK.fade_sigma_db)
    dt = weights[eligible][above]
    return time[above], dt, r[above], bore, earth[above], rate


def waveform(result, period):
    """Throughput averaged over fixed one-second bins, with zeros out of access."""
    time, dt, _, _, _, rate = optical_samples(result, period)
    # Time-weighted bin average. Use the sample's interval midpoint for assignment.
    bins = np.floor((time-.5*dt)/SECONDS_PER_BIN).astype(int)
    num_bins = int(np.ceil(2*period/SECONDS_PER_BIN))
    signal = np.bincount(bins, weights=dt*rate/SECONDS_PER_BIN, minlength=num_bins)
    pass2 = time >= period
    throughput_tb = np.bincount(pass2.astype(int), weights=dt*rate/8000., minlength=2)
    return signal.astype(np.float32), throughput_tb


def run_case(controller, estimated, offset, measure=waveform, *, seed=SEED, gains=None,
             intercept=None, live_calibration=False, command_torque_gain=None):
    import sad_py

    bp = build(controller, estimated, offset)
    if gains is not None:
        bp.track_K, bp.track_P, bp.track_Ki = map(float, gains)
    if intercept is not None:
        for name, value in intercept.items():
            setattr(bp, name, float(value))
    if command_torque_gain is not None:
        bp.est_command_torque_gain = command_torque_gain
        bp.est_command_torque_gain_epoch_s = BLOCKS[0][1]
    period = period_of(bp)
    calibrated = estimated and controller == 'Low-elevation intercept'
    if calibrated and live_calibration:
        def calibrate(index, history):
            bias, _ = fit_joint(history, BLOCKS[:index + 1])
            return bias

        result = sad_py.run_mission_batch(
            1, seed, bp, calibration_epochs=[block[1] for block in BLOCKS],
            calibration=calibrate, optical_history_only=True)
    else:
        if calibrated:
            apply_calibration_replays(sad_py, bp, seed)
        result = sad_py.run_mission_batch(1, seed, bp)
    trace, volume = measure(result, period)
    return trace, volume, [result['failed'][0], result['reached_track'][0]]


def apply_calibration_replays(sad_py, bp, seed):
    # Run only through each fit window during the causal history replays.
    # Both point-acquisition leads are equal, so shortening the history
    # run doesn't change the trajectory through either fit window.
    bp.track_duration_s = BLOCKS[0][1] + .4
    history = sad_py.run_mission_batch(1, seed, bp)
    first, _ = fit_joint(history, BLOCKS[:1])
    del history
    if first is not None:
        bp.ctrl_st_common_bias_epoch_s = BLOCKS[0][1]
        bp.ctrl_st_common_bias = first.tolist()
    bp.track_duration_s = BLOCKS[1][1] + .4
    history = sad_py.run_mission_batch(1, seed, bp)
    joint, _ = fit_joint(history, BLOCKS)
    del history
    if joint is not None:
        bp.ctrl_st_common_bias_second_epoch_s = BLOCKS[1][1]
        bp.ctrl_st_common_bias_second = joint.tolist()
    bp.track_duration_s = 0.


def run(offset, measure=waveform):
    results = [run_case(controller, estimated, offset, measure)
               for controller, estimated, _ in CASES]
    traces, volumes, metrics = zip(*results)
    return offset, traces, volumes, np.asarray(metrics)


def run_group(offsets):
    return [run(i) for i in offsets]


def plot_bands(bands, volume, period, runs, path, *, labels=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    t = (np.arange(bands.shape[-1]) + .5)*SECONDS_PER_BIN
    if labels is None:
        labels = [case[2] for case in CASES]
    rows = len(labels) // 2
    fig, axes = plt.subplots(rows, 2, figsize=(12.2, 3.65*rows), layout='constrained',
                             sharex=True, sharey=True, squeeze=False)
    windows = []
    for a, b in ((0, period), (period, 2*period)):
        eligible = (t >= a) & (t < b)
        strong = eligible & np.any(bands[:, -1] >= .05, axis=0)
        if np.any(strong):
            windows.append((max(a,t[strong][0]-25.), min(b,t[strong][-1]+25.)))
        else:
            windows.append((a, min(a+180., b)))
    gap = 35.
    cut = windows[0][1]-windows[0][0]
    offset = (0., cut+gap)
    colors = ('#005A9C', '#624498')
    for j, ax in enumerate(axes.flat):
        color = colors[j % 2]
        ax.axvspan(cut,cut+gap,color='#9a9aa0',alpha=.14)
        for k, (start,end) in enumerate(windows):
            sel = (t >= start)&(t <= end)
            x = t[sel]-start+offset[k]
            p10,p25,p50,p75,p90 = bands[j][:, sel]
            ax.fill_between(x,p10,p90,color=color,alpha=.16,label='10th–90th percentile' if k==0 else None)
            ax.fill_between(x,p25,p75,color=color,alpha=.26,label='25th–75th percentile' if k==0 else None)
            ax.plot(x,p50,color=color,linewidth=1.6,label='Median' if k==0 else None)
            ax.text(.5*(x[0]+x[-1]),215.,f'Pass {k+1} · {volume[j,k]:.2f} TB',
                    ha='center',va='top',fontsize=8)
        ax.set(title=labels[j],ylim=(0,220.))
        ax.grid(alpha=.22)
    ticks, labels = [], []
    for k,(start,end) in enumerate(windows):
        absolute = np.arange(np.ceil(start/120)*120,end+1e-8,120)
        ticks.extend((absolute-start+offset[k]).tolist())
        labels.extend(f'{int(x//60)}:{int(x%60):02d}' for x in absolute)
    for ax in axes[-1]:
        ax.set(xticks=ticks,xticklabels=labels,xlabel='Mission time [min:s] · quiet gap omitted')
    for ax in axes[:, 0]:
        ax.set_ylabel('Throughput [Gbps]')
    axes[0,0].legend(loc='center left',fontsize=8)
    fig.suptitle(f'Modeled optical throughput · {runs:,} matched seeds per configuration')
    fig.savefig(path,dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs',type=int,default=1000)
    parser.add_argument('--workers',type=int,default=8)
    args = parser.parse_args()
    if args.runs < 1 or args.workers < 1:
        parser.error('runs and workers must be positive')
    out = PROJECT/'Python/SAD_Project/results_diagnostics'/f'optical_throughput_bands_{args.runs}'
    out.mkdir(parents=True,exist_ok=True)
    cache = out/'chunks'
    cache.mkdir(exist_ok=True)
    groups = [list(range(i,min(args.runs,i+5))) for i in range(0,args.runs,5)]
    existing = {g[0] for g in groups if (cache/f'{g[0]:04}.npz').exists()}
    done = sum(len(g) for g in groups if g[0] in existing)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(run_group,g):g for g in groups if g[0] not in existing}
        for f in as_completed(futures):
            group = futures[f]
            batch = f.result()
            target = cache/f'{group[0]:04}.npz'
            temp = cache/f'{group[0]:04}.tmp.npz'
            np.savez(temp, traces=np.stack([r[1] for r in batch]),
                     volumes=np.stack([r[2] for r in batch]),
                     flags=np.stack([r[3] for r in batch]))
            temp.replace(target)
            done += len(group)
            if done % 25 == 0 or done == args.runs:
                print(f'Matched seeds completed {done}/{args.runs}',flush=True)
    traces,volumes,flags = [],[],[]
    for group in groups:
        with np.load(cache/f'{group[0]:04}.npz') as data:
            traces.append(data['traces'])
            volumes.append(data['volumes'])
            flags.append(data['flags'])
    wave = np.concatenate(traces)
    del traces
    volume = np.concatenate(volumes)
    status = np.concatenate(flags)
    time = (np.arange(wave.shape[-1])+.5)*SECONDS_PER_BIN
    bands = np.stack([np.percentile(wave[:,j],QUANTILES,axis=0) for j in range(len(CASES))])
    del wave
    period = period_of(build('Original PID', True, 0))
    summary = dict(runs_per_case=args.runs,seed=SEED,peak_rate_gbps=RATE_GBPS,
                   bin_s=SECONDS_PER_BIN,quantiles=QUANTILES,orbit_period_s=period,
                   optical_profile=asdict(LINK),arms={})
    with (out/'runs.csv').open('w',newline='') as stream:
        writer=csv.writer(stream)
        writer.writerow(['seed','case','failed','reached_track','pass1_tb','pass2_tb','total_tb'])
        for j,(_,_,name) in enumerate(CASES):
            total=volume[:,j].sum(axis=1)
            summary['arms'][name]=dict(
                failed=int(status[:,j,0].sum()),reached_track=int(status[:,j,1].sum()),
                mean_pass_tb=volume[:,j].mean(axis=0).tolist(),
                mean_total_tb=float(total.mean()),aggregate_tb=float(total.sum()),
                total_tb_p10_p50_p90=np.percentile(total,[10,50,90]).tolist())
            for i in range(args.runs):
                writer.writerow([SEED+i,name,*status[i,j],*volume[i,j],total[i]])
    with (out/'throughput_quantiles.csv').open('w',newline='') as stream:
        writer=csv.writer(stream)
        writer.writerow(['mission_time_s','case',*(f'p{x}_gbps' for x in QUANTILES)])
        for j,(_,_,name) in enumerate(CASES):
            writer.writerows((t,name,*q) for t,q in zip(time,bands[j].T))
    (out/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    plot_bands(bands,volume.mean(axis=0),period,args.runs,
               PROJECT/'Report/Figures'/f'fig_optical_throughput_bands_{args.runs}_mc.png')
    for file in cache.glob('*.npz'):
        file.unlink()
    cache.rmdir()
    print(json.dumps(summary,indent=2))


if __name__ == '__main__':
    main()
