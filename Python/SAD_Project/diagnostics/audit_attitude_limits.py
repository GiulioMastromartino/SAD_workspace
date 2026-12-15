"""Audit the flight attitude feedback at its controller epoch."""
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.spatial.transform import Rotation

from SAD_Project.diagnostics.compare_optical_throughput_bands import PROJECT, build, period_of
from SAD_Project.diagnostics.joint_ground_calibration import BLOCKS, fit_joint
from SAD_Project.diagnostics.validate_calibrated_torque_response import nominal_inertia
from SAD_Project.diagnostics.validate_inertia_torque_pointing import EXPERIMENT_OFFSETS
from SAD_Project.optimization import pointing_map as pm

SEED, RUNS = 998000, 12
AS = 180.*3600./np.pi


def timing_residual(error, rate, times):
    """Fit a constant plus a time-shift term on alternating 10 s blocks."""
    half = np.floor((times-times[0])/10.).astype(int)%2 == 0
    corrected = error.copy()
    lag = []
    for train in (half, ~half):
        w = rate[train] - rate[train].mean(axis=0)
        e = error[train] - error[train].mean(axis=0)
        shift = float(np.sum(w*e)/np.sum(w*w))
        lag.append(shift)
        corrected[~train] -= shift*rate[~train]
    return corrected, lag


def run(offset, *, with_coasts=True):
    import sad_py

    bp = build('Low-elevation intercept', True, offset)
    bp.record_torque_diag = True
    bp.est_rigid_body_midpoint = True
    if with_coasts:
        bp.inertia_coast_start_s = [lo+delta for lo,_ in BLOCKS for delta in EXPERIMENT_OFFSETS]
    applied, accepted, sigmas, fit_diagnostics = [], [], [], []
    def calibrate(index, data):
        diagnostics = {}
        mount,sigma = fit_joint(data,BLOCKS[:index+1],diagnostics=diagnostics)
        fit_diagnostics.append(diagnostics)
        sigmas.append(sigma)
        accepted.append(mount is not None)
        if mount is None:
            mount = applied[-1] if applied else np.zeros(3)
        applied.append(np.asarray(mount))
        return dict(mount_bias=mount,inertia=nominal_inertia(bp),torque_gain=np.ones(3))

    h = sad_py.run_mission_batch(1,SEED,bp,calibration_epochs=[hi for _,hi in BLOCKS],
                                 calibration=calibrate)
    if h['failed'][0] or not h['reached_track'][0]:
        raise RuntimeError(f'Tracking failed on audit seed offset {offset}')
    period = period_of(bp)
    time = np.asarray(h['hist_t'])
    visible = np.asarray(h['hist_point_vis'],dtype=bool)
    missing = ~np.asarray(h['hist_st_valid'],dtype=bool)
    track = np.isclose(np.diff(time),bp.track_dt,atol=1.e-8)
    q = np.asarray(h['hist_q']).reshape(-1,4)
    feed = h['hist_feedback_q'].reshape(-1,4)
    r = np.asarray(h['hist_r']).reshape(-1,3)
    w = np.asarray(h['hist_w']).reshape(-1,3)
    mounts = np.array([h['est_st_bias_drawn'],h['est_st_bias2_drawn']]).reshape(2,3)
    common = mounts.mean(axis=0)
    head_frames = np.array([h['hist_q1'],h['hist_q2']]).reshape(2,-1,4)
    half1, half2 = visible & (time<period), visible & (time>=period) & (time<2*period)
    rows=[]
    for j,mask in enumerate((half1,half2)):
        indices = np.flatnonzero(mask[1:] & track)+1
        t = time[indices-1]
        truth = Rotation.from_quat(q[indices-1])
        estimate = Rotation.from_quat(feed[indices])
        error = (truth.inv()*estimate).as_rotvec()
        mount_delta = common-applied[j]
        mount_corrected = estimate*Rotation.from_rotvec(mount_delta)
        fit_timing, shifts = timing_residual(error,w[indices-1],t)
        heads = head_frames[:,indices]
        both = np.isfinite(heads).all(axis=(0,2))
        equal_pair = np.mean([(truth[both].inv() *
                              (Rotation.from_quat(heads[k,both])*Rotation.from_rotvec(mounts[k])))
                             .as_rotvec() for k in range(2)],axis=0)

        earth = Rotation.from_rotvec(np.column_stack((0*t,0*t,pm.OMEGA_E*t)))
        vector = earth.apply(pm.TGT)-r[indices-1]
        slant = np.linalg.norm(vector,axis=1)
        los = vector/slant[:,None]
        lat,lon = np.deg2rad([pm.C.EARTH_TARGET_LAT_DEG,pm.C.EARTH_TARGET_LON_DEG])
        up = earth.apply([np.cos(lat)*np.cos(lon),np.cos(lat)*np.sin(lon),np.sin(lat)])
        el_sine = -np.sum(up*los,axis=1)
        normal = np.cross(up,los)
        normal /= np.linalg.norm(normal,axis=1)[:,None]
        inplane = np.cross(normal,los)
        def in_plane(prediction):
            bore_error = prediction.apply([1.,0.,0.])-truth.apply([1.,0.,0.])
            return AS*np.sum(bore_error*inplane,axis=1)
        def rms(vec):
            return float(AS*np.sqrt(np.mean(np.sum(vec**2,axis=1))))
        dropout = missing[indices-1]
        power = np.sum(error**2,axis=1)
        count = len(indices)
        rows.append(dict(samples=count,tracker_missing=int(dropout.sum()),
                         missing_error_energy=float(power[dropout].sum()),
                         error_energy=float(power.sum()),
                         total_rms_arcsec=rms(error), true_common_mount_arcsec=float(AS*np.linalg.norm(common)),
                         residual_mount_arcsec=float(AS*np.linalg.norm(mount_delta)),
                         ideal_mount_rms_arcsec=rms((truth.inv()*mount_corrected).as_rotvec()),
                         tracker_pair_ideal_mount_rms_arcsec=rms(equal_pair),
                         tracker_pair_samples=int(both.sum()),
                         constant_body_error_arcsec=float(AS*np.linalg.norm(error.mean(axis=0))),
                         demeaned_rms_arcsec=rms(error-error.mean(axis=0)),
                         fitted_timing_ms=[1000*x for x in shifts],
                         timing_removed_rms_arcsec=rms(fit_timing),
                         inplane_p50_p90_arcsec=np.percentile(abs(in_plane(estimate)),[50,90]).tolist(),
                         ideal_mount_inplane_p50_p90_arcsec=np.percentile(abs(in_plane(mount_corrected)),[50,90]).tolist(),
                         tolerance_p10_p50_arcsec=np.percentile(
                             50*np.maximum(el_sine,0.)/slant*AS,[10,50]).tolist()))
    return dict(seed_base=SEED,seed_offset=offset,pass_data=rows,
                accepted_mount_fits=accepted, mount_fit_sigma_arcsec=sigmas,
                mount_fit_diagnostics=fit_diagnostics,
                applied_mount_arcsec=(AS*np.array(applied)).tolist(),
                drawn_mount_arcsec=(AS*common).tolist())


def no_coasts(offset):
    return run(offset, with_coasts=False)


def summarize(records):
    summary=[]
    for j in range(2):
        rows=[r['pass_data'][j] for r in records]
        fields=('total_rms_arcsec','true_common_mount_arcsec','residual_mount_arcsec',
                'ideal_mount_rms_arcsec','tracker_pair_ideal_mount_rms_arcsec',
                'constant_body_error_arcsec','demeaned_rms_arcsec',
                'timing_removed_rms_arcsec','inplane_p50_p90_arcsec',
                'ideal_mount_inplane_p50_p90_arcsec','tolerance_p10_p50_arcsec')
        output={k:np.median([r[k] for r in rows],axis=0).tolist() for k in fields}
        output['timing_fit_p10_p50_p90_ms']=np.percentile(
            [x for r in rows for x in r['fitted_timing_ms']],[10,50,90]).tolist()
        output['tracker_missing_pct']=100*sum(r['tracker_missing'] for r in rows)/sum(r['samples'] for r in rows)
        output['missing_error_energy_pct']=100*sum(r['missing_error_energy'] for r in rows)/sum(r['error_energy'] for r in rows)
        output['accepted_mount_fits']=sum(r['accepted_mount_fits'][j] for r in records)
        sigmas = [r['mount_fit_sigma_arcsec'][j] for r in records
                  if r['mount_fit_sigma_arcsec'][j] is not None]
        output['median_mount_fit_sigma_arcsec']=float(np.median(sigmas)) if sigmas else None
        diagnostics = [r['mount_fit_diagnostics'][j] for r in records]
        norms = [v['raw_mount_magnitude_arcsec'] for v in diagnostics if v]
        output['median_raw_mount_magnitude_arcsec'] = float(np.median(norms)) if norms else None
        output['mount_fit_magnitude_rejections'] = sum(v.get('magnitude_rejected', False) for v in diagnostics)
        summary.append(output)
    return summary


def main():
    with ProcessPoolExecutor(max_workers=8) as pool:
        records={name:list(pool.map(fn,range(RUNS))) for name,fn in (
            ('with_inertia_coasts',run),('original_mount_maneuvers',no_coasts))}
    summary={name:summarize(rows) for name,rows in records.items()}
    path=PROJECT/'Python/SAD_Project/results_diagnostics/attitude_limits_12_mc.json'
    path.write_text(json.dumps(dict(summary=summary,per_seed=records),
                               indent=2,allow_nan=False)+'\n')
    print(json.dumps(summary,indent=2))


if __name__ == '__main__':
    main()
