"""Small matched MC for gyro-transported QRAUKF controller output smoothing."""
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np
from scipy.spatial.transform import Rotation

from SAD_Project.diagnostics.compare_optical_throughput_bands import PROJECT
from SAD_Project.diagnostics.validate_disturbance_rejection_mc import interval
from SAD_Project.diagnostics.validate_inertia_torque_pointing import SEPARATED_OFFSETS, run_case
from SAD_Project.optimization import pointing_map as pm

SEED, RUNS = 998000, 12
WINDOWS = (0., 1., 2., 5.)
AS = 180. * 3600. / np.pi


def feedback_errors(history, period, mount_delta=None):
    # The controller quaternion is sampled at the beginning of each recorded
    # step. The plant quaternion in that row is sampled at the end.
    t = np.asarray(history['hist_t'])[:-1]
    valid = np.asarray(history['hist_point_vis'], dtype=bool)[1:]
    valid &= np.isclose(np.diff(history['hist_t']), .2, atol=1e-8)
    q = np.asarray(history['hist_q']).reshape(-1,4)[:-1][valid]
    fed = history['hist_feedback_q'].reshape(-1,4)[1:][valid]
    r = np.asarray(history['hist_r']).reshape(-1,3)[:-1][valid]
    t = t[valid]
    rotation, prediction = Rotation.from_quat(q), Rotation.from_quat(fed)
    if mount_delta is not None:
        prediction = prediction * Rotation.from_rotvec(np.asarray(mount_delta)[(t >= period).astype(int)])
    error = (rotation.inv()*prediction).magnitude()*AS
    bore_error = prediction.apply([1.,0.,0.])-rotation.apply([1.,0.,0.])
    earth = Rotation.from_rotvec(np.column_stack((0*t,0*t,pm.OMEGA_E*t)))
    los = earth.apply(pm.TGT)-r
    los /= np.linalg.norm(los,axis=1)[:,None]
    lat,lon = np.deg2rad([pm.C.EARTH_TARGET_LAT_DEG,pm.C.EARTH_TARGET_LON_DEG])
    up = earth.apply([np.cos(lat)*np.cos(lon),np.cos(lat)*np.sin(lon),np.sin(lat)])
    plane = np.cross(up,los)
    plane /= np.linalg.norm(plane,axis=1)[:,None]
    tangent = np.cross(plane,los)
    inplane = AS*np.sum(bore_error*tangent,axis=1)
    pointing_inplane = AS*np.sum((rotation.apply([1.,0.,0.])-los)*tangent,axis=1)
    nis = np.asarray(history['hist_nis'])[1:][valid]
    nees = np.asarray(history['hist_nees_att'])[1:][valid]
    elevation = np.rad2deg(np.arcsin(np.clip(-np.sum(up*los,axis=1),-1.,1.)))
    ground = np.asarray(history['hist_point_ground_m'])[1:][valid]
    result = []
    for mask in (t < period, (t >= period) & (t < 2*period)):
        result.append(dict(
            attitude_rms_arcsec=float(np.sqrt(np.mean(error[mask]**2))),
            inplane_rms_arcsec=float(np.sqrt(np.mean(inplane[mask]**2))),
            inplane_median_abs_arcsec=float(np.median(abs(inplane[mask]))),
            inplane_mean_arcsec=float(np.mean(inplane[mask])),
            inplane_jitter_arcsec=float(np.std(inplane[mask])),
            pointing_inplane_rms_arcsec=float(np.sqrt(np.mean(pointing_inplane[mask]**2))),
            pointing_inplane_mean_arcsec=float(np.mean(pointing_inplane[mask])),
            visible_elevation_bins=[dict(samples=int(use.sum()), within_50m=int(np.sum(ground[use]<=50.)))
                                    for use in (mask & (elevation<5.),
                                                mask & (elevation>=5.) & (elevation<15.),
                                                mask & (elevation>=15.))],
            qraukf_nis=float(np.nanmean(nis[mask])),
            qraukf_att_nees_per_dof=float(np.nanmean(nees[mask])/3.)))
    return result


def job(args):
    offset, window = args
    errors = []
    def audit(h, period):
        errors.extend(feedback_errors(h, period))
    row = run_case(offset, True, coast_offsets=SEPARATED_OFFSETS, seed=SEED, audit=True,
                   attitude_window_s=window, audit_history=audit)
    if row['status'] != [0,1]:
        raise RuntimeError(f'Tracking failed at seed offset {offset}, window {window}')
    return dict(seed_base=SEED, seed_offset=offset, feedback_errors=errors, **row)


def summarize(rows, baseline):
    fields = ('attitude_rms_arcsec','inplane_rms_arcsec','inplane_median_abs_arcsec',
              'qraukf_nis','qraukf_att_nees_per_dof')
    data = {field:np.mean([[f[field] for f in r['feedback_errors']] for r in rows],axis=0).tolist()
            for field in fields}
    for key in ('ground_50m_coverage_pct','ground_r95_m','pass_tb'):
        new = np.array([row[key] for row in rows])
        old = np.array([row[key] for row in baseline])
        data[key] = new.mean(axis=0).tolist()
        data[f'{key}_delta'] = [interval(d) for d in (new-old).T]
    data['accepted_mount_fits'] = np.sum([[x['accepted'] for x in r['mount_fits']]
                                          for r in rows],axis=0).tolist()
    return data


def plot(summary):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig,axes = plt.subplots(1,2,figsize=(10,3.8),layout='constrained')
    x = np.arange(len(WINDOWS))
    for j,(color,style) in enumerate((('#005A9C','-'),('#624498','--'))):
        for ax,key in zip(axes,('inplane_rms_arcsec','ground_50m_coverage_pct')):
            ax.plot(x,[s[key][j] for s in summary],style,marker='o',color=color,label=f'Pass {j+1}')
    axes[0].set_ylabel('Controller in-plane error RMS [arcsec]')
    axes[1].set_ylabel('Visible time within 50 m [%]')
    for ax in axes:
        ax.set(xticks=x,xticklabels=['Raw','1 s','2 s','5 s'],xlabel='QRAUKF output window')
        ax.grid(alpha=.22)
        ax.legend()
    fig.savefig(PROJECT/'Report/Figures/fig_qraukf_attitude_windows_12_mc.png',dpi=180)
    plt.close(fig)


def main():
    with ProcessPoolExecutor(max_workers=8) as pool:
        values = list(pool.map(job,product(range(RUNS),WINDOWS)))
    cases = [values[i::len(WINDOWS)] for i in range(len(WINDOWS))]
    summary = [dict(window_s=window,**summarize(rows,cases[0])) for window,rows in zip(WINDOWS,cases)]
    path = PROJECT/'Python/SAD_Project/results_diagnostics/qraukf_attitude_windows_12_mc.json'
    path.write_text(json.dumps(dict(seed_base=SEED,runs=RUNS,summary=summary,
                                    per_window=dict(zip(WINDOWS,cases))),indent=2,allow_nan=False)+'\n')
    plot(summary)
    print(json.dumps(summary,indent=2))


if __name__ == '__main__':
    main()
