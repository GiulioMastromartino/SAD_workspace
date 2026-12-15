"""Ground-pointing log map for the current intercept on truth and estimated feedback."""
import argparse
from concurrent.futures import ProcessPoolExecutor

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from SAD_Project.diagnostics.compare_optical_throughput_bands import PROJECT, build, optical_samples, period_of
from SAD_Project.diagnostics.joint_ground_calibration import BLOCKS
from SAD_Project.diagnostics.validate_inertia_torque_pointing import SEPARATED_OFFSETS, run_case
from SAD_Project.diagnostics.validate_long_attitude_windows import INTERCEPT
from SAD_Project.optimization import pointing_map as pm

SEED, RUNS = 999030, 6
RAD_TO_ARCSEC = 180.*3600./np.pi


def samples(history, period):
    time, _, position, bore, earth, _ = optical_samples(history,period)
    fixed_position = earth.apply(position,inverse=True)
    fixed_bore = earth.apply(bore,inverse=True)
    lat0,lon0 = pm.C.EARTH_TARGET_LAT_DEG,pm.C.EARTH_TARGET_LON_DEG
    samples = [[],[]]
    for r,b,p in zip(fixed_position,fixed_bore,time>=period):
        hit=pm.ellipsoid_hit(r,b)
        if hit is None:
            continue
        lat,lon=pm.geodetic(hit)
        east,north=pm.enu_km(lat0,lon0,lat,lon)
        slant=pm.TGT-r
        angle=RAD_TO_ARCSEC*np.arctan2(np.linalg.norm(np.cross(b,slant)),np.dot(b,slant))
        radius=np.hypot(east,north)*1000.
        phi=np.arctan2(north,east)
        log=np.log10(max(radius,1.))
        samples[int(p)].append((log*np.cos(phi),log*np.sin(phi),angle,radius))
    return [np.asarray(rows).reshape(-1,4) for rows in samples]


def truth_samples(offset, controller):
    import sad_py

    bp=build(controller,False,offset)
    bp.inertia_coast_start_s=[lo+d for lo,_ in BLOCKS for d in SEPARATED_OFFSETS]
    if controller == 'Low-elevation intercept':
        for key,val in INTERCEPT.items():
            setattr(bp,key,val)
    h=sad_py.run_mission_batch(1,SEED,bp)
    assert h['failed'][0]==0 and h['reached_track'][0]==1
    return samples(h,period_of(bp)),100*np.asarray(h['ground_pass_coverage'][0])


def job(offset):
    truth=truth_samples(offset,'Low-elevation intercept')
    estimated=[]
    metrics=run_case(offset,True,seed=SEED,coast_offsets=SEPARATED_OFFSETS,
                     attitude_window_s=5.,attitude_window_rate=True,attitude_weight_tau_s=2.5,
                     intercept=INTERCEPT,audit_history=lambda h,p:estimated.extend(samples(h,p)))
    assert metrics['status']==[0,1]
    return truth,(estimated,metrics['ground_50m_coverage_pct'])


def compare_lab10(offset):
    rows = []
    for controller in ('Low-elevation intercept','Lab 10'):
        points = []
        result = run_case(offset,True,controller=controller,seed=SEED,
                          coast_offsets=SEPARATED_OFFSETS,attitude_window_s=5.,
                          attitude_window_rate=True,attitude_weight_tau_s=2.5,
                          intercept=INTERCEPT if controller=='Low-elevation intercept' else None,
                          audit_history=lambda h,p:points.extend(samples(h,p)))
        if result['status'] != [0,1]:
            raise RuntimeError(f'Tracking failed on seed offset {offset} with {controller}')
        rows.append((points,result['ground_50m_coverage_pct']))
    return rows


def compare_lab10_truth(offset):
    return [truth_samples(offset,controller) for controller in ('Low-elevation intercept','Lab 10')]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lab10',action='store_true',
                        help='compare both controllers using estimated feedback')
    parser.add_argument('--truth',action='store_true',help='use truth feedback with --lab10')
    args=parser.parse_args()
    lab10=args.lab10
    if args.truth and not lab10:
        parser.error('--truth requires --lab10')
    labels = ('Low-elevation intercept','Lab 10') if lab10 else ('Truth feedback','Estimated feedback')
    with ProcessPoolExecutor(max_workers=RUNS) as pool:
        worker=compare_lab10_truth if args.truth else compare_lab10 if lab10 else job
        results=list(pool.map(worker,range(RUNS)))
    fig,axes=plt.subplots(2,2,figsize=(9.6,8.2),layout='constrained',sharex=True,sharey=True)
    norm=matplotlib.colors.LogNorm(vmin=1.,vmax=1000.)
    for i,row in enumerate(axes):
        for j,ax in enumerate(row):
            data=np.concatenate([r[i][0][j] for r in results])
            x,y,angle,radius=data.T
            order=np.argsort(angle)[::-1]
            ax.scatter(x[order],y[order],c=np.maximum(1.,angle[order]),s=4,
                       norm=norm,cmap='cividis',alpha=.66,linewidths=0)
            for meters,label in ((10,'10 m'),(50,'50 m'),(1000,'1 km'),
                                 (10000,'10 km'),(100000,'100 km')):
                rad=np.log10(meters)
                key=meters==50
                ax.add_patch(plt.Circle((0,0),rad,fill=False,ls='--',
                                        lw=1.15 if key else .75,color='.22' if key else '.56'))
                ax.text(rad/np.sqrt(2),-rad/np.sqrt(2),label,ha='center',va='top',
                        rotation=-45,fontsize=7,color='.2',bbox=dict(fc='white',ec='none',alpha=.8,pad=1))
            ax.plot(0,0,'k+',ms=12,mew=1.6)
            cover=np.mean([r[i][1][j] for r in results])
            print(f'{labels[i]} pass {j+1}: {cover:.2f}% within 50 m')
            ax.text(.025,.025,f'Within 50 m {cover:.1f}%   ·   Ground r95 {np.percentile(radius,95):,.0f} m',
                    transform=ax.transAxes,ha='left',va='bottom',fontsize=8,
                    bbox=dict(fc='white',ec='none',alpha=.91,pad=2))
            ax.set(aspect='equal',xlim=(-5.4,5.4),ylim=(-5.4,5.4),
                   title=f'{labels[i]} · Pass {j+1}')
            ax.grid(alpha=.16)
    for ax in axes[-1]:
        ax.set_xlabel('Log radius, east positive')
    for ax in axes[:,0]:
        ax.set_ylabel('Log radius, north positive')
    title = 'Truth feedback' if args.truth else 'Estimated feedback' if lab10 else 'Low-elevation intercept'
    setup = ('Separated maneuver schedule · truth attitude and angular rate' if args.truth
             else 'Separated calibration · 5 s QRAUKF output window with 2.5 s decay')
    fig.suptitle(f'{title} · {RUNS} matched seeds\n'
                 f'{setup}')
    fig.colorbar(matplotlib.cm.ScalarMappable(norm=norm,cmap='cividis'),ax=axes,
                 label='True pointing error [arcsec]',extend='both',shrink=.85)
    name = 'fig_pointing_map_ground_log_current_best'
    if lab10:
        name += '_vs_lab10'
    if args.truth:
        name += '_truth'
    fig.savefig(PROJECT/'Report/Figures'/f'{name}.png',dpi=180)
    plt.close(fig)


if __name__=='__main__':
    main()
