"""Ground tracking map for the two truth-only CMA-tuned PID configs."""
import argparse, json, os, shutil, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0,os.path.join(os.path.dirname(__file__),'..','..'))
sys.path.insert(0,os.path.join(os.path.dirname(__file__),'..','python'))
import sad_py
import SAD_Project.optimization.pointing_map as PM
from SAD_Project.optimization.objective import build_batch_params
from SAD_Project.optimization.params import PARAM_NAMES
ROOT=os.path.join(os.path.dirname(__file__),'..')
RESULTS_OUT=os.path.join(ROOT,'results_diagnostics','target_frame','tuned_truth_ground.png')
REPORT_OUT=os.path.join(ROOT,'..','..','Report','Figures','fig_truth_cma_angle_distance_ground.png')
DEFAULT_ANGLE=os.path.join(ROOT,'results_opt','opt_result_truth_angle.json')
DEFAULT_DISTANCE=os.path.join(ROOT,'results_opt','opt_result_truth_ground_distance.json')
SEED=990000; RUNS=6
lat0=float(PM.C.EARTH_TARGET_LAT_DEG); lon0=float(PM.C.EARTH_TARGET_LON_DEG)

def theta(p):
 d=json.load(open(p))['params']; return np.array([d[n] for n in PARAM_NAMES],float)
def collect(path,mode):
 acc={(pr):([],[],[]) for pr in (0,1)}
 for k in range(RUNS):
  bp,_=build_batch_params(theta(path),disperse=True,timing=False,estimator=False,point_error_mode=mode)
  bp.track_dt=0.2; bp.ctrl_use_est=False; bp.att_ukf=False; bp.est_qraukf=False; bp.record_history=True
  r=sad_py.run_mission_batch(1,SEED+k,bp)
  t=np.array(r['hist_t']); q=np.array(r['hist_q']).reshape(-1,4); rv=np.array(r['hist_r']).reshape(-1,3)
  vis=np.array(r['hist_point_vis'])>0.5; raw=np.array(r['hist_point_raw_ang_deg'])
  lab,_=PM.passes(t,vis)
  for i in np.flatnonzero(vis&(raw<=1.0)):
   if PM.target_elevation_deg(t[i],rv[i])<=0: continue
   g=PM.ground_pointing(t[i],rv[i],PM.body_x(q[i]),floor_deg=1.0)
   if not g['valid']: continue
   p=g['hit_ecef']; la,lo=PM.geodetic(p); e,n=PM.enu_km(lat0,lon0,la,lo)
   rho=np.hypot(e,n)*1e3; az=np.arctan2(n,e); ang=np.degrees(g['angle_rad'])*3600
   acc[lab[i]][0].append(rho); acc[lab[i]][1].append(az); acc[lab[i]][2].append(ang)
 return acc
def main():
 global SEED, RUNS
 ap=argparse.ArgumentParser()
 ap.add_argument('--angle', default=DEFAULT_ANGLE)
 ap.add_argument('--distance', default=DEFAULT_DISTANCE)
 ap.add_argument('--out', default=REPORT_OUT)
 ap.add_argument('--runs', type=int, default=RUNS)
 ap.add_argument('--seed', type=int, default=SEED)
 a=ap.parse_args(); RUNS=int(a.runs); SEED=int(a.seed)
 cases=[('PID angle (truth CMA)',a.angle,0),
        ('PID distance (truth ground CMA)',a.distance,1)]
 data={name:collect(path,mode) for name,path,mode in cases}
 fig,axs=plt.subplots(2,2,figsize=(10.6,9.2),constrained_layout=True)
 for pr in (0,1):
  for j,(name,_,_) in enumerate(cases):
   ax=axs[pr,j]; rho,az,ang=data[name][pr]
   rho=np.maximum(np.array(rho),1.0); az=np.array(az); ang=np.array(ang)
   if len(rho):
    sc=ax.scatter(np.log10(rho)*np.cos(az),np.log10(rho)*np.sin(az),c=ang,s=4,
                  cmap='viridis',alpha=.55,linewidths=0,
                  norm=matplotlib.colors.LogNorm(vmin=max(1,ang.min()),vmax=max(2,ang.max())))
    fig.colorbar(sc,ax=ax,pad=.015,fraction=.045,label='pointing error [arcsec]')
    for rm,txt in ((1,'1 m'),(10,'10 m'),(100,'100 m'),(1e3,'1 km'),(1e4,'10 km'),(1e5,'100 km')):
     rr=np.log10(rm); ax.add_patch(plt.Circle((0,0),rr,fill=False,lw=.8,ls='--',color='#888'))
     ax.annotate(txt,(rr*.71,-rr*.71),fontsize=7,color='#555',rotation=-45,ha='center',va='top')
    ax.annotate(f'p50 {np.median(ang):.0f}"  gp50 {np.median(rho):.0f} m\nr68 {np.percentile(rho,68.3):.0f} m  r95 {np.percentile(rho,95.5):.0f} m',
                (.02,.02),xycoords='axes fraction',fontsize=7.5,va='bottom',bbox=dict(fc='white',ec='none',alpha=.85,pad=2))
    lim=min(5.4,max(2.5,np.log10(np.percentile(rho,99.5))+.4))
   else: lim=5.0
   ax.plot(0,0,marker='+',ms=13,mew=1.8,color='k'); ax.set_aspect('equal'); ax.set_xlim(-lim,lim); ax.set_ylim(-lim,lim); ax.grid(alpha=.18)
   ax.set_title(f'{name} — pass {pr+1}'); 
   if pr==1: ax.set_xlabel('log radius, east positive')
   if j==0: ax.set_ylabel('log radius, north positive')
 fig.suptitle('Truth-only CMA-tuned PID: ground offset from target, LOG radial axis\n6 runs, 0.2 s, no estimator, validity el>0/ray hit',fontsize=11)
 os.makedirs(os.path.dirname(a.out),exist_ok=True)
 fig.savefig(a.out,dpi=160,bbox_inches='tight')
 os.makedirs(os.path.dirname(RESULTS_OUT),exist_ok=True)
 shutil.copyfile(a.out,RESULTS_OUT)
 print('written',a.out); print('copied',RESULTS_OUT)
if __name__=='__main__': main()
