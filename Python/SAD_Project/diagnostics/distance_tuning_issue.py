"""Diagnose the truth-CMA distance controller's pass-2 tail."""
import json, os, sys
import numpy as np
sys.path.insert(0,os.path.join(os.path.dirname(__file__),'..','..'))
sys.path.insert(0,os.path.join(os.path.dirname(__file__),'..','python'))
import sad_py
import SAD_Project.optimization.pointing_map as PM
from SAD_Project.optimization.objective import build_batch_params
from SAD_Project.optimization.params import PARAM_NAMES
ROOT=os.path.join(os.path.dirname(__file__),'..'); SEED=990000; RUNS=6

def load(tag):
 p=os.path.join(ROOT,'results_opt',f'opt_result_truth_{tag}.json'); d=json.load(open(p)); return np.array([d['params'][n] for n in PARAM_NAMES],float),d['params']

def run(tag):
 th,par=load(tag); rows={0:[],1:[]}
 for k in range(RUNS):
  bp,_=build_batch_params(th,disperse=True,timing=False,estimator=False,point_error_mode=1 if tag=='distance' else 0)
  bp.track_dt=0.2; bp.ctrl_use_est=False; bp.att_ukf=False; bp.est_qraukf=False; bp.record_history=True
  r=sad_py.run_mission_batch(1,SEED+k,bp)
  t=np.array(r['hist_t']); q=np.array(r['hist_q']).reshape(-1,4); rv=np.array(r['hist_r']).reshape(-1,3)
  vis=np.array(r['hist_point_vis'])>0.5; raw=np.array(r['hist_point_raw_ang_deg']); lab,_=PM.passes(t,vis)
  tau=np.array(r['hist_tau_cmd']).reshape(-1,3); w=np.array(r['hist_w']).reshape(-1,3)
  for i in np.flatnonzero(vis&(raw<=1.0)):
   if PM.target_elevation_deg(t[i],rv[i])<=0: continue
   g=PM.ground_pointing(t[i],rv[i],PM.body_x(q[i]),floor_deg=1.0)
   if not g['valid']: continue
   # distance error scale J/J0, clipped 0.2..5
   lat=np.radians(PM.C.EARTH_TARGET_LAT_DEG); lon=np.radians(PM.C.EARTH_TARGET_LON_DEG)
   T=PM.target_ecef(); thh=PM.OMEGA_E*t[i]; ct,st=np.cos(thh),np.sin(thh)
   R=np.array([[ct,-st,0],[st,ct,0],[0,0,1]]); p=R@T; los=p-rv[i]; rng=np.linalg.norm(los); n=R@(T/np.linalg.norm(T))
   inc=max(float(n@(los/rng)),0.2); J0=rng/inc
   J=g['ground_distance_m']/max(g['angle_rad'],1e-9)
   scale=min(max(J/J0,0.2),5.0)
   rows[lab[i]].append({'t':float(t[i]),'el':float(PM.target_elevation_deg(t[i],rv[i])),
     'cross':float(g['ground_cross_m']),'inplane':float(g['ground_inplane_m']),
     'dist':float(g['ground_distance_m']),'scale':float(scale),
     'tau':float(np.linalg.norm(tau[i])),'rate':float(np.linalg.norm(w[i])),
     'raw':float(raw[i])})
 return par,rows

def stats(rows):
 a=np.asarray([[z['cross'],z['inplane'],z['dist'],z['scale'],z['tau'],z['rate'],z['el']] for z in rows])
 return {'n':len(rows),'cross_p50':float(np.percentile(np.abs(a[:,0]),50)),'cross_p95':float(np.percentile(np.abs(a[:,0]),95.5)),
  'inplane_p50':float(np.percentile(np.abs(a[:,1]),50)),'inplane_p95':float(np.percentile(np.abs(a[:,1]),95.5)),
  'dist_p50':float(np.percentile(a[:,2],50)),'dist_p95':float(np.percentile(a[:,2],95.5)),
  'scale_p50':float(np.median(a[:,3])),'scale_p95':float(np.percentile(a[:,3],95)),
  'tau_p95':float(np.percentile(a[:,4],95.5)),'rate_p95':float(np.percentile(a[:,5],95.5)),
  'sat_frac':float(np.mean(a[:,4]>=0.099)),'el_p50':float(np.median(a[:,6]))}

def main():
 out={'runs':RUNS,'cases':{}}
 for tag in ('angle','distance'):
  par,rows=run(tag); cases={}
  for pr in (0,1): cases[f'pass{pr+1}']=stats(rows[pr])
  # pass2 tail intervals for distance
  tail=[]
  if tag=='distance':
   for k,prrows in enumerate([]): pass
   # pooled tail intervals by time across runs requires run identity; use all pass2 samples in time order per run not stored; list top samples
   z=sorted(rows[1],key=lambda q:q['dist'],reverse=True)[:15]
   tail=[{key:round(v,3) for key,v in q.items()} for q in z]
  out['cases'][tag]={'params':{k:float(par[k]) for k in PARAM_NAMES},
                     'stats':cases,'pass2_tail_samples':tail}
 print(json.dumps(out,indent=2))
if __name__=='__main__': main()
