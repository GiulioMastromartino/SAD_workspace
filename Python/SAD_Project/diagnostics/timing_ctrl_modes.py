"""Timing A/B/C: ctrl_est off/on and estimator off, full mission batch."""
import json, os, sys, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
sys.path.insert(0,os.path.join(os.path.dirname(__file__),'..','..'))
sys.path.insert(0,os.path.join(os.path.dirname(__file__),'..','python'))
from SAD_Project.optimization import bank_optimizer as B

BANK=os.path.join(os.path.dirname(__file__),'..','results_opt','bank_result_bank4_twohead_v2.json')
SEED=990000; RUNS=10; WORKERS=4
SLOTS=('QraUkf','StarTracker','QuatPD','Dynamics','Mission','Alloc')

def theta():
 d=json.load(open(BANK)); return np.array([d['params'][n] for n in B.BP.space(4)[0]],float)

def make_bp(mode):
 bp=B._bp(theta(),4,True)
 bp.track_dt=0.2; bp.ctrl_use_est=(mode=='est'); bp.ctrl_predict=False
 bp.imu_model=2; bp.star_tracker_model=2; bp.st_mount_cant_deg=53.5; bp.st_mount_azim_deg=145.
 bp.st_secondary=2; bp.st2_mount_cant_deg=100.; bp.st2_mount_azim_deg=180.
 bp.qraukf_n_st_heads=2; bp.est_bank_n=1 if mode!='noest' else 1
 bp.point_roll_avoid=True; bp.point_roll_max_deg=90.; bp.point_roll_rate_deg_s=2.
 bp.maneuver_t0_s=0.; bp.maneuver_t2_s=0.; bp.record_history=False
 bp.lqg_ordering=(mode=='est')
 if mode=='noest':
  bp.att_ukf=False; bp.est_qraukf=False
 else:
  bp.att_ukf=True; bp.est_qraukf=True
 bp.timing=True
 return bp

def worker(task):
 name,start,n,seed=task
 import sad_py
 bp=make_bp(name); bp.run_offset=start
 r=sad_py.run_mission_batch(n,seed,bp)
 t=r['timing']
 return name,start,n,{k:np.asarray(v).tolist() for k,v in t['ns'].items()},t['run_ms'],t['batch_ms']

def main():
 tasks=[]
 for name in ('open','est','noest'):
  for start in range(0,RUNS,5):
   tasks.append((name,start,min(5,RUNS-start),SEED))
 t0=time.perf_counter()
 with ProcessPoolExecutor(max_workers=WORKERS) as pool:
  parts=list(pool.map(worker,tasks))
 wall=time.perf_counter()-t0
 out={'runs':RUNS,'workers':WORKERS,'wall_s':wall,'runs_per_s':sum(p[2] for p in parts)/wall,'cases':{}}
 for name in ('open','est','noest'):
  ps=[p for p in parts if p[0]==name]
  ns={k:np.sum([p[3][k] for p in ps]) for k in ps[0][3]}
  run_ms=np.concatenate([np.asarray(p[4]) for p in ps])
  wall_case=sum(p[5] for p in ps)/1000.0
  n=sum(p[2] for p in ps)
  total_ns=sum(ns.values())
  out['cases'][name]={
   'runs':n,'case_wall_s':wall_case,'runs_per_s':n/wall_case,
   'mean_run_ms':float(np.mean(run_ms)),'p50_run_ms':float(np.median(run_ms)),
   'qraukf_ms_per_run':ns.get('QraUkf',0)/n/1e6,
   'startracker_ms_per_run':ns.get('StarTracker',0)/n/1e6,
   'quatpd_ms_per_run':ns.get('QuatPD',0)/n/1e6,
   'dynamics_ms_per_run':ns.get('Dynamics',0)/n/1e6,
   'alloc_ms_per_run':ns.get('Alloc',0)/n/1e6,
   'qraukf_share_measured':ns.get('QraUkf',0)/max(1,total_ns),
   'qraukf_share_wall':ns.get('QraUkf',0)/max(1,wall_case*1e9),
  }
 print(json.dumps(out,indent=2))

if __name__=='__main__': main()
