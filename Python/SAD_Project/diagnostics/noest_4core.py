"""4-worker throughput: stage-0 config, estimator off, no timing."""
import json, os, sys, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
sys.path.insert(0,os.path.join(os.path.dirname(__file__),'..','..'))
sys.path.insert(0,os.path.join(os.path.dirname(__file__),'..','python'))
from SAD_Project.optimization.objective import build_batch_params
from SAD_Project.optimization.params import DEFAULTS as MD
from SAD_Project.optimization.qraukf_optimizer import apply_theta
from SAD_Project.optimization.qraukf_params import space
ROOT=os.path.join(os.path.dirname(__file__),'..')
VEC=os.path.join(ROOT,'results_opt','qraukf_result_hybrid_ff_ctrl0_2h.json')
SEED=990000; TOTAL=200; WORKERS=4

def make_bp():
 d=json.load(open(VEC))['params']; names,_,_=space('hybrid_ff'); th=np.array([d[n] for n in names],float)
 bp,_=build_batch_params(np.array(MD,float),disperse=True,timing=False,estimator=True)
 apply_theta(bp,th,'hybrid_ff',ctrl_use_est=False)
 bp.att_ukf=False; bp.est_qraukf=False
 bp.record_history=False; bp.timing=False; bp.track_dt=0.2; bp.star_tracker_model=3; bp.imu_model=2
 return bp
def worker(task):
 start,n,seed=task; import sad_py
 bp=make_bp(); bp.run_offset=start
 t0=time.perf_counter(); sad_py.run_mission_batch(n,seed,bp); return start,n,time.perf_counter()-t0
def main():
 chunk=TOTAL//WORKERS; tasks=[(i*chunk,chunk,SEED) for i in range(WORKERS)]
 t0=time.perf_counter()
 with ProcessPoolExecutor(max_workers=WORKERS) as pool: parts=list(pool.map(worker,tasks))
 wall=time.perf_counter()-t0
 print(json.dumps({'runs':TOTAL,'workers':WORKERS,'wall_s':wall,'runs_per_s':TOTAL/wall,'mean_run_ms':1000*wall*WORKERS/TOTAL,'parts':[(p[0],p[1],p[2]) for p in parts]},indent=2))
if __name__=='__main__': main()
