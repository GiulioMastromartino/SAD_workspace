from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json
import numpy as np
from SAD_Project.diagnostics.compare_optical_throughput_bands import PROJECT
from SAD_Project.diagnostics.validate_inertia_torque_pointing import SEPARATED_OFFSETS,run_case
from SAD_Project.diagnostics.validate_qraukf_attitude_window import feedback_errors,SEED,RUNS
from SAD_Project.diagnostics.validate_disturbance_rejection_mc import interval
CASES={
'raw': (0.,False,1.,1.,25.,10.),
'five_original': (5.,False,1.,1.,25.,10.),
'five_consistent': (5.,True,1.,1.,25.,10.),
'tight_capture': (5.,True,1.,1.,5.,2.),
'zero_capture': (5.,True,1.,1.,0.,0.),
'longer_prediction': (5.,True,1.3,.65,5.,2.),
'shorter_prediction': (5.,True,.75,.4,5.,2.),
}
def job(args):
  seed,n,key=args
  win,rate,high,low,rc,lc=CASES[key]
  metrics=[]
  def audit(h,p):metrics.extend(feedback_errors(h,p))
  r=run_case(n,True,seed=seed,coast_offsets=SEPARATED_OFFSETS,
             audit=True,audit_history=audit,attitude_window_s=win,attitude_window_rate=rate,
             intercept=dict(intercept_horizon_s=high,intercept_low_horizon_s=low,
                            intercept_capture_m=rc,intercept_low_capture_m=lc))
  return dict(metrics=metrics,coverage=r['ground_50m_coverage_pct'],tb=r['pass_tb'],status=r['status'])
def summary(v):
  base=np.array([r['coverage'] for r in v['raw']])
  rows={}
  for k,rr in v.items():
    c=np.array([a['coverage'] for a in rr])
    pb=np.sum([[[[x['samples'],x['within_50m']] for x in m['visible_elevation_bins']]
                 for m in a['metrics']] for a in rr],axis=0)
    rows[k]=dict(coverage=c.mean(axis=0).tolist(),
                 coverage_delta=[interval(d) for d in (c-base).T],
                 coverage_elevation_pct=(100*np.divide(pb[:,:,1],pb[:,:,0],out=np.zeros((2,3)),where=pb[:,:,0]!=0)).tolist(),
                 estimate_rms=np.mean([[m['inplane_rms_arcsec'] for m in a['metrics']] for a in rr],axis=0).tolist(),
                 true_rms=np.mean([[m['pointing_inplane_rms_arcsec'] for m in a['metrics']] for a in rr],axis=0).tolist(),
                 tb=np.mean([a['tb'] for a in rr],axis=0).tolist())
  return rows
if __name__=='__main__':
  with ProcessPoolExecutor(max_workers=8) as pool:
    trained=list(pool.map(job,product([SEED],range(RUNS),CASES)))
    tr={k:trained[i::len(CASES)] for i,k in enumerate(CASES)}
    st=summary(tr)
    eligible=tuple(CASES)[2:]
    pick=max(eligible,key=lambda a:sum(st[a]['coverage']))
    print('Training',json.dumps(st),'selected',pick,flush=True)
    keys=tuple(dict.fromkeys(('raw','five_original','five_consistent',pick)))
    validated=list(pool.map(job,product([998100],range(RUNS),keys)))
  val={k:validated[i::len(keys)] for i,k in enumerate(keys)}
  result=dict(selection=pick,settings=CASES,training_seed=SEED,validation_seed=998100,runs=RUNS,
              training=st,validation=summary(val),per_seed=val)
  print(json.dumps(result['validation'],indent=2))
  (PROJECT/'Python/SAD_Project/results_diagnostics/smoothed_intercept_sweep_12_mc.json').write_text(
    json.dumps(result,indent=2,allow_nan=False)+'\n')
