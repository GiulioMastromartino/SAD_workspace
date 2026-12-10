"""CDF/PDF of truth-controlled ground error, both passes and variants."""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','..'))
sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','python'))
import SAD_Project.optimization.pointing_map as PM
from SAD_Project.optimization import bank_optimizer as B
ROOT=os.path.join(os.path.dirname(os.path.abspath(__file__)),'..')
OUT=os.path.join(ROOT,'results_diagnostics','target_frame','distributions')
BANK=os.path.join(ROOT,'results_opt','bank_result_bank4_twohead_v2.json')
SEED=990000; RUNS=6
CASES=[('PID angle (truth)',0),('PID distance (truth)',1)]

def theta():
 d=json.load(open(BANK)); return np.array([d['params'][n] for n in B.BP.space(4)[0]],float)
def collect(mode):
 bins={0:{'total':[],'cross':[],'inplane':[]},1:{'total':[],'cross':[],'inplane':[]}}
 for k in range(RUNS):
  t,q,rv,vis,keep=PM.run(theta(),dt=0.2,seed=SEED+k,ctrl_est=False,two=True,imu=2,maneuver_t0=600.,maneuver_t2=6840.,roll=True,variant='imu',error_mode=mode)
  lab,_=PM.passes(t,vis)
  for i in np.flatnonzero(keep):
   if PM.target_elevation_deg(t[i],rv[i])<=0: continue
   g=PM.ground_pointing(t[i],rv[i],PM.body_x(q[i]),floor_deg=1.0)
   if not g['valid']: continue
   pr=lab[i]
   bins[pr]['total'].append(g['ground_distance_m'])
   bins[pr]['cross'].append(abs(g['ground_cross_m']))
   bins[pr]['inplane'].append(abs(g['ground_inplane_m']))
 return {pr:{k:np.asarray(v) for k,v in d.items()} for pr,d in bins.items()}

def cdf(x):
 x=np.sort(np.asarray(x)); return x,np.arange(1,len(x)+1)/len(x)
def pct(x,q): return float(np.percentile(x,q))
def main():
 os.makedirs(OUT,exist_ok=True)
 data={name:collect(mode) for name,mode in CASES}
 # CDF 2x2: rows pass, columns variant; total/cross/inplane
 fig,axs=plt.subplots(2,2,figsize=(11,8.6),constrained_layout=True)
 cols={'cross':'#d9822b','inplane':'#2f7fc1','total':'#222222'}
 for pr in (0,1):
  for j,(name,_) in enumerate(CASES):
   ax=axs[pr,j]; d=data[name][pr]
   for key in ('cross','inplane','total'):
    x,y=cdf(d[key]); ax.plot(np.maximum(x,1e-3),y,color=cols[key],lw=1.5,
        label=key if pr==0 and j==0 else None)
   ax.set_xscale('log'); ax.set_xlim(1,1e7); ax.set_ylim(0,1.01)
   ax.grid(alpha=.25); ax.set_title(f'{name} — pass {pr+1}')
   ax.set_xlabel('ground error [m]'); ax.set_ylabel('CDF')
   ax.axhline(.5,color='gray',ls=':',lw=.8); ax.axhline(.955,color='gray',ls=':',lw=.8)
   p50=pct(d['total'],50); p95=pct(d['total'],95.5)
   ax.text(.98,.05,f'p50 {p50:.0f} m\np95 {p95:.0f} m',transform=ax.transAxes,ha='right',va='bottom',fontsize=8,bbox=dict(fc='white',ec='none',alpha=.8))
 handles,labels=axs[0,0].get_legend_handles_labels()
 fig.legend(handles,labels,loc='lower center',ncol=3,frameon=False,bbox_to_anchor=(.5,-0.02))
 fig.suptitle('Truth-controlled ground error CDF — 6 runs, validity el>0 / ray hit',y=1.03)
 fig.savefig(os.path.join(OUT,'cdf_truth_pid.png'),dpi=160,bbox_inches='tight'); plt.close(fig)
 # PDF histogram 2x2: rows pass, columns variant; total error log bins
 fig,axs=plt.subplots(2,2,figsize=(11,8.0),constrained_layout=True)
 bins=np.logspace(0,7,70)
 for pr in (0,1):
  for j,(name,_) in enumerate(CASES):
   ax=axs[pr,j]; d=data[name][pr]
   ax.hist(np.maximum(d['total'],1e-3),bins=bins,density=True,histtype='step',lw=1.6,color='#2f7fc1')
   ax.set_xscale('log'); ax.set_xlim(1,1e7); ax.grid(alpha=.25)
   ax.set_title(f'{name} — pass {pr+1}'); ax.set_xlabel('ground error [m]'); ax.set_ylabel('density [1/m]')
   ax.text(.98,.92,f'n={len(d["total"])}\np50 {pct(d["total"],50):.0f} m',transform=ax.transAxes,ha='right',va='top',fontsize=8)
 fig.suptitle('Truth-controlled ground error PDF — 6 runs, validity el>0 / ray hit',y=1.03)
 fig.savefig(os.path.join(OUT,'pdf_truth_pid.png'),dpi=160,bbox_inches='tight'); plt.close(fig)
 # summary json
 out={'seed':SEED,'runs':RUNS,'cases':{}}
 for name,_ in CASES:
  out['cases'][name]={}
  for pr in (0,1):
   d=data[name][pr]
   out['cases'][name][f'pass{pr+1}']={k:{'n':int(v.size),'p50':pct(v,50),'p95':pct(v,95.5),'mean':float(v.mean()),'max':float(v.max())} for k,v in d.items()}
 with open(os.path.join(OUT,'metrics.json'),'w') as f: json.dump(out,f,indent=2)
 np.savez_compressed(os.path.join(OUT,'samples.npz'),**{f'{name}_p{pr+1}_{k}':v for name,_ in CASES for pr in (0,1) for k,v in data[name][pr].items()})
 print(json.dumps(out,indent=2)); print('written',OUT)
if __name__=='__main__': main()
