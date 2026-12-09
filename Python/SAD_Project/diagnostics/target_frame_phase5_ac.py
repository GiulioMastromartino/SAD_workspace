"""Phase 5 A/C: covariance-aware precision window on the best scalar arm."""
from __future__ import annotations
import argparse, json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, '..')
sys.path.insert(0, os.path.join(HERE, '..', '..'))
sys.path.insert(0, os.path.join(HERE, '..', 'python'))
import sad_py
import SAD_Project.optimization.pointing_map as PM
from SAD_Project.optimization import bank_optimizer as B
BANK = os.path.join(ROOT, 'results_opt', 'bank_result_bank4_twohead_v2.json')
OUT = os.path.join(ROOT, 'results_diagnostics', 'target_frame', 'phase5')
SEED = 990000; RUNS = 6; REQ = (50., 100., 200.)

def theta():
    d = json.load(open(BANK)); return np.array([d['params'][n] for n in B.BP.space(4)[0]], float)

def bp(mode):
    x = B._bp(theta(), 4, True)
    x.track_dt=0.2; x.ctrl_use_est=False; x.ctrl_predict=False; x.imu_model=2
    x.star_tracker_model=2; x.st_mount_cant_deg=53.5; x.st_mount_azim_deg=145.
    x.st_secondary=2; x.st2_mount_cant_deg=100.; x.st2_mount_azim_deg=180.
    x.qraukf_n_st_heads=2; x.est_bank_n=4; x.point_roll_avoid=True
    x.point_roll_max_deg=90.; x.point_roll_rate_deg_s=2.
    x.maneuver_t0_s=600.; x.maneuver_t2_s=6840.; x.point_ground_cone_deg=1.
    x.point_error_mode=mode; x.record_history=True
    return x

def geometry(t, rv, q, vis, ang):
    lat=np.radians(PM.C.EARTH_TARGET_LAT_DEG); lon=np.radians(PM.C.EARTH_TARGET_LON_DEG)
    T=PM.target_ecef(); n0=np.array([np.cos(lat)*np.cos(lon),np.cos(lat)*np.sin(lon),np.sin(lat)])
    sig_c=np.radians(0.5667/3600.); sig_b=np.radians(1.4/3600.)
    Cb=(sig_c**2+sig_b**2)*np.eye(3)
    g=[]; el=[]; sc=[]; si=[]; tt=[]; lab=[]
    lab_all,wins=PM.passes(t,vis)
    for i in np.flatnonzero(vis & (ang<=1.0)):
        gp=PM.ground_pointing(t[i],rv[i],PM.body_x(q[i]),floor_deg=1.0)
        if not gp['valid']: continue
        g.append(gp['ground_distance_m'])
        sc.append(np.sqrt(gp['J'][0]@Cb@gp['J'][0]))
        si.append(np.sqrt(gp['J'][1]@Cb@gp['J'][1]))
        th=PM.OMEGA_E*t[i]; ct,st=np.cos(th),np.sin(th)
        p=np.array([ct*T[0]-st*T[1],st*T[0]+ct*T[1],T[2]])
        up=np.array([ct*n0[0]-st*n0[1],st*n0[0]+ct*n0[1],n0[2]])
        d=rv[i]-p; el.append(np.degrees(np.arcsin(np.clip(d/np.linalg.norm(d)@up,-1,1))))
        tt.append(t[i]); lab.append(lab_all[i])
    return np.array(g),np.array(el),np.array(sc),np.array(si),np.array(tt),np.array(lab)

def window(el,sc,si,req,factor,floor):
    ok=(el>=floor)&(sc<=req/factor)&(si<=req/factor)
    best=(0,0); cur=None
    for i,v in enumerate(ok):
        if v and cur is None: cur=i
        if (not v or i==len(ok)-1) and cur is not None:
            end=i if (v and i==len(ok)-1) else i-1
            if end-cur>best[1]-best[0]: best=(cur,end+1)
            cur=None
    return best,ok

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--p95-to-sigma',type=float,default=1.96)
    ap.add_argument('--min-elevation',type=float,default=0.0); ap.add_argument('--out',default=OUT)
    a=ap.parse_args(); os.makedirs(a.out,exist_ok=True)
    runs={}
    for name,mode in [('scalar_angle',0),('scalar_distance',1)]:
        rr=[]
        for k in range(RUNS):
            r=sad_py.run_mission_batch(1,SEED+k,bp(mode))
            t=np.array(r['hist_t']); rv=np.array(r['hist_r']).reshape(-1,3); q=np.array(r['hist_q']).reshape(-1,4)
            vis=np.array(r['hist_point_vis'])>0.5; ang=np.array(r['hist_point_raw_ang_deg'])
            g,el,sc,si,tt,lab=geometry(t,rv,q,vis,ang)
            rr.append({'g':g,'el':el,'sc':sc,'si':si,'t':tt,'lab':lab})
        runs[name]=rr
    out={'branch':'feat/target-frame-pointing','phase':5,'seed':SEED,'runs':RUNS,
         'p95_to_sigma':a.p95_to_sigma,'requirements_m':list(REQ),'passes':{}}
    for pr in range(2):
        pname=f'pass{pr+1}'
        # best scalar per pass by A p95
        stats={}
        for name in runs:
            allg=np.concatenate([x['g'][x['lab']==pr] for x in runs[name]])
            stats[name]=float(np.percentile(allg,95.5))
        best=min(stats,key=stats.get)
        rec={'best_scalar':best,'baseline_p95_m':stats[best],'requirements':{}}
        for req in REQ:
            A=[]; C=[]; cov=[]; dur=[]; nwin=0; ntot=0
            for x in runs[best]:
                g=x['g'][x['lab']==pr]; el=x['el'][x['lab']==pr]
                sc=x['sc'][x['lab']==pr]; si=x['si'][x['lab']==pr]; tt=x['t'][x['lab']==pr]
                if not len(g): continue
                (lo,hi),ok=window(el,sc,si,req,a.p95_to_sigma,a.min_elevation)
                A.extend(g.tolist()); ntot+=len(g); nwin+=hi-lo
                if hi>lo:
                    C.extend(g[lo:hi].tolist()); cov.append((hi-lo)/len(g)); dur.append(tt[hi-1]-tt[lo])
                else:
                    cov.append(0.); dur.append(0.)
            A=np.array(A); C=np.array(C)
            rec['requirements'][f'{req:g}m']={
                'coverage_fraction':float(np.mean(cov)) if cov else 0.,
                'window_duration_mean_s':float(np.mean(dur)) if dur else 0.,
                'A_p50_m':float(np.percentile(A,50)),'A_p95_m':float(np.percentile(A,95.5)),
                'C_p50_m':float(np.percentile(C,50)) if C.size else float('nan'),
                'C_p95_m':float(np.percentile(C,95.5)) if C.size else float('nan'),
                'window_samples_total':int(nwin),'samples_total':int(ntot)}
        out['passes'][pname]=rec
    with open(os.path.join(a.out,'metrics.json'),'w') as f: json.dump(out,f,indent=2)
    print(json.dumps(out,indent=2)); print('written:',a.out)
if __name__=='__main__': main()
