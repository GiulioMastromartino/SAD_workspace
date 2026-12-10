"""Diagnose identity-KPI samples with ground error > 1 m.

Prints elevation, slant range, ECEF ray-ellipsoid discriminant and intercept
distance at the known t~2624.5/8346.1 outliers and at every >1 m sample.
"""
import json, os, sys
import numpy as np
HERE=os.path.dirname(os.path.abspath(__file__)); ROOT=os.path.join(HERE,'..')
sys.path.insert(0,os.path.join(HERE,'..','..')); sys.path.insert(0,os.path.join(HERE,'..','python'))
import sad_py
import SAD_Project.optimization.pointing_map as PM
from SAD_Project.optimization import bank_optimizer as B
OUT=os.path.join(ROOT,'results_diagnostics','target_frame','identity_diag.json')

def run():
    b=json.load(open(os.path.join(ROOT,'results_opt','bank_result_bank4_twohead_v2.json')))
    th=np.array([b['params'][n] for n in B.BP.space(4)[0]],float)
    bp=B._bp(th,4,True); bp.track_dt=0.2; bp.ctrl_use_est=False; bp.ctrl_predict=False
    bp.att_ukf=False; bp.est_qraukf=False; bp.star_tracker_model=0; bp.imu_model=0
    bp.imu_noise_scale=0.; bp.st_noise_scale=0.; bp.st_bias_max=0.
    bp.point_roll_avoid=False; bp.maneuver_t0_s=0.; bp.maneuver_t2_s=0.
    bp.point_ground_cone_deg=1.; bp.identity_attitude=True; bp.record_history=True
    bp.point_mode=1; bp.earth_target_lon_deg=float(PM.C.EARTH_TARGET_LON_DEG)
    bp.earth_target_lat_deg=float(PM.C.EARTH_TARGET_LAT_DEG)
    return sad_py.run_mission_batch(1,990000,bp)

def ray(r_eci,d_eci,t):
    th=PM.OMEGA_E*t; ct,st=np.cos(th),np.sin(th)
    Rt=np.array([[ct,st,0],[-st,ct,0],[0,0,1]])
    r=Rt@r_eci; d=Rt@d_eci; d=d/np.linalg.norm(d)
    q=np.array([r[0]/PM.A_E,r[1]/PM.A_E,r[2]/PM.B_E])
    w=np.array([d[0]/PM.A_E,d[1]/PM.A_E,d[2]/PM.B_E])
    A=float(w@w); Bq=2*float(q@w); C=float(q@q)-1
    disc=Bq*Bq-4*A*C
    hit=None
    if disc>0 and A>0:
        tt=(-Bq-np.sqrt(disc))/(2*A)
        if tt>0: hit=r+tt*d
    return A,Bq,C,disc,hit

def elev(rv,t):
    lat=np.radians(PM.C.EARTH_TARGET_LAT_DEG); lon=np.radians(PM.C.EARTH_TARGET_LON_DEG)
    T=PM.target_ecef(); n=np.array([np.cos(lat)*np.cos(lon),np.cos(lat)*np.sin(lon),np.sin(lat)])
    th=PM.OMEGA_E*t; ct,st=np.cos(th),np.sin(th)
    p=np.array([ct*T[0]-st*T[1],st*T[0]+ct*T[1],T[2]])
    up=np.array([ct*n[0]-st*n[1],st*n[0]+ct*n[1],n[2]])
    d=rv-p; return float(np.degrees(np.arcsin(np.clip(d/np.linalg.norm(d)@up,-1,1)))), p

def main():
    r=run(); t=np.array(r['hist_t']); rv=np.array(r['hist_r']).reshape(-1,3)
    q=np.array(r['hist_q']).reshape(-1,4); h=np.array(r['hist_point_ground_m'])
    vis=np.array(r['hist_point_vis'])>0.5; raw=np.array(r['hist_point_raw_ang_deg'])
    rows=[]
    for i in np.flatnonzero(np.isfinite(h)):
        if h[i]<=1.0: continue
        el,p=elev(rv[i],t[i]); slant=float(np.linalg.norm(p-rv[i]))
        A,Bq,C,disc,hit=ray(rv[i],PM.body_x(q[i]),t[i])
        dist=float(np.linalg.norm(hit-p)) if hit is not None else None
        rows.append({'i':int(i),'t':float(t[i]),'ground_m':float(h[i]),
                     'el_deg':el,'slant_m':slant,'A':A,'B':Bq,'C':C,
                     'disc':float(disc),'hit':bool(hit is not None),
                     'intercept_target_m':dist,'vis':bool(vis[i]),
                     'raw_ang_deg':float(raw[i])})
    # nearby known outliers
    known=[]
    for tc in (2624.5,8346.1):
        for z in rows:
            if abs(z['t']-tc)<=0.6: known.append(z)
    bad=[z for z in rows if z['el_deg']<=0.0 or not z['hit']]
    out={'n_finite':int(np.isfinite(h).sum()),'n_gt1m':len(rows),
         'n_el_le0_or_miss':len(bad),
         'fraction_gt1m':len(rows)/max(1,int(np.isfinite(h).sum())),
         'fraction_invalid_of_gt1m':len(bad)/max(1,len(rows)),
         'known':known,'all_gt1m':rows[:200]}
    os.makedirs(os.path.dirname(OUT),exist_ok=True)
    json.dump(out,open(OUT,'w'),indent=2)
    print('n_finite',out['n_finite'],'n_gt1m',len(rows),'invalid',len(bad),'fraction invalid',out['fraction_invalid_of_gt1m'])
    print('known:')
    for z in known: print(z)
    print('first 20 gt1m:')
    for z in rows[:20]: print(z)
    print('written',OUT)
if __name__=='__main__': main()
