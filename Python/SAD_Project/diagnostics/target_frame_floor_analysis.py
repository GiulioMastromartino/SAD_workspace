"""Truth-floor, in-loop, latency and elevation-floor analysis.

No controller tuning.  Runs the fixed scalar-distance config, reports:
- ENU vs target-tangent metric on identical samples;
- truth-controlled per-axis floor by elevation and LOS rate;
- in-loop estimator/J error, predicted sigma, NIS/NEES by elevation;
- cross-LOS error against LOS rate/acceleration;
- pass-2 el>=5 ablations (latency, perfect gyro/tracker, truth control);
- an empirical per-bin window and its observed in-loop result.

Every table is emitted with and without a 2 deg elevation floor.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, '..')
sys.path.insert(0, os.path.join(HERE, '..', '..'))
sys.path.insert(0, os.path.join(HERE, '..', 'python'))

import sad_py
import SAD_Project.optimization.pointing_map as PM
from SAD_Project.optimization import bank_optimizer as B

BANK = os.path.join(ROOT, 'results_opt', 'bank_result_bank4_twohead_v2.json')
OUT = os.path.join(ROOT, 'results_diagnostics', 'target_frame', 'floor_analysis')
SEED = 990000
RUNS = 6
REQ = (50.0, 100.0, 200.0)
EL_BINS = (0.0, 2.0, 5.0, 10.0, 15.0, 20.0, 30.0, 90.0)
RATE_BINS = (0.0, 1e-3, 1.5e-3, 2e-3, 2.5e-3, 3e-3, 4e-3, 5e-3, 1e-2, 5e-2)
ACC_BINS = (0.0, 5e-6, 1e-5, 2e-5, 5e-5, 1e-4, 2e-4, 5e-4, 1e-3, 5e-3)


def _theta():
    d = json.load(open(BANK))
    return np.array([d['params'][n] for n in B.BP.space(4)[0]], float)


def _bp():
    bp = B._bp(_theta(), 4, True)
    bp.track_dt = 0.2
    bp.ctrl_use_est = True
    bp.ctrl_predict = False
    bp.imu_model = 2
    bp.star_tracker_model = 2
    bp.st_mount_cant_deg = 53.5
    bp.st_mount_azim_deg = 145.0
    bp.st_secondary = 2
    bp.st2_mount_cant_deg = 100.0
    bp.st2_mount_azim_deg = 180.0
    bp.qraukf_n_st_heads = 2
    bp.est_bank_n = 4
    bp.point_roll_avoid = True
    bp.point_roll_max_deg = 90.0
    bp.point_roll_rate_deg_s = 2.0
    bp.maneuver_t0_s = 600.0
    bp.maneuver_t2_s = 6840.0
    bp.point_ground_cone_deg = 1.0
    bp.point_error_mode = 1
    bp.record_history = True
    bp.record_filter_diag = True
    return bp


def _enu(p, lat0, lon0):
    la, lo = PM.geodetic(p)
    e, n = PM.enu_km(lat0, lon0, la, lo)
    return float(np.hypot(e, n) * 1e3)


def _elev(t, rv):
    lat = np.radians(PM.C.EARTH_TARGET_LAT_DEG)
    lon = np.radians(PM.C.EARTH_TARGET_LON_DEG)
    T = PM.target_ecef()
    n = np.array([np.cos(lat)*np.cos(lon), np.cos(lat)*np.sin(lon), np.sin(lat)])
    th = PM.OMEGA_E * t; ct, st = np.cos(th), np.sin(th)
    p = np.array([ct*T[0]-st*T[1], st*T[0]+ct*T[1], T[2]])
    up = np.array([ct*n[0]-st*n[1], st*n[0]+ct*n[1], n[2]])
    d = rv - p
    return np.degrees(np.arcsin(np.clip(d/np.linalg.norm(d) @ up, -1, 1)))


def _los_rate_acc(t, rv):
    los = PM.los_unit(t, rv)
    d1 = np.gradient(los, t, axis=0)
    r = np.linalg.norm(d1, axis=1)
    d2 = np.gradient(d1, t, axis=0)
    a = np.linalg.norm(d2, axis=1)
    return r, a


def _truth_data(mode=1):
    runs = []
    for k in range(RUNS):
        t, q, rv, vis, keep = PM.run(
            _theta(), dt=0.2, seed=SEED+k, ctrl_est=False, two=True, imu=2,
            maneuver_t0=600.0, maneuver_t2=6840.0, roll=True,
            variant='imu', error_mode=mode)
        lab, _ = PM.passes(t, vis)
        rate, acc = _los_rate_acc(t, rv)
        rows = []
        for i in np.flatnonzero(keep):
            g = PM.ground_pointing(t[i], rv[i], PM.body_x(q[i]), floor_deg=1.0)
            if not g['valid']:
                continue
            p = PM.ellipsoid_hit(rv[i], PM.body_x(q[i]))
            enu = float('nan')
            if p is not None:
                thh = PM.OMEGA_E*t[i]; ct, st = np.cos(thh), np.sin(thh)
                pe = np.array([ct*p[0]+st*p[1], -st*p[0]+ct*p[1], p[2]])
                enu = _enu(pe, PM.C.EARTH_TARGET_LAT_DEG, PM.C.EARTH_TARGET_LON_DEG)
            rows.append((lab[i], t[i], _elev(t[i], rv[i]), rate[i], acc[i],
                         g['ground_cross_m'], g['ground_inplane_m'],
                         enu, g['ground_distance_m']))
        runs.append(np.array(rows))
    return runs


def _inloop_data(mode=1):
    runs = []
    for k in range(RUNS):
        bp = _bp(); bp.point_error_mode = mode
        r = sad_py.run_mission_batch(1, SEED+k, bp)
        t = np.array(r['hist_t']); rv = np.array(r['hist_r']).reshape(-1,3)
        q = np.array(r['hist_q']).reshape(-1,4); qh = np.array(r['hist_qhat']).reshape(-1,4)
        vis = np.array(r['hist_point_vis']) > 0.5
        ang = np.array(r['hist_point_raw_ang_deg'])
        lab, _ = PM.passes(t, vis)
        rate, acc = _los_rate_acc(t, rv)
        nis = np.array(r['hist_nis']); nees = np.array(r['hist_nees_att'])
        sig_c = np.radians(0.5667/3600.0); sig_b = np.radians(1.4/3600.0)
        Cb = (sig_c**2 + sig_b**2) * np.eye(3)
        rows = []
        for i in np.flatnonzero(vis & (ang <= 1.0)):
            g = PM.ground_pointing(t[i], rv[i], PM.body_x(q[i]), floor_deg=1.0)
            if not g['valid']:
                continue
            bt = PM.body_x(q[i]); be = PM.body_x(qh[i])
            eg = g['J'] @ np.cross(bt, be)
            p = PM.ellipsoid_hit(rv[i], bt)
            enu = float('nan')
            if p is not None:
                thh = PM.OMEGA_E*t[i]; ct, st = np.cos(thh), np.sin(thh)
                pe = np.array([ct*p[0]+st*p[1], -st*p[0]+ct*p[1], p[2]])
                enu = _enu(pe, PM.C.EARTH_TARGET_LAT_DEG, PM.C.EARTH_TARGET_LON_DEG)
            rows.append((lab[i], t[i], _elev(t[i], rv[i]), rate[i], acc[i],
                         g['ground_cross_m'], g['ground_inplane_m'],
                         eg[0], eg[1], nis[i], nees[i], enu,
                         g['ground_distance_m'],
                         np.sqrt(g['J'][0] @ Cb @ g['J'][0]),
                         np.sqrt(g['J'][1] @ Cb @ g['J'][1])))
        runs.append(np.array(rows))
    return runs


def _binstats(x, bins, floor):
    out = {}
    x = np.asarray(x)
    for j in range(len(bins)-1):
        if bins[j+1] <= floor:
            continue
        lo = max(bins[j], floor)
        m = (x[:, 0] if x.ndim > 1 else x) >= lo
        # caller supplies values separately; this helper is replaced below
    return out


def _bin_table(arr, edges, floor, fields, col=0, elev_col=2):
    out = {}
    a = arr[arr[:, elev_col] >= floor]
    for j in range(len(edges)-1):
        m = (a[:, col] >= edges[j]) & (a[:, col] < edges[j+1])
        if m.sum() < 10:
            continue
        d = {}
        for label, col in fields:
            v = np.abs(a[m, col])
            d[label] = {'n': int(m.sum()),
                        'p50': float(np.percentile(v, 50)),
                        'p95': float(np.percentile(v, 95.5)),
                        'mean': float(np.mean(v))}
        out[f'{edges[j]:g}-{edges[j+1]:g}'] = d
    return out


def _run_ablation(name, **flags):
    vals = []
    for k in range(RUNS):
        bp = _bp(); bp.point_error_mode = 1
        for key, val in flags.items():
            setattr(bp, key, val)
        r = sad_py.run_mission_batch(1, SEED+k, bp)
        t = np.array(r['hist_t']); rv = np.array(r['hist_r']).reshape(-1,3)
        q = np.array(r['hist_q']).reshape(-1,4)
        vis = np.array(r['hist_point_vis']) > 0.5
        ang = np.array(r['hist_point_raw_ang_deg'])
        lab, _ = PM.passes(t, vis)
        for i in np.flatnonzero(vis & (ang <= 1.0)):
            el = _elev(t[i], rv[i])
            if lab[i] != 1 or el < 5.0:
                continue
            g = PM.ground_pointing(t[i], rv[i], PM.body_x(q[i]), floor_deg=1.0)
            if g['valid']:
                vals.append((g['ground_cross_m'], g['ground_inplane_m']))
    a = np.asarray(vals)
    return {'n': int(len(a)),
            'cross_p50': float(np.percentile(np.abs(a[:,0]),50)),
            'cross_p95': float(np.percentile(np.abs(a[:,0]),95.5)),
            'inplane_p50': float(np.percentile(np.abs(a[:,1]),50)),
            'inplane_p95': float(np.percentile(np.abs(a[:,1]),95.5))}


def main():
    os.makedirs(OUT, exist_ok=True)
    truthful = _truth_data(1)
    inloop = _inloop_data(1)
    out = {'branch': 'feat/target-frame-pointing', 'seed': SEED, 'runs': RUNS,
           'control': 'scalar distance', 'elevation_bins': EL_BINS,
           'rate_bins': RATE_BINS, 'acc_bins': ACC_BINS, 'analysis': {}}
    # flatten truth and in-loop for pass 0/1
    truth = {0: np.vstack([r[r[:,0]==0] for r in truthful]),
             1: np.vstack([r[r[:,0]==1] for r in truthful])}
    loop = {0: np.vstack([r[r[:,0]==0] for r in inloop]),
            1: np.vstack([r[r[:,0]==1] for r in inloop])}
    # 1. ENU vs tangent ratio on identical samples, per elevation bin
    met = {}
    for pr in (0,1):
        a = truth[pr]
        for floor in (0.0, 2.0):
            rows = {}
            for j in range(len(EL_BINS)-1):
                if EL_BINS[j+1] <= floor: continue
                m = (a[:,2] >= max(EL_BINS[j], floor)) & (a[:,2] < EL_BINS[j+1])
                if m.sum() < 10: continue
                enu = a[m,7]; tan = a[m,8]; ok = enu > 1.0
                rows[f'{max(EL_BINS[j],floor):g}-{EL_BINS[j+1]:g}'] = {
                    'n': int(m.sum()),
                    'enu_p50': float(np.percentile(enu,50)),
                    'tan_p50': float(np.percentile(tan,50)),
                    'ratio_p50': float(np.percentile(tan[ok]/enu[ok],50)),
                    'ratio_p95': float(np.percentile(tan[ok]/enu[ok],95.5)),
                }
            met[f'pass{pr+1}_floor{floor:g}'] = rows
    out['analysis']['enu_vs_tangent'] = met
    # 2. truth per-axis by elevation and rate; floor 0/2
    for floor in (0.0, 2.0):
        out['analysis'][f'truth_elev_floor{floor:g}'] = {
            f'pass{pr+1}': _bin_table(truth[pr], EL_BINS, floor,
                [('cross',5),('inplane',6)], col=2) for pr in (0,1)}
        out['analysis'][f'truth_rate_floor{floor:g}'] = {
            f'pass{pr+1}': _bin_table(truth[pr], RATE_BINS, floor,
                [('cross',5),('inplane',6)], col=3) for pr in (0,1)}
    # 3. in-loop estimator/J, predicted/actual, NIS/NEES by elevation
    for floor in (0.0, 2.0):
        tab = {}
        for pr in (0,1):
            rows = {}
            a = loop[pr]
            for j in range(len(EL_BINS)-1):
                if EL_BINS[j+1] <= floor: continue
                m = (a[:,2] >= max(EL_BINS[j], floor)) & (a[:,2] < EL_BINS[j+1])
                if m.sum() < 10: continue
                d = {'n': int(m.sum())}
                for label,col in [('actual_cross',5),('actual_inplane',6),
                                  ('est_cross',7),('est_inplane',8),
                                  ('pred_cross',13),('pred_inplane',14)]:
                    v=np.abs(a[m,col]); d[label]={'p50':float(np.percentile(v,50)),
                                                  'p95':float(np.percentile(v,95.5))}
                d['nis_mean']=float(np.nanmean(a[m,9])); d['nees_mean']=float(np.nanmean(a[m,10]))
                # predicted sigma from truth columns? loop data lacks sc/si; add later
                rows[f'{max(EL_BINS[j],floor):g}-{EL_BINS[j+1]:g}']=d
            tab[f'pass{pr+1}']=rows
        out['analysis'][f'inloop_elev_floor{floor:g}']=tab
    # 4. cross/inplane vs rate and acceleration (in-loop)
    for floor in (0.0, 2.0):
        out['analysis'][f'inloop_rate_floor{floor:g}'] = {
            f'pass{pr+1}': _bin_table(loop[pr], RATE_BINS, floor,
                [('cross',5),('inplane',6),('est_cross',7),('est_inplane',8)],
                col=3)
            for pr in (0,1)}
        out['analysis'][f'inloop_acc_floor{floor:g}'] = {
            f'pass{pr+1}': _bin_table(loop[pr], ACC_BINS, floor,
                [('cross',5),('inplane',6),('est_cross',7),('est_inplane',8)],
                col=4)
            for pr in (0,1)}
    # 4b. empirical per-bin window on the in-loop actual in-plane error
    emp = {}
    for floor in (0.0, 2.0):
        emp[f'floor{floor:g}'] = {}
        for pr in (0,1):
            a = loop[pr]
            tab = {}
            for req in REQ:
                # select elevation bins whose observed in-loop p95 passes
                chosen = []
                for j in range(len(EL_BINS)-1):
                    if EL_BINS[j+1] <= floor: continue
                    lo = max(EL_BINS[j], floor)
                    m = (a[:,2] >= lo) & (a[:,2] < EL_BINS[j+1])
                    if m.sum() >= 10 and np.percentile(np.abs(a[m,6]),95.5) <= req:
                        chosen.append((lo, EL_BINS[j+1]))
                mask = np.zeros(len(a), bool)
                for lo, hi in chosen:
                    mask |= (a[:,2] >= lo) & (a[:,2] < hi)
                A = np.abs(a[:,6]); C = A[mask]
                tab[f'{req:g}m'] = {
                    'chosen_bins': [[float(lo), float(hi)] for lo, hi in chosen],
                    'coverage': float(mask.mean()),
                    'A_p95_m': float(np.percentile(A,95.5)),
                    'C_p95_m': float(np.percentile(C,95.5)) if C.size else float('nan'),
                    'accepted': bool(C.size and np.percentile(C,95.5) <= req
                                     and np.percentile(C,95.5) <= np.percentile(A,95.5)),
                }
            emp[f'floor{floor:g}'][f'pass{pr+1}'] = tab
    out['analysis']['empirical_window'] = emp

    # 5. ablations pass2 el>=5
    out['analysis']['ablations_pass2_el5'] = {
        'baseline_inloop': _run_ablation('baseline'),
        'zero_latency_lqg': _run_ablation('zero_latency', lqg_ordering=True),
        'zero_latency_predict': _run_ablation('zero_latency_predict',
                                              ctrl_predict=True),
        'perfect_gyro': _run_ablation('perfect_gyro', imu_noise_scale=0.0),
        'perfect_tracker': _run_ablation('perfect_tracker', st_noise_scale=0.0,
                                          st_bias_max=0.0),
        'truth_control_real_latency': _run_ablation(
            'truth_real_latency', ctrl_use_est=False, ctrl_delay=True),
    }
    with open(os.path.join(OUT,'metrics.json'),'w') as f: json.dump(out,f,indent=2)
    print('written:', OUT)
    print(json.dumps(out['analysis'].get('ablations_pass2_el5',{}),indent=2))


if __name__ == '__main__':
    main()