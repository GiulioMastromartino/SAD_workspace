"""In-loop diagnostics for the Phase 6 scalar configs.

Runs the same 6 seeds with the estimator in the loop and reports:
estimator-induced ground error via J(q_err), low/high-frequency split,
in-plane p50/p95 by elevation bin and requirement thresholds, predicted vs
observed sigma, a C-window replay, and the pass-2 tail intervals.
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
OUT = os.path.join(ROOT, 'results_diagnostics', 'target_frame', 'inloop_diag')
SEED = 990000
RUNS = 6
REQ = (50.0, 100.0, 200.0)
BINS = (0.0, 2.0, 5.0, 10.0, 15.0, 20.0, 30.0, 90.0)


def _theta():
    d = json.load(open(BANK))
    return np.array([d['params'][n] for n in B.BP.space(4)[0]], float)


def _bp(mode):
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
    bp.point_error_mode = int(mode)
    bp.record_history = True
    bp.record_filter_diag = True
    return bp


def _qmul(a, b):
    x1, y1, z1, w1 = a; x2, y2, z2, w2 = b
    return np.array([w1*x2 + x1*w2 + y1*z2 - z1*y2,
                     w1*y2 - x1*z2 + y1*w2 + z1*x2,
                     w1*z2 + x1*y2 - y1*x2 + z1*w2,
                     w1*w2 - x1*x2 - y1*y2 - z1*z2])


def _qconj(q):
    return np.array([-q[0], -q[1], -q[2], q[3]])


def _qrotvec(q):
    q = np.asarray(q, float); q = q / np.linalg.norm(q)
    if q[3] < 0.0:
        q = -q
    v = q[:3]
    n = np.linalg.norm(v)
    if n < 1e-15:
        return np.zeros(3)
    ang = 2.0 * np.arctan2(n, q[3])
    return v / n * ang


def _Rbi(q):
    x, y, z, w = q / np.linalg.norm(q)
    return np.array([
        [1-2*(y*y+z*z), 2*(x*y+z*w), 2*(x*z-y*w)],
        [2*(x*y-z*w), 1-2*(x*x+z*z), 2*(y*z+x*w)],
        [2*(x*z+y*w), 2*(y*z-x*w), 1-2*(x*x+y*y)]])


def _elev(t, rv):
    lat = np.radians(PM.C.EARTH_TARGET_LAT_DEG)
    lon = np.radians(PM.C.EARTH_TARGET_LON_DEG)
    T = PM.target_ecef()
    n = np.array([np.cos(lat)*np.cos(lon), np.cos(lat)*np.sin(lon), np.sin(lat)])
    th = PM.OMEGA_E * t
    ct, st = np.cos(th), np.sin(th)
    p = np.array([ct*T[0]-st*T[1], st*T[0]+ct*T[1], T[2]])
    up = np.array([ct*n[0]-st*n[1], st*n[0]+ct*n[1], n[2]])
    d = rv - p
    return np.degrees(np.arcsin(np.clip(d/np.linalg.norm(d) @ up, -1, 1)))


def _nis_series(ft, fi, fs, t):
    ft = np.asarray(ft); fi = np.asarray(fi).reshape(-1, 3)
    fs = np.asarray(fs).reshape(-1, 3, 3)
    out = np.full(len(t), np.nan)
    for i, ti in enumerate(t):
        j = int(np.searchsorted(ft, ti))
        if j >= len(ft):
            j = len(ft) - 1
        if j < 0:
            continue
        S = fs[j]
        try:
            out[i] = float(fi[j] @ np.linalg.solve(S, fi[j]))
        except np.linalg.LinAlgError:
            out[i] = float(fi[j] @ np.linalg.pinv(S) @ fi[j])
    return out


def _low_high(x, win=101):
    x = np.asarray(x, float)
    if len(x) < 5:
        return np.nan, np.nan
    k = np.ones(min(win, len(x))) / min(win, len(x))
    lo = np.convolve(x, k, mode='same')
    hi = x - lo
    return float(np.sqrt(np.mean(lo*lo))), float(np.sqrt(np.mean(hi*hi)))


def _window(el, sc, si, req, factor=1.96, floor=0.0):
    ok = (el >= floor) & (sc <= req/factor) & (si <= req/factor)
    best = (0, 0); cur = None
    for i, v in enumerate(ok):
        if v and cur is None:
            cur = i
        if (not v or i == len(ok)-1) and cur is not None:
            end = i if (v and i == len(ok)-1) else i-1
            if end-cur > best[1]-best[0]:
                best = (cur, end+1)
            cur = None
    return best


def _collect(mode):
    runs = []
    for k in range(RUNS):
        r = sad_py.run_mission_batch(1, SEED+k, _bp(mode))
        t = np.array(r['hist_t']); rv = np.array(r['hist_r']).reshape(-1,3)
        q = np.array(r['hist_q']).reshape(-1,4); qh = np.array(r['hist_qhat']).reshape(-1,4)
        vis = np.array(r['hist_point_vis']) > 0.5
        ang = np.array(r['hist_point_raw_ang_deg'])
        lab, _ = PM.passes(t, vis)
        sel = vis & (ang <= 1.0)
        gp = []; gc = []; gi = []; sc = []; si = []; el = []
        estc = []; esti = []; actual_est_c = []; actual_est_i = []
        stv = []; stn = []; roll = []; nis = _nis_series(
            r['hist_filt_t'], r['hist_filt_innov'], r['hist_filt_S'], t)
        sig_c = np.radians(0.5667/3600.0); sig_b = np.radians(1.4/3600.0)
        Cb = (sig_c**2 + sig_b**2) * np.eye(3)
        for i in np.flatnonzero(sel):
            g = PM.ground_pointing(t[i], rv[i], PM.body_x(q[i]), floor_deg=1.0)
            if not g['valid']:
                continue
            gpe = PM.ground_pointing(t[i], rv[i], PM.body_x(qh[i]), floor_deg=1.0)
            if not gpe['valid']:
                continue
            gp.append(g['ground_distance_m'])
            gc.append(g['ground_cross_m']); gi.append(g['ground_inplane_m'])
            sc.append(np.sqrt(g['J'][0] @ Cb @ g['J'][0]))
            si.append(np.sqrt(g['J'][1] @ Cb @ g['J'][1]))
            # Estimator error mapped to the ground: the boresight tilt is the
            # only part of the q_est/q_true difference that J can see (roll is
            # null).  For a small tilt, delta_u ~= u_true x u_est.
            bt = PM.body_x(q[i]); be = PM.body_x(qh[i])
            eg = g['J'] @ np.cross(bt, be)
            estc.append(eg[0]); esti.append(eg[1])
            actual_est_c.append(gpe['ground_cross_m'] - g['ground_cross_m'])
            actual_est_i.append(gpe['ground_inplane_m'] - g['ground_inplane_m'])
            el.append(_elev(t[i], rv[i]))
            stv.append(r['hist_st_valid'][i]); stn.append(r['hist_st_n_st'][i])
            roll.append(r['hist_point_roll_deg'][i])
        idx = np.flatnonzero(sel)
        # align lab to kept samples via valid indices: rebuild mask list
        kept = []
        for i in idx:
            g = PM.ground_pointing(t[i], rv[i], PM.body_x(q[i]), floor_deg=1.0)
            gpe = PM.ground_pointing(t[i], rv[i], PM.body_x(qh[i]), floor_deg=1.0)
            if g['valid'] and gpe['valid']:
                kept.append(i)
        kept = np.asarray(kept)
        runs.append({'t': t[kept], 'lab': lab[kept],
                     'g': np.asarray(gp), 'gc': np.asarray(gc),
                     'gi': np.asarray(gi), 'sc': np.asarray(sc),
                     'si': np.asarray(si), 'el': np.asarray(el),
                     'estc': np.asarray(estc), 'esti': np.asarray(esti),
                     'aec': np.asarray(actual_est_c),
                     'aei': np.asarray(actual_est_i),
                     'stv': np.asarray(stv), 'stn': np.asarray(stn),
                     'roll': np.asarray(roll), 'nis': nis[kept]})
    return runs


def main():
    os.makedirs(OUT, exist_ok=True)
    data = {name: _collect(mode) for name, mode in
            [('scalar_angle', 0), ('scalar_distance', 1)]}
    out = {'branch': 'feat/target-frame-pointing', 'seed': SEED,
           'runs': RUNS, 'ctrl_use_est': True, 'modes': {}}
    for name, runs in data.items():
        mode = {'estimator_error': {}, 'bins': {}, 'C': {}, 'tail': []}
        # aggregate per pass
        for pr in range(2):
            g = np.concatenate([x['g'][x['lab'] == pr] for x in runs])
            gcx = np.concatenate([x['gc'][x['lab'] == pr] for x in runs])
            gix = np.concatenate([x['gi'][x['lab'] == pr] for x in runs])
            est = np.concatenate([x['esti'][x['lab'] == pr] for x in runs])
            estc = np.concatenate([x['estc'][x['lab'] == pr] for x in runs])
            el = np.concatenate([x['el'][x['lab'] == pr] for x in runs])
            lo = np.mean([_low_high(x['esti'][x['lab'] == pr])[0]
                          for x in runs])
            hi = np.mean([_low_high(x['esti'][x['lab'] == pr])[1]
                          for x in runs])
            mode['estimator_error'][f'pass{pr+1}'] = {
                'actual_p50_m': float(np.percentile(g, 50)),
                'actual_p95_m': float(np.percentile(g, 95.5)),
                'actual_cross_p50_m': float(np.percentile(np.abs(gcx), 50)),
                'actual_cross_p95_m': float(np.percentile(np.abs(gcx), 95.5)),
                'actual_inplane_p50_m': float(np.percentile(np.abs(gix), 50)),
                'actual_inplane_p95_m': float(np.percentile(np.abs(gix), 95.5)),
                'est_cross_p50_m': float(np.percentile(np.abs(estc), 50)),
                'est_cross_p95_m': float(np.percentile(np.abs(estc), 95.5)),
                'est_inplane_p50_m': float(np.percentile(np.abs(est), 50)),
                'est_inplane_p95_m': float(np.percentile(np.abs(est), 95.5)),
                'est_inplane_low_rms_m': float(lo),
                'est_inplane_high_rms_m': float(hi),
            }
            # bins
            bins = {}
            for j in range(len(BINS)-1):
                m = (el >= BINS[j]) & (el < BINS[j+1])
                if m.sum() < 10:
                    continue
                bins[f'{BINS[j]:g}-{BINS[j+1]:g}'] = {
                    'n': int(m.sum()),
                    'inplane_p50_m': float(np.percentile(np.abs(est[m]), 50)),
                    'inplane_p95_m': float(np.percentile(np.abs(est[m]), 95.5)),
                    'actual_p50_m': float(np.percentile(g[m], 50)),
                    'actual_p95_m': float(np.percentile(g[m], 95.5)),
                    'actual_inplane_p50_m': float(np.percentile(np.abs(gix[m]), 50)),
                    'actual_inplane_p95_m': float(np.percentile(np.abs(gix[m]), 95.5)),
                }
            mode['bins'][f'pass{pr+1}'] = bins
            # thresholds actual
            order = np.argsort(el); ee = el[order]; aa = np.abs(g[order])
            mode[f'pass{pr+1}_thresholds'] = {}
            for req in REQ:
                th = float('nan'); cov = 0.0
                for i in range(len(ee)):
                    if ee[i] < 0: continue
                    if np.percentile(aa[i:], 95.5) <= req:
                        th = float(ee[i]); cov = float((len(ee)-i)/len(ee)); break
                mode[f'pass{pr+1}_thresholds'][f'{req:g}m'] = {
                    'min_elev_deg': th, 'coverage_fraction': cov}
            # C replay (predicted window)
            mode['C'][f'pass{pr+1}'] = {}
            for req in REQ:
                A=[]; C=[]; cov=[]
                for x in runs:
                    m = x['lab'] == pr
                    gx = x['g'][m]; ex = x['el'][m]
                    scx = x['sc'][m]; six = x['si'][m]
                    if not len(gx): continue
                    lo_i, hi_i = _window(ex, scx, six, req)
                    A.extend(gx.tolist()); cov.append((hi_i-lo_i)/len(gx))
                    if hi_i > lo_i: C.extend(gx[lo_i:hi_i].tolist())
                A=np.array(A); C=np.array(C)
                mode['C'][f'pass{pr+1}'][f'{req:g}m'] = {
                    'coverage': float(np.mean(cov)),
                    'A_p95_m': float(np.percentile(A,95.5)),
                    'C_p95_m': float(np.percentile(C,95.5)) if C.size else float('nan')}
            # pass2 tail intervals for distance only
            if name == 'scalar_distance' and pr == 1:
                for run_i, x in enumerate(runs):
                    m = x['lab'] == pr
                    gx = np.abs(x['g'][m]); tx = x['t'][m]; ex = x['el'][m]
                    if not len(gx): continue
                    q = np.percentile(gx, 95.5)
                    above = gx > q
                    j = 0
                    while j < len(above):
                        if not above[j]:
                            j += 1; continue
                        k = j
                        while k+1 < len(above) and above[k+1]:
                            k += 1
                        mode['tail'].append({
                            'run': int(run_i), 'start_s': float(tx[j]),
                            'end_s': float(tx[k]), 'duration_s': float(tx[k]-tx[j]),
                            'elev_mean_deg': float(np.mean(ex[j:k+1])),
                            'err_mean_m': float(np.mean(gx[j:k+1])),
                            'err_max_m': float(np.max(gx[j:k+1])),
                            'st_valid_frac': float(np.mean(x['stv'][m][j:k+1])),
                            'st_n_mean': float(np.mean(x['stn'][m][j:k+1])),
                            'nis_mean': float(np.nanmean(x['nis'][m][j:k+1])),
                            'roll_mean_deg': float(np.mean(x['roll'][m][j:k+1])),
                        })
                        j = k+1
        out['modes'][name] = mode
    # top pass2 tail intervals
    if 'scalar_distance' in out['modes']:
        out['modes']['scalar_distance']['tail'] = sorted(
            out['modes']['scalar_distance']['tail'],
            key=lambda z: z['err_max_m'], reverse=True)[:20]
    with open(os.path.join(OUT, 'metrics.json'), 'w') as f:
        json.dump(out, f, indent=2)
    print('written:', OUT)
    print(json.dumps(out, indent=2)[:8000])


if __name__ == '__main__':
    main()