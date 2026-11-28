"""Paired-seed gamma/R/adaptation sweep on the FIXED pointing loop.

Supersedes the first sweep (one seed, body-boresight metric only).  Here:

  * `ctrl_predict = False` explicitly (the aligned hand-off);
  * the physical pointing from the ephemeris (body +X vs the WGS84 LOS at the
    same timestamp);
  * the estimate's own pointing and the **cross-LOS estimate error**: the
    difference of the two boresight directions projected onto the plane
    perpendicular to the payload LOS (this is the quantity the loop sees;
    the 3-D `hist_est_err_deg` is roll-dominated);
  * the decomposition P_true vs P_est vs the cross-LOS error, so the
    cancellation (P_true < the estimate error) is visible instead of hidden;
  * paired seeds (6) for every point;
  * fixed R at x0.5 (the "is adaptation just a tuning constant" test), R x16
    with adaptation, and a x2 *actual* frame-noise run (R correctly reported
    is then 4x too small) with adaptation off/on.

Writes results_opt/pointing_sweep2.json incrementally.

Usage: python SAD_Project/diagnostics/pointing_sweep.py
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'python'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

import SAD_Project.optimization.bank_optimizer as B
import SAD_Project.optimization.bank_params as BP
from SAD_Project.optimization import pointing_map as PM
import sad_py

D2A = 3600.0
RAD2ARCSEC = 206264.806
SEEDS = [600000, 600001, 600002, 600003, 600004, 600005]
OUT = os.path.join(os.path.dirname(__file__), '..', 'results_opt',
                   'pointing_sweep2.json')
VEC = os.path.join(os.path.dirname(__file__), '..', 'results_opt',
                   'bank_result_bank4_twohead_v2.json')
DOC = json.load(open(VEC))
TH = np.array([DOC['params'][n] for n in BP.space(4)[0]], float)


def _bx(q):
    q = np.asarray(q, float)
    q = q / np.linalg.norm(q, axis=1)[:, None]
    x, y, z, w = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    return np.stack([1 - 2 * (y * y + z * z),
                     2 * (x * y + z * w),
                     2 * (x * z - y * w)], axis=1)


def _ang(a, b):
    return np.degrees(np.arccos(np.clip(np.sum(a * b, axis=1), -1, 1))) * D2A


def one(seed, gamma=None, rscale=None, adapt=False, noise_scale=None):
    bp = B._bp(TH, 4, True)
    bp.est_bank_n = 1
    bp.track_dt = 0.2
    bp.ctrl_use_est = True
    bp.ctrl_predict = False
    bp.record_history = True
    bp.imu_model = 0                   # keep comparability with the first sweep
    bp.st_secondary = 2
    bp.st2_mount_cant_deg = 100.0
    bp.st2_mount_azim_deg = 180.0
    bp.st_bias_max = 0.0
    bp.qraukf_n_st_heads = 2
    bp.qraukf_adapt = bool(adapt)
    if gamma is not None:
        bp.qraukf_gamma = float(gamma)
    if rscale is not None:
        bp.st_sigma_report_scale = float(rscale)
    if noise_scale is not None:
        bp.st_noise_scale = float(noise_scale)
    r = sad_py.run_mission_batch(1, seed, bp)
    t = np.array(r['hist_t'], float)
    q = np.array(r['hist_q'], float).reshape(len(t), 4)
    qh = np.array(r['hist_qhat'], float).reshape(len(t), 4)
    rv = np.array(r['hist_r'], float).reshape(len(t), 3)
    raw = np.array(r['hist_point_raw_ang_deg'], float) * D2A
    trk = np.array(r['hist_point_ang_deg'], float) * D2A
    e3 = np.array(r['hist_est_err_deg'], float) * D2A
    vis = np.array(r['hist_point_vis'], float).ravel() > 0.5
    los = PM.los_unit(t, rv)
    bt = _bx(q)
    be = _bx(qh)
    p_true = _ang(bt, los)
    p_est = _ang(be, los)
    xbore = _ang(bt, be)
    d = bt - be
    dperp = d - (np.sum(d * los, axis=1))[:, None] * los
    sky = np.linalg.norm(dperp, axis=1) * RAD2ARCSEC
    return {
        'seed': int(seed),
        'gamma': float(bp.qraukf_gamma),
        'rscale': float(bp.st_sigma_report_scale),
        'noise_scale': float(bp.st_noise_scale),
        'adapt': bool(adapt),
        'eph_p50': float(np.median(p_true[vis])),
        'eph_p90': float(np.percentile(p_true[vis], 90)),
        'est_p50': float(np.median(p_est[vis])),
        'cross_los_p50': float(np.median(sky[vis])),
        'cross_bore_p50': float(np.median(xbore[vis])),
        'err3d_p50': float(np.median(e3[vis])),
        'cmd_p50': float(np.median(trk[vis])),
        'raw_p50': float(np.median(raw[vis])),
    }


def main():
    rows = []
    g_tuned = float(B._bp(TH, 4, True).qraukf_gamma)
    for g in (30.0, 120.0, g_tuned, 240.0, 480.0, 960.0, 1920.0):
        for s in SEEDS:
            rows.append(one(s, gamma=g))
    for rs in (0.5, 0.70710678, 1.0, 2.0, 4.0):
        for s in SEEDS:
            rows.append(one(s, gamma=g_tuned, rscale=rs))
    for rs in (2.0, 4.0):
        for s in SEEDS:
            rows.append(one(s, gamma=g_tuned, rscale=rs, adapt=True))
    for ad in (False, True):
        for s in SEEDS:
            rows.append(one(s, gamma=g_tuned, rscale=1.0, adapt=ad,
                            noise_scale=2.0))
    doc = {'g_tuned': g_tuned, 'rows': rows}
    with open(OUT, 'w') as f:
        json.dump(doc, f, indent=1)
    print('wrote', OUT, 'rows', len(rows))


if __name__ == '__main__':
    main()