"""Paired-seed gamma/R sweep on the FIXED pointing loop (ctrl_predict=False).

The earlier sweeps used one seed and the inverted command metric
(`hist_point_ang_deg`).  This one:

  * sets `ctrl_predict = False` explicitly (the no-prediction hand-off);
  * measures the physical pointing from the ephemeris (body +X vs the WGS84
    LOS at the same timestamp) -- identical to the raw history, but computed
    here so the metric is self-contained;
  * adds the cross-boresight estimate error (angle between the estimated and
    true boresight), the quantity that actually moves the LOS; the 3-D
    `hist_est_err_deg` is roll-dominated and hides it;
  * runs 6 seeds per point and keeps every per-seed value, so the paired
    differences are computed, not inferred from two medians.

Writes results_opt/pointing_sweep.json incrementally.

Usage: python -m SAD_Project.diagnostics.pointing_sweep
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
SEEDS = [600000, 600001, 600002, 600003, 600004, 600005]
OUT = os.path.join(os.path.dirname(__file__), '..', 'results_opt',
                   'pointing_sweep.json')
THETA = json.load(open(os.path.join(os.path.dirname(__file__), '..',
                                    'results_opt',
                                    'bank_result_bank4_twohead_v2.json')))
TH = np.array([THETA['params'][n] for n in BP.space(4)[0]], float)


def _bx(q):
    q = np.asarray(q, float)
    q = q / np.linalg.norm(q, axis=1)[:, None]
    x, y, z, w = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    return np.stack([1 - 2 * (y * y + z * z),
                     2 * (x * y + z * w),
                     2 * (x * z - y * w)], axis=1)


def one(seed, gamma=None, rscale=None, adapt=False):
    bp = B._bp(TH, 4, True)
    bp.est_bank_n = 1
    bp.track_dt = 0.2
    bp.ctrl_use_est = True
    bp.ctrl_predict = False           # the fixed hand-off, explicit
    bp.record_history = True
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
    eph = np.degrees(np.arccos(np.clip(
        np.sum(_bx(q) * los, axis=1), -1, 1))) * D2A
    # cross-boresight estimate error: estimated vs true body +X
    cb = np.degrees(np.arccos(np.clip(
        np.sum(_bx(qh) * _bx(q), axis=1), -1, 1))) * D2A
    return {
        'seed': int(seed),
        'gamma': float(bp.qraukf_gamma),
        'rscale': float(bp.st_sigma_report_scale),
        'adapt': bool(adapt),
        'eph_p50': float(np.median(eph[vis])),
        'eph_p90': float(np.percentile(eph[vis], 90)),
        'cmd_p50': float(np.median(trk[vis])),
        'raw_p50': float(np.median(raw[vis])),
        'cross_boresight_p50': float(np.median(cb[vis])),
        'err3d_p50': float(np.median(e3[vis])),
    }


def main():
    rows = []
    g_tuned = None
    # the tuned gamma from the accepted vector, and the absolute set
    base = B._bp(TH, 4, True)
    g_tuned = float(base.qraukf_gamma)
    gammas = [30.0, 120.0, g_tuned, 240.0, 480.0, 960.0, 1920.0]
    for g in gammas:
        for s in SEEDS:
            rows.append(one(s, gamma=g))
    for rs in (0.5, 1.0, 2.0, 4.0):
        for s in SEEDS:
            rows.append(one(s, gamma=g_tuned, rscale=rs))
    # adaptation on the misreported sensor (report x2 -> R x4)
    for s in SEEDS:
        rows.append(one(s, gamma=g_tuned, rscale=2.0, adapt=True))
    doc = {'g_tuned': g_tuned, 'rows': rows}
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, 'w') as f:
        json.dump(doc, f, indent=1)
    print('wrote', OUT, 'rows', len(rows))


if __name__ == '__main__':
    main()