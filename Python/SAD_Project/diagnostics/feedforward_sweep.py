"""Along-track / rate-feedforward sweep.

The pass-2 pointing error is dominated by along-track lag (the target moves and
the loop is behind it).  This driver A/Bs the existing rate feedforward and
reference-lead options on the two-head design point:

  feedforward_analytic   omega_ref from the analytic LOS rate (the P term acts
                         on omega - omega_ref instead of omega)
  ctrl_lead_ref_steps    lead the commanded attitude by n control steps
  point_lead_s           predictive target hand-over lead (visibility)
  ctrl_predict           one-step q_hat prediction (reference only; R_ADAPT
                         section 8.10 says it overshoots a current measurement)

    PYTHONPATH=.:SAD_Project/python env/bin/python \
        -m SAD_Project.diagnostics.feedforward_sweep --seeds 7000,7001,7002,7003
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(__file__)
ROOT = os.path.join(HERE, '..', '..')
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(HERE, '..', 'python'))

import SAD_Project.optimization.bank_optimizer as B
import SAD_Project.optimization.bank_params as BP
import SAD_Project.optimization.pointing_map as PM
import SAD_Project.optimization.st_performance as SP
from SAD_Project.diagnostics.perf_calibrated_control import _pass_metrics
import sad_py

VECTOR = os.path.join(HERE, '..', 'results_opt',
                      'bank_result_bank4_twohead_v2.json')

CASES = [
    ('base', dict()),
    ('ff', dict(feedforward_analytic=True)),
    ('ff+lead1', dict(feedforward_analytic=True, ctrl_lead_ref_steps=1)),
    ('ff+lead2', dict(feedforward_analytic=True, ctrl_lead_ref_steps=2)),
    ('ff+lead3', dict(feedforward_analytic=True, ctrl_lead_ref_steps=3)),
    ('ff+lead5', dict(feedforward_analytic=True, ctrl_lead_ref_steps=5)),
    ('lead2 only', dict(ctrl_lead_ref_steps=2)),
    ('ff+plead10', dict(feedforward_analytic=True, point_lead_s=10.0)),
    ('ff+lead2+plead10', dict(feedforward_analytic=True,
                              ctrl_lead_ref_steps=2, point_lead_s=10.0)),
]


def theta(path):
    J = json.load(open(path))
    names, _, _ = BP.space(4)
    return np.array([J['params'][n] for n in names], float)


def one(th, seed, case, sensor='v3'):
    bp = B._bp(th, 4, True, st_performance=SP.load()) if sensor == 'v3' \
        else B._bp(th, 4, True)
    bp.track_dt = 0.2
    bp.imu_model = 2
    bp.st_secondary = 2
    bp.st2_mount_cant_deg = 100.0
    bp.st2_mount_azim_deg = 180.0
    bp.qraukf_n_st_heads = 2
    bp.ctrl_use_est = True
    for k, v in case.items():
        setattr(bp, k, v)
    bp.record_history = True
    bp.history_run = 0
    r = sad_py.run_mission_batch(1, seed, bp)
    t = np.asarray(r['hist_t'], float)
    q = np.asarray(r['hist_q'], float).reshape(len(t), 4)
    rv = np.asarray(r['hist_r'], float).reshape(len(t), 3)
    pt = np.asarray(r['hist_point_raw_ang_deg'], float)
    vis = np.asarray(r['hist_point_vis'], float) > 0.5
    keep = vis & np.isfinite(pt) & (pt <= 1.0) & (t >= 600.0)
    lab, _ = PM.passes(t, vis)
    out = dict(
        seed=seed,
        est=float(np.asarray(r['est_att_rms_track'])[0]),
        emax=float(np.asarray(r['est_att_max'])[0]),
        nis=float(np.asarray(r['est_nis_mean'])[0]),
        bdiff=float(np.degrees(np.asarray(r['est_st_bias_diff_err_rms'])[0]) * 3600),
        prms=float(np.asarray(r['point_raw_rms_deg'])[0]),
        pmax=float(np.asarray(r['point_raw_max_deg'])[0]),
        final=float(np.asarray(r['final_rate'])[0]),
        fuel=float(np.asarray(r['fuel_used'])[0]),
        fail=int(np.asarray(r['failed'])[0]))
    for pr in range(2):
        m = _pass_metrics(t, q, rv, pt, keep, lab, pr)
        for k in ('p50', 'p90', 'r68', 'r95'):
            out['p%d_%s' % (pr + 1, k)] = m[k]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', default='7000,7001,7002,7003')
    ap.add_argument('--sensor', choices=('v2', 'v3'), default='v3')
    ap.add_argument('--vector', default=VECTOR)
    ap.add_argument('--out', default=os.path.join(
        HERE, '..', 'results_diagnostics', 'feedforward_sweep.json'))
    a = ap.parse_args()

    th = theta(a.vector)
    seeds = [int(x) for x in a.seeds.split(',') if x.strip()]
    print('two-head, IMU-v2, 0.2 s, %s, seeds %s' % (a.sensor, seeds))
    print('%-20s %8s %7s %8s | %8s %8s %8s | %8s %8s %8s'
          % ('case', 'est["]', 'NIS', 'pt_rms', 'p1 p50', 'p1 r68', 'p1 r95',
             'p2 p50', 'p2 r68', 'p2 r95'))
    out = dict(vector=os.path.abspath(a.vector), sensor=a.sensor,
               seeds=seeds, cases={})
    for label, case in CASES:
        rows = [one(th, s, case, a.sensor) for s in seeds]
        m = {k: float(np.mean([x[k] for x in rows])) for k in rows[0]
             if isinstance(rows[0][k], (int, float))}
        out['cases'][label] = dict(case=case, mean=m, runs=rows)
        print('%-20s %8.1f %7.3f %8.1f | %8.1f %8.0f %8.0f | %8.1f %8.0f %8.0f'
              % (label, 3600 * m['est'], m['nis'], 3600 * m['prms'],
                 m['p1_p50'], m['p1_r68'], m['p1_r95'],
                 m['p2_p50'], m['p2_r68'], m['p2_r95']), flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, 'w', encoding='utf-8') as f:
        json.dump(out, f, indent=2)
    print('wrote %s' % a.out)


if __name__ == '__main__':
    main()