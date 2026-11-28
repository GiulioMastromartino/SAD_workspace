"""Phase 0 of ST_BIAS_STATE_FIX_PLAN: audit the floor before any 12-state code.

The plan asks three questions and refuses to start phase 1 without their answer:

  * the per-head frame noise (in band) and the fused two-head quiet band with the
    tracker bias switched OFF -- that is the floor the bias state has to beat;
  * the quiet band with the bias ON, so the gap is measured rather than assumed;
  * the split of the quiet samples between both heads valid, one head, and coast.

From those, the achievable target is one of

  A2a  quiet <= 13"                      only if the no-bias floor <= 10.9"
  A2b  quiet <= sqrt(floor^2 + 7.1"^2)   the floor-audited target
  A2c  the sensor/mounting has to improve if 13" is a hard requirement

    python -m SAD_Project.diagnostics.st_bias_floor_audit --runs 6
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'python'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'Python'))

import SAD_Project.optimization.bank_optimizer as B
import SAD_Project.optimization.bank_params as BP
import sad_py

AS = 3600.0 * 180.0 / np.pi


def theta(path):
    J = json.load(open(path))
    names, _, _ = BP.space(4)
    return np.array([J['params'][n] for n in names], float)


def one(th, seed, heads, bias_arc, filter_heads=1):
    bp = B._bp(th, 4, True)
    bp.track_dt = 0.2
    bp.ctrl_use_est = True
    bp.record_history = True
    if heads == 2:
        bp.st_secondary = 2
        bp.st2_mount_cant_deg = 100.0
        bp.st2_mount_azim_deg = 180.0
    bp.st_bias_max = float(bias_arc) / AS
    bp.qraukf_n_st_heads = int(filter_heads)
    r = sad_py.run_mission_batch(1, int(seed), bp)

    t = np.array(r['hist_t'], float)
    e = np.array(r['hist_est_err_deg'], float) * 3600.0
    w = np.array(r['hist_w'], float).reshape(len(t), 3)
    wn = np.linalg.norm(w, axis=1) * 180.0 / np.pi
    valid = np.array(r['hist_st_valid'], float).ravel() > 0.5
    quiet = np.isfinite(e) & valid & (wn < 0.16)

    # coast = a quiet sample whose last frame was invalid (the primary flag), i.e.
    # the filter is dead-reckoning; the residual split is by head validity only,
    # since the second head's own flag is not on the history.
    coast = quiet & ~np.r_[valid[1:], False]
    return dict(
        quiet_median=float(np.median(e[quiet])) if quiet.any() else np.nan,
        quiet_rms=float(np.array(r['est_att_rms_quiet'], float)[0] * AS),
        track_rms=float(np.array(r['est_att_rms_track'], float)[0] * AS),
        frame_band=float(np.array(r['st_meas_rms_band'], float)[0] * AS),
        frame_all=float(np.array(r['st_meas_rms'], float)[0] * AS),
        coast_frac=float(np.mean(coast[quiet])) if quiet.any() else np.nan,
        gap=float(np.array(r['st_max_outage_s'], float)[0]),
        bias1=float(np.array(r['est_st_bias_err_rms'], float)[0] * AS),
        bias2=float(np.array(r['est_st_bias2_err_rms'], float)[0] * AS),
        bias_diff=float(np.array(r['est_st_bias_diff_err_rms'], float)[0] * AS))


def main():
    here = os.path.dirname(__file__)
    ap = argparse.ArgumentParser()
    ap.add_argument('--vector', default=os.path.join(here, '..', 'results_opt',
                                                     'bank_current.json'))
    ap.add_argument('--runs', type=int, default=6)
    ap.add_argument('--seed', type=int, default=600000)
    ap.add_argument('--json', default=os.path.join(here, '..', 'results_opt',
                                                   'st_bias_floor_audit.json'))
    a = ap.parse_args()
    th = theta(a.vector)

    out = {}
    cases = [(1, 1, 0.0), (1, 1, 10.0),
             (2, 1, 0.0), (2, 1, 10.0),      # 9-state baseline on the fused pair
             (2, 2, 0.0), (2, 2, 10.0)]      # per-head 12-state
    print('%-30s %9s %9s %9s %9s %8s' % ('case', 'quiet p50', 'track rms',
                                         'diff err', 'bias1', 'bias2'))
    for heads, fh, bias in cases:
        rows = [one(th, a.seed + k, heads, bias, fh) for k in range(a.runs)]
        g = lambda k: float(np.nanmedian([r[k] for r in rows]))
        tag = '%d head%s, filter %d, bias %s' % (
            heads, 's' if heads > 1 else '', fh,
            'off' if bias == 0 else '10"')
        print('%-30s %8.1f" %8.1f" %8.1f" %8.1f" %8.1f"'
              % (tag, g('quiet_median'), g('track_rms'), g('bias_diff'),
                 g('bias1'), g('bias2')))
        out[tag] = {k: g(k) for k in rows[0] if k != 'coast_frac'}
        out[tag]['coast_frac'] = g('coast_frac')

    # The fused DESIGN POINT is the per-head filter (n_st_heads = 2, R = the
    # sensor sigma, joint update).  The 9-state row is the baseline the report
    # carries for comparison only.
    floor = out['2 heads, filter 2, bias off']['quiet_median']
    biased = out['2 heads, filter 2, bias 10"']['quiet_median']
    per = biased
    gap = float(np.sqrt(max(biased ** 2 - floor ** 2, 0.0)))
    a2a = 10.9
    a2b = float(np.sqrt(floor ** 2 + 7.1 ** 2))
    print('\nbias term implied by the gap: %.1f"   (average-bias 3D norm: 7.1")'
          % gap)
    print('A2a (quiet <= 13")      requires a floor <= %.1f"; measured %.1f"  -> %s'
          % (a2a, floor, 'possible' if floor <= a2a else 'IMPOSSIBLE'))
    print('A2b (floor-audited)      target quiet <= %.1f"; per-head measured %.1f"'
          % (a2b, per))
    print('A2c (sensor/mounting)    needed if 13" is a hard requirement: the floor '
          'itself is %.1f"' % floor)
    json.dump(out, open(a.json, 'w'), indent=1)
    print('\nwrote %s' % a.json)


if __name__ == '__main__':
    main()