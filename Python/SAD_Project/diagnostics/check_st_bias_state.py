"""Acceptance run for the 9-state QRAUKF star-tracker-bias augmentation.

The design point is the two-head fused configuration used by
``results_opt/bank_two_head.json``: the catalogue tracker, the two heads at
(53.5, 145) and (100, 180) deg, a 0.2 s track step, and the controller closed
on the estimate (``ctrl_use_est``).  The 9-state filter is compared with its
own bias state frozen (``p0_st = q_st = 0``), which is exactly the 6-state
recursion, so the comparison is paired at the same seeds and configuration.

For each run the script reports

  * the per-sample quiet median (the number the ST_BIAS_STATE_PLAN quotes),
  * the per-run quiet RMS (the mission KPI),
  * the final tracker-bias estimate against the bias drawn for head 1 and,
    when the second head is fused, head 2.

A second block repeats the comparison with ``st_bias_max = 0``: the no-bias
regression of acceptance 5.

    python -m SAD_Project.diagnostics.check_st_bias_state --runs 6
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'python'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..', 'Python'))

import SAD_Project.optimization.bank_optimizer as B
import SAD_Project.optimization.bank_params as BP
import sad_py

AS = 3600.0 * 180.0 / np.pi


def theta(path):
    J = json.load(open(path))
    names, _, _ = BP.space(4)
    return np.array([J['params'][n] for n in names], float)


def one_run(th, seed, p0_st, q_st, bias_max, two_heads=True):
    bp = B._bp(th, 4, True)
    bp.track_dt = 0.2
    bp.ctrl_use_est = True
    bp.est_track_only = False
    bp.record_history = True
    bp.history_run = 0
    if two_heads:
        bp.st_secondary = 2
        bp.st2_mount_cant_deg = 100.0
        bp.st2_mount_azim_deg = 180.0
    bp.st_bias_max = float(bias_max)
    bp.qraukf_p0_st = float(p0_st)
    bp.qraukf_q_st = float(q_st)
    r = sad_py.run_mission_batch(1, int(seed), bp)

    t = np.array(r['hist_t'], float)
    e = np.array(r['hist_est_err_deg'], float) * 3600.0
    w = np.array(r['hist_w'], float).reshape(len(t), 3)
    wn = np.linalg.norm(w, axis=1) * 180.0 / np.pi
    valid = np.array(r['hist_st_valid'], float).ravel() > 0.5
    quiet = np.isfinite(e) & valid & (wn < 0.16)

    hat = np.array(r['est_st_bias_hat'], float).reshape(3) * AS
    d1 = np.array(r['est_st_bias_drawn'], float).reshape(3) * AS
    d2 = np.array(r['est_st_bias2_drawn'], float).reshape(3) * AS
    e1 = float(np.array(r['est_st_bias_err_rms'], float)[0] * AS)
    e2 = float(np.array(r['est_st_bias2_err_rms'], float)[0] * AS)
    return dict(
        quiet_median=float(np.median(e[quiet])) if quiet.any() else np.nan,
        quiet_rms=float(np.array(r['est_att_rms_quiet'], float)[0] * AS),
        track_rms=float(np.array(r['est_att_rms_track'], float)[0] * AS),
        hat=hat, d1=d1, d2=d2, e1=e1, e2=e2)


def summarize(tag, rows):
    med = np.array([r['quiet_median'] for r in rows])
    rms = np.array([r['quiet_rms'] for r in rows])
    trk = np.array([r['track_rms'] for r in rows])
    e1 = np.array([r['e1'] for r in rows])
    e2 = np.array([r['e2'] for r in rows])
    print('%-28s  quiet median %7.2f"  quiet rms %7.2f"  track rms %8.2f"  '
          'bias err head1 %5.2f"  head2 %5.2f"'
          % (tag, np.nanmedian(med), np.nanmedian(rms), np.nanmedian(trk),
             np.nanmedian(e1), np.nanmedian(e2)))
    return dict(quiet_median=float(np.nanmedian(med)),
                quiet_rms=float(np.nanmedian(rms)),
                track_rms=float(np.nanmedian(trk)),
                bias_err_head1=float(np.nanmedian(e1)),
                bias_err_head2=float(np.nanmedian(e2)))


def _jsonable(row):
    return {k: (np.asarray(v, float).tolist() if isinstance(v, np.ndarray)
                else float(v))
            for k, v in row.items()}


def main():
    here = os.path.dirname(__file__)
    ap = argparse.ArgumentParser()
    ap.add_argument('--bank', default=os.path.join(
        here, '..', 'results_opt', 'bank_current.json'))
    ap.add_argument('--runs', type=int, default=6)
    ap.add_argument('--seed', type=int, default=600000)
    ap.add_argument('--out', default=os.path.join(
        here, '..', 'results_opt', 'st_bias_state_check.json'))
    a = ap.parse_args()

    th = theta(a.bank)
    seeds = [a.seed + i for i in range(a.runs)]
    print('bank      : %s' % os.path.basename(a.bank))
    print('seeds     : %d..%d' % (seeds[0], seeds[-1]))
    print('quiet band: |w| < 0.16 deg/s, valid frames only\n')

    six, nine = [], []
    six0, nine0 = [], []
    for sd in seeds:
        six.append(one_run(th, sd, 0.0, 0.0, 4.84813681109536e-05))
        nine.append(one_run(th, sd, 2.35044305390979e-9, 1.63e-15,
                            4.84813681109536e-05))
        six0.append(one_run(th, sd, 0.0, 0.0, 0.0))
        nine0.append(one_run(th, sd, 2.35044305390979e-9, 1.63e-15, 0.0))

    print('--- bias present (bias_max = 10 arcsec/axis) ---')
    r6 = summarize('6-state (bias state frozen)', six)
    r9 = summarize('9-state (bias state active)', nine)

    print('\n--- no-bias regression (bias_max = 0) ---')
    r60 = summarize('6-state, no bias', six0)
    r90 = summarize('9-state, no bias', nine0)

    print('\nper-run tracker-bias estimate vs the drawn bias [arcsec]')
    for i in range(len(seeds)):
        print('  seed %d' % seeds[i])
        print('    head1 drawn %s  head2 drawn %s' %
              (np.round(nine[i]['d1'], 2), np.round(nine[i]['d2'], 2)))
        print('    9-state hat %s   |hat| %.2f"   err1 %5.2f"  err2 %5.2f"' %
              (np.round(nine[i]['hat'], 2), np.linalg.norm(nine[i]['hat']),
               nine[i]['e1'], nine[i]['e2']))

    summary = dict(seeds=seeds, six=r6, nine=r9, six_no_bias=r60,
                   nine_no_bias=r90,
                   per_run=[dict(seed=int(s),
                                 six=_jsonable(six[i]),
                                 nine=_jsonable(nine[i]))
                            for i, s in enumerate(seeds)])
    with open(a.out, 'w') as f:
        json.dump(summary, f, indent=2)
    print('\nwrote %s' % a.out)


if __name__ == '__main__':
    main()