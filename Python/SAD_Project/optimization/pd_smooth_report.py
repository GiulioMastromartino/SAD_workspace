"""Before/after the PD smoothness retune: controller peaks and estimator error.

    python -m SAD_Project.optimization.pd_smooth_report [--result ...] [--runs 2]

Compares the production PD gains (params.DEFAULTS) with the vector found by
the smoothness-weighted CMA (results_opt/opt_result.json), on the same mission
and the same seeds:

  * control smoothness   peak rate / acceleration, settle and track
  * pointing             cone RMS to the commanded target
  * estimator            attitude error of the tuned filter bank, and the worst
                         sample -- the reason smoother manoeuvres matter: the
                         gyro is sampled once per control interval, so a rate
                         change inside one interval is error the filter cannot see.
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'python'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'Python'))

import SAD_Project.optimization.params as PP
import SAD_Project.optimization.objective as OB
import sad_py

PD_KEYS = ['detumble_K', 'detumble_P', 'detumble_Ki', 'slew_K', 'slew_P', 'slew_Ki',
           'track_K', 'track_P', 'track_Ki']


def load_best(path):
    J = json.load(open(path))
    for key in ('params', 'best', 'theta', 'x'):
        if isinstance(J.get(key), dict):
            d = J[key]
            if all(k in d for k in PD_KEYS):
                return np.array([d[k] for k in PP.PARAM_NAMES], float), d
        if isinstance(J.get(key), list) and len(J[key]) == len(PP.PARAM_NAMES):
            return np.array(J[key], float), dict(zip(PP.PARAM_NAMES, J[key]))
    raise SystemExit('no parameter vector in %s' % path)


def run(theta, runs, seed, bank=True):
    bp, _ = OB.build_batch_params(np.array(theta, float), disperse=True,
                                  estimator=bank)
    if bank:
        import SAD_Project.optimization.bank_optimizer as B
        import SAD_Project.optimization.bank_params as BP
        names, _, _ = BP.space(4)
        J = json.load(open(os.path.join(os.path.dirname(__file__), '..',
                                        'results_opt', 'bank_current.json')))
        th = np.array([J['params'][n] for n in names], float)
        bp = B._bp(th, 4, True)
        for k in PD_KEYS:
            setattr(bp, k, float(theta[PP.PARAM_NAMES.index(k)]))
        bp.TS = float(theta[PP.PARAM_NAMES.index('TS')])
    return sad_py.run_mission_batch(int(runs), int(seed), bp)


def row(label, res):
    g = lambda k: np.nanmean(np.asarray(res[k], float)) if k in res else float('nan')
    print('%-22s jerk_s %7.1f  jerk_t %5.2f  blind %5.1f%%  settle %6.1f  '
          'cone %6.3f  est_rms %7.4f  est_max %7.2f'
          % (label, g('ctrl_jerk_rms_settle_deg_s3'), g('ctrl_jerk_rms_track_deg_s3'),
             100.0 * g('settle_blind_frac'), g('slew_settle'),
             g('point_ang_rms'), g('est_att_rms'), g('est_att_max')))


def main():
    here = os.path.dirname(__file__)
    ap = argparse.ArgumentParser()
    ap.add_argument('--result', default=os.path.join(here, '..', 'results_opt',
                                                     'opt_result.json'))
    ap.add_argument('--runs', type=int, default=2)
    ap.add_argument('--seed', type=int, default=4242)
    a = ap.parse_args()
    best, d = load_best(a.result)
    print('PD weights: detumble K/P %.3f/%.3f  slew K/P %.3f/%.3f  track K/P %.3f/%.3f  TS %.1f'
          % (d['detumble_K'], d['detumble_P'], d['slew_K'], d['slew_P'],
             d['track_K'], d['track_P'], d['TS']))
    print()
    row('before (production)', run(PP.DEFAULTS, a.runs, a.seed))
    row('after  (smoothness)', run(best, a.runs, a.seed))


if __name__ == '__main__':
    main()