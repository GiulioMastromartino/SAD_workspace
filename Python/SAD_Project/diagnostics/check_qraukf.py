"""Paired held-out validation of the QRAUKF against the production AttUkf.

The campaign is paired: every filter sees the same initial condition and the
same star-tracker realisation, because the mission batch derives both from
(seed, run) and the estimator is telemetry only.  The three configurations
are

    attukf    the mission-wide CMA-ES optimum of optimization/est_optimizer.py
    qraukf_start   the QRAUKF start point (QRAUKF_PROPOSAL section 6)
    qraukf    the mission-wide CMA-ES optimum of
              optimization/qraukf_optimizer.py

for each rate source (imu / actuator / hybrid).  The seeds are held out: none
of them appears in either optimizer's search.

Usage:
    env/bin/python3.11 SAD_Project/diagnostics/check_qraukf.py \
        --reps 5 --N 50 --out SAD_Project/results_opt/qraukf_validation.json
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'python'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import sad_py
from SAD_Project.optimization.objective import build_batch_params
from SAD_Project.optimization.params import DEFAULTS
from SAD_Project.optimization.qraukf_params import (space, tuned_theta,
                                                    VARIANT_CODE)
from SAD_Project.optimization.qraukf_optimizer import apply_theta

ROOT = os.path.join(os.path.dirname(__file__), '..')
RESULTS = os.path.join(ROOT, 'results_opt')
VARIANTS = ('imu', 'actuator', 'hybrid')


def _load_json(name):
    with open(os.path.join(RESULTS, name)) as f:
        return json.load(f)


def _attukf_bp(variant, theta_mission):
    d = _load_json('est_result_%s.json' % variant)
    p = d['params']
    bp, _ = build_batch_params(np.array(theta_mission, float),
                               disperse=True, estimator=True)
    bp.att_ukf = True
    bp.est_qraukf = False
    bp.est_variant = VARIANT_CODE[variant]
    bp.ukf_gamma = p['gamma']
    bp.ukf_alpha = p['alpha']
    bp.ukf_q_obs = p['q_obs']
    if variant == 'imu':
        bp.ukf_q_gyro = p['q_gyro']
        bp.ukf_q_bias = p['q_bias']
    elif variant == 'actuator':
        bp.ukf_q_rate = p['q_rate']
        bp.ukf_q_att = p['q_att']
    else:
        bp.ukf_q_rate = p['q_rate']
        bp.ukf_q_att = p['q_att']
        bp.ukf_r_rate = p['r_rate']
    return bp


def _qraukf_bp(variant, theta_qraukf, theta_mission):
    bp, _ = build_batch_params(np.array(theta_mission, float),
                               disperse=True, estimator=True)
    apply_theta(bp, np.array(theta_qraukf, float), variant)
    return bp


def _qraukf_theta(variant, tuned=True):
    if tuned:
        return tuned_theta(variant)
    names, _, defaults = space(variant)
    return list(defaults)


def _run(bp, N, seed):
    r = sad_py.run_mission_batch(N, seed, bp)
    return (np.array(r['est_att_rms_track'], float),
            np.array(r['est_att_rms_settle'], float),
            np.array(r['est_bias_rms'], float),
            np.array(r['est_att_max'], float))


def _fmt(x):
    return '%.5f' % x


def main(reps=5, N=50, seed0=200000, out=''):
    theta_mission = np.array(DEFAULTS, float)
    report = {'config': {'reps': reps, 'N': N, 'seed0': seed0,
                         'criteria': 'mission-wide RMS, held-out seeds'},
              'variants': {}}
    for variant in VARIANTS:
        att = []
        qs = []
        qt = []
        for k in range(reps):
            seed = seed0 + k
            att.append(_run(_attukf_bp(variant, theta_mission), N, seed))
            qs.append(_run(_qraukf_bp(variant, _qraukf_theta(variant, False),
                                      theta_mission), N, seed))
            qt.append(_run(_qraukf_bp(variant, _qraukf_theta(variant, True),
                                      theta_mission), N, seed))
        att = tuple(np.concatenate([x[i] for x in att]) for i in range(4))
        qs = tuple(np.concatenate([x[i] for x in qs]) for i in range(4))
        qt = tuple(np.concatenate([x[i] for x in qt]) for i in range(4))

        def stats(x):
            return (float(np.mean(x[0])), float(np.std(x[0], ddof=1) /
                                                np.sqrt(len(x[0]))),
                    float(np.mean(x[1])), float(np.std(x[1], ddof=1) /
                                                np.sqrt(len(x[1]))),
                    float(np.mean(x[2])), float(np.max(x[3])))

        dtr = qt[0] - att[0]
        dse = qt[1] - att[1]
        v = {
            'attukf': dict(zip(
                ('track', 'track_sem', 'settle', 'settle_sem', 'bias',
                 'max_err'), stats(att))),
            'qraukf_start': dict(zip(
                ('track', 'track_sem', 'settle', 'settle_sem', 'bias',
                 'max_err'), stats(qs))),
            'qraukf_tuned': dict(zip(
                ('track', 'track_sem', 'settle', 'settle_sem', 'bias',
                 'max_err'), stats(qt))),
            'paired_tuned_minus_attukf': {
                'track_mean': float(np.mean(dtr)),
                'track_sem': float(np.std(dtr, ddof=1) / np.sqrt(len(dtr))),
                'settle_mean': float(np.mean(dse)),
                'settle_sem': float(np.std(dse, ddof=1) / np.sqrt(len(dse))),
                'track_wins': int(np.sum(dtr < 0)),
                'settle_wins': int(np.sum(dse < 0)),
                'runs': int(len(dtr)),
            },
            'params': dict(zip(space(variant)[0],
                               _qraukf_theta(variant, True))),
        }
        report['variants'][variant] = v

        print('\n[%s]  %d runs' % (variant, len(dtr)))
        print('  filter              track          settle         bias'
              '        max')
        print('  AttUkf         %10.6f    %10.6f    %9.2e  %9.3f' %
              (v['attukf']['track'], v['attukf']['settle'],
               v['attukf']['bias'], v['attukf']['max_err']))
        print('  QRAUKF (start) %10.6f    %10.6f    %9.2e  %9.3f' %
              (v['qraukf_start']['track'], v['qraukf_start']['settle'],
               v['qraukf_start']['bias'], v['qraukf_start']['max_err']))
        print('  QRAUKF (tuned) %10.6f    %10.6f    %9.2e  %9.3f' %
              (v['qraukf_tuned']['track'], v['qraukf_tuned']['settle'],
               v['qraukf_tuned']['bias'], v['qraukf_tuned']['max_err']))
        print('  paired tuned-AttUkf: track %+0.6f +/- %.6f  '
              '(wins %d/%d), settle %+0.6f +/- %.6f  (wins %d/%d)' %
              (v['paired_tuned_minus_attukf']['track_mean'],
               v['paired_tuned_minus_attukf']['track_sem'],
               v['paired_tuned_minus_attukf']['track_wins'], len(dtr),
               v['paired_tuned_minus_attukf']['settle_mean'],
               v['paired_tuned_minus_attukf']['settle_sem'],
               v['paired_tuned_minus_attukf']['settle_wins'], len(dtr)))

    if out:
        os.makedirs(os.path.dirname(out), exist_ok=True)
        with open(out, 'w') as f:
            json.dump(report, f, indent=2)
        print('\nwritten: %s' % out)
    return report


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--reps', type=int, default=5)
    ap.add_argument('--N', type=int, default=50)
    ap.add_argument('--seed0', type=int, default=200000)
    ap.add_argument('--out', default=os.path.join(
        RESULTS, 'qraukf_validation.json'))
    a = ap.parse_args()
    main(a.reps, a.N, a.seed0, a.out)
