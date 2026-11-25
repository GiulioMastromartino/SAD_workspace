"""Paired comparison of two bank vectors on held-out seeds.

    python -m SAD_Project.optimization.bank_compare --old <a.json> --new <b.json>

Reports the optimiser score (0.5 track + 0.5 settle + 0.25 max + mounting cost),
the answer and coast components, the per-member split of the published estimate,
and the error budget of the winner -- all on seeds the searches never saw.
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
import SAD_Project.optimization.st_mounting as SM
import sad_py

VALID_SEEDS = [100007, 100008, 100009, 100010]


def theta(path):
    J = json.load(open(path))
    names, _, _ = BP.space(4)
    return np.array([J['params'][n] for n in names], float), J


def compare(label, th, runs=30):
    cs, es, ps = [], [], []
    for k in VALID_SEEDS:
        c, e, p = B.evaluate(th, 4, runs, k, True)
        cs.append(c); es.append(e); ps.append(p)
    return np.mean(cs), np.mean(es), np.std(es, ddof=1) / np.sqrt(len(es)), np.mean(ps)


def budget(label, th, seed=4242):
    r = sad_py.run_mission_batch(1, seed, B._bp(th, 4, True))
    g = lambda k: float(np.nanmean(np.asarray(r[k], float)))
    print('%-16s overall %7.4f  fresh %7.4f  coast %6.3f  max %6.2f  floor %4.0f"  frame %5.0f"'
          % (label, g('est_att_rms'), g('est_att_rms_obs'), g('est_att_rms_coast'),
             g('est_att_max'), 3600 * SM.floor_deg(r), 3600 * SM.frame_error_deg(r)))
    r4 = sad_py.run_mission_batch(4, seed, B._bp(th, 4, True))
    print(BP.report(r4, 4).rstrip())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--old', default=os.path.join(os.path.dirname(__file__), '..',
                                                  'results_opt', 'bank_current.json'))
    ap.add_argument('--new', default=os.path.join(os.path.dirname(__file__), '..',
                                                  'results_opt', 'bank_result_bank4_lim8.json'))
    ap.add_argument('--runs', type=int, default=30)
    a = ap.parse_args()

    th_old, J_old = theta(a.old)
    th_new, J_new = theta(a.new)
    print('%-10s %10s %10s %10s %8s' % ('vector', 'cost', 'err [deg]', 'sem', 'duty pen'))
    for label, th in (('old (no limiter)', th_old), ('new (limit 8)', th_new)):
        c, e, s, p = compare(label, th, a.runs)
        print('%-10s %10.4f %10.4f %10.4f %8.4f' % (label, c, e, s, p))
    print('\nheld-out validation of the searches : old %.4f +- %.4f | new %.4f +- %.4f'
          % (J_old.get('val_err_deg', float('nan')), J_old.get('val_err_sem', float('nan')),
             J_new.get('val_err_deg', float('nan')), J_new.get('val_err_sem', float('nan'))))
    print()
    budget('old', th_old)
    budget('new', th_new)


if __name__ == '__main__':
    main()