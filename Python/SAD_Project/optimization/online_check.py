"""QRAUKF-002 (on-line tuning) against the off-line preset, on two missions.

The on-line loop adapts the filter from the innovation stream alone (no truth);
``optimization/online_mission.py`` carries the machinery and the historical
"golden" rig.  This driver answers the question the current work needs:

  * the golden rig (TERMA tracker, IMU, single filter), where the study started;
  * the flight rig (catalogue tracker at 5 Hz framing, the two-member bank, the
    current guidance),

both on the same CRN, off-line preset against on-line loop.

    PYTHONPATH=SAD_Project/python:$PWD python -m \
        SAD_Project.optimization.online_check --n 30
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'python'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'Python'))

import SAD_Project.optimization.bank_optimizer as B
import SAD_Project.optimization.bank_params as BP
from SAD_Project.optimization.online_mission import (run_offline, run_online,
                                                     default_bp)


def table(tag, off, on, logs, wall, n):
    def stat(res, key):
        a = np.asarray(res[key], dtype=float) * 3600.0
        return np.median(a), np.percentile(a, 90), np.max(a)
    o = stat(off, 'est_att_rms_track')
    v = stat(on, 'est_att_rms_track')
    oq = stat(off, 'est_att_rms_quiet')
    vq = stat(on, 'est_att_rms_quiet')
    ch = np.mean([sum(1 for i in logs.get(r, []) if i.get('changed'))
                  for r in range(n)])
    print('%-26s  track rms  median %6.0f -> %6.0f"  p90 %6.0f -> %6.0f"  '
          'worst %7.0f -> %7.0f"' % (tag, o[0], v[0], o[1], v[1], o[2], v[2]))
    print('%-26s  quiet rms  median %6.0f -> %6.0f"   params changed %4.1f/run   '
          '%.2f s/run' % ('', oq[0], vq[0], ch, wall / n))
    return dict(tag=tag, off=o, on=v, off_quiet=oq, on_quiet=vq,
                changes=float(ch), sec_per_run=wall / n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=30)
    ap.add_argument('--seed', type=int, default=100042)
    ap.add_argument('--variant', default='hybrid',
                    choices=['imu', 'actuator', 'hybrid'])
    ap.add_argument('--json', default=None)
    a = ap.parse_args()

    rows = []

    # ---- the historical golden rig ---------------------------------------
    bp = default_bp(a.variant)
    t0 = time.perf_counter()
    off = run_offline(a.variant, N=a.n, seed=a.seed, bp=bp)
    t1 = time.perf_counter()
    on, logs = run_online(a.variant, N=a.n, seed=a.seed, bp=bp)
    t2 = time.perf_counter()
    rows.append(table('golden rig (off/on)', off, on, logs, (t2 - t1) + (t1 - t0),
                      a.n))

    # ---- the flight rig ---------------------------------------------------
    J = json.load(open(os.path.join(os.path.dirname(__file__), '..',
                                    'results_opt', 'bank_current.json')))
    names, _, _ = BP.space(4)
    th = np.array([J['params'][n] for n in names], float)
    bpf = B._bp(th, 4, True)
    t0 = time.perf_counter()
    off = run_offline(a.variant, N=a.n, seed=a.seed, bp=bpf)
    t1 = time.perf_counter()
    on, logs = run_online(a.variant, N=a.n, seed=a.seed, bp=bpf)
    t2 = time.perf_counter()
    rows.append(table('flight rig (off/on)', off, on, logs, (t2 - t1) + (t1 - t0),
                      a.n))

    if a.json:
        json.dump(rows, open(a.json, 'w'), indent=1)
        print('wrote %s' % a.json)


if __name__ == '__main__':
    main()