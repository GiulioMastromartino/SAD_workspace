"""Tracker-outage drill: how far the estimate drifts while the tracker is blind.

    python -m SAD_Project.optimization.outage_report --vectors a.json b.json

For each vector, on a couple of seeds:
  * the longest contiguous no-measurement window (the Earth-limb transit),
  * the error at the start of it, the peak reached, and the time to the peak,
  * the drift rate over the first 200 s (bias-dominated, the number the gyro
    bias estimate sets),
  * the overall / coasting RMS, for context.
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


def theta(path):
    J = json.load(open(path))
    names, _, _ = BP.space(4)
    return np.array([J['params'][n] for n in names], float)


def longest_outage(t, valid, dt_guess=1.0):
    out = valid < 0.5
    edges = np.flatnonzero(np.diff(np.r_[0, out.astype(np.int8), 0]))
    if len(edges) < 2:
        return None
    n = len(t) - 1
    runs = [(t[min(b, n)] - t[a], a, min(b, n))
            for a, b in zip(edges[::2], edges[1::2])]
    return max(runs)


def measure(path, seeds):
    th = theta(path)
    rows = []
    for sd in seeds:
        bp = B._bp(th, 4, True)
        bp.record_history = True
        r = sad_py.run_mission_batch(1, sd, bp)
        t = np.array(r['hist_t'])
        e = np.array(r['hist_est_err_deg'], float)
        sv = np.array(r['hist_st_valid'], float).ravel()
        g = lambda k: float(np.nanmean(np.asarray(r[k], float)))
        run = longest_outage(t, sv)
        row = dict(sd=sd, rms=g('est_att_rms'), coast=g('est_att_rms_coast'),
                   max=g('est_att_max'), bias=g('est_bias_rms'))
        if run is not None:
            d, a, b = run
            seg_t, seg_e = t[a:b + 1], e[a:b + 1]
            k = np.searchsorted(seg_t, seg_t[0] + min(200.0, d))
            row.update(dur=d, t0=seg_t[0], e0=seg_e[0], peak=np.nanmax(seg_e),
                       t_peak=seg_t[int(np.nanargmax(seg_e))] - seg_t[0],
                       drift=(np.nanmean(seg_e[max(k - 20, 0):k]) - seg_e[0]) /
                             max(min(200.0, d), 1e-9))
        rows.append(row)
    return rows


def main():
    here = os.path.dirname(__file__)
    ap = argparse.ArgumentParser()
    ap.add_argument('--vectors', nargs='+', default=[
        os.path.join(here, '..', 'results_opt', 'bank_current.json'),
        os.path.join(here, '..', 'results_opt', 'bank_result_bank4_qbias.json')])
    ap.add_argument('--seeds', nargs='+', type=int, default=[4242, 91])
    a = ap.parse_args()
    for path in a.vectors:
        rows = measure(path, a.seeds)
        print('\n%s' % os.path.basename(path))
        for r in rows:
            line = ('  seed %6d  rms %7.4f  coast %6.3f  max %6.2f  bias_err %8.2e'
                    % (r['sd'], r['rms'], r['coast'], r['max'], r['bias']))
            if 'dur' in r:
                line += (' | outage %5.0f s at %6.0f  err %.3f -> peak %.2f at +%.0f s'
                         '  drift %+.5f deg/s'
                         % (r['dur'], r['t0'], r['e0'], r['peak'], r['t_peak'], r['drift']))
            print(line)


if __name__ == '__main__':
    main()