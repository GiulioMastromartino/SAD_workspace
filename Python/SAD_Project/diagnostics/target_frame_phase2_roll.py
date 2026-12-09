"""Phase 2 roll-sensitivity gate.

For the frozen 6-run truth-PID states, build the two-head star-tracker
covariance in the body frame from the C++ sensor parameters, rotate it about
the body boresight over roll phi, and report
f(phi) = tr(J Sigma_att(phi) J^T) and the per-axis ratios.

The current catalogue model has isotropic per-axis sigma unless
``st_perf_sigma_deg`` is populated.  The gate therefore normally reports a
ratio of 1.0 and skips the roll-optimization arms; set ``--roll-ratio`` > 1 to
evaluate a future anisotropic tracker.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, '..')
sys.path.insert(0, os.path.join(HERE, '..', '..'))
sys.path.insert(0, os.path.join(HERE, '..', 'python'))

import sad_py
import SAD_Project.optimization.pointing_map as PM
from SAD_Project.optimization import bank_optimizer as B

OUT = os.path.join(ROOT, 'results_diagnostics', 'target_frame', 'phase2')
BANK = os.path.join(ROOT, 'results_opt', 'bank_result_bank4_twohead_v2.json')
SEED = 990000
RUNS = 6
PHI = np.linspace(0.0, 2.0 * np.pi, 25)[:-1]
GATE = 1.3


def _bank_theta():
    d = json.load(open(BANK))
    return np.array([d['params'][n] for n in B.BP.space(4)[0]], float)


def _cov_body(sig_cross, sig_about, sigma_bias):
    # Sensor z is the boresight; cross-boresight axes are x/y.
    S = np.diag([sig_cross ** 2, sig_cross ** 2, sig_about ** 2])
    A1 = np.asarray(sad_py.catalogue_ASB_from_angles(53.5, 145.0))
    A2 = np.asarray(sad_py.catalogue_ASB_from_angles(100.0, 180.0))
    C1 = A1.T @ S @ A1
    C2 = A2.T @ S @ A2
    C = np.linalg.inv(np.linalg.inv(C1) + np.linalg.inv(C2))
    return C + sigma_bias ** 2 * np.eye(3)


def _Rx(phi):
    c, s = np.cos(phi), np.sin(phi)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def _Rbi(q):
    # quaternion body-from-inertial, same convention as pointing_map.body_x
    x, y, z, w = q / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y + z * w), 2 * (x * z - y * w)],
        [2 * (x * y - z * w), 1 - 2 * (x * x + z * z), 2 * (y * z + x * w)],
        [2 * (x * z + y * w), 2 * (y * z - x * w), 1 - 2 * (x * x + y * y)]])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--roll-ratio', type=float, default=1.0,
                    help='about-boresight sigma / cross-boresight sigma')
    ap.add_argument('--sig-cross-as', type=float, default=1.7 / 3.0,
                    help='cross-boresight 1-sigma [arcsec]')
    ap.add_argument('--sig-bias-as', type=float, default=1.4,
                    help='isotropic gyro-bias attitude contribution [arcsec]')
    ap.add_argument('--subsample', type=int, default=10)
    ap.add_argument('--out', default=OUT)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    th = _bank_theta()
    sig_cross = np.radians(a.sig_cross_as / 3600.0)
    sig_about = sig_cross * a.roll_ratio
    sig_bias = np.radians(a.sig_bias_as / 3600.0)
    Cb = _cov_body(sig_cross, sig_about, sig_bias)
    per = {0: [], 1: []}
    axis = {0: [], 1: []}
    for k in range(RUNS):
        t, q, rv, vis, keep = PM.run(
            th, dt=0.2, seed=SEED + k, ctrl_est=False, two=True, imu=2,
            maneuver_t0=600.0, maneuver_t2=6840.0, roll=True, variant='imu')
        lab, wins = PM.passes(t, vis)
        for pr in range(2):
            idx = np.flatnonzero((lab == pr) & keep)[::max(1, a.subsample)]
            for i in idx:
                gp = PM.ground_pointing(t[i], rv[i], PM.body_x(q[i]),
                                        floor_deg=1.0)
                if not gp['valid']:
                    continue
                J = gp['J']
                Rbi = _Rbi(q[i])
                f = np.empty(len(PHI))
                fc = np.empty(len(PHI))
                fi = np.empty(len(PHI))
                for j, ph in enumerate(PHI):
                    # new body = R_x(phi) * old body
                    Rbi2 = _Rx(ph) @ Rbi
                    Ci = Rbi2.T @ Cb @ Rbi2
                    S = J @ Ci @ J.T
                    f[j] = np.trace(S)
                    fc[j] = S[0, 0]
                    fi[j] = S[1, 1]
                per[pr].append(float(f.max() / max(f.min(), 1e-30)))
                axis[pr].append((float(fc.max() / max(fc.min(), 1e-30)),
                                 float(fi.max() / max(fi.min(), 1e-30))))
    out = {'branch': 'feat/target-frame-pointing', 'phase': 2,
           'seed': SEED, 'runs': RUNS,
           'sigma_cross_as': a.sig_cross_as,
           'roll_ratio': a.roll_ratio,
           'sigma_bias_as': a.sig_bias_as,
           'gate_threshold': GATE,
           'passes': {}}
    for pr in range(2):
        r = np.asarray(per[pr])
        ax = np.asarray(axis[pr])
        out['passes'][f'pass{pr + 1}'] = {
            'n': int(r.size),
            'ratio_p50': float(np.percentile(r, 50)),
            'ratio_p95': float(np.percentile(r, 95)),
            'cross_ratio_p50': float(np.percentile(ax[:, 0], 50)),
            'inplane_ratio_p50': float(np.percentile(ax[:, 1], 50)),
        }
    inplane_med = max(out['passes'][p]['inplane_ratio_p50'] for p in out['passes'])
    out['gate_pass'] = bool(inplane_med >= GATE)
    out['reason'] = ('in-plane roll ratio median %.3f < %.2f' %
                     (inplane_med, GATE) if not out['gate_pass'] else
                     'in-plane roll ratio median %.3f >= %.2f' %
                     (inplane_med, GATE))
    with open(os.path.join(a.out, 'metrics.json'), 'w') as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))
    print('written:', a.out)


if __name__ == '__main__':
    main()