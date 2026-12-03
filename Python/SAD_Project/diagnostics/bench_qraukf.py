"""Microbenchmark the QRAUKF step, in isolation from the mission.

The mission kernel spends ~93 % of its time in ``qraukf_step`` at the
two-head / 0.2 s design point, so a filter speed-up is a kernel speed-up.
This driver calls the pybind ``qraukf_step`` directly on a synthetic, steady
stream and reports microseconds per step.  It is the baseline the branch
``perf/qraukf-fast`` is measured against.

The stream is deliberately *steady and consistent* (identity attitude, 0.7"
frame noise, 5 Hz, both heads valid 80 % of the time, primary 90 %) so the
filter stays on the normal update path; gate/Huber/coast branches are not the
target of the benchmark.  The same seed and stream are used for every variant,
so the numbers are paired.

    PYTHONPATH=.:SAD_Project/python env/bin/python \
        -m SAD_Project.diagnostics.bench_qraukf --rows 20000 --reps 5

Writes ``results_diagnostics/qraukf_bench.json``.  The state checksum at the
end of the stream is stored so a behaviour-preserving optimisation can be
checked against the baseline.

The profile that motivated the work (macOS ``sample``, 4.6k samples in
``qraukf_step``): the call graph is malloc/free-bound.  The measurement update
builds ``Eigen::Matrix<double, Dynamic, kSP>``, ``VectorXd``, ``MatrixXd``,
``Pxz``, ``S``, ``R0``, ``Reff``, ``Seff``, ``Si``, ``K`` and ``dx`` on the
heap every fused frame and calls ``.inverse()`` three times.  The math itself
is small (3- and 6-d); the heap churn is not.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'python'))

import sad_py

HERE = os.path.dirname(__file__)
ROOT = os.path.join(HERE, '..')
DEFAULT_OUT = os.path.join(ROOT, 'results_diagnostics', 'qraukf_bench.json')


def _stream(rows, seed=1):
    """Synthetic sensor stream: steady attitude, 5 Hz, two heads."""
    rng = np.random.default_rng(seed)

    def q_noise(sig):
        a = sig * rng.standard_normal(3)
        q = np.array([0.5 * a[0], 0.5 * a[1], 0.5 * a[2], 1.0])
        return q / np.linalg.norm(q)

    q1 = [q_noise(2e-4) for _ in range(rows)]
    q2 = [q_noise(2e-4) for _ in range(rows)]
    v1 = rng.random(rows) < 0.90
    v2 = rng.random(rows) < 0.80
    w = rng.standard_normal((rows, 3)) * 1e-5 + np.array([1e-4, -2e-4, 3e-4])
    return q1, q2, v1, v2, w


def _params(heads, adapt, bank_m0=True):
    """Production-ish QRAUKF parameters, optionally the two-head design point."""
    d = sad_py.default_qraukf_params()
    p = sad_py.QraUkfParams()
    for k, v in d.items():
        if hasattr(p, k):
            try:
                setattr(p, k, v)
            except Exception:
                pass
    p.enabled = True
    p.n_st_heads = int(heads)
    p.adapt = bool(adapt)
    p.rate_source = sad_py.QraRateSource.Imu
    if bank_m0:
        # m0 of results_opt/bank_result_bank4_twohead_v2.json
        p.gamma = 208.1236087261761
        p.alpha = 0.0068190368860280475
        p.q_obs = 3.494442466140432e-11
        p.q_gyro = 7.748387909738852e-10
        p.q_bias = 7.92567787575204e-13
        p.rho = 0.014658667111642688
        p.huber_delta = 1.639638479084718
    return p


def _run(p, stream, rows, reps, warm=200):
    """Best-of-``reps`` wall time and a state checksum after the stream."""
    q1, q2, v1, v2, w = stream
    # Pre-build the inputs once: the Python/pybind call overhead is constant
    # across variants and is not what the branch optimises.
    us = [sad_py.QraUkfInput() for _ in range(rows)]
    for i in range(rows):
        u = us[i]
        u.q_meas = q1[i]
        u.q_valid = bool(v1[i])
        u.omega_meas = w[i]
        u.dt = 0.2
        u.meas_sigma = 1e-4
        if p.n_st_heads >= 2:
            u.q_meas2 = q2[i]
            u.q_valid2 = bool(v2[i])
            u.meas_sigma2 = 1e-4
            u.st_head2 = 1

    best = float('inf')
    checksum = None
    for _ in range(reps):
        s = sad_py.QraUkfState()
        sad_py.qraukf_init(s, p)
        y = sad_py.QraUkfOutput()
        t0 = time.perf_counter()
        for i in range(rows):
            sad_py.qraukf_step(us[i], s, y, 0.2)
        dt = time.perf_counter() - t0
        best = min(best, dt)
        checksum = dict(
            q=[float(x) for x in s.q],
            bias=[float(x) for x in s.bias],
            st_bias=[[float(x) for x in row] for row in np.asarray(s.st_bias_all)],
            P_checksum=float(np.asarray(s.P).sum()),
            P_frob=float(np.linalg.norm(np.asarray(s.P))),
            r_diag=[float(x) for x in s.r_diag],
            last_nis=float(s.last_nis),
            used=int(s.measurements_used),
            rejected=int(s.measurements_rejected),
        )
    return best, checksum


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--rows', type=int, default=20000)
    ap.add_argument('--reps', type=int, default=5)
    ap.add_argument('--out', default=DEFAULT_OUT)
    a = ap.parse_args()

    stream = _stream(a.rows)
    out = dict(rows=a.rows, reps=a.reps, results={})
    print('QRAUKF microbenchmark: rows=%d reps=%d (best of reps)'
          % (a.rows, a.reps))
    print('%-28s %12s %14s %10s' % ('variant', 'ms', 'us/step', 'x baseline'))
    base = None
    for heads in (1, 2):
        for adapt in (True, False):
            key = 'heads%d_adapt%s' % (heads, 'on' if adapt else 'off')
            p = _params(heads, adapt)
            best, chk = _run(p, stream, a.rows, a.reps)
            us = 1e6 * best / a.rows
            if base is None:
                base = us
            out['results'][key] = dict(ms=1e3 * best, us_per_step=us,
                                       checksum=chk)
            print('%-28s %12.2f %14.3f %10.2f'
                  % (key, 1e3 * best, us, base / us))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, 'w', encoding='utf-8') as f:
        json.dump(out, f, indent=2)
    print('\nwrote %s' % a.out)


if __name__ == '__main__':
    main()