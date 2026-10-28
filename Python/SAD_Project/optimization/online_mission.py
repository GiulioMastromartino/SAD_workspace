"""QRAUKF-002: on-line tuning inside the closed-loop mission batch.

The on-line vs off-line study in ``docs/ONLINE_QRAUKF_PLAN.md`` runs on the
estimator *kernel*: a recorded sensor stream replayed through the filter,
open loop, 600 s.  That is the right rig for a truth-free objective -- it is
cheap enough for a correlation study -- but it cannot answer the question the
report actually cares about: *does the on-line loop lower the mission error?*

This module runs the same on-line loop inside :func:`sad_py.run_mission_batch`.
The differences from the kernel rig are exactly the ones that matter:

* the filter is the live one, driven by the closed-loop plant;
* the stream the candidates are scored on is the mission's own track-phase
  stream, recorded at filter rate (13 doubles per fused update);
* the parameters that the search accepts are applied to the running filter at
  the horizon boundary, so the reported error is the real closed-loop error.

The search itself is unchanged: :class:`OnlineCMAES` with the same log-space
parameterisation, trust region, penalty and "beat the applied theta" rule.
Only the scorer is swapped -- :func:`sad_py.replay_qraukf` runs the *flight*
filter instead of the numpy port, which makes a 1000-run Monte Carlo
affordable (the numpy replay is ~50x slower).

Truth is never used: the objective is the innovation likelihood
``mean(log det S + z' S^-1 z)`` over the recorded stream, and the acceptance
rule compares candidate scores only.
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np

import sad_py

from .online_qraukf import DEFAULT_PARAMS, OnlineCMAES, _RATE_SOURCE
from .qraukf_params import space, tuned_theta, online_tuned_theta

J_NORMS = {'nll': 0, 'S': 1, 'R': 2}

# Every field exposed on ``sad_py.QraUkfParams``.  A parameter swap has to
# preserve the ones the tuning does not own (gates, p0, coast, rate source),
# otherwise the on-line loop would silently change the filter it is tuning.
_FIELDS = (
    'alpha', 'beta', 'kappa', 'gamma', 'q_obs', 'q_gyro', 'q_bias', 'q_rate',
    'q_att', 'p0_att', 'p0_bias', 'p0_rate', 'r_rate', 'gate_rate_sigma',
    'gate_sigma', 'gate_bias_sigma', 'huber_delta', 'adapt', 'rho', 'r_min',
    'r_max', 'q_factor_min', 'q_factor_max', 'coast_inflate', 'coast_cap',
    'ca_model', 'rate_source', 'inertia', 'q0', 'enabled',
)


def copy_params(src):
    """A detached ``QraUkfParams`` with every bound field copied."""
    p = sad_py.QraUkfParams()
    for a in _FIELDS:
        setattr(p, a, getattr(src, a))
    return p


def apply_theta(p, theta, variant):
    """Write a tuning vector into ``p``, leaving non-tunables untouched.

    Mirrors :func:`params_from_theta` field for field, but on an existing
    parameter object so that the mission's own gates and priors survive.
    """
    names, _, _ = space(variant)
    d = dict(zip(names, [float(x) for x in theta]))
    p.alpha = d['alpha']
    p.beta = 2.0
    p.kappa = 0.0
    p.gamma = d['gamma']
    p.q_obs = d['q_obs']
    p.rho = d['rho']
    p.huber_delta = d['delta']
    p.adapt = True
    if 'q_gyro' in d:
        p.q_gyro = d['q_gyro']
        p.q_bias = d['q_bias']
    if 'q_rate' in d:
        p.q_rate = d['q_rate']
        p.q_att = d['q_att']
    if 'r_rate' in d:
        p.r_rate = d['r_rate']
    return p


def default_bp(variant, **overrides):
    """The mission batch the report's golden runs use, with ``variant``."""
    from .objective import build_batch_params
    from .params import DEFAULTS
    from .qraukf_optimizer import apply_theta as _apply

    bp, _ = build_batch_params(np.array(DEFAULTS, float), disperse=True,
                               timing=False, estimator=True)
    _apply(bp, tuned_theta(variant), variant)
    for k, v in overrides.items():
        setattr(bp, k, v)
    return bp


def run_online(variant='hybrid', N=100, seed=100042, bp=None, theta0=None,
               horizon=1000, warmup=20, j_norm='nll', **tuner_kw):
    """Run ``N`` closed-loop missions with the on-line loop active.

    Returns ``(result, logs)``: the usual ``run_mission_batch`` dict, and one
    list of relaunch records per run.
    """
    if bp is None:
        bp = default_bp(variant)
    bp.online_tune = True
    bp.online_horizon = int(horizon)
    if j_norm not in J_NORMS:
        raise ValueError(f'j_norm must be one of {sorted(J_NORMS)}')

    start = (tuned_theta(variant) if theta0 is None
             else np.asarray(theta0, dtype=float))
    state = {'run': -1, 'rows': None, 'pcur': None, 'tuner': None}
    logs = {}

    def hook(run, t, rows, pcur):
        if state['run'] != run:
            state['run'] = run
            state['rows'] = None
            state['pcur'] = pcur
            state['tuner'] = OnlineCMAES(
                variant, start=start, buffer_size=None,
                scorer=lambda th: sad_py.replay_qraukf(
                    state['rows'],
                    apply_theta(copy_params(state['pcur']), th, variant),
                    warmup, J_NORMS[j_norm]),
                n_ready=lambda: 0 if state['rows'] is None else len(state['rows']),
                **tuner_kw)
            logs[run] = []
        state['rows'] = np.asarray(rows)
        state['pcur'] = pcur
        info = state['tuner'].relaunch('horizon')
        info['t'] = float(t)
        logs[run].append(info)
        if info.get('changed'):
            apply_theta(pcur, state['tuner'].best_theta, variant)
        return pcur

    res = sad_py.run_mission_batch(int(N), int(seed), bp, hook)
    return res, logs


def run_offline(variant='hybrid', N=100, seed=100042, bp=None):
    """The off-line preset on the same CRN."""
    if bp is None:
        bp = default_bp(variant)
    bp.online_tune = False
    return sad_py.run_mission_batch(int(N), int(seed), bp)


def _summary(res):
    out = {}
    for key in ('est_att_rms_track', 'est_att_rms_settle', 'est_att_max'):
        a = np.asarray(res[key], dtype=float) * 3600.0
        out[key] = {
            'best': float(np.min(a)),
            'p10': float(np.percentile(a, 10)),
            'p50': float(np.median(a)),
            'p90': float(np.percentile(a, 90)),
            'worst': float(np.max(a)),
        }
    return out


def compare(variant='hybrid', N=100, seed=100042, horizon=1000,
            j_norm='nll', verbose=True, **tuner_kw):
    """Off-line preset vs on-line loop over the same ``N`` mission runs."""
    bp = default_bp(variant)
    off = run_offline(variant, N=N, seed=seed, bp=bp)
    on, logs = run_online(variant, N=N, seed=seed, bp=bp, horizon=horizon,
                          j_norm=j_norm, **tuner_kw)
    out = {
        'variant': variant, 'N': int(N), 'seed': int(seed),
        'horizon': int(horizon), 'j_norm': j_norm,
        'theta0': [float(x) for x in tuned_theta(variant)],
        'theta_online0': [float(x) for x in online_tuned_theta(variant)],
        'offline': _summary(off),
        'online': _summary(on),
        'relaunches_per_run': [len(logs.get(r, [])) for r in range(int(N))],
        'changes_per_run': [sum(1 for i in logs.get(r, []) if i.get('changed'))
                            for r in range(int(N))],
        'final_theta': [[float(x) for x in logs[r][-1]['theta']]
                        if logs.get(r) else None for r in range(int(N))],
        'per_run': {
            'offline': {k: [float(x) * 3600.0 for x in off[k]]
                        for k in ('est_att_rms_track', 'est_att_rms_settle',
                                  'est_att_max')},
            'online': {k: [float(x) * 3600.0 for x in on[k]]
                       for k in ('est_att_rms_track', 'est_att_rms_settle',
                                 'est_att_max')},
        },
        'failed': {'offline': int(np.sum(np.asarray(off['failed']) != 0)),
                   'online': int(np.sum(np.asarray(on['failed']) != 0))},
    }
    if verbose:
        print(f'=== {variant}: off-line preset vs on-line, '
              f'N={N}, seed={seed}, H={horizon}, J={j_norm}')
        print(f'{"":10s} {"best":>9s} {"p10":>9s} {"p50":>9s} '
              f'{"p90":>9s} {"worst":>9s}')
        for phase in ('est_att_rms_track', 'est_att_rms_settle', 'est_att_max'):
            for pol in ('offline', 'online'):
                s = out[pol][phase]
                print(f'{phase[8:]+"/"+pol:10s} {s["best"]:9.1f} {s["p10"]:9.1f} '
                      f'{s["p50"]:9.1f} {s["p90"]:9.1f} {s["worst"]:9.1f}')
        r = (out['online']['est_att_rms_track']['p50'] /
             out['offline']['est_att_rms_track']['p50'])
        print(f'track p50 ratio online/offline: {r:.4f}')
        ch = out['changes_per_run']
        print(f'relaunches/run {np.mean(out["relaunches_per_run"]):.1f}, '
              f'parameter changes/run {np.mean(ch):.1f}')
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--variant', default='hybrid',
                    choices=['imu', 'actuator', 'hybrid'])
    ap.add_argument('--N', type=int, default=100)
    ap.add_argument('--seed', type=int, default=100042)
    ap.add_argument('--horizon', type=int, default=1000)
    ap.add_argument('--j-norm', default='nll', choices=sorted(J_NORMS))
    ap.add_argument('--popsize', type=int, default=6)
    ap.add_argument('--sigma0', type=float, default=0.15)
    ap.add_argument('--sigma0-first', type=float, default=0.4)
    ap.add_argument('--trust-region', type=float, default=2.0)
    ap.add_argument('--lam', type=float, default=0.1)
    ap.add_argument('--out', default=None)
    a = ap.parse_args(argv)

    from ..core import config as C
    C.STAR_TRACKER_MODEL = 'terma'
    C.IMU_MODEL = 'safran'

    out = compare(a.variant, N=a.N, seed=a.seed, horizon=a.horizon,
                  j_norm=a.j_norm, popsize=a.popsize, sigma0=a.sigma0,
                  sigma0_first=a.sigma0_first,
                  trust_region=a.trust_region, lam=a.lam)
    if a.out:
        os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
        with open(a.out, 'w') as f:
            json.dump(out, f, indent=1)
        print(f'wrote {a.out}')
    return out


if __name__ == '__main__':
    main()
