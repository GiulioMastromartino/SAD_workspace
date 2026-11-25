"""Acceptance study for on-line QRAUKF tuning (QRAUKF-002, WP5).

Three configurations are compared on **common random numbers**, i.e. the same
sensor realisation:

1. ``static``  -- the off-line ``TUNED`` preset, frozen.
2. ``online``  -- ``OnlineQraUkf`` replaying the same stream, relaunching at
   horizon ends and on NIS-gate trips.
3. ``oracle``  -- a short off-line CMA-ES campaign on the *drifted* scenario,
   as the achievable ceiling.

The point of the oracle row is to separate "the on-line loop is badly tuned"
from "this parameter set cannot do better on this scenario".

Scenarios (``--scenario``):

    nominal    no drift, no anomaly (the no-regression check)
    drift      star-tracker sigma ramps linearly to ``--drift`` x
    anomaly    a permanent 1 mrad body-frame bias step at ``--anomaly-at``
    both       drift and anomaly

Usage::

    env/bin/python3.11 -m SAD_Project.optimization.online_qraukf_bench \\
        --variant imu --scenario drift --drift 3.0 --duration 600
"""
from __future__ import annotations

import json
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'python'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

import cma

import sad_py
from SAD_Project.optimization.online_qraukf import (
    OnlineQraUkf, qmul, qconj, q_to_rotvec)
from SAD_Project.optimization.qraukf_params import (
    space as qraukf_space, tuned_theta)
from SAD_Project.optimization.est_kernel_optimizer import (
    evaluate_kernel, make_options, make_batch_params)


def _angle_deg(qa, qb):
    """Angle between two quaternions [deg], same convention as the kernel."""
    return math.degrees(float(np.linalg.norm(
        q_to_rotvec(qmul(np.asarray(qa, float), qconj(np.asarray(qb, float)))))))


def _rms(a):
    a = np.asarray(a, dtype=float)
    a = a[np.isfinite(a)]
    return float(np.sqrt(np.mean(a * a))) if a.size else float('nan')


def _kpis(err, phase):
    err = np.asarray(err, dtype=float)
    phase = np.asarray(phase, dtype=int)
    track = err[phase == 2]
    settle = err[phase != 2]
    return {
        'track_deg': _rms(track),
        'settle_deg': _rms(settle),
        'overall_deg': _rms(err),
        'max_deg': float(np.nanmax(err)) if err.size else float('nan'),
        'n': int(err.size),
    }


def _scenario_options(scenario, drift, anomaly_at, anomaly_scale,
                      anomaly_duration=60.0, **kw):
    opt = make_options(**kw)
    opt.record_history = True
    if scenario in ('drift', 'both'):
        opt.st_sigma_drift = float(drift)
    if scenario in ('anomaly', 'both'):
        opt.anomaly_at_t = float(anomaly_at)
        opt.anomaly_duration = float(anomaly_duration)
        opt.anomaly_scale = float(anomaly_scale)
    return opt


def _stream(res):
    """Unpack the recorded sensor stream from a kernel result."""
    return {
        'q_meas': np.array(res['hist_q_meas']).reshape(-1, 4),
        'omega': np.array(res['hist_omega']).reshape(-1, 3),
        'tau': np.array(res['hist_tau']).reshape(-1, 3),
        'valid': np.array(res['hist_st_valid']),
        'sigma': np.array(res['hist_sigma']),
        'truth': np.array(res['hist_q']).reshape(-1, 4),
        'phase': np.array(res['hist_phase']),
        't': np.array(res['hist_t']),
    }


def _run_online(stream, variant, dt, tuner_kwargs):
    loop = OnlineQraUkf(variant=variant, tuner_kwargs=tuner_kwargs)
    err = np.empty(len(stream['valid']))
    for k in range(len(stream['valid'])):
        out = loop.step(stream['q_meas'][k], stream['omega'][k],
                        stream['tau'][k], stream['valid'][k] > 0, dt,
                        meas_sigma=float(stream['sigma'][k]))
        err[k] = (_angle_deg(stream['truth'][k], out['q_hat'])
                  if out['initialized'] else np.nan)
    return loop, err


def _recovery_updates(err, phase, t, anomaly_at, anomaly_end, nominal_track,
                      window=100):
    """Track updates after the anomaly ends until the RMS is within 10 %.

    Measured against the *nominal track* RMS, not the settle RMS: after the
    disturbance clears, the filter has to come back to its steady-state
    tracking accuracy, and comparing a track error with a detumble/slew error
    would trivially "pass".  Returns ``None`` when the window never settles.
    """
    if anomaly_at is None or not np.isfinite(nominal_track):
        return None
    start = int(np.searchsorted(t, anomaly_end))
    n = len(err)
    for k in range(start, n - window):
        seg = err[k:k + window]
        ph = phase[k:k + window]
        seg = seg[ph == 2]
        if seg.size == 0:
            continue
        if np.all(np.isfinite(seg)) and _rms(seg) <= 1.10 * nominal_track:
            return int(k - start)
    return None


def _oracle(variant, sensors, options, seed, generations, popsize, N,
            trust_region, sigma0=0.3):
    names, bounds, defaults = qraukf_space(variant)
    lb = np.array([b[0] for b in bounds], dtype=float)
    ub = np.array([b[1] for b in bounds], dtype=float)
    x0 = np.log(np.clip(tuned_theta(variant), lb, ub))
    log_k = math.log(float(trust_region))
    lo = np.maximum(np.log(lb), x0 - log_k)
    hi = np.minimum(np.log(ub), x0 + log_k)
    es = cma.CMAEvolutionStrategy(list(x0), float(sigma0), inopts={
        'bounds': [list(lo), list(hi)], 'popsize': int(popsize),
        'seed': int(seed), 'verbose': -9, 'tolx': 1e-4, 'tolfun': 1e-8})
    for _ in range(int(generations)):
        xs = es.ask()
        thetas = [np.exp(np.clip(x, lo, hi)) for x in xs]
        costs = [evaluate_kernel(t, N=N, seed=seed, filter_name='qraukf',
                                 variant=variant, score='both',
                                 sensors=sensors, options=options)[0]
                 for t in thetas]
        es.tell(xs, costs)
    return np.exp(np.clip(es.result.xbest, lo, hi))


def run_bench(variant='imu', scenario='drift', drift=3.0, anomaly_at=300.0,
              anomaly_scale=1.0, anomaly_duration=60.0,
              duration=600.0, dt=0.1, seed=42,
              sensors='realistic', horizon=2500, popsize=6, N=2,
              oracle_generations=8, oracle_N=2, trust_region=2.0,
              tuner_kwargs=None, out_path=None):
    t0 = time.perf_counter()
    tk = dict(tuner_kwargs or {})
    tk.setdefault('horizon', int(horizon))
    tk.setdefault('popsize', int(popsize))
    tk.setdefault('seed', int(seed))
    tk.setdefault('trust_region', float(trust_region))

    opt = _scenario_options(scenario, drift, anomaly_at, anomaly_scale,
                            anomaly_duration=anomaly_duration,
                            duration=duration, dt=dt, record_history=True)
    # The oracle search does not need a history and would pay for one run per
    # candidate, so it gets its own options object.
    oracle_opt = _scenario_options(scenario, drift, anomaly_at, anomaly_scale,
                                   anomaly_duration=anomaly_duration,
                                   duration=duration, dt=dt,
                                   record_history=False)

    # ---- 1. static TUNED on the drifted scenario ------------------------
    bp = make_batch_params(tuned_theta(variant), 'qraukf', variant, sensors)
    static_res = sad_py.run_estimator_kernel(1, seed, bp, opt)
    stream = _stream(static_res)
    static_kpi = _kpis(static_res['hist_err_deg'], stream['phase'])

    # ---- nominal reference (settle RMS without the disturbance) --------
    nominal_opt = _scenario_options('nominal', 1.0, -1.0, 1.0,
                                    duration=duration, dt=dt,
                                    record_history=True)
    nominal_res = sad_py.run_estimator_kernel(1, seed, bp, nominal_opt)
    nominal_kpi = _kpis(nominal_res['hist_err_deg'],
                        np.array(nominal_res['hist_phase']))

    # ---- 2. on-line loop on the same stream ----------------------------
    loop, err_online = _run_online(stream, variant, dt, tk)
    online_kpi = _kpis(err_online, stream['phase'])

    # ---- 3. off-line oracle on the drifted scenario --------------------
    oracle_theta = _oracle(variant, sensors, oracle_opt, seed,
                           oracle_generations, popsize, oracle_N,
                           trust_region)
    bp_o = make_batch_params(oracle_theta, 'qraukf', variant, sensors)
    oracle_res = sad_py.run_estimator_kernel(1, seed, bp_o, opt)
    oracle_kpi = _kpis(oracle_res['hist_err_deg'],
                       np.array(oracle_res['hist_phase']))

    # ---- criteria (proposal section 6) ---------------------------------
    def ratio(a, b):
        return float(a / b) if (b and math.isfinite(b) and b > 0) else float('nan')

    crit = {
        'settle_ratio_online_vs_static': ratio(online_kpi['settle_deg'],
                                               static_kpi['settle_deg']),
        'track_ratio_online_vs_static': ratio(online_kpi['track_deg'],
                                              static_kpi['track_deg']),
        'settle_ratio_oracle_vs_static': ratio(oracle_kpi['settle_deg'],
                                               static_kpi['settle_deg']),
        'online_gap_to_oracle': ratio(online_kpi['settle_deg'],
                                      oracle_kpi['settle_deg']),
        'anomaly_recovery_updates': _recovery_updates(
            err_online, stream['phase'], stream['t'],
            (anomaly_at if scenario in ('anomaly', 'both') else None),
            (anomaly_at + anomaly_duration
             if (anomaly_duration or 0) > 0 else anomaly_at),
            nominal_kpi['track_deg']),
        'no_regression_track_le_1_10': bool(
            ratio(online_kpi['track_deg'], static_kpi['track_deg']) <= 1.10),
        'max_err_lt_1deg': bool(online_kpi['max_deg'] < 1.0),
    }

    out = {
        'variant': variant,
        'scenario': scenario,
        'drift': float(drift),
        'anomaly_at': float(anomaly_at),
        'anomaly_scale': float(anomaly_scale),
        'anomaly_duration': float(anomaly_duration),
        'duration': float(duration),
        'dt': float(dt),
        'seed': int(seed),
        'sensors': sensors,
        'j_norm': loop.tuner.j_norm,
        'tuner': {k: (float(v) if isinstance(v, (int, float)) else v)
                  for k, v in tk.items()},
        'static': static_kpi,
        'nominal': nominal_kpi,
        'online': online_kpi,
        'oracle': oracle_kpi,
        'criteria': crit,
        'online_params': dict(zip(qraukf_space(variant)[0],
                                  [float(x) for x in loop.tuner.best_theta])),
        'oracle_params': dict(zip(qraukf_space(variant)[0],
                                  [float(x) for x in oracle_theta])),
        'relaunches': loop.tuner.history,
        'fallbacks': loop.fallbacks,
        'time_s': time.perf_counter() - t0,
    }

    print(f"scenario={scenario} variant={variant}")
    print(f"  static  settle {static_kpi['settle_deg']:.4f}  track "
          f"{static_kpi['track_deg']:.4f}  max {static_kpi['max_deg']:.4f} deg")
    print(f"  online  settle {online_kpi['settle_deg']:.4f}  track "
          f"{online_kpi['track_deg']:.4f}  max {online_kpi['max_deg']:.4f} deg")
    print(f"  oracle  settle {oracle_kpi['settle_deg']:.4f}  track "
          f"{oracle_kpi['track_deg']:.4f}  max {oracle_kpi['max_deg']:.4f} deg")
    print(f"  settle ratio online/static {crit['settle_ratio_online_vs_static']:.3f}"
          f"  (target <= 1.10)")
    print(f"  oracle gap {crit['online_gap_to_oracle']:.3f}")
    print(f"  anomaly recovery {crit['anomaly_recovery_updates']} updates")
    print(f"  relaunches {len(loop.tuner.history)}  fallbacks {len(loop.fallbacks)}")

    if out_path:
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(out_path, 'w') as f:
            json.dump(out, f, indent=2, allow_nan=True)
        print('written:', out_path)
    return out


# ---------------------------------------------------------------------------
# Figures (one per proposal section 6 criterion)
# ---------------------------------------------------------------------------
_VARIANTS = ('imu', 'actuator', 'hybrid')
_SCENARIOS = ('nominal', 'drift', 'anomaly', 'both')


def _load_results(results_dir):
    out = {}
    for v in _VARIANTS:
        for sc in _SCENARIOS:
            path = os.path.join(results_dir, 'online_bench_%s_%s.json' % (v, sc))
            if os.path.exists(path):
                with open(path) as f:
                    out[(v, sc)] = json.load(f)
    return out


def plot_bench(results_dir=None, fig_dir=None):
    """Write the four acceptance figures.  Returns the list of paths."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    results_dir = results_dir or os.path.join(os.path.dirname(__file__), '..',
                                              'results_opt')
    fig_dir = fig_dir or os.path.join(results_dir, 'figures')
    os.makedirs(fig_dir, exist_ok=True)
    res = _load_results(results_dir)
    paths = []

    def _save(fig, name):
        path = os.path.join(fig_dir, name)
        fig.tight_layout()
        fig.savefig(path, dpi=150)
        plt.close(fig)
        paths.append(path)
        print('figure:', path)

    variants = [v for v in _VARIANTS if any((v, sc) in res for sc in _SCENARIOS)]

    # 1. settle under drift -------------------------------------------------
    fig, ax = plt.subplots(figsize=(6.0, 3.6))
    width = 0.38
    xs = np.arange(len(variants))
    on, orc = [], []
    for v in variants:
        d = res.get((v, 'drift'))
        on.append(d['criteria']['settle_ratio_online_vs_static'] if d else np.nan)
        orc.append(d['criteria']['settle_ratio_oracle_vs_static'] if d else np.nan)
    ax.bar(xs - width / 2, on, width, label='on-line / static')
    ax.bar(xs + width / 2, orc, width, label='off-line oracle / static')
    ax.axhline(1.10, color='k', ls='--', lw=1, label='target 1.10')
    ax.set_xticks(xs)
    ax.set_xticklabels(variants)
    ax.set_ylabel('settle RMS ratio')
    ax.set_ylim(0.9, 1.15)
    ax.set_title('Criterion 1 - settle under drift (lower is better)')
    ax.text(0.5, 0.06, 'structurally 1.000: settle ends at 75 s, first '
            'relaunch at 250 s', transform=ax.transAxes, ha='center',
            fontsize=7.5, style='italic')
    ax.legend(fontsize=8, loc='upper left')
    _save(fig, 'online_bench_settle.png')

    # 2. anomaly recovery ---------------------------------------------------
    fig, ax = plt.subplots(figsize=(6.0, 3.6))
    vals = [res.get((v, 'anomaly'), {}).get('criteria', {})
            .get('anomaly_recovery_updates') for v in variants]
    plot_vals = [np.nan if x is None else x for x in vals]
    ax.bar(np.arange(len(variants)), plot_vals, 0.5, color='tab:green')
    for i, x in enumerate(vals):
        ax.text(i, 0.2, 'never' if x is None else str(x), ha='center',
                va='bottom', fontsize=9)
    ax.set_xticks(np.arange(len(variants)))
    ax.set_xticklabels(variants)
    ax.set_ylabel('updates after the anomaly')
    ax.set_title('Criterion 2 - anomaly recovery (lower is better)')
    _save(fig, 'online_bench_recovery.png')

    # 3. no regression / the whole matrix -----------------------------------
    fig, axes = plt.subplots(1, len(variants), figsize=(10.5, 3.8),
                             sharey=True)
    if len(variants) == 1:
        axes = [axes]
    width = 0.26
    xs = np.arange(len(_SCENARIOS))
    for ax, v in zip(axes, variants):
        for j, (key, label) in enumerate((('static', 'static TUNED'),
                                          ('online', 'on-line'),
                                          ('oracle', 'off-line oracle'))):
            vals = [res.get((v, sc), {}).get(key, {}).get('track_deg',
                                                          np.nan)
                    for sc in _SCENARIOS]
            ax.bar(xs + (j - 1) * width, vals, width, label=label)
        ax.set_xticks(xs)
        ax.set_xticklabels(_SCENARIOS, rotation=20, fontsize=8)
        ax.set_title(v, fontsize=10)
    axes[0].set_ylabel('track RMS [deg]')
    axes[0].legend(fontsize=7.5)
    fig.suptitle('Criterion 3 - no regression, and where the on-line loop '
                 'actually wins', fontsize=10)
    _save(fig, 'online_bench_noregression.png')

    # 4. proxy fidelity -----------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.9), sharey=True)
    for ax, (name, title) in zip(axes, (
            ('online_proxy_corr.json', 'nominal tracker'),
            ('online_proxy_corr_drift.json', 'drifted tracker (3x)'))):
        path = os.path.join(results_dir, name)
        ax.set_title(title, fontsize=10)
        if not os.path.exists(path):
            continue
        with open(path) as f:
            table = json.load(f)['table']
        vs = [v for v in _VARIANTS if v in table]
        xs = np.arange(len(vs))
        for j, (key, label) in enumerate((('rho_nll_track_vs_track0',
                                           'NLL (on-line)'),
                                          ('rho_S_track_vs_track0',
                                           'S$^{-1}$'),
                                          ('rho_R_track_vs_track0',
                                           'R$^{-1}$'))):
            vals = [table[v].get(key, np.nan) for v in vs]
            ax.bar(xs + (j - 1) * 0.26, vals, 0.26, label=label)
        ax.axhspan(-0.6, 0.6, color='0.85', zorder=0)
        ax.axhline(0.0, color='k', lw=0.8)
        ax.set_xticks(xs)
        ax.set_xticklabels(vs)
    axes[0].set_ylim(-1.05, 1.05)
    axes[0].set_ylabel('Spearman $\\rho$ (proxy vs track RMS)')
    axes[0].legend(fontsize=8, loc='lower left')
    fig.suptitle('Criterion 4 - proxy fidelity; grey band fails the D1 gate '
                 '(|rho| < 0.6), sign matters', fontsize=10)
    _save(fig, 'online_proxy_fidelity.png')

    return paths


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser(
        description='On-line QRAUKF acceptance study (QRAUKF-002 WP5)')
    ap.add_argument('--variant', choices=('imu', 'actuator', 'hybrid'),
                    default='imu')
    ap.add_argument('--scenario',
                    choices=('nominal', 'drift', 'anomaly', 'both'),
                    default='drift')
    ap.add_argument('--drift', type=float, default=3.0,
                    help='tracker sigma multiplier at t_end')
    ap.add_argument('--anomaly-at', type=float, default=300.0)
    ap.add_argument('--anomaly-scale', type=float, default=1.0,
                    help='bias step in mrad')
    ap.add_argument('--j-norm', choices=('nll', 'S', 'R'), default=None,
                    help='objective for the on-line search (default: '
                         'QRAUKF_ONLINE_J_NORM)')
    ap.add_argument('--anomaly-duration', type=float, default=60.0,
                    help='seconds; <= 0 makes the bias step permanent')
    ap.add_argument('--duration', type=float, default=600.0)
    ap.add_argument('--dt', type=float, default=0.1)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--sensors', choices=('realistic', 'basilisk'),
                    default='realistic')
    ap.add_argument('--horizon', type=int, default=2500)
    ap.add_argument('--popsize', type=int, default=6)
    ap.add_argument('--N', type=int, default=2)
    ap.add_argument('--oracle-generations', type=int, default=8)
    ap.add_argument('--oracle-N', type=int, default=2)
    ap.add_argument('--trust-region', type=float, default=2.0)
    ap.add_argument('--out', default='')
    ap.add_argument('--plot', action='store_true',
                    help='regenerate the four acceptance figures from the '
                         'JSON files already in results_opt')
    args = ap.parse_args()
    if args.plot:
        plot_bench()
        sys.exit(0)
    path = args.out or os.path.join(
        os.path.dirname(__file__), '..', 'results_opt',
        'online_bench_%s_%s.json' % (args.variant, args.scenario))
    run_bench(variant=args.variant, scenario=args.scenario, drift=args.drift,
              anomaly_at=args.anomaly_at, anomaly_scale=args.anomaly_scale,
              anomaly_duration=args.anomaly_duration,
              tuner_kwargs=({'j_norm': args.j_norm} if args.j_norm else None),
              duration=args.duration, dt=args.dt, seed=args.seed,
              sensors=args.sensors, horizon=args.horizon, popsize=args.popsize,
              N=args.N, oracle_generations=args.oracle_generations,
              oracle_N=args.oracle_N, trust_region=args.trust_region,
              out_path=path)
