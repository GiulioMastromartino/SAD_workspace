"""CMA-ES tuning of the attitude estimator against the estimator-only kernel.

The mission optimiser scores the closed loop, so changing a filter parameter
changes the controller trajectory as well.  This driver instead calls
``sad_py.run_estimator_kernel``: a fixed detumble -> slew -> track truth
profile, the same star-tracker/IMU seeds for every candidate, and no
controller, allocator or orbital plant.  The only thing a candidate can move
is the estimator.

The parameter spaces are exactly the ones used by ``est_optimizer.py`` and
``qraukf_optimizer.py``; this file only swaps the scoring kernel:

    --filter ukf      AttUkf (EST-001)
    --filter qraukf   QRAUKF (QRAUKF-001)

    --variant imu       star tracker + IMU
    --variant actuator  star tracker only, rate from the commanded torque
    --variant hybrid    torque model + IMU rate error

The default score is the same track+settle combination as the production
estimator optimiser.  NIS and NEES are reported but are deliberately *not*
part of the cost: they diagnose whether the tuned covariance is calibrated,
they do not replace the accuracy requirement.

Usage:
    env/bin/python3.11 -m SAD_Project.optimization.est_kernel_optimizer \
        --filter qraukf --variant hybrid --generations 40 --N 20
"""
import sys
import os
import json
import math
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'python'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import cma
from concurrent.futures import ThreadPoolExecutor, as_completed

import sad_py
from SAD_Project.optimization.est_params import (
    space as ukf_space, VARIANT_CODE as UKF_VARIANT_CODE)
from SAD_Project.optimization.qraukf_params import (
    space as qraukf_space)
from SAD_Project.optimization.objective import build_batch_params
from SAD_Project.optimization.params import DEFAULTS as MISSION_DEFAULTS
from SAD_Project.optimization.optimizer import WhiteGaussianNoise
from SAD_Project.optimization.est_optimizer import EST_MAX_ERR_DEG


def _space(filter_name, variant):
    """The tuning space of the estimator-only benchmark.

    The mounting knobs (optimization/st_mounting.py) are dropped here: this
    kernel scores a fixed rate profile with no orbit, no Sun and no planet, so
    the boresight geometry has nothing to act on.  Tune them with the mission
    drivers (est_optimizer.py, qraukf_optimizer*.py).
    """
    names, bounds, defaults = (qraukf_space(variant) if filter_name == 'qraukf'
                               else ukf_space(variant))
    # strip the mounting knobs (st_mounting appends them at the end for the
    # mission drivers); this bench has no orbital geometry for them to act on
    import SAD_Project.optimization.st_mounting as stm
    if stm.NAMES[0] in names:
        k = names.index(stm.NAMES[0])
        return list(names[:k]), list(bounds[:k]), list(defaults[:k])
    return names, bounds, defaults


def _variant_code(variant):
    return UKF_VARIANT_CODE[variant]


def make_options(duration=600.0, dt=0.1, t_detumble=30.0, t_slew=75.0,
                 profile_dispersion=0.1, torque_scale=0.98,
                 torque_bias=(5.0e-8, -3.0e-8, 4.0e-8), record_history=False):
    opt = sad_py.EstimatorKernelOptions()
    opt.dt = float(dt)
    opt.t_detumble = float(t_detumble)
    opt.t_slew = float(t_slew)
    opt.t_end = float(duration)
    opt.profile_dispersion = float(profile_dispersion)
    opt.torque_model_scale = float(torque_scale)
    opt.torque_model_bias = [float(x) for x in torque_bias]
    opt.record_history = bool(record_history)
    opt.history_run = 0
    return opt


def _apply_filter_params(bp, theta, filter_name, variant):
    """Write a candidate vector into the filter fields of ``BatchParams``."""
    names, _, _ = _space(filter_name, variant)
    p = dict(zip(names, [float(x) for x in theta]))
    if filter_name == 'qraukf':
        bp.qraukf_alpha = p['alpha']
        bp.qraukf_gamma = p['gamma']
        bp.qraukf_q_obs = p['q_obs']
        bp.qraukf_rho = p['rho']
        bp.qraukf_huber_delta = p['delta']
        if 'q_gyro' in p:
            bp.qraukf_q_gyro = p['q_gyro']
            bp.qraukf_q_bias = p['q_bias']
        if 'q_rate' in p:
            bp.qraukf_q_rate = p['q_rate']
            bp.qraukf_q_att = p['q_att']
        if 'r_rate' in p:
            bp.qraukf_r_rate = p['r_rate']
    else:
        bp.ukf_alpha = p['alpha']
        bp.ukf_gamma = p['gamma']
        bp.ukf_q_obs = p['q_obs']
        if 'q_gyro' in p:
            bp.ukf_q_gyro = p['q_gyro']
            bp.ukf_q_bias = p['q_bias']
        if 'q_rate' in p:
            bp.ukf_q_rate = p['q_rate']
            bp.ukf_q_att = p['q_att']
        if 'r_rate' in p:
            bp.ukf_r_rate = p['r_rate']
    return p


def make_batch_params(theta, filter_name='ukf', variant='imu',
                      sensors='realistic'):
    """Build the subset of BatchParams consumed by the estimator kernel."""
    bp, _ = build_batch_params(np.array(MISSION_DEFAULTS, dtype=float),
                               disperse=False, timing=False, estimator=True)
    bp.att_ukf = True
    bp.est_qraukf = (filter_name == 'qraukf')
    bp.est_variant = _variant_code(variant)
    if sensors == 'realistic':
        bp.star_tracker_model = 1   # Terma T1
        bp.imu_model = 1            # Safran STIM277H
    elif sensors == 'basilisk':
        bp.star_tracker_model = 0
        bp.imu_model = 0
    else:
        raise ValueError("sensors must be 'realistic' or 'basilisk'")
    _apply_filter_params(bp, theta, filter_name, variant)
    return bp


def _nanmedian(a):
    a = np.asarray(a, dtype=float)
    a = a[np.isfinite(a)]
    return float(np.median(a)) if a.size else float('nan')


def _nanmean(a):
    a = np.asarray(a, dtype=float)
    a = a[np.isfinite(a)]
    return float(np.mean(a)) if a.size else float('nan')


def summarize_result(res):
    """The per-run diagnostics of a kernel result, reduced for reporting."""
    track = np.array(res['est_att_rms_track'], dtype=float)
    settle = np.array(res['est_att_rms_settle'], dtype=float)
    overall = np.array(res['est_att_rms'], dtype=float)
    post = np.array(res['est_att_post_rms'], dtype=float)
    nis = np.array(res['est_nis_mean'], dtype=float)
    nis_cov = np.array(res['est_nis_cover95'], dtype=float)
    nees = np.array(res['est_nees_mean'], dtype=float)
    nees_cov = np.array(res['est_nees_cover95'], dtype=float)
    nees_att = np.array(res['est_nees_att_mean'], dtype=float)
    nees_att_cov = np.array(res['est_nees_att_cover95'], dtype=float)
    return {
        'track_deg': _nanmean(track),
        'settle_deg': _nanmean(settle),
        'overall_deg': _nanmean(overall),
        'post_deg': _nanmean(post),
        # Run 0 is the only run with a recorded history, so the truth-free
        # proxy below must be correlated against run 0's truth, not the mean
        # over all runs.  Both are reported.
        'track0_deg': float(track[0]) if track.size else float('nan'),
        'settle0_deg': float(settle[0]) if settle.size else float('nan'),
        'track_median_deg': _nanmedian(track),
        'settle_median_deg': _nanmedian(settle),
        'post_median_deg': _nanmedian(post),
        'nis_mean': _nanmean(nis),
        'nis_median': _nanmedian(nis),
        'nis_cover95': _nanmean(nis_cov),
        'nees_mean': _nanmean(nees),
        'nees_median': _nanmedian(nees),
        'nees_cover95': _nanmean(nees_cov),
        'nees_att_mean': _nanmean(nees_att),
        'nees_att_median': _nanmedian(nees_att),
        'nees_att_cover95': _nanmean(nees_att_cov),
    }


def proxy_objective(res, norm='S', phase=None):
    """The truth-free innovation objective ``J`` of QRAUKF-002.

    ``norm='S'`` normalises by the filter's own innovation covariance
    ``S = P_zz + R0``, i.e. ``J`` is the mean raw NIS.  This is the default
    because it is exactly what the hard gate and the on-line ``step()`` see.

    ``norm='R'`` normalises by the adapted measurement covariance ``R_hat``
    only (the proposal's original form).  It ignores how uncertain the
    prediction was, so it favours a large ``R_hat``.

    ``phase`` optionally restricts the average to one truth phase
    (0 detumble, 1 slew, 2 track).  Track-only is the fair comparison with
    ``track_deg``: the settle transient is nearly identical for every
    candidate and only dilutes the correlation.

    ``norm='nll'`` is the *proper scoring rule*: the mean negative log
    likelihood of the innovation under ``N(0, S)``,

        ``NLL = mean( log det S + z' S^-1 z )``.

    It is the only one of the three with no degenerate direction.  The mean
    NIS (``'S'``) is driven to zero by inflating the predicted covariance --
    a filter that says "I am uncertain" is rewarded, and the attitude error
    grows while ``J`` falls.  ``'R'`` has the same defect through ``R_hat``.
    The log-determinant term is what makes over-conservatism cost something,
    so the minimum sits at the true covariance (this is maximum-likelihood
    noise identification, Mehra 1972).  Use ``'nll'`` on line; ``'S'`` and
    ``'R'`` are kept for the D1 correlation study.

    Returns NaN when no history was recorded or no measurement reached the
    update.
    """
    if not res.get('has_history'):
        return float('nan')
    n = len(res['hist_t'])
    mask = np.ones(n, dtype=bool)
    if phase is not None:
        mask = np.array(res['hist_phase']) == int(phase)
    if norm == 'S':
        nis = np.array(res['hist_nis'], dtype=float)
        vals = nis[mask & np.isfinite(nis)]
        return float(np.mean(vals)) if vals.size else float('nan')
    if norm == 'nll':
        S = np.array(res['hist_S'], dtype=float).reshape(-1, 3, 3)
        nis = np.array(res['hist_nis'], dtype=float)
        ok = mask & np.isfinite(nis) & np.isfinite(S[:, 0, 0])
        if not ok.any():
            return float('nan')
        _, logdet = np.linalg.slogdet(S[ok])
        return float(np.mean(logdet + nis[ok]))
    if norm == 'R':
        innov = np.array(res['hist_innov'], dtype=float).reshape(-1, 3)
        rdiag = np.array(res['hist_r_diag'], dtype=float).reshape(-1, 3)
        ok = (np.isfinite(innov[:, 0]) & np.isfinite(rdiag[:, 0])
              & (rdiag[:, 0] > 0.0) & mask)
        if not ok.any():
            return float('nan')
        vals = np.sum(innov[ok] ** 2 / rdiag[ok], axis=1)
        return float(np.mean(vals))
    raise ValueError("proxy norm must be 'S', 'R' or 'nll'")


def evaluate_kernel(theta, N=20, seed=123, filter_name='ukf', variant='imu',
                    score='both', sensors='realistic', options=None,
                    proxy_norm='nll', return_proxy=False):
    """Score one candidate on the estimator-only kernel.

    Returns ``(cost, score_value, diagnostics)``.  ``cost`` is the value fed
    to CMA-ES (a hard violation above ``EST_MAX_ERR_DEG``); ``score_value``
    is the raw unclipped score for reporting.

    ``score='innov'`` replaces the truth-based score with the truth-free
    innovation objective ``J`` (QRAUKF-002).  That is the only mode in which
    the truth gate is *not* applied, because the on-line loop cannot apply it
    either: penalising a candidate for a truth quantity it never sees would
    make the off-line proxy look better than the thing it is standing in for.
    Both ``J`` (``proxy_S``/``proxy_R``) and the truth RMS are always returned
    in the diagnostics when a history is recorded, so the correlation sweep
    gets both from the same run.
    """
    bp = make_batch_params(theta, filter_name=filter_name, variant=variant,
                           sensors=sensors)
    opt = options if options is not None else make_options()
    need_proxy = (score == 'innov') or return_proxy
    if need_proxy and not opt.record_history:
        # One run out of N carries the history; the truth score still uses all
        # N.  Mutating the shared options object is deliberate: the campaign
        # reuses it, and the overhead is one run.
        opt.record_history = True
    res = sad_py.run_estimator_kernel(int(N), int(seed), bp, opt)
    diag = summarize_result(res)
    if res.get('has_history'):
        diag['proxy_S'] = proxy_objective(res, 'S')
        diag['proxy_R'] = proxy_objective(res, 'R')
        diag['proxy_S_track'] = proxy_objective(res, 'S', phase=2)
        diag['proxy_R_track'] = proxy_objective(res, 'R', phase=2)
        diag['proxy_nll'] = proxy_objective(res, 'nll')
        diag['proxy_nll_track'] = proxy_objective(res, 'nll', phase=2)
    else:
        diag['proxy_S'] = float('nan')
        diag['proxy_R'] = float('nan')
        diag['proxy_S_track'] = float('nan')
        diag['proxy_R_track'] = float('nan')
        diag['proxy_nll'] = float('nan')
        diag['proxy_nll_track'] = float('nan')
    diag['proxy_norm'] = proxy_norm
    diag['proxy'] = diag['proxy_' + proxy_norm]

    if score == 'innov':
        value = diag['proxy']
        # No truth gate: see the docstring.
        cost = value if np.isfinite(value) else 50.0
        return float(cost), float(value), diag
    if score == 'track':
        value = diag['track_deg']
    elif score == 'settle':
        value = diag['settle_deg']
    elif score == 'overall':
        value = diag['overall_deg']
    elif score == 'both':
        value = 0.5 * (diag['track_deg'] + diag['settle_deg'])
    else:
        raise ValueError("score must be track, settle, both, overall or innov")
    cost = value
    if not np.isfinite(cost) or cost > EST_MAX_ERR_DEG:
        cost = 50.0
    return float(cost), float(value), diag


def _validate(theta, filter_name, variant, score, sensors, options,
              reps, N, seed):
    rows = []
    for k in range(reps):
        cost, value, diag = evaluate_kernel(
            theta, N=N, seed=100000 + seed + k, filter_name=filter_name,
            variant=variant, score=score, sensors=sensors, options=options)
        diag['cost'] = cost
        diag['score'] = value
        rows.append(diag)
    return rows


def _aggregate(rows):
    keys = [k for k in rows[0] if isinstance(rows[0][k], (int, float))]
    out = {}
    for k in keys:
        vals = np.array([r[k] for r in rows], dtype=float)
        vals = vals[np.isfinite(vals)]
        out[k] = float(np.mean(vals)) if vals.size else float('nan')
        out[k + '_sem'] = (float(np.std(vals, ddof=1) / math.sqrt(vals.size))
                           if vals.size > 1 else float('nan'))
    return out


def _rankdata(a):
    """Average ranks, ties included (no scipy dependency)."""
    a = np.asarray(a, dtype=float)
    order = np.argsort(a, kind='mergesort')
    ranks = np.empty(a.size, dtype=float)
    ranks[order] = np.arange(1, a.size + 1, dtype=float)
    sorted_a = a[order]
    i = 0
    while i < a.size:
        j = i
        while j + 1 < a.size and sorted_a[j + 1] == sorted_a[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = float(np.mean(ranks[order[i:j + 1]]))
        i = j + 1
    return ranks


def spearman(a, b):
    """Spearman rank correlation of two arrays, NaN-safe."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3:
        return float('nan')
    ra = _rankdata(a[ok])
    rb = _rankdata(b[ok])
    ra -= ra.mean()
    rb -= rb.mean()
    den = math.sqrt(float(np.sum(ra * ra) * np.sum(rb * rb)))
    return float(np.sum(ra * rb) / den) if den > 0.0 else float('nan')


def corr_sweep(filter_name='qraukf', variant='imu', n=200, seed=42,
               sigma=0.35, N=4, duration=600.0, dt=0.1, t_detumble=30.0,
               t_slew=75.0, profile_dispersion=0.1, torque_scale=0.98,
               torque_bias=(5.0e-8, -3.0e-8, 4.0e-8), trust_region=2.0,
               sensors='realistic', workers=1, out_path=None,
               drift=1.0, anomaly_at=-1.0, anomaly_duration=60.0,
               anomaly_scale=1.0):
    """Decision gate D1: does the truth-free proxy rank candidates like truth?

    Samples ``n`` parameter vectors log-normally around ``TUNED`` inside the
    on-line trust region, scores each with ``score='innov'`` (so the truth is
    *not* part of the cost), and reports the Spearman rank correlation between
    the proxy ``J`` and the true track+settle RMS of the same run.

    Returns a dict ready to be written as JSON.
    """
    names, bounds, defaults = _space(filter_name, variant)
    lb = np.array([b[0] for b in bounds], dtype=float)
    ub = np.array([b[1] for b in bounds], dtype=float)

    if filter_name == 'qraukf':
        from SAD_Project.optimization.qraukf_params import tuned_theta
        x0 = np.log(np.clip(tuned_theta(variant), lb, ub))
    else:
        x0 = np.log(np.clip(np.array(defaults, dtype=float), lb, ub))
    lo = np.maximum(np.log(lb), x0 - math.log(float(trust_region)))
    hi = np.minimum(np.log(ub), x0 + math.log(float(trust_region)))

    rng = np.random.default_rng(int(seed))
    xs = np.clip(x0 + float(sigma) * rng.standard_normal((int(n), x0.size)),
                 lo, hi)
    thetas = [np.exp(x) for x in xs]

    options = make_options(duration=duration, dt=dt, t_detumble=t_detumble,
                           t_slew=t_slew,
                           profile_dispersion=profile_dispersion,
                           torque_scale=torque_scale, torque_bias=torque_bias,
                           record_history=True)
    options.st_sigma_drift = float(drift)
    options.anomaly_at_t = float(anomaly_at)
    options.anomaly_duration = float(anomaly_duration)
    options.anomaly_scale = float(anomaly_scale)

    def one(theta):
        _cost, _value, diag = evaluate_kernel(
            theta, N=N, seed=seed, filter_name=filter_name, variant=variant,
            score='innov', sensors=sensors, options=options,
            proxy_norm='S', return_proxy=True)
        return diag

    if workers > 1:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            rows = list(pool.map(one, thetas))
    else:
        rows = [one(t) for t in thetas]

    j_s = np.array([r['proxy_S'] for r in rows], dtype=float)
    j_r = np.array([r['proxy_R'] for r in rows], dtype=float)
    truth = np.array([0.5 * (r['track0_deg'] + r['settle0_deg'])
                      for r in rows], dtype=float)
    truth_mean = np.array([0.5 * (r['track_deg'] + r['settle_deg'])
                           for r in rows], dtype=float)
    j_nll = np.array([r.get('proxy_nll', float('nan')) for r in rows],
                     dtype=float)
    j_nll_track = np.array([r.get('proxy_nll_track', float('nan'))
                            for r in rows], dtype=float)
    j_s_track = np.array([r.get('proxy_S_track', float('nan'))
                          for r in rows], dtype=float)
    j_r_track = np.array([r.get('proxy_R_track', float('nan'))
                          for r in rows], dtype=float)
    truth_track = np.array([r['track0_deg'] for r in rows], dtype=float)

    out = {
        'filter': filter_name,
        'variant': variant,
        'sensors': sensors,
        'n': int(n),
        'seed': int(seed),
        'sigma_log': float(sigma),
        'trust_region': float(trust_region),
        'N': int(N),
        'duration': float(duration),
        'drift': float(drift),
        'anomaly_at': float(anomaly_at),
        'track_spread_pct': float(
            100.0 * (np.nanmax(truth_track) - np.nanmin(truth_track))
            / max(np.nanmedian(truth_track), 1e-30)),
        'rho_S_vs_truth0': spearman(j_s, truth),
        'rho_R_vs_truth0': spearman(j_r, truth),
        'rho_S_vs_truthN': spearman(j_s, truth_mean),
        'rho_R_vs_truthN': spearman(j_r, truth_mean),
        'rho_nll_track_vs_track0': spearman(j_nll_track, truth_track),
        'rho_nll_vs_truth0': spearman(j_nll, truth),
        'rho_S_track_vs_track0': spearman(j_s_track, truth_track),
        'rho_R_track_vs_track0': spearman(j_r_track, truth_track),
        'rho_S_vs_R': spearman(j_s, j_r),
        'gate_d1_pass_nll': bool(spearman(j_nll_track, truth_track) >= 0.6),
        'gate_d1_pass_S': bool(spearman(j_s_track, truth_track) >= 0.6),
        'gate_d1_pass_R': bool(spearman(j_r_track, truth_track) >= 0.6),
        'points': [
            {'theta': dict(zip(names, [float(v) for v in t])),
             'proxy_S': float(a), 'proxy_R': float(b),
             'proxy_S_track': float(ts), 'proxy_R_track': float(tr),
             'proxy_nll': float(nl), 'proxy_nll_track': float(nt),
             'truth0_deg': float(c), 'truthN_deg': float(d),
             'track0_deg': float(e)}
            for t, a, b, ts, tr, nl, nt, c, d, e in
            zip(thetas, j_s, j_r, j_s_track, j_r_track, j_nll, j_nll_track,
                truth, truth_mean, truth_track)
        ],
    }
    if out_path:
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(out_path, 'w') as f:
            json.dump(out, f, indent=2, allow_nan=True)
        print('written:', out_path)
    print(f"  rho track vs track RMS:  nll {out['rho_nll_track_vs_track0']:.3f}"
          f"  S^-1 {out['rho_S_track_vs_track0']:.3f}"
          f"  R^-1 {out['rho_R_track_vs_track0']:.3f}")
    print(f"  rho(S^-1) whole run          = {out['rho_S_vs_truth0']:.3f}")
    return out


def main(generations=30, popsize=10, sigma0=0.4, seed=42, N=20, workers=1,
         sigma_e=0.0, val_reps=8, val_N=100, filter_name='ukf',
         variant='imu', score='both', sensors='realistic', duration=600.0,
         dt=0.1, t_detumble=30.0, t_slew=75.0, profile_dispersion=0.1,
         torque_scale=0.98, torque_bias=(5.0e-8, -3.0e-8, 4.0e-8), tag='',
         proxy_norm='S', proxy_only=False):
    t0 = time.perf_counter()
    names, bounds, defaults = _space(filter_name, variant)
    lb = np.array([b[0] for b in bounds], dtype=float)
    ub = np.array([b[1] for b in bounds], dtype=float)
    lb_log, ub_log = np.log(lb), np.log(ub)
    theta0_log = np.log(np.clip(np.array(defaults, dtype=float), lb, ub))

    options = make_options(duration=duration, dt=dt, t_detumble=t_detumble,
                           t_slew=t_slew,
                           profile_dispersion=profile_dispersion,
                           torque_scale=torque_scale,
                           torque_bias=torque_bias)
    noise = WhiteGaussianNoise(seed, sigma_e)

    def eval_one(theta):
        t = time.perf_counter()
        cost, value, diag = evaluate_kernel(
            theta, N=N, seed=seed, filter_name=filter_name, variant=variant,
            score=score, sensors=sensors, options=options)
        return cost, value, diag, time.perf_counter() - t

    best_cost, best_theta = 1e18, theta0_log.copy()
    history = []
    pool = ThreadPoolExecutor(max_workers=workers) if workers > 1 else None
    try:
        es = cma.CMAEvolutionStrategy(list(theta0_log), float(sigma0), inopts={
            "bounds": [list(lb_log), list(ub_log)],
            "popsize": int(popsize), "seed": int(seed), "verbose": -9,
            "tolx": 1e-4, "tolfun": 1e-8,
        })
        gen = 0
        while gen < generations and not es.stop():
            xs = es.ask()
            thetas = [np.exp(np.clip(x, lb_log, ub_log)) for x in xs]
            if pool is None:
                res = [eval_one(t) for t in thetas]
            else:
                futs = {pool.submit(eval_one, t): i for i, t in enumerate(thetas)}
                res = [None] * len(thetas)
                for fut in as_completed(futs):
                    res[futs[fut]] = fut.result()
            vals = [r[0] + noise.perturb() for r in res]
            scores = [r[1] for r in res]
            for x, v in zip(xs, vals):
                if v < best_cost:
                    best_cost, best_theta = float(v), x.copy()
            es.tell(xs, vals)
            gen += 1
            finite = [v for v in scores if np.isfinite(v)]
            unit = 'nll' if score == 'innov' else 'deg'
            print(f"gen {gen}: best={min(finite) if finite else float('nan'):.6f} {unit}  "
                  f"mean={np.mean(finite) if finite else float('nan'):.6f} {unit}  "
                  f"sigma={es.sigma:.4f}", flush=True)
            history.append({
                'gen': gen,
                'best_score_deg': float(min(finite)) if finite else float('nan'),
                'mean_score_deg': float(np.mean(finite)) if finite else float('nan'),
                'sigma': float(es.sigma),
            })
    finally:
        if pool is not None:
            pool.shutdown(wait=True)

    theta_opt = np.exp(np.clip(best_theta, lb_log, ub_log))

    # ---- held-out validation (seeds never used in the search) --------------
    # Skipped in --proxy-only mode: that mode exists to run the correlation
    # sweep cheaply (WP3), where the held-out batch is not the point.
    if proxy_only:
        val_rows, base_rows = [], []
        val, base = {}, {}
        val_score = np.array([], dtype=float)
        base_score = np.array([], dtype=float)
        wins = 0
        print()
        print('proxy-only run: held-out validation skipped')
        for n, v in zip(names, theta_opt):
            print(f"   {n:10s} = {v:.6g}")
    else:
        val_rows = _validate(theta_opt, filter_name, variant, score, sensors,
                             options, val_reps, val_N, seed)
        base_rows = _validate(np.array(defaults, dtype=float), filter_name,
                              variant, score, sensors, options, val_reps, val_N,
                              seed)
        val = _aggregate(val_rows)
        base = _aggregate(base_rows)

        val_score = np.array([r['score'] for r in val_rows], dtype=float)
        base_score = np.array([r['score'] for r in base_rows], dtype=float)
        wins = int(np.sum(val_score < base_score))

        print()
        print('held-out validation (seeds never used in the search):')
        print(f"   score            {val['score']:.6f} +/- {val['score_sem']:.6f} deg")
        print(f"   start baseline   {base['score']:.6f} +/- {base['score_sem']:.6f} deg")
        print(f"   paired difference {np.mean(val_score - base_score):+.6f} deg  "
              f"(wins {wins}/{len(val_score)})")
        print(f"   track            {val['track_deg']:.6f} deg  (baseline {base['track_deg']:.6f})")
        print(f"   settle           {val['settle_deg']:.6f} deg  (baseline {base['settle_deg']:.6f})")
        print(f"   posterior        {val['post_deg']:.6f} deg  (baseline {base['post_deg']:.6f})")
        print(f"   NIS median       {val['nis_median']:.6g}  (baseline {base['nis_median']:.6g}), "
              f"95% coverage {val['nis_cover95']:.3f} (baseline {base['nis_cover95']:.3f})")
        print(f"   NEES att median  {val['nees_att_median']:.6g}  (baseline {base['nees_att_median']:.6g}), "
              f"95% coverage {val['nees_att_cover95']:.3f} (baseline {base['nees_att_cover95']:.3f})")
        print(f"   NEES full median {val['nees_median']:.6g}  (baseline {base['nees_median']:.6g}), "
              f"95% coverage {val['nees_cover95']:.3f} (baseline {base['nees_cover95']:.3f})")
        for n, v in zip(names, theta_opt):
            print(f"   {n:10s} = {v:.6g}")

    # ---- proxy vs truth on the same run (WP3) ------------------------------
    hist_opt = make_options(duration=duration, dt=dt, t_detumble=t_detumble,
                            t_slew=t_slew,
                            profile_dispersion=profile_dispersion,
                            torque_scale=torque_scale,
                            torque_bias=torque_bias,
                            record_history=True)
    bp = make_batch_params(theta_opt, filter_name, variant, sensors)
    hist_res = sad_py.run_estimator_kernel(1, seed, bp, hist_opt)
    proxy = {
        'J_S': proxy_objective(hist_res, 'S'),
        'J_R': proxy_objective(hist_res, 'R'),
        'norm': proxy_norm,
        'J': proxy_objective(hist_res, proxy_norm),
    }
    _label = {'nll': 'J(nll)', 'S': 'J(S^-1)', 'R': 'J(R^-1)'}[proxy_norm]
    print(f"   proxy {_label:10s} {proxy['J']:.6g} "
          f"(J_S {proxy['J_S']:.6g}, J_R {proxy['J_R']:.6g})")

    out = {
        'filter': filter_name,
        'variant': variant,
        'score': score,
        'sensors': sensors,
        'params': dict(zip(names, [float(x) for x in theta_opt])),
        'proxy': proxy,
        'validation': val,
        'baseline': base,
        'paired_difference_deg': (float(np.mean(val_score - base_score))
                                  if val_score.size else float('nan')),
        'wins': wins,
        'generations': len(history),
        'history': history,
        'config': {
            'filter': filter_name, 'variant': variant, 'score': score,
            'sensors': sensors, 'popsize': popsize, 'sigma0': sigma0,
            'seed': seed, 'N': N, 'workers': workers, 'sigma_e': float(sigma_e),
            'val_reps': val_reps, 'val_N': val_N,
            'duration': duration, 'dt': dt, 't_detumble': t_detumble,
            't_slew': t_slew, 'profile_dispersion': profile_dispersion,
            'torque_scale': torque_scale,
            'torque_bias': list(torque_bias),
            'max_err_deg': EST_MAX_ERR_DEG,
            'proxy_norm': proxy_norm,
            'proxy_only': bool(proxy_only),
        },
        'time_s': time.perf_counter() - t0,
    }
    # Include one representative history for the diagnostics scripts.  The
    # tuned point is deterministic, so this is exactly the run the search
    # selected.
    out['history_data'] = hist_res

    path = os.path.join(os.path.dirname(__file__), '..', 'results_opt',
                        'est_kernel_%s_%s%s.json' %
                        (filter_name, variant, ('_' + tag) if tag else ''))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        json.dump(out, f, indent=2, allow_nan=True)
    print('written:', path)


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser(
        description='CMA-ES tuning against the estimator-only kernel')
    ap.add_argument('--filter', choices=('ukf', 'qraukf'), default='ukf')
    ap.add_argument('--variant', choices=('imu', 'actuator', 'hybrid'),
                    default='imu')
    ap.add_argument('--score', choices=('track', 'settle', 'both', 'overall',
                                        'innov'),
                    default='both',
                    help="'innov' scores the truth-free innovation proxy J")
    ap.add_argument('--proxy-norm', choices=('nll', 'R', 'S'), default='nll',
                    help="scoring rule of the proxy J: nll = innovation "
                         "negative log-likelihood (default, no degenerate "
                         "direction), S = mean z'(P_zz+R0)^-1 z, R = mean "
                         "z'R_hat^-1 z")
    ap.add_argument('--proxy-only', action='store_true',
                    help='skip held-out validation (fast, for the corr sweep)')
    ap.add_argument('--corr-sweep', action='store_true',
                    help='run decision gate D1 instead of a CMA-ES campaign')
    ap.add_argument('--corr-all', action='store_true',
                    help='run the D1 sweep for imu, actuator and hybrid and '
                         'write the combined results_opt/online_proxy_corr.json')
    ap.add_argument('--corr-n', type=int, default=200,
                    help='number of theta samples in the correlation sweep')
    ap.add_argument('--corr-sigma', type=float, default=0.35,
                    help='log-space std of the correlation-sweep samples')
    ap.add_argument('--trust-region', type=float, default=2.0,
                    help='trust region kappa: theta in [TUNED/k, TUNED*k]')
    ap.add_argument('--corr-out', default='',
                    help='output JSON for the correlation sweep')
    ap.add_argument('--corr-drift', type=float, default=1.0,
                    help='tracker drift multiplier for the D1 sweep (1 = nominal)')
    ap.add_argument('--corr-anomaly-at', type=float, default=-1.0,
                    help='bias-step time for the D1 sweep (-1 = none)')
    ap.add_argument('--sensors', choices=('realistic', 'basilisk'),
                    default='realistic')
    ap.add_argument('--generations', type=int, default=30)
    ap.add_argument('--popsize', type=int, default=10)
    ap.add_argument('--sigma0', type=float, default=0.4)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--N', type=int, default=20)
    ap.add_argument('--workers', type=int, default=1)
    ap.add_argument('--sigma-e', type=float, default=0.0)
    ap.add_argument('--val-reps', type=int, default=8)
    ap.add_argument('--val-N', type=int, default=100)
    ap.add_argument('--duration', type=float, default=600.0)
    ap.add_argument('--dt', type=float, default=0.1)
    ap.add_argument('--t-detumble', type=float, default=30.0)
    ap.add_argument('--t-slew', type=float, default=75.0)
    ap.add_argument('--profile-dispersion', type=float, default=0.1)
    ap.add_argument('--torque-scale', type=float, default=0.98,
                    help='commanded/applied torque scale used by the actuator/hybrid variant')
    ap.add_argument('--torque-bias', type=float, nargs=3,
                    default=[5.0e-8, -3.0e-8, 4.0e-8],
                    help='unmodelled body torque [Nm] for the actuator/hybrid variant')
    ap.add_argument('--tag', default='')
    args = ap.parse_args()
    if args.corr_sweep or args.corr_all:
        variants = (('imu', 'actuator', 'hybrid') if args.corr_all
                    else (args.variant,))
        table = {}
        suffix = '' if args.corr_drift == 1.0 else '_drift'
        for v in variants:
            out_path = args.corr_out or os.path.join(
                os.path.dirname(__file__), '..', 'results_opt',
                'online_proxy_corr_%s_%s%s.json' % (args.filter, v, suffix))
            table[v] = corr_sweep(
                filter_name=args.filter, variant=v, n=args.corr_n,
                seed=args.seed, sigma=args.corr_sigma, N=args.N,
                duration=args.duration, dt=args.dt,
                t_detumble=args.t_detumble, t_slew=args.t_slew,
                profile_dispersion=args.profile_dispersion,
                torque_scale=args.torque_scale,
                torque_bias=tuple(args.torque_bias),
                trust_region=args.trust_region, sensors=args.sensors,
                workers=args.workers, out_path=out_path,
                drift=args.corr_drift, anomaly_at=args.corr_anomaly_at)
        if args.corr_all:
            keys = ('track_spread_pct',
                    'rho_nll_track_vs_track0', 'rho_nll_vs_truth0',
                    'rho_S_track_vs_track0', 'rho_R_track_vs_track0',
                    'rho_S_vs_truth0', 'rho_R_vs_truth0',
                    'rho_S_vs_truthN', 'rho_R_vs_truthN',
                    'gate_d1_pass_nll', 'gate_d1_pass_S',
                    'gate_d1_pass_R')
            combined = {
                'filter': args.filter,
                'sensors': args.sensors,
                'n': int(args.corr_n),
                'N': int(args.N),
                'duration': float(args.duration),
                'trust_region': float(args.trust_region),
                'drift': float(args.corr_drift),
                'anomaly_at': float(args.corr_anomaly_at),
                'table': {v: {k: table[v][k] for k in keys} for v in table},
                'per_variant_files': {
                    v: 'online_proxy_corr_%s_%s%s.json'
                       % (args.filter, v, suffix)
                    for v in table},
            }
            path = os.path.join(os.path.dirname(__file__), '..',
                                'results_opt',
                                'online_proxy_corr%s.json' % suffix)
            with open(path, 'w') as f:
                json.dump(combined, f, indent=2, allow_nan=True)
            print('written:', path)
        sys.exit(0)
    main(generations=args.generations, popsize=args.popsize,
         sigma0=args.sigma0, seed=args.seed, N=args.N, workers=args.workers,
         sigma_e=args.sigma_e, val_reps=args.val_reps, val_N=args.val_N,
         filter_name=args.filter, variant=args.variant, score=args.score,
         sensors=args.sensors, duration=args.duration, dt=args.dt,
         t_detumble=args.t_detumble, t_slew=args.t_slew,
         profile_dispersion=args.profile_dispersion,
         torque_scale=args.torque_scale,
         torque_bias=tuple(args.torque_bias), tag=args.tag,
         proxy_norm=args.proxy_norm, proxy_only=args.proxy_only)
