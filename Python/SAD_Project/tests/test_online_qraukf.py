"""Tests for the on-line QRAUKF tuner (QRAUKF-002 WP4/WP6)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'python'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import sad_py
from SAD_Project.core import config as C
from SAD_Project.optimization.est_kernel_optimizer import (
    make_batch_params, make_options)
from SAD_Project.optimization.online_qraukf import (
    NumpyQraUkf, OnlineCMAES, OnlineQraUkf, params_from_theta,
    q_to_rotvec, qmul, qconj)
from SAD_Project.optimization.qraukf_params import (
    space as qraukf_space, tuned_theta, ONLINE_TUNED, TUNED)


_Z = np.array([1.0, 0.0, 0.0])
_R = np.array([1e-8, 1e-8, 1e-8])


# ---------------------------------------------------------------------------
# WP4: the search engine
# ---------------------------------------------------------------------------
def test_horizon_fires_exactly_at_h():
    t = OnlineCMAES(variant='imu', horizon=7, nis_gate=1e9, nis_window=5)
    reasons = [t.step(_Z, _R, _R, 0.1, nis=1.0) for _ in range(7)]
    assert reasons[:-1] == [None] * 6
    assert reasons[-1] == 'horizon'


def test_nis_gate_needs_consecutive_violations():
    t = OnlineCMAES(variant='imu', horizon=10 ** 9, nis_gate=16.27,
                    nis_window=5)
    # Scattered violations never trip: the streak resets on every clean sample.
    for i in range(20):
        nis = 20.0 if i % 2 == 0 else 1.0
        assert t.step(_Z, _R, _R, 0.1, nis=nis) is None
    # Five in a row do.
    reasons = [t.step(_Z, _R, _R, 0.1, nis=20.0) for _ in range(5)]
    assert reasons[:-1] == [None] * 4
    assert reasons[-1] == 'nis_gate'


def test_diagonal_fallback_when_nis_is_omitted():
    t = OnlineCMAES(variant='imu', horizon=10 ** 9, nis_gate=16.27,
                    nis_window=3)
    # innov' diag(s)^-1 innov = 25 for s = 1e-8 and innov = 5e-4 on one axis.
    z = np.array([5e-4, 0.0, 0.0])
    s = np.array([1e-8, 1e-8, 1e-8])
    reasons = [t.step(z, s, s, 0.1) for _ in range(3)]
    assert reasons[:-1] == [None, None]
    assert reasons[-1] == 'nis_gate'


def test_trust_region_is_inside_the_offline_box_and_non_degenerate():
    for variant in ('imu', 'actuator', 'hybrid'):
        names, bounds, _ = qraukf_space(variant)
        lb = np.array([b[0] for b in bounds], float)
        ub = np.array([b[1] for b in bounds], float)
        th0 = tuned_theta(variant)
        t = OnlineCMAES(variant=variant, trust_region=2.0)

        assert np.all(np.exp(t.trust_lo) >= lb * (1.0 - 1e-12))
        assert np.all(np.exp(t.trust_hi) <= ub * (1.0 + 1e-12))
        # TUNED is inside its own trust region.
        assert np.all(t.trust_lo <= np.log(th0) + 1e-12)
        assert np.all(t.trust_hi >= np.log(th0) - 1e-12)
        # Non-degenerate: every knob can move in at least one direction.
        assert np.all(t.trust_hi > t.trust_lo + 1e-12)

        # G5 regression: alpha may not go below max(lb, TUNED/kappa).
        i = names.index('alpha')
        assert np.exp(t.trust_lo[i]) >= max(lb[i], th0[i] / 2.0) * (1 - 1e-12)


def test_online_tuned_is_a_frozen_copy_of_tuned():
    for variant in ('imu', 'actuator', 'hybrid'):
        assert ONLINE_TUNED[variant] == TUNED[variant]
        assert ONLINE_TUNED[variant] is not TUNED[variant]


# ---------------------------------------------------------------------------
# WP4: the numpy filter is a faithful port
# ---------------------------------------------------------------------------
def _stream(n_steps=30.0):
    bp = make_batch_params(tuned_theta('imu'), 'qraukf', 'imu', 'realistic')
    opt = make_options(duration=n_steps, record_history=True)
    res = sad_py.run_estimator_kernel(1, 7, bp, opt)
    return {
        'q_meas': np.array(res['hist_q_meas']).reshape(-1, 4),
        'omega': np.array(res['hist_omega']).reshape(-1, 3),
        'tau': np.array(res['hist_tau']).reshape(-1, 3),
        'valid': np.array(res['hist_st_valid']),
        'sigma': np.array(res['hist_sigma']),
        'q_hat': np.array(res['hist_q_hat']).reshape(-1, 4),
        'nis': np.array(res['hist_nis']),
    }


def test_numpy_filter_matches_cpp():
    st = _stream()
    f = NumpyQraUkf(params_from_theta(tuned_theta('imu'), 'imu'))
    worst = 0.0
    nis_py = []
    for k in range(len(st['valid'])):
        out = f.step(st['q_meas'][k], st['omega'][k], st['tau'][k],
                     st['valid'][k] > 0, 0.1,
                     meas_sigma=float(st['sigma'][k]))
        err = q_to_rotvec(qmul(out['q_hat'], qconj(st['q_hat'][k])))
        worst = max(worst, float(np.linalg.norm(err)))
        nis_py.append(out['nis'])
    assert np.degrees(worst) < 1e-6, np.degrees(worst)

    nis_py = np.array(nis_py)
    ok = np.isfinite(st['nis']) & np.isfinite(nis_py)
    assert np.max(np.abs(nis_py[ok] - st['nis'][ok])) < 1e-5


# ---------------------------------------------------------------------------
# WP6: truth-free fallback and the off switch
# ---------------------------------------------------------------------------
def test_online_opt_off_leaves_the_filter_identical_to_tuned():
    assert C.QRAUKF_ONLINE_OPT is False
    st = _stream(20.0)
    loop = OnlineQraUkf(variant='imu',
                        tuner_kwargs={'horizon': 10 ** 9})
    ref = NumpyQraUkf(params_from_theta(tuned_theta('imu'), 'imu'))
    for k in range(len(st['valid'])):
        a = loop.step(st['q_meas'][k], st['omega'][k], st['tau'][k],
                      st['valid'][k] > 0, 0.1,
                      meas_sigma=float(st['sigma'][k]))
        b = ref.step(st['q_meas'][k], st['omega'][k], st['tau'][k],
                     st['valid'][k] > 0, 0.1,
                     meas_sigma=float(st['sigma'][k]))
        assert np.array_equal(a['q_hat'], b['q_hat'])
        assert np.array_equal(a['bias_hat'], b['bias_hat'])
    assert loop.tuner.disabled is False
    assert loop.fallbacks == []


def test_revert_to_tuned_on_sustained_rejection():
    loop = OnlineQraUkf(variant='imu',
                        tuner_kwargs={'horizon': 10 ** 9},
                        rejection_window=10, reject_ratio=0.5)
    q_good = np.array([0.0, 0.0, 0.0, 1.0])
    # 90 deg about x: far outside the hard gate.
    q_bad = np.array([np.sin(np.pi / 4), 0.0, 0.0, np.cos(np.pi / 4)])
    omega = np.zeros(3)
    tau = np.zeros(3)

    loop.step(q_good, omega, tau, True, 0.1)          # initialise
    for i in range(40):
        q = q_good if (i % 3 == 0) else q_bad
        loop.step(q, omega, tau, True, 0.1)

    assert loop.tuner.disabled is True
    assert any(f['why'] == 'sustained_rejection' for f in loop.fallbacks)
    # The applied parameters are back at TUNED.
    th = np.array([float(x) for x in loop.tuner.best_theta])
    assert np.allclose(th, tuned_theta('imu'))


def test_revert_on_covariance_inconsistency():
    loop = OnlineQraUkf(variant='imu',
                        tuner_kwargs={'horizon': 10 ** 9},
                        rejection_window=10 ** 9, reject_ratio=1.1,
                        nees_proxy_max=0.01, nis_proxy_window=20)
    q = np.array([0.0, 0.0, 0.0, 1.0])
    omega = np.zeros(3)
    tau = np.zeros(3)
    rng = np.random.default_rng(3)
    loop.step(q, omega, tau, True, 0.1)               # initialise
    for _ in range(60):
        # 2e-4 rad of tracker noise: inside the 5-sigma gate but far above the
        # q_obs the filter assumes, so the mean NIS sits well above nominal.
        d = rng.normal(0.0, 2e-4, 3)
        qm = qmul(q, np.array([d[0], d[1], d[2], 1.0]))
        loop.step(qm / np.linalg.norm(qm), omega, tau, True, 0.1)
    assert any(f['why'] == 'covariance_inconsistent' for f in loop.fallbacks)


# ---------------------------------------------------------------------------
# Regressions found by the WP5 bench
# ---------------------------------------------------------------------------
def test_replay_matches_the_live_filter():
    """The replay must score the same filter the loop is running.

    The first version of the buffer omitted ``meas_sigma``, so the replay fell
    back to ``q_obs`` while the live filter used the tracker's own sigma.  The
    two then disagreed about R, and the tuner optimised a filter that was not
    running.
    """
    st = _stream(40.0)
    tuner = OnlineCMAES(variant='imu', horizon=10 ** 9, popsize=2, j_norm='S')
    loop = OnlineQraUkf(variant='imu', tuner=tuner)
    live = []
    for k in range(len(st['valid'])):
        out = loop.step(st['q_meas'][k], st['omega'][k], st['tau'][k],
                        st['valid'][k] > 0, 0.1,
                        meas_sigma=float(st['sigma'][k]))
        if out['innov_valid']:
            live.append(out['nis'])
    live = np.array(live)
    replay = tuner._score_replay(tuned_theta('imu'))
    assert abs(replay - np.mean(live[tuner.warmup:])) < 0.05 * np.mean(live)


def test_nll_objective_ranks_with_accuracy_where_mean_nis_does_not():
    """The mean NIS is degenerate: inflating P lowers it and worsens the error.

    The innovation negative log-likelihood has no such direction, because the
    log-det term charges for over-conservatism.
    """
    from SAD_Project.optimization.est_kernel_optimizer import proxy_objective

    th0 = tuned_theta('imu')
    rows = []
    for mult in (0.5, 2.0):
        th = th0.copy()
        th[0] *= mult                      # gamma
        bp = make_batch_params(th, 'qraukf', 'imu', 'realistic')
        opt = make_options(duration=300.0, record_history=True)
        opt.st_sigma_drift = 3.0
        res = sad_py.run_estimator_kernel(1, 42, bp, opt)
        phase = np.array(res['hist_phase'])
        err = np.array(res['hist_err_deg'])
        rows.append({
            'gamma': mult,
            'track': float(np.sqrt(np.nanmean(err[phase == 2] ** 2))),
            'nll': proxy_objective(res, 'nll', phase=2),
            'nis': proxy_objective(res, 'S', phase=2),
        })

    lo, hi = rows
    assert lo['track'] < hi['track']          # gamma/2 is the better filter
    assert lo['nll'] < hi['nll']              # NLL agrees
    assert lo['nis'] > hi['nis']              # mean NIS disagrees


def test_online_defaults_track_core_config():
    """The flight module duplicates the non-tuned defaults; keep them honest."""
    from SAD_Project.optimization.online_qraukf import DEFAULT_PARAMS

    t = OnlineCMAES()
    assert t.horizon == C.QRAUKF_ONLINE_HORIZON
    assert t.nis_gate == C.QRAUKF_ONLINE_NIS_GATE
    assert t.nis_window == C.QRAUKF_ONLINE_NIS_WINDOW
    assert t.sigma0 == C.QRAUKF_ONLINE_SIGMA0
    assert t.sigma0_first == C.QRAUKF_ONLINE_SIGMA0_FIRST
    assert t.popsize == C.QRAUKF_ONLINE_POPSIZE
    assert t.lam == C.QRAUKF_ONLINE_LAMBDA

    for key, cfg in (('alpha', 'QRAUKF_ALPHA'), ('gamma', 'QRAUKF_GAMMA'),
                     ('q_obs', 'QRAUKF_Q_OBS'), ('q_gyro', 'QRAUKF_Q_GYRO'),
                     ('q_bias', 'QRAUKF_Q_BIAS'), ('q_rate', 'QRAUKF_Q_RATE'),
                     ('q_att', 'QRAUKF_Q_ATT'),
                     ('huber_delta', 'QRAUKF_HUBER_DELTA'),
                     ('rho', 'QRAUKF_RHO'), ('gate_sigma', 'QRAUKF_GATE_SIGMA'),
                     ('gate_bias_sigma', 'QRAUKF_GATE_BIAS_SIGMA'),
                     ('p0_att', 'QRAUKF_P0_ATT'), ('p0_bias', 'QRAUKF_P0_BIAS'),
                     ('p0_rate', 'QRAUKF_P0_RATE'), ('r_rate', 'QRAUKF_R_RATE')):
        assert DEFAULT_PARAMS[key] == getattr(C, cfg), key
