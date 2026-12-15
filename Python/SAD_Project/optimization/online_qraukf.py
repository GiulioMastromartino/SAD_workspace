"""On-line QRAUKF tuning (QRAUKF-002) -- numpy + ``cma`` only.

This module is the *flight* side of the proposal: it must run where the C++
estimator kernel does not.  It therefore contains

    * ``NumpyQraUkf`` -- a line-by-line port of ``qraukf_step``
      (``cpp/estimation/sad_qraukf.cpp``) used to score candidates on the
      buffered horizon.  It is not the flight filter; the flight filter is the
      C++ one.  It only has to be faithful enough that the *ranking* of
      candidates matches, which is what decision gate D1 (WP3) measures.
    * ``RingBuffer`` -- the horizon replay buffer, 12 doubles per step
      (``q_meas`` 4, ``omega_meas`` 3, ``tau_cmd`` 3, ``valid`` 1, ``dt`` 1),
      i.e. 960 kB for H = 10^4.
    * ``OnlineCMAES`` -- the truth-free search: log-space CMA-ES in the same
      coordinates as the off-line campaign, restricted to the trust region
      ``[TUNED/kappa, TUNED*kappa]``.
    * ``OnlineQraUkf`` -- the driver that wires a filter to the tuner and
      implements the truth-free safety fallback (WP6).

Design notes, in the order the proposal raises them:

* **Objective.**  ``J`` is the mean raw NIS, i.e. ``z' S^-1 z`` with
  ``S = P_zz + R0``.  This is exactly what the filter's own gate sees, and it
  is what ``hist_nis`` records (see ``sad_qraukf.cpp``).  The proposal's
  ``R_hat^-1`` form is available as ``j_norm='R'`` but is *not* the default:
  it ignores how uncertain the prediction was and therefore rewards a large
  ``R_hat``.
* **Trust region.**  The off-line box is too wide for an on-line search: the
  tuned ``alpha`` and ``delta`` sit on their lower bounds, so a search that
  starts at ``TUNED`` inside the raw box immediately wants to leave it.  The
  on-line box is ``[TUNED/kappa, TUNED*kappa]`` intersected with the off-line
  box.
* **Replay, not frozen innovation.**  Frozen-innovation scoring only moves
  ``delta`` (the innovations are fixed, so only the Huber weight changes).
  Replay re-runs the filter on the buffered inputs, which is the only way
  ``alpha``/``gamma``/``q_*`` can move ``J``.  The frozen path is kept as a
  documented fallback when no buffer is available.
* **No truth.**  ``EST_MAX_ERR_DEG`` never appears here.  The fallback rules
  are covariance consistency, sustained rejection and no-gain relaunches.

Usage::

    from SAD_Project.optimization.online_qraukf import OnlineQraUkf
    loop = OnlineQraUkf(variant='imu')
    for q_meas, omega_meas, tau_cmd, q_valid, dt in stream:
        out = loop.step(q_meas, omega_meas, tau_cmd, q_valid, dt)
"""
from __future__ import annotations

import math
from collections import deque

import numpy as np

import cma

from SAD_Project.core import config as C
from SAD_Project.optimization.qraukf_params import (
    space as qraukf_space, online_tuned_theta, tuned_theta, VARIANT_CODE)


def _cfg(name, default):
    """A QRAUKF_ONLINE_* value from core/config.py, or a local default.

    Read lazily so this module still imports on a target that has only the
    estimator and not the rest of the package.
    """
    try:
        from SAD_Project.core import config as C
        return getattr(C, name)
    except Exception:
        return default

# ---------------------------------------------------------------------------
# Non-tuned filter defaults.  These mirror core/config.py; the test suite
# asserts that they still match.  They are duplicated rather than imported so
# this module stays usable without the rest of the package (it is the flight
# side of the design).
# ---------------------------------------------------------------------------
DEFAULT_PARAMS = {
    'alpha': 0.005654771079971104,
    'beta': 2.0,
    'kappa': 0.0,
    'gamma': 37.28870631160345,
    'q_obs': 1.1586328595315525e-08,
    'q_gyro': 1.90096e-09,        # STIM277H ARW^2 (core/config.py)
    'q_bias': 5.876e-14,          # Safran RRW^2 (core/config.py)
    'q_st': 1.63e-15,
    'q_rate': 1e-6,
    'q_att': 1e-8,
    'p0_att': 1e-8,
    'p0_bias': 1e-8,
    'p0_st': 2.35044305390979e-9,
    'p0_rate': 2.5e-3,
    'q0': np.array([0.0, 0.0, 0.0, 1.0]),
    'rate_source': 'imu',          # 'imu' | 'actuator' | 'imu_actuator'
    'inertia': np.array([1.0, 1.0, 1.0]),
    'r_rate': 1e-6,
    'gate_rate_sigma': 0.0,
    'gate_sigma': 5.0,
    'gate_bias_sigma': 3.0,
    'huber_delta': 1.0006600069038458,
    'adapt': bool(getattr(C, 'QRAUKF_ADAPT', False)),   # production decision
    'rho': 0.1684777281285375,
    'r_min': 1e-10,
    'r_max': 1e-4,
    'q_factor_min': 0.1,
    'q_factor_max': 10.0,
    'coast_inflate': 1.05,
    'coast_cap': 50,
    'jae_fault_detect': False,
    'jae_chi2_threshold': 11.34,
    'ca_model': False,
    'reset_after': 10,
    'enabled': True,
}

_RATE_SOURCE = {'imu': 'imu', 'actuator': 'actuator',
                'hybrid': 'imu_actuator'}

_KN = 9
_KSP = 2 * _KN + 1


def mission_inertia():
    """The 6U inertia used by the actuator rate source (core/config.py)."""
    mass = 8.0
    lx, ly, lz = 0.10, 0.20, 0.30
    return np.array([mass / 12.0 * (ly * ly + lz * lz),
                     mass / 12.0 * (lx * lx + lz * lz),
                     mass / 12.0 * (lx * lx + ly * ly)])


# ---------------------------------------------------------------------------
# Quaternion helpers -- the same convention as cpp/core/sad_types.h.
# ---------------------------------------------------------------------------
def qmul(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return np.array([
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    ])


def qconj(q):
    return np.array([-q[0], -q[1], -q[2], q[3]])


def qnormalize(q):
    n = float(np.linalg.norm(q))
    return np.array([0.0, 0.0, 0.0, 1.0]) if n < 1e-15 else q / n


def q_from_rotvec(r):
    a = float(np.linalg.norm(r))
    if a < 1e-14:
        return np.array([0.0, 0.0, 0.0, 1.0])
    s = math.sin(0.5 * a) / a
    return np.array([r[0] * s, r[1] * s, r[2] * s, math.cos(0.5 * a)])


def q_to_rotvec(q):
    v = np.array(q[:3], dtype=float)
    n = float(np.linalg.norm(v))
    if n < 1e-14:
        return np.zeros(3)
    w = float(q[3])
    if w < 0.0:
        v = -v
        w = -w
    ang = 2.0 * math.atan2(n, w)
    return v * (ang / n)


def _psd_clamp(P, floor=1e-18):
    S = 0.5 * (P + P.T)
    if not np.all(np.isfinite(S)):
        return floor * np.eye(P.shape[0])
    ev, E = np.linalg.eigh(S)
    if not np.all(np.isfinite(ev)):
        return floor * np.eye(P.shape[0])
    if np.any(ev < floor):
        ev = np.maximum(ev, floor)
        return E @ np.diag(ev) @ E.T
    return S


def _chol(P):
    Ps = 0.5 * (P + P.T)
    try:
        return np.linalg.cholesky(Ps)
    except np.linalg.LinAlgError:
        Ps = _psd_clamp(Ps)
        try:
            return np.linalg.cholesky(Ps)
        except np.linalg.LinAlgError:
            return np.linalg.cholesky(1e-12 * np.eye(P.shape[0]))


# ---------------------------------------------------------------------------
# params_from_theta
# ---------------------------------------------------------------------------
def params_from_theta(theta, variant='imu', base=None):
    """Expand a tuning vector into a full ``QraUkfParams``-shaped dict."""
    names, _, _ = qraukf_space(variant)
    d = dict(zip(names, [float(x) for x in theta]))
    p = dict(DEFAULT_PARAMS if base is None else base)
    p['alpha'] = d['alpha']
    p['beta'] = 2.0
    p['kappa'] = 0.0
    p['gamma'] = d['gamma']
    p['q_obs'] = d['q_obs']
    p['rho'] = d['rho']
    p['huber_delta'] = d['delta']
    # Follow the production decision (core/config.QRAUKF_ADAPT): the C++ stream
    # the parity test replays is generated with the same switch.
    p['adapt'] = bool(getattr(C, 'QRAUKF_ADAPT', False))
    if 'q_gyro' in d:
        p['q_gyro'] = d['q_gyro']
        p['q_bias'] = d['q_bias']
    if 'q_rate' in d:
        p['q_rate'] = d['q_rate']
        p['q_att'] = d['q_att']
    if 'r_rate' in d:
        p['r_rate'] = d['r_rate']
    p['rate_source'] = _RATE_SOURCE[variant]
    p['inertia'] = mission_inertia() if variant == 'actuator' else np.ones(3)
    return p


def theta_from_params(p, variant='imu'):
    """The tuning vector of a parameter dict (inverse of params_from_theta)."""
    names, _, _ = qraukf_space(variant)
    alias = {'delta': 'huber_delta'}
    return np.array([float(p[alias.get(n, n)]) for n in names])


# ---------------------------------------------------------------------------
# The numpy QRAUKF
# ---------------------------------------------------------------------------
class NumpyQraUkf:
    """Port of ``qraukf_step``.  Enough to replay a horizon, nothing more.

    Deliberately not optimised: it is called ``popsize`` times per relaunch on
    a horizon, which is a few seconds of CPU, and readability is worth more
    than the constant factor.  The C++ filter remains the flight estimator.

    It mirrors the single-measurement step (one head per call).  The fused
    pair's joint 6-d update and the differential R estimator are C++-only
    (docs/R_ADAPT_PROPOSAL.md section 8); a two-head replay would have to call
    this step twice, which is the sequential approximation the joint form
    replaces.
    """

    def __init__(self, params):
        self.set_params(params, reset=True)

    # -- state ------------------------------------------------------------
    def set_params(self, params, reset=False):
        self.p = params
        # Per-head tracker-bias blocks: 1 = the 9-state filter, 2 = the fused
        # pair (12 states).  Runtime sizes, because numpy has no reason to
        # template it; the C++ kernel dispatches on the same parameter.
        self.n_st_heads = int(params.get('n_st_heads', 1) or 1)
        self._kn = 6 + 3 * self.n_st_heads
        self._ksp = 2 * self._kn + 1
        if reset:
            p = params
            self.q = qnormalize(np.asarray(p['q0'], dtype=float))
            self.bias = np.zeros(3)
            self.st_bias = np.zeros((self.n_st_heads, 3))
            self.P = np.zeros((self._kn, self._kn))
            self.P[:3, :3] = float(p['p0_att']) * np.eye(3)
            p0_slow = (float(p['p0_rate']) if p['rate_source'] == 'actuator'
                       else float(p['p0_bias']))
            self.P[3:6, 3:6] = p0_slow * np.eye(3)
            for j in range(self.n_st_heads):
                self.P[6 + 3 * j:9 + 3 * j, 6 + 3 * j:9 + 3 * j] = \
                    float(p['p0_st']) * np.eye(3)
            self.initialized = False
            self.omega_prev = np.zeros(3)
            self.have_prev = False
            self.omega_nom = np.zeros(3)
            self.r_diag = np.full(3, float(p['q_obs']))
            self.k_r_win = 256
            self.r_dz = np.zeros((self.k_r_win, 3))
            self.r_pzz = np.zeros((self.k_r_win, 3))
            self.r_win_n = 0
            self.r_win_i = 0
            self.q_factor = 1.0
            self.coast_steps = 0
            self.reject_streak = 0
            self.measurements_used = 0
            self.measurements_rejected = 0
            self.last_downweighted = False
        # A parameter swap keeps q, bias, P, r_diag, q_factor, coast_steps.

    # -- helpers ----------------------------------------------------------
    def _weights(self):
        p = self.p
        lam = p['alpha'] * p['alpha'] * (self._kn + p['kappa']) - self._kn
        c = self._kn + lam
        if not (c > 1e-12):
            return None
        wM = np.empty(self._ksp)
        wC = np.empty(self._ksp)
        wM[0] = lam / c
        wC[0] = wM[0] + (1.0 - p['alpha'] * p['alpha'] + p['beta'])
        wM[1:] = 1.0 / (2.0 * c)
        wC[1:] = wM[1:]
        return c, wM, wC

    def _build_sigma(self, q, b, bst, P, c):
        L = _chol(P)
        kn, ksp = self._kn, self._ksp
        xs = np.zeros((ksp, kn))
        xs[0, 3:6] = b
        for j in range(self.n_st_heads):
            xs[0, 6 + 3 * j:9 + 3 * j] = bst[j]
        s = math.sqrt(c)
        for i in range(kn):
            d = s * L[:, i]
            xs[1 + i] = xs[0] + d
            xs[1 + kn + i] = xs[0] - d
        qs = np.empty((ksp, 4))
        for i in range(ksp):
            qs[i] = qnormalize(qmul(q, q_from_rotvec(xs[i, :3])))
        return xs, qs

    # -- one filter step --------------------------------------------------
    def step(self, q_meas, omega_meas, torque_cmd, q_valid, dt,
             st_rate=0.0, meas_sigma=0.0, st_head=0, *, _retry_after_reset=False):
        p = self.p
        h = int(st_head)
        if h < 0 or h >= self.n_st_heads:
            h = 0
        out = {
            'q_hat': self.q.copy(),
            'bias_hat': self.bias.copy(),
            'st_bias_hat': (self.st_bias[0].copy()
                            if self.n_st_heads == 1 else self.st_bias.copy()),
            'omega_hat': (np.asarray(omega_meas) - self.bias
                          if p['rate_source'] == 'imu'
                          else self.omega_nom + self.bias),
            'updated': False,
            'rejected': False,
            'downweighted': False,
            'coasting': False,
            'innov_valid': False,
            'innov': np.zeros(3),
            'r_diag': np.zeros(3),
            'S': np.zeros((3, 3)),
            'nis': float('nan'),
            'initialized': self.initialized,
            'coast_steps': self.coast_steps,
        }
        q_meas = np.asarray(q_meas, dtype=float)
        omega_meas = np.asarray(omega_meas, dtype=float)
        torque_cmd = np.asarray(torque_cmd, dtype=float)
        q_valid = bool(q_valid)

        # Terma T1: rate-dependent measurement-noise base (variance).
        r_base = float(p['q_obs'])
        if meas_sigma > 0.0:
            r_base = meas_sigma * meas_sigma
        elif st_rate > 0.0:
            if st_rate <= 0.00872665:
                sig = 2.8e-6
            elif st_rate <= 0.0261799:
                sig = 8.1e-6
            else:
                sig = 2.9e-5
            sig = max(sig, 3.5e-6)
            r_base = sig * sig

        if not p['enabled']:
            return out

        w = self._weights()
        if w is None:
            return out
        c, wM, wC = w

        # ---- first measurement -----------------------------------------
        if not self.initialized:
            if q_valid:
                self.q = qnormalize(q_meas)
                self.bias = np.zeros(3)
                self.st_bias = np.zeros((self.n_st_heads, 3))
                self.P = np.zeros((self._kn, self._kn))
                self.P[:3, :3] = float(p['p0_att']) * np.eye(3)
                p0_slow = (float(p['p0_rate'])
                           if p['rate_source'] == 'actuator'
                           else float(p['p0_bias']))
                self.P[3:6, 3:6] = p0_slow * np.eye(3)
                for j in range(self.n_st_heads):
                    self.P[6 + 3 * j:9 + 3 * j, 6 + 3 * j:9 + 3 * j] = \
                        float(p['p0_st']) * np.eye(3)
                self.r_diag = np.full(3, r_base)
                self.q_factor = 1.0
                self.initialized = True
                self.measurements_used += 1
                out['updated'] = True
        elif q_valid:
            # ---- measurement update ------------------------------------
            # The C++ kernel refreshes r_diag from the per-frame sigma when
            # adaptation is off (the audit's r_diag fix); mirror that here so
            # the numpy port stays a faithful cross-check.
            if not p['adapt']:
                self.r_diag = np.full(3, r_base)
            xs, qs = self._build_sigma(self.q, self.bias, self.st_bias, self.P, c)
            zs = np.empty((self._ksp, 3))
            for i in range(self._ksp):
                bst_i = xs[i, 6 + 3 * h:9 + 3 * h]
                q_meas_i = qmul(q_meas, qconj(q_from_rotvec(-bst_i)))
                zs[i] = q_to_rotvec(qmul(q_meas_i, qconj(qs[i])))
            zbar = wM @ zs
            dz = zs - zbar
            S0 = (dz.T * wC) @ dz
            Pxz = ((xs - xs[0]).T * wC) @ dz
            R0 = np.diag(self.r_diag)
            S = S0 + R0
            innov = zbar

            if not (np.all(np.isfinite(S)) and np.all(np.isfinite(Pxz))
                    and np.all(np.isfinite(innov))):
                self.measurements_rejected += 1
                self.reject_streak += 1
                out['rejected'] = True
                out['initialized'] = self.initialized
                return out

            nis_raw = float(innov @ np.linalg.solve(S, innov))
            out['innov_valid'] = True
            out['innov'] = innov
            out['r_diag'] = self.r_diag.copy()
            out['S'] = S
            out['nis'] = nis_raw

            hard_reject = False
            if not _retry_after_reset and p['gate_sigma'] > 0.0 and nis_raw > p['gate_sigma'] ** 2:
                hard_reject = True
                self.measurements_rejected += 1
                self.reject_streak += 1
                out['rejected'] = True
                if self.reject_streak > p['reset_after']:
                    self.q = qnormalize(q_meas)
                    self.bias = np.zeros(3)
                    self.st_bias = np.zeros((self.n_st_heads, 3))
                    self.P = np.zeros((self._kn, self._kn))
                    self.P[:3, :3] = float(p['p0_att']) * np.eye(3)
                    p0_slow = (float(p['p0_rate'])
                               if p['rate_source'] == 'actuator'
                               else float(p['p0_bias']))
                    self.P[3:6, 3:6] = p0_slow * np.eye(3)
                    for j in range(self.n_st_heads):
                        self.P[6 + 3 * j:9 + 3 * j, 6 + 3 * j:9 + 3 * j] = \
                            float(p['p0_st']) * np.eye(3)
                    self.r_diag = np.full(3, r_base)
                    self.q_factor = 1.0
                    self.reject_streak = 0
                    self.r_win_n = self.r_win_i = 0
                    self.r_dz.fill(0.0)
                    self.r_pzz.fill(0.0)
                    self.coast_steps = 0
                    self.omega_nom.fill(0.0)
                    self.omega_prev.fill(0.0)
                    self.have_prev = False
                    return self.step(q_meas, omega_meas, torque_cmd, q_valid, dt,
                                     st_rate, meas_sigma, st_head, _retry_after_reset=True)

            if not hard_reject:
                self.reject_streak = 0
                hw = 1.0
                if (p['huber_delta'] > 0.0
                        and nis_raw > p['huber_delta'] ** 2):
                    hw = p['huber_delta'] / math.sqrt(nis_raw)
                    hw = min(max(hw, 1e-6), 1.0)
                    out['downweighted'] = True
                    self.last_downweighted = True
                else:
                    self.last_downweighted = False
                Reff = np.diag(self.r_diag / (hw * hw))
                Seff = S0 + Reff
                nis = float(innov @ np.linalg.solve(Seff, innov))
                K = Pxz @ np.linalg.inv(Seff)
                bias_gated = False
                if (p['gate_bias_sigma'] > 0.0
                        and nis > p['gate_bias_sigma'] ** 2):
                    K[3:6] = 0.0
                    bias_gated = True
                    self.measurements_rejected += 1
                    out['rejected'] = True

                if self.n_st_heads == 2:
                    other = 1 - h
                    K[6 + 3 * other:9 + 3 * other] = 0.0
                dx = -K @ innov

                self.q = qnormalize(qmul(self.q, q_from_rotvec(dx[:3])))
                self.bias = self.bias + dx[3:6]
                self.st_bias[h] = self.st_bias[h] + dx[6 + 3 * h:9 + 3 * h]
                if bias_gated or self.n_st_heads == 2:
                    cross = K @ Pxz.T
                    self.P += K @ Seff @ K.T - cross - cross.T
                else:
                    self.P -= K @ Seff @ K.T
                self.P = 0.5 * (self.P + self.P.T)
                self.measurements_used += 1
                out['updated'] = True

                if p['adapt'] and not bias_gated and hw > 0.999:
                    # Windowed, unbiased R estimator (mirror of the C++ kernel,
                    # docs/R_ADAPT_PROPOSAL.md): R = var_window(dz) - mean(P_zz).
                    i = self.r_win_i
                    self.r_dz[i] = innov
                    self.r_pzz[i] = np.array([S0[0, 0], S0[1, 1], S0[2, 2]])
                    self.r_win_i = (i + 1) % self.k_r_win
                    if self.r_win_n < self.k_r_win:
                        self.r_win_n += 1
                    if self.r_win_n >= 64:
                        n = self.r_win_n
                        m = self.r_dz[:n].mean(axis=0)
                        dd = self.r_dz[:n] - m
                        v = (dd * dd).mean(axis=0)
                        pz = self.r_pzz[:n].mean(axis=0)
                        sig_m = (meas_sigma if meas_sigma > 0.0
                                 else math.sqrt(max(r_base, 1e-20)))
                        lo = 0.09 * sig_m * sig_m
                        hi = 9.00 * sig_m * sig_m
                        tgt = np.clip(v - pz, lo, hi)
                        self.r_diag = ((1.0 - p['rho']) * self.r_diag
                                       + p['rho'] * tgt)
                        self.r_diag = np.clip(self.r_diag,
                                              p['r_min'], p['r_max'])
                    # q_factor is held at 1.0: Q comes from the gyro spec, not
                    # from NIS-driven adaptation (same as the C++ kernel).

        # ---- declared gauge (per-head filters) --------------------------
        # Only the difference of the per-head biases is observable.  Hold the
        # common mode at its prior (zero mean) by moving it into the attitude:
        #   q <- q (x) exp(-c),  b_j <- b_j - c,  c = mean_j b_j
        # Every residual is invariant, so this only fixes the representation.
        if self.n_st_heads > 1:
            cg = self.st_bias.mean(axis=0)
            self.q = qnormalize(qmul(self.q, q_from_rotvec(-cg)))
            self.st_bias = self.st_bias - cg

        # ---- hybrid rate measurement -----------------------------------
        if p['rate_source'] == 'imu_actuator' and self.initialized:
            z = omega_meas - self.omega_nom
            Sr = self.P[3:6, 3:6] + float(p['r_rate']) * np.eye(3)
            Pbb = self.P[:, 3:6]
            innr = z - self.bias
            accept = True
            if p['gate_rate_sigma'] > 0.0:
                nisr = float(innr @ np.linalg.solve(Sr, innr))
                accept = nisr <= p['gate_rate_sigma'] ** 2
            if accept:
                K = Pbb @ np.linalg.inv(Sr)
                dx = K @ innr
                self.bias = self.bias + dx[3:6]
                self.P = self.P - K @ Sr @ K.T
                self.P = 0.5 * (self.P + self.P.T)
                self.measurements_used += 1
                out['updated'] = True
            else:
                self.measurements_rejected += 1
                out['rejected'] = True

        # ---- time update -----------------------------------------------
        xs, qs = self._build_sigma(self.q, self.bias, self.st_bias, self.P, c)
        qpred = np.empty((self._ksp, 4))
        xpred = np.zeros((self._ksp, self._kn))
        for i in range(self._ksp):
            b_i = xs[i, 3:6]
            if p['rate_source'] == 'imu':
                wi = omega_meas - b_i
                if p['ca_model'] and self.have_prev:
                    alpha = (omega_meas - self.omega_prev) / dt
                    wi = wi + 0.5 * alpha * dt
            else:
                wi = self.omega_nom + b_i
            qpred[i] = qnormalize(qmul(qs[i], q_from_rotvec(wi * dt)))
            xpred[i, 3:6] = b_i
            for j in range(self.n_st_heads):
                xpred[i, 6 + 3 * j:9 + 3 * j] = xs[i, 6 + 3 * j:9 + 3 * j]

        d = np.empty((self._ksp, self._kn))
        for i in range(self._ksp):
            d[i, :3] = q_to_rotvec(qmul(qconj(qpred[0]), qpred[i]))
            d[i, 3:6] = xpred[i, 3:6]
            for j in range(self.n_st_heads):
                d[i, 6 + 3 * j:9 + 3 * j] = xpred[i, 6 + 3 * j:9 + 3 * j]
        dmean = wM @ d
        dd = d - dmean
        Pbar = (dd.T * wC) @ dd

        is_imu = p['rate_source'] == 'imu'
        var_att = (p['gamma'] * (p['q_gyro'] if is_imu else p['q_att'])
                   * dt * self.q_factor)
        var_slow = (p['gamma'] * (p['q_bias'] if is_imu else p['q_rate'])
                    * dt * self.q_factor)
        var_st = float(p['q_st']) * dt * self.q_factor
        for i in range(3):
            Pbar[i, i] += var_att
        for i in range(3, 6):
            Pbar[i, i] += var_slow
        for j in range(self.n_st_heads):
            for i in range(6 + 3 * j, 9 + 3 * j):
                Pbar[i, i] += var_st

        self.q = qnormalize(qmul(qpred[0], q_from_rotvec(dmean[:3])))
        self.bias = dmean[3:6]
        for j in range(self.n_st_heads):
            self.st_bias[j] = dmean[6 + 3 * j:9 + 3 * j]
        Pnew = 0.5 * (Pbar + Pbar.T)
        if not (np.all(np.isfinite(Pnew)) and np.all(np.isfinite(self.q))
                and np.all(np.isfinite(self.bias))):
            Pnew = _psd_clamp(Pnew)
            if not np.all(np.isfinite(self.q)):
                self.q = np.array([0.0, 0.0, 0.0, 1.0])
            if not np.all(np.isfinite(self.bias)):
                self.bias = np.zeros(3)
            if not np.all(np.isfinite(self.st_bias)):
                self.st_bias = np.zeros((self.n_st_heads, 3))
        self.P = Pnew

        # ---- dropout coast ---------------------------------------------
        cap = max(int(p['coast_cap']), 1)
        if not q_valid and self.initialized:
            self.coast_steps = min(self.coast_steps + 1, cap)
            if p['coast_inflate'] > 1.0:
                self.P[:3, :3] *= p['coast_inflate']
                self.P[3:6, 3:6] *= p['coast_inflate']
                self.P = 0.5 * (self.P + self.P.T)
            out['coasting'] = True
        elif q_valid:
            self.coast_steps = 0

        # ---- the nominal rate (torque model) ---------------------------
        if p['rate_source'] != 'imu':
            I = np.asarray(p['inertia'], dtype=float)
            nsub = max(1, int(math.ceil(dt / 0.02)))
            h = dt / nsub
            for _ in range(nsub):
                Iw = I * self.omega_nom
                tq = torque_cmd - np.cross(self.omega_nom, Iw)
                self.omega_nom = self.omega_nom + (tq / I) * h
                n = float(np.linalg.norm(self.omega_nom))
                if not math.isfinite(n):
                    self.omega_nom = np.zeros(3)
                    break
                if n > 10.0:
                    self.omega_nom *= 10.0 / n

        self.omega_prev = omega_meas.copy()
        self.have_prev = True

        out['q_hat'] = self.q.copy()
        out['bias_hat'] = self.bias.copy()
        out['st_bias_hat'] = (self.st_bias[0].copy()
                              if self.n_st_heads == 1 else self.st_bias.copy())
        out['omega_hat'] = (omega_meas - self.bias
                            if p['rate_source'] == 'imu'
                            else self.omega_nom + self.bias)
        out['initialized'] = self.initialized
        out['coast_steps'] = self.coast_steps
        return out


# ---------------------------------------------------------------------------
# The replay buffer
# ---------------------------------------------------------------------------
class RingBuffer:
    """Fixed-size ring of the inputs a horizon replay needs.

    13 doubles per step: q_meas (4), omega_meas (3), tau_cmd (3), valid (1),
    dt (1), meas_sigma (1).  At H = 10^4 that is 1.04 MB.

    ``meas_sigma`` has to be buffered: the flight filter is handed the tracker's
    own sigma every step, and ``qraukf_step`` uses it *instead of* ``q_obs`` as
    the measurement-noise base.  Without it a replay would silently score a
    filter with a different R than the one running, and ``q_obs`` -- which is
    inert on the live path -- would appear to matter.
    """

    NCOLS = 13

    def __init__(self, capacity):
        self.capacity = max(1, int(capacity))
        self.data = np.empty((self.capacity, self.NCOLS), dtype=float)
        self.n = 0
        self.head = 0

    def __len__(self):
        return self.n

    def push(self, q_meas, omega_meas, tau_cmd, valid, dt, meas_sigma=0.0):
        self.data[self.head, 0:4] = q_meas
        self.data[self.head, 4:7] = omega_meas
        self.data[self.head, 7:10] = tau_cmd
        self.data[self.head, 10] = 1.0 if valid else 0.0
        self.data[self.head, 11] = dt
        self.data[self.head, 12] = float(meas_sigma)
        self.head = (self.head + 1) % self.capacity
        self.n = min(self.n + 1, self.capacity)

    def clear(self):
        self.n = 0
        self.head = 0

    def rows(self):
        """Oldest-to-newest view (a copy when the ring has wrapped)."""
        if self.n < self.capacity:
            return self.data[:self.n]
        return np.concatenate((self.data[self.head:], self.data[:self.head]))


# ---------------------------------------------------------------------------
# The on-line search
# ---------------------------------------------------------------------------
class OnlineCMAES:
    """Truth-free on-line tuning of a QRAUKF variant.

    One ``relaunch`` is one CMA-ES generation: ``popsize`` candidates scored by
    replaying the buffer, then ``tell``.  The applied ``best_theta`` only moves
    when a candidate beats the current centre, so a generation that finds
    nothing better leaves the filter alone.
    """

    def __init__(self, variant='imu', start=None,
                 sigma0=_cfg('QRAUKF_ONLINE_SIGMA0', 0.15),
                 sigma0_first=_cfg('QRAUKF_ONLINE_SIGMA0_FIRST', 0.4),
                 popsize=_cfg('QRAUKF_ONLINE_POPSIZE', 6),
                 horizon=_cfg('QRAUKF_ONLINE_HORIZON', 10_000),
                 nis_gate=_cfg('QRAUKF_ONLINE_NIS_GATE', 16.27),
                 nis_window=_cfg('QRAUKF_ONLINE_NIS_WINDOW', 50),
                 trust_region=_cfg('QRAUKF_ONLINE_TRUST_REGION', 2.0),
                 lam=_cfg('QRAUKF_ONLINE_LAMBDA', 0.1),
                 seed=0, buffer_size=None, replay=True, warmup=20,
                 min_updates=200,
                 j_norm=_cfg('QRAUKF_ONLINE_J_NORM', 'nll'),
                 max_no_gain=3, scorer=None, n_ready=None):
        self.variant = variant
        self.names, bounds, defaults = qraukf_space(variant)
        self.lb = np.array([b[0] for b in bounds], dtype=float)
        self.ub = np.array([b[1] for b in bounds], dtype=float)

        base = (online_tuned_theta(variant) if start is None
                else np.asarray(start, float))
        self.x_center = np.log(np.clip(base, self.lb, self.ub))
        log_k = math.log(float(trust_region))
        self.trust_lo = np.maximum(np.log(self.lb), self.x_center - log_k)
        self.trust_hi = np.minimum(np.log(self.ub), self.x_center + log_k)

        self.sigma0 = float(sigma0)
        self.sigma0_first = float(sigma0_first)
        self.popsize = int(popsize)
        self.horizon = int(horizon)
        self.nis_gate = float(nis_gate)
        self.nis_window = int(nis_window)
        self.lam = float(lam)
        self.seed = int(seed)
        self.warmup = int(warmup)
        self.min_updates = int(min_updates)
        self.j_norm = j_norm
        self.max_no_gain = int(max_no_gain)
        self.replay = bool(replay)
        # An external scorer replaces the in-process replay.  The mission rig
        # uses it: the candidates are scored by the *flight* filter through
        # `replay_qraukf`, so the search is identical but the filter is the
        # one actually running.  `n_ready` reports how many samples the
        # external buffer holds.
        self._scorer = scorer
        self._n_ready = n_ready
        # The buffer is always kept: `replay=False` only switches the *scorer*
        # to the frozen-innovation approximation, and that approximation still
        # needs one pass over the window to snapshot z, R_hat and S0.
        self.buffer = RingBuffer(buffer_size or horizon)

        self.best_theta = np.exp(self.x_center).copy()
        self.best_J = float('inf')
        self.disabled = False
        self.no_gain_streak = 0
        self.n_relaunches = 0
        self.history = []

        self._es = None
        self._n_updates = 0
        self._sum_J = 0.0
        self._nis_streak = 0
        self._last_center_J = float('inf')
        self._frozen = None      # (innov, r_diag, S0) rows for the fallback

    # -- feeding ----------------------------------------------------------
    def push(self, q_meas, omega_meas, tau_cmd, valid, dt, meas_sigma=0.0):
        self.buffer.push(q_meas, omega_meas, tau_cmd, valid, dt,
                         meas_sigma=meas_sigma)

    def step(self, innov, r_diag, s_diag, dt, nis=None, logdet_S=None):
        """Consume one fused update.

        Returns ``None``, ``'horizon'`` or ``'nis_gate'``.  ``nis`` is the
        exact ``z' S^-1 z`` from the filter; when it is omitted the diagonal
        approximation ``sum(innov^2 / s_diag)`` is used.  ``logdet_S`` is
        ``log det S``; when it is omitted the diagonal approximation is used.
        Both only matter for the objective, never for the gate, which always
        uses ``nis``.
        """
        if self.disabled:
            return None
        innov = np.asarray(innov, dtype=float)
        r_diag = np.asarray(r_diag, dtype=float)
        s_diag = np.asarray(s_diag, dtype=float)
        if nis is None:
            safe = np.maximum(s_diag, 1e-30)
            nis_v = float(np.sum(innov * innov / safe))
        else:
            nis_v = float(nis)
        if not math.isfinite(nis_v):
            return None

        self._n_updates += 1
        if self.j_norm == 'nll':
            if logdet_S is None:
                logdet = float(np.sum(np.log(np.maximum(s_diag, 1e-30))))
            else:
                logdet = float(logdet_S)
            self._sum_J += logdet + nis_v
        elif self.j_norm == 'S':
            self._sum_J += nis_v
        else:
            self._sum_J += float(np.sum(innov * innov
                                        / np.maximum(r_diag, 1e-30)))

        if nis_v > self.nis_gate:
            self._nis_streak += 1
        else:
            self._nis_streak = 0

        if self._nis_streak >= self.nis_window:
            self._nis_streak = 0
            return 'nis_gate'
        if self._n_updates >= self.horizon:
            return 'horizon'
        return None

    # -- scoring ----------------------------------------------------------
    def _score_replay(self, theta):
        rows = self.buffer.rows()
        p = params_from_theta(theta, self.variant)
        f = NumpyQraUkf(p)
        total = 0.0
        n = 0
        for r in rows:
            out = f.step(r[0:4], r[4:7], r[7:10], r[10] > 0.5, r[11],
                         meas_sigma=float(r[12]))
            if not out['innov_valid']:
                continue
            if n >= self.warmup:
                if self.j_norm == 'nll':
                    total += float(np.linalg.slogdet(out['S'])[1]) + out['nis']
                elif self.j_norm == 'S':
                    total += out['nis']
                else:
                    total += float(np.sum(out['innov'] ** 2
                                          / np.maximum(out['r_diag'], 1e-30)))
            n += 1
        scored = max(0, n - self.warmup)
        return total / scored if scored else float('inf')

    def _score_frozen(self, theta):
        """Frozen-innovation fallback: only ``delta`` can move this."""
        if self._frozen is None:
            return float('inf')
        innov, r_diag, S0 = self._frozen
        p = params_from_theta(theta, self.variant)
        delta = float(p['huber_delta'])
        nis = np.einsum('ni,ni->n', innov, innov / np.maximum(r_diag, 1e-30))
        w = np.ones_like(nis)
        hot = nis > delta * delta
        w[hot] = np.clip(delta / np.sqrt(nis[hot]), 1e-6, 1.0)
        S = S0 + (r_diag / (w * w)[:, None])[:, :, None] * np.eye(3)
        vals = np.einsum('ni,nij,nj->n', innov, np.linalg.inv(S), innov)
        if not vals.size:
            return float('inf')
        if self.j_norm == 'nll':
            _, logdet = np.linalg.slogdet(S)
            return float(np.mean(logdet + vals))
        if self.j_norm == 'R':
            vals = np.einsum('ni,ni->n', innov, innov
                             / np.maximum(r_diag, 1e-30))
        return float(np.mean(vals))

    def _score(self, theta):
        if self._scorer is not None:
            return float(self._scorer(theta))
        if (self.replay and self.buffer is not None
                and len(self.buffer) >= self.min_updates):
            return self._score_replay(theta)
        return self._score_frozen(theta)

    def _penalty(self, theta):
        dx = np.log(theta) - self.x_center
        return self.lam * float(np.sum(dx * dx))

    # -- the search -------------------------------------------------------
    def relaunch(self, reason):
        """One CMA-ES generation.  Returns a dict describing what happened."""
        if self.disabled:
            return {'reason': reason, 'changed': False, 'skipped': 'disabled'}
        self.n_relaunches += 1
        self._freeze_if_needed()

        if self._scorer is not None:
            ready = int(self._n_ready()) if self._n_ready is not None else 0
            if ready < self.min_updates:
                return {'reason': reason, 'changed': False, 'skipped': 'warmup'}
        elif self.buffer is None and self._frozen is None:
            return {'reason': reason, 'changed': False, 'skipped': 'no_data'}
        elif len(self.buffer) < self.min_updates:
            return {'reason': reason, 'changed': False, 'skipped': 'warmup'}

        if self._es is None:
            self._es = cma.CMAEvolutionStrategy(
                list(self.x_center), self.sigma0_first,
                inopts={'bounds': [list(self.trust_lo), list(self.trust_hi)],
                        'popsize': self.popsize, 'seed': self.seed,
                        'verbose': -9, 'tolx': 1e-4, 'tolfun': 1e-8})
        else:
            self._es.sigma = self.sigma0

        xs = self._es.ask()
        thetas = [np.exp(np.clip(x, self.trust_lo, self.trust_hi)) for x in xs]
        Js = [self._score(t) for t in thetas]
        total = [j + self._penalty(t) for j, t in zip(Js, thetas)]
        self._es.tell(xs, total)

        i = int(np.argmin(total))
        cand_J = Js[i]
        cand_theta = thetas[i]

        # Compare against the theta that is actually running, not against the
        # trust-region centre.  A generation that cannot beat the applied
        # parameters must leave them alone even if it beats TUNED: otherwise
        # the loop can walk downhill in J and uphill in error, one generation
        # at a time.
        applied_theta = (self.best_theta if math.isfinite(self.best_J)
                         else np.exp(self.x_center))
        center_J = self._score(applied_theta)
        self._last_center_J = center_J

        changed = False
        if math.isfinite(cand_J) and cand_J < 0.99 * center_J:
            self.best_theta = np.array(cand_theta, dtype=float)
            self.best_J = cand_J
            changed = True
            self.no_gain_streak = 0
        else:
            self.no_gain_streak += 1

        info = {'reason': reason, 'changed': changed,
                'applied_J': center_J, 'candidate_J': cand_J,
                'best_J': self.best_J,
                'no_gain_streak': self.no_gain_streak,
                'theta': [float(x) for x in self.best_theta]}
        self.history.append(info)

        self._n_updates = 0
        self._sum_J = 0.0
        self._nis_streak = 0
        if self.buffer is not None:
            self.buffer.clear()
        return info

    def _freeze_if_needed(self):
        """Snapshot the current innovations for the frozen fallback."""
        if self.buffer is None or self._frozen is not None:
            return
        if len(self.buffer) < self.min_updates:
            return
        rows = self.buffer.rows()
        p = params_from_theta(self.best_theta, self.variant)
        f = NumpyQraUkf(p)
        innov, r_diag, S0 = [], [], []
        for r in rows:
            out = f.step(r[0:4], r[4:7], r[7:10], r[10] > 0.5, r[11],
                         meas_sigma=float(r[12]))
            if not out['innov_valid']:
                continue
            innov.append(out['innov'])
            r_diag.append(out['r_diag'])
            S0.append(out['S'] - np.diag(out['r_diag']))
        if innov:
            self._frozen = (np.array(innov), np.array(r_diag), np.array(S0))

    def disable(self, why=''):
        """Stop tuning and pin the applied parameters (WP6 fallback)."""
        self.disabled = True
        self.best_theta = online_tuned_theta(self.variant).copy()
        self.history.append({'reason': 'disable', 'why': why,
                             'changed': True,
                             'theta': [float(x) for x in self.best_theta]})

    @property
    def applied_J(self):
        """Mean J of the horizon currently being accumulated."""
        return (self._sum_J / self._n_updates) if self._n_updates else float('nan')


# ---------------------------------------------------------------------------
# The driver: filter + tuner + truth-free fallback (WP6)
# ---------------------------------------------------------------------------
class OnlineQraUkf:
    """A QRAUKF with on-line tuning and no truth-based checks anywhere.

    Fallback rules (the truth-free replacement for the proposal's
    ``max_err > 1 deg``):

    1. **Covariance consistency** -- the mean raw NIS over a long window must
       stay near its nominal value (3 for a 3-D innovation).  A sustained
       ``mean NIS`` far above nominal means P and/or R are inconsistent.
    2. **Sustained rejection** -- more than ``reject_ratio`` of a window of
       measurements rejected by the hard gate.
    3. **No-gain relaunches** -- ``max_no_gain`` consecutive relaunches that
       cannot improve ``J``.

    Any trip reverts to ``TUNED`` and disables on-line tuning until the caller
    re-enables it (``enable()``).
    """

    def __init__(self, variant='imu', tuner=None, tuner_kwargs=None,
                 rejection_window=100, reject_ratio=0.5,
                 nees_proxy_max=30.0, nis_proxy_window=200):
        self.variant = variant
        self.tuner = tuner if tuner is not None else OnlineCMAES(
            variant=variant, **(tuner_kwargs or {}))
        self.params = params_from_theta(self.tuner.best_theta, variant)
        self.filter = NumpyQraUkf(self.params)
        self.t = 0.0
        self.reject_ratio = float(reject_ratio)
        self.nees_proxy_max = float(nees_proxy_max)
        self._rej_win = deque(maxlen=int(rejection_window))
        self._nis_win = deque(maxlen=int(nis_proxy_window))
        self.fallbacks = []
        self.measurements = 0

    # -- control ----------------------------------------------------------
    def enable(self):
        self.tuner.disabled = False
        self.tuner.no_gain_streak = 0
        self._rej_win.clear()
        self._nis_win.clear()

    def _apply_best(self):
        self.params = params_from_theta(self.tuner.best_theta, self.variant)
        self.filter.set_params(self.params, reset=False)

    def _revert(self, why):
        self.tuner.disable(why)
        self._apply_best()
        self.fallbacks.append({'t': self.t, 'why': why})
        self._rej_win.clear()
        self._nis_win.clear()

    # -- one step ---------------------------------------------------------
    def step(self, q_meas, omega_meas, torque_cmd, q_valid, dt,
             st_rate=0.0, meas_sigma=0.0):
        out = self.filter.step(q_meas, omega_meas, torque_cmd, q_valid, dt,
                               st_rate=st_rate, meas_sigma=meas_sigma)
        self.tuner.push(q_meas, omega_meas, torque_cmd, q_valid, dt,
                        meas_sigma=meas_sigma)
        self.t += dt

        if not out['innov_valid']:
            return out

        self.measurements += 1
        self._rej_win.append(1 if out['rejected'] else 0)
        self._nis_win.append(out['nis'])

        reason = self.tuner.step(
            out['innov'], out['r_diag'], np.diag(out['S']), dt,
            nis=out['nis'], logdet_S=float(np.linalg.slogdet(out['S'])[1]))
        if reason is not None and not self.tuner.disabled:
            info = self.tuner.relaunch(reason)
            if info.get('changed'):
                self._apply_best()

        # ---- truth-free fallback ---------------------------------------
        if not self.tuner.disabled:
            if (len(self._rej_win) == self._rej_win.maxlen
                    and (sum(self._rej_win) / len(self._rej_win)
                         > self.reject_ratio)):
                self._revert('sustained_rejection')
            elif (len(self._nis_win) == self._nis_win.maxlen
                    and float(np.mean(self._nis_win)) > self.nees_proxy_max):
                self._revert('covariance_inconsistent')
            elif self.tuner.no_gain_streak >= self.tuner.max_no_gain:
                self._revert('no_gain')
        return out
