"""NIS-versus-bias-error law for the star-tracker bias window.

The window NIS is an exact quadratic in the candidate bias:

    NIS(b) = NIS_min + (b - b_ml)' H (b - b_ml),
    H      = sum_k S_k^-1,          b_ml = argmin NIS.

Writing the candidate error against the truth, e = b - b_true, and the
filter's own error e_f = b_ml - b_true:

    NIS(e) = NIS_min + (e - e_f)' H (e - e_f).

This script records the per-frame innovations/S for a handful of seeds,
evaluates NIS on axis sweeps, 2-D planes and random candidates, and fits the
law.  The single-head (9-state) case is the one requested here: there is no
differential, all three bias components are gauge, and e_f is the filter's
gauge split (near zero), so the NIS minimum sits near the *wrong* bias while
the truth is ~10 arcsec away.

Examples
--------
    # 1 head, 9-state production cadence (1.0 s)
    python -m SAD_Project.diagnostics.bias_nis_law --heads 1 --track-dt 1.0 \
        --out-prefix SAD_Project/results_diagnostics/bias_nis_law_1h_dt1

    # 1 head, matched 0.2 s cadence
    python -m SAD_Project.diagnostics.bias_nis_law --heads 1 --track-dt 0.2 \
        --out-prefix SAD_Project/results_diagnostics/bias_nis_law_1h_dt02

The script writes ``<prefix>.json`` (law coefficients and sweeps),
``<prefix>.npz`` (every evaluated candidate) and ``<prefix>_fig*.png``.
No production default is changed.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Any, Dict, List, Tuple

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'python'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..', 'Python'))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import sad_py
from SAD_Project.diagnostics.bias_nis_search import (
    AS, AS_RAD, _as_list, _nis_parts, build_bp, extract_frames, load_theta,
    select_window)


# ---------------------------------------------------------------------------
# exact quadratic terms of the window NIS
# ---------------------------------------------------------------------------
def quadratic_terms(frames: Dict[str, Any], heads: int
                    ) -> Tuple[np.ndarray, np.ndarray, float, int]:
    """Return H, g, c0, dof such that NIS(d) = c0 + 2 g'd + d'Hd.

    ``d`` is the 3- or 6-vector body-frame bias offset from ``frames.b_ref``
    in radians.  The construction is the same active-block sum used by the
    NIS evaluator; the single-head path only fills the head-1 block.
    """
    dim = 3 if heads == 1 else 6
    H = np.zeros((dim, dim))
    g = np.zeros(dim)
    c0 = 0.0
    nz = frames['nz']
    heads_mask = frames['heads']
    for i, n in enumerate(nz):
        if n == 6:
            z = np.r_[frames['zb1'][i] + frames['cref'][i, :3],
                      frames['zb2'][i] + frames['cref'][i, 3:]]
            w = frames['Sinv'][i]
            H += w
            g += w @ z
            c0 += float(z @ w @ z)
        elif n == 3:
            w = frames['Sinv'][i, :3, :3]
            if heads_mask[i] & 1:
                z = frames['zb1'][i] + frames['cref'][i, :3]
                H[:3, :3] += w
                g[:3] += w @ z
                c0 += float(z @ w @ z)
            else:
                # lone head-2 frame: stored in last_innov (head-1 slot)
                z = frames['zb1'][i] + frames['cref'][i, 3:]
                H[3:, 3:] += w
                g[3:] += w @ z
                c0 += float(z @ w @ z)
    return H, g, c0, int(nz.sum())


def nis_from_quadratic(b_as: np.ndarray, H: np.ndarray, g: np.ndarray,
                       c0: float, b_ref_as: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """NIS total and per-dof for absolute biases in arcsec."""
    d_as = np.asarray(b_as, float) - np.asarray(b_ref_as, float)[None, :]
    d = d_as * AS_RAD
    nis = c0 + 2.0 * (d @ g) + np.einsum('ni,ij,nj->n', d, H, d)
    return nis, d_as


# ---------------------------------------------------------------------------
# candidate sets
# ---------------------------------------------------------------------------
def _axis_samples(truth: np.ndarray, band_as: float, step_as: float):
    out = []
    for i in range(truth.size):
        for t in np.arange(-band_as, band_as + 0.5 * step_as, step_as):
            b = truth.copy()
            b[i] += t * AS_RAD
            out.append((b, 0, i, float(t), 0.0, 0.0))
    return out


def _grid_samples(truth: np.ndarray, band_as: float, n: int):
    out = []
    us = np.linspace(-band_as, band_as, int(n))
    for i in range(truth.size):
        for j in range(i + 1, truth.size):
            pair = 10 * i + j
            for u in us:
                for v in us:
                    b = truth.copy()
                    b[i] += u * AS_RAD
                    b[j] += v * AS_RAD
                    out.append((b, 1, pair, 0.0, float(u), float(v)))
    return out


def _random_samples(truth: np.ndarray, band_as: float, n: int,
                    rng: np.random.Generator):
    out = []
    for _ in range(int(n)):
        b = truth + rng.uniform(-band_as, band_as, truth.size) * AS_RAD
        out.append((b, 2, -1, 0.0, 0.0, 0.0))
    return out


def _head_samples(frames: Dict[str, Any], truth1: np.ndarray,
                  truth2: np.ndarray, heads: int, band_as: float,
                  step_as: float, grid_n: int, n_random: int,
                  rng: np.random.Generator):
    """Return (samples, truth_abs, b_ref_abs, b_filter_abs, err_c, err_d)."""
    if heads == 1:
        truth = truth1
        samples = (_axis_samples(truth, band_as, step_as)
                   + _grid_samples(truth, band_as, grid_n)
                   + _random_samples(truth, band_as, n_random, rng))
        b_ref = frames['b_ref'][0]
        b_filter = frames['bhat_mean']
        return samples, truth, b_ref, b_filter, None, None

    truth = np.r_[truth1, truth2]
    b_ref = frames['b_ref'].reshape(6)
    b_filter = np.r_[frames['bhat_mean'], -frames['bhat_mean']]
    c_true = 0.5 * (truth1 + truth2)
    d_true = 0.5 * (truth1 - truth2)
    samples = []
    for i in range(3):
        for t in np.arange(-band_as, band_as + 0.5 * step_as, step_as):
            c = c_true.copy(); c[i] += t * AS_RAD
            d = d_true
            samples.append((np.r_[c + d, c - d], 3, i, float(t), 0.0, 0.0))
        for t in np.arange(-band_as, band_as + 0.5 * step_as, step_as):
            c = c_true
            d = d_true.copy(); d[i] += t * AS_RAD
            samples.append((np.r_[c + d, c - d], 4, i, float(t), 0.0, 0.0))
    # one 2-D common/differential plane for each pair of axes
    us = np.linspace(-band_as, band_as, int(grid_n))
    for i in range(3):
        for j in range(3):
            if i >= j:
                continue
            for u in us:
                for v in us:
                    c = c_true.copy(); c[i] += u * AS_RAD
                    d = d_true.copy(); d[j] += v * AS_RAD
                    samples.append((np.r_[c + d, c - d], 5, 10 * i + j,
                                    0.0, float(u), float(v)))
    for _ in range(int(n_random)):
        c = c_true + rng.uniform(-band_as, band_as, 3) * AS_RAD
        d = d_true + rng.uniform(-band_as, band_as, 3) * AS_RAD
        samples.append((np.r_[c + d, c - d], 6, -1, 0.0, 0.0, 0.0))
    return samples, truth, b_ref, b_filter, c_true, d_true


# ---------------------------------------------------------------------------
# law summary and sweep fit
# ---------------------------------------------------------------------------
def _sweep_fit(t_as: np.ndarray, nis: np.ndarray) -> Dict[str, Any]:
    t = np.asarray(t_as, float)
    y = np.asarray(nis, float)
    a, b, c = np.polyfit(t, y, 2)
    if abs(a) < 1e-15:
        return dict(center_as=float('nan'), curvature=float('nan'),
                    sigma_as=float('nan'), nis_min_line=float('nan'),
                    nis_at_truth=float(c), max_residual=0.0)
    center = -b / (2.0 * a)
    nis_min = c - b * b / (4.0 * a)
    sigma = 1.0 / np.sqrt(abs(a))
    resid = np.max(np.abs(np.polyval([a, b, c], t) - y))
    return dict(center_as=float(center), curvature=float(a),
                sigma_as=float(sigma), nis_min_line=float(nis_min),
                nis_at_truth=float(c), max_residual=float(resid))


def run_seed(theta: np.ndarray, seed: int, args: argparse.Namespace,
             rng: np.random.Generator) -> Dict[str, Any]:
    bp = build_bp(theta, args)
    if args.bias_max_as is not None:
        bp.st_bias_max = float(args.bias_max_as) * AS_RAD
    res = sad_py.run_mission_batch(1, int(seed), bp)
    if int(np.asarray(res['failed'])[0]) or not int(np.asarray(res['reached_track'])[0]):
        return dict(error='mission failed')
    window = select_window(res, args.window_len, args.window_step,
                           args.max_rate, args.window_center_frac)
    frames = extract_frames(res, window)
    truth1 = np.asarray(res['est_st_bias_drawn'], float).reshape(3)
    truth2 = np.asarray(res['est_st_bias2_drawn'], float).reshape(3)
    if args.heads == 1:
        truth2 = np.full(3, np.nan)

    H, g, c0, dof = quadratic_terms(frames, args.heads)
    dim = H.shape[0]
    delta_ml = -np.linalg.solve(H, g)             # rad, relative to b_ref
    nis_min = float(c0 + g @ delta_ml)            # c0 - g' H^-1 g
    b_ref_abs = (frames['b_ref'][0] if args.heads == 1
                 else frames['b_ref'].reshape(6))
    b_filter_abs = (frames['bhat_mean'] if args.heads == 1
                    else np.r_[frames['bhat_mean'], -frames['bhat_mean']])
    samples, truth_abs, b_ref_abs, b_filter_abs, c_true, d_true = _head_samples(
        frames, truth1, truth2, args.heads, args.band_as, args.step_as,
        args.grid_n, args.n_random, rng)
    b_all = np.array([s[0] for s in samples], float)       # rad
    b_all_as = b_all * AS
    b_ref_as = b_ref_abs * AS
    nis_all, _ = nis_from_quadratic(b_all_as, H, g, c0, b_ref_as)
    err_all = (b_all - truth_abs[None, :]) * AS
    err_filter_all = (b_all - b_filter_abs[None, :]) * AS
    d_rad = b_all - b_ref_abs[None, :]
    x2 = np.einsum('ni,ij,nj->n', d_rad - delta_ml[None, :], H,
                   d_rad - delta_ml[None, :])
    # sanity: the quadratic reproduces the frame-based evaluator
    max_check = 0.0
    for idx in (0, len(samples) // 2, len(samples) - 1):
        d_as = (b_all[idx] - b_ref_abs) * AS
        if dim == 3:
            d_as = np.r_[d_as, np.zeros(3)]
        nis_ref, _, _ = _nis_parts(d_as, frames)
        max_check = max(max_check, abs(nis_ref * dof - nis_all[idx]))

    b_truth = truth_abs - b_ref_abs                     # rad
    nis_truth = float(c0 + 2 * b_truth @ g + b_truth @ H @ b_truth)
    b_f = b_filter_abs - b_ref_abs                      # rad
    nis_filter = float(c0 + 2 * b_f @ g + b_f @ H @ b_f)
    cov = np.linalg.pinv(H)
    sigma_as = np.sqrt(np.clip(np.diag(cov), 0, None)) * AS
    e_filter_as = (b_filter_abs - truth_abs) * AS

    # 1-D sweep fits
    e_abs_f = ((b_filter_abs - truth_abs) * AS).reshape(2, 3) \
        if args.heads == 2 else None
    e_c_f = 0.5 * (e_abs_f[0] + e_abs_f[1]) if e_abs_f is not None else None
    e_d_f = 0.5 * (e_abs_f[0] - e_abs_f[1]) if e_abs_f is not None else None
    sweeps = {}
    for kind_name, kind in (('axis', 0), ('common', 3), ('diff', 4)):
        for i in range(3):
            m = np.array([s[1] == kind and s[2] == i for s in samples])
            if not m.any():
                continue
            t = np.array([s[3] for s in samples], float)[m]
            y = nis_all[m]
            fit = _sweep_fit(t, y)
            if kind == 0:
                e_comp = float(e_filter_as[i])
            elif kind == 3:
                e_comp = float(e_c_f[i]) if e_c_f is not None else float('nan')
            else:
                e_comp = float(e_d_f[i]) if e_d_f is not None else float('nan')
            fit['filter_component_as'] = e_comp
            sweeps['%s_%d' % (kind_name, i)] = fit

    # common/differential split (two heads only)
    H_cd = None
    if args.heads == 2:
        T = np.block([[0.5 * np.eye(3), 0.5 * np.eye(3)],
                      [0.5 * np.eye(3), -0.5 * np.eye(3)]])
        H_cd = np.linalg.inv(T).T @ H @ np.linalg.inv(T)
        err_c = (0.5 * (b_all[:, :3] + b_all[:, 3:]) - c_true[None, :]) * AS
        err_d = (0.5 * (b_all[:, :3] - b_all[:, 3:]) - d_true[None, :]) * AS
        e_c_f = 0.5 * (b_filter_abs[:3] + b_filter_abs[3:] - truth_abs[:3] - truth_abs[3:]) * AS
        e_d_f = 0.5 * (b_filter_abs[:3] - b_filter_abs[3:] - truth_abs[:3] + truth_abs[3:]) * AS
    else:
        err_c = np.full((len(samples), 3), np.nan)
        err_d = np.full((len(samples), 3), np.nan)
        e_c_f = np.full(3, np.nan)
        e_d_f = np.full(3, np.nan)

    meta = dict(
        seed=int(seed),
        window=window,
        state_dim=int(dim),
        dof=int(dof),
        n_frames=int(frames['n']),
        truth_as=_as_list(truth_abs * AS),
        b_ref_as=_as_list(b_ref_abs * AS),
        b_filter_as=_as_list(b_filter_abs * AS),
        e_filter_as=_as_list(e_filter_as),
        H=_as_list(H),
        g=_as_list(g),
        c0=float(c0),
        delta_ml_as=_as_list(delta_ml * AS),
        nis_min=float(nis_min),
        nis_min_per_dof=float(nis_min / max(dof, 1)),
        nis_at_truth=float(nis_truth),
        nis_at_truth_per_dof=float(nis_truth / max(dof, 1)),
        nis_at_filter=float(nis_filter),
        nis_at_filter_per_dof=float(nis_filter / max(dof, 1)),
        delta_nis_truth=float(nis_truth - nis_min),
        delta_nis_truth_per_dof=float((nis_truth - nis_min) / max(dof, 1)),
        sigma_as=_as_list(sigma_as),
        sweeps=sweeps,
        max_quadratic_check=float(max_check),
        H_cd=None if H_cd is None else _as_list(H_cd),
        e_c_f_as=_as_list(e_c_f),
        e_d_f_as=_as_list(e_d_f),
    )
    return dict(meta=meta, b=b_all, nis=nis_all, err=err_all,
                err_filter=err_filter_all, err_c=err_c, err_d=err_d,
                x2=x2, kind=np.array([s[1] for s in samples], int),
                axis=np.array([s[2] for s in samples], int),
                t=np.array([s[3] for s in samples], float),
                u=np.array([s[4] for s in samples], float),
                v=np.array([s[5] for s in samples], float),
                seed=np.full(len(samples), int(seed), int))


# ---------------------------------------------------------------------------
# plots (single head path is the requested one)
# ---------------------------------------------------------------------------
def _savefig(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_axis_sweeps(seeds: List[Dict[str, Any]], path: str,
                     nis_expected: float = 1.0):
    cmap = plt.get_cmap('tab10')
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.6), sharey=True)
    for i, ax in enumerate(axs):
        for k, sd in enumerate(seeds):
            m = (sd['kind'] == 0) & (sd['axis'] == i)
            if not m.any():
                continue
            ax.plot(sd['err'][m, i], sd['nis'][m] / sd['meta']['dof'],
                    color=cmap(k % 10), lw=1.1, alpha=0.75,
                    label='%d' % sd['meta']['seed'])
            fit = sd['meta']['sweeps'].get('axis_%d' % i)
            if fit and np.isfinite(fit['center_as']):
                ax.scatter([fit['center_as']],
                           [fit['nis_min_line'] / sd['meta']['dof']],
                           color=cmap(k % 10), s=18, zorder=4)
            ax.axvline(0.0, color='k', ls='--', lw=0.9)
        ax.axhline(nis_expected, color='0.5', ls=':', lw=0.9)
        ax.set_xlabel('candidate error $b_i-b_i^{true}$ [arcsec]')
        ax.set_title('axis %d' % i)
        ax.grid(alpha=0.25)
    axs[0].set_ylabel('NIS / dof')
    axs[0].legend(title='seed', fontsize=7, ncol=2)
    return _savefig(fig, path)


def plot_2d(seed_data: Dict[str, Any], path: str, pair=(0, 1)):
    sd = seed_data
    m = (sd['kind'] == 1) & (sd['axis'] == 10 * pair[0] + pair[1])
    if not m.any():
        return None
    u = sd['u'][m]
    v = sd['v'][m]
    z = sd['nis'][m] / sd['meta']['dof']
    iu = np.unique(u)
    iv = np.unique(v)
    Z = z.reshape(len(iu), len(iv)).T
    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    cs = ax.contourf(iu, iv, Z, levels=24, cmap='viridis')
    ax.contour(iu, iv, Z, levels=10, colors='w', linewidths=0.4, alpha=0.7)
    fig.colorbar(cs, ax=ax, label='NIS / dof')
    e = sd['meta']['e_filter_as']
    ax.scatter([0.0], [0.0], marker='x', s=80, c='red', label='truth')
    ax.scatter([e[pair[0]]], [e[pair[1]]], marker='o', s=55,
               facecolors='none', edgecolors='red', linewidths=1.6,
               label='filter state')
    k = int(np.argmin(z))
    ax.scatter([u[k]], [v[k]], marker='*', s=140, c='orange',
               label='slice minimum')
    ax.set_xlabel('error axis %d [arcsec]' % pair[0])
    ax.set_ylabel('error axis %d [arcsec]' % pair[1])
    ax.set_title('seed %d: NIS/dof around the truth' % sd['meta']['seed'])
    ax.legend(loc='upper right', fontsize=8)
    return _savefig(fig, path)


def plot_common_diff(seeds: List[Dict[str, Any]], path: str,
                     nis_expected: float = 1.0):
    """Two-head variant: common and differential sweeps, 2 x 3 panels."""
    cmap = plt.get_cmap('tab10')
    fig, axs = plt.subplots(2, 3, figsize=(15, 8.6), sharey=True)
    rows = [(3, 'err_c', 'common', 'common mode'),
            (4, 'err_d', 'diff', 'differential half')]
    for row, (kind, ekey, skey, label) in enumerate(rows):
        for i in range(3):
            ax = axs[row, i]
            for k, sd in enumerate(seeds):
                m = (sd['kind'] == kind) & (sd['axis'] == i)
                if not m.any():
                    continue
                ax.plot(sd[ekey][m, i], sd['nis'][m] / sd['meta']['dof'],
                        color=cmap(k % 10), lw=1.1, alpha=0.75,
                        label='%d' % sd['meta']['seed'])
                fit = sd['meta']['sweeps'].get('%s_%d' % (skey, i))
                if fit and np.isfinite(fit['center_as']):
                    ax.scatter([fit['center_as']],
                               [fit['nis_min_line'] / sd['meta']['dof']],
                               color=cmap(k % 10), s=18, zorder=4)
                ax.axvline(0.0, color='k', ls='--', lw=0.9)
            ax.axhline(nis_expected, color='0.5', ls=':', lw=0.9)
            ax.set_title('%s, axis %d' % (label, i))
            ax.set_xlabel('candidate error [arcsec]')
            ax.grid(alpha=0.25)
    axs[0, 0].set_ylabel('NIS / dof')
    axs[1, 0].set_ylabel('NIS / dof')
    axs[0, 0].legend(title='seed', fontsize=7, ncol=2)
    return _savefig(fig, path)


def plot_2d_cd(seed_data: Dict[str, Any], path: str, pair=(0, 1)):
    """Two-head variant: NIS/dof in the (common_i, diff_j) error plane."""
    sd = seed_data
    m = (sd['kind'] == 5) & (sd['axis'] == 10 * pair[0] + pair[1])
    if not m.any():
        return None
    u = sd['u'][m]
    v = sd['v'][m]
    z = sd['nis'][m] / sd['meta']['dof']
    iu = np.unique(u)
    iv = np.unique(v)
    Z = z.reshape(len(iu), len(iv)).T
    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    cs = ax.contourf(iu, iv, Z, levels=24, cmap='viridis')
    ax.contour(iu, iv, Z, levels=10, colors='w', linewidths=0.4, alpha=0.7)
    fig.colorbar(cs, ax=ax, label='NIS / dof')
    e_c = sd['meta']['e_c_f_as']
    e_d = sd['meta']['e_d_f_as']
    ax.scatter([0.0], [0.0], marker='x', s=80, c='red', label='truth')
    ax.scatter([e_c[pair[0]]], [e_d[pair[1]]], marker='o', s=55,
               facecolors='none', edgecolors='red', linewidths=1.6,
               label='filter state')
    k = int(np.argmin(z))
    ax.scatter([u[k]], [v[k]], marker='*', s=140, c='orange',
               label='slice minimum')
    ax.set_xlabel('common error axis %d [arcsec]' % pair[0])
    ax.set_ylabel('differential error axis %d [arcsec]' % pair[1])
    ax.set_title('seed %d: NIS/dof around the truth' % sd['meta']['seed'])
    ax.legend(loc='upper right', fontsize=8)
    return _savefig(fig, path)


def plot_collapse(seeds: List[Dict[str, Any]], path: str):
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.8))
    cmap = plt.get_cmap('tab10')
    for k, sd in enumerate(seeds):
        m = sd['kind'] == 2
        axs[0].scatter(np.linalg.norm(sd['err'][m], axis=1),
                       sd['nis'][m] / sd['meta']['dof'], s=4, alpha=0.25,
                       color=cmap(k % 10), label='%d' % sd['meta']['seed'])
        axs[1].scatter(sd['x2'][m] / sd['meta']['dof'],
                       (sd['nis'][m] - sd['meta']['nis_min']) / sd['meta']['dof'],
                       s=4, alpha=0.25, color=cmap(k % 10))
    lim = [0, axs[1].get_xlim()[1]]
    axs[1].plot(lim, lim, 'k--', lw=1.0, label='$y=x$')
    axs[0].set_xlabel('|candidate - truth| [arcsec]')
    axs[0].set_ylabel('NIS / dof')
    axs[0].set_title('Euclidean truth error')
    axs[1].set_xlabel('$(b-b_{ml})^T H (b-b_{ml})$ / dof')
    axs[1].set_ylabel('(NIS - NIS$_{min}$) / dof')
    axs[1].set_title('Mahalanobis distance to the NIS minimum')
    axs[1].legend(fontsize=8)
    for ax in axs:
        ax.grid(alpha=0.25)
    return _savefig(fig, path)


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def _parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--runs', type=int, default=6)
    p.add_argument('--seed', type=int, default=700001)
    p.add_argument('--bank', default=os.path.join(
        os.path.dirname(os.path.abspath(__file__)), '..', 'results_opt',
        'bank_result_bank4_twohead_v2.json'))
    p.add_argument('--tracker-model', type=int, default=2)
    p.add_argument('--heads', type=int, default=1, choices=(1, 2),
                   help='1 = 9-state single head (default), 2 = 12-state')
    p.add_argument('--track-dt', type=float, default=None,
                   help='track step [s]; default: production (1.0 for 1 head, '
                        '0.2 for 2 heads from the bank)')
    p.add_argument('--bias-max-as', type=float, default=None)
    p.add_argument('--window-len', type=float, default=120.0)
    p.add_argument('--window-step', type=float, default=10.0)
    p.add_argument('--window-center-frac', type=float, default=0.5)
    p.add_argument('--max-rate', type=float, default=0.5)
    p.add_argument('--band-as', type=float, default=30.0,
                   help='candidate half-width around the truth [arcsec]')
    p.add_argument('--step-as', type=float, default=2.0)
    p.add_argument('--grid-n', type=int, default=25)
    p.add_argument('--n-random', type=int, default=1000)
    p.add_argument('--out-prefix', default=os.path.join(
        os.path.dirname(os.path.abspath(__file__)), '..', 'results_diagnostics',
        'bias_nis_law_1h_dt1'))
    p.add_argument('--no-plots', action='store_true')
    p.add_argument('--force', action='store_true')
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = _parse(argv)
    t0 = time.perf_counter()
    theta, _ = load_theta(args.bank)
    rng = np.random.default_rng(args.seed + 991)
    seeds = []
    for i in range(args.runs):
        seed = int(args.seed + i)
        sd = run_seed(theta, seed, args, rng)
        if 'error' in sd:
            print('seed %d: %s' % (seed, sd['error']))
            continue
        seeds.append(sd)
        m = sd['meta']
        print('seed %d  window %.1f..%.1f  H-dim %d  sigma %s\"  '
              'NISmin/dof %.3f  NIS@truth/dof %.3f  e_filter %s\"' % (
                  seed, m['window']['t0_s'], m['window']['t1_s'],
                  m['state_dim'],
                  np.round(m['sigma_as'], 2),
                  m['nis_min_per_dof'], m['nis_at_truth_per_dof'],
                  np.round(m['e_filter_as'], 2)))

    if not seeds:
        raise SystemExit('no seed completed')

    # aggregate
    dim = seeds[0]['meta']['state_dim']
    agg = dict(n=len(seeds), state_dim=dim,
               sigma_as_mean=np.mean([s['meta']['sigma_as'] for s in seeds], axis=0).tolist(),
               e_filter_norm_as_mean=float(np.mean([np.linalg.norm(s['meta']['e_filter_as']) for s in seeds])),
               truth_norm_as_mean=float(np.mean([np.linalg.norm(s['meta']['truth_as']) for s in seeds])),
               nis_min_per_dof_mean=float(np.mean([s['meta']['nis_min_per_dof'] for s in seeds])),
               nis_at_truth_per_dof_mean=float(np.mean([s['meta']['nis_at_truth_per_dof'] for s in seeds])),
               delta_nis_truth_per_dof_mean=float(np.mean([s['meta']['delta_nis_truth_per_dof'] for s in seeds])),
               nis_at_filter_per_dof_mean=float(np.mean([s['meta']['nis_at_filter_per_dof'] for s in seeds])),
               max_quadratic_check=float(max(s['meta']['max_quadratic_check'] for s in seeds)))
    out = dict(config=vars(args), aggregate=agg,
               seeds={str(s['meta']['seed']): s['meta'] for s in seeds})

    prefix = os.path.abspath(args.out_prefix)
    os.makedirs(os.path.dirname(prefix), exist_ok=True)
    with open(prefix + '.json', 'w') as fh:
        json.dump(out, fh, indent=1)
        fh.write('\n')

    # flat data for plotting
    keys = ['b', 'nis', 'err', 'err_filter', 'err_c', 'err_d', 'x2',
            'kind', 'axis', 't', 'u', 'v', 'seed']
    data = {k: np.concatenate([s[k] for s in seeds], axis=0) for k in keys}
    data['b'] = data['b'] * AS          # store candidate biases in arcsec
    data['dim'] = np.array([dim], int)
    np.savez_compressed(prefix + '.npz', **data)

    print('\nwrote %s.json / .npz' % prefix)
    print('law: NIS(t) = NIS_min + (b-b_ml)^T H (b-b_ml)')
    print('  sigma [arcsec]:', np.round(agg['sigma_as_mean'], 2))
    print('  e_filter norm [arcsec]: %.2f   truth norm %.2f' % (
        agg['e_filter_norm_as_mean'], agg['truth_norm_as_mean']))
    print('  NIS/dof min %.3f  at truth %.3f  delta %.4f' % (
        agg['nis_min_per_dof_mean'], agg['nis_at_truth_per_dof_mean'],
        agg['delta_nis_truth_per_dof_mean']))

    if not args.no_plots:
        figures = []
        if args.heads == 1:
            figures.append(('fig1_axis_sweeps', plot_axis_sweeps(
                seeds, prefix + '_fig1_axis_sweeps.png')))
            sd = max(seeds, key=lambda s: np.linalg.norm(s['meta']['e_filter_as']))
            figures.append(('fig2_2d', plot_2d(
                sd, prefix + '_fig2_2d.png')))
        else:
            figures.append(('fig1_common_diff', plot_common_diff(
                seeds, prefix + '_fig1_common_diff.png')))
            sd = max(seeds, key=lambda s: np.linalg.norm(s['meta']['e_c_f_as']))
            figures.append(('fig2_2d_cd', plot_2d_cd(
                sd, prefix + '_fig2_2d_cd.png')))
        figures.append(('fig3_collapse', plot_collapse(
            seeds, prefix + '_fig3_collapse.png')))
        for _, f in figures:
            if f:
                print('wrote %s' % f)
    print('elapsed %.1f s' % (time.perf_counter() - t0))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())