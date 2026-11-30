"""Gyro-assisted star-tracker bias calibration inside a nadir-hold section.

The idea
--------
A constant body-frame tracker bias ``b`` and an attitude error look identical
at one attitude.  Under a slew they do not: in the body frame the tracker's
relative rotation is

    A_meas = q_meas(k)^-1 q_meas(k+1) = exp(b) B exp(-b),

while the gyro integrates the body-frame relative rotation ``B``.  A bias
component parallel to the slew axis is invisible (it commutes with B); two
non-parallel axes make all three components observable.  This is the
AX = XB / hand-eye structure with X = exp(b).

The maneuver
------------
The nominal nadir attitude at ``t0`` is held, then the spacecraft performs a
closed sequence of 90 deg body-axis slews

    +x, -y, +z, -z, +y, -x,

with a still hold after every slew (default 30 s) and a smooth 60 s slew.
It starts and ends at nadir, fits in a nadir-hold section between ground
passes, and keeps the head-1 star tracker clear of the Earth and Sun at every
hold.  Repeat the six-slew block (``--cycles``) and average to beat the gyro
ARW.

What is tested
--------------
* The additive body-frame bias is estimated by linearised least squares from
  the body-frame relative rotations.  Monte Carlo over the star-tracker frame
  noise and gyro ARW gives the error versus slew angle / cycles / gyro noise.
* The *inertial-frame* relative rotation is also formed: the additive bias
  cancels there exactly, which is the gauge seen from the NIS window.
* The visibility margins, maneuver duration and pointing excursion are
  reported so the block can be scheduled inside the current nadir sections.

No production default is changed; this is a design/feasibility diagnostic.

Examples
--------
    python -m SAD_Project.diagnostics.gyro_bias_calibration --cycles 1
    python -m SAD_Project.diagnostics.gyro_bias_calibration --cycles 4 --angle 90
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
    AS, AS_RAD, _as_list, build_bp, load_theta)


# ---------------------------------------------------------------------------
# quaternion helpers (the code's Hamiltonian, scalar-last convention)
# ---------------------------------------------------------------------------
def qmul(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    x1, y1, z1, w1 = a; x2, y2, z2, w2 = b
    return np.array([
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
    ])


def qconj(q):
    q = np.asarray(q, float)
    return np.array([-q[0], -q[1], -q[2], q[3]])


def qnorm(q):
    q = np.asarray(q, float)
    return q / np.linalg.norm(q)


def qrv(r):
    r = np.asarray(r, float)
    a = np.linalg.norm(r)
    if a < 1e-18:
        return np.array([0.0, 0.0, 0.0, 1.0])
    return np.r_[r * (np.sin(0.5 * a) / a), np.cos(0.5 * a)]


def rv(q):
    q = qnorm(q)
    v = q[:3].copy(); w = q[3]
    if w < 0.0:
        v = -v; w = -w
    n = np.linalg.norm(v)
    if n < 1e-18:
        return np.zeros(3)
    return v * (2.0 * np.arctan2(n, w) / n)


def dcm(q):
    return np.array(sad_py.quat_to_dcm(np.asarray(q, float)))


def q_average(qs: List[np.ndarray]) -> np.ndarray:
    """Sign-aligned quaternion mean, then normalise."""
    ref = np.asarray(qs[0], float)
    acc = np.zeros(4)
    for q in qs:
        q = np.asarray(q, float)
        if np.dot(q, ref) < 0.0:
            q = -q
        acc += q
    return qnorm(acc)


# ---------------------------------------------------------------------------
# maneuver schedule and nominal geometry
# ---------------------------------------------------------------------------
# closed sequence: +x, -y, +z, -z, +y, -x (all axes, both signs)
SEQ = [(0, +1), (1, -1), (2, +1), (2, -1), (1, +1), (0, -1)]
AXES = [np.array([1.0, 0.0, 0.0]),
        np.array([0.0, 1.0, 0.0]),
        np.array([0.0, 0.0, 1.0])]

# Gyro profiles used by the calibration study.  Random walk is in
# arcsec/sqrt(s); constant bias in arcsec/s (1 deg/h = 1 arcsec/s).
GYRO_PROFILES = {
    'safran': dict(arw_as_sqrt_s=9.0, bias_as_s=0.3,
                   label='Safran STIM277H (0.15 deg/sqrt(h), 0.3 deg/h)'),
    'dmu41': dict(arw_as_sqrt_s=1.2, bias_as_s=7.0,
                  label='DMU41-02 typical (0.02 deg/sqrt(h), 7 deg/h)'),
    'dmu41_max': dict(arw_as_sqrt_s=2.4, bias_as_s=20.0,
                      label='DMU41-02 max (0.04 deg/sqrt(h), 20 deg/h)'),
}


def load_nominal(t0: float, seed: int = 700001):
    """Run the nominal two-head mission and return the geometry at t0."""
    theta, _ = load_theta(os.path.join(
        os.path.dirname(os.path.abspath(__file__)), '..', 'results_opt',
        'bank_result_bank4_twohead_v2.json'))
    args = argparse.Namespace(heads=2, tracker_model=2, track_dt=None)
    bp = build_bp(theta, args)
    bp.record_history = True
    bp.record_filter_diag = False
    bp.history_run = 0
    res = sad_py.run_mission_batch(1, int(seed), bp)
    t = np.asarray(res['hist_t'], float)
    q = np.asarray(res['hist_q'], float).reshape(-1, 4)
    r = np.asarray(res['hist_r'], float).reshape(-1, 3)
    i = int(np.argmin(np.abs(t - float(t0))))
    q0 = q[i]
    r0 = r[i]
    earth = -r0 / np.linalg.norm(r0)
    r_earth = 6378.137e3
    limb = np.degrees(np.arcsin(r_earth / np.linalg.norm(r0)))
    # Sun ephemeris: same default params as the batch
    sun_state = sad_py.SunState()
    sad_py.sun_init(sun_state, sad_py.SunParams())
    sun_out = sad_py.SunOutput()
    sun_in = sad_py.SunInput()
    sun_in.t = t[i]
    sad_py.sun_step(sun_in, sun_state, sun_out, 0.0)
    sun0 = np.array(sun_out.sun_n)
    return dict(t=t, r=r, q0=q0, t0=float(t[i]), r0=r0,
                earth=earth, sun0=sun0, limb_deg=float(limb),
                q_all=q, r_all=r,
                point_vis=np.asarray(res['hist_point_vis'], float))


def make_holds(q0: np.ndarray, cycles: int, angle_deg: float,
               seq: List[Tuple[int, int]] = None):
    """Return (hold quaternions, per-slew (axis, sign))."""
    if seq is None:
        seq = SEQ
    qs = [q0.copy()]
    slews = []
    for _ in range(int(cycles)):
        for ax, sg in seq:
            q = qmul(qs[-1], qrv(sg * np.deg2rad(angle_deg) * AXES[ax]))
            qs.append(qnorm(q))
            slews.append((ax, sg))
    return qs, slews


def all_sequences() -> List[List[Tuple[int, int]]]:
    """All closed 3-axis sequences: 6 axis orders x 8 sign patterns."""
    import itertools
    out = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product([-1, 1], repeat=3):
            out.append([(perm[0], signs[0]), (perm[1], signs[1]),
                        (perm[2], signs[2]), (perm[2], -signs[2]),
                        (perm[1], -signs[1]), (perm[0], -signs[0])])
    return out


def schedule_times(t0: float, cycles: int, hold_s: float, slew_s: float):
    """Hold times and total duration; holds are 1 + 6*cycles."""
    n_holds = 1 + 6 * int(cycles)
    t_holds = np.arange(n_holds) * (slew_s + hold_s) + t0
    total = 6 * int(cycles) * slew_s + n_holds * hold_s
    return t_holds, total


def mount_boresight(cant_deg: float, azim_deg: float) -> np.ndarray:
    c = np.deg2rad(cant_deg); a = np.deg2rad(azim_deg)
    return np.array([np.sin(c) * np.cos(a), np.sin(c) * np.sin(a), np.cos(c)])


def q_at(geo: Dict[str, Any], t: float) -> np.ndarray:
    i = int(np.argmin(np.abs(geo['t'] - float(t))))
    return qnorm(geo['q_all'][i])


def find_schedule(geo: Dict[str, Any], n_blocks: int, angle_deg: float,
                  hold_s: float, slew_s: float, z_s: np.ndarray,
                  min_gap: float = 600.0, t_start: float = 600.0,
                  t_end: float = 10500.0, scan_s: float = 60.0):
    """Find valid one-cycle blocks and pick n_blocks separated starts.

    Every start is checked for no ground-target visibility over the block and
    for head-1 Earth/Sun clearance > 30 deg at all holds.  All 48 closed
    three-axis sequences are tried per start; the one with the largest minimum
    margin is kept, so the block can adapt to the local Sun/Earth geometry
    without losing the three-axis observability.
    """
    seqs = all_sequences()
    valid = []
    for t0 in np.arange(t_start, t_end + 0.5 * scan_s, scan_s):
        th, total = schedule_times(t0, 1, hold_s, slew_s)
        if th[-1] + hold_s > geo['t'][-1]:
            continue
        m = (geo['t'] >= t0) & (geo['t'] <= t0 + total)
        if geo['point_vis'][m].max() > 0.0:
            continue
        q0 = q_at(geo, t0)
        best = None
        for seq in seqs:
            qh, sl = make_holds(q0, 1, angle_deg, seq)
            vis = visibility_table(geo, qh, th, z_s)
            me = min(v['earth_clear_deg'] for v in vis)
            ms = min(v['sun_angle_deg'] for v in vis)
            if me > 30.0 and ms > 30.0:
                score = min(me, ms)
                if best is None or score > best['score']:
                    best = dict(start_s=float(t0), total_s=float(total),
                                min_earth_clear_deg=float(me),
                                min_sun_angle_deg=float(ms),
                                score=float(score), seq=seq,
                                q_holds=qh, slews=sl.copy(), t_holds=th,
                                visibility=vis)
        if best is not None:
            valid.append(best)
    selected = []
    for v in valid:
        if all(abs(v['start_s'] - s['start_s']) >= min_gap for s in selected):
            selected.append(v)
        if len(selected) >= int(n_blocks):
            break
    return selected, len(valid)


def visibility_table(geo: Dict[str, Any], q_holds: List[np.ndarray],
                     t_holds: np.ndarray, z_s: np.ndarray):
    """Earth-limb clearance and Sun angle at each hold (head 1)."""
    rows = []
    t_all = geo['t']; r_all = geo['r']
    sun_state = sad_py.SunState()
    sad_py.sun_init(sun_state, sad_py.SunParams())
    sun_out = sad_py.SunOutput(); sun_in = sad_py.SunInput()
    for q, th in zip(q_holds, t_holds):
        r = np.array([np.interp(th, t_all, r_all[:, k]) for k in range(3)])
        earth = -r / np.linalg.norm(r)
        limb = np.degrees(np.arcsin(6378.137e3 / np.linalg.norm(r)))
        sun_in.t = float(th)
        sad_py.sun_step(sun_in, sun_state, sun_out, 0.0)
        sun = np.array(sun_out.sun_n)
        b = dcm(q).T @ z_s
        earth_clear = np.degrees(np.arccos(np.clip(b @ earth, -1, 1))) - limb
        sun_ang = np.degrees(np.arccos(np.clip(b @ sun, -1, 1)))
        rows.append(dict(t_s=float(th), earth_clear_deg=float(earth_clear),
                         sun_angle_deg=float(sun_ang),
                         earth_ok=bool(earth_clear > 30.0),
                         sun_ok=bool(sun_ang > 30.0)))
    return rows


# ---------------------------------------------------------------------------
# synthetic sensors and estimator
# ---------------------------------------------------------------------------
def gyro_relative(axis: np.ndarray, sign: int, angle_deg: float,
                  slew_s: float, arw_as_sqrt_s: float,
                  gyro_bias_as_s: np.ndarray, rng: np.random.Generator,
                  dt: float = 0.01):
    """Integrate the measured body rate over one slew."""
    angle = np.deg2rad(angle_deg)
    n = int(round(slew_s / dt))
    q = np.array([0.0, 0.0, 0.0, 1.0])
    sigma = arw_as_sqrt_s / np.sqrt(dt) if arw_as_sqrt_s > 0 else 0.0
    bias = np.asarray(gyro_bias_as_s, float) * AS_RAD
    for k in range(n):
        u = (k + 0.5) / n
        rate = angle * 6.0 * u * (1.0 - u) / slew_s
        w = axis * (sign * rate) + bias
        if sigma > 0:
            w = w + rng.normal(0.0, sigma, 3) * AS_RAD
        q = qmul(q, qrv(w * dt))
    return qnorm(q)


def frame_sensitivity(q_holds: List[np.ndarray], b_true_as: np.ndarray):
    """How much a true additive bias moves the body- vs inertial-frame relative
    rotations.  The body-frame comparison sees it; the inertial-frame one does
    not (the gauge seen from the NIS window)."""
    b = np.asarray(b_true_as, float) * AS_RAD
    qm = [qmul(q, qrv(-b)) for q in q_holds]
    body = [qmul(qconj(qm[k]), qm[k + 1]) for k in range(len(qm) - 1)]
    body0 = [qmul(qconj(q_holds[k]), q_holds[k + 1])
             for k in range(len(q_holds) - 1)]
    inert = [qmul(qm[k + 1], qconj(qm[k])) for k in range(len(qm) - 1)]
    inert0 = [qmul(q_holds[k + 1], qconj(q_holds[k]))
              for k in range(len(q_holds) - 1)]
    db = max(np.linalg.norm(rv(qmul(qconj(a), bq))) for a, bq in zip(body, body0))
    di = max(np.linalg.norm(rv(qmul(qconj(a), bq))) for a, bq in zip(inert, inert0))
    return dict(body_frame_shift_as=float(db * AS),
                inertial_frame_shift_as=float(di * AS))


def _block_jd(q_holds: List[np.ndarray], slews: List[Tuple[int, int]],
              angle_deg: float, slew_s: float, b_true_as: np.ndarray,
              st_sigma_as: float, n_frames: int, arw_as_sqrt_s: float,
              gyro_bias_as_s: np.ndarray, rng: np.random.Generator):
    """One block's stacked linear system J b = d (body-frame comparison)."""
    q_meas = []
    for q in q_holds:
        frames = []
        for _ in range(int(n_frames)):
            noise = rng.normal(0.0, st_sigma_as, 3) * AS_RAD
            qm = qmul(q, qrv(-b_true_as * AS_RAD))
            frames.append(qmul(qm, qrv(noise)))
        q_meas.append(q_average(frames))
    B_meas = [gyro_relative(AXES[ax], sg, angle_deg, slew_s,
                            arw_as_sqrt_s, gyro_bias_as_s, rng)
              for (ax, sg) in slews]
    A_meas = [qmul(qconj(q_meas[k]), q_meas[k + 1])
              for k in range(len(q_meas) - 1)]
    J_blocks = []; d_blocks = []
    eps = 1e-7
    for A, B in zip(A_meas, B_meas):
        rA = rv(A); rB = rv(B)
        cols = []
        for j in range(3):
            e = np.zeros(3); e[j] = eps
            qb = qrv(e)
            Am = qmul(qmul(qb, B), qconj(qb))
            cols.append((rv(Am) - rB) / eps)
        J_blocks.append(np.column_stack(cols))
        d_blocks.append(rA - rB)
    return np.vstack(J_blocks), np.concatenate(d_blocks)


def simulate_blocks(schedule: List[Dict[str, Any]], angle_deg: float,
                    hold_s: float, slew_s: float, b_true_as: np.ndarray,
                    st_sigma_as: float, n_frames: int, arw_as_sqrt_s: float,
                    gyro_bias_as_s: np.ndarray, rng: np.random.Generator,
                    prefixes: List[int]):
    """Stack the relative-rotation systems of several one-cycle blocks."""
    Js = []; ds = []
    for block in schedule:
        J, d = _block_jd(block['q_holds'], block['slews'], angle_deg,
                         slew_s, b_true_as, st_sigma_as, n_frames,
                         arw_as_sqrt_s, gyro_bias_as_s, rng)
        Js.append(J); ds.append(d)
    out = dict(n_blocks=len(schedule), estimates={}, ranks={}, svs={})
    for n in prefixes:
        if n < 1 or n > len(schedule):
            continue
        J = np.vstack(Js[:n]); d = np.concatenate(ds[:n])
        b_hat, _, rank, sv = np.linalg.lstsq(J, d, rcond=None)
        out['estimates'][n] = b_hat * AS
        out['ranks'][n] = int(rank)
        out['svs'][n] = sv
    out['b_true_as'] = np.asarray(b_true_as, float)
    out['frame_check'] = frame_sensitivity(schedule[0]['q_holds'],
                                           b_true_as)
    return out


def simulate_once(q_holds: List[np.ndarray], slews: List[Tuple[int, int]],
                  angle_deg: float, hold_s: float, slew_s: float,
                  b_true_as: np.ndarray, st_sigma_as: float,
                  n_frames: int, arw_as_sqrt_s: float,
                  gyro_bias_as_s: np.ndarray, rng: np.random.Generator):
    """One sensor realisation; returns the body-frame bias estimate."""
    # star tracker: average n_frames at the end of each hold
    q_meas = []
    for q in q_holds:
        frames = []
        for _ in range(int(n_frames)):
            noise = rng.normal(0.0, st_sigma_as, 3) * AS_RAD
            qm = qmul(q, qrv(-b_true_as * AS_RAD))
            frames.append(qmul(qm, qrv(noise)))
        q_meas.append(q_average(frames))

    # gyro body-frame relative rotation for each slew
    B_meas = []
    for (ax, sg) in slews:
        B_meas.append(gyro_relative(AXES[ax], sg, angle_deg, slew_s,
                                    arw_as_sqrt_s, gyro_bias_as_s, rng))

    # body-frame tracker relative rotation: A = q_meas(k)^-1 q_meas(k+1)
    A_meas = [qmul(qconj(q_meas[k]), q_meas[k + 1])
              for k in range(len(q_meas) - 1)]

    # linearised least squares at b=0: rA = rB + J b
    J_blocks = []
    d_blocks = []
    eps = 1e-7
    for A, B in zip(A_meas, B_meas):
        rA = rv(A); rB = rv(B)
        cols = []
        for j in range(3):
            e = np.zeros(3); e[j] = eps
            qb = qrv(e)
            Am = qmul(qmul(qb, B), qconj(qb))
            cols.append((rv(Am) - rB) / eps)
        J_blocks.append(np.column_stack(cols))
        d_blocks.append(rA - rB)
    J = np.vstack(J_blocks)
    d = np.concatenate(d_blocks)
    b_hat, _, rank, sv = np.linalg.lstsq(J, d, rcond=None)

    # inertial-frame relative rotation for the null control: additive bias
    # cancels; report the difference from the body-frame result.
    A_inertial = [qmul(q_meas[k + 1], qconj(q_meas[k]))
                  for k in range(len(q_meas) - 1)]
    # J for the inertial frame under the same additive-bias model is zero.
    return dict(b_hat_as=_as_list(b_hat * AS), rank=int(rank),
                sv=_as_list(sv), n_pairs=len(A_meas),
                nis_like_residual=float(np.sqrt(np.mean(d * d)) * AS))


# ---------------------------------------------------------------------------
# plots
# ---------------------------------------------------------------------------
def plot_timeline(t_holds, q_holds, vis, total, path):
    fig, axs = plt.subplots(2, 1, figsize=(11, 6.2), sharex=False)
    t = np.array([v['t_s'] for v in vis])
    axs[0].plot(t, [v['earth_clear_deg'] for v in vis], 'o-',
                label='Earth-limb clearance')
    axs[0].plot(t, [v['sun_angle_deg'] for v in vis], 's-',
                label='Sun angle')
    axs[0].axhline(30.0, color='k', ls='--', lw=0.9, label='30 deg keep-out')
    axs[0].set_ylabel('deg')
    axs[0].set_title('holds: star-tracker visibility (head 1)')
    axs[0].legend(fontsize=8)
    axs[0].grid(alpha=0.25)
    # attitude excursion from nadir, as the angle of q_hold q0^-1
    q0 = q_holds[0]
    ang = [np.degrees(np.linalg.norm(rv(qmul(qconj(q0), q)))) for q in q_holds]
    axs[1].step(np.array(t) - t[0], ang, where='mid', color='tab:red')
    axs[1].set_xlabel('time from maneuver start [s]')
    axs[1].set_ylabel('attitude off nadir [deg]')
    axs[1].set_title('calibration slews (holds marked by the step)')
    axs[1].grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_error_vs_angle(results: Dict[str, Any], path):
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    for arw, rows in results.items():
        for cycles, rr in rows.items():
            angles = [r['angle_deg'] for r in rr]
            med = [r['err_norm_as_median'] for r in rr]
            ax.plot(angles, med, 'o-', label='ARW %s, %d cycle(s)' %
                    (arw, cycles))
    ax.set_xlabel('slew angle [deg]')
    ax.set_ylabel('bias error norm, median [arcsec]')
    ax.set_yscale('log')
    ax.set_title('body-frame bias from the nadir calibration maneuver')
    ax.grid(alpha=0.25, which='both')
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_error_vs_blocks(mc_by_blocks: Dict[int, Dict[str, Any]], path):
    xs = sorted(mc_by_blocks)
    med = [mc_by_blocks[n]['err_norm_as_median'] for n in xs]
    rms = [mc_by_blocks[n]['err_norm_as_rms'] for n in xs]
    fig, ax = plt.subplots(figsize=(7.0, 4.5))
    ax.plot(xs, med, 'o-', label='median')
    ax.plot(xs, rms, 's--', alpha=0.6, label='RMS')
    ax.set_xlabel('number of stacked one-cycle blocks')
    ax.set_ylabel('bias error norm [arcsec]')
    ax.set_yscale('log')
    ax.set_title('real multi-block calibration (no extrapolation)')
    ax.grid(alpha=0.25, which='both')
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_scatter(result: Dict[str, Any], path, angle=90.0):
    est = np.array(result['b_hat_as'])
    tru = np.array(result['b_true_as'])
    fig, axs = plt.subplots(1, 3, figsize=(13, 4.0))
    for i, ax in enumerate(axs):
        ax.scatter(tru[:, i], est[:, i], s=6, alpha=0.35)
        lo = min(tru[:, i].min(), est[:, i].min()) - 1
        hi = max(tru[:, i].max(), est[:, i].max()) + 1
        ax.plot([lo, hi], [lo, hi], 'k--', lw=0.9)
        ax.set_xlabel('true bias axis %d [arcsec]' % i)
        ax.set_ylabel('estimated [arcsec]')
        ax.set_title('axis %d' % i)
        ax.grid(alpha=0.25)
    fig.suptitle('90 deg, %d cycle(s)' % result['cycles'])
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def _parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--t0', type=float, default=2802.74,
                   help='maneuver start [s]; default mid-pass nadir hold')
    p.add_argument('--schedule-starts', default='2802.74,3402.74,4002.74,5802.74',
                   help='comma-separated valid one-cycle block starts for '
                        '--schedule-only')
    p.add_argument('--schedule-only', action='store_true',
                   help='write the visibility/schedule table only (no MC)')
    p.add_argument('--cycles', type=int, default=1,
                   help='continuous six-slew blocks to run (1/2/4)')
    p.add_argument('--blocks', type=int, default=0,
                   help='if >0, find this many valid separated one-cycle '
                        'blocks and simulate them (the real multi-block run)')
    p.add_argument('--angle', type=float, default=90.0,
                   help='slew angle [deg]')
    p.add_argument('--hold-s', type=float, default=30.0)
    p.add_argument('--slew-s', type=float, default=60.0)
    p.add_argument('--mc', type=int, default=100,
                   help='Monte Carlo sensor realisations')
    p.add_argument('--st-sigma-as', type=float, default=10.0,
                   help='star-tracker per-frame per-axis sigma [arcsec]')
    p.add_argument('--st-frames', type=int, default=10,
                   help='frames averaged per hold')
    p.add_argument('--arw-as-sqrt-s', type=float, default=9.0,
                   help='gyro ARW [arcsec/sqrt(s)] (Safran ~9)')
    p.add_argument('--gyro-bias-as-s', type=float, default=0.0,
                   help='constant gyro bias [arcsec/s]')
    p.add_argument('--gyro', choices=sorted(GYRO_PROFILES), default=None,
                   help='use a named gyro profile (overrides the ARW/bias '
                        'options above): safran, dmu41, dmu41_max')
    p.add_argument('--bias-max-as', type=float, default=10.0,
                   help='uniform truth envelope per axis [arcsec]')
    p.add_argument('--seed', type=int, default=1234)
    p.add_argument('--out-prefix', default=os.path.join(
        os.path.dirname(os.path.abspath(__file__)), '..', 'results_diagnostics',
        'gyro_bias_calibration'))
    p.add_argument('--no-plots', action='store_true')
    args = p.parse_args(argv)
    if args.gyro:
        g = GYRO_PROFILES[args.gyro]
        args.arw_as_sqrt_s = float(g['arw_as_sqrt_s'])
        args.gyro_bias_as_s = float(g['bias_as_s'])
        args.gyro_label = g['label']
    else:
        args.gyro_label = 'custom (ARW %.3f as/sqrt(s), bias %.3f as/s)' % (
            args.arw_as_sqrt_s, args.gyro_bias_as_s)
    return args


def main(argv=None) -> int:
    args = _parse(argv)
    t_start = time.perf_counter()
    geo = load_nominal(args.t0)
    z_s = mount_boresight(53.5, 145.0)       # head 1, bank design point
    rng = np.random.default_rng(args.seed)

    if args.schedule_only:
        if args.blocks > 0:
            schedule, nvalid = find_schedule(
                geo, args.blocks, args.angle, args.hold_s, args.slew_s, z_s)
            blocks = []
            for b in schedule:
                blocks.append(dict(
                    start_s=float(b['start_s']), total_s=float(b['total_s']),
                    n_holds=len(b['q_holds']),
                    min_earth_clear_deg=float(b['min_earth_clear_deg']),
                    min_sun_angle_deg=float(b['min_sun_angle_deg']),
                    visibility_ok=bool(all(v['earth_ok'] and v['sun_ok']
                                          for v in b['visibility'])),
                    seq=[[int(a), int(s)] for a, s in b['seq']],
                    visibility=b['visibility']))
            out = dict(config=vars(args), head=1,
                       mount=dict(cant_deg=53.5, azim_deg=145.0),
                       n_valid_candidates=int(nvalid), blocks=blocks)
        else:
            starts = [float(s) for s in args.schedule_starts.split(',') if s.strip()]
            blocks = []
            for st in starts:
                q0 = q_at(geo, st)
                qh, sl = make_holds(q0, 1, args.angle)
                th, total = schedule_times(st, 1, args.hold_s, args.slew_s)
                vis = visibility_table(geo, qh, th, z_s)
                blocks.append(dict(start_s=float(st), total_s=float(total),
                                   n_holds=len(qh),
                                   min_earth_clear_deg=float(min(v['earth_clear_deg'] for v in vis)),
                                   min_sun_angle_deg=float(min(v['sun_angle_deg'] for v in vis)),
                                   visibility_ok=bool(all(v['earth_ok'] and v['sun_ok'] for v in vis)),
                                   seq=[[int(a), int(s)] for a, s in sl],
                                   visibility=vis))
            out = dict(config=vars(args), head=1,
                       mount=dict(cant_deg=53.5, azim_deg=145.0),
                       blocks=blocks)
        prefix = os.path.abspath(args.out_prefix)
        os.makedirs(os.path.dirname(prefix), exist_ok=True)
        with open(prefix + '.json', 'w') as fh:
            json.dump(out, fh, indent=1)
            fh.write('\n')
        for b in blocks:
            print('start %.1f s: %s, min Earth %.1f deg, min Sun %.1f deg'
                  % (b['start_s'],
                     'OK' if b['visibility_ok'] else 'FAIL',
                     b['min_earth_clear_deg'], b['min_sun_angle_deg']))
        print('wrote %s.json' % prefix)
        return 0

    if args.blocks > 0:
        schedule, nvalid = find_schedule(
            geo, args.blocks, args.angle, args.hold_s, args.slew_s, z_s)
        if len(schedule) < args.blocks:
            print('only %d valid blocks found (requested %d)'
                  % (len(schedule), args.blocks))
        n_blocks = len(schedule)
        if n_blocks < 1:
            raise SystemExit('no valid calibration block found')
        prefixes = sorted(set(p for p in (1, 2, 4, 7, n_blocks)
                              if p <= n_blocks))
        print('found %d valid block starts (%d candidates); using %d blocks'
              % (n_blocks, nvalid, n_blocks))
        for b in schedule:
            print('  start %7.1f s  min Earth %5.1f deg  min Sun %5.1f deg'
                  % (b['start_s'], b['min_earth_clear_deg'],
                     b['min_sun_angle_deg']))
        errs_by = {n: [] for n in prefixes}
        est_by = {n: [] for n in prefixes}
        true_all = []
        last_full = None
        for mc in range(args.mc):
            b_true = rng.uniform(-args.bias_max_as, args.bias_max_as, 3)
            gib = np.full(3, args.gyro_bias_as_s)
            out = simulate_blocks(schedule, args.angle, args.hold_s,
                                  args.slew_s, b_true, args.st_sigma_as,
                                  args.st_frames, args.arw_as_sqrt_s, gib,
                                  rng, prefixes)
            true_all.append(np.array(b_true))
            for n in prefixes:
                est = out['estimates'][n]
                errs_by[n].append(float(np.linalg.norm(est - b_true)))
                est_by[n].append(est)
            last_full = out
        true_all = np.array(true_all)

        def stats(n):
            e = np.array(errs_by[n])
            est = np.array(est_by[n])
            return dict(
                n_blocks=int(n), mc=int(args.mc),
                err_norm_as_median=float(np.median(e)),
                err_norm_as_mean=float(np.mean(e)),
                err_norm_as_rms=float(np.sqrt(np.mean(e ** 2))),
                err_axis_rms_as=_as_list(np.sqrt(np.mean(
                    (est - true_all) ** 2, axis=0))))

        mc_by = {str(n): stats(n) for n in prefixes}
        full = prefixes[-1]
        schedule_json = []
        for b in schedule:
            schedule_json.append(dict(
                start_s=float(b['start_s']), total_s=float(b['total_s']),
                n_holds=len(b['q_holds']),
                min_earth_clear_deg=float(b['min_earth_clear_deg']),
                min_sun_angle_deg=float(b['min_sun_angle_deg']),
                seq=[[int(a), int(s)] for a, s in b['seq']]))
        result = dict(
            config=vars(args),
            maneuver=dict(t0_s=geo['t0'], angle_deg=args.angle,
                          hold_s=args.hold_s, slew_s=args.slew_s,
                          requested_blocks=int(args.blocks),
                          n_blocks=int(n_blocks),
                          n_valid_candidates=int(nvalid),
                          total_blocks_s=float(n_blocks * schedule[0]['total_s']),
                          span_s=float(schedule[-1]['start_s'] +
                                       schedule[-1]['total_s'] -
                                       schedule[0]['start_s']),
                          visibility_ok=bool(all(
                              all(v['earth_ok'] and v['sun_ok']
                                  for v in b['visibility']) for b in schedule)),
                          schedule=schedule_json),
            frame_check=last_full['frame_check'],
            mc_by_blocks=mc_by,
            mc=mc_by[str(full)],
            ranks={str(n): int(last_full['ranks'][n]) for n in prefixes},
            svs={str(n): _as_list(last_full['svs'][n]) for n in prefixes},
        )
        prefix = os.path.abspath(args.out_prefix)
        os.makedirs(os.path.dirname(prefix), exist_ok=True)
        with open(prefix + '.json', 'w') as fh:
            json.dump(result, fh, indent=1)
            fh.write('\n')

        if not args.no_plots:
            b0 = schedule[0]
            plot_timeline(b0['t_holds'], b0['q_holds'], b0['visibility'],
                          b0['total_s'], prefix + '_fig1_timeline.png')
            plot_error_vs_blocks(
                {int(k): v for k, v in mc_by.items()},
                prefix + '_fig2_error_vs_blocks.png')
            plot_scatter(dict(b_hat_as=np.array(est_by[full]),
                              b_true_as=true_all, cycles=full),
                         prefix + '_fig3_scatter.png')
            print('wrote %s_fig1_timeline.png / _fig2_error_vs_blocks.png / '
                  '_fig3_scatter.png' % prefix)

        print('\nreal multi-block run (%d blocks, %d MC):'
              % (full, args.mc))
        for n in prefixes:
            s = mc_by[str(n)]
            print('  %2d blocks: median %6.2f\"  RMS %6.2f\"'
                  % (n, s['err_norm_as_median'], s['err_norm_as_rms']))
        print('elapsed %.1f s' % (time.perf_counter() - t_start))
        return 0

    q_holds, slews = make_holds(geo['q0'], args.cycles, args.angle)
    t_holds, total = schedule_times(geo['t0'], args.cycles,
                                    args.hold_s, args.slew_s)
    vis = visibility_table(geo, q_holds, t_holds, z_s)
    ok = all(v['earth_ok'] and v['sun_ok'] for v in vis)
    print('maneuver: %d cycle(s), %.0f deg, %d holds, %.0f s (%.1f min)'
          % (args.cycles, args.angle, len(q_holds), total, total / 60.0))
    print('t0 %.1f s, head-1 visibility %s, min Earth clearance %.1f deg, '
          'min Sun angle %.1f deg' % (
              geo['t0'], 'OK' if ok else 'FAIL',
              min(v['earth_clear_deg'] for v in vis),
              min(v['sun_angle_deg'] for v in vis)))

    # Monte Carlo at the requested configuration
    errs = []
    est_all = []
    true_all = []
    last = None
    for mc in range(args.mc):
        b_true = rng.uniform(-args.bias_max_as, args.bias_max_as, 3)
        gib = np.full(3, args.gyro_bias_as_s)
        out = simulate_once(q_holds, slews, args.angle, args.hold_s,
                            args.slew_s, b_true, args.st_sigma_as,
                            args.st_frames, args.arw_as_sqrt_s, gib, rng)
        e = np.linalg.norm(np.array(out['b_hat_as']) - b_true)
        errs.append(float(e))
        est_all.append(np.array(out['b_hat_as']))
        true_all.append(np.array(b_true))
        last = out
    errs = np.array(errs)
    est_all = np.array(est_all)
    true_all = np.array(true_all)
    result = dict(
        config=vars(args),
        maneuver=dict(t0_s=geo['t0'], cycles=args.cycles,
                      angle_deg=args.angle, hold_s=args.hold_s,
                      slew_s=args.slew_s, total_s=total,
                      n_holds=len(q_holds), visibility_ok=bool(ok),
                      continuous_block_valid=bool(ok),
                      min_earth_clear_deg=float(min(v['earth_clear_deg'] for v in vis)),
                      min_sun_angle_deg=float(min(v['sun_angle_deg'] for v in vis)),
                      visibility=vis),
        frame_check=frame_sensitivity(q_holds, [10.0, 0.0, 0.0]),
        mc=dict(n=int(args.mc), err_norm_as_median=float(np.median(errs)),
                err_norm_as_mean=float(np.mean(errs)),
                err_norm_as_rms=float(np.sqrt(np.mean(errs ** 2))),
                err_axis_rms_as=_as_list(np.sqrt(np.mean(
                    (est_all - true_all) ** 2, axis=0)))),
        last=last,
    )

    prefix = os.path.abspath(args.out_prefix)
    os.makedirs(os.path.dirname(prefix), exist_ok=True)
    with open(prefix + '.json', 'w') as fh:
        json.dump(result, fh, indent=1)
        fh.write('\n')

    errs_by_angle = {}
    if not args.no_plots:
        figures = []
        figures.append(plot_timeline(t_holds, q_holds, vis, total,
                                     prefix + '_fig1_timeline.png'))
        # angle sweep at the same cycles / noise
        sweep = {}
        for ang in (30.0, 60.0, 90.0):
            ee = []
            for mc in range(max(20, args.mc // 2)):
                b_true = rng.uniform(-args.bias_max_as, args.bias_max_as, 3)
                gib = np.full(3, args.gyro_bias_as_s)
                qh, sl = make_holds(geo['q0'], args.cycles, ang)
                out = simulate_once(qh, sl, ang, args.hold_s, args.slew_s,
                                    b_true, args.st_sigma_as, args.st_frames,
                                    args.arw_as_sqrt_s, gib, rng)
                ee.append(np.linalg.norm(np.array(out['b_hat_as']) - b_true))
            sweep[ang] = float(np.median(ee))
        figures.append(plot_error_vs_angle(
            {str(args.arw_as_sqrt_s): {args.cycles: [
                dict(angle_deg=a, err_norm_as_median=e) for a, e in sweep.items()]}},
            prefix + '_fig2_error_vs_angle.png'))
        # scatter of the requested configuration
        figures.append(plot_scatter(
            dict(b_hat_as=est_all, b_true_as=true_all,
                 cycles=args.cycles),
            prefix + '_fig3_scatter.png'))
        for f in figures:
            print('wrote %s' % f)

    print('\nMC %d: bias error norm median %.2f\"  mean %.2f\"  rms %.2f\"'
          % (args.mc, np.median(errs), np.mean(errs),
             np.sqrt(np.mean(errs ** 2))))
    print('observability rank %d, singular values %s'
          % (last['rank'], np.round(last['sv'], 2)))
    print('elapsed %.1f s' % (time.perf_counter() - t_start))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())