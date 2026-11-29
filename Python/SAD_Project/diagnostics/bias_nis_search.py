"""NIS-vs-bias search over a mid-track nadir window.

Experiment (initial test, ``docs/BIAS_NIS_SEARCH.md``)
----------------------------------------------------
During nadir pointing the star tracker measures the attitude with a constant
per-head body-frame bias.  The filter's innovation is (to first order)

    z_body = dtheta + (b_used - b_true) + noise,

so a candidate bias ``b_cand`` shifts the recorded body-frame innovation by
``delta = b_cand - b_used`` without re-running the mission.  This script

  1. runs a small batch of seeds at the two-head QRAUKF design point,
  2. selects a quiet mid-track window from the recorded data (valid tracker,
     low body rate),
  3. records the per-frame innovation ``z`` and the innovation covariance
     ``S = P_zz + R`` (3x3 for a single-head frame, 6x6 for a joint frame),
  4. searches a candidate pair of biases (3+3 per head) that minimises the
     window NIS, using a coarse grid then coordinate refinement,
  5. scores the selected bias against the drawn truth, alongside the filter's
     own bias state.

The flight defaults are kept: ``QRAUKF_ADAPT=False``, ``ctrl_predict=False``,
``star_tracker_model=2``.  The search only ever uses recorded innovations; no
mission is re-run per candidate.

Usage
-----
    python -m SAD_Project.diagnostics.bias_nis_search --runs 3
    python -m SAD_Project.diagnostics.bias_nis_search --runs 6 --seed 710000 \
        --window-len 120 --band-as 20 --grid-as 5 --out results_diagnostics/bias_nis_search_initial.json

The output JSON is written after every seed, so an interrupted run resumes
from the seeds already present (``--force`` starts over).  The script is
diagnostic only: it writes no figures and changes no production default.

Conventions (verified against ``qraukf_step`` in ``tests/test_bias_nis_search.py``)
---------------------------------------------------------------------------------
The filter forms ``z = rotvec(q_meas (x) exp(b) (x) q_pred^-1)`` with
``q_pred`` the predicted body-from-inertial attitude.  The recorded ``z`` is
therefore an inertial-frame rotation vector; the body-frame residual is
``z_b = C_bi z`` with ``C_bi = quat_to_dcm(q_pred)``.  A body-frame candidate
shift ``delta`` adds to ``z_b`` directly (it does *not* subtract), and the
innovation covariance is rotated to the same frame with
``S_b = C_bi S C_bi'``.  This sign/frame convention is what the unit test
pins down; using ``z - delta`` would be wrong by the attitude rotation and
the sign.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'python'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..', 'Python'))

import sad_py

AS_RAD = np.pi / 180.0 / 3600.0          # one arcsecond in radians
AS = 1.0 / AS_RAD                         # rad -> arcsec


# ---------------------------------------------------------------------------
# small maths helpers
# ---------------------------------------------------------------------------
def quat_to_dcm_np(q: np.ndarray) -> np.ndarray:
    """Body-from-inertial DCM, the same expression as sad_types.h."""
    x, y, z, w = (float(v) for v in q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y + z * w), 2 * (x * z - y * w)],
        [2 * (x * y - z * w), 1 - 2 * (x * x + z * z), 2 * (y * z + x * w)],
        [2 * (x * z + y * w), 2 * (y * z - x * w), 1 - 2 * (x * x + y * y)],
    ], float)


def _blkdiag6(rot: np.ndarray) -> np.ndarray:
    out = np.zeros((rot.shape[0], 6, 6))
    out[:, :3, :3] = rot
    out[:, 3:, 3:] = rot
    return out


def _as_list(a) -> List[float]:
    return [float(v) for v in np.asarray(a, float).ravel()]


def _arr(res: Dict[str, Any], key: str, ncol: int) -> np.ndarray:
    return np.asarray(res[key], float).reshape(-1, ncol)


def _arr_int(res: Dict[str, Any], key: str) -> np.ndarray:
    return np.asarray(res.get(key, []), int).ravel()


# ---------------------------------------------------------------------------
# mission configuration
# ---------------------------------------------------------------------------
def load_theta(bank_path: str) -> Tuple[np.ndarray, List[str]]:
    import SAD_Project.optimization.bank_params as BP
    with open(bank_path) as fh:
        j = json.load(fh)
    names, _, _ = BP.space(4)
    theta = np.array([j['params'][n] for n in names], float)
    return theta, names


def build_bp(theta: np.ndarray, args: argparse.Namespace):
    import SAD_Project.optimization.bank_optimizer as B
    bp = B._bp(theta, 4, True, two_head=(args.heads == 2))
    # production defaults the experiment must keep
    bp.qraukf_adapt = False
    bp.ctrl_predict = False
    bp.star_tracker_model = int(args.tracker_model)
    # design point: the controller closes on the estimate, filter in all phases
    bp.ctrl_use_est = True
    bp.est_track_only = False
    # diagnostics
    bp.record_history = True
    bp.record_filter_diag = True
    bp.history_run = 0
    if args.heads == 1:
        bp.st_secondary = 0
        bp.qraukf_n_st_heads = 1
    if args.track_dt:
        bp.track_dt = float(args.track_dt)
    return bp


# ---------------------------------------------------------------------------
# window selection
# ---------------------------------------------------------------------------
def select_window(res: Dict[str, Any], window_len: float,
                  scan_step: float, max_rate_deg_s: float,
                  center_frac: float = 0.5) -> Dict[str, Any]:
    """Pick a quiet mid-pass window from the recorded histories.

    Rule
    ----
    * ``track_start`` is the first sample with a defined pointing target
      (the mission enters Track when the slew settles; the batch begins the
      pointing KPI there).
    * pass 1 is ``[track_start, track_start + T_ORBIT]``.  Only the middle
      half of that pass is considered, so the window cannot sit on the
      detumble/slew transient or on the second orbit.
    * windows of ``window_len`` seconds are scanned in ``scan_step`` steps
      (the exact mid-pass window is always included).  A window is eligible
      when its mean body rate is at most ``max_rate_deg_s`` and at least 90 %
      of its expected 5 Hz samples carry a fused frame.  Among eligible
      windows the one closest to mid-pass wins; ties go to the window with
      more joint two-head frames.
    * If no window is eligible, the rate bound is relaxed once to 1 deg/s and
      the coverage bound to 50 %, and the relaxed flag is recorded.
    """
    from SAD_Project.core import config as C

    t = np.asarray(res['hist_t'], float)
    w = np.asarray(res['hist_w'], float).reshape(-1, 3)
    rate = np.linalg.norm(w, axis=1) * 180.0 / np.pi
    pa = np.asarray(res['hist_point_ang_deg'], float)
    ft = np.asarray(res['hist_filt_t'], float)
    fnz = _arr_int(res, 'hist_filt_nz')

    finite_pa = np.isfinite(pa)
    if not finite_pa.any():
        raise RuntimeError('no track-phase pointing sample in the history')
    track_start = float(t[np.argmax(finite_pa)])
    period = float(C.T_ORBIT)
    nominal_center = track_start + float(center_frac) * period
    lo = track_start + max(0.0, float(center_frac) - 0.25) * period
    hi = track_start + min(1.0, float(center_frac) + 0.25) * period - window_len
    if hi < lo:
        lo, hi = track_start, track_start + period - window_len

    def scan(rate_bound: float, cover_frac: float) -> Optional[Dict[str, Any]]:
        best = None
        track_ft = ft[ft >= track_start - 1e-9]
        cadence = float(np.median(np.diff(track_ft))) if track_ft.size > 1 else 0.2
        n_expect = max(1.0, window_len / max(cadence, 1e-6))
        nominal_t0 = nominal_center - 0.5 * window_len
        t0s = np.unique(np.r_[nominal_t0, np.arange(lo, hi + 0.5 * scan_step, scan_step)])
        for t0 in t0s:
            if t0 < lo - 1e-9 or t0 > hi + 1e-9:
                continue
            t1 = t0 + window_len
            m = (ft >= t0) & (ft < t1) & (fnz > 0)
            n_frames = int(m.sum())
            if n_frames == 0:
                continue
            r = float(np.interp(ft[m], t, rate).mean())
            if r > rate_bound or n_frames < cover_frac * n_expect:
                continue
            n_joint = int(np.sum(fnz[m] == 6))
            n_single = int(np.sum(fnz[m] == 3))
            centre = 0.5 * (t0 + t1)
            key = (-abs(centre - nominal_center), n_joint, n_frames)
            if best is None or key > best['key']:
                best = dict(key=key, t0=float(t0), t1=float(t1),
                            n_frames=n_frames, n_joint=n_joint,
                            n_single=n_single, mean_rate=r)
        return best

    selected = scan(max_rate_deg_s, 0.90)
    relaxed = False
    if selected is None:
        selected = scan(max(1.0, max_rate_deg_s), 0.50)
        relaxed = True
    if selected is None:
        raise RuntimeError('no eligible window in the middle half of pass 1')

    t0, t1 = selected['t0'], selected['t1']
    m = (ft >= t0) & (ft < t1)
    dof = int(np.sum(fnz[m])) 
    out = dict(
        rule=('pass 1 = track start .. +T_ORBIT; window centred on %.2f T_ORBIT, '
              'scanned in the middle half of that pass; fixed length; exact '
              'centred window included; mean body rate <= %.2f deg/s; coverage '
              '>= %s; among eligible, closest to the requested centre'
              % (float(center_frac), max_rate_deg_s,
                 '90%' if not relaxed else '50%')),
        relaxed=relaxed,
        track_start_s=track_start,
        nominal_center_s=nominal_center,
        t0_s=t0, t1_s=t1, length_s=t1 - t0,
        n_frames=int(m.sum()),
        n_joint_frames=int(np.sum(fnz[m] == 6)),
        n_single_frames=int(np.sum(fnz[m] == 3)),
        n_empty=int(np.sum(fnz[m] == 0)),
        dof=dof,
        mean_rate_deg_s=float(np.interp(ft[m], t, rate).mean()),
        p95_rate_deg_s=float(np.percentile(np.interp(ft[m], t, rate), 95)),
        valid_fraction=float(np.mean(fnz[m] > 0)) if m.any() else 0.0,
    )
    return out


# ---------------------------------------------------------------------------
# window data -> a compact frame record
# ---------------------------------------------------------------------------
def extract_frames(res: Dict[str, Any], window: Dict[str, Any]) -> Dict[str, Any]:
    t = np.asarray(res['hist_t'], float)
    ft = np.asarray(res['hist_filt_t'], float)
    fnz = _arr_int(res, 'hist_filt_nz')
    fheads = _arr_int(res, 'hist_filt_heads')
    z1 = _arr(res, 'hist_filt_innov', 3)
    z2 = _arr(res, 'hist_filt_innov2', 3)
    S6 = np.asarray(res['hist_filt_S_full'], float).reshape(-1, 6, 6)
    qpred = _arr(res, 'hist_filt_qpred', 4)
    st_prior = _arr(res, 'hist_filt_st_bias', 6).reshape(-1, 2, 3)
    bhat = _arr(res, 'hist_st_bias_hat', 3)

    t0, t1 = window['t0_s'], window['t1_s']
    m = (ft >= t0) & (ft < t1) & (fnz > 0)
    if not m.any():
        raise RuntimeError('window has no fused frame')

    q = qpred[m]
    q = q / np.linalg.norm(q, axis=1, keepdims=True)
    rot = np.array([quat_to_dcm_np(qi) for qi in q])
    rot6 = _blkdiag6(rot)
    # body-frame innovation and covariance
    zb1 = np.einsum('nij,nj->ni', rot, z1[m])
    zb2 = np.einsum('nij,nj->ni', rot, z2[m])
    S6b = np.einsum('nij,njk,nlk->nil', rot6, S6[m], rot6)

    nz = fnz[m]
    heads = fheads[m]
    b_prior = st_prior[m].copy()          # (n, 2, 3), the state used at the update
    b_ref = b_prior.mean(axis=0)          # (2, 3) reference for delta
    # per-frame correction from the pre-update bias to the reference
    cref = np.concatenate([b_ref[None, 0] - b_prior[:, 0],
                           b_ref[None, 1] - b_prior[:, 1]], axis=1)

    # filter's published bias state over the same window (post-update, head 1;
    # the 12-state gauge enforces b2 = -b1)
    bhat_t = np.column_stack([
        np.interp(ft[m], t, bhat[:, j]) for j in range(3)])
    bhat_mean = bhat_t.mean(axis=0)

    # inverse active innovation covariance per frame (3x3 or 6x6)
    Sinv = np.zeros_like(S6b)
    for i, n in enumerate(nz):
        try:
            Sinv[i, :n, :n] = np.linalg.inv(S6b[i, :n, :n])
        except np.linalg.LinAlgError:
            Sinv[i, :n, :n] = np.linalg.pinv(S6b[i, :n, :n])

    return dict(
        n=int(m.sum()), nz=nz, heads=heads,
        zb1=zb1, zb2=zb2, S6b=S6b, Sinv=Sinv,
        b_prior=b_prior, b_ref=b_ref, cref=cref,
        bhat_mean=bhat_mean, bhat_t=bhat_t,
        joint=(nz == 6), single=(nz == 3),
    )


def _nis_parts(delta_as: np.ndarray, frames: Dict[str, Any]) -> Tuple[float, float, int]:
    """Window NIS for a 6-vector body-frame bias offset [arcsec].

    ``delta_as`` is ordered [head1 xyz | head2 xyz] and is relative to
    ``frames['b_ref']``.  Returns ``(nis_per_dof, nis_total, dof)``.
    """
    d = np.asarray(delta_as, float) * AS_RAD
    shift = d[None, :] + frames['cref']

    z1 = frames['zb1'] + shift[:, :3]
    z2 = frames['zb2'] + shift[:, 3:]
    nz = frames['nz']
    Sinv = frames['Sinv']

    joint = nz == 6
    total = 0.0
    if joint.any():
        z6 = np.concatenate([z1[joint], z2[joint]], axis=1)
        total += float(np.einsum('ni,nij,nj->n', z6, Sinv[joint], z6).sum())
    single = nz == 3
    if single.any():
        h = frames['heads'][single]
        # A lone frame is always stored in last_innov (the head-1 slot), even
        # when only head 2 was valid; use that slot with the matching head's
        # shift.  last_innov2 is zero for a lone frame.
        z1s = frames['zb1'][single] + shift[single, :3]
        z2s = frames['zb1'][single] + shift[single, 3:]
        zs = np.where((h & 1)[:, None] != 0, z1s, z2s)
        total += float(np.einsum('ni,nij,nj->n', zs,
                                 Sinv[single][:, :3, :3], zs).sum())
    dof = int(nz.sum())
    return total / max(dof, 1), total, dof


def fisher_information(frames: Dict[str, Any]) -> np.ndarray:
    """Sum of the active S^-1 blocks over the window (6x6, rad^-2)."""
    H = np.zeros((6, 6))
    nz = frames['nz']
    heads = frames['heads']
    for i, n in enumerate(nz):
        if n == 6:
            H += frames['Sinv'][i]
        elif n == 3:
            if heads[i] & 1:
                H[:3, :3] += frames['Sinv'][i, :3, :3]
            else:
                H[3:, 3:] += frames['Sinv'][i, :3, :3]
    return H


def fisher_covariance(frames: Dict[str, Any]) -> np.ndarray:
    """Model-based covariance of the window bias estimate.

    For ``NIS(d) = sum (z_k + d)' S_k^-1 (z_k + d)`` the Hessian is
    ``2 sum S_k^-1`` and the covariance of the minimiser is
    ``(sum S_k^-1)^-1``.  Single-head frames contribute only to that head's
    block.  The number is conditional on the filter's own attitude history
    (see the gauge discussion in the docs).
    """
    return np.linalg.pinv(fisher_information(frames))


# ---------------------------------------------------------------------------
# search
# ---------------------------------------------------------------------------
def _record(rows: List[Dict[str, Any]], phase: str, coord: Optional[int],
            delta_as: np.ndarray, nis: float, total: float, dof: int) -> None:
    rows.append(dict(phase=phase, coord=coord,
                     delta_as=_as_list(delta_as),
                     nis_per_dof=float(nis), nis_total=float(total),
                     dof=int(dof)))


def _surface_for_json(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """The coarse axis grid (the surface) without the refinement probes.

    The objective is a convex quadratic, so the coarse slices around the
    nominal point plus the final delta (stored separately) describe the
    surface; keeping every 3-point refinement probe would multiply the JSON
    by ~6 for no information.
    """
    keep = ('nominal', 'grid', 'diff_nominal', 'diff_grid')
    return [r for r in rows if r['phase'] in keep]


def coordinate_search(frames: Dict[str, Any], band_as: float, grid_as: float,
                      refine_steps: List[float], max_sweeps: int = 3,
                      tol: float = 1e-7,
                      coords: Optional[List[int]] = None
                      ) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
    """Coarse axis grid + shrinking coordinate descent on the window NIS.

    The objective is a convex quadratic in the 6-vector delta, so coordinate
    descent with exact 1-D scans converges in a few sweeps.  Every evaluation
    is recorded for the JSON surface.
    """
    x = np.zeros(6)
    rows: List[Dict[str, Any]] = []
    nis0, total0, dof0 = _nis_parts(x, frames)
    _record(rows, 'nominal', None, x, nis0, total0, dof0)
    if coords is None:
        coords = list(range(6))

    # coarse grid: one axis at a time, offsets relative to the current point
    for j in coords:
        best_val, best_off = np.inf, 0.0
        offs = np.arange(-band_as, band_as + 0.5 * grid_as, grid_as)
        for off in offs:
            cand = x.copy()
            cand[j] = float(off)
            nis, total, dof = _nis_parts(cand, frames)
            _record(rows, 'grid', j, cand, nis, total, dof)
            if nis < best_val - tol:
                best_val, best_off = nis, float(off)
        x[j] = best_off

    # shrinking coordinate descent
    for step in refine_steps:
        for _ in range(max_sweeps):
            improved = False
            for j in coords:
                base = x[j]
                best_val, best_x = np.inf, base
                for off in (-step, 0.0, step):
                    cand = x.copy()
                    cand[j] = base + off
                    nis, total, dof = _nis_parts(cand, frames)
                    _record(rows, 'refine', j, cand, nis, total, dof)
                    if nis < best_val - tol:
                        best_val, best_x = nis, base + off
                if abs(best_x - base) > 1e-12:
                    x[j] = best_x
                    improved = True
            if not improved:
                break

    return x, rows


def differential_search(frames: Dict[str, Any], band_as: float, grid_as: float,
                        refine_steps: List[float]) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
    """Gauge-preserving search: b1 = b_ref1 + d, b2 = b_ref2 - d.

    Only the observable differential is searched.  The 6-vector passed to the
    NIS is [d, -d].  Returns the 3-vector d and its surface.
    """
    def to6(d):
        return np.r_[d, -np.asarray(d, float)]

    x = np.zeros(3)
    rows: List[Dict[str, Any]] = []
    nis, total, dof = _nis_parts(to6(x), frames)
    _record(rows, 'diff_nominal', None, to6(x), nis, total, dof)
    for j in range(3):
        best_val, best_off = np.inf, 0.0
        for off in np.arange(-band_as, band_as + 0.5 * grid_as, grid_as):
            cand = x.copy()
            cand[j] = float(off)
            nis, total, dof = _nis_parts(to6(cand), frames)
            _record(rows, 'diff_grid', j, to6(cand), nis, total, dof)
            if nis < best_val - 1e-7:
                best_val, best_off = nis, float(off)
        x[j] = best_off
    for step in refine_steps:
        for _ in range(3):
            improved = False
            for j in range(3):
                base = x[j]
                best_val, best_x = np.inf, base
                for off in (-step, 0.0, step):
                    cand = x.copy()
                    cand[j] = base + off
                    nis, total, dof = _nis_parts(to6(cand), frames)
                    _record(rows, 'diff_refine', j, to6(cand), nis, total, dof)
                    if nis < best_val - 1e-7:
                        best_val, best_x = nis, base + off
                if abs(best_x - base) > 1e-12:
                    x[j] = best_x
                    improved = True
            if not improved:
                break
    return x, rows


def consistency_point(frames: Dict[str, Any], delta_ml: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Secondary rule: point on the nominal -> ML segment with NIS/dof = 1.

    The NIS minimum is unique, but when it lies below the expected value the
    consistency surface NIS = dof is a shell rather than a point.  We report
    the well-defined point on the search direction instead: if the nominal
    point is already below 1 and the ML point is lower, the closest point is
    the nominal (the segment moves away from 1); if the segment crosses 1,
    the last crossing is returned; if the minimum is above 1, the ML point
    is returned.
    """
    nis0, _, _ = _nis_parts(np.zeros(6), frames)
    nis1, _, _ = _nis_parts(delta_ml, frames)
    info = dict(nis_nominal=nis0, nis_ml=nis1, expected=1.0)
    if nis1 >= 1.0:
        return delta_ml.copy(), info
    if nis0 <= 1.0:
        info['note'] = ('nominal and minimum are both below the expected NIS; '
                        'the closest point on the segment is the nominal')
        return np.zeros(6), info
    # quadratic along t in [0,1], NIS(t) = a t^2 + b t + c
    nis_mid, _, _ = _nis_parts(0.5 * delta_ml, frames)
    c = nis0
    a = 2.0 * nis1 + 2.0 * c - 4.0 * nis_mid
    b = nis1 - c - a
    roots = np.roots([a, b, c - 1.0]) if abs(a) > 1e-15 else np.roots([b, c - 1.0])
    ts = [float(r.real) for r in np.atleast_1d(roots)
          if abs(r.imag) < 1e-9 and 0.0 <= r.real <= 1.0]
    t = max(ts) if ts else 1.0
    info.update(t=float(t), roots_in_segment=ts)
    return t * delta_ml, info


# ---------------------------------------------------------------------------
# scoring
# ---------------------------------------------------------------------------
def _vec_err(a: np.ndarray, b: np.ndarray) -> Dict[str, Any]:
    e = (np.asarray(a, float) - np.asarray(b, float)) * AS
    return dict(per_axis_as=_as_list(e), norm_as=float(np.linalg.norm(e)))


def score_one(res: Dict[str, Any], window: Dict[str, Any],
              frames: Dict[str, Any], args: argparse.Namespace) -> Dict[str, Any]:
    truth1 = np.asarray(res['est_st_bias_drawn'], float).reshape(3)
    truth2 = np.asarray(res['est_st_bias2_drawn'], float).reshape(3)
    bhat_final1 = np.asarray(res['est_st_bias_hat'], float).reshape(3)
    bhat_final2 = np.asarray(res['est_st_bias2_hat'], float).reshape(3)

    b_ref = frames['b_ref']                   # (2, 3), rad
    b_filter = np.vstack([frames['bhat_mean'], -frames['bhat_mean']])

    # --- primary: minimum window NIS --------------------------------------
    delta_ml, rows = coordinate_search(
        frames, args.band_as, args.grid_as,
        [float(s) for s in args.refine_as.split(',')],
        coords=(list(range(3)) if args.heads == 1 else None))
    nis_ml, total_ml, dof = _nis_parts(delta_ml, frames)
    nis_nom, total_nom, _ = _nis_parts(np.zeros(6), frames)
    nis_true, total_true, _ = _nis_parts(
        np.r_[(truth1 - b_ref[0]), (truth2 - b_ref[1])] * AS, frames)
    delta_consistent, cons_info = consistency_point(frames, delta_ml)
    nis_cons, _, _ = _nis_parts(delta_consistent, frames)

    b_sel = b_ref + delta_ml.reshape(2, 3) * AS_RAD
    b_cons = b_ref + delta_consistent.reshape(2, 3) * AS_RAD
    cov = fisher_covariance(frames)
    A_diff = np.hstack([0.5 * np.eye(3), -0.5 * np.eye(3)])
    A_comm = np.hstack([0.5 * np.eye(3), 0.5 * np.eye(3)])
    sigma = np.sqrt(np.clip(np.diag(cov), 0.0, None)) * AS
    sigma_diff = np.sqrt(np.clip(np.diag(A_diff @ cov @ A_diff.T), 0.0, None)) * AS
    sigma_comm = np.sqrt(np.clip(np.diag(A_comm @ cov @ A_comm.T), 0.0, None)) * AS
    if args.heads == 1:
        sigma[3:] = np.nan
        sigma_diff[:] = np.nan
        sigma_comm[:] = np.nan

    # --- diagnostic: gauge-preserving differential-only search ------------
    # With one head there is no differential: the whole 3-vector bias is the
    # gauge, so this block is not applicable and is left empty.
    diff_applicable = (args.heads == 2)
    if diff_applicable:
        d_diff, rows_diff = differential_search(
            frames, args.band_as, args.grid_as,
            [float(s) for s in args.refine_as.split(',')])
        delta_diff = np.r_[d_diff, -d_diff]
        nis_diff_sel, _, _ = _nis_parts(delta_diff, frames)
        b_diff = b_ref + delta_diff.reshape(2, 3) * AS_RAD
    else:
        delta_diff = np.zeros(6)
        rows_diff = []
        nis_diff_sel = float('nan')
        b_diff = np.full((2, 3), np.nan)
    if args.heads == 1:
        truth2 = np.full(3, np.nan)
        bhat_final2 = np.full(3, np.nan)
        b_filter[1] = np.nan
        b_sel[1] = np.nan
        b_cons[1] = np.nan
        b_diff[1] = np.nan

    with np.errstate(invalid='ignore'):
        truth_common = 0.5 * (truth1 + truth2)
        truth_dhalf = 0.5 * (truth1 - truth2)
        sel_common = 0.5 * (b_sel[0] + b_sel[1])
        sel_dhalf = 0.5 * (b_sel[0] - b_sel[1])
        con_common = 0.5 * (b_cons[0] + b_cons[1])
        con_dhalf = 0.5 * (b_cons[0] - b_cons[1])
        dif_common = 0.5 * (b_diff[0] + b_diff[1])
        dif_dhalf = 0.5 * (b_diff[0] - b_diff[1])
        fil_common = 0.5 * (b_filter[0] + b_filter[1])
        fil_dhalf = 0.5 * (b_filter[0] - b_filter[1])

    out = dict(
        truth=dict(
            head1_as=_as_list(truth1 * AS),
            head2_as=_as_list(truth2 * AS),
            common_as=_as_list(truth_common * AS),
            diff_half_as=_as_list(truth_dhalf * AS),
        ),
        filter=dict(
            b_hat1_as=_as_list(b_filter[0] * AS),
            b_hat2_as=_as_list(b_filter[1] * AS),
            b_hat1_final_as=_as_list(bhat_final1 * AS),
            b_hat2_final_as=_as_list(bhat_final2 * AS),
            err1=_vec_err(b_filter[0], truth1),
            err2=_vec_err(b_filter[1], truth2),
            common_err=_vec_err(fil_common, truth_common),
            diff_half_err=_vec_err(fil_dhalf, truth_dhalf),
            nis_per_dof_at_prior=float(nis_nom),
            # whole-track batch diagnostics, for context
            nis_track_mean_full=float(np.asarray(
                res['est_nis_track_mean'], float).reshape(-1)[0]),
            nis_diff_per_dof_full=float(np.asarray(
                res['est_nis_diff_per_dof'], float).reshape(-1)[0]),
            nis_common_per_dof_full=float(np.asarray(
                res['est_nis_common_per_dof'], float).reshape(-1)[0]),
            kpi_bias_rms1_per_axis_as=float(np.asarray(
                res['est_st_bias_err_rms'], float).reshape(-1)[0]) * AS,
            kpi_bias_rms2_per_axis_as=float(np.asarray(
                res['est_st_bias2_err_rms'], float).reshape(-1)[0]) * AS,
        ),
        search=dict(
            primary='minimise window NIS',
            band_as=float(args.band_as),
            grid_as=float(args.grid_as),
            refine_steps_as=[float(s) for s in args.refine_as.split(',')],
            delta_ml_as=_as_list(delta_ml),
            delta_consistent_as=_as_list(delta_consistent),
            nis_per_dof=dict(nominal=float(nis_nom), ml=float(nis_ml),
                             truth=float(nis_true),
                             consistent=float(nis_cons),
                             differential_only=float(nis_diff_sel)),
            nis_total=dict(nominal=float(total_nom), ml=float(total_ml),
                           truth=float(total_true), dof=int(dof)),
            consistency=cons_info,
            at_band_edge=[bool(abs(v) >= args.band_as - 1e-9) for v in delta_ml],
            sigma_1axis_as=_as_list(sigma),
            sigma_diff_half_as=_as_list(sigma_diff),
            sigma_common_as=_as_list(sigma_comm),
            surface=_surface_for_json(rows),
            differential_only=dict(
                applicable=diff_applicable,
                note=('only the observable differential is searched '
                       '(b1 = b_ref1 + d, b2 = b_ref2 - d)' if diff_applicable
                       else 'not applicable with one head: the full bias is the gauge'),
                delta_as=_as_list(delta_diff),
                b1_as=_as_list(b_diff[0] * AS),
                b2_as=_as_list(b_diff[1] * AS),
                nis_per_dof=float(nis_diff_sel),
                surface=_surface_for_json(rows_diff),
            ),
        ),
        selected=dict(
            b1_as=_as_list(b_sel[0] * AS),
            b2_as=_as_list(b_sel[1] * AS),
            err1=_vec_err(b_sel[0], truth1),
            err2=_vec_err(b_sel[1], truth2),
            common_as=_as_list(sel_common * AS),
            diff_half_as=_as_list(sel_dhalf * AS),
            common_err=_vec_err(sel_common, truth_common),
            diff_half_err=_vec_err(sel_dhalf, truth_dhalf),
        ),
        consistent=dict(
            b1_as=_as_list(b_cons[0] * AS),
            b2_as=_as_list(b_cons[1] * AS),
            err1=_vec_err(b_cons[0], truth1),
            err2=_vec_err(b_cons[1], truth2),
            common_err=_vec_err(con_common, truth_common),
            diff_half_err=_vec_err(con_dhalf, truth_dhalf),
        ),
        differential_only=dict(
            b1_as=_as_list(b_diff[0] * AS),
            b2_as=_as_list(b_diff[1] * AS),
            err1=_vec_err(b_diff[0], truth1),
            err2=_vec_err(b_diff[1], truth2),
            common_err=_vec_err(dif_common, truth_common),
            diff_half_err=_vec_err(dif_dhalf, truth_dhalf),
        ),
        window=window,
    )
    return out


# ---------------------------------------------------------------------------
# resume / aggregation
# ---------------------------------------------------------------------------
def _config_key(args: argparse.Namespace, theta: np.ndarray) -> Dict[str, Any]:
    return dict(
        bank=os.path.relpath(os.path.abspath(args.bank), _here()),
        theta_sha1=hashlib.sha1(np.round(theta, 12).tobytes()).hexdigest(),
        tracker_model=int(args.tracker_model),
        heads=int(args.heads),
        bias_max_as=(float(args.bias_max_as) if args.bias_max_as is not None else None),
        window_len_s=float(args.window_len),
        window_step_s=float(args.window_step),
        window_center_frac=float(args.window_center_frac),
        max_rate_deg_s=float(args.max_rate),
        track_dt=(float(args.track_dt) if args.track_dt else None),
        band_as=float(args.band_as),
        grid_as=float(args.grid_as),
        refine_as=[float(s) for s in args.refine_as.split(',')],
        seed_truth=bool(args.seed_truth),
        seed0=int(args.seed),
        runs=int(args.runs),
    )


def _here() -> str:
    return os.path.dirname(os.path.abspath(__file__))


def _save(path: str, state: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + '.tmp'
    with open(tmp, 'w') as fh:
        json.dump(state, fh, indent=1, sort_keys=False)
        fh.write('\n')
    os.replace(tmp, path)


def _qhat_error_as(res: Dict[str, Any], t0: float, t1: float) -> Dict[str, Any]:
    """Primary-filter attitude error against the true attitude over a window.

    ``hist_qhat`` is the QRAUKF estimate (not the bank's published estimate),
    so this is the error of the filter whose innovations the NIS uses.
    """
    t = np.asarray(res['hist_t'], float)
    q = np.asarray(res['hist_q'], float).reshape(-1, 4)
    qh = np.asarray(res['hist_qhat'], float).reshape(-1, 4)
    m = (t >= t0) & (t < t1)
    if not m.any():
        return dict(mean_as=float('nan'), rms_as=float('nan'), n=0)
    d = np.abs(np.sum(q[m] * qh[m], axis=1))
    ang = 2.0 * np.degrees(np.arccos(np.clip(d, 0.0, 1.0))) * 3600.0
    return dict(mean_as=float(np.mean(ang)),
                rms_as=float(np.sqrt(np.mean(ang * ang))), n=int(m.sum()))


def truth_seed_control(theta: np.ndarray, seed: int, window: Dict[str, Any],
                       args: argparse.Namespace) -> Dict[str, Any]:
    """Run the estimator with the drawn truth injected at the window start.

    Two variants:
      * ``gauge_on``: the production gauge immediately moves the common mode
        of the seeded biases into the attitude; the bias state returns to the
        same differential split the nominal filter has.
      * ``gauge_off``: the gauge projection is skipped, so the true per-head
        biases stay in the bias blocks.  This is the "perfect guess" state.

    The NIS is then evaluated over the same window from the seeded filter's
    own innovations.  The point is to see whether a correct guess makes the
    NIS consistent (1/dof) or whether it stays at the nominal 0.2/dof.
    """
    out: Dict[str, Any] = dict(seed_t_s=float(window['t0_s']),
                               window=[float(window['t0_s']),
                                       float(window['t1_s'])])
    for mode, no_gauge in (('gauge_on', False), ('gauge_off', True)):
        bp = build_bp(theta, args)
        if args.bias_max_as is not None:
            bp.st_bias_max = float(args.bias_max_as) * AS_RAD
        bp.qraukf_seed_truth_t_s = float(window['t0_s'])
        bp.qraukf_disable_gauge = bool(no_gauge)
        res = sad_py.run_mission_batch(1, int(seed), bp)
        if int(np.asarray(res['failed'])[0]) or not int(np.asarray(res['reached_track'])[0]):
            out[mode] = dict(error='mission failed')
            continue
        frames = extract_frames(res, window)
        truth1 = np.asarray(res['est_st_bias_drawn'], float).reshape(3)
        truth2 = np.asarray(res['est_st_bias2_drawn'], float).reshape(3)
        if args.heads == 1:
            truth2 = np.full(3, np.nan)
        b_ref = frames['b_ref']
        delta_truth = np.r_[(truth1 - b_ref[0]) * AS, np.zeros(3)]
        if args.heads == 2:
            delta_truth[3:] = (truth2 - b_ref[1]) * AS
        nis0, total0, dof = _nis_parts(np.zeros(6), frames)
        nis_truth, total_truth, _ = _nis_parts(delta_truth, frames)
        b1 = np.asarray(res['est_st_bias_hat'], float).reshape(3)
        b2 = np.asarray(res['est_st_bias2_hat'], float).reshape(3)
        if args.heads == 1:
            b2 = np.full(3, np.nan)
        out[mode] = dict(
            gauge_disabled=bool(no_gauge),
            n_frames=int(frames['n']),
            dof=int(dof),
            nis_per_dof_at_filter_state=float(nis0),
            nis_total_at_filter_state=float(total0),
            nis_per_dof_at_truth=float(nis_truth),
            nis_total_at_truth=float(total_truth),
            b_hat1_window_as=_as_list(frames['bhat_mean'] * AS),
            b_hat1_window_err=_vec_err(frames['bhat_mean'], truth1),
            b_hat1_final_as=_as_list(b1 * AS),
            b_hat2_final_as=_as_list(b2 * AS),
            b_final_err1=_vec_err(b1, truth1),
            b_final_err2=_vec_err(b2, truth2),
            qhat_err_window=_qhat_error_as(res, window['t0_s'], window['t1_s']),
        )
    return out


def _aggregate(seeds: Dict[str, Any]) -> Dict[str, Any]:
    good = {k: s for k, s in seeds.items() if 'search' in s}
    out: Dict[str, Any] = {'n': len(good)}
    if not good:
        return out
    keys = ['err1', 'err2', 'common_err', 'diff_half_err']
    for group in ('filter', 'selected', 'consistent', 'differential_only'):
        g: Dict[str, Any] = {}
        for k in keys:
            vals = [s[group][k]['norm_as'] for s in good.values()]
            g[k + '_norm_as_mean'] = float(np.mean(vals))
            g[k + '_norm_as_sd'] = float(np.std(vals))
        for k in ('nis_per_dof_at_prior',):
            if k in next(iter(good.values()))[group]:
                vals = [s[group][k] for s in good.values()]
                g[k + '_mean'] = float(np.mean(vals))
        out[group] = g
    for k in ('nominal', 'ml', 'truth', 'consistent', 'differential_only'):
        vals = [s['search']['nis_per_dof'][k] for s in good.values()]
        out.setdefault('nis_per_dof', {})[k] = dict(
            mean=float(np.mean(vals)), sd=float(np.std(vals)))
    if any('truth_seeded' in s for s in good.values()):
        tsm = {}
        for mode in ('gauge_on', 'gauge_off'):
            ms = [s['truth_seeded'].get(mode) for s in good.values()
                  if 'truth_seeded' in s]
            ms = [m for m in ms if m and 'error' not in m]
            if not ms:
                continue
            tsm[mode] = dict(
                n=len(ms),
                nis_per_dof_filter_state_mean=float(np.mean(
                    [m['nis_per_dof_at_filter_state'] for m in ms])),
                nis_per_dof_truth_mean=float(np.mean(
                    [m['nis_per_dof_at_truth'] for m in ms])),
                b_window_err1_norm_as_mean=float(np.mean(
                    [m['b_hat1_window_err']['norm_as'] for m in ms])),
                b_final_err1_norm_as_mean=float(np.mean(
                    [m['b_final_err1']['norm_as'] for m in ms])),
                qhat_err_window_mean_as=float(np.mean(
                    [m['qhat_err_window']['mean_as'] for m in ms])),
            )
        out['truth_seeded'] = tsm
    return out


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def _parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--runs', type=int, default=3,
                   help='number of seeds (default 3)')
    p.add_argument('--seed', type=int, default=700001,
                   help='first seed; consecutive seeds are used')
    p.add_argument('--bank', default=os.path.join(
        _here(), '..', 'results_opt', 'bank_result_bank4_twohead_v2.json'),
        help='bank JSON (default: two-head v2 design point)')
    p.add_argument('--tracker-model', type=int, default=2,
                   help='2 = catalogue/Wahba reference (default), 3 = replica')
    p.add_argument('--heads', type=int, default=2, choices=(1, 2),
                   help='1 = 9-state single-head, 2 = 12-state two-head')
    p.add_argument('--bias-max-as', type=float, default=None,
                   help='override the drawn-bias envelope [arcsec]')
    p.add_argument('--track-dt', type=float, default=None,
                   help='override the track step [s] (default: bank design point)')
    p.add_argument('--window-len', type=float, default=120.0,
                   help='window length [s] (default 120)')
    p.add_argument('--window-step', type=float, default=10.0,
                   help='window scan step [s] (default 10)')
    p.add_argument('--window-center-frac', type=float, default=0.5,
                   help='window centre as a fraction of pass 1 (default 0.5)')
    p.add_argument('--max-rate', type=float, default=0.5,
                   help='max mean body rate in the window [deg/s] (default 0.5)')
    p.add_argument('--band-as', type=float, default=20.0,
                   help='initial per-axis search half-width [arcsec] (default 20)')
    p.add_argument('--grid-as', type=float, default=5.0,
                   help='coarse grid step [arcsec] (default 5)')
    p.add_argument('--refine-as', default='1.0,0.2,0.05',
                   help='coordinate-refinement steps [arcsec] (default 1,0.2,0.05)')
    p.add_argument('--out', default=os.path.join(
        _here(), '..', 'results_diagnostics', 'bias_nis_search_initial.json'),
        help='output JSON (default results_diagnostics/bias_nis_search_initial.json)')
    p.add_argument('--force', action='store_true',
                   help='overwrite the output instead of resuming')
    p.add_argument('--seed-truth', action='store_true',
                   help='also run the truth-seeded control at the window start '
                        '(gauge on and gauge off)')
    p.add_argument('--save-frames', action='store_true',
                   help='also save the per-frame window record as .npz')
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = _parse(argv)
    out_path = os.path.abspath(args.out)
    theta, names = load_theta(args.bank)
    key = _config_key(args, theta)

    state: Dict[str, Any]
    if os.path.exists(out_path) and not args.force:
        with open(out_path) as fh:
            state = json.load(fh)
        if state.get('config') != key:
            raise SystemExit(
                'output exists with a different config; use --force or a new --out')
        print('resuming %s: %d seed(s) already done' %
              (out_path, len(state.get('seeds', {}))))
    else:
        state = dict(schema=1, created=time.strftime('%Y-%m-%dT%H:%M:%S'),
                     config=key, bank=os.path.abspath(args.bank),
                     seeds={}, summary={})
        _save(out_path, state)

    for i in range(args.runs):
        seed = int(args.seed + i)
        if str(seed) in state['seeds'] and not args.force:
            continue
        t0 = time.perf_counter()
        bp = build_bp(theta, args)
        if args.bias_max_as is not None:
            bp.st_bias_max = float(args.bias_max_as) * AS_RAD
        res = sad_py.run_mission_batch(1, seed, bp)
        if int(np.asarray(res['failed'])[0]) or not int(np.asarray(res['reached_track'])[0]):
            print('seed %d: mission failed/reached_track=0; recording and stopping' % seed)
            state['seeds'][str(seed)] = dict(error='mission failed')
            _save(out_path, state)
            continue
        window = select_window(res, args.window_len, args.window_step, args.max_rate,
                               args.window_center_frac)
        frames = extract_frames(res, window)
        scored = score_one(res, window, frames, args)
        if args.seed_truth:
            scored['truth_seeded'] = truth_seed_control(theta, seed, window, args)
        scored['runtime_s'] = time.perf_counter() - t0
        state['seeds'][str(seed)] = scored
        state['summary'] = _aggregate(state['seeds'])
        _save(out_path, state)
        if args.save_frames:
            np.savez(out_path.replace('.json', '_frames_%d.npz' % seed),
                     zb1=frames['zb1'], zb2=frames['zb2'],
                     S6b=frames['S6b'], nz=frames['nz'],
                     heads=frames['heads'], b_prior=frames['b_prior'],
                     b_ref=frames['b_ref'])
        sel = scored['selected']
        print('seed %d  t=%.1f..%.1f  NIS/dof nom %.3f sel %.3f truth %.3f  '
              '|e1| %.2f\" (filter %.2f\")  |e2| %.2f\" (filter %.2f\")  '
              '[%.1fs]' % (
                  seed, window['t0_s'], window['t1_s'],
                  scored['search']['nis_per_dof']['nominal'],
                  scored['search']['nis_per_dof']['ml'],
                  scored['search']['nis_per_dof']['truth'],
                  sel['err1']['norm_as'], scored['filter']['err1']['norm_as'],
                  sel['err2']['norm_as'], scored['filter']['err2']['norm_as'],
                  scored['runtime_s']))

    print('\nwrote %s' % out_path)
    _print_table(state)
    return 0


def _print_table(state: Dict[str, Any]) -> None:
    seeds = state.get('seeds', {})
    if not seeds:
        return
    print('\nper-seed scores [arcsec]')
    hdr = ('seed   win_s      NISnom NISsel NIStruth | '
           'f1err  s1err  f2err  s2err | fdiff  sdiff  fcomm  scomm')
    print(hdr)
    for seed, s in seeds.items():
        if 'search' not in s:
            continue
        f, sel = s['filter'], s['selected']
        print('%d %6.0f..%-6.0f %6.3f %6.3f %8.3f | %5.2f  %5.2f  %5.2f  %5.2f | '
              '%5.2f  %5.2f  %5.2f  %5.2f' % (
                  int(seed), s['window']['t0_s'], s['window']['t1_s'],
                  s['search']['nis_per_dof']['nominal'],
                  s['search']['nis_per_dof']['ml'],
                  s['search']['nis_per_dof']['truth'],
                  f['err1']['norm_as'], sel['err1']['norm_as'],
                  f['err2']['norm_as'], sel['err2']['norm_as'],
                  f['diff_half_err']['norm_as'], sel['diff_half_err']['norm_as'],
                  f['common_err']['norm_as'], sel['common_err']['norm_as']))
    sm = state.get('summary', {})
    if sm:
        print('\nmean over %d seed(s): filter |e1| %.2f\"  selected |e1| %.2f\"  '
              'filter |e2| %.2f\"  selected |e2| %.2f\"' % (
                  sm.get('n', 0),
                  sm['filter']['err1_norm_as_mean'],
                  sm['selected']['err1_norm_as_mean'],
                  sm['filter']['err2_norm_as_mean'],
                  sm['selected']['err2_norm_as_mean']))
        print('mean filter diff %.2f\" / selected diff %.2f\" ; '
              'filter common %.2f\" / selected common %.2f\"' % (
                  sm['filter']['diff_half_err_norm_as_mean'],
                  sm['selected']['diff_half_err_norm_as_mean'],
                  sm['filter']['common_err_norm_as_mean'],
                  sm['selected']['common_err_norm_as_mean']))
        ts = sm.get('truth_seeded')
        if ts:
            print('truth-seeded control:')
            for mode, d in ts.items():
                print('  %-9s NIS/dof at filter %.3f / at truth %.3f | '
                      'bias err (window) %.2f\" | qhat err %.1f\"' % (
                          mode, d['nis_per_dof_filter_state_mean'],
                          d['nis_per_dof_truth_mean'],
                          d['b_window_err1_norm_as_mean'],
                          d['qhat_err_window_mean_as']))


if __name__ == '__main__':
    raise SystemExit(main())