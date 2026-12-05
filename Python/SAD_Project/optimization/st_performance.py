"""Calibration schema for the performance star-tracker replica.

Version 2 is the catalogue/Wahba sensor (``star_tracker_model = 2``).
Version 3 is a noise-only replica that reproduces the *measured output* of
version 2: the frame error, the per-run bias, the head (in)dependence,
the validity/outage and the cadence.  This module defines the schema and
extracts every version-3 parameter from version-2 runs, so the replica is
calibrated rather than hand-tuned.

The JSON has two layers:

``evidence``
    the measured statistics, kept so the calibration can be audited;
``model``
    the distilled parameter set that version 3 consumes.

Nothing here runs a simulation.  The calibration CLI is
``diagnostics/calibrate_st_performance.py``.
"""
from __future__ import annotations

import json
import os

import numpy as np

SCHEMA = "st-performance/1"
DEFAULT_PATH = os.path.join(os.path.dirname(__file__), "..", "results_opt",
                            "st_performance_v2.json")


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------
def _a(x):
    return np.asarray(x, float)


def _vec3(x):
    a = _a(x)
    if a.size == 0:
        return np.empty((0, 3))
    return a.reshape(-1, 3)


def _stats(v):
    v = _a(v)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return dict(n=0, median=np.nan, rms=np.nan, p90=np.nan, p99=np.nan)
    return dict(n=int(v.size),
                median=float(np.median(v)),
                rms=float(np.sqrt(np.mean(v ** 2))),
                p90=float(np.percentile(v, 90)),
                p99=float(np.percentile(v, 99)))


def _axis_sigma(vec, ok):
    """Per-axis std of a rotvec history [deg], and the one-axis sigma."""
    if vec.size == 0 or not np.any(ok):
        return dict(axis_std_deg=[np.nan] * 3, sigma_axis_deg=np.nan)
    v = vec[ok]
    if v.shape[1] != 3:
        return dict(axis_std_deg=[np.nan] * 3, sigma_axis_deg=np.nan)
    std = np.std(v, axis=0, ddof=1)
    return dict(axis_std_deg=[float(x) for x in std],
                sigma_axis_deg=float(np.sqrt(np.mean(std ** 2))))


def _corr(a, b):
    a, b = _a(a), _a(b)
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 3:
        return np.nan
    return float(np.corrcoef(a[m], b[m])[0, 1])


# ---------------------------------------------------------------------------
# extraction
# ---------------------------------------------------------------------------
def extract(runs, source):
    """Build the calibration document from version-2 run dictionaries.

    ``runs`` is a list of batch result dicts, one mission each (so the
    per-run bias and outage stay separate).  ``source`` records the model,
    seeds, mounts, cadence and reported sigma.
    """
    if not runs:
        raise ValueError("extract() needs at least one run")

    e1_all, e2_all, vec_all, ok_all = [], [], [], []
    diff_all, lag_pairs = [], []
    bias1, bias2 = [], []
    white_runs = []          # per-run residual rotvecs (deg), bias removed
    frames_tot = frames_val = 0.0
    outages, bad = [], {k: 0.0 for k in
                        ("rate", "stars", "sun", "earth", "unacquired",
                         "dropout", "failed")}
    geom = []

    for r in runs:
        e1 = _a(r.get("hist_st_err1_deg", []))
        e2 = _a(r.get("hist_st_err2_deg", []))
        vec = _vec3(r.get("hist_st_err_vec", []))
        if not e1.size:
            continue
        ok = np.isfinite(e1)
        if "hist_st_valid" in r:
            ok &= _a(r["hist_st_valid"]) > 0.5
        n = min(e1.size, ok.size)
        e1_all.append(e1[:n])
        ok_all.append(ok[:n])
        if e2.size:
            e2_all.append(e2[:min(e2.size, n)])
        else:
            e2_all.append(np.full(n, np.nan))
        if vec.size == 3 * n:
            vec_all.append(vec)
        else:
            vec_all.append(np.full((n, 3), np.nan))
        d = _a(r.get("hist_st_diff_err_deg", []))
        if d.size:
            diff_all.append(d)

        # lag-1 pairs within this run only
        v = e1[:n][ok[:n]]
        if v.size > 2:
            lag_pairs.append((v[:-1], v[1:]))

        b1 = _vec3(r.get("est_st_bias_drawn", []))
        b2 = _vec3(r.get("est_st_bias2_drawn", []))
        if b1.size:
            bias1.append(b1[0])
        if b2.size and np.all(np.isfinite(b2[0])):
            bias2.append(b2[0])
        if vec.size == 3 * n and b1.size:
            vv = vec[ok[:n]]
            if vv.size:
                white_runs.append(vv - b1[0] * 180.0 / np.pi)

        frames_tot += float(np.nansum(_a(r.get("st_frames_total", []))))
        frames_val += float(np.nansum(_a(r.get("st_frames_valid", []))))
        o = _a(r.get("st_max_outage_s", []))
        if o.size:
            outages.append(float(np.nanmax(o)))
        for k in bad:
            bad[k] += float(np.nansum(_a(r.get("st_bad_" + k, []))))
        if "st_geom_frac" in r:
            g = _a(r["st_geom_frac"])
            if g.size:
                geom.append(float(np.nanmean(g)))

    e1_all = np.concatenate(e1_all)
    ok_all = np.concatenate(ok_all)
    e2_all = np.concatenate(e2_all)
    vec_all = np.vstack(vec_all)

    # ---- frame -----------------------------------------------------------
    frame1 = _stats(e1_all[ok_all])
    frame1.update(_axis_sigma(vec_all, ok_all))
    m2 = np.isfinite(e2_all)
    frame2 = _stats(e2_all[m2])
    frame2["sigma_axis_deg"] = (float(frame2["rms"] / np.sqrt(3.0))
                                if np.isfinite(frame2["rms"]) else np.nan)
    frame2["axis_std_deg"] = [np.nan] * 3

    both = np.isfinite(e1_all) & np.isfinite(e2_all) & ok_all
    head_corr = _corr(e1_all[both], e2_all[both])

    lag1 = np.nan
    if lag_pairs:
        x = np.concatenate([p[0] for p in lag_pairs])
        y = np.concatenate([p[1] for p in lag_pairs])
        lag1 = _corr(x, y)

    diff = _stats(np.concatenate(diff_all) if diff_all else [])

    # ---- bias ------------------------------------------------------------
    b1 = np.array(bias1) * 180.0 / np.pi if bias1 else np.empty((0, 3))
    b2 = np.array(bias2) * 180.0 / np.pi if bias2 else np.empty((0, 3))

    def bias_block(b):
        if b.shape[0] == 0:
            return dict(samples_deg=[], mean_deg=[np.nan] * 3,
                        std_deg=[np.nan] * 3, max_norm_deg=np.nan)
        return dict(samples_deg=[[float(x) for x in row] for row in b],
                    mean_deg=[float(x) for x in np.mean(b, axis=0)],
                    std_deg=[float(x) for x in np.std(b, axis=0, ddof=1)]
                    if b.shape[0] > 1 else [np.nan] * 3,
                    max_norm_deg=float(np.max(np.linalg.norm(b, axis=1))))

    bias_primary = bias_block(b1)
    bias_secondary = bias_block(b2)
    if b1.shape[0] and b2.shape[0]:
        n = min(b1.shape[0], b2.shape[0])
        d = b2[:n] - b1[:n]
        bias_diff = dict(
            std_deg=[float(x) for x in np.std(d, axis=0, ddof=1)]
            if n > 1 else [np.nan] * 3,
            max_norm_deg=float(np.max(np.linalg.norm(d, axis=1))),
            head_corr=float(np.corrcoef(b1[:n].ravel(), b2[:n].ravel())[0, 1])
            if n > 2 else np.nan,
        )
    else:
        bias_diff = dict(std_deg=[np.nan] * 3, max_norm_deg=np.nan,
                         head_corr=np.nan)

    # ---- availability ----------------------------------------------------
    tot = max(frames_tot, 1.0)
    avail = dict(
        frames_total=float(frames_tot),
        frames_valid=float(frames_val),
        valid_fraction=float(frames_val / tot),
        outage_s=dict(
            p50=float(np.nanpercentile(outages, 50)) if outages else np.nan,
            p90=float(np.nanpercentile(outages, 90)) if outages else np.nan,
            max=float(np.nanmax(outages)) if outages else np.nan,
        ),
        bad_fraction={k: float(v / tot) for k, v in bad.items()},
        geometry_fraction=float(np.nanmean(geom)) if geom else np.nan,
    )

    evidence = dict(frame=dict(primary=frame1, secondary=frame2,
                               diff=diff, head_corr=head_corr, lag1_corr=lag1),
                    bias=dict(primary=bias_primary, secondary=bias_secondary,
                              difference=bias_diff),
                    availability=avail)

    # The measured per-axis sigma contains the per-run bias.  Version 3 adds
    # the bias samples back on top, so its white term is the *residual*:
    # sigma_white^2 = sigma_total^2 - sigma_bias^2.  Without this subtraction
    # the replica double-counts the bias (measured +4.4" on the frame median).
    def _residual(axis_total, bias_axis_std):
        out = []
        for t, b in zip(axis_total, bias_axis_std):
            if t is None or not np.isfinite(t):
                out.append(np.nan)
            elif b is None or not np.isfinite(b):
                out.append(float(t))
            else:
                out.append(float(np.sqrt(max(t * t - b * b, 0.0))))
        return out

    def _one(ax):
        v = [x for x in ax if x is not None and np.isfinite(x)]
        return float(np.sqrt(np.mean(np.square(v)))) if v else np.nan

    p_axis = _residual(frame1["axis_std_deg"], bias_primary["std_deg"])
    s_axis = _residual(frame2["axis_std_deg"], bias_secondary["std_deg"])
    if not np.isfinite(s_axis).any():
        t = frame2["sigma_axis_deg"]
        bvals = [x for x in bias_secondary["std_deg"]
                 if x is not None and np.isfinite(x)]
        bm = float(np.sqrt(np.mean(np.square(bvals)))) if bvals else 0.0
        s_one = (float(np.sqrt(max(t * t - bm * bm, 0.0)))
                 if np.isfinite(t) else np.nan)
        s_axis = [s_one] * 3

    # Empirical white distribution: the per-axis sigma fixes the scale, but the
    # catalogue frame error is not Gaussian (median/RMS 0.73 against 0.89).  A
    # subsample of the bias-removed residual rotvecs lets version 3 replay the
    # shape, not only the variance.
    # Keep the residuals per run: the within-run bias/noise cancellation is
    # part of the measured distribution, and pooling destroys it (measured
    # +3.9" on the median).  Version 3 picks the residual from the same run as
    # the bias, so the per-run frame error is replayed, not just its variance.
    PER_RUN = 256
    run_samples = []
    for w in white_runs:
        if w.size == 0:
            continue
        if w.shape[0] > PER_RUN:
            step = max(1, w.shape[0] // PER_RUN)
            w = w[::step][:PER_RUN]
        run_samples.append(w)
    run_len = min((len(w) for w in run_samples), default=0)
    run_samples = [w[:run_len] for w in run_samples]
    s_scale = 1.0
    if np.isfinite(frame1["sigma_axis_deg"]) and frame1["sigma_axis_deg"] > 0:
        s_scale = float(frame2["sigma_axis_deg"] / frame1["sigma_axis_deg"])
    run_samples2 = [w * s_scale for w in run_samples]

    model = dict(
        white_sigma_deg=dict(primary=_one(p_axis), secondary=_one(s_axis)),
        white_axis_std_deg=dict(primary=p_axis, secondary=s_axis),
        white_samples_deg=dict(
            primary=[w.tolist() for w in run_samples],
            secondary=[w.tolist() for w in run_samples2]),
        white_run_len=int(run_len),
        frame_total_sigma_deg=dict(primary=frame1["sigma_axis_deg"],
                                   secondary=frame2["sigma_axis_deg"]),
        bias_samples_deg=dict(primary=bias_primary["samples_deg"],
                              secondary=bias_secondary["samples_deg"]),
        bias_mean_deg=dict(primary=bias_primary["mean_deg"],
                           secondary=bias_secondary["mean_deg"]),
        bias_std_deg=dict(primary=bias_primary["std_deg"],
                          secondary=bias_secondary["std_deg"]),
        head_frame_corr=head_corr,
        head_bias_corr=bias_diff["head_corr"],
        frame_lag1_corr=lag1,
        valid_fraction=avail["valid_fraction"],
        outage_s=avail["outage_s"],
        bad_fraction=avail["bad_fraction"],
        cadence_hz=float(source.get("catalogue_hz", 5.0)),
        rate_gate_deg_s=float(source.get("rate_gate_deg_s", 3.0)),
        sigma_reported_rad=float(source.get("sigma_rad", 1e-4)),
        source_model=int(source.get("model", 2)),
    )

    return dict(schema=SCHEMA, source=dict(source), evidence=evidence,
                model=model)


# ---------------------------------------------------------------------------
# io
# ---------------------------------------------------------------------------
def apply(bp, perf, streak=False, streak_t_exp=0.02,
          streak_ifov=1.7044230976507124e-4, streak_psf_sigma_px=0.6,
          streak_max_px=2.0):
    """Set the ``BatchParams`` fields for ``star_tracker_model = 3``.

    ``perf`` is the document returned by :func:`load` (or a path).  The
    exposure-streak layer is opt-in (``streak=True``) and defaults off, so the
    replica's calibrated behaviour is unchanged.
    """
    if isinstance(perf, str):
        perf = load(perf)
    m = perf["model"]

    def flat(samples):
        out = []

        def rec(x):
            if isinstance(x, (list, tuple)):
                for y in x:
                    rec(y)
            else:
                out.append(float(x))

        rec(samples)
        return out

    def sig3(head):
        one = m["white_sigma_deg"].get(head)
        ax = (m.get("white_axis_std_deg") or {}).get(head) or [None] * 3
        return [float(x) if x is not None
                else (float(one) if one is not None else 1e-4)
                for x in ax]

    bp.star_tracker_model = 3
    bp.st_streak = bool(streak)
    bp.st_streak_t_exp = float(streak_t_exp)
    bp.st_streak_ifov = float(streak_ifov)
    bp.st_streak_psf_sigma_px = float(streak_psf_sigma_px)
    bp.st_streak_max_px = float(streak_max_px)
    bp.st_perf_bias_deg = flat(m["bias_samples_deg"].get("primary", []))
    bp.st_perf_bias2_deg = flat(m["bias_samples_deg"].get("secondary", []))
    bp.st_perf_sigma_deg = sig3("primary") + sig3("secondary")
    bp.st_perf_bad_stars = float(m["bad_fraction"].get("stars", 0.0))
    bp.st_perf_sigma_report = float(m["sigma_reported_rad"])
    bp.st_perf_seeds = [int(x) for x in perf.get("source", {}).get("seeds", [])]
    bp.st_perf_white_deg = flat(m["white_samples_deg"].get("primary", []))
    bp.st_perf_white2_deg = flat(m["white_samples_deg"].get("secondary", []))
    bp.st_perf_white_run_len = int(m.get("white_run_len", 0))
    return bp


def save(perf, path=None):
    path = path or DEFAULT_PATH
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    def _clean(x):
        if isinstance(x, dict):
            return {k: _clean(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [_clean(v) for v in x]
        if isinstance(x, (np.floating, float)):
            return None if not np.isfinite(x) else float(x)
        if isinstance(x, (np.integer, int)):
            return int(x)
        return x
    with open(path, "w", encoding="utf-8") as f:
        json.dump(_clean(perf), f, indent=2)
    return path


def load(path=None):
    path = path or DEFAULT_PATH
    with open(path, encoding="utf-8") as f:
        perf = json.load(f)
    if perf.get("schema") != SCHEMA:
        raise ValueError("unexpected schema %r (expected %r)"
                         % (perf.get("schema"), SCHEMA))
    return perf