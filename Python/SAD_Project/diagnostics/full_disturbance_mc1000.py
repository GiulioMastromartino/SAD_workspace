"""1000-run Monte Carlo: flight budget vs all five disturbances.

Validates the design against *unmodelled, non-stochastic* disturbance sources:
the flight configuration (gravity gradient + magnetic dipole) is the model the
controller and filter were designed on; the second arm enables the remaining
non-stochastic sources (drag, third body, solar radiation) without changing a
single tuning parameter.

Both arms use the same BatchParams, the same seed and therefore the same
initial-condition dispersion (common random numbers).  Only ``bp.disturbance``
differs.

Flight point: catalogue star tracker at 53.5/145 deg, one QRAUKF at the 1 s
flight cadence (``qraukf_result_imu.json``), IMU rate source, R adaptation off,
true body rate in the controller (the report's convention).

Run from ``Python/``::

    PYTHONPATH=$PWD/SAD_Project/python:$PWD \\
        env/bin/python -m SAD_Project.diagnostics.full_disturbance_mc1000 \\
        --runs 1000 --seed 42
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

from concurrent.futures import ProcessPoolExecutor

import SAD_Project.core.config as C
from SAD_Project.optimization.objective import build_batch_params
from SAD_Project.optimization.params import DEFAULTS as MISSION_DEFAULTS
from SAD_Project.optimization.qraukf_optimizer import apply_theta
from SAD_Project.optimization.qraukf_params import space

import sad_py

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
QRAUKF_VECTOR = os.path.join(ROOT, "results_opt", "qraukf_result_imu.json")
TWOHEAD_VECTOR = os.path.join(ROOT, "results_opt",
                              "bank_result_bank4_twohead_v2.json")

# Per-run batch outputs.  Angle-like fields are converted to arcsec below.
METRICS = (
    "point_raw_rms_deg", "point_raw_max_deg",
    "point_ang_rms", "point_ang_max", "point_ang_mean",
    "point_cone_rms", "point_cone_max",
    "point_cone_frac", "point_visible_frac",
    "track_ang_mean", "track_ang_max",
    "est_att_rms_track", "est_att_max_track",
    "est_att_rms_quiet", "est_att_rms_coast", "est_att_rms_obs",
    "est_bias_rms",
    "est_nis_track_mean", "est_nis_cover95",
    "est_nees_att_track_mean", "est_nees_att_cover95",
    "final_rate", "fuel_used", "orbit_err", "box_max",
    "detumble_settle", "slew_settle",
    "st_max_outage_s", "st_geom_frac",
)
ARCSEC = {
    "point_raw_rms_deg", "point_raw_max_deg",
    "point_ang_rms", "point_ang_max", "point_ang_mean",
    "point_cone_rms", "point_cone_max",
    "track_ang_mean", "track_ang_max",
    "est_att_rms_track", "est_att_max_track",
    "est_att_rms_quiet", "est_att_rms_coast", "est_att_rms_obs",
}
# Metrics where larger is better (otherwise lower is better).
HIGHER_IS_BETTER = {"point_cone_frac", "point_visible_frac", "st_geom_frac",
                    "reached_track"}


def _flight_bp():
    """The flight design point: one QRAUKF, 1 s, catalogue tracker."""
    C.EST_ENABLED = True
    C.QRAUKF_ENABLED = True
    C.STAR_TRACKER_MODEL = "catalogue"
    C.IMU_MODEL = "safran"

    bp, _ = build_batch_params(np.array(MISSION_DEFAULTS, float),
                               disperse=True, timing=False, estimator=True)
    with open(QRAUKF_VECTOR) as f:
        theta_json = json.load(f)["params"]
    names, _, _ = space("imu")
    # The catalogue-model space appends the mounting knobs; the stored QRAUKF
    # vector predates them, so take the flight mount from core/config.py.
    mount = {"st_cant_deg": float(C.ST_MOUNT_CANT_DEG),
             "st_azim_deg": float(C.ST_MOUNT_AZIM_DEG)}
    theta = [float(theta_json[k]) if k in theta_json else mount[k]
             for k in names]
    apply_theta(bp, theta, "imu", ctrl_use_est=False)

    # Flight settings from the report.
    bp.track_dt = 1.0
    bp.est_bank_n = 1
    bp.qraukf_n_st_heads = 1
    bp.qraukf_adapt = False          # R adaptation is the safeguard, off
    bp.ctrl_use_est = False          # true body rate in the controller
    bp.ctrl_predict = False
    bp.att_ukf = False               # QRAUKF only
    bp.point_cone_deg = 1.0          # report requirement (EARTH_POINT_CONE_DEG)
    # Roll-avoid 90 deg clamp (the report's roll study; off in core/config.py).
    bp.point_roll_avoid = True
    bp.point_roll_max_deg = 90.0
    bp.point_roll_rate_deg_s = 1.0
    bp.point_roll_margin_deg = 5.0
    bp.point_roll_release_deg_s = 0.25
    bp.point_roll_n = 0
    bp.point_roll_dwell_s = 0.0
    bp.record_history = False
    bp.record_filter_diag = False
    return bp


def _twohead_bp():
    """The report's two-head design point: 12-state pair at 0.2 s."""
    import SAD_Project.optimization.bank_optimizer as B
    import SAD_Project.optimization.bank_params as BP
    import SAD_Project.optimization.st_performance as SP

    with open(TWOHEAD_VECTOR) as f:
        theta_json = json.load(f)["params"]
    names, _, _ = BP.space(4)
    th = np.array([float(theta_json[x]) for x in names], float)
    bp = B._bp(th, 4, True, two_head=True, st_performance=SP.load())
    # The design point is scored in the estimate loop; the roll-aware
    # placement and the roll budget come from _bp's two_head block.
    bp.ctrl_use_est = True
    bp.qraukf_skip_zero_predict = True
    bp.point_cone_deg = 1.0
    bp.record_history = False
    bp.record_filter_diag = False
    return bp


def _make_bp(variant):
    return _twohead_bp() if variant == "twohead" else _flight_bp()


def _summarise(arrays):
    out = {}
    for k in METRICS:
        a = np.asarray(arrays[k], float)
        a = a[np.isfinite(a)]
        if a.size == 0:
            out[k] = dict(n=0)
            continue
        scale = 3600.0 if k in ARCSEC else 1.0
        v = a * scale
        out[k] = dict(
            n=int(v.size),
            mean=float(np.mean(v)),
            median=float(np.median(v)),
            p90=float(np.percentile(v, 90)),
            p95=float(np.percentile(v, 95)),
            max=float(np.max(v)),
            std=float(np.std(v, ddof=1)) if v.size > 1 else 0.0,
            sem=float(np.std(v, ddof=1) / np.sqrt(v.size)) if v.size > 1 else 0.0,
        )
    failed = np.asarray(arrays["failed"], float)
    reached = np.asarray(arrays["reached_track"], float)
    out["failed_count"] = int(np.nansum(failed))
    out["reached_count"] = int(np.nansum(reached))
    out["runs"] = int(failed.size)
    return out


def _paired(fly, full):
    out = {}
    for k in METRICS:
        a = np.asarray(fly[k], float)
        b = np.asarray(full[k], float)
        ok = np.isfinite(a) & np.isfinite(b)
        if ok.sum() < 2:
            continue
        scale = 3600.0 if k in ARCSEC else 1.0
        d = (b[ok] - a[ok]) * scale
        better = d < 0.0 if k not in HIGHER_IS_BETTER else d > 0.0
        out[k] = dict(
            n=int(ok.sum()),
            mean_diff=float(np.mean(d)),
            sem=float(np.std(d, ddof=1) / np.sqrt(d.size)),
            win_frac=float(np.mean(better)),
        )
    # binary outcomes
    for k in ("failed", "reached_track"):
        a = np.asarray(fly[k], float)
        b = np.asarray(full[k], float)
        out[k] = dict(n=int(a.size),
                      flight_mean=float(np.nanmean(a)),
                      full_mean=float(np.nanmean(b)),
                      diff=float(np.nanmean(b) - np.nanmean(a)))
    return out


def plot_summary(arms, report, out_png):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    panels = [
        ("point_ang_rms", "pointing RMS, commanded target [arcsec]"),
        ("point_raw_rms_deg", "pointing RMS, raw target [arcsec]"),
        ("est_att_rms_track", "estimate track RMS [arcsec]"),
        ("est_att_rms_quiet", "estimate quiet RMS [arcsec]"),
        ("point_cone_frac", "fraction inside the 1 deg cone"),
        ("fuel_used", "fuel used [g]"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(13, 7),
                             constrained_layout=True)
    for ax, (key, label) in zip(axes.ravel(), panels):
        a = np.asarray(arms["flight"][key], float)
        b = np.asarray(arms["full"][key], float)
        if key in ARCSEC:
            a *= 3600.0
            b *= 3600.0
        if key == "fuel_used":
            a *= 1000.0
            b *= 1000.0
        ok = np.isfinite(a) & np.isfinite(b)
        a, b = a[ok], b[ok]
        ax.boxplot([a, b], showfliers=False)
        ax.set_xticks([1, 2])
        ax.set_xticklabels(["flight\nGG+mag", "all five"], fontsize=8)
        d = report["paired"].get(key, {}).get("mean_diff", float("nan"))
        if key == "fuel_used":
            d *= 1000.0
        unit = "''" if "arcsec" in label else ""
        ax.set_title(f"{label}\nΔ(all−flight) = {d:+.3f} {unit}", fontsize=9)
        ax.grid(alpha=0.25)
    fig.suptitle(
        f"{report['config']['runs']}-run Monte Carlo, identical tuning, "
        f"seed {report['config']['seed']}", fontsize=11)
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def _run_chunk(task):
    """Worker: one (arm, run-index range) chunk.

    ``run_mission_batch(N, seed + start, bp)`` uses ``seed + run`` for its
    dispersion, so starting the chunk at ``seed + start`` reproduces exactly
    the same per-run seeds as one long sequential call (CRN preserved).
    """
    variant, arm, start, n, seed = task
    bp = _make_bp(variant)
    bp.run_offset = int(start)
    if arm == "full":
        bp.disturbance = sad_py.prefire_disturbance_params()
    return variant, arm, start, sad_py.run_mission_batch(n, seed, bp)


def _concat_chunks(chunks):
    """Concatenate the per-chunk batch result dicts in run-index order."""
    chunks = sorted(chunks, key=lambda x: x[0])
    keys = chunks[0][1].keys()
    out = {}
    for k in keys:
        vals = [np.asarray(c[1][k]) for c in chunks]
        if all(v.ndim == 0 for v in vals):
            out[k] = np.array([v.item() for v in vals])
        elif all(v.ndim >= 1 for v in vals):
            out[k] = np.concatenate(vals, axis=0)
        else:
            out[k] = np.concatenate([np.atleast_1d(v) for v in vals], axis=0)
    return out


def run(n_runs=1000, seed=42, verbose=True, workers=4, variant="onehead"):
    bp = _make_bp(variant)
    d_flight = bp.disturbance
    d_full = sad_py.prefire_disturbance_params()

    arms = {}
    if workers and workers > 1 and n_runs >= workers:
        chunk = (n_runs + workers - 1) // workers
        tasks = []
        for name in ("flight", "full"):
            for start in range(0, n_runs, chunk):
                tasks.append((variant, name, start, min(chunk, n_runs - start),
                              seed))
        if verbose:
            print(f"  {variant}: running {len(tasks)} chunks on {workers} "
                  f"workers (chunk={chunk}, N total={n_runs}) ...")
        grouped = {"flight": [], "full": []}
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for _v, arm, start, res in ex.map(_run_chunk, tasks):
                grouped[arm].append((start, res))
        arms = {name: _concat_chunks(grouped[name]) for name in grouped}
    else:
        for name, dist in (("flight", d_flight), ("full", d_full)):
            bp.disturbance = dist
            if verbose:
                print(f"  {variant} {name}: N={n_runs}, seed={seed} ...")
            arms[name] = sad_py.run_mission_batch(n_runs, seed, bp)

    model_name = {0: "basilisk", 1: "terma", 2: "catalogue",
                  3: "performance", 4: "catalogue_streak"}.get(
                      int(bp.star_tracker_model), str(bp.star_tracker_model))
    report = dict(
        config=dict(
            variant=str(variant),
            runs=int(n_runs), seed=int(seed),
            track_dt_s=float(bp.track_dt),
            est_bank_n=int(bp.est_bank_n),
            qraukf_n_st_heads=int(bp.qraukf_n_st_heads),
            qraukf_variant=("twohead-bank" if variant == "twohead" else "imu"),
            qraukf_adapt=bool(bp.qraukf_adapt),
            ctrl_use_est=bool(bp.ctrl_use_est),
            ctrl_predict=bool(bp.ctrl_predict),
            point_mode=int(bp.point_mode),
            point_cone_deg=float(bp.point_cone_deg),
            point_roll_avoid=bool(bp.point_roll_avoid),
            point_roll_max_deg=float(bp.point_roll_max_deg),
            point_roll_rate_deg_s=float(bp.point_roll_rate_deg_s),
            point_roll_margin_deg=float(bp.point_roll_margin_deg),
            point_roll_release_deg_s=float(bp.point_roll_release_deg_s),
            point_roll_n=int(bp.point_roll_n),
            point_roll_dwell_s=float(bp.point_roll_dwell_s),
            star_tracker=(
                f"{model_name} "
                f"{bp.st_mount_cant_deg:.1f}/{bp.st_mount_azim_deg:.1f}"
                + (f" + secondary {bp.st2_mount_cant_deg:.1f}/"
                   f"{bp.st2_mount_azim_deg:.1f}"
                   if bp.st_secondary else "")),
            star_tracker_model=int(bp.star_tracker_model),
            imu=str(C.IMU_MODEL),
            qraukf_vector=os.path.relpath(
                TWOHEAD_VECTOR if variant == "twohead" else QRAUKF_VECTOR,
                ROOT),
            flight_disturbance=dict(
                gravity_gradient=bool(d_flight.gravity_gradient.enabled),
                magnetic=bool(d_flight.magnetic.enabled),
                drag=bool(d_flight.drag.enabled),
                third_body=bool(d_flight.third_body.enabled),
                solar_radiation=bool(d_flight.solar_radiation.enabled)),
            full_disturbance=dict(
                gravity_gradient=bool(d_full.gravity_gradient.enabled),
                magnetic=bool(d_full.magnetic.enabled),
                drag=bool(d_full.drag.enabled),
                third_body=bool(d_full.third_body.enabled),
                solar_radiation=bool(d_full.solar_radiation.enabled)),
        ),
        arms={name: _summarise(arms[name]) for name in arms},
        paired=_paired(arms["flight"], arms["full"]),
    )
    return report, arms


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=None)
    ap.add_argument("--png", default=None)
    ap.add_argument("--workers", type=int, default=4,
                    help="parallel processes for the chunked MC (default 4)")
    ap.add_argument("--variant", choices=("onehead", "twohead"),
                    default="onehead",
                    help="flight design point to validate")
    args = ap.parse_args(argv)

    suffix = "" if args.variant == "onehead" else "_twohead"
    out = args.out or os.path.join(ROOT, "results_diagnostics",
                                   f"full_disturbance_mc1000{suffix}.json")
    png = args.png or os.path.join(ROOT, "results_diagnostics",
                                   f"full_disturbance_mc1000{suffix}.png")
    os.makedirs(os.path.dirname(out), exist_ok=True)

    print(f"full_disturbance_mc1000: {args.variant} flight vs all five "
          f"disturbances")
    report, arms = run(args.runs, args.seed, workers=args.workers,
                       variant=args.variant)
    report["png"] = png
    plot_summary(arms, report, png)
    with open(out, "w") as f:
        json.dump(report, f, indent=2)
    print(f"  -> {out}")
    print(f"  -> {png}")

    f = report["arms"]["flight"]
    u = report["arms"]["full"]
    p = report["paired"]
    print(f"  flight: point RMS {f['point_raw_rms_deg']['median']:.1f}\" "
          f"(p90 {f['point_raw_rms_deg']['p90']:.1f}\"), "
          f"quiet {f['est_att_rms_quiet']['median']:.1f}\", "
          f"fail {f['failed_count']}/{f['runs']}")
    print(f"  full  : point RMS {u['point_raw_rms_deg']['median']:.1f}\" "
          f"(p90 {u['point_raw_rms_deg']['p90']:.1f}\"), "
          f"quiet {u['est_att_rms_quiet']['median']:.1f}\", "
          f"fail {u['failed_count']}/{u['runs']}")


if __name__ == "__main__":
    main()