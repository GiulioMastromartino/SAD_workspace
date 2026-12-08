"""R-adaptation A/B on the all-five disturbance budget.

The report's claim is that the QRAUKF R adaptation is a misreport safeguard,
not a nominal-performance feature.  This script tests it directly: both arms
have the five-source disturbance preset active, the same tuning vector and the
same seed/CRN; the only difference is ``qraukf.adapt``.

Two design points can be tested with ``--variant``:
  onehead  one QRAUKF at the 1 s flight cadence (roll-avoid on)
  twohead  the 12-state two-head design point at 0.2 s (roll-aware placement)

Run from ``Python/``::

    PYTHONPATH=$PWD/SAD_Project/python:$PWD \\
        env/bin/python -m SAD_Project.diagnostics.qraukf_adapt_mc1000 \\
        --variant onehead --runs 1000 --workers 4
"""
from __future__ import annotations

import argparse
import json
import math
import os

import numpy as np
from concurrent.futures import ProcessPoolExecutor

import sad_py
import SAD_Project.diagnostics.full_disturbance_mc1000 as M

ROOT = M.ROOT

# Estimate/consistency metrics where adaptation is supposed to help.
FOCUS = (
    "est_att_rms_track", "est_att_max_track",
    "est_att_rms_quiet", "est_att_rms_coast", "est_att_rms_obs",
    "est_bias_rms",
    "est_nis_track_mean", "est_nis_cover95",
    "est_nees_att_track_mean", "est_nees_att_cover95",
    "point_ang_rms", "point_raw_rms_deg", "track_ang_mean",
    "fuel_used",
)


def _run_chunk(task):
    variant, adapt, start, n, seed = task
    bp = M._make_bp(variant)
    bp.qraukf_adapt = bool(adapt)
    bp.run_offset = int(start)
    bp.disturbance = sad_py.prefire_disturbance_params()
    return variant, adapt, start, sad_py.run_mission_batch(n, seed, bp)


def _p_value(mean, sem, n):
    if not np.isfinite(mean) or not np.isfinite(sem) or sem <= 0.0:
        return float("nan")
    z = abs(mean) / sem
    return float(math.erfc(z / math.sqrt(2.0)))


def run(variant="onehead", n_runs=1000, seed=42, workers=4, verbose=True):
    chunk = max(1, (n_runs + workers - 1) // workers)
    tasks = []
    for adapt in (False, True):
        for start in range(0, n_runs, chunk):
            tasks.append((variant, adapt, start,
                          min(chunk, n_runs - start), seed))
    if verbose:
        print(f"  {variant}: adapt off/on, all five, {len(tasks)} chunks on "
              f"{workers} workers (chunk={chunk}) ...")

    grouped = {False: [], True: []}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for _v, adapt, start, res in ex.map(_run_chunk, tasks):
            grouped[adapt].append((start, res))
    arms = {("on" if a else "off"): M._concat_chunks(grouped[a])
            for a in (False, True)}

    report = dict(
        config=dict(
            variant=variant, runs=int(n_runs), seed=int(seed),
            disturbance="all_five",
            qraukf_adapt_off=False, qraukf_adapt_on=True),
        arms={name: M._summarise(arms[name]) for name in arms},
        paired=M._paired(arms["off"], arms["on"]),
    )
    # paired t-like p-value for the focus metrics (normal approximation)
    for k, row in report["paired"].items():
        if "mean_diff" in row:
            row["p_value"] = _p_value(row["mean_diff"], row["sem"],
                                      row.get("n", 0))
    report["focus"] = {
        k: dict(
            off=report["arms"]["off"].get(k),
            on=report["arms"]["on"].get(k),
            paired=report["paired"].get(k),
        )
        for k in FOCUS
    }
    return report, arms


def plot_summary(arms, report, out_png):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    panels = [
        ("est_att_rms_track", "estimate track RMS [arcsec]"),
        ("est_att_rms_quiet", "estimate quiet RMS [arcsec]"),
        ("est_att_rms_coast", "estimate coast RMS [arcsec]"),
        ("est_nis_track_mean", "NIS track (per dof)"),
        ("est_nees_att_track_mean", "NEES attitude track (per dof)"),
        ("fuel_used", "fuel used [g]"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(13, 7),
                             constrained_layout=True)
    for ax, (key, label) in zip(axes.ravel(), panels):
        a = np.asarray(arms["off"][key], float)
        b = np.asarray(arms["on"][key], float)
        if key in M.ARCSEC:
            a *= 3600.0
            b *= 3600.0
        if key == "fuel_used":
            a *= 1000.0
            b *= 1000.0
        ok = np.isfinite(a) & np.isfinite(b)
        a, b = a[ok], b[ok]
        ax.boxplot([a, b], showfliers=False)
        ax.set_xticks([1, 2])
        ax.set_xticklabels(["adapt off", "adapt on"], fontsize=8)
        p = report["paired"].get(key, {})
        d = p.get("mean_diff", float("nan"))
        pv = p.get("p_value", float("nan"))
        if key == "fuel_used":
            d *= 1000.0
        unit = "''" if "arcsec" in label else ""
        ax.set_title(f"{label}\nΔ(on−off) = {d:+.4f} {unit}  "
                     f"(p={pv:.2g})", fontsize=8.5)
        ax.grid(alpha=0.25)
    fig.suptitle(
        f"{report['config']['variant']}: all five disturbances, R adaptation "
        f"A/B, N={report['config']['runs']}, seed {report['config']['seed']}",
        fontsize=11)
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--variant", choices=("onehead", "twohead"),
                    default="onehead")
    ap.add_argument("--runs", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default=None)
    ap.add_argument("--png", default=None)
    args = ap.parse_args(argv)

    suffix = f"_{args.variant}"
    out = args.out or os.path.join(ROOT, "results_diagnostics",
                                   f"qraukf_adapt_mc1000{suffix}.json")
    png = args.png or os.path.join(ROOT, "results_diagnostics",
                                   f"qraukf_adapt_mc1000{suffix}.png")
    os.makedirs(os.path.dirname(out), exist_ok=True)

    print(f"qraukf_adapt_mc1000: {args.variant}, all five, adapt off vs on")
    report, arms = run(args.variant, args.runs, args.seed, args.workers)
    report["png"] = png
    plot_summary(arms, report, png)
    with open(out, "w") as f:
        json.dump(report, f, indent=2)
    print(f"  -> {out}")
    print(f"  -> {png}")

    for k in ("est_att_rms_track", "est_att_rms_quiet",
              "est_att_rms_coast", "est_nis_track_mean",
              "est_nees_att_track_mean"):
        off = report["arms"]["off"][k]["median"]
        on = report["arms"]["on"][k]["median"]
        p = report["paired"].get(k, {})
        print(f"  {k:24s} off {off:9.4f} on {on:9.4f}  "
              f"Δ {p.get('mean_diff', float('nan')):+.5f} "
              f"(p={p.get('p_value', float('nan')):.2g})")


if __name__ == "__main__":
    main()