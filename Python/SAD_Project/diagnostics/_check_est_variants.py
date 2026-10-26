#!/usr/bin/env python3
"""EST-001 comparison: what the IMU buys, and what the control output buys.

Three estimator variants, run on the *same* Monte-Carlo ensemble:

    imu        the validated design: the star tracker measures the attitude and
               the IMU measures the rate.
    actuator   no IMU at all: the star tracker is the only sensor, and the
               rate comes from the *control output* -- the commanded body
               torque -- propagated through the rigid-body model by the filter
               itself.  The filter is told the *commanded* torque, not the
               applied one, so the difference between them (the allocator, the
               gravity gradient) is a model error the filter has to absorb.
    hybrid     both: the torque model gives the nominal rate and the IMU
               *measures* the rate error against it, which makes the slow
               state observable in one sample instead of only through the
               attitude sequence.

Both filters are tuned the same way (CMA-ES, the same budget, the same
held-out seeds), so the comparison is between the two *best* configurations
and not between a tuned one and an untuned one.

The campaign is *paired*: the two variants see the same initial conditions and
the same star-tracker noise realisation (the tracker's RNG does not depend on
the filter), so the per-run difference is meaningful.

The two mission configurations are the two independently validated ones:

    production  the P3 optimum (the validated gains).
    reference   the pre-P3 hand-tuned design.

Usage:
    ../env/bin/python3.11 diagnostics/_check_est_variants.py --runs 1000
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.abspath(os.path.join(HERE, ".."))
ROOT = os.path.abspath(os.path.join(PKG, ".."))
for p in (os.path.join(PKG, "python"), PKG, ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)

import sad_py  # noqa: E402
from SAD_Project.optimization.objective import build_batch_params  # noqa: E402
from SAD_Project.optimization.params import DEFAULTS, REFERENCE  # noqa: E402

# The tuned estimator parameters (results_opt/est_result_*.json).
VARIANTS = ("imu", "actuator", "hybrid")
VARIANT_CODE = {"imu": 1, "actuator": 2, "hybrid": 3}

# The two tuning criteria, each with its own set of tuned parameters:
#   naive       the historical score (the track-phase RMS only) -- the tuning
#               the naive implementation was developed against.
#   mission     the mission-wide score (the track phase *and* the settle
#               phase) -- proposal 1 of docs/EST-001_ATTITUDE_ESTIMATOR.md.
TUNINGS = {
    "naive": ("track", "the naive tuning\n(the track-phase score)"),
    "mission": ("", "the mission-wide tuning\n(proposal 1: the score sees the manoeuvre)"),
}


def est_results_path(variant, tuning):
    tag = TUNINGS[tuning][0]
    return os.path.join(PKG, "results_opt",
                        "est_result_%s%s.json" % (variant, ("_" + tag) if tag else ""))

# The two independently validated mission configurations.
MISSIONS = {
    "production": DEFAULTS,
    "reference": REFERENCE,
}


def load_est_params(variant, tuning):
    with open(est_results_path(variant, tuning)) as f:
        d = json.load(f)
    return d["params"], d


def run_variant(mission_theta, variant, est_params, n, seed):
    bp, _ = build_batch_params(np.array(mission_theta, float),
                               disperse=True, timing=False)
    bp.att_ukf = True
    bp.est_variant = VARIANT_CODE[variant]
    bp.ukf_gamma = est_params["gamma"]
    bp.ukf_alpha = est_params["alpha"]
    bp.ukf_q_obs = est_params["q_obs"]
    if variant == "imu":
        bp.ukf_q_gyro = est_params["q_gyro"]
        bp.ukf_q_bias = est_params["q_bias"]
    else:
        bp.ukf_q_rate = est_params["q_rate"]
        bp.ukf_q_att = est_params["q_att"]
        if variant == "hybrid":
            bp.ukf_r_rate = est_params["r_rate"]
    res = sad_py.run_mission_batch(n, seed, bp)
    return {
        "rms_track": np.array(res["est_att_rms_track"], float),
        "rms_all": np.array(res["est_att_rms"], float),
        "rms_settle": np.array(res["est_att_rms_settle"], float),
        "max_deg": np.array(res["est_att_max"], float),
        "failed": np.array(res["failed"], bool),
        "fuel_g": np.array(res["fuel_used"], float) * 1e3,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--plot", default=os.path.join(PKG, "results_diagnostics",
                                                  "est_variants.png"))
    args = ap.parse_args()

    out = {"runs": args.runs, "seed": args.seed, "tunings": {}}
    for tuning in TUNINGS:
        params = {v: load_est_params(v, tuning) for v in VARIANTS}
        print(f"\n===== the {tuning} tuning =====")
        for v, (p, d) in params.items():
            print(f"  tuned {v:9s}: held-out {d['est_rms_deg']:.6f} deg   {p}")
        out["tunings"][tuning] = {"missions": {}}
        for mname, theta in MISSIONS.items():
            print(f"\n--- {mname} ---", flush=True)
            res = {}
            for variant in VARIANTS:
                res[variant] = run_variant(theta, variant, params[variant][0],
                                           args.runs, args.seed)
                e = res[variant]["rms_track"]
                s_ = res[variant]["rms_settle"]
                print(f"  {variant:9s}: track {e.mean():.6f} deg   "
                      f"settle {s_.mean():.6f} deg   "
                      f"failures {int(res[variant]['failed'].sum())}", flush=True)
            for variant in VARIANTS:
                if variant == "imu":
                    continue
                d = res["imu"]["rms_track"] - res[variant]["rms_track"]
                print(f"  paired IMU - {variant:9s}: {d.mean():+.6f} +/- "
                      f"{d.std(ddof=1)/np.sqrt(len(d)):.6f} deg   "
                      f"IMU better in {int(np.sum(d < 0))}/{len(d)} runs")
            out["tunings"][tuning]["missions"][mname] = {
                v: {
                    "rms_track_mean_deg": float(res[v]["rms_track"].mean()),
                    "rms_track_sem_deg": float(res[v]["rms_track"].std(ddof=1) / np.sqrt(len(d))),
                    "rms_track_max_deg": float(res[v]["rms_track"].max()),
                    "rms_all_mean_deg": float(res[v]["rms_all"].mean()),
                    "rms_settle_mean_deg": float(res[v]["rms_settle"].mean()),
                    "max_deg_max": float(res[v]["max_deg"].max()),
                    "failed_runs": int(res[v]["failed"].sum()),
                    "fuel_g_mean": float(res[v]["fuel_g"].mean()),
                    "rms_track": res[v]["rms_track"].tolist(),
                    "rms_all": res[v]["rms_all"].tolist(),
                } for v in res
            }
            for variant in VARIANTS:
                if variant == "imu":
                    continue
                d = res["imu"]["rms_track"] - res[variant]["rms_track"]
                out["tunings"][tuning]["missions"][mname][f"paired_diff_{variant}_mean_deg"] = float(d.mean())
                out["tunings"][tuning]["missions"][mname][f"paired_diff_{variant}_sem_deg"] = float(
                    d.std(ddof=1) / np.sqrt(len(d)))
                out["tunings"][tuning]["missions"][mname][f"imu_wins_vs_{variant}"] = int(np.sum(d < 0))

    # ---- the plot ---------------------------------------------------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"imu": "#2b6cb0", "actuator": "#c05621", "hybrid": "#2f855a"}
    short = {"imu": "ST + IMU",
             "actuator": "ST + control output",
             "hybrid": "ST + IMU + control output"}
    mnames = list(MISSIONS)
    tunings = list(TUNINGS)

    fig, axes = plt.subplots(2, 4, figsize=(19.0, 10.4))

    for row, tuning in enumerate(tunings):
        M = out["tunings"][tuning]["missions"]
        x = np.arange(2)
        width = 0.13

        # ---- the settle phase ------------------------------------------------
        ax = axes[row][0]
        for i, mname in enumerate(mnames):
            for k, variant in enumerate(VARIANTS):
                v = M[mname][variant]["rms_settle_mean_deg"]
                pos = x + (i * 3 + k - 2.5) * width
                ax.bar(pos, v, width, color=colors[variant],
                       alpha=0.45 + 0.25 * i, edgecolor=colors[variant],
                       hatch="" if i == 0 else "//", linewidth=1.1)
                ax.annotate(f"{v:.3g}", (pos[0], v), textcoords="offset points",
                            xytext=(0, 4), ha="center", fontsize=6.5, rotation=90)
        ax.set_yscale("log")
        vals = [M[m][var]["rms_settle_mean_deg"] for m in mnames for var in VARIANTS]
        ax.set_ylim(min(vals) * 0.5, max(vals) * 12.0)
        ax.set_xticks(x)
        ax.set_xticklabels(mnames, fontsize=9)
        ax.set_xlabel("mission configuration")
        ax.set_ylabel("settle-phase attitude RMS error [deg]")
        ax.set_title("(a) the settle phase: detumble + slew", fontsize=10)
        ax.grid(True, axis="y", alpha=0.3)
        ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, facecolor=colors[v], alpha=0.6,
                                         edgecolor=colors[v], label=short[v])
                                     for v in VARIANTS],
                  fontsize=7, loc="upper left", ncol=1, framealpha=0.9)

        # ---- the track phase -------------------------------------------------
        ax = axes[row][1]
        for i, mname in enumerate(mnames):
            for k, variant in enumerate(VARIANTS):
                v = M[mname][variant]["rms_track_mean_deg"]
                pos = x + (i * 3 + k - 2.5) * width
                ax.bar(pos, v, width, color=colors[variant],
                       alpha=0.45 + 0.25 * i, edgecolor=colors[variant],
                       hatch="" if i == 0 else "//", linewidth=1.1)
                ax.annotate(f"{v:.4g}", (pos[0], v), textcoords="offset points",
                            xytext=(0, 4), ha="center", fontsize=6.5, rotation=90)
        ax.set_yscale("log")
        vals = [M[m][var]["rms_track_mean_deg"] for m in mnames for var in VARIANTS]
        ax.set_ylim(min(vals) * 0.6, max(vals) * 4.0)
        ax.set_xticks(x)
        ax.set_xticklabels(mnames, fontsize=9)
        ax.set_xlabel("mission configuration")
        ax.set_ylabel("track-phase attitude RMS error [deg]")
        ax.set_title("(b) the track phase: two orbits", fontsize=10)
        ax.grid(True, axis="y", alpha=0.3)
        ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, facecolor=colors[v], alpha=0.6,
                                         edgecolor=colors[v], label=short[v])
                                     for v in VARIANTS],
                  fontsize=7, loc="upper left", ncol=1, framealpha=0.9)

        # ---- the paired scatter ----------------------------------------------
        ax = axes[row][2]
        lims = [8e-3, 1.2e-1]
        for i, mname in enumerate(mnames):
            a = np.array(M[mname]["imu"]["rms_track"])
            for variant, marker in (("actuator", "o"), ("hybrid", "^")):
                b = np.array(M[mname][variant]["rms_track"])
                ax.scatter(a, b, s=9, alpha=0.5, marker=marker,
                           color=colors[variant], edgecolors="none",
                           label=f"{variant} — {mname}")
        ax.plot(lims, lims, "k--", lw=1.0, label="equal error")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(lims)
        ax.set_ylim(lims)
        ax.set_xlabel("ST + IMU: per-run track-phase RMS error [deg]")
        ax.set_ylabel("the other variant: per-run RMS error [deg]")
        ax.set_title("(c) paired against the IMU variant, run by run", fontsize=10)
        ax.grid(True, alpha=0.3, which="both")
        ax.legend(fontsize=6.5, loc="upper left", framealpha=0.9)

        # ---- the paired difference -------------------------------------------
        ax = axes[row][3]
        for variant in ("actuator", "hybrid"):
            for mname in mnames:
                a = np.array(M[mname]["imu"]["rms_track"])
                b = np.array(M[mname][variant]["rms_track"])
                d = a - b
                ax.hist(d, bins=36, histtype="step", linewidth=1.8,
                        label=f"{variant} — {mname}: {d.mean():+.4f} deg, "
                              f"IMU better in {int(np.sum(d < 0))}/{len(d)}")
        ax.axvline(0.0, color="black", lw=1.2)
        ax.set_xlabel("track-phase RMS error difference [deg]")
        ax.set_ylabel("runs")
        ax.set_title("(d) the paired difference (the same runs)", fontsize=10)
        ax.legend(fontsize=6.5, loc="upper left", framealpha=0.9)
        ax.grid(True, alpha=0.3)

        # the row label: the tuning criterion
        axes[row][0].annotate(TUNINGS[tuning][1], xy=(0.0, 1.0),
                               xycoords="axes fraction", xytext=(0, 30),
                               textcoords="offset points", ha="left",
                               fontsize=10.5, weight="bold")

    fig.suptitle("EST-001: what the IMU buys, and what the control output buys\n"
                 f"{args.runs} paired Monte-Carlo runs per configuration -- "
                 "the same three variants, the two tuning criteria\n"
                 "solid = the production configuration, hatched = the pre-P3 reference",
                 fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    os.makedirs(os.path.dirname(args.plot), exist_ok=True)
    fig.savefig(args.plot, dpi=130)
    print("\nplot written:", args.plot)

    path = os.path.join(PKG, "results_diagnostics", "est_variants.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print("written:", path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
