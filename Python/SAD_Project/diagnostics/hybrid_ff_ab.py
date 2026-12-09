"""A/B: current hybrid (actuator rate model) vs hybrid-feedforward.

Hybrid (est_variant=3): the commanded-torque model gives the nominal rate and
the IMU measures the rate error against it.

Hybrid-feedforward (est_variant=4, experimental): the IMU is the rate source and
the actuator enters only as the commanded-torque midpoint feedforward.  No
actuator rate state and no 3-D rate measurement.

The same mission, dispersion, seeds and tuned hybrid vector are used for both
arms.  The IMU-tuned arm is included as a reference, not as the comparison.

    PYTHONPATH=.:SAD_Project/python env/bin/python \
        -m SAD_Project.diagnostics.hybrid_ff_ab --runs 200 --workers 4
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(HERE, "..", "python"))

from SAD_Project.optimization.objective import build_batch_params
from SAD_Project.optimization.params import DEFAULTS as MISSION_DEFAULTS
from SAD_Project.optimization.qraukf_optimizer import apply_theta
from SAD_Project.optimization.qraukf_params import space, tuned_theta
import SAD_Project.core.config as C

import sad_py

ARMS = ("hybrid", "hybrid_ff", "imu")
METRICS = (
    "est_att_rms_track", "est_att_max", "est_att_rms_quiet",
    "est_nis_mean", "est_nees_att_mean", "est_bias_rms",
    "point_raw_rms_deg", "point_ang_rms", "final_rate", "fuel_used",
    "failed", "reached_track",
)
ARCSEC = {"est_att_rms_track", "est_att_max", "est_att_rms_quiet",
          "point_raw_rms_deg", "point_ang_rms"}


def _json_theta(variant: str):
    """The published tuned point in the variant's own parameter order."""
    path = os.path.join(ROOT, "results_opt", "qraukf_result_%s.json" % variant)
    if not os.path.exists(path):
        return tuned_theta(variant)
    d = json.load(open(path))["params"]
    names, _, defaults = space(variant)
    return np.array([float(d.get(n, defaults[i])) for i, n in enumerate(names)],
                    float)


def _make_bp(arm: str, flight: bool = False):
    if flight:
        from SAD_Project.diagnostics.full_disturbance_mc1000 import _flight_bp
        bp = _flight_bp()
    else:
        bp, _ = build_batch_params(np.array(MISSION_DEFAULTS, float),
                                   disperse=True, timing=False, estimator=True)
    if arm == "imu":
        apply_theta(bp, _json_theta("imu"), "imu")
    else:
        apply_theta(bp, _json_theta("hybrid"), "hybrid")
    if flight:
        # _flight_bp is the one-head catalogue/Safran/1 s flight point; the
        # audit fixes and the flight report keep R adaptation off.
        bp.qraukf_adapt = False
        bp.est_bank_n = 1
        bp.qraukf_n_st_heads = 1
        bp.st_mount_cant_deg = C.ST_MOUNT_CANT_DEG
        bp.st_mount_azim_deg = C.ST_MOUNT_AZIM_DEG
    if arm == "hybrid_ff":
        bp.est_variant = 4
        bp.qraukf_torque_midpoint = 1
    elif arm == "hybrid":
        bp.est_variant = 3
    bp.record_history = False
    bp.record_filter_diag = False
    return bp


def _run_chunk(task):
    arm, start, n, seed, flight = task
    bp = _make_bp(arm, flight)
    bp.run_offset = int(start)
    r = sad_py.run_mission_batch(n, seed, bp)
    out = {k: np.asarray(r[k], float).tolist() for k in METRICS}
    out["wall"] = 0.0
    return arm, start, out


def _stats(a):
    a = np.asarray(a, float)
    a = a[np.isfinite(a)]
    return dict(n=int(a.size), mean=float(a.mean()),
                std=float(a.std(ddof=1)) if a.size > 1 else 0.0,
                sem=float(a.std(ddof=1) / np.sqrt(a.size)) if a.size > 1 else 0.0,
                p50=float(np.percentile(a, 50)) if a.size else float("nan"),
                p90=float(np.percentile(a, 90)) if a.size else float("nan"),
                max=float(a.max()) if a.size else float("nan"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=200)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=910000)
    ap.add_argument("--flight", action="store_true",
                    help="use the one-head catalogue/Safran/1 s flight point")
    ap.add_argument("--out", default=os.path.join(
        ROOT, "results_diagnostics", "hybrid_ff_ab.json"))
    a = ap.parse_args()

    bp = _make_bp("hybrid", a.flight)
    print(f"mission track_dt={bp.track_dt} s, estimator=True, "
          f"hybrid vector={len(_json_theta('hybrid'))} knobs, "
          f"flight={a.flight}")
    print(f"arms={ARMS}, N={a.runs}, workers={a.workers}, seed={a.seed}")

    chunk = max(1, a.runs // max(1, a.workers))
    tasks = []
    for arm in ARMS:
        for start in range(0, a.runs, chunk):
            tasks.append((arm, start, min(chunk, a.runs - start), a.seed,
                          a.flight))

    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        parts = list(pool.map(_run_chunk, tasks))
    wall = time.perf_counter() - t0

    arms = {k: {m: [] for m in METRICS} for k in ARMS}
    for arm, start, out in sorted(parts, key=lambda x: (x[0], x[1])):
        for m in METRICS:
            arms[arm][m].extend(out[m])

    report = {"config": {"runs": a.runs, "seed": a.seed,
                         "track_dt_s": bp.track_dt, "workers": a.workers,
                         "flight": bool(a.flight), "arms": list(ARMS)},
              "wall_s": wall, "arms": {}, "paired": {}}
    for arm in ARMS:
        report["arms"][arm] = {m: _stats(arms[arm][m]) for m in METRICS}

    def _paired(a_arm, b_arm):
        out = {}
        for m in METRICS:
            a_ = np.asarray(arms[a_arm][m], float)
            b_ = np.asarray(arms[b_arm][m], float)
            ok = np.isfinite(a_) & np.isfinite(b_)
            if ok.sum() < 2:
                continue
            scale = 3600.0 if m in ARCSEC else 1.0
            d = (b_[ok] - a_[ok]) * scale
            better = d < 0.0
            out[m] = dict(
                n=int(ok.sum()), mean_diff=float(d.mean()),
                sem=float(d.std(ddof=1) / np.sqrt(d.size)),
                win_frac=float(better.mean()),
            )
        return out

    report["paired"] = _paired("hybrid", "hybrid_ff")
    report["paired_imu"] = _paired("imu", "hybrid_ff")

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(report, f, indent=2)

    print(f"\nwall {wall:.1f} s ({a.runs / wall:.2f} runs/s)")
    print(f"{'metric':26s} {'imu':>12s} {'hybrid_ff':>12s} "
          f"{'ff-imu':>10s} {'win':>6s}")
    for m in METRICS:
        h = report["arms"]["imu"][m]
        f = report["arms"]["hybrid_ff"][m]
        p = report["paired_imu"].get(m)
        scale = 3600.0 if m in ARCSEC else 1.0
        diff = p["mean_diff"] if p else float("nan")
        win = p["win_frac"] if p else float("nan")
        unit = "as" if m in ARCSEC else ""
        print(f"{m:26s} {h['mean']*scale:12.5g} {f['mean']*scale:12.5g} "
              f"{diff:10.3g} {win:6.2f}  {unit}")
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()