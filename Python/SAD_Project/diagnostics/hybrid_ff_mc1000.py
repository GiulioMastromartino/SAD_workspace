"""1000-run MC of the tuned hybrid-feedforward closed-loop optimum.

Configuration: two heads, v3/IMU-v2, 0.2 s, no roll, bank 1,
ctrl_use_est=True, stage-1 parameters from
results_opt/qraukf_result_hybrid_ff_ctrl1_2h.json.

    PYTHONPATH=.:SAD_Project/python env/bin/python \
        -m SAD_Project.diagnostics.hybrid_ff_mc1000 --runs 1000 --workers 4

Environment overrides: ``HYBRID_FF_VECTOR`` (result JSON), ``HYBRID_FF_NO_FEEDFORWARD=1``
(same stage-1 tuning, actuator removed), ``HYBRID_FF_IMU_TUNE=1`` (apply the
published one-head IMU vector to the same two-head/0.2 s point), and
``HYBRID_FF_BANK_VECTOR`` + ``HYBRID_FF_BANK_MEMBERS`` (the accepted two-head
bank vector, as a 4-member bank or member 0 only).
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

import sad_py

VECTOR = os.environ.get(
    "HYBRID_FF_VECTOR",
    os.path.join(ROOT, "results_opt",
                 "qraukf_result_hybrid_ff_ctrl1_2h.json"))
METRICS = (
    "est_att_rms_track", "est_att_max", "est_att_rms_quiet",
    "est_att_rms_obs", "est_att_rms_coast", "est_nis_mean",
    "est_nis_cover95", "est_nees_att_mean", "est_nees_att_cover95",
    "est_bias_rms", "point_raw_rms_deg", "point_ang_rms",
    "point_cone_frac", "point_visible_frac", "final_rate", "fuel_used",
    "failed", "reached_track",
)
ARCSEC = {"est_att_rms_track", "est_att_max", "est_att_rms_quiet",
          "est_att_rms_obs", "est_att_rms_coast", "point_raw_rms_deg",
          "point_ang_rms"}


def _theta():
    d = json.load(open(VECTOR))["params"]
    names = [
        "gamma", "alpha", "q_obs", "q_gyro", "q_bias", "rho", "delta",
    ]
    return names, np.array([float(d[n]) for n in names], float)


def _two_head_config(bp):
    """The two-head v3/IMU-v2, 0.2 s, no-roll test point."""
    from SAD_Project.optimization import st_performance as _SP
    bp.track_dt = 0.2
    bp.qraukf_n_st_heads = 2
    bp.st_secondary = 2
    bp.st2_mount_cant_deg = 100.0
    bp.st2_mount_azim_deg = 180.0
    bp.imu_model = 2
    bp.est_bank_n = 1
    bp.point_roll_avoid = False
    bp.point_roll_n = 0
    bp.point_roll_dwell_s = 0.0
    _SP.apply(bp, _SP.load())
    return bp


def _make_bank_bp(vector, members):
    """The accepted two-head/0.2 s IMU bank, as a single filter or a 4-bank."""
    from SAD_Project.optimization import bank_params as BP
    bp, _ = build_batch_params(np.array(MISSION_DEFAULTS, float),
                               disperse=True, timing=False, estimator=True)
    d = json.load(open(vector))
    names, _, _ = BP.space(4)
    theta = np.array([float(d["params"][n]) for n in names])
    BP.apply(bp, theta, 4)
    bp.att_ukf = True
    bp.est_qraukf = True
    bp.est_variant = 1                 # plain IMU; no torque feedforward
    bp.qraukf_beta = 2.0
    bp.qraukf_kappa = 0.0
    bp.qraukf_adapt = True
    bp.ctrl_use_est = True
    bp.ctrl_predict = False
    bp.lqg_ordering = True
    _two_head_config(bp)
    bp.est_bank_n = int(members)
    bp.qraukf_torque_midpoint = 0
    bp.record_history = False
    bp.record_filter_diag = False
    return bp


def _make_bp():
    bp, _ = build_batch_params(np.array(MISSION_DEFAULTS, float),
                               disperse=True, timing=False, estimator=True)
    bank_vector = os.environ.get("HYBRID_FF_BANK_VECTOR")
    if bank_vector:
        return _make_bank_bp(bank_vector,
                             int(os.environ.get("HYBRID_FF_BANK_MEMBERS", "4")))
    names, theta = _theta()
    imu_tune = os.environ.get("HYBRID_FF_IMU_TUNE", "") in ("1", "true", "True")
    if imu_tune:
        # The published IMU-tuned vector, applied to the same two-head/v3/
        # IMU-v2/no-roll/0.2 s point, as the no-feedforward comparison.
        apply_theta(bp, theta, "imu", ctrl_use_est=True)
        _two_head_config(bp)
        bp.est_variant = 1
        bp.qraukf_torque_midpoint = 0
    else:
        apply_theta(bp, theta, "hybrid_ff", ctrl_use_est=True)
        if os.environ.get("HYBRID_FF_NO_FEEDFORWARD", "") in ("1", "true", "True"):
            # Same stage-1 tuning, but the actuator is removed entirely:
            # plain IMU rate source and no commanded-torque midpoint.
            bp.est_variant = 1
            bp.qraukf_torque_midpoint = 0
    bp.record_history = False
    bp.record_filter_diag = False
    return bp


def _run_chunk(task):
    start, n, seed = task
    bp = _make_bp()
    bp.run_offset = int(start)
    r = sad_py.run_mission_batch(n, seed, bp)
    return start, {k: np.asarray(r[k], float).tolist() for k in METRICS}


def _stats(a):
    a = np.asarray(a, float)
    a = a[np.isfinite(a)]
    return dict(n=int(a.size), mean=float(a.mean()),
                std=float(a.std(ddof=1)) if a.size > 1 else 0.0,
                sem=float(a.std(ddof=1) / np.sqrt(a.size)) if a.size > 1 else 0.0,
                p50=float(np.percentile(a, 50)) if a.size else float("nan"),
                p90=float(np.percentile(a, 90)) if a.size else float("nan"),
                p99=float(np.percentile(a, 99)) if a.size else float("nan"),
                worst=float(a.max()) if a.size else float("nan"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=980000)
    ap.add_argument("--out", default=os.path.join(
        ROOT, "results_diagnostics", "hybrid_ff_mc1000.json"))
    a = ap.parse_args()

    bp = _make_bp()
    no_ff = os.environ.get("HYBRID_FF_NO_FEEDFORWARD", "") in ("1", "true", "True")
    imu_tune = os.environ.get("HYBRID_FF_IMU_TUNE", "") in ("1", "true", "True")
    bank_vector = os.environ.get("HYBRID_FF_BANK_VECTOR")
    feedforward = not (no_ff or imu_tune or bank_vector)
    print(f"two-head v3/IMU-v2 no-roll, dt={bp.track_dt} s, "
          f"ctrl_use_est={bp.ctrl_use_est}, bank={bp.est_bank_n}, "
          f"heads={bp.qraukf_n_st_heads}, feedforward={feedforward}, "
          f"imu_tune={imu_tune}, bank_vector={bank_vector}")
    print(f"N={a.runs}, workers={a.workers}, seed={a.seed}")

    chunk = max(1, a.runs // max(1, a.workers))
    tasks = [(start, min(chunk, a.runs - start), a.seed)
             for start in range(0, a.runs, chunk)]
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        parts = list(pool.map(_run_chunk, tasks))
    wall = time.perf_counter() - t0

    data = {m: [] for m in METRICS}
    for start, out in sorted(parts, key=lambda x: x[0]):
        for m in METRICS:
            data[m].extend(out[m])

    report = {"config": {"runs": a.runs, "seed": a.seed,
                         "workers": a.workers, "track_dt_s": bp.track_dt,
                         "ctrl_use_est": bool(bp.ctrl_use_est),
                         "two_heads": True, "roll_avoid": False,
                         "bank_n": bp.est_bank_n,
                         "est_variant": int(bp.est_variant),
                         "feedforward": feedforward,
                         "imu_tune": imu_tune,
                         "bank_vector": bank_vector,
                         "vector": bank_vector or VECTOR},
              "wall_s": wall, "runs_per_s": a.runs / wall,
              "summary": {m: _stats(data[m]) for m in METRICS}}
    report["summary"]["failures"] = int(np.nansum(data["failed"]))
    report["summary"]["reached"] = int(np.nansum(data["reached_track"]))

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(report, f, indent=2)

    print(f"\nwall {wall:.1f} s ({report['runs_per_s']:.2f} runs/s)")
    print(f"failures {report['summary']['failures']}  "
          f"reached {report['summary']['reached']}/{a.runs}")
    print(f"{'metric':26s} {'mean':>12s} {'p50':>12s} {'p90':>12s} "
          f"{'worst':>12s}")
    for m in METRICS:
        if m in ("failed", "reached_track"):
            continue
        s = report["summary"][m]
        scale = 3600.0 if m in ARCSEC else 1.0
        print(f"{m:26s} {s['mean']*scale:12.5g} {s['p50']*scale:12.5g} "
              f"{s['p90']*scale:12.5g} {s['worst']*scale:12.5g}")
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()