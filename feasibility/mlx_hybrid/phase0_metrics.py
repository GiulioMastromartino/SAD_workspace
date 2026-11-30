#!/usr/bin/env python3
"""Phase 0 probe: metric variability + step/timing structure of the production MC."""
import sys, os, json, time
import numpy as np
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "Python"))
sys.path.insert(0, os.path.join(ROOT, "Python", "SAD_Project", "python"))
import sad_py
from SAD_Project.optimization.objective import build_batch_params
from SAD_Project.optimization.params import DEFAULTS

N = int(sys.argv[1]) if len(sys.argv) > 1 else 500
SEED = int(sys.argv[2]) if len(sys.argv) > 2 else 42

# --- variability run (timing off) ---
bp, _ = build_batch_params(DEFAULTS, disperse=True, timing=False)
t0 = time.perf_counter()
r = sad_py.run_mission_batch(N, SEED, bp)
wall = time.perf_counter() - t0

keys = ["final_rate", "fuel_used", "detumble_settle", "slew_settle",
        "orbit_err", "box_max", "track_ang_mean", "track_ang_max",
        "point_ang_rms", "point_ang_max", "point_cone_rms", "point_cone_max",
        "point_cone_frac", "point_visible_frac",
        "est_att_rms_track", "est_att_rms_settle", "est_att_max",
        "est_nis_mean", "est_nees_att_mean",
        "thr_fire_frac_settle", "thr_switch_per_s_track", "ctrl_jerk_rms_track_deg_s3"]
stats = {}
for k in keys:
    a = np.asarray(r[k], dtype=float)
    a = a[np.isfinite(a)]
    if a.size:
        stats[k] = {
            "n_finite": int(a.size), "mean": float(a.mean()), "std": float(a.std(ddof=1)),
            "p50": float(np.percentile(a, 50)), "p90": float(np.percentile(a, 90)),
            "p99": float(np.percentile(a, 99)), "max": float(a.max()),
            "cv": float(a.std(ddof=1) / abs(a.mean())) if a.mean() else None,
        }
    else:
        stats[k] = {"n_finite": 0}

# --- timing run (N=5) ---
bp_t, _ = build_batch_params(DEFAULTS, disperse=True, timing=True)
rt = sad_py.run_mission_batch(5, SEED, bp_t)
tim = rt["timing"]
top = sorted(((k, v) for k, v in tim["ns"].items() if v > 0), key=lambda kv: -kv[1])[:18]
timing = {
    "batch_ms": tim["batch_ms"], "steps": tim["steps"],
    "phase_steps_total": tim["phase_steps"],
    "run_steps": tim["run_steps"][:5],
    "run_phase_steps": tim["run_phase_steps"][:5],
    "run_ms": tim["run_ms"][:5],
    "top_slots_ms_per_run": {k: v / 5.0 / 1e6 for k, v in top},
    "calls_per_run": {k: tim["calls"][k] / 5.0 for k, _ in top},
}

out = {
    "config": "build_batch_params(DEFAULTS, disperse=True)",
    "N": N, "seed": SEED, "wall_s": wall, "ms_per_run": 1000 * wall / N,
    "reached": int(np.sum(np.asarray(r["reached_track"]))),
    "failed": int(np.sum(np.asarray(r["failed"]))),
    "stats": stats, "timing": timing,
}
print(json.dumps(out, indent=2))
json.dump(out, open(os.path.join(os.path.dirname(__file__), "phase0_metrics.json"), "w"), indent=2)