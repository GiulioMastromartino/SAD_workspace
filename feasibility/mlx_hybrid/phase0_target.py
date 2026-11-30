#!/usr/bin/env python3
"""Phase 0 probe for the confirmed target config (QRAUKF, catalogue ST, DMU41,
roll, adapt=false).  Measures single-run cost, metric variability, wave scaling.
"""
import sys, os, time, json, statistics
import numpy as np
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "feasibility", "mlx_hybrid"))
sys.path.insert(0, os.path.join(ROOT, "Python"))
sys.path.insert(0, os.path.join(ROOT, "Python", "SAD_Project", "python"))
from target_config import target_bp
import sad_py
from concurrent.futures import ProcessPoolExecutor

N_METRICS = int(sys.argv[1]) if len(sys.argv) > 1 else 50
K_WAVE = int(sys.argv[2]) if len(sys.argv) > 2 else 4
WS = [1, 2, 4, 8, 16]
SEED = 7100


def worker(args):
    i, k, seed = args
    bp = target_bp()
    t0 = time.perf_counter()
    r = sad_py.run_mission_batch(k, seed, bp)
    return time.perf_counter() - t0, int(np.sum(np.asarray(r["reached_track"])))


def main():
    out = {"config": "target_config.target_bp()", "N_metrics": N_METRICS,
           "K_wave": K_WAVE, "seed": SEED}

    # single-run cost, estimator/filter on, no timing registry
    bp = target_bp()
    ts = []
    for _ in range(3):
        t0 = time.perf_counter(); sad_py.run_mission_batch(1, SEED, bp); ts.append(time.perf_counter() - t0)
    out["single_run"] = {"best_s": min(ts), "all_s": ts}

    # metric variability
    t0 = time.perf_counter()
    r = sad_py.run_mission_batch(N_METRICS, SEED, bp)
    wall = time.perf_counter() - t0
    keys = ["final_rate", "fuel_used", "orbit_err", "box_max", "point_ang_rms",
            "point_ang_max", "point_visible_frac", "est_att_rms_track",
            "est_att_rms_settle", "est_att_max", "est_nis_mean", "est_nees_att_mean",
            "track_ang_max", "ctrl_jerk_rms_track_deg_s3", "settle_blind_frac"]
    stats = {}
    for k in keys:
        a = np.asarray(r[k], dtype=float); a = a[np.isfinite(a)]
        if a.size:
            stats[k] = {"n": int(a.size), "mean": float(a.mean()),
                        "std": float(a.std(ddof=1)) if a.size > 1 else 0.0,
                        "p50": float(np.percentile(a, 50)),
                        "p95": float(np.percentile(a, 95)),
                        "max": float(a.max())}
    out["metrics"] = {"wall_s": wall, "ms_per_run": 1000 * wall / N_METRICS,
                      "reached": int(np.sum(np.asarray(r["reached_track"]))),
                      "failed": int(np.sum(np.asarray(r["failed"]))),
                      "stats": stats}

    # wave scaling
    waves = []
    for W in WS:
        reps = []
        for rep in range(3):
            args = [(i, K_WAVE, SEED + 100 * rep + i) for i in range(W)]
            t0 = time.perf_counter()
            with ProcessPoolExecutor(max_workers=W) as pool:
                res = list(pool.map(worker, args))
            wall = time.perf_counter() - t0
            reps.append({"W": W, "runs": W * K_WAVE, "wall_s": wall,
                         "ms_per_run": 1000 * wall / (W * K_WAVE),
                         "runs_per_s": (W * K_WAVE) / wall,
                         "worker_med_s": statistics.median([x[0] for x in res]),
                         "reached": sum(x[1] for x in res)})
        waves.append(reps)
        b = min(reps, key=lambda x: x["wall_s"])
        print(f"W={W:2d} K={K_WAVE} runs={W*K_WAVE:3d} wall={b['wall_s']:.2f}s "
              f"ms/run={b['ms_per_run']:.1f} runs/s={b['runs_per_s']:.2f} "
              f"worker={b['worker_med_s']:.2f}s reached={b['reached']}/{W*K_WAVE}", flush=True)
    out["waves"] = waves

    print(json.dumps({k: v for k, v in out.items() if k != "waves"}, indent=2))
    json.dump(out, open(os.path.join(os.path.dirname(__file__), "phase0_target.json"), "w"), indent=2)


if __name__ == "__main__":
    main()