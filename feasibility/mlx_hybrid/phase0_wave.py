#!/usr/bin/env python3
"""Phase 0 wave-scaling benchmark for the real pybind path.

For each W in {1,2,4,8,16,32}, W worker processes each run K missions in one
run_mission_batch call.  Reports aggregate throughput, per-sim wall and
per-worker spread.  Also times a single cold mission in a fresh interpreter.

Usage: env/bin/python feasibility/mlx_hybrid/phase0_wave.py [K]
"""
import sys, os, time, json, subprocess, statistics
from concurrent.futures import ProcessPoolExecutor

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "Python"))
sys.path.insert(0, os.path.join(ROOT, "Python", "SAD_Project", "python"))

K = int(sys.argv[1]) if len(sys.argv) > 1 else 20
WS = [1, 2, 4, 8, 16, 32]
REPS = 3
SEED = 42


def _bp():
    import sad_py
    from SAD_Project.optimization.objective import build_batch_params
    from SAD_Project.optimization.params import DEFAULTS
    bp, _ = build_batch_params(DEFAULTS, disperse=True, timing=False)
    return bp


def worker(args):
    w, k, seed = args
    import sad_py, numpy as np
    bp = _bp()
    t0 = time.perf_counter()
    r = sad_py.run_mission_batch(k, seed, bp)
    dt = time.perf_counter() - t0
    # force the dict values to materialise (they already are) and return a check
    ok = int(np.sum(np.asarray(r["reached_track"])))
    return dt, ok


def one_wave(W, k, seed0):
    args = [(i, k, seed0 + i) for i in range(W)]
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=W) as pool:
        res = list(pool.map(worker, args))
    wall = time.perf_counter() - t0
    times = [r[0] for r in res]
    reached = sum(r[1] for r in res)
    return {
        "W": W, "k": k, "runs": W * k, "wall_s": wall,
        "ms_per_run": 1000.0 * wall / (W * k),
        "worker_s_min": min(times), "worker_s_med": statistics.median(times),
        "worker_s_max": max(times),
        "runs_per_s": (W * k) / wall,
        "reached": reached,
    }


def main():
    world = {
        "machine": "Apple M2", "logical_cores": os.cpu_count(),
        "python": sys.version.split()[0], "k_per_worker": K, "reps": REPS,
        "config": "build_batch_params(DEFAULTS, disperse=True, timing=False)",
    }
    print(json.dumps(world, indent=2))
    rows = []
    for W in WS:
        reps = []
        for rep in range(REPS):
            r = one_wave(W, K, 1000 + 100 * rep)
            r["rep"] = rep
            reps.append(r)
        rows.append(reps)
        best = min(reps, key=lambda r: r["wall_s"])
        print(f"W={W:2d} k={K:2d} runs={W*K:4d} wall={best['wall_s']:.3f}s "
              f"ms/run={best['ms_per_run']:.2f} runs/s={best['runs_per_s']:.1f} "
              f"worker med={best['worker_s_med']:.3f}s spread="
              f"{best['worker_s_max']/best['worker_s_min']:.2f}x reached={best['reached']}/{W*K}",
              flush=True)

    # cold single-mission process wall (interpreter + import + one run)
    cold = []
    code = ("import sys,time;sys.path.insert(0,%r);sys.path.insert(0,%r);"
            "import sad_py;from SAD_Project.optimization.objective import build_batch_params;"
            "from SAD_Project.optimization.params import DEFAULTS;"
            "bp,_=build_batch_params(DEFAULTS,disperse=True,timing=False);"
            "t0=time.perf_counter();sad_py.run_mission_batch(1,42,bp);"
            "print(time.perf_counter()-t0)") % (
                os.path.join(ROOT, "Python"), os.path.join(ROOT, "Python", "SAD_Project", "python"))
    for _ in range(3):
        t0 = time.perf_counter()
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        wall = time.perf_counter() - t0
        inner = float(out.stdout.strip().splitlines()[-1])
        cold.append({"process_wall_s": wall, "call_s": inner})

    result = {"world": world, "waves": rows, "cold_single": cold}
    print("\nCOLD:", json.dumps(cold, indent=2))
    out_path = os.path.join(os.path.dirname(__file__), "phase0_wave.json")
    json.dump(result, open(out_path, "w"), indent=2)
    print("\nwrote", out_path)


if __name__ == "__main__":
    main()