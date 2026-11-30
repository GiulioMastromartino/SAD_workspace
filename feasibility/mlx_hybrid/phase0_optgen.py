#!/usr/bin/env python3
"""Phase 0 probe: single-run cost and an optimizer-generation-equivalent timing."""
import sys, os, time, json
import numpy as np
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "Python"))
sys.path.insert(0, os.path.join(ROOT, "Python", "SAD_Project", "python"))
import sad_py
from SAD_Project.optimization.objective import build_batch_params, evaluate
from SAD_Project.optimization.params import DEFAULTS

def timed(N, est, reps=3):
    bp, _ = build_batch_params(DEFAULTS, disperse=True, timing=False, estimator=est)
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter(); sad_py.run_mission_batch(N, 42, bp); ts.append(time.perf_counter() - t0)
    return {"N": N, "estimator": est, "best_s": min(ts), "ms_per_run": 1000 * min(ts) / N, "all_s": ts}

out = {"single_run": [timed(50, True), timed(50, False)]}

# optimizer-generation equivalent: P=15 candidates, N=20, 8 threads (estimator off)
from concurrent.futures import ThreadPoolExecutor
P, N, W = 15, 20, 8
rng = np.random.default_rng(7)
thetas = [DEFAULTS * (1.0 + 0.002 * rng.standard_normal(len(DEFAULTS))) for _ in range(P)]

def one(th):
    c, _ = evaluate(th, N=N, seed=42, estimator=False)
    return c

gen = []
for rep in range(3):
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=W) as pool:
        vals = list(pool.map(one, thetas))
    wall = time.perf_counter() - t0
    gen.append({"wall_s": wall, "runs": P * N, "runs_per_s": P * N / wall,
                "ms_per_run": 1000 * wall / (P * N), "best_cost": float(min(vals))})
out["optimizer_generation"] = {"P": P, "N": N, "workers": W, "reps": gen}

# optimizer generation with estimator ON (validation-style cost)
gen_on = []
for rep in range(2):
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=W) as pool:
        vals = list(pool.map(lambda th: evaluate(th, N=N, seed=42, estimator=True)[0], thetas))
    wall = time.perf_counter() - t0
    gen_on.append({"wall_s": wall, "runs": P * N, "runs_per_s": P * N / wall,
                   "ms_per_run": 1000 * wall / (P * N)})
out["optimizer_generation_est_on"] = {"P": P, "N": N, "workers": W, "reps": gen_on}

print(json.dumps(out, indent=2))
json.dump(out, open(os.path.join(os.path.dirname(__file__), "phase0_optgen.json"), "w"), indent=2)