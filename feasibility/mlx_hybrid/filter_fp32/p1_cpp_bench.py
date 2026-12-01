#!/usr/bin/env python3
"""P1: C++ mission-batch baseline through the real pybind path.

Primary (est_bank_n=1) and 4-member bank, batch sizes 1..32.  Reports
lane-steps/s, single-sim time T, the knee, and the qraukf_step share of the
loop time from the C++ timing registry.
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "Python"))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "Python", "SAD_Project", "python"))

from target_config import target_bp  # noqa: E402
import sad_py  # noqa: E402

BATCHES = (1, 2, 4, 8, 16, 32)


def run(bank, batch):
    bp = target_bp(timing=True)
    bp.est_bank_n = int(bank)
    bp.record_history = False
    t0 = time.perf_counter()
    r = sad_py.run_mission_batch(batch, 7100, bp)
    wall = time.perf_counter() - t0
    T = r["timing"]
    steps = int(T["steps"])
    ns = T["ns"]
    q = ns.get("qraukf_step", 0.0)
    total = ns.get("loop_iteration_total", 0.0)
    return {"bank": bank, "batch": batch, "wall_s": wall,
            "steps_per_run": steps,
            # timing["steps"] is the batch total, not per run
            "lane_steps_per_s": steps / wall,
            "sim_ms_per_step": 1e3 * wall / steps,
            "single_sim_wall_s": wall / batch,
            "filter_share": (q / total) if total else None,
            "qraukf_ns": q, "loop_ns": total,
            "timing_batch_ms": T["batch_ms"]}


def main():
    out = {"rows": []}
    for bank in (1, 4):
        for batch in BATCHES:
            r = run(bank, batch)
            out["rows"].append(r)
            print("bank %d batch %2d  wall %7.2fs  lane-steps/s %10.1f  "
                  "sim ms/step %7.3f  filter share %.3f"
                  % (bank, batch, r["wall_s"], r["lane_steps_per_s"],
                     r["sim_ms_per_step"], r["filter_share"] or 0.0), flush=True)
    for bank in (1, 4):
        rows = [r for r in out["rows"] if r["bank"] == bank]
        base = rows[0]["lane_steps_per_s"]
        knee = None
        for r in rows[1:]:
            if r["lane_steps_per_s"] < 1.05 * base:
                knee = r["batch"]
                break
            base = max(base, r["lane_steps_per_s"])
        out["summary_%d" % bank] = {
            "T_single_sim_s": rows[0]["wall_s"],
            "peak_lane_steps_per_s": max(r["lane_steps_per_s"] for r in rows),
            "knee_batch": knee,
            "filter_share_batch1": rows[0]["filter_share"],
        }
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}, indent=1))
    json.dump(out, open(os.path.join(HERE, "p1_cpp_bench.json"), "w"), indent=1)
    print("DONE p1_cpp_bench.json", flush=True)


if __name__ == "__main__":
    main()