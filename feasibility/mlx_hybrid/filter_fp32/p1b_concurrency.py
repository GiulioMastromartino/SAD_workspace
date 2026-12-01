#!/usr/bin/env python3
"""5a: C++ concurrency with independent PROCESSES and THREADS.

Each task is one batch=1 mission (the pybind batch path is serial).  The run
time is the C++ timing batch_ms; the pool wall includes start-up.
"""
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "Python"))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "Python", "SAD_Project", "python"))

from target_config import target_bp  # noqa: E402
import sad_py  # noqa: E402


def task(args):
    seed, bank = args
    bp = target_bp(timing=True)
    bp.est_bank_n = int(bank)
    bp.record_history = False
    t0 = time.perf_counter()
    r = sad_py.run_mission_batch(1, int(seed), bp)
    wall = time.perf_counter() - t0
    T = r["timing"]
    return {"seed": int(seed), "batch_ms": T["batch_ms"], "steps": T["steps"],
            "wall_s": wall,
            "filter_share": T["ns"].get("qraukf_step", 0.0) /
            max(T["ns"].get("loop_iteration_total", 1.0), 1.0)}


def bench(executor_cls, size, bank, seeds):
    t0 = time.perf_counter()
    with executor_cls(max_workers=size) as ex:
        rows = list(ex.map(task, [(s, bank) for s in seeds]))
    wall = time.perf_counter() - t0
    steps = sum(r["steps"] for r in rows)
    return {"kind": executor_cls.__name__, "size": size, "bank": bank,
            "wall_s": wall, "lane_steps_per_s": steps / wall,
            "sum_batch_ms": sum(r["batch_ms"] for r in rows),
            "per_process_ms": sum(r["batch_ms"] for r in rows) / len(rows),
            "filter_share": sum(r["filter_share"] for r in rows) / len(rows)}


def main():
    seeds = [7100 + j for j in range(32)]
    out = {"rows": []}
    for bank in (1, 4):
        for size in (1, 2, 4, 8, 16):
            r = bench(ProcessPoolExecutor, size, bank, seeds[:size])
            out["rows"].append(r)
            print("proc  bank %d size %2d wall %6.2fs  lane-steps/s %9.1f  per-proc %6.1f ms  eff %.2f"
                  % (bank, size, r["wall_s"], r["lane_steps_per_s"],
                     r["per_process_ms"], r["lane_steps_per_s"] /
                     (size * out["rows"][0]["lane_steps_per_s"] if bank == 1 else
                      size * [x for x in out["rows"] if x["bank"] == 4][0]["lane_steps_per_s"])), flush=True)
    for size in (1, 2, 4, 8):
        r = bench(ThreadPoolExecutor, size, 4, seeds[:size])
        out["rows"].append(r)
        print("thread bank 4 size %2d wall %6.2fs  lane-steps/s %9.1f  per-proc %6.1f ms"
              % (size, r["wall_s"], r["lane_steps_per_s"], r["per_process_ms"]), flush=True)
    json.dump(out, open(os.path.join(HERE, "p1b_concurrency.json"), "w"), indent=1)
    print("DONE p1b_concurrency.json", flush=True)


if __name__ == "__main__":
    main()