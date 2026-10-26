#!/usr/bin/env python3
"""Capture (or compare) a numerical baseline of the mission kernel.

P1 gate: after extracting sad::SingleRun, every KPI in this file must be
bit-identical (or within 1e-14 relative) for every scenario below.

Usage
  PYTHONPATH=.:SAD_Project/python env/bin/python \
      Matlab/tests/capture_baseline.py --out Matlab/tests/baseline/kernel_baseline.json

  ... --compare Matlab/tests/baseline/kernel_baseline.json
"""
import argparse
import json
import math
import os
import sys

import sad_py

# Validated gains from SAD_Project/core/config.py. Kept here so the baseline is
# independent of the Python package (the Simulink block must not need it).
ACS = dict(
    detumble_K=5.339150251994063, detumble_P=0.8828143280025442, detumble_Ki=0.027321708852311766,
    slew_K=1.286717625102853, slew_P=0.4457756848994122, slew_Ki=0.0031478207674284194,
    track_K=4.409346198161378, track_P=49.85938825119385, track_Ki=0.00010264766213601192,
)

SCENARIOS = [
    # name,                     N, seed, kwargs applied to BatchParams
    ("stock_defaults",          1, 41,  dict(disperse=False)),
    ("tuned_dt1.0",             1, 41,  dict(disperse=False, TS=300.0, track_dt=1.0, **ACS)),
    ("tuned_dt0.5",             1, 41,  dict(disperse=False, TS=300.0, track_dt=0.5, **ACS)),
    ("tuned_dt0.1",             1, 41,  dict(disperse=False, TS=300.0, track_dt=0.1, **ACS)),
    ("tuned_dt0.05_fuel",       1, 41,  dict(disperse=False, TS=300.0, track_dt=0.05, **ACS, thruster_mode=0)),
    ("tuned_disperse_N3",       3, 42,  dict(disperse=True, TS=300.0, track_dt=1.0, **ACS)),
    ("disperse_N5_seed7",       5, 7,   dict(disperse=True, TS=278.2200065567522, track_dt=1.0)),
    ("direct_torque",           2, 11,  dict(disperse=False, TS=300.0, track_dt=1.0, **ACS, thruster_mode=1)),
    ("pair_allocator",          2, 11,  dict(disperse=False, TS=300.0, track_dt=1.0, **ACS, thruster_mode=2)),
    ("legacy_allocator",        2, 11,  dict(disperse=False, TS=300.0, track_dt=1.0, **ACS, cached_alloc=False)),
    ("implicit_pd_off",         2, 11,  dict(disperse=False, TS=300.0, track_dt=1.0, **ACS, implicit_pd=False)),
    ("tau_max_wide",            1, 11,  dict(disperse=False, TS=300.0, track_dt=1.0, **ACS, tau_max=0.2)),
    ("heyoka_track",            2, 11,  dict(disperse=False, TS=300.0, track_dt=1.0, **ACS, use_heyoka=True)),
    ("heyoka_embedded",         1, 11,  dict(disperse=False, TS=300.0, track_dt=1.0, **ACS, use_heyoka=True,
                                             track_embedded=True, track_sample_dt=10.0)),
]

SCALARS = ("final_rate", "fuel_used", "detumble_settle", "slew_settle",
           "orbit_err", "box_max", "track_ang_mean", "track_ang_max",
           "reached_track", "failed")


def make_params(kwargs):
    bp = sad_py.BatchParams()
    bp.disperse = False
    bp.timing = True
    for k, v in kwargs.items():
        if k == "disperse":
            bp.disperse = v
        else:
            setattr(bp, k, v)
    return bp


def run_scenario(name, n, seed, kwargs):
    bp = make_params(kwargs)
    out = sad_py.run_mission_batch(n, seed, bp)
    rec = {"runs": n, "seed": seed, "params": {k: v for k, v in kwargs.items()}}
    for key in SCALARS:
        rec[key] = [float(v) for v in out[key]]
    steps = out["timing"]["steps"]
    rec["steps"] = int(steps)
    rec["phase_steps"] = [int(v) for v in out["timing"]["phase_steps"]]
    return name, rec


def finite(x):
    return not (isinstance(x, float) and (math.isnan(x) or math.isinf(x)))


def close(a, b, rel=1e-13, abs_=0.0):
    if isinstance(a, float) and isinstance(b, float):
        if not (finite(a) and finite(b)):
            return (math.isnan(a) and math.isnan(b)) or a == b
        return abs(a - b) <= abs_ + rel * max(abs(a), abs(b))
    return a == b


def compare(baseline, current):
    bad = []
    for name, base in baseline.items():
        cur = current.get(name)
        if cur is None:
            bad.append(f"{name}: missing in current")
            continue
        for key in base:
            if key in ("runs", "seed", "params", "steps", "phase_steps"):
                if base[key] != cur.get(key):
                    bad.append(f"{name}.{key}: {base[key]} != {cur.get(key)}")
                continue
            for i, (a, b) in enumerate(zip(base[key], cur.get(key, []))):
                if not close(a, b, rel=1e-13, abs_=1e-15):
                    bad.append(f"{name}.{key}[{i}]: {a!r} != {b!r}")
    return bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    ap.add_argument("--compare")
    ap.add_argument("--only", help="comma-separated scenario names")
    args = ap.parse_args()

    only = set(args.only.split(",")) if args.only else None
    results = {}
    for name, n, seed, kwargs in SCENARIOS:
        if only and name not in only:
            continue
        name, rec = run_scenario(name, n, seed, kwargs)
        results[name] = rec
        print(f"  {name:24s} steps={rec['steps']:7d} "
              f"rate={rec['final_rate'][0]:.3e} fuel={rec['fuel_used'][0]:.6e} "
              f"reached={rec['reached_track']}")

    if args.compare:
        with open(args.compare) as f:
            base = json.load(f)
        diffs = compare(base, results)
        if diffs:
            print(f"\nFAIL: {len(diffs)} difference(s) vs {args.compare}")
            for d in diffs[:40]:
                print("  " + d)
            return 1
        print(f"\nPASS: {len(results)} scenario(s) identical to {os.path.basename(args.compare)}")
        return 0

    if args.out:
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(results, f, indent=1, sort_keys=True)
        print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
