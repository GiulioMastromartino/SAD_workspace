#!/usr/bin/env python3
"""Parity check: the Simulink Monte-Carlo campaign vs the C++ batch.

Both draw the *same* ensemble -- one implementation of the dispersion law
(cpp/simulation/sad_dispersion.cpp), reached from MATLAB through the
sad_dispersion MEX and from Python through sad_py.dispersion_draw -- so the
per-run initial conditions are identical and the two campaigns must agree on
the requirement metrics.

The check needs the results of the Simulink campaign:

    Matlab/examples/run_mc.m        ->  Matlab/examples/mc_results.mat

Usage:
    python3 diagnostics/_check_mc_parity.py [--mat Matlab/examples/mc_results.mat]
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.abspath(os.path.join(HERE, ".."))        # .../Python/SAD_Project
ROOT = os.path.abspath(os.path.join(PKG, ".."))         # .../Python
for p in (os.path.join(PKG, "python"), PKG, ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)

import sad_py  # noqa: E402
from SAD_Project.optimization.objective import build_batch_params  # noqa: E402
from SAD_Project.optimization.params import DEFAULTS  # noqa: E402


def load_mat(path):
    from scipy.io import loadmat

    m = loadmat(path, squeeze_me=True, struct_as_record=False)
    out = m["out"]
    return {
        "runs": int(out.runs),
        "seed": int(out.seed),
        "env_r": float(out.envelope_r),
        "env_v": float(out.envelope_v),
        "rad_err_m": np.atleast_1d(np.asarray(out.rad_err_m, float)),
        "fuel_kg": np.atleast_1d(np.asarray(out.fuel_kg, float)),
        "cone_deg": np.atleast_1d(np.asarray(out.cone_deg, float)),
        "reached": np.atleast_1d(np.asarray(out.reached, bool)),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mat", default=os.path.join(ROOT, "..", "Matlab", "examples", "mc_results.mat"))
    ap.add_argument("--tol-rad", type=float, default=5e-3,
                    help="relative tolerance on the radius error [km]")
    ap.add_argument("--tol-fuel", type=float, default=5e-2,
                    help="relative tolerance on the propellant [g]")
    args = ap.parse_args()

    if not os.path.exists(args.mat):
        print(f"  ERROR: {args.mat} is missing.")
        print("  Run the Simulink campaign first:")
        print("    matlab -batch \"cd(fullfile(pwd,'examples')); run_mc\"")
        return 1

    sl = load_mat(args.mat)
    n = sl["runs"]

    # The same campaign in the C++ batch, with the same seed.
    bp, _ = build_batch_params(np.array(DEFAULTS, float))
    bp.disp_r_m = sl["env_r"]
    bp.disp_v_mps = sl["env_v"]
    res = sad_py.run_mission_batch(n, sl["seed"], bp)
    box_km = np.asarray(res["box_max"], float)
    fuel_g = np.asarray(res["fuel_used"], float) * 1e3
    sl_box_km = sl["rad_err_m"] / 1000.0
    sl_fuel_g = sl["fuel_kg"] * 1e3

    print(f"\n=== MC parity: Simulink campaign vs the C++ batch ===")
    print(f"  runs {n}, seed {sl['seed']}, envelope "
          f"+/-{sl['env_r']:.0f} m / +/-{sl['env_v']:.2f} m/s")
    print()
    print(f"  {'quantity':<22}{'Simulink':>14}{'batch':>14}{'max rel. diff':>16}")
    for name, a, b, tol in (("radius error [km]", sl_box_km, box_km, args.tol_rad),
                            ("propellant [g]", sl_fuel_g, fuel_g, args.tol_fuel)):
        scale = np.maximum(np.abs(b), 1e-12)
        rel = float(np.max(np.abs(a - b) / scale))
        flag = "ok" if rel <= tol else "FAIL"
        print(f"  {name:<22}{np.mean(a):>14.4f}{np.mean(b):>14.4f}{rel:>16.2e}  {flag}")
        if rel > tol:
            print(f"      (tolerance {tol:g})")
            bad = np.where(np.abs(a - b) / scale > tol)[0][:5]
            for i in bad:
                print(f"      run {i}: Simulink {a[i]:.6f}  batch {b[i]:.6f}")

    print()
    print(f"  radius error  : Simulink max {np.max(sl_box_km):.4f} km, "
          f"batch max {np.max(box_km):.4f} km  (limit 5 km)")
    print(f"  violations    : Simulink {int(np.sum(sl_box_km > 5.0))}/{n}, "
          f"batch {int(np.sum(box_km > 5.0))}/{n}")
    print(f"  reached track : Simulink {int(np.sum(sl['reached']))}/{n}")
    print(f"  propellant    : Simulink mean {np.mean(sl_fuel_g):.4f} g, "
          f"batch mean {np.mean(fuel_g):.4f} g")

    ok = True
    for a, b, tol in ((sl_box_km, box_km, args.tol_rad), (sl_fuel_g, fuel_g, args.tol_fuel)):
        scale = np.maximum(np.abs(b), 1e-12)
        if float(np.max(np.abs(a - b) / scale)) > tol:
            ok = False
    print()
    print("  PASS" if ok else "  FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
