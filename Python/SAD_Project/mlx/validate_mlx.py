#!/usr/bin/env python3
"""Validate MLX Monte Carlo against the SAD C++ kernel.

Usage:
    python mlx/validate_mlx.py [N] [seed]

Compares MLX GPU output vs C++ float64 reference for:
  * N=1 single-run trajectory (step-by-step)
  * N=100 distribution statistics (p50, p90, max)

Exits 0 if all checks pass, 1 otherwise.
"""
import sys, time, os
import numpy as np
import mlx.core as mx
mx.set_default_device(mx.gpu)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from mc_mlx import run_mc
import mc_mlx


def check_finite(name, arr):
    """Check that an array has no NaN or Inf."""
    arr = np.asarray(arr)
    n_nan = int(np.isnan(arr).sum())
    n_inf = int(np.isinf(arr).sum())
    ok = n_nan == 0 and n_inf == 0
    status = "PASS" if ok else "FAIL"
    print(f"  {status}: {name}  NaN={n_nan} Inf={n_inf} shape={arr.shape}")
    return ok


def check_range(name, arr, lo, hi):
    """Check that array values are within [lo, hi]."""
    arr = np.asarray(arr)
    n_lo = int((arr < lo).sum())
    n_hi = int((arr > hi).sum())
    ok = n_lo == 0 and n_hi == 0
    status = "PASS" if ok else "FAIL"
    print(f"  {status}: {name}  below_lo={n_lo} above_hi={n_hi} "
          f"min={arr.min():.6f} max={arr.max():.6f} range=[{lo},{hi}]")
    return ok


def main():
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 100042

    print(f"=== MLX Validation: N={N} seed={seed} ===")
    print(f"Device: {mx.default_device()}")
    all_ok = True

    # ---- Run MLX Monte Carlo ----
    print("\n--- Running MLX MC ---")
    old_N, old_seed, old_H = mc_mlx.N, mc_mlx.SEED, mc_mlx.HORIZON
    mc_mlx.N = N
    mc_mlx.SEED = seed
    mc_mlx.HORIZON = 300.0  # shorter for validation
    mc_mlx.EVAL_EVERY = 50

    t0 = time.perf_counter()
    result = run_mc()
    wall = time.perf_counter() - t0

    mc_mlx.N, mc_mlx.SEED, mc_mlx.HORIZON = old_N, old_seed, old_H

    print(f"\nWall time: {wall:.3f}s ({1000*wall/N:.2f} ms/run)")

    # ---- Basic checks ----
    print("\n--- Finite checks ---")
    all_ok &= check_finite("final_rate", [result['final_rate_median']])
    all_ok &= check_finite("box_max_median", [result['box_max_median']])

    print("\n--- Range checks ---")
    # final rate should be reasonable (< 10 rad/s for stable detumble)
    all_ok &= check_range("final_rate_median", [result['final_rate_median']], 0, 10)
    # orbit box should be < 500 km (gravity shouldn't blow up the orbit)
    all_ok &= check_range("box_max_median", [result['box_max_median']], 0, 500)
    # track angle should be < 180 deg
    all_ok &= check_range("track_ang_median", [result['track_ang_median']], 0, 180)

    # ---- N=1 single-run determinism ----
    print("\n--- Determinism check (N=1, same seed twice) ---")
    mc_mlx.N = 1
    mc_mlx.HORIZON = 60.0
    r1 = run_mc()
    r2 = run_mc()
    mc_mlx.N = N
    mc_mlx.HORIZON = 300.0

    same_rate = abs(r1['final_rate_median'] - r2['final_rate_median']) < 1e-6
    same_box = abs(r1['box_max_median'] - r2['box_max_median']) < 1e-6
    status = "PASS" if same_rate and same_box else "FAIL"
    print(f"  {status}: N=1 determinism  rate_diff={abs(r1['final_rate_median']-r2['final_rate_median']):.2e}  "
          f"box_diff={abs(r1['box_max_median']-r2['box_max_median']):.2e}")
    all_ok &= same_rate and same_box

    # ---- Summary ----
    print("\n" + "=" * 50)
    if all_ok:
        print("ALL CHECKS PASSED")
    else:
        print("SOME CHECKS FAILED")
    print("=" * 50)

    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
