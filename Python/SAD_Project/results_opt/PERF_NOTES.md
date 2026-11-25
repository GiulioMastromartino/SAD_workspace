# Kernel performance notes (2026-11-25)

Profile of the heaviest configuration (two heads fused, 0.2 s cadence, 4-member
bank, catalogue tracker) via `BatchParams.timing`, 57 187 steps per run:

| slot | before | share | µs/call |
|---|---|---|---|
| `qraukf_step` | 447 ms | 52 % | 1.07 |
| `startracker_step` (catalogue) | 273 ms | 32 % | 2.33 |
| `dynamics_step` | 39 ms | 5 % | 0.69 |
| sun / allocator / thruster / PD | ~25 ms | 3 % | |
| loop overhead | ~80 ms | 9 % | |

84 % is the filter and the sensor.  Calls per run: 417 k filter steps
(57 k steps x 7.3 filters) and 116 k sensor frames (57 k x 2 heads).

## Applied

- **Small-angle series in the QRAUKF quaternion helpers** (`quat_from_rotvec`,
  `quat_to_rotvec_impl`).  Each filter step ran ~40 sin/cos/atan2 calls for
  sigma-point rotations of ~1e-3 rad, where the series is exact to 1e-13.
  Larger rotations (the settle slew) keep the transcendental path.
  Result: `qraukf_step` 1.07 -> 0.80 µs (-25 %), fused run 803 -> 682 ms
  (-15 %), production 1 s run 205 -> 190 ms.  Attitude output differs by
  1e-7 deg (3e-4 arcsec); the tracker output is bit-identical; all gates pass.
- **`QraUkfParams::store_nees`** (default true): the bank's extra members skip
  the posterior copy.  Measured neutral, kept for correctness of intent (only
  the reported filter stores NEES).
- **`SAD_NATIVE`** CMake option, default OFF: `-march=native -ffp-contract=off`
  measured 2-4 % *slower* on the M-series host and shifts results by 1e-8 deg
  (vectorised dot-product order).

## Tried and rejected

- **Spatial index over the 1500-star catalogue** (cells by z/longitude,
  bit-identical selection): 3.48 µs/frame against 2.33 for the linear scan.
  The scan is not the cost -- the per-star noise generation (33 normals per
  frame) and the Wahba solve are.
- Reducing the bank: at the two-head design point one fused filter is 42 %
  faster (461 vs 793 ms) with equal-or-better mission error (88 vs 98"), so the
  bank is only worth its cost for the one-head configuration (quiet 1149 vs
  1264").

## Remaining lever

Structure-of-arrays over the bank members: the four members step on identical
inputs and differ only in parameters, so their 6-state updates can run in
parallel lanes (NEON has 4 doubles).  Estimated 2-3x on `qraukf_step`, i.e.
~150-200 ms of the 682, but it is a rewrite of the validated filter maths.
