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

## 2026-11-25 (worktree feature/qraukf-soa): the members that are never published

The schedule resolves its four bands to members by index, and in the adopted
vectors only two members are ever *published* (`bank_pub`: 86 % member 0,
14 % the coast member; members 1-2 at 0.0 %).  Stepping a member that is never
published is pure cost, so the bank was rebuilt with exactly the two active
parameter sets -- member 1 takes the old coast member's parameters:

| configuration | ms/run | quiet error | mission RMS |
|---|---|---|---|
| two heads 0.2 s, 4 members | 690 | 62.0 +- 0.2" | 98.4" |
| **two heads 0.2 s, 2 members {m0,m3}** | **531 (-23 %)** | **61.9 +- 0.2"** | **90.8"** |
| one head 1.0 s, 4 members | 192 | 1148.8" | 1551.2" |
| **one head 1.0 s, 2 members {m0,m3}** | **173 (-10 %)** | **1148.8"** | **1551.0"** |

Identical accuracy on the production metric, better on the two-head metric, for
a fifth to a quarter of the runtime.

## Why not the 4-lane SoA rewrite

Two reasons, both measured:

1. **The gain is already taken.**  The filter cost is dominated by the *number
   of member steps* (7.3 calls per step at the two-head point), and dropping the
   two published-never members removes 40 % of them.  A lane-parallel rewrite of
   the remaining two members would optimise what is left.
2. **NEON gives two double lanes, not four.**  The elementwise share of the
   filter is ~50 %, so the ceiling for a 4-lane-aligned rewrite is ~1.3-1.5x, in
   exchange for rewriting the validated UKF maths.  Not a good trade.

Vectors: `bank_current_2m.json` (production) and `bank_two_head_2m.json`
(two-head design point).  The four-member vectors are kept for the record.
