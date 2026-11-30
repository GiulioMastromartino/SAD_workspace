# Gyro-assisted star-tracker bias calibration inside nadir sections

Status: **design + real 14-block feasibility run, completed**.  Companion to
[`BIAS_NIS_LAW.md`](BIAS_NIS_LAW.md): the NIS window cannot separate the
body-frame bias from the attitude gauge; a deliberate calibration maneuver
can, because it changes the geometry.

The key frame point
-------------------
The additive tracker bias is a **body-frame** rotation applied on the right,

```
q_meas(t) = q_true(t) (x) exp(-b).
```

The right relative rotation in the **body frame** is

```
A_meas = q_meas(k)^-1 (x) q_meas(k+1)
       = exp(b) (x) B (x) exp(-b),
B      = q_true(k)^-1 (x) q_true(k+1)   (the gyro's body-frame rotation).
```

The bias conjugates `B`: a component parallel to the slew axis commutes and is
invisible; two non-parallel axes observe all three components.  This is the
AX = XB / hand-eye structure with `X = exp(b)`.  The **inertial-frame** relative
rotation `q_meas(k+1) q_meas(k)^-1` is the dual: the additive bias cancels
there exactly, and a sensor-to-body mounting error is what conjugates it.  The
gyro is a body-frame sensor, so the body-frame comparison is the right one for
the filter's additive `bias_body`.

A numerical check with a 10" bias and the baseline 90 deg sequence gives

| relative rotation | shift for a 10" bias |
| --- | ---: |
| body frame | **14.14"** |
| inertial frame | 7.8e-11" (numerical zero) |

The body-frame shift depends on the axis sequence and the bias direction: the
first block of the 14-block schedule (a different order/sign variant chosen
for Sun/Earth clearance) gives 3.79" for the same 10" x bias, still nonzero;
the inertial-frame shift is zero in both.  The rank and the stacked fit are
what matter, not the single-block magnitude.

This is the gauge seen from the NIS window: the inertial-frame statistics are
blind.  The body-frame maneuver is not.

## 1. Maneuver designed inside the nadir sections

Baseline sequence for one block (closed, starts and ends at nadir):

```
hold nadir 30 s
+90 deg about body x, hold 30 s
-90 deg about body y, hold 30 s
+90 deg about body z, hold 30 s
-90 deg about body z, hold 30 s
+90 deg about body y, hold 30 s
-90 deg about body x, hold 30 s  (= nadir)
```

The slew is a smooth cosine-like profile over 60 s (peak 2.25 deg/s, below the
tracker's 3 deg/s rate cap); the hold is 30 s, enough for the 10 s tracker
acquisition and a clean fix.  One block is **570 s (9.5 min)**, seven holds.
For the multi-block schedule the closed three-axis sequence is chosen per
start from the 48 order/sign variants (always all three axes, both signs) to
keep the head-1 boresight clear of the Earth and Sun; every variant has the
same rank-3 observability.

The 14-block schedule found by `--blocks 14 --schedule-only`:

| # | start [s] | min Earth clearance | min Sun angle |
| ---: | ---: | ---: | ---: |
| 1 | 600 | 61.9 deg | 73.2 deg |
| 2 | 1200 | 61.9 | 103.2 |
| 3 | 2640 | 53.9 | 120.0 |
| 4 | 3240 | 62.0 | 101.7 |
| 5 | 3840 | 61.9 | 68.9 |
| 6 | 4440 | 57.3 | 42.7 |
| 7 | 5040 | 39.5 | 31.0 |
| 8 | 5640 | 57.2 | 41.7 |
| 9 | 6240 | 61.9 | 69.6 |
| 10 | 6840 | 61.9 | 99.7 |
| 11 | 8400 | 62.0 | 128.8 |
| 12 | 9000 | 62.0 | 99.3 |
| 13 | 9600 | 61.9 | 66.2 |
| 14 | 10200 | 57.3 | 41.1 |

All 14 blocks are in nadir-only sections (`point_vis = 0`), start and end at
nadir, and keep the head-1 tracker clear of the Earth (> 39.5 deg) and Sun
(> 31.0 deg) at every hold.  Total maneuver time is **14 x 570 s = 7980 s
(2.2 h)**, spread over the track phase; the last block ends at 10770 s.
Head 2 (100 deg, 180 deg) points at the Earth during the y/z holds and is not
used.  A continuous 2-cycle block from 2802.7 fails the Earth keep-out
(9.7 deg), so the repeat/average is done as separated one-cycle blocks.

## 2. Estimator

For each hold pair, form `A_meas` and the gyro `B_meas` (integrated body rate
over the slew).  With `b` in arcsec, linearise at `b = 0`:

```
rA = rB + J b,     J_j = d/db_j rv(exp(b_j) B exp(-b_j))|_0
```

Stack the six pairs of every block and solve the 3-parameter least squares.
The stacked `J` has rank **3**; the singular values are `2*angle` per block
(3.14 at 90 deg, 2.09 at 60 deg, 0.70 at 20 deg), and grow as `sqrt(N_blocks)`
when blocks are stacked.  A single-axis rotation is rank 2 (the component
along the axis is invisible).

The estimated parameter is the additive body-frame `bias_body`; the mounting
`q_sb` cancels in `A_meas`, so it is not estimated here (it would be the
inertial-frame dual).

## 3. Real 14-block Monte Carlo (no extrapolation)

Synthetic sensors: star tracker 10" per frame per axis, 10 frames averaged per
hold (3.2" after averaging); gyro white ARW; truth bias uniform ±10" per axis.
**50 realisations** with all 14 real blocks (different starts and sequences),
using the first N blocks of the same run to get the N-block curve.

| blocks stacked | bias error norm median | RMS |
| ---: | ---: | ---: |
| 1 | 37.76" | 42.85" |
| 2 | 26.39" | 29.92" |
| 4 | 19.48" | 22.49" |
| 7 | 14.43" | 15.89" |
| **14** | **11.24"** | **12.08"** |

At 14 blocks the estimate is really ~11.2" per axis, not the 10.1" the
1/sqrt(N) extrapolation predicted.  The difference is the per-block geometry
and sequence variation (the single-block error is 37.8", so 37.8/sqrt(14) =
10.1"; the real schedule pays ~1" for its varied axes and margins).  The
per-axis RMS at 14 blocks is 7.45 / 6.70 / 6.75".

Other sensor points:

| case | gyro ARW | blocks | bias error norm, median |
| --- | ---: | ---: | ---: |
| star tracker only | 0 | 1 | **2.7"** |
| Safran-class | 9 as/sqrt(s) | 1 | 37.8" |
| Safran-class | 9 | 14 (real) | **11.2"** |
| Safran-class + 0.3 as/s bias | 9 | 1 | 36.0" |
| better gyro | 1 as/sqrt(s) | 1 | **4.7"** |

The angle sweep at one block (ARW 9) is approximately 108" at 30 deg, 54" at
60 deg, 41" at 90 deg.  The gyro ARW, not the star tracker, is the limiting
term: the integrated angle noise over a 60 s slew is 9*sqrt(60) ~ 70", which
appears as ~45" of axis tilt; the 10" bias gives ~16" of axis signal.

![Real multi-block error versus number of blocks](/Users/giuliomastromartino/.t3/worktrees/Project/feat-bias-nis-search-705a36b32c417f45/Python/SAD_Project/results_diagnostics/gyro_bias_calibration_14blocks_fig2_error_vs_blocks.png)

![Estimated versus true bias, 14 real blocks](/Users/giuliomastromartino/.t3/worktrees/Project/feat-bias-nis-search-705a36b32c417f45/Python/SAD_Project/results_diagnostics/gyro_bias_calibration_14blocks_fig3_scatter.png)

The 14-block scatter now tracks the truth; the remaining width is the gyro
ARW.  One block cannot resolve a 10" bias; 14 blocks land at 11.2", i.e. at
the level of the 10" prior, not decisively below it.  Going below 10" needs a
further run with more blocks (or a lower-noise gyro); the present 14-block
data do not identify the exact block count.

### 3.1 DMU41-02 high-performance IMU

The DMU41-02 datasheet (Report/References/DMU41_02_High-Performance-
Inertial-Measurement-Unit_en.pdf) gives

| quantity | typical | max | used here |
| --- | ---: | ---: | --- |
| random walk | 0.02 deg/sqrt(h) | 0.04 | **1.2 as/sqrt(s)** / 2.4 |
| bias instability | 0.1 deg/h | 0.2 | not modelled (small) |
| turn-on bias | 7 deg/h | 20 deg/h | **7 as/s** / 20 as/s |
| noise (wideband, 100 Hz) | 0.05 deg/s rms | 0.1 | not used as ARW |

`1 deg/sqrt(h) = 60 as/sqrt(s)` and `1 deg/h = 1 as/s`.  The constant bias is
included in the synthetic rate; the 7/20 as/s turn-on bias did not degrade the
body-frame fit (the ± sequence and the stacked fit absorb/cancel it).  The
bias-instability floor (0.1 deg/h) is slower and smaller than the ARW over a
570 s block and is not modelled.

Real 14-block schedule, 50 MC, same star tracker noise (10"/frame):

| blocks | DMU41-02 typical (1.2 as/sqrt(s)) | DMU41-02 max (2.4 as/sqrt(s)) |
| ---: | ---: | ---: |
| 1 | **6.08"** median / 6.50" RMS | **10.38"** / 11.81" |
| 2 | **4.03"** / 4.78" | **7.08"** / 8.41" |
| 4 | **3.16"** / 3.41" | 5.48" / 6.20" |
| 7 | **1.99"** / 2.35" | 3.92" / 4.32" |
| 14 | **1.57"** / 1.87" | 3.03" / 3.37" |

**Blocks needed for the 10" prior: 1 typical, 2 max.**  The 1-block time is
570 s (9.5 min); the 2-block time is 19 min.  Other thresholds from the real
run:

| target | DMU41-02 typical | DMU41-02 max |
| --- | ---: | ---: |
| < 10" | **1 block** (6.08") | **2 blocks** (7.08") |
| < 5" | **2 blocks** (4.03") | **7 blocks** (3.92"; 4 = 5.48") |
| < 3" | 4 blocks = 3.16" (just above); 7 = 1.99" | 14 blocks = 3.03" (not reached) |
| < 2" | **7 blocks** (1.99") | not reached at 14 (3.03") |

The <5" and <3" rows are the real prefix values; where the threshold falls
between two measured prefixes, the exact block count is not claimed without a
further run.  The typical DMU41-02 reaches the 10" prior in **one 9.5-min
block**; the worst-case unit needs two.

![DMU41-02 multi-block error](/Users/giuliomastromartino/.t3/worktrees/Project/feat-bias-nis-search-705a36b32c417f45/Python/SAD_Project/results_diagnostics/gyro_bias_calibration_dmu41_14blocks_fig2_error_vs_blocks.png)

![DMU41-02 estimated versus true bias, 14 blocks](/Users/giuliomastromartino/.t3/worktrees/Project/feat-bias-nis-search-705a36b32c417f45/Python/SAD_Project/results_diagnostics/gyro_bias_calibration_dmu41_14blocks_fig3_scatter.png)

The DMU41-02 shifts the limiting sensor back toward the star tracker: at
14 blocks the typical error is 1.57", below the 2.7" one-block star-tracker
floor, because the 14 blocks average the frame noise.  The gyro no longer
dominates the typical case.

## 4. What this means

* **The body-frame calibration works structurally** — rank 3, full
  observability with the three-axis sequence, signal linear in angle, and a
  clean inertial-frame null.  This is the correct attack surface for the
  additive bias that the filter carries.
* **It fits the current nadir sections** — 14 valid one-cycle blocks at the
  starts above, each 570 s, all head-1 holds clear of Earth/Sun, no ground
  pass, returning to nadir after every block.  Total 2.2 h of maneuver time.
* **The real 14-block result is 11.2" per axis**, not an extrapolated 10.1".
  It is close to the 10" prior but not better; a further run with more blocks,
  or a lower-noise gyro, is the route below 10".  The star-tracker noise alone
  would allow 2.7"; the gyro ARW is the sensor to improve.
* **With the DMU41-02 typical unit the 10" prior is reached in one block**
  (6.08" median, 9.5 min); the max unit needs two blocks (7.08").  The
  DMU41-02 is the configuration that makes the maneuver worthwhile.
* **It is not a NIS trick.**  The calibration uses the tracker/gyro relative
  rotations directly; the NIS window remains gauge-limited.  The two are
  complementary: the maneuver gives an absolute bias estimate, the NIS/vs-error
  law describes why a stationary window cannot.

## 5. Caveats

* The maneuver is a prescribed attitude trajectory; closed-loop guidance,
  thruster authority, slew settling and the pointing-KPI exemption are not
  simulated here.  A 90 deg slew at 2.25 deg/s peak is within the initial-slew
  authority and the tracker rate cap, but it deliberately leaves nadir and
  needs a calibration budget.  The next step is to inject the target
  quaternions into the track guidance and re-run the closed loop.
* The blocks are scheduled from the seed-700001 nominal orbit/attitude; the
  Sun angle is the tight constraint at some starts (31.0 deg at block 7).  Use
  `--blocks 14 --schedule-only` to recompute the valid starts for another
  orbit/season/seed.
* The synthetic sensor noise is white star-tracker noise and white gyro ARW.
  The DMU41-02 profile uses the 0.02 deg/sqrt(h) random walk (1.2 as/sqrt(s))
  and the 7 deg/h turn-on bias (7 as/s); the 0.1 deg/h bias instability and
  the 0.05 deg/s rms wideband noise are not modelled.  The bias instability
  over a 570 s block is much smaller than the ARW; a full flight model should
  add it and the scale-factor/axis errors.  The Safran 0.3 as/s constant-bias
  test is only a first check.
* The additive bias is body-frame.  If the physical error is a sensor-to-body
  mounting/boresight frame (the X in AX=XB), the inertial-frame relative
  rotation is the sensitive one and the body-frame fit is blind; the
  `frame_check` in the JSON shows the dual.  Choose the frame that matches the
  physical error.
* The 50-realisation median has a standard error of roughly 1.5-2" in the
  Safran 14-block row; the DMU41 rows are tighter (0.3-1").  The 11.2" vs 10"
  Safran distinction is at the edge of the Monte Carlo resolution, but the
  DMU41 6.1" vs 10" one-block conclusion is clear, and the per-block trends
  (Safran 37.8 -> 26.4 -> 19.5 -> 14.4 -> 11.2; DMU41 6.1 -> 4.0 -> 3.2 ->
  2.0 -> 1.6) are clear.

## 6. Reproduction

From `Python/`:

```bash
# 14-block schedule/visibility table
../Python/env/bin/python -m SAD_Project.diagnostics.gyro_bias_calibration \
    --blocks 14 --schedule-only \
    --out-prefix SAD_Project/results_diagnostics/gyro_bias_calibration_schedule

# real 14-block Monte Carlo (50 realisations, ~3.5 min)
../Python/env/bin/python -m SAD_Project.diagnostics.gyro_bias_calibration \
    --blocks 14 --mc 50 --st-sigma-as 10 --arw-as-sqrt-s 9 \
    --out-prefix SAD_Project/results_diagnostics/gyro_bias_calibration_14blocks

# DMU41-02 typical (1.2 as/sqrt(s), 7 as/s)
../Python/env/bin/python -m SAD_Project.diagnostics.gyro_bias_calibration \
    --blocks 14 --mc 50 --gyro dmu41 \
    --out-prefix SAD_Project/results_diagnostics/gyro_bias_calibration_dmu41_14blocks

# DMU41-02 max (2.4 as/sqrt(s), 20 as/s)
../Python/env/bin/python -m SAD_Project.diagnostics.gyro_bias_calibration \
    --blocks 14 --mc 50 --gyro dmu41_max --no-plots \
    --out-prefix SAD_Project/results_diagnostics/gyro_bias_calibration_dmu41max_14blocks

# single-block angle/noise trade (optional)
../Python/env/bin/python -m SAD_Project.diagnostics.gyro_bias_calibration \
    --cycles 1 --angle 90 --mc 100 --st-sigma-as 10 --arw-as-sqrt-s 9 \
    --out-prefix SAD_Project/results_diagnostics/gyro_bias_calibration_1block
```

The script writes `<prefix>.json` (schedule, visibility, frame check, MC
statistics by block count) and PNGs (timeline, error vs blocks, estimate vs
truth).  The PNGs are generated artifacts and are not committed (branch
policy).

## 7. Files

* `diagnostics/gyro_bias_calibration.py` — schedule search, visibility,
  synthetic sensors, body-frame estimator, multi-block Monte Carlo, plots.
* `results_diagnostics/gyro_bias_calibration_schedule.json` — the 14 valid
  block starts, per-block sequences and margins.
* `results_diagnostics/gyro_bias_calibration_14blocks.json` — the real
  multi-block MC, `mc_by_blocks` 1/2/4/7/14, frame check and schedule.
* `results_diagnostics/gyro_bias_calibration_1block.json` — the one-block
  noise/frame baseline.
* `results_diagnostics/gyro_bias_calibration_arw1.json` — the better-gyro
  one-block point.
* `results_diagnostics/gyro_bias_calibration_dmu41_14blocks.json` — the real
  DMU41-02 typical multi-block run.
* `results_diagnostics/gyro_bias_calibration_dmu41max_14blocks.json` — the
  DMU41-02 max-spec bracket.
* `docs/BIAS_NIS_LAW.md` / `docs/BIAS_NIS_SEARCH.md` — why the stationary
  NIS window cannot do this.