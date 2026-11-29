# Gyro-assisted star-tracker bias calibration inside a nadir section

Status: **design + feasibility, completed**.  Companion to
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
exactly there, and a sensor-to-body mounting error is what conjugates it.  The
gyro is a body-frame sensor, so the body-frame comparison is the right one for
the filter's additive `bias_body`.

A numerical check with a 10" bias and the 90 deg sequence gives

| relative rotation | shift for a 10" bias |
| --- | ---: |
| body frame | **14.14"** |
| inertial frame | 7.8e-11" (numerical zero) |

This is the gauge seen from the NIS window: the inertial-frame statistics are
blind.  The body-frame maneuver is not.

## 1. Maneuver designed inside the nadir sections

Sequence per block (closed, starts and ends at nadir):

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
Head 1 (mount 53.5 deg, 145 deg) is used; head 2 (100 deg, 180 deg) points at
the Earth during the y/z holds and is not used.

Valid block starts in the current nadir-only sections (track phase, seed
700001 geometry, checked from the nominal orbit and Sun ephemeris):

| block start [s] | duration [s] | min Earth-limb clearance | min Sun angle | head 1 |
| ---: | ---: | ---: | ---: | --- |
| 2802.7 | 570 | 39.8 deg | 124.9 deg | OK |
| 3402.7 | 570 | 39.8 deg | 93.3 deg | OK |
| 4002.7 | 570 | 39.7 deg | 59.9 deg | OK |
| 5802.7 | 570 | 39.6 deg | 40.0 deg | OK |

All four blocks fit between ground-target passes (`point_vis = 0` in these
sections), start and end at nadir, and total 2280 s (38 min) of maneuver time
spread over the mission.  A **continuous 2-cycle block** (1110 s) from 2802.7
fails the Earth keep-out (9.7 deg clearance), so the repeat/average must be
done as separated one-cycle blocks, not one long continuous slew train.

## 2. Estimator

For each hold pair, form `A_meas` and the gyro `B_meas` (integrated body rate
over the slew).  With `b` in arcsec, linearise at `b = 0`:

```
rA = rB + J b,     J_j = d/db_j rv(exp(b_j) B exp(-b_j))|_0
```

Stack the six pairs of a block and solve the 3-parameter least squares.  The
stacked `J` has rank **3**; the singular values are `2*angle` (3.14 at 90 deg,
2.09 at 60 deg, 0.70 at 20 deg), i.e. the calibration signal grows linearly
with the slew angle.  A 90 deg block and a 60 deg block are both full rank; a
single-axis rotation is rank 2 (the component along the axis is invisible).

The estimated parameter is the additive body-frame `bias_body`; the mounting
`q_sb` cancels in `A_meas`, so it is not estimated here (it would be the
inertial-frame dual).

## 3. Monte Carlo noise budget

Synthetic sensors: star tracker 10" per frame per axis, 10 frames averaged per
hold (3.2" after averaging); gyro white ARW in as/sqrt(s), plus an optional
constant bias.  Truth bias uniform ±10" per axis.  100 realisations per row.

| case | gyro ARW | blocks averaged | bias error norm, median | axis RMS |
| --- | ---: | ---: | ---: | ---: |
| star tracker only | 0 | 1 | **2.7"** | - |
| Safran-class | 9 as/sqrt(s) | 1 | **37.8"** | 26.1 / 22.5 / 25.3" |
| Safran-class | 9 | 2 (equivalent) | 25.9" | - |
| Safran-class | 9 | 4 (equivalent) | 19.2" | - |
| Safran-class | 9 | 14 (extrapolated 1/sqrt(N)) | ~10.1" | - |
| better gyro | 1 as/sqrt(s) | 1 | **4.7"** | 3.5 / 2.8 / 3.3" |
| Safran-class + 0.3 as/s bias | 9 | 1 | 36.0" | - |

The angle sweep at one block (ARW 9) is approximately 108" at 30 deg, 54" at
60 deg, 41" at 90 deg: the signal scales with angle, and a 30 deg block is not
worth using.  The gyro ARW, not the star tracker, is the limiting term: the
integrated angle noise over a 60 s slew is 9*sqrt(60) ~ 70", which appears as
~45" of axis tilt; the 10" bias gives ~16" of axis signal.  Averaging four
blocks brings the random error to ~19"; about fourteen blocks (or a gyro with
1 as/sqrt(s)) are needed to reach the 10" prior.

Constant gyro bias is not a first-order problem here: 0.3 as/s (~0.3 deg/h)
changes the median from 37.8" to 36.0", because the ± symmetric sequence and
the fit average the sign-dependent contribution.  A full flight calibration
should still fit the three gyro-bias components jointly.

## 4. What this means

* **The body-frame calibration works structurally** — rank 3, full observability
  with the three-axis sequence, signal linear in angle, and a clear null for the
  inertial-frame comparison.  This is the correct attack surface for the
  additive bias that the filter carries.
* **It fits the current nadir sections** — four valid one-cycle blocks at
  2802.7/3402.7/4002.7/5802.7 s, each 570 s, all head-1 holds > 39.6 deg Earth
  clearance and > 40 deg Sun angle, no ground pass.  The spacecraft returns to
  nadir after each block.
* **It is gyro-ARW limited.**  One 9.5 min block gives ~38" per axis; four
  blocks ~19"; the 10" prior is only reached after ~14 blocks (~2.2 h of
  maneuver time, spread across many nadir sections) or with a ~9x lower-noise
  gyro.  The star-tracker noise alone would allow 2.7", so the gyro is the
  sensor to improve.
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
  Sun angle is the tight constraint at some starts.  Use `--schedule-only` to
  recompute the valid starts for another orbit/season/seed.
* The synthetic sensor noise is white star-tracker noise and white gyro ARW.
  The Safran model also has bias instability, scale factor and axis
  misalignment; the 0.3 as/s constant-bias test is only a first check.
* The additive bias is body-frame.  If the physical error is a sensor-to-body
  mounting/boresight frame (the X in AX=XB), the inertial-frame relative
  rotation is the sensitive one and the body-frame fit is blind; the
  `frame_check` in the JSON shows the dual.  Choose the frame that matches the
  physical error.
* The 2/4/14 "blocks" in the noise table are equivalent independent one-cycle
  blocks (the error scales 1/sqrt(N)); a continuous 2-cycle block fails the
  Earth keep-out and must not be flown as one long sequence.

## 6. Reproduction

From `Python/`:

```bash
# schedule/visibility table for the four valid one-cycle blocks
../Python/env/bin/python -m SAD_Project.diagnostics.gyro_bias_calibration \
    --schedule-only \
    --schedule-starts 2802.74,3402.74,4002.74,5802.74 \
    --out-prefix SAD_Project/results_diagnostics/gyro_bias_calibration_schedule

# one block, Safran-class ARW, 100 Monte Carlo realisations
../Python/env/bin/python -m SAD_Project.diagnostics.gyro_bias_calibration \
    --cycles 1 --angle 90 --mc 100 --st-sigma-as 10 --arw-as-sqrt-s 9 \
    --out-prefix SAD_Project/results_diagnostics/gyro_bias_calibration_1block

# better-gyro variant for the sensor trade
../Python/env/bin/python -m SAD_Project.diagnostics.gyro_bias_calibration \
    --cycles 1 --angle 90 --mc 50 --st-sigma-as 10 --arw-as-sqrt-s 1 \
    --out-prefix SAD_Project/results_diagnostics/gyro_bias_calibration_arw1
```

The script writes `<prefix>.json` (maneuver, visibility, frame check, MC
statistics) and three PNGs (timeline/visibility, error vs angle, estimate vs
truth).  The PNGs and the equivalent-block `.npz`-style data are generated
artifacts and are not committed (branch policy).

## 7. Files

* `diagnostics/gyro_bias_calibration.py` — schedule, visibility, synthetic
  sensors, body-frame estimator, Monte Carlo, plots.
* `results_diagnostics/gyro_bias_calibration_schedule.json` — the four valid
  block starts and their Earth/Sun margins.
* `results_diagnostics/gyro_bias_calibration_1block.json` — one-block
  Safran-class MC and the frame check.
* `results_diagnostics/gyro_bias_calibration_arw1.json` — one-block
  better-gyro MC.
* `results_diagnostics/gyro_bias_calibration_2blocks.json` /
  `..._4blocks.json` — the equivalent-block error scaling.  Their
  `maneuver.visibility_ok` is false because they simulate the cycles
  continuously; the flight schedule is the four separated blocks in the
  schedule JSON, not a continuous 2/4-cycle slew train.
* `docs/BIAS_NIS_LAW.md` / `docs/BIAS_NIS_SEARCH.md` — why the stationary
  NIS window cannot do this.