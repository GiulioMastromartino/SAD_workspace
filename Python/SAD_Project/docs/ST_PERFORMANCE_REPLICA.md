# Star-tracker v3 replica: revalidation and the kernel-timing A/B

Status: **v3 validated on the two-head / IMU-v2 design point; one
finite-sample caveat on the per-head differential.  The fresh-seed fallback
was a real bug and is fixed.**  Companion to
[`MANEUVER_CALIBRATION_GAUGE.md`](MANEUVER_CALIBRATION_GAUGE.md) (the
calibration manoeuvre) and `optimization/st_performance.py` (the replica
schema).

## 1. Configuration under test

The "two-head differential, no calibration manoeuvre" design point:

| item | value |
| --- | --- |
| vector | `results_opt/bank_result_bank4_twohead_v2.json` (4-member bank) |
| heads | two: primary cant 53.5 / azim 145, secondary cant 100 / azim 180 |
| filter | 12-state fused pair (`qraukf_n_st_heads = 2`) |
| IMU | `imu_model = 2` (DMU41-02) |
| cadence | `track_dt = 0.2 s` (5 Hz tracker frames) |
| manoeuvre | off (`maneuver_t0_s = maneuver_t2_s = 0`) |
| v2 sensor | `star_tracker_model = 2` (catalogue / Wahba) |
| v3 sensor | `star_tracker_model = 3` (calibrated performance replica) |

The replica parameters are the committed
`results_opt/st_performance_v2.json` (calibrated on seeds 7000-7005).

## 2. Revalidation

`diagnostics/st_v3_revalidate_timing.py --mode validate` runs v2 and v3
**paired on the same seeds** and reports, per metric, the v2 mean, the v3
mean, the paired difference, the standard error of that difference and the
**run-to-run MC sigma** of the v2 reference.  Two blocks:

* **in-sample** - the six calibration seeds 7000-7005;
* **out-of-sample** - fresh seeds 7100-7123 (24 runs).

"Inside MC sigma" below means `|delta| <= 1 x` the run-to-run spread of the
v2 metric.  The strict paired-SEM test (`|z| <= 2`) is also reported.

### 2.1 In-sample (seeds 7000-7005)

| metric | v2 | v3 | delta | SEM | z | MC sigma | d/sigma |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| frame median [" ] | 12.90 | 13.23 | +0.33 | 0.29 | 1.12 | 1.99 | 0.17 |
| frame RMS [" ] | 17.81 | 17.61 | -0.20 | 0.28 | -0.71 | 2.25 | 0.09 |
| frame sigma one-axis [" ] | 9.71 | 10.15 | +0.45 | 0.29 | 1.55 | 0.91 | 0.49 |
| bias norm [" ] | 5.35 | 5.48 | +0.13 | 0.07 | 1.92 | 2.86 | 0.05 |
| valid fraction [%] | 91.09 | 91.15 | +0.06 | 0.03 | 1.83 | 0.07 | 0.74 |
| max outage [s] | 21.33 | 21.37 | +0.03 | 0.06 | 0.54 | 0.08 | 0.41 |
| estimate track [deg] | 0.02037 | 0.02043 | +5.5e-5 | 7.7e-5 | 0.71 | 2.4e-4 | 0.23 |
| differential bias RMS [" ] | 1.58 | 1.61 | +0.02 | 0.02 | 0.97 | 0.35 | 0.07 |
| differential NIS / dof | 0.203 | 0.212 | +0.009 | 0.018 | 0.53 | - | - |

All physical metrics are inside one run-to-run sigma and inside two paired
SEM.  The differential NIS is a consistency statistic (its run-to-run spread
is tiny by construction); its paired SEM passes.

### 2.2 Out-of-sample (fresh seeds 7100-7123)

| metric | v2 | v3 | delta | SEM | z | MC sigma | d/sigma |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| frame median [" ] | 13.60 | 12.99 | -0.61 | 0.55 | -1.10 | 1.60 | 0.38 |
| frame RMS [" ] | 18.40 | 17.38 | -1.03 | 0.55 | -1.86 | 1.51 | 0.68 |
| frame sigma one-axis [" ] | 10.19 | 10.02 | -0.17 | 0.34 | -0.51 | 0.85 | 0.20 |
| bias norm [" ] | 6.61 | 6.00 | -0.61 | 0.63 | -0.97 | 2.03 | 0.30 |
| valid fraction [%] | 91.18 | 91.13 | -0.04 | 0.03 | -1.38 | 0.10 | 0.44 |
| max outage [s] | 21.31 | 21.30 | -0.01 | 0.01 | -1.00 | 0.04 | 0.20 |
| estimate track [deg] | 0.02038 | 0.02039 | +1.2e-5 | 4.6e-5 | 0.25 | 1.5e-4 | 0.08 |
| differential bias RMS [" ] | 1.21 | 1.52 | +0.31 | 0.11 | 2.75 | 0.54 | 0.57 |
| differential NIS / dof | 0.2037 | 0.2024 | -0.001 | 0.007 | -0.18 | - | - |

**Verdict:** every metric is inside one run-to-run MC sigma.  The one strict
SEM miss is the per-head differential bias: **+0.31" at 2.75 paired SEM**,
which is 0.57 of the run-to-run spread.  It comes from the finite calibration
set: the six secondary-head bias samples have mean norm 10.0" against the
uniform-draw value of ~8.7" (the fresh v2 block draws 9.0").  It is a
sample-size effect, not the fallback bug; a larger calibration set (30 seeds)
moves the sample mean to 9.6".  The mission-level estimate and pointing are
unaffected (delta 1.2e-5 deg).

### 2.3 The bug this exposed

The replica stores, per run, the frame-error **residual** `vec - bias`.  That
residual is not zero-mean: it is the remainder of *that run's* error after
*that run's* bias, so it carries a per-run offset of up to 17".  On the
calibration seeds v3 replays the matching bias and residual, so it reproduces
v2 exactly.  A **fresh seed** used to fall back to the *pooled* residuals
across all runs; the pool is heavier than any single run (median 15.5" vs
10.6-21.3" per run) and inflated the frame median by ~3.9".

Measured on seed 7100 with the old fallback vs the fix:

| construction | frame median [" ] |
| --- | ---: |
| pooled residual fallback (old) | 17.6 |
| bias + residual from the same run (fixed) | 12.1 |
| catalogue v2 | 12.5 |

The fix is in `cpp/sensors/sad_sensor_catalogue_startracker.cpp`:
`perf_run_index()` now hashes a fresh seed to a calibrated **run block**, and
`draw_perf_bias()` and `keyed_pick()` both use it, so the bias and the
residual always come from the same run.  In-sample behaviour is unchanged
(bit-identical for seeds 7000-7005).  `tests/test_st_performance.py` pins the
seed-7100 median below 15" (the pooled level is 17.6").

## 3. Kernel timing A/B

`--mode timing` runs v3 on 12 seeds (7000-7005 + 7100-7105) with
`BatchParams.timing = False` and `True`, on the same seeds.

* **Physics is identical**: `hist_q`, `hist_est_err_deg`, `hist_st_err1/2_deg`
  and `hist_point_raw_ang_deg` are array-equal, NaN-equal.  The timing
  registry is observation only.
* Wall clock: 48.5 s (timing on) vs 45.9 s (timing off) for 12 runs, i.e.
  **+5.7 %** for the instrumentation.
* Kernel: `batch_ms = 3827.8 ms/run` (timing on), 57186 steps/run.

| slot | ms/run | % of batch | calls |
| --- | ---: | ---: | ---: |
| `loop_iteration_total` (parent) | 3822.44 | 99.86 | 686244 |
| **`qraukf_step`** | **3566.51** | **93.17** | 4445673 |
| `dynamics_step` | 52.51 | 1.37 | 694056 |
| `startracker_step` | 15.16 | 0.40 | 1388112 |
| `sun_step` | 11.71 | 0.31 | 686244 |
| `thruster_step` | 9.29 | 0.24 | 686232 |
| `quatpd_step` | 2.26 | 0.06 | 686232 |
| `mission_step` | 1.43 | 0.04 | 686232 |

The 12-state (25 sigma-point) QRAUKF is **93 % of the kernel**; the star
tracker itself is 0.4 %, the plant 1.4 %.  The two-head design point is
filter-bound, so the head count and the 0.2 s cadence, not the sensor model,
set the runtime.

Two repeats agree to 1.6 % on `batch_ms` and to 0.0 % on the `qraukf_step`
share.  An earlier 6-run pass measured 4.72 s/run under host load with the
same shares; quote the shares, not the absolute milliseconds.

## 4. Reproduction

```bash
cd Python
PYTHONPATH=.:SAD_Project/python env/bin/python \
    -m SAD_Project.diagnostics.st_v3_revalidate_timing --mode both --fresh-runs 24

# v3 vs v2 only
PYTHONPATH=.:SAD_Project/python env/bin/python \
    -m SAD_Project.diagnostics.st_v3_revalidate_timing --mode validate

# timing only (12 runs)
PYTHONPATH=.:SAD_Project/python env/bin/python \
    -m SAD_Project.diagnostics.st_v3_revalidate_timing --mode timing --timing-runs 12

# regression
PYTHONPATH=.:SAD_Project/python env/bin/python -m pytest \
    SAD_Project/tests/test_st_performance.py -q
```

## 5. Files

* `diagnostics/st_v3_revalidate_timing.py` - the revalidation + timing A/B;
* `cpp/sensors/sad_sensor_catalogue_startracker.cpp` - the fresh-seed run
  pairing (the fix);
* `tests/test_st_performance.py` - the seed-7100 regression;
* `results_diagnostics/st_v3_revalidation_twohead_imu2.json` - the numbers
  above (per-run rows, pooled evidence, timing aggregate, two timing repeats).