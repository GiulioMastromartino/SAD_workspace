# Truth-free calibration maneuver: guidance, filter gauge and the sibling map

Status: **implemented and measured; negative result for the absolute common
mode**.  Companion to [`GYRO_BIAS_CALIBRATION.md`](GYRO_BIAS_CALIBRATION.md)
(maneuver design and the AX=XB fit) and
[`ST_BIAS_STATE_FIX_PLAN.md`](ST_BIAS_STATE_FIX_PLAN.md) (what the per-head
filter can and cannot observe).

## 1. What is flown

The 570 s block from the calibration study is now a guidance override in
`SingleRun` (`ScenarioSpec::maneuver_*`):

* at the first track step at/after `maneuver_t0_s`, capture the current
  desired attitude (the nadir/track reference) once;
* for the elapsed block time, form the closed body rotation
  `+x, -y, +z, -z, +y, -x`, 90 deg each over 60 s with the smoothstep rate
  profile `r(u) = 6u(1-u) angle/T` (peak 2.25 deg/s), with a 30 s still hold
  before, between and after the slews;
* `q_cmd = q_start (x) q_seq(t)`, applied after `mission_step` and after the
  external command hook; it replaces only the controller reference;
* the block ends after 570 s and the reference returns to nadir.  The
  estimator is untouched: it sees the star tracker and the IMU exactly as in
  the nominal mission.  `qraukf_seed_truth_t*` is zero in every run below.

The ordered product is used, not a sum of rotation vectors: at 90 deg the six
factors do not commute.  The pre-pass-2 start at 6840 s (block ends 7410 s)
was checked as well: no target visibility inside the block and the same
2.25 deg/s peak.  A t0 that does not fall on a track step is ignored rather
than started mid-sequence.

Fields (all default to the production "off" state):

| field | default | meaning |
| --- | ---: | --- |
| `maneuver_t0_s` | 0 | block start [s]; 0 = off |
| `maneuver_hold_s` | 30 | still hold [s] |
| `maneuver_slew_s` | 60 | per 90 deg slew [s] |
| `maneuver_angle_deg` | 90 | slew size [deg] |

They are exposed through `BatchParams` and pybind.  The map takes
`--maneuver-t0` (and `--gauge on|off`); the performance test takes
`--maneuver-t0`, `--gauge` and `--imu-model`.

## 2. Truth-free comparison (DMU41-02, two heads, roll 90, no seed)

`perf_calibrated_control.py`, seeds 7100-7102, `ctrl_use_est=True`,
`qraukf_seed_truth_t_s=0`, `imu_model=2`, `track_dt=0.2`, roll-avoid
90 deg @ 2 deg/s, block at 600 s.  "bias" is the final norm of
`st_bias_hat - est_st_bias_drawn` for head 1; "diff" is the observable
per-head differential RMS; "mean" is the norm of
`(b_hat[0]+b_hat[1])/2` (the drawn mean is 6.14").

| case | bias [" ] | diff [" ] | in-pass p50/p90 [" ] | quiet p50/rms [" ] | pass-2 r68/r95 [m] | mean estimate [" ] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| one head (9-state) | 6.95 | - | 5.9 / 11.7 | 11.7 / 16.0 | 159 / 2596 | 0.45 |
| 12-state, gauge on (production, no calibration) | 6.18 | 1.32 | 5.7 / 11.0 | 10.4 / 14.0 | 216 / 1716 | 0.00 |
| 12-state, gauge off (absolute retained) | 5.95 | 1.32 | 5.6 / 10.7 | 10.3 / 13.9 | 187 / 1880 | 0.45 |
| 12-state, truth seed at 1170 s (oracle) | 0.14 | 1.32 | 2.2 / 7.8 | 8.5 / 12.5 | 102 / 1004 | 6.15 |

The filter does what it can: the **differential** between the two heads is
estimated to 1.3" RMS, and disabling the gauge changes the head-1 bias by only
0.2" on average.  The **common mode** stays at its prior (0.0" with the gauge,
0.45" without it) against a drawn mean of 6.14".  Consequently the pointing
gain of the no-gauge row is within the run-to-run scatter (and the pass-2 r95
is slightly worse), while the oracle row gains because it resets the attitude
and both biases from truth.

This is the committed conclusion of `ST_BIAS_STATE_FIX_PLAN.md` section 2:
a constant body-frame tracker bias is a gauge direction of the
absolute-attitude filter.  A 3-axis maneuver makes the *relative* rotation
observable (the AX=XB fit), but the QRAUKF's per-head state cannot turn that
into an absolute bias without an independent attitude reference at the 10"
level.  The commanded nadir reference is not one: at the 0.2 s cadence its
control/attitude error is 10-20", which is the size of the bias being sought.
The no-gauge row is therefore an honest "absolute retained" test, not a
calibration; the oracle row is not a calibration either.

## 3. Figure

`optimization/pointing_map.py --maneuver-only` writes
`results_opt/fig_pointing_map_ground_log_maneuver_gauge_nogauge.png`
(copied to `Report/Figures/`):

* 6 runs, seeds 990000-990005, two heads, `imu_model=2`,
  `ctrl_predict=False`, roll 90 @ 2 deg/s, block at 600 s, no truth seed;
* row 1: production gauge (`qraukf_disable_gauge=False`);
* row 2: gauge disabled (`qraukf_disable_gauge=True`);
* columns: pass 1 / pass 2; the panel labels carry p50 and r68/r95.

The two rows are nearly identical, as the table predicts.  The existing
`fig_pointing_map_ground_log_roll_calibration.png` is the truth-seeded oracle
and is intentionally left untouched.

### 3.1 One-head sibling: no calibration vs the maneuver

`pointing_map.py --maneuver-1head` writes
`results_opt/fig_pointing_map_ground_log_maneuver_1head_cal_vs_nocal.png`
(copied to `Report/Figures/`): 6 runs, seeds 990000-990005, one head
(9-state), `imu_model=2`, `ctrl_predict=False`, both rows with roll 90 @
2 deg/s, no truth seed.  Row 1 is roll only; row 2 adds the truth-free block
at 600 s.

| one head (6 runs) | final bias err [" ] | pass-1 p50/r68/r95 | pass-2 p50/r68/r95 | quiet p50/rms [" ] |
| --- | ---: | ---: | ---: | ---: |
| no calibration (roll only) | 10.46 | 8" / 632 / 4242 m | 10" / 340 / 7594 m | 13.0 / 17.1 |
| calibration maneuver (roll + block) | 10.45 | 9" / 654 / 4893 m | 9" / 300 / 2971 m | 13.0 / 17.3 |

The single-head filter has no per-head differential to estimate: its one bias
block is the common mode, so the maneuver cannot calibrate the absolute value
(10.46" vs 10.45" against the drawn bias).  The pass-2 tail changes by ~2x but
the pass-1 tail moves the other way; this is run-to-run scatter, not a bias
calibration.  The figure is the production single-head calibration contrast;
the truth-seeded oracle is the one-head column of the existing
`fig_pointing_map_ground_log_roll_calibration.png`, not a truth-free result.

## 4. Regression

The production path is unchanged:

* the maneuver fields default to off; `ScenarioSpec` hashes them, so a run
  with `maneuver_t0_s=0` keeps the old configuration identity;
* the single-head path was compared array-for-array against a run of the
  pre-maneuver build (same vector, seed 990000, `n_st_heads=1`,
  `ctrl_use_est=True`, `track_dt=0.2`): `hist_t`, `hist_q`, `hist_w`,
  `hist_est_err_deg`, `hist_st_bias_hat`, `hist_point_raw_ang_deg`,
  `hist_bias_hat`, `hist_qhat` are bit-identical;
* snapshots save the maneuver's captured reference as an optional trailing
  block, so pre-maneuver snapshots still restore;
* `tests/test_calibration_maneuver.py` checks the defaults, the closed
  sequence (body within 2 deg of the commanded holds, peak rate 2.0-2.6
  deg/s, return to the captured attitude) and the off-path equality.

## 5. Reproduction

```bash
cd Python

# gauge / no-gauge sibling (6 runs, ~1 min)
python3 -m SAD_Project.optimization.pointing_map \
    --runs 6 --seed 990000 --maneuver-t0 600 --imu-model 2 \
    --maneuver-only

# one-head no-calibration vs maneuver sibling (6 runs, both with roll)
python3 -m SAD_Project.optimization.pointing_map \
    --runs 6 --seed 990000 --maneuver-t0 600 --imu-model 2 \
    --maneuver-1head

# performance table (3 seeds, three cases)
python3 -m SAD_Project.diagnostics.perf_calibrated_control \
    --seeds 7100,7101,7102 --maneuver-t0 600 --imu-model 2 --heads 2 --roll

# one-head row
python3 -m SAD_Project.diagnostics.perf_calibrated_control \
    --seeds 7100,7101,7102 --maneuver-t0 600 --imu-model 2 --heads 1 --roll \
    --out SAD_Project/results_diagnostics/perf_calibrated_control_1head_maneuver.json

# regression test
python3 -m pytest SAD_Project/tests/test_calibration_maneuver.py -q
```

## 6. Files

* `cpp/simulation/sad_single_run.{h,cpp}` — the guidance override, the
  ordered sequence and the optional snapshot block;
* `cpp/mission_batch/sad_mission_batch.{h,cpp}` and
  `cpp/python_bindings/pybind_module.cpp` — the block parameters and their
  Python surface;
* `optimization/pointing_map.py` — `--maneuver-t0`, `--gauge`,
  `--maneuver-only` and `maneuver_gauge_figure`;
* `diagnostics/perf_calibrated_control.py` — `--maneuver-t0`, `--gauge`,
  `--imu-model`, pass-1/pass-2 and common-mode metrics;
* `tests/test_calibration_maneuver.py` — defaults, sequence and off-path
  equality;
* `results_diagnostics/perf_calibrated_control_maneuver.json` and
  `..._1head_maneuver.json` — the table above;
* `results_opt/fig_pointing_map_ground_log_maneuver_gauge_nogauge.png` —
  the two-head gauge/no-gauge sibling (also copied to `Report/Figures/`);
* `results_opt/fig_pointing_map_ground_log_maneuver_1head_cal_vs_nocal.png`
  — the one-head roll-only vs maneuver sibling (also copied to
  `Report/Figures/`).