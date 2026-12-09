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
factors do not commute.  Two independent blocks are supported: the delivered
calibration uses **600 s** (ends 1170 s, before pass 1) and **6840 s** (ends
7410 s, before pass 2).  Each captures its own start attitude; the blocks are
validated non-overlapping.  Both were checked to have no target visibility
inside the block and the same 2.25 deg/s peak.  A start that does not fall on
a track step is ignored rather than started mid-sequence.

Fields (all default to the production "off" state):

| field | default | meaning |
| --- | ---: | --- |
| `maneuver_t0_s` | 0 | first block start [s]; 0 = off |
| `maneuver_t2_s` | 0 | second block start [s]; 0 = off |
| `maneuver_hold_s` | 30 | still hold [s] |
| `maneuver_slew_s` | 60 | per 90 deg slew [s] |
| `maneuver_angle_deg` | 90 | slew size [deg] |

They are exposed through `BatchParams` and pybind.  The map takes
`--maneuver-t0`/`--maneuver-t2` (and `--gauge on|off`); the performance test
takes `--maneuver-t0`, `--maneuver-t2`, `--gauge` and `--imu-model`.

## 2. Truth-free comparison (DMU41-02, two heads, roll 90, no seed)

`perf_calibrated_control.py`, seeds 7100-7102, `ctrl_use_est=True`,
`qraukf_seed_truth_t_s=0`, `imu_model=2`, `track_dt=0.2`, roll-avoid
90 deg @ 2 deg/s, blocks at 600 s and 6840 s.  "bias" is the final norm of
`st_bias_hat - est_st_bias_drawn` for head 1; "diff" is the observable
per-head differential RMS; "mean" is the norm of
`(b_hat[0]+b_hat[1])/2` (the drawn mean is 6.14").

| case | bias [" ] | diff [" ] | in-pass p50/p90 [" ] | quiet p50/rms [" ] | pass-2 r68/r95 [m] | mean estimate [" ] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| one head (9-state) | 6.95 | - | 5.9 / 12.1 | 11.7 / 16.1 | 150 / 5321 | - |
| 12-state, gauge on (production, no calibration) | 6.15 | 1.32 | 5.7 / 11.1 | 10.4 / 14.2 | 215 / 1677 | 0.00 |
| 12-state, gauge off (absolute retained) | 5.94 | 1.32 | 5.6 / 11.0 | 10.3 / 14.2 | 209 / 1730 | 0.46 |
| 12-state, truth seeds at 1170 + 7410 s (oracle) | 0.13 | 1.32 | 2.2 / 7.8 | 8.6 / 12.9 | 96 / 1201 | 6.17 |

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
  `ctrl_predict=False`, roll 90 @ 2 deg/s, blocks at 600 s and 6840 s, no
  truth seed;
* row 1: production gauge (`qraukf_disable_gauge=False`);
* row 2: gauge disabled (`qraukf_disable_gauge=True`);
* columns: pass 1 / pass 2; the panel labels carry p50 and r68/r95.

The two rows are nearly identical, as the table predicts (pass 1 p50 3" in
both; pass 2 p50 5" in both; pass-2 r68 168 vs 165 m).  The existing
`fig_pointing_map_ground_log_roll_calibration.png` is the truth-seeded oracle
and is intentionally left untouched.

### 3.1 One-head sibling: no calibration vs the maneuver

`pointing_map.py --maneuver-1head` writes
`results_opt/fig_pointing_map_ground_log_maneuver_1head_cal_vs_nocal.png`
(copied to `Report/Figures/`): 6 runs, seeds 990000-990005, one head
(9-state), `imu_model=2`, `ctrl_predict=False`, both rows with roll 90 @
2 deg/s, no truth seed.  Row 1 is roll only; row 2 adds the truth-free blocks
at 600 s and 6840 s.

| one head (6 runs) | final bias err [" ] | pass-1 p50/r68/r95 | pass-2 p50/r68/r95 | quiet p50/rms [" ] |
| --- | ---: | ---: | ---: | ---: |
| no calibration (roll only) | 10.46 | 8" / 632 / 4242 m | 10" / 340 / 7594 m | 13.0 / 17.1 |
| calibration maneuver (roll + 2 blocks) | 10.45 | 9" / 654 / 4893 m | 9" / 324 / 4813 m | 13.0 / 17.3 |

The single-head filter has no per-head differential to estimate: its one bias
block is the common mode, so the maneuver cannot calibrate the absolute value
(10.46" vs 10.45" against the drawn bias).  The pass-2 tail shrinks by ~1.6x
while the pass-1 tail grows slightly; this is run-to-run scatter, not a bias
calibration.  The figure is the production single-head calibration contrast;
the truth-seeded oracle is the one-head column of the existing
`fig_pointing_map_ground_log_roll_calibration.png`, not a truth-free result.

### 3.2 IMU vs hybrid-FF v2 sibling

`pointing_map.py --maneuver-imu-hybrid` writes
`results_opt/fig_pointing_map_ground_log_maneuver_imu_hybrid.png`
(copied to `Report/Figures/`): the same 6 runs (seeds 990000-990005),
two heads, `imu_model=2`, `ctrl_predict=False`, blocks at 600 s and 6840 s,
no truth seed, **roll 90 @ 2 deg/s, catalogue, 53.5/145 + 100/180** on both
rows.  Row 1 is the accepted two-head IMU bank; row 2 is hybrid-FF v2: the
current IMU member-0 q-vector plus the scalar commanded-torque feedforward
scale (`est_variant=4`, single filter).

#### Why the earlier hybrid rows looked 140" wide

The culprit was the **control hand-off**, not the filter or the feedforward.
`apply_theta(..., ctrl_use_est=True)` sets `lqg_ordering=True` (the "proper"
LQG ordering used by the closed-loop CMA tunes), while the production IMU
figure leaves it at its default `False`.  At this hand-off the extra ordering
behaves as a one-step lead:

| arm (same q, same FF, scale 1) | filter error p50 | pointing p50, pass 1 |
|---|---:|---:|
| `lqg_ordering=False` | 12.7" | 8.0" |
| `lqg_ordering=True` | 15.6" | 141.4" |
| `lqg_ordering=True`, `ctrl_predict=True` | 15.1" | 278.1" |

The filter is essentially unchanged; the pointing error is a controller
hand-off artefact.  Matching the IMU arm (`lqg_ordering=False`,
`ctrl_predict=False`) is the correct comparison.

#### v2 first attempt and feedforward scale

C++ exposes `qraukf_torque_scale` on the midpoint feedforward.  The v2 vector
keeps the current IMU member-0 q-vector and tunes only this scalar after the
CMA optimum.  With the hand-off fixed, the track-RMS gradient returns
**scale 1.0**; a separate 1-D scan at the figure point, using the pointing
angle p50, chooses **1.75**:

| scale | p50 pass 1 | p50 pass 2 | r68 pass 1 | r68 pass 2 |
|---:|---:|---:|---:|---:|
| 1.00 | 3.13" | 4.80" | 319 m | 157 m |
| 1.75 | **3.04"** | 4.75" | **303 m** | 161 m |

At 24 seeds the p50 difference is only 4.51" vs 4.51" (pass 1) and 5.62" vs
5.66" (pass 2), so the scalar gain is within run-to-run scatter; the panel
KPI remains 3"/5".  Scale 1.75 is the selected first attempt, but it is not a
robust visible improvement.

A first-order torque-command lead was then added and tested:
`qraukf_torque_lead` extrapolates
tau(t + lead*dt) = tau(t) + lead*(tau(t) - tau(t-dt)) inside the midpoint
term.  At scale 1.75 and 24 seeds, the pointing p50 is 5.064" (lead 0),
5.060" (lead 0.5), and 5.061" (lead 1.0); the per-pass values are also within
0.01".  The lead does **not** improve pointing at this point, so the v2
vector keeps `torque_lead=0.0`.  The remaining p50 is not feedforward timing;
it is set by the control/reference and the ground-projection geometry.

Held-out track validation at scale 1.0 (2 x 50 runs, seeds 100000-100001)
gives mean **0.003835 deg** versus **0.019722 deg** at scale 0; the
feedforward is essential even though the scalar is shallow.

Data: `results_opt/qraukf_result_hybrid_ff_v2.json` and
`results_opt/hybrid_ff_v2_pointing_scan.json`.

### 3.3 PID on truth vs PID on estimate

`pointing_map.py --maneuver-pid-truth` writes
`results_opt/fig_pointing_map_ground_log_maneuver_pid_truth.png`
(copied to `Report/Figures/`): the same 6 runs (seeds 990000-990005),
two heads, `imu_model=2`, blocks at 600 s and 6840 s, no truth seed, roll
90 @ 2 deg/s, catalogue, 53.5/145 + 100/180.  Row 1 is the production
quaternion PD/PID reading the **truth** attitude and rate
(`ctrl_use_est=False`); row 2 is the same controller reading the accepted
two-head IMU estimate (`ctrl_use_est=True`).

| row | p50 pass 1 | p50 pass 2 | r68 pass 1 | r68 pass 2 |
|---|---:|---:|---:|---:|
| PID on truth | **1"** | **3"** | **76 m** | **96 m** |
| PID on estimate | 3" | 5" | 319 m | 157 m |

The truth-controlled floor is ~1"/3" and 76/96 m; the estimator adds ~2" of
p50 and roughly 2-4x the ground scatter.  This is the control/reference floor
against which the estimator-driven runs should be read.

### 3.4 Ground-distance check and PID on distance

The angle KPI is ill-conditioned near the target: a 1" boresight angle can be
tens of metres on the ground and hundreds of metres in the tail.  The C++
mission now computes the direct WGS84 check online:

* body +X is intersected with the WGS84 ellipsoid in ECEF;
* the intercept is converted to geodetic and to the target's local ENU frame;
* `point_ground_p50_m`, `point_ground_p68_m`, `point_ground_p95_m`,
  `point_ground_rms_m`, `point_ground_mean_m`, `point_ground_max_m` are
  recorded (visible plus cone, cone default 1 deg); the per-step value is also
  in `hist_point_ground_m`.

Validation against the Python map helper on the same run:

| case | Python p50 | C++ p50 | max abs diff |
|---|---:|---:|---:|
| PID angle, truth | 65.449711 m | 65.449711 m | 1.2e-8 m |
| PID distance, truth | 66.182677 m | 66.182677 m | 2.4e-9 m |

The Python and C++ geometry agree to floating-point noise; the conditioning
is real geometry, not a frame bug.

`pointing_map.py --maneuver-pid-distance` writes
`results_opt/fig_pointing_map_ground_log_maneuver_pid_angle_distance.png`
(copied to `Report/Figures/`): row 1 is the quaternion PID on the angle error,
row 2 is the same PID with the error scaled by J/J0, where
J = ground_distance / boresight_angle is the local WGS84 Jacobian and J0 is
the slant-range/incidence reference.  Both rows use truth control.

| row | p50 | gp50 | r68 | r95 |
|---|---:|---:|---:|---:|
| PID angle, pass 1 / 2 | 1" / 3" | 55 / 71 m | 76 / 96 m | 479 / 323 m |
| PID distance, pass 1 / 2 | 1" / 6" | 60 / 110 m | 62 / 127 m | 77 / 208 m |

The distance-conditioned law reduces the pass-1 ground tail (r95 479 -> 77 m)
but degrades pass 2 (p50 3" -> 6", r68 96 -> 127 m).  It is not a better
overall controller at this point; the new direct check is the useful result.

Data: `results_diagnostics/ground_kpi_validation.json`.

## 4. Regression

The production path is unchanged:

* the maneuver fields default to off; `ScenarioSpec` hashes them only when a
  block is armed, so a run with `maneuver_t0_s=maneuver_t2_s=0` keeps the old
  configuration identity;
* the single-head path was compared array-for-array against a run of the
  pre-maneuver build (same vector, seed 990000, `n_st_heads=1`,
  `ctrl_use_est=True`, `track_dt=0.2`): `hist_t`, `hist_q`, `hist_w`,
  `hist_est_err_deg`, `hist_st_bias_hat`, `hist_point_raw_ang_deg`,
  `hist_bias_hat`, `hist_qhat` are bit-identical;
* snapshots save both blocks' captured references as an optional trailing
  block, so pre-maneuver and one-block snapshots still restore;
* `tests/test_calibration_maneuver.py` checks the defaults, the closed
  sequence (body within 2 deg of the commanded holds, peak rate 2.0-2.6
  deg/s, return to the captured attitude), the two-block schedule (both
  blocks in nadir sections) and the off-path equality.

## 5. Reproduction

```bash
cd Python

# gauge / no-gauge sibling (6 runs, ~1 min)
python3 -m SAD_Project.optimization.pointing_map \
    --runs 6 --seed 990000 --maneuver-t0 600 --maneuver-t2 6840 \
    --imu-model 2 --maneuver-only

# one-head no-calibration vs maneuver sibling (6 runs, both with roll)
python3 -m SAD_Project.optimization.pointing_map \
    --runs 6 --seed 990000 --maneuver-t0 600 --maneuver-t2 6840 \
    --imu-model 2 --maneuver-1head

# performance table (3 seeds, three cases)
python3 -m SAD_Project.diagnostics.perf_calibrated_control \
    --seeds 7100,7101,7102 --maneuver-t0 600 --maneuver-t2 6840 \
    --seed-t2 7410 --imu-model 2 --heads 2 --roll

# one-head row
python3 -m SAD_Project.diagnostics.perf_calibrated_control \
    --seeds 7100,7101,7102 --maneuver-t0 600 --maneuver-t2 6840 \
    --imu-model 2 --heads 1 --roll \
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
* `optimization/pointing_map.py` — `--maneuver-t0`, `--maneuver-t2`, `--gauge`,
  `--maneuver-only` and `maneuver_gauge_figure`;
* `diagnostics/perf_calibrated_control.py` — `--maneuver-t0`, `--maneuver-t2`, `--gauge`,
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