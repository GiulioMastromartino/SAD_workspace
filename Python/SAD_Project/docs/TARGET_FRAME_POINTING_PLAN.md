# Target-frame pointing plan

Branch: `feat/target-frame-pointing` (from `test/hybrid-actuator-ff` at
`3314abb2`).

## Phase 0 baseline

Frozen by `diagnostics/target_frame_baseline.py` into
`results_diagnostics/target_frame/baseline/`:

- `metrics.json`: 6 runs, seed 990000, truth PID, two heads, DMU41-02,
  catalogue tracker, roll 90 @ 2 deg/s, blocks 600/6840 s, 1 deg ground cone.
- `map.png`: the matching PID angle vs PID distance map.

| case | pass | ground p50 | ground p95 | elevation p5 / p50 |
|---|---:|---:|---:|---:|
| PID angle | 1 | 55.0 m | 479.3 m | 1.2° / 7.5° |
| PID angle | 2 | 71.1 m | 323.1 m | 1.1° / 14.4° |
| PID distance | 1 | 59.6 m | 77.4 m | 1.2° / 7.5° |
| PID distance | 2 | 109.8 m | 208.4 m | 1.1° / 14.4° |

The ground RMS is much larger than p95 (15 km pass 1) because the 1 deg
pointing cone still admits near-horizon samples; Phase 1 adds the configurable
1/sin(el) floor and per-axis clipping.

## Files the next phases touch

- C++ ground geometry/KPI: `cpp/simulation/sad_single_run.{h,cpp}`
  (`GroundOffset`, `ground_offset`, `wgs84_target_ecef`,
  `ray_ellipsoid_ecef`, `geodetic_ecef`, `enu_distance_m`,
  `point_ground_*`, `hist_point_ground_m`).
- C++ batch/pybind: `cpp/mission_batch/sad_mission_batch.{h,cpp}`,
  `cpp/python_bindings/pybind_module.cpp`.
- Scalar distance PID: `cpp/simulation/sad_single_run.cpp`
  (`point_error_mode == 1`, `J/J0` error scale); `cpp/control/
  sad_controller_quat_pd.{h,cpp}` (`QuatPDInput.error_scale`).
- Star tracker / gyro: `cpp/sensors/sad_sensor_catalogue_startracker.*`,
  `cpp/sensors/sad_sensor_imu.*`, `cpp/estimation/sad_qraukf.*`,
  `core/config.py` (`star_tracker_model`, `imu_model`).
- Pass/elevation and map: `optimization/pointing_map.py`
  (`passes`, `run`, `_ground_log_rows`, `maneuver_pid_distance_figure`);
  baseline script `diagnostics/target_frame_baseline.py`.
- Parity/validation: `diagnostics/validate_ground_kpi.py`, new Phase 1
  parity tests.

## Ground rules

Every new behavior is behind a default-off config flag; fixed seeds; new
results directories; one phase per commit; Python/C++ parity per new
function with <= 1e-6 m (or equivalent); report metres per axis; do not tune
to flatter a table.

## Phases

0. Baseline and inventory (this note).
1. 2x3 LOS Jacobian and per-axis KPI, parity tests, 1/sin(el) floor.
2. Roll sensitivity gate.
3. Task-space controller with old scalar PID selectable.
4. Roll null-space dynamic-programming reference (only if Phase 2 gates).
5. Covariance-aware precision window.
6. Four-way ablation A/B/C/D.
## Phase 1 result (committed)

Implemented `sad::ground_pointing_eci` / `pointing_map.ground_pointing`:
WGS84 intercept, target tangent axes, 2x3 inertial Jacobian, and per-axis
ground components.  `J` singular values match `R` and `R/|sin(el)|`; roll
about the boresight is null; finite differences agree at 1e-7 rad.

`point_axis_kpi` (default off) and `point_axis_floor_deg` (default 1 deg) add
per-axis p50/p95 and histories.  C++/Python parity is exact to the printed
precision (max p50/p95 difference 0.0 m; J parity 3e-7 m/rad).

Re-scored baseline, 6 seeds, truth PID:

| pass | cross p50/p95 | in-plane p50/p95 | elev p5/p50 |
|---|---:|---:|---:|
| 1 | 10.24 / 11.73 m | 33.38 / 506.66 m | 1.35° / 7.61° |
| 2 | 13.44 / 33.79 m | 53.06 / 409.85 m | 1.10° / 14.43° |

Minimum elevation for the p95 of samples above the threshold to meet a
ground requirement (cross / in-plane):

| pass | 50 m | 100 m | 200 m |
|---|---:|---:|---:|
| 1 | 0.08° / 5.51° | 0.08° / 2.78° | 0.08° / 1.28° |
| 2 | 0.004° / — | 0.004° / 3.70° | 0.004° / 1.03° |

The cross axis meets 50 m at essentially any elevation; the in-plane axis
drives the window.  A pass-2 50 m p95 is not met even at the highest
elevation because the control tail, not the median, dominates.

The C++ combined ground KPI now gates on the raw target (matching the Python
map) rather than the blended command; this removes hand-over samples where
the command is in-cone while the physical target is far away.

## Phase 2 result (gate)

`diagnostics/target_frame_phase2_roll.py` evaluates the two-head catalogue
covariance in the body frame (cross sigma 0.567", about-boresight ratio
configurable, isotropic gyro-bias term 1.4"), rotates it about body +X over
72 roll angles, and computes f(phi) = tr(J Sigma(phi) J^T) on the frozen
passes.

With the current model (`roll_ratio = 1.0`, per-axis `st_perf_sigma` empty)
the covariance is isotropic and both passes give:

| pass | f ratio p50 | f ratio p95 | in-plane ratio p50 |
|---|---:|---:|---:|
| 1 | 1.000 | 1.000 | 1.000 |
| 2 | 1.000 | 1.000 | 1.000 |

Gate: **skip the roll arm**.  The catalogue tracker model has no
cross/about-boresight anisotropy and the two heads are fused with the same
isotropic covariance, so roll about the boresight cannot change the
attitude-to-ground variance.  Phases 4 and the roll arms of Phase 6 are not
implemented for this model.  If an anisotropic target sensor or per-axis
`st_perf_sigma_deg` is added, rerun with `--roll-ratio > 1`; the gate is
`in-plane ratio median >= 1.3`.

This is a model result, not a claim that a real star tracker has no
about-boresight error; it says the current simulated sensor does not expose
one.

## Phase 3 first attempt (regression, not adopted)

Implemented `point_controller = 1` (default 0) with a target-frame task law:
`delta_theta = J^T (J J^T + lambda I)^-1 e_ground`, then per-axis PD+I in
the target cross/in-plane axes, D from the body gyro, integral clamped at
0.5 rad, and zero torque about the boresight.  The helper
`task_ground_rotation` is C++/Python parity tested at 1e-12; the old scalar
PID remains selectable and is the default.

Six-run truth comparison (same seeds/config):

| case | ground p50 | ground p95 | track RMS | pointing RMS |
|---|---:|---:|---:|---:|
| scalar baseline | **64.9 m** | **366.3 m** | **0.0334 deg** | **0.0751 deg** |
| task first attempt | 273,702 m | 536,119 m | 11.78 deg | 6.46 deg |

Zero failures and 6/6 reached, but the task controller is a clear regression.
The likely missing pieces are the target-attitude/rate feedforward and the
sign/axis consistency of the task torque at the LOS hand-over; the current
law alone does not stabilize the pointing loop.  It is left behind the
default-off flag for further work, not used for the ablation.

Because Phase 2 gated out roll, Phases 4 and 6's roll arms are skipped.
Phase 5 and the full ablation were not run on this controller; that would
require the feedforward fix first.

## Phase 5 A/C result

Best scalar per pass by measured ground p95 is the scalar-distance arm.
Covariance-aware window (isotropic two-head knowledge, p95→1σ factor 1.96)
gives:

| pass | requirement | coverage | A p95 | C p95 |
|---|---:|---:|---:|---:|
| 1 | 50 m | 0 % | 102.6 m | — |
| 1 | 100 m | 0 % | 102.6 m | — |
| 1 | 200 m | 47 % | 102.6 m | **90.9 m** |
| 2 | 50 m | 36 % | 213.6 m | 215.7 m |
| 2 | 100 m | 54 % | 213.6 m | 214.4 m |
| 2 | 200 m | 69 % | 213.6 m | 212.9 m |

Only pass 1 at 200 m improves; all other cases are unchanged or worse, and
C's p50 is often worse because the window is selected by a star-tracker
knowledge floor that is much smaller than the actual control error.  The
window is not accepted as a contribution.

## Phase 3 v2 (LOS gain matrix)

New default-off `point_controller_v2=1` applies a per-axis gain matrix in the
target cross/in-plane frame to the **existing quaternion attitude error**,
leaving the reference quaternion, rate feedforward and old PID intact.
Equal gains (1,1) are bit-identical on `hist_t`, `hist_q`, and `hist_tau_cmd`
(tests).  Anisotropic gains do not improve ground p95 and are not accepted.
The old scalar baseline stays the default.

## Phase 6 estimator in the loop

Final scalar configs with `ctrl_use_est=True` (accepted two-head bank):

| arm | pass | ground p50 | ground p95 |
|---|---:|---:|---:|
| scalar angle | 1 | 159.8 m | 2265.2 m |
| scalar angle | 2 | 75.3 m | 1621.1 m |
| scalar distance | 1 | 154.6 m | 2282.3 m |
| scalar distance | 2 | 158.7 m | 2294.8 m |

Against the truth-controlled best scalar p95 of 102.6/213.6 m, this is a
large estimator-in-the-loop regression.  It is reported as-is; no gain
tuning was used to hide it.  This is evidence that the current filter loop,
not the scalar/task gain choice, dominates the ground p95 at this point.

## Bottom line

- Per-axis Jacobian/KPI: accepted, parity-tested.
- Roll optimization: skipped by the isotropic-tracker gate.
- LOS-gain task controller: equal gains exactly baseline; no anisotropic
  gain was accepted because p95 regressed/was not better.
- Covariance window: only one of six requirement/pass combinations improved.
- Estimator in the loop: severe regression (2.3 km p95 pass 1).

## Diagnostic follow-up: high-elevation floor

- The Phase 0 77.4 m and Phase 5 102.6 m pass-1 p95 are the **same samples**
  under two metric definitions: geodetic ENU (77.4) versus the target-tangent
  cross/in-plane projection (102.6).  The ENU/tangent p50 ratio is 1.46 at
  0-2 deg, 0.71 at 2-5, 0.38 at 5-10 and 0.10 at 10-15; the pass-wide p50 gap
  is projection weighting, not a controller change.
- The earlier "small knowledge floor" statement was wrong.  Predicted
  in-plane sigma is 108/934 m p50/p95 on pass 1, so 50/100 m p95 windows have
  0% coverage.
- In-loop estimator-induced in-plane p95 is 2.34/1.98 km; the high-frequency
  component (1.39/0.82 km RMS) dominates the low-frequency (0.47/0.40 km).
- At high elevation the truth-only floor is already 57 m in-plane and 12 m
  cross p50 (30-90 deg pass 2), with p95 87/138 m.  The in-loop actual is
  147/225 m in-plane and 78/128 m cross while the estimator contributes only
  30/96 m in-plane and 10/30 m cross.  The high-elevation cross/in-plane error
  is therefore control/reference/latency and tracker noise, not J geometry.
- Pass-2 el>=5 ablations: baseline in-loop cross/in-plane p95 157/404 m;
  perfect gyro 156/407 (no effect); perfect tracker 162/201 (tracker noise
  matters); truth with real one-step latency 1542/5589 (latency dominates).
  The attempted "zero latency" options (LQG ordering or q_hat prediction)
  both regressed badly (1533/5580 and 1533/5523), so they are not a valid
  zero-latency emulation.
- Empirical per-bin window accepts only pass 2, 200 m, 20-30 deg bin:
  coverage 18.2%, C p95 156 m vs in-loop A 2294 m.  50/100 m have no
  empirical bin that meets the requirement; the window is not a general fix.

## Identity test and geodesy fix

The first identity run (attitude forced from the point target at the KPI
epoch, no estimator/noise) exposed a constant **42.33 m** ENU error.  The
cause was the geodetic inverse: the `sin^3` term used e^2 instead of the
second eccentricity squared, giving a 0.00038 deg latitude error at 34 N.
Fix in both `pointing_map.geodetic` and C++ `geodetic_ecef`.

After the fix, the target ECEF -> geodetic -> ENU round-trip is zero to
<1e-9, and the identity ground KPI is p50 3.5e-9 m / p95 5.2e-8 m
(p50/p95 pass the 1 m criterion).  An isolated max of 37.7 km remains at
t=2624.5 s and 8346.1 s; it is being treated as a separate target/phase issue,
not ignored.  All earlier ENU-based p95 tables are contaminated by the 42 m
bias and must be regenerated before use.  The target-tangent KPI was not
subject to this geodetic inverse bias.
