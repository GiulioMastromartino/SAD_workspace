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