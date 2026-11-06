# Plan: Earth-pointing mode behind `point_mode` flag

## Goal
Add a new pointing mode (Earth-pointing, nadir/zenith) gated by a `point_mode`
config flag (0 = sun, default/back-compat; 1 = earth). Covers both Python
reference and C++ single-run stack. When `point_mode==1`, the mission tracks
Earth instead of Sun.

## Design choices
- **Flag type/name**: `point_mode: int` (0=sun,1=earth) on `BatchParams` and
  `ScenarioSpec`. Default 0 preserves existing behavior and all golden runs.
- **No new mission state**: reuse the existing `q_sun`/`q_desired` slot as the
  generic "pointing target" quaternion; rename usage only in comments. Avoids
  touching the sequencer and controller interfaces.
- **Earth direction model**: simple circular LEO geometry — spacecraft position
  rotates in ECI; Earth (nadir) direction = -r_hat (or zenith +r_hat selectable
  via `earth_pointing_zenith: bool`, default nadir). Reuse orbital mean motion
  `n = sqrt(MU_EARTH/R_ORBIT^3)` with R_ORBIT = R_EARTH + ALTITUDE.
- **Quaternion convention**: body +X axis points at target (matches sun_pointing
  convention where body +X tracks sun). Roll reference = velocity vector
  (tangential) for nadir pointing (Earth in +X, velocity in +Y-ish). For zenith,
  flip target.
- **C++**: compute `q_earth_pointing` in `sad_single_run` step using the same
  formula; select via `point_mode`. Keep `q_sun_pointing` field name for
  serialization back-compat (store whichever is active).
- **Controller**: unchanged; reads `q_desired` already set from q_sun/q_pointing.
- **Bindings**: expose `point_mode` and `earth_pointing_zenith` in pybind.

## Implementation steps

### 1. Python core/sun_model.py
Add:
```python
def earth_direction(t, altitude=600e3, year=..., phase0=0.0):
    r = R_EARTH + altitude
    n = sqrt(MU_EARTH / r**3)
    ang = n*t + phase0
    pos = np.array([r*cos(ang), r*sin(ang), 0.0])  # ECI
    return -pos / np.linalg.norm(pos)  # nadir (toward Earth)

def earth_pointing_quaternion(earth_dir_n, roll_ref=None, zenith=False):
    target = -earth_dir_n if zenith else earth_dir_n
    # same construction as sun_pointing_quaternion
    ...
```
Import constants from core/config or define locally to avoid circular import;
prefer local constants with defaults.

### 2. Python core/config.py
- `BatchParams`: add `point_mode: int = 0`, `earth_pointing_zenith: bool = False`.
- `ScenarioSpec`: same fields.

### 3. Python missions
- run_detumble_slew.py: replace `so.q_sun_pointing = sun_pointing_quaternion(sd)`
  with branch on `bp.point_mode`; if 1 use `earth_pointing_quaternion(earth_direction(t), ...)`.
- run_monte_carlo.py: same.

### 4. C++ sad_single_run
- Add members `point_mode_`, `earth_pointing_zenith_`.
- In step, when `point_mode_==1`, compute earth direction from orbital state
  (use spacecraft position if available, else mean-motion model) and set
  `so_.q_sun_pointing` to earth pointing quat. Keep field name.
- Parse from ScenarioSpec/BatchParams.

### 5. C++ mission_batch + bindings
- Thread `point_mode`, `earth_pointing_zenith` through params.
- pybind expose setters.

### 6. Tests
- test_attitude_frames: add earth_pointing_quaternion frame checks (orthonormality,
  +X points at Earth).
- Add smoke test mission with point_mode=1.

### 7. Docs
- README production config note: point_mode default 0.

## Files affected (concrete)
- Python/SAD_Project/core/sun_model.py
- Python/SAD_Project/core/config.py
- Python/SAD_Project/missions/run_detumble_slew.py
- Python/SAD_Project/missions/run_monte_carlo.py
- Python/SAD_Project/cpp/simulation/sad_single_run.{h,cpp}
- Python/SAD_Project/cpp/mission_batch/sad_mission_batch.{h,cpp}
- Python/SAD_Project/cpp/python_bindings/pybind_module.cpp
- Python/SAD_Project/tests/test_attitude_frames.py

## Validation
- pytest passes (existing + new).
- Mission smoke run point_mode=1 completes without crash.
- Python vs C++ pointing quaternion parity < 1e-6.

## Risks
- Orbital state availability in C++ single run; fallback to mean-motion model
  must match Python exactly to keep parity.
- Renaming q_sun slot could break serialization; keep field name.
