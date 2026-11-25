# Plan: Regenerate Matlab/lib/sad_lib.slx with Terma startracker failure/acquisition params

## Goal
Extend the SAD Simulink ABI (`sad_sl_config`) with the 5 new Terma startracker fields added to the C++ sensor model (acquisition rate + jitter, failure rate + reacquisition time), propagate them through the Matlab C ABI and mask spec, rebuild the MEX, and regenerate `Matlab/lib/sad_lib.slx` so the SAD Star Tracker block exposes the new parameters.

All new fields default to 0, so existing models and the validated preset are unchanged.

## Context / affected files

| File | Role |
|------|------|
| `Matlab/contract/sad_simulink_api.h` | ABI struct `sad_sl_config` — add 5 new fields |
| `Matlab/simulink/abi/sad_simulink_core.cpp` | `sad_sl_config_default()`, `check_star()`, `star_from()`/`spec_from_config()` — defaults, validation, mapping |
| `Matlab/simulink/blocks/sfun_sad_block.c` | `read_config()` — field readers for the 5 new fields |
| `Matlab/lib/sad_mask_spec.m` | Mask dialog rows for the new fields (SENSOR kinds: acs, startracker) |
| `Python/SAD_Project/cpp/simulation/sad_single_run.h` | `ScenarioSpec` — add 5 Terma-specific fields (or extend `StarTrackerParams`) |
| `Python/SAD_Project/cpp/simulation/sad_single_run.cpp` | `default_scenario()` defaults, `validate()`, mapping to `TermaStarTrackerParams` in init |
| `Matlab/lib/sad_lib.slx` | Regenerated library (output) |

## Data flow to extend

1. `sad_sl_config` (ABI struct) ← mask dialog ← `sad_mask_spec.m`
2. `sad_sl_config_default()` reads `sad::default_scenario()` → fills struct fields
3. `sfun_sad_block.c::read_config()` reads each field from the mask struct
4. `check_star()` validates ranges
5. `spec_from_config()` / `star_from()` map `sad_sl_config` → `ScenarioSpec.star`
6. `sad_single_run.cpp` init maps `ScenarioSpec.star` → `TermaStarTrackerParams`

## New fields (all default 0)

| `sad_sl_config` field | `ScenarioSpec` field | `TermaStarTrackerParams` field | Unit | Mask group |
|---|---|---|---|---|
| `st_acq_rate` | `st_acq_rate` | `acquisition_rate` | Hz | Sensors |
| `st_acq_rate_sigma` | `st_acq_rate_sigma` | `acquisition_rate_sigma` | s (3-sigma) | Sensors |
| `st_failure_rate` | `st_failure_rate` | `failure_rate` | 1/s | Sensors |
| `st_reacq_time` | `st_reacq_time` | `reacquisition_time` | s | Sensors |
| `st_reacq_time_sigma` | `st_reacq_time_sigma` | `reacquisition_time_sigma` | s (3-sigma) | Sensors |

## Tasks (ordered)

1. **ABI header** — Add 5 `double` fields to `sad_sl_config` in `sad_simulink_api.h` (after `st_dropout`, before `seed`).

2. **Config defaults** — In `sad_simulink_core.cpp::sad_sl_config_default()`, add `add_double()` calls for the 5 new fields (default 0.0 from `ScenarioSpec`).

3. **ScenarioSpec defaults** — In `sad_single_run.cpp::default_scenario()`, set `st_acq_rate = 0`, `st_acq_rate_sigma = 0`, `st_failure_rate = 0`, `st_reacq_time = 0`, `st_reacq_time_sigma = 0`.

4. **ScenarioSpec struct** — Add the 5 fields to `ScenarioSpec` in `sad_single_run.h`.

5. **Validation** — In `sad_simulink_core.cpp::check_star()`, add range checks (rates >= 0, sigmas >= 0, dropout already checked).

6. **S-function reader** — In `sfun_sad_block.c::read_config()`, add `read_double()` calls for the 5 new fields.

7. **Config→Spec mapping** — In `sad_simulink_core.cpp`, extend `star_from()` or add mapping so `spec_.star.st_acq_rate` etc. receive the config values. Then in `sad_single_run.cpp` init (line ~588), map `spec_.star.st_acq_rate` → `tsp.acquisition_rate`, etc.

8. **Mask spec** — In `sad_mask_spec.m`, add 5 `row()` entries after `seed`, with `kinds = SENSOR` (={'acs','startracker'}), kind 'd'.

9. **Rebuild MEX** — Run `sad_build` in Matlab at `/Applications/MATLAB_R2026b.app`. This rebuilds `sfun_sad_block` and `sad_config_default` MEX files picking up the new struct layout.

10. **Regenerate library** — Run `make_library` in Matlab to regenerate `Matlab/lib/sad_lib.slx` with the new mask dialog fields on the SAD Star Tracker block.

11. **Verify** — Run `tests/test_library.m` and `tests/test_tierb.m` if they exist, to confirm masks match `sad_config_default()`.

## Risks
- `sad_sl_config` is a frozen ABI struct; appending fields is safe (ABI version stays 6 since it's append-only and defaults are 0).
- `make_library.m` requires the MEX files (`sfun_sad_block`, `sad_config_default`) to be built first — step 9 must precede step 10.
- Matlab must be launched from `/Applications/MATLAB_R2026b.app/bin/matlab`.
- `ScenarioSpec` is used by the Python C++ build too — adding fields with defaults 0 keeps existing code working.

## Validation
- All 11 C++ parity tests pass (already verified).
- `sad_build` completes without errors.
- `make_library` writes `Matlab/lib/sad_lib.slx`.
- `test_library.m` / `test_tierb.m` pass (mask defaults match `sad_config_default()`).
- The SAD Star Tracker block mask shows the 5 new fields with default 0.

## Open questions
- None. Design follows the existing `st_sigma`/`st_rate_cap`/`st_dropout`/`seed` pattern exactly.
