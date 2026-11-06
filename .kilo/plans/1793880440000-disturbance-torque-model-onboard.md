# Plan: Onboard disturbance-torque model for QRAUKF (truth vs simplified versions)

## Goal

Add disturbance-torque feedforward to the QRAUKF Imu-mode predict step so the filter's process model accounts for disturbance angular acceleration instead of treating it as unmodelled error. For each of the 5 disturbance sources, implement two versions:

- **Complete / truth version**: used by the plant/simulator. Uses true attitude, true orbit position, true inertia, full physics model.
- **Simplified / onboard version**: used by QRAUKF. Uses *estimated* attitude (never true attitude), orbit position input, and a *deliberately wrong* nominal inertia (±5–10% scale). Simplified physics (e.g., lower-order Taylor expansion, spherical-Earth approximation, fixed-field fallback).

The gravity-gradient term computed onboard is added to the filter's predicted angular rate during propagation:
```
w = omega_meas - b_i + I_nom^{-1} * tau_gg_onboard(q_est, r_orbit_i, I_nom_wrong) * dt
```

This addresses the plan-identified root cause: the QRAUKF IMU baseline cannot reach the 1–2″ noise floor because disturbance torque (gravity gradient dominant) is unmodelled process error, inflating R and suppressing tracker influence. See `.kilo/plans/1793877315000-qraukf-imu-debug-and-report-fix.md` Risks section (out-of-scope item now in scope here).

## Context

### Files to modify

| File | Role |
|------|------|
| `cpp/dynamics/sad_disturbance.h` | Declare simplified model functions alongside complete ones |
| `cpp/dynamics/sad_disturbance.cpp` | Implement complete (truth) + simplified (onboard) models |
| `cpp/estimation/sad_qraukf.h` | Add orbit-position + inertia-wrong inputs + enable switch to QraUkfInput/QraUkfParams |
| `cpp/estimation/sad_qraukf.cpp` | Inject onboard disturbance acceleration into Imu predict step |
| `cpp/simulation/sad_single_run.cpp` | Wire DisturbanceOutput into QraUkfInput; supply r_orbit_i and wrong inertia |
| `cpp/estimation/sad_qraukf.h` (Embedded copy) | Mirror header changes |

### Existing code facts (read-only verification)

- `sad_disturbance.h:191`: `gravity_gradient_torque_b(DisturbanceInput, GravityGradientDisturbanceParams)` — complete truth version, uses `u.q_bi` (true attitude), `u.r_i` (true position), `u.inertia` (true inertia).
- `sad_qraukf.cpp:406-411`: Imu predict step uses `w = u.omega_meas - b_i` — no disturbance torque term.
- `sad_qraukf.cpp:413`: Actuator/hybrid predict step uses `w = s.omega_nom + b_i` — omega_nom integrated from `u.torque_cmd` only (line 479).
- `sad_qraukf.cpp:479`: `tq = u.torque_cmd - s.omega_nom.cross(Iw)` — commanded torque only, no disturbance.
- `sad_single_run.cpp:1032`: `qraukfi_.torque_cmd = tau` — passes commanded torque to QRAUKF.
- `sad_single_run.h:126`: `DisturbanceParams disturbance` — five sources in ScenarioSpec.
- `sad_disturbance_config.h:165`: PREFIRE-like preset enables gravity gradient only by default; all five enabled via preset.
- `sad_disturbance.cpp:28-38`: Gravity gradient complete model: `k * rb.cross(u.inertia * rb)`, `k = 3*mu/rn^5`.
- `sad_est_kernel.h:68-69`: EstimatorKernelOptions already has `torque_model_scale` / `torque_model_bias` (actuator/hybrid torque-model error emulation).

## Decisions

### D1: Orbit position source — INPUT PARAMETER (recommended)
Pass `r_orbit_i` (inertial position, m) as a `QraUkfInput` field each step, populated by the simulation from its orbit propagator (`dyn_.r`). Rationale: the simulation already integrates orbit truth; no need to duplicate orbit dynamics inside the filter. The filter still never sees true attitude — only `q_est` from its own state.

### D2: Which disturbances get onboard versions — ALL FIVE
Gravity gradient, drag, magnetic, third-body, SRP. Each gets a `*_onboard` simplified variant alongside the existing complete truth variant.

### D3: Where to inject — QRAUKF Imu predict step
Add onboard disturbance angular acceleration to `w` in the Imu predict step (sad_qraukf.cpp:406-411). For actuator/hybrid, add to `omega_nom` integration (sad_qraukf.cpp:479).

### D4: Deliberately wrong inertia — scale factor
`I_nom_wrong = I_nom * (1.0 + inertia_error_pct)` where `inertia_error_pct` ∈ [-0.10, +0.10], configurable per-axis or scalar. New `QraUkfParams` field.

### D5: Simplification approach per source

| Source | Complete (truth) | Simplified (onboard) |
|--------|-----------------|---------------------|
| Gravity gradient | `3*mu/r^5 * rb x (I*rb)`, true q, true r, true I | Same formula but: estimated q, `r_orbit_i` input, `I_nom_wrong`; optional spherical-Earth / first-order Taylor in `1/r` |
| Drag | Cannonball + exponential density fallback, true q/r/v, true area/cd | Fixed nominal density (no altitude lookup), estimated q, nominal area/cd, no CoP offset torque |
| Magnetic | Tilted-dipole fallback or injected B-field, true q | Fixed nominal B-field vector (body frame), estimated q, nominal dipole |
| Third body | Tidal accel Sun+Moon, true r | Force-only (no attitude torque), unchanged — no onboard attitude effect |
| SRP | Cannonball + conical Earth/Moon shadow, true q, true sun direction | Fixed sun direction (orbit-normal), estimated q, nominal area/cr, no shadow |

## Implementation plan (ordered tasks)

### Phase 1: Disturbance model interface (complete + simplified)

**Task 1 — Add simplified model declarations.** Add `*_onboard` function declarations to `sad_disturbance.h` mirroring each complete model, taking an onboard `DisturbanceInput` with estimated attitude and wrong inertia.
- File: `cpp/dynamics/sad_disturbance.h`
- Files: `cpp/dynamics/sad_disturbance.cpp`
- Success criterion: header compiles; simplified functions declared with `*_onboard` suffix

**Task 2 — Implement complete truth versions (unchanged behavior).** Verify existing complete models use only truth inputs (already the case). No behavioral change; add `// truth` annotation comments.
- File: `cpp/dynamics/sad_disturbance.cpp`
- Success criterion: existing unit tests / golden traces unchanged

**Task 3 — Implement simplified onboard versions.**
- Gravity gradient onboard: `tau_gg_onboard(q_est, r_orbit_i, I_nom_wrong)` — same formula, estimated inputs.
- Drag onboard: fixed nominal density, estimated q, nominal area/cd, no CoP torque.
- Magnetic onboard: fixed nominal B-field, estimated q, nominal dipole.
- Third body onboard: force-only (no torque) — unchanged from complete.
- SRP onboard: fixed sun direction, estimated q, nominal area/cr, no shadow.
- File: `cpp/dynamics/sad_disturbance.cpp`
- Success criterion: each onboard function returns finite values for nominal inputs; onboard != complete when inputs differ (wrong inertia, estimated q)

### Phase 2: QRAUKF interface + predict-step injection

**Task 4 — Extend QraUkfInput with orbit + disturbance inputs.** Add `r_orbit_i` (Vec3), `inertia_nom` (Mat3 or scale factor), `disturbance_enabled` (bool) to QraUkfInput. Mirror in Embedded header.
- File: `cpp/estimation/sad_qraukf.h` (+ Embedded copy)
- Success criterion: pybind bindings compile with new fields (bind in pybind_module.cpp if needed)

**Task 5 — Add wrong-inertia parameter to QraUkfParams.** `inertia_error_pct` (double, default 0.07 for ±7%), `disturbance_feedforward` (bool, default false).
- File: `cpp/estimation/sad_qraukf.h`
- Success criterion: new params exposed to Python bindings

**Task 6 — Inject onboard disturbance acceleration into Imu predict step.** In sad_qraukf.cpp:406-411, when `disturbance_feedforward` enabled and rate_source == Imu:
```
tau_gg = gravity_gradient_torque_b_onboard(...)
w = omega_meas - b_i + I_nom_wrong^{-1} * tau_gg * dt
```
Also handle drag/magnetic/SRP onboard torques summed into total disturbance torque.
- File: `cpp/estimation/sad_qraukf.cpp`
- Success criterion: filter predict step includes disturbance acceleration; builds cleanly

**Task 7 — Wire simulation to QRAUKF input.** In sad_single_run.cpp:1029-1037, populate `qraukfi_.r_orbit_i = dyn_.r`, `qraukfi_.inertia_nom = wrong_inertia`, `qraukfi_.disturbance_enabled = true`.
- File: `cpp/simulation/sad_single_run.cpp`
- Success criterion: single run produces onboard disturbance torque in filter predict; truth plant still uses complete model

### Phase 3: Estimator kernel + on-line hook (optional, QRAUKF-002 compatibility)

**Task 8 — Propagate new inputs through estimator kernel.** `sad_est_kernel.cpp` passes `r_orbit_i` and wrong inertia to QRAUKF input. `EstimatorKernelOptions` gets `inertia_error_pct`.
- File: `cpp/est_kernel/sad_est_kernel.{h,cpp}`
- Success criterion: estimator kernel runs with disturbance feedforward

**Task 9 — On-line tuner hook compatibility.** Verify QRAUKF-002 `replay_qraukf` / `TunerHook` still compiles with new QraUkfInput fields (default values preserve old behavior).
- File: `cpp/python_bindings/pybind_module.cpp`
- Success criterion: on-line hook unchanged behavior with defaults

### Phase 4: Validation

**Task 10 — Unit test: onboard vs complete divergence.** Call complete and simplified gravity-gradient with same position but different attitude/inertia; assert results differ by expected amount.
- File: new or existing test in `tests/`
- Success criterion: onboard ≠ complete when inertia wrong or attitude differs

**Task 11 — MC validation: IMU baseline with disturbance feedforward.** Run N=100 IMU variant with gravity-gradient-onboard enabled, wrong inertia ±7%. Compare track RMS p50 vs baseline (~53″).
- File: `Python/SAD_Project/optimization/qraukf_optimizer.py` (direct run_mission_batch call)
- Success criterion: track RMS p50 reduced vs no-feedforward baseline (target <30″, path to <10″)

**Task 12 — Full-disturbance MC (all five sources onboard).** Enable all five onboard disturbance models; run N=100 IMU variant. Confirm filter does not diverge (catastrophic divergence was documented without feedforward).
- File: same as Task 11
- Success criterion: no NaN/divergence; track RMS finite and improved vs no-feedforward

## Files affected

### Source (C++)
- `cpp/dynamics/sad_disturbance.h` — simplified model declarations
- `cpp/dynamics/sad_disturbance.cpp` — simplified model implementations
- `cpp/estimation/sad_qraukf.h` — QraUkfInput/QraUkfParams extensions
- `cpp/estimation/sad_qraukf.cpp` — predict-step injection
- `cpp/estimation/Embedded/include/sad_qraukf.h` — mirror header
- `cpp/simulation/sad_single_run.cpp` — wire orbit + wrong inertia to QRAUKF input
- `cpp/est_kernel/sad_est_kernel.h` / `.cpp` — propagate new inputs
- `cpp/python_bindings/pybind_module.cpp` — bind new fields (if Python exposure needed)

### Report
- `Report/full_disturbance.tex` — document truth vs simplified disturbance model split (Section 3.x)

### Data / artifacts
- `Python/SAD_Project/results_opt/` — new MC validation JSONs

## Risks & mitigations

- **Wrong inertia sign/magnitude destabilizes filter:** ±5–10% is small relative to disturbance magnitude; verify with Task 10 unit test and Task 11 MC before enabling all five.
- **Orbit position input is truth (not estimated):** acceptable per requirement — only attitude must be estimated; position from GPS/ephemeris is legitimately available onboard.
- **Third body / SRP have no attitude torque:** simplified versions are force-only; no filter effect — document as no-op.
- **Embedded header drift:** keep `Embedded/include/sad_qraukf.h` in sync with main header.

## Validation plan

- Task 10: onboard vs complete gravity-gradient differ with wrong inertia
- Task 11: IMU MC N=100 with GG onboard → track RMS p50 < 30″ (vs ~53″ baseline)
- Task 12: all-five onboard → no divergence, finite track RMS
- Build: `sad_estimation` + `sad_py` compile cleanly

## Out of scope

- Onboard ephemeris (orbit position comes as input from simulation)
- Drag/magnetic/SRP attitude-torque simplification beyond fixed nominal values (documented approximations)
- Online QRAUKF-002 retuning of disturbance-feedforward parameters (deferred)

## Open questions

None — all decisions resolved above. Ready to implement.
