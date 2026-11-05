# Plan: Disturbing-torque comparison script (Basilisk, Sun-synchronous orbit)

## Goal

Write a Python script that uses Basilisk modules to simulate and compare **all possible disturbing torques** acting on the project's 6U CubeSat in a 600 km Sun-synchronous orbit, running each torque individually and combined, with independent analytical validation and per-torque magnitude reports.

## Context

- Basilisk 2.12.0 is installed in `Python/env/` (site-packages `Basilisk/`) with disturbing-torque modules: `GravityGradientEffector`, `cannonballDrag`, `radiationPressure`, `magneticFieldWMM`, `magneticFieldCenteredDipole`, `NBodyGravity`, `extForceTorque`
- Project spacecraft config: `Python/SAD_Project/core/config.py` — 6U CubeSat, MASS=8 kg, dims 0.10×0.20×0.30 m, inertia from geometry, ALTITUDE=600 km SSO, MU_EARTH/R_EARTH constants
- Existing lab pattern (`Labs/lab6.py`, `lab7.py`): heyoka model + independent SciPy DOP853 cross-check, max/RMS deviation vs tolerance, CSV + figure outputs, nonzero exit on tolerance failure
- User confirmed all recommended design choices

## Confirmed design decisions

1. **Attitude reference mode:** sun-pointing (body z / solar-array normal tracks the Sun vector). Standard for SSO; maximizes SRP torque exposure.
2. **Disturbance torque set (all available):**
   - Gravity gradient (`GravityGradientEffector`)
   - Atmospheric drag, cannonball model (`cannonballDrag`)
   - Solar radiation pressure, cannonball model (`radiationPressure`)
   - Magnetic torque — residual dipole via `extForceTorque` / magnetic field from `magneticFieldWMM`
   - Third-body gravity (Sun/Moon tidal) via `NBodyGravity`
   - Earth albedo / IR radiation pressure (`earthRadiationModel` / `albedo`)
   - Combined case: all torques active simultaneously
3. **Analytical validation:** hand-computed torque magnitude estimates per disturbance (formula-based) compared against Basilisk output; report max/RMS deviation vs tolerance (mirroring lab validation pattern).
4. **Duration:** 5 orbits (~8 hours at 600 km SSO) per run.
5. **Spacecraft model:** project 6U config from `core/config.py`.

## Implementation plan (ordered tasks)

### 1. Probe Basilisk module APIs
- Verify import of each disturbance module from `Python/env/bin/python`
- Confirm public settable properties for each effector (area, coeffReflection, projectedArea, dragCoeff, muPlanet, r_PN_N, etc.)
- Confirm `extForceTorque` supports applying an external body torque via message input
- Confirm `RadiationPressure` cannonball model selection (`setUseCannonballModel`)
- Confirm `NBodyGravity` supports Sun/Moon as third bodies
- Confirm `earthRadiationModel` / `albedo` availability and API

### 2. Create `Python/disturbing_torques.py` (new script)
Structure modeled on `Labs/lab6.py`:

- **Imports & constants:** reuse `MU_EARTH`, `R_EARTH`, `ALTITUDE`, `MASS`, `INERTIA` from `core/config.py`; Sun-synchronous mean motion `n = sqrt(MU/R^3)`
- **Spacecraft model:** Basilisk `spacecraft.Spacecraft` with the 6U inertia and mass; sun-pointing attitude law (body z tracks Sun vector via `sunEphemerisInMsg` / planet ephemeris)
- **Orbit:** circular SSO at 600 km; initial ECI state from `R0_ECI`/`V0_ECI` pattern
- **Torque factory:** one function per disturbance, each returning a configured Basilisk effector + logger for its torque output message:
  - gravity gradient
  - cannonball drag (needs atmosphere model `exponentialAtmosphere`/`msisAtmosphere` for density)
  - cannonball SRP (needs sun ephemeris + eclipse for shadow)
  - magnetic residual dipole (fixed body dipole moment + WMM field)
  - third-body (Sun + Moon via `NBodyGravity`)
  - albedo/IR (`earthRadiationModel`)
- **Combined case:** all effectors active on the same spacecraft
- **Basilisk simulation loop:** `Simulation` class with `satellite` dynamics, each effector linked in states, integrated with `RunRunRun` / `simulate` for 5 orbits, polling at fixed dt
- **Torque logging:** log each effector's `torqueExternalPntB_B` (or equivalent output message) at every poll; record per-axis and magnitude time series
- **Analytical estimates:** closed-form torque magnitude formulas per disturbance:
  - GG: `tau_gg = 3 n^2 |(I_z - I_y)| sin(2θ)` max ~ `3 n^2 ΔI`
  - drag: `tau_d = 0.5 ρ v^2 C_d A * cp_offset`
  - SRP: `tau_srp = (F_srp/c) A C_r * cp_offset`, shadow-aware
  - magnetic: `tau_m = m × B`
  - third-body: tidal `~ 2 GM_moon r_sc / d^3 * ΔI` type scaling
  - albedo/IR: fraction of solar flux × Earth projected area × albedo factor
- **Validation:** compare Basilisk per-torque peak magnitude vs analytical estimate; report max/RMS deviation and pass/fail vs tolerance (e.g. 20% of estimate or 1e-6 N·m absolute)
- **Reports:** per-torque table (peak |τ| [N·m], RMS, mean, per-axis peaks), combined case vs sum of individuals (linearity check), validation table
- **Outputs:** CSV traces in `Python/results/disturbing_torques/`, optional figures (matplotlib, Agg backend) if available

### 3. Run the script
- Execute with `Python/env/bin/python Python/disturbing_torques.py`
- Confirm nonzero-exit behavior on validation failure
- Inspect CSV outputs and figures

### 4. Validate against tolerance
- All per-torque Basilisk-vs-analytical deviations within tolerance
- Combined case approximately equals vector sum of individuals (within numerical integration error)
- Exit code 0 on success

## Files affected

- **New:** `Python/disturbing_torques.py` — main script
- **New:** `Python/results/disturbing_torques/` — CSV traces + figures (created at runtime)
- **Read-only reference:** `Python/SAD_Project/core/config.py`, `Labs/lab6.py`, `Labs/lab7.py`

## Risks & mitigations

- **Basilisk effector property names differ from SWIG docs:** probe each module first (Task 1) before hardcoding property sets.
- **Sun-pointing attitude requires sun ephemeris + planet ephemeris modules:** link `planetEphemeris`/`spiceInterface` for Sun vector; if unavailable, fall back to a circular-orbit analytical Sun direction.
- **Drag/SRP need atmosphere density + eclipse shadow:** wire `exponentialAtmosphere` for density and `eclipse` for shadow factor; degrade gracefully (constant density, no eclipse) if message subscription fails.
- **Magnetic torque needs a dipole moment:** model residual spacecraft dipole as a fixed body-frame vector (parameter, tunable).
- **Third-body gravity needs ephemerides:** use `NBodyGravity` with Sun/Moon planet names; fall back to analytical tidal estimate if ephemeris loading fails.
- **Figures require matplotlib:** wrap import in try/except like `Labs/lab6.py` (`make_plots`); skip figures if missing.

## Validation plan

- Per-torque: `|τ_basilisk - τ_analytical|` max and RMS vs tolerance; print pass/fail
- Combined case: compare combined torque time series against vector sum of individual torques; report max deviation
- Conservation sanity: with all torques disabled, attitude/rates remain constant (torque-free check)
- Exit code: 0 if all validations pass, 1 otherwise

## Open questions (none blocking)

None — all five design decisions confirmed by user.
