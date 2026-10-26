# QRAUKF Update Proposal — Terma T1 Star Tracker Complex Failure Modes (QRAUKF-002)

**Status:** Implemented (core API + estimator coupling); evaluation pending.
**Date:** 2026-10-26
**Depends on:** QRAUKF-001, Terma T1 star tracker model (`sad_terma_startracker`).

## 1. Motivation

The production attitude estimator (QRAUKF-001) was tuned against the
Basilisk `starTracker` model: a single Gaussian noise (σ = 1e-4 rad) plus
a 5 % random dropout and a simple keep-out/rate cap.  The new Terma T1
model (`docs/star_tracker_datasheet.pdf`) introduces richer, *structured*
failure modes:

1. **Sun-exclusion cone** (26 / 30 deg) — deterministic dropout driven by
   the Sun direction in the body frame, not a random draw.
2. **Slew-rate performance bands** — measurement noise grows ~10x across
   three bands (full < 0.5 deg/s, reduced < 1.5 deg/s, degraded < 3.0 deg/s)
   and the measurement is fully invalid above 3.0 deg/s.
3. **Acquisition delay** (< 10 s) — no valid measurement right after boot.
4. **Higher baseline accuracy** (~2.2 arcsec 3σ cross-boresight) with a
   temperature dependence (+30 / +50 C).

Treating all of these as the old "5 % random dropout + fixed R" model
wastes information (the filter cannot tell a sun-blinded step from a
random one) and mis-scales the measurement covariance (a fixed R is wrong
by up to 10x depending on the slew rate).

## 2. Proposed changes

### 2.1 Sun-exclusion-aware validity (predictive coasting)

The tracker already reports `q_valid = false` when the Sun is in the
exclusion cone.  The filter additionally receives `sun_dir_b` and
`sun_exclusion_deg` and recomputes validity itself, so a stale or
inconsistent tracker report cannot inject a bad measurement.  When the Sun
is in the cone the step is treated as a dropout (coast + bounded P
inflation), exactly as today.

**Code:** `QraUkfInput.sun_dir_b`, `sun_exclusion_deg`; `q_valid_eff` in
`qraukf_step`.

### 2.2 Rate-dependent measurement covariance R

Instead of a single `q_obs`, the filter now accepts the tracker's
effective 1σ for the current step (`meas_sigma`, carried by
`StarTrackerOutput.sigma` for both models) and seeds / resets `r_diag`
from `meas_sigma^2`.  When `meas_sigma` is not supplied, a fallback
maps `st_rate` (body rate magnitude) to the Terma T1 three-band sigmas
(2.8e-6 / 8.1e-6 / 2.9e-5 rad, floored at 3.5e-6 rad).

The online adaptation (`rho` blend toward the innovation target) is
unchanged; only the seed / reset point and the clamp-relevant scale move
with the tracker.

**Code:** `QraUkfInput.meas_sigma`, `st_rate`; `r_base` in `qraukf_step`;
`StarTrackerOutput.sigma` on both star tracker models; `sad_single_run.cpp`
wiring (`sto_.sigma`, `dyn_.w.norm()`).

### 2.3 Acquisition delay

The Terma tracker reports `q_valid = false` for the first
`acquisition_time` seconds.  No filter change is required: the existing
coast path handles it.  The filter's `initialized` flag simply stays
false until the first valid measurement arrives, so the filter cold-starts
on the first post-acquisition sample.

### 2.4 Huber / gate thresholds

The Huber threshold `huber_delta` and hard gate `gate_sigma` are currently
expressed in units of the (adapted) innovation covariance, so they scale
automatically with `r_diag`.  No structural change is needed; the CMA-ES
re-tune (§4) should revisit their numerical values against the Terma noise
floor, which is ~10x lower at low rate and ~10x higher at high rate than
the Basilisk model.

## 3. Files touched

- `cpp/estimation/sad_qraukf.h` — `QraUkfInput` new fields.
- `cpp/estimation/sad_qraukf.cpp` — `q_valid_eff`, `r_base`.
- `cpp/sensors/sad_sensor_startracker.h/.cpp` — `StarTrackerOutput.sigma`.
- `cpp/sensors/sad_sensor_terma_startracker.h/.cpp` — `TermaStarTrackerOutput.sigma`.
- `cpp/python_bindings/pybind_module.cpp` — expose new fields.
- `cpp/simulation/sad_single_run.cpp` — wire `sto_.sigma`, `dyn_.w`, `sun_dir_b`.
- `Embedded/include/sad_qraukf.h` — ABI parity.
- `tests/test_cpp_parity.py` — unchanged (existing tests still pass).

## 4. Evaluation plan (not yet run)

1. Re-run `optimization/qraukf_optimizer.py` with the Terma tracker enabled
   (`STAR_TRACKER_MODEL = 'terma'`) over the imu / actuator / hybrid
   variants; compare held-out RMS against the Basilisk-tuned params.
2. Monte Carlo campaign (`missions/run_monte_carlo.py`) reporting
   track-phase and settle-phase RMS, coast fraction, and reject rate.
3. Ablation: sun-exclusion only, rate-R only, both — to quantify each
   contribution.
4. Sensitivity to `acquisition_time` (0 / 5 / 10 s).

## 5. Open items

- Wire the real Sun direction into `sti_.sun_dir_b` in `sad_single_run.cpp`
  (currently zero, so sun-exclusion never triggers in mission runs).  This
  needs the sun ephemeris in body frame, which the sun module does not
  currently expose.
- Extend the same coupling to `sad_att_ukf` (production UKF) and to the
  Simulink star-tracker block ABI if the Terma model is exposed there.
- Re-tune CMA-ES parameters (§4.1) and update `config.py` QRAUKF_* defaults.
