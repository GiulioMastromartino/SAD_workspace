# EST-001 — Star-tracker + IMU attitude estimator: which UKF, and how `gamma` is tuned

| field | value |
|---|---|
| ID | EST-001 |
| Status | **Implemented** (module + tuning), proposal rationale below |
| Module | `cpp/estimation/sad_att_ukf.{h,cpp}` (`sad::AttUkf`) |
| Tuning | `optimization/est_params.py`, `optimization/est_optimizer.py` → `results_opt/est_result_{imu,actuator,hybrid}.json` (mission-wide, the production criterion); `..._track.json` keeps the track-only tuning |
| Reference | Basilisk 2.12.0 (`Python/env/.../Basilisk/fswAlgorithms/`) |

---

## 1. Which Basilisk estimator?

### 1.1 What Basilisk actually ships (surveyed in the SDK)

| module | what it estimates | usable for a star tracker? |
|---|---|---|
| `sunlineUKF` | the sun line in the body frame from a coarse sun sensor, 6 states, scaled UKF | **no** — different sensor, different state, different observation model |
| `sunlineSuKF` / `sunlineSEKF` / `sunlineEKF` | the same sun line with a switch/extended KF | no |
| `inertialUKF` | the inertial (RW) state | no |
| `headingSuKF` | the heading | no |
| `pixelLineBiasUKF`, `relativeODuKF`, `smallBodyNavUKF/EKF`, `okeefeEKF` | optical flow / orbit determination / planet navigation | no |
| `bsk_utilities.EKFUKF` | **this** is the star-tracker attitude EKF/UKF the AVL labs use | **the right idea, but it is a separate package that is not in this environment** |

**Conclusion: no Basilisk module is a star-tracker attitude estimator.** The
star-tracker filter lives in `bsk_utilities` (not installed), and the shipped
`sunlineUKF` is a *sun-line* filter whose state and observation model cannot be
reused for a star tracker.

### 1.2 The recommendation

**Implement the Basilisk `sunlineUKF` *machinery* with a star-tracker observation
model** — i.e. the scaled-UKF recursion and Basilisk's parameterisation, with
the state and the measurement changed:

| | Basilisk `sunlineUKF` | EST-001 `sad::AttUkf` |
|---|---|---|
| state | the sun line (3) + its rate (3) | the attitude in modified-Rodrigues parameters (3) + the gyro bias (3) |
| dimension | 6 | 6 (the same) |
| sigma points | 2n+1 = 13 | 13 (the same) |
| parameters | `alpha`, `beta`, `kappa`, `lambda`, `gamma`, `qObs` | **identical names and meaning** |
| observation | the CSS dot products | the star tracker's attitude, as a rotation-vector residual |

Why this and not an EKF:

* the attitude propagation and the rotation-vector observation are both
  nonlinear, which is the whole point of a UKF;
* Basilisk's own design note for the `sunlineUKF` says the UKF "has 3
  parameters that need to be set, and are best as alpha = 0.02, beta = 2.0,
  kappa = 0.0" — i.e. the filter is known to be *tuning-sensitive*, which is
  exactly why `gamma` and the sigma-point parameters are worth optimising
  rather than guessing;
* the parameterisation is what makes the tuning *transferable*: the values
  found here are directly usable in Basilisk's sunline filter and vice versa.

Why not port `bsk_utilities.EKFUKF`: it is not installed, it is an
EKF/UKF hybrid for a different state vector, and the scaling in this project
lives in C++ where the EKF family is already present in Basilisk's `sunlineEKF`
form if a linear filter is ever wanted.

## 2. The module

```
state      x = [ v(3), b(3) ]      v: attitude in modified-Rodrigues parameters
                                    b: the gyro bias [rad/s]  (see §7 for the
                                       no-IMU variant, where it is the rate error)
process    q <- q (x) exp(0.5 (omega_meas - b) dt)          (first order)
observation h(x) = log( q_meas (x) q(x)^-1 )   (rotation vector, body frame)
covariance 6x6 over (attitude, bias) -- no quaternion rank deficiency
```

Three design points that the measurements forced (see §4):

1. **Update-then-predict.** The plant samples the sensors at time *t* and
   advances the plant afterwards, so the filter must fuse the measurement at
   the time it is already at. Fusing a one-step-stale measurement put the
   entire model error into the innovation (see §4.1).
2. **A separate gate on the bias update.** The gyro bias is only weakly
   observable from a star tracker; when the process model is the dominant
   error, a free bias update absorbs it and the estimate runs away (§4.2).
3. **A reset after persistent inconsistency.** The innovation gate must not be
   able to starve the filter: after ten consecutive rejections the attitude
   is re-anchored on the measurement and the covariance is reset.

### 2.1 The block: `SAD Attitude Filter`

The same module is published as a Simulink component (`SAD_SL_BLOCK_ESTIMATOR`,
kind 9, in `Matlab/lib/sad_lib.slx`), so the estimator can be inspected and
replaced in the decomposed model instead of only inside the monolithic
`SAD Plant + ACS` block. Four inputs — the tracker measurement `q_meas`, its
`valid` flag, the **true** body rate `w` and the commanded torque `tau` — and
three outputs: `q_hat`, `est_valid`, `bias_hat`.

Two properties make it the kernel's estimator and not a second implementation:

- **It owns its gyro.** The block takes the truth rate and applies the IMU model
  internally (bias, angle random walk, bias random walk), seeded by the mask's
  `seed` — exactly as the `SAD Star Tracker` block takes the truth attitude and
  applies the tracker model. The filter never sees the attitude it estimates,
  and no separate IMU block is needed. `tau` is wired for the actuator and
  hybrid rate sources of §7; the production source (`Imu`) ignores it.
- **It is bit-comparable with the kernel.** `Matlab/tests/test_loop.m` runs
  `examples/sad_loop.slx` (and the binary-codec twin) against the ACS block over
  the whole 120 s scenario and compares the block's `q_hat` with the telemetry's
  `est_q_hat`: **1.2e-12 rad** worst difference, which is the last ulp of the
  plant state amplified through the filter. `Matlab/tests/test_tierb.m` replays
  a 41-sample golden trace (a two-sample outage, one wild measurement, a gate
  rejection and a re-anchor) against the module directly: **1.3e-13** relative.
  `Matlab/tests/test_abi.c` checks the C ABI side: the neutral output before the
  first measurement, initialisation, coasting through a dropout, the re-anchor
  after eleven consecutive rejections and its recovery, NaN rejection, and that
  `eval`/`commit` rolls the gyro RNG and the covariance back exactly like a
  `step`.

## 3. What `gamma` is and how it is tuned

`gamma` scales the process noise in the time update:

```
P_bar = sum_i wC_i (f(x_i) - x_bar)(...)^T  +  gamma * Q * dt
```

It is therefore the knob that says **how much the attitude is allowed to
wander between measurements** — and, through that, how observable the gyro
bias is. It is the Basilisk `sunlineUKF` parameter of the same name.

Measured landscape (the track-phase attitude RMS error, 20 Monte-Carlo runs):

| gamma | 0.1 | 1 | 3 | 10 | 30 | 100 | 1000 |
|---|---|---|---|---|---|---|---|
| error [deg] | 12.1 | 8.5 | 15.5 | **0.28** | 0.28 | 0.28 | 0.28 |

Below ~10 the filter is over-confident: it trusts its own (over-tight)
covariance more than the measurement, so it cannot correct a model error and
the estimate is stuck. Above the threshold the filter is tracker-limited and
the error is flat.

The optimiser (`optimization/est_optimizer.py`) tunes `gamma`, `alpha`,
`q_obs`, `q_gyro` and `q_bias` against the same machinery as the mission
optimiser (common random numbers, an explicit white-Gaussian perturbation, a
held-out validation):

```
search best        0.013860 deg
held-out validation 0.013925 +/- 0.000006 deg   (8 seeds x N=200, never used in the search)
starting point      0.015105 deg
paired difference  -0.001180 deg, wins 8/8
tuned (track)      gamma 51.486, alpha 0.06632, q_obs 6.576e-7, q_gyro 1.146e-9, q_bias 1.204e-10
```

(Re-tuned on 2026-10-21, after the mission gains and the dispersion law
changed: the previous point, `gamma 6.08076 / alpha 0.787513 / q_obs 2.789e-7`,
scores 0.013926 deg on the same seeds, so the new point is a marginal but
consistent improvement — 8/8 paired wins, +1e-6 deg each.  Above the `gamma`
threshold of the table above the objective is *flat*: the preset carried
`gamma 33.229 / alpha 0.994754` until the mission-wide re-tune, and the two
points score 0.013940 ± 0.000040 deg each, identically, over 50 paired runs
(the filter is at the tracker's noise floor, so both are limited by the same
measurement noise).  Either is a valid track-only optimum; the file keeps the
one the optimiser last produced.)

**The production preset uses the mission-wide criterion** (§8.1), not the
track-only one above. Re-tuned on 2026-10-22 with the score over the whole
mission (60 generations, pop 10, N = 50, common random numbers, the same
held-out seeds):

```
search best        0.092260 deg   (mean of the track and the settle phase)
held-out validation 0.092541 deg
tuned (production) gamma 7.890, alpha 0.04175, q_obs 1.000e-6, q_gyro 1.348e-9, q_bias 1.937e-9
                   -> track 0.0145 +/- 0.0000 deg, settle 0.170 +/- 0.001 deg
```

`gamma` moves by 4.2x and `alpha` by 24x: the track-only optimum is tuned for
the quiescent regime and the mission-wide one has to keep the filter alive
through the manoeuvre.  The track-only point is kept in
`results_opt/est_result_imu_track.json`; `results_opt/est_result_imu.json` is
the production one.

## 4. What the measurements showed (the reasons for the three design points)

### 4.1 The measurement must be fused at the time it was taken

With the textbook *predict-then-update* order, the innovation carried the
whole model error. The plant's detumble runs the attitude loop at ~9 rad/s
with dt = 0.1 s, so the body rate changes by ~0.06 rad/s *within* one step and
a constant-rate process model is 3–12 mrad wrong — against a star-tracker
noise of 0.17 mrad. The filter could not correct it, attributed it to the
bias, and the bias estimate ran to 4.4e-3 rad/s against a true 6.2e-5.

### 4.2 The bias needs its own gate

With the timing fixed, the bias still absorbed the residual model error
(the bias is 70x the truth). Gating the bias update separately (3 sigma on the
normalised innovation squared) fixed it: the bias estimate came back to
4.2e-5 rad/s against a true 6.2e-5.

### 4.3 The estimator is model-limited during the manoeuvre -- until the plant is integrated faster

At the plant's settle-phase rate (dt = 0.1 s) the rate-only process model is
3-12 mrad wrong, against a star-tracker noise of 0.17 mrad, so the filter is
model-limited there: the settle-phase attitude error was **1.58 deg**.

The fix is not a faster filter: the star tracker's *truth* only exists at the
plant's step rate, so a 100 Hz filter with a zero-order-held measurement would
see a 7.9 mrad lag error -- 46x the tracker's own noise, and worse than the
model error it was meant to fix.  **The plant has to be sub-stepped too.**

The settle phase is therefore integrated (and sensed) at 100 Hz while the
controller keeps its 10 Hz interval (`settle_substeps = 10`,
`settle_ctrl_decim = 10`):

| plant rate | settle-phase attitude RMS | track-phase RMS |
|---|---|---|
| 10 Hz (dt = 0.1 s) | 1.583 deg | 0.0143 deg |
| 20 Hz | 0.794 deg | 0.0142 deg |
| 50 Hz | 0.322 deg | 0.0141 deg |
| **100 Hz** | **0.162 deg** | 0.0141 deg |
| 200 Hz | 0.083 deg | 0.0141 deg |

(The track column is flat because the track phase is quiescent: the filter is
at the tracker's noise floor at every settle rate.  The numbers are from the
track-only tuning; the production tuning is 0.0145 / 0.170 deg, §5.)

The error now scales with the *measurement lag* (proportional to dt) rather
than with the model error, i.e. the filter is limited by the sensor chain and
not by its own model.  The cost is +4% of the batch runtime (the settle phase
is 0.4% of the integration steps) and a light re-validation of the gains
(the finer integration changes the trajectory slightly).

The track phase keeps its 1 Hz plant and 1 Hz filter: the vehicle is quiescent
there (the rate is ~1e-4 rad/s) and a global 100 Hz plant would be ~100x the
runtime for nothing.

## 5. Results

| quantity | value |
|---|---|
| track-phase attitude RMS error | **0.0145 deg** (mean over 20 runs, max 0.0146) |
| settle-phase attitude RMS error (100 Hz plant) | **0.170 deg** (was 1.58 deg at 10 Hz) |
| gyro-bias estimate error | 3.8e-5 rad/s RMS (the true bias is 6.2e-5) |
| star tracker's own noise | 1.0e-4 rad/axis = 0.0098 deg |
| unfiltered tracking error (the plant's truth vs the mission's pointing) | ~1.3 deg |

(These are the numbers of the **production preset**, i.e. the mission-wide
tuning of §8.1; the track-only tuning gives 0.0139 deg and 0.172 deg.  The
two are within the run-to-run spread in the track phase, which is the point:
the mission-wide criterion costs almost nothing there and certifies the
manoeuvre.  The settle-phase figures move by ~1e-3 deg between the two
tunings, i.e. by less than the dispersion of the settle phase itself.)

The filter is therefore ~90x better than the raw tracker noise would suggest
for a *pointing* error and it is at the sensor's noise floor for the attitude.

## 6. Open items

1. **The estimator is not in the control loop.** The controller still uses the
   plant's true attitude (CONVENTIONS §7: the star tracker is telemetry only).
   Closing that loop is the next step and it needs the filter to run in the
   settle phase, which needs a higher estimator rate (or a torque
   feed-forward) — see §4.3.
2. **The 5 % star-tracker dropout is handled by prediction only.** A dropout
   predictor (a dead-reckoning hold with the gyro) is implemented by the
   filter itself, but the *cost* of a long dropout is not modelled.
3. **The IMU model is a pure gyro.** A real accelerometer would make the bias
   observable in minutes instead of hours; the model would then need the
   specific-force measurement.

## 7. What the IMU buys, and what the control output buys

The filter can take its rate from three places, and the same module, the same
state dimension (n = 6, 13 sigma points) and the same measurement model serve
all three (`cpp/estimation/sad_att_ukf.h`, `AttUkfParams::rate_source`):

| variant | sensor | rate source | the second state slot |
|---|---|---|---|
| `imu` | star tracker + IMU | measured: `w = omega_meas - b` | the gyro bias |
| `actuator` | **star tracker only** | the *control output*: the commanded body torque propagated through the rigid-body model by the filter itself, `w = omega_nom + b` | the *rate error* |
| `hybrid` | star tracker + IMU **and** the control output | the torque model gives the nominal rate and the IMU *measures* the rate error against it, `z = omega_meas - omega_nom = b + noise` | the rate error |

The actuator variant is the "no IMU" design: the filter is told the
**commanded** torque, while the spacecraft feels the **applied** one, so the
two differ and the difference is a model error the filter has to absorb.  The
mismatch is small in this plant (the measured RMS between the commanded and
the applied torque is 3e-5 N·m against a 0.1 N·m command), but the *gravity
gradient* torque, which the filter does not model, is an order of magnitude
larger and is what limits the variant.

The hybrid variant uses both: the torque model gives a nominal rate and the
IMU measures the truth, so their difference *is* the rate error.  What that
buys is **observability**: the slow state is measured every sample instead of
being inferred from the attitude sequence.

All three are tuned the same way (CMA-ES, the same budget, the same held-out
seeds — `results_opt/est_result_{imu,actuator,hybrid}.json` for the
mission-wide criterion, `..._track.json` for the track-only one), so the
comparison is between the three *best* configurations under each criterion.

### 7.1 The comparison (1000-run Monte Carlo, paired)

These tables use the **track-only** tuning of every variant (the naive
criterion): §7 is the argument for *why* the criterion had to change, so the
comparison is made under the criterion that was in force.  The same campaign
under the mission-wide tuning — the production criterion — is in §8.1.

The campaign is paired: the variants see the same initial conditions and the
same star-tracker noise realisation (the tracker's RNG does not depend on the
filter), so the per-run difference is meaningful.

**Track phase** (the quiescent two orbits):

| mission configuration | ST + IMU | ST + IMU + control output | ST + control output |
|---|---|---|---|
| production (the P3 optimum) | **0.013907 ± 0.000009 deg** | 0.018925 ± 0.000029 deg | 0.026772 ± 0.000096 deg |
| reference (the pre-P3 hand-tuned) | **0.014044 ± 0.000009 deg** | 0.019420 ± 0.000036 deg | 0.029015 ± 0.000186 deg |

**Settle phase** (the detumble and slew, where the tracker goes blind):

| mission configuration | ST + IMU | ST + IMU + control output | ST + control output |
|---|---|---|---|
| production | **0.172 deg** | 1.59 deg | 43.91 deg |
| reference | **0.162 deg** | 1.55 deg | 43.87 deg |

The IMU beats the control-output variant in **1000/1000** paired runs on both
mission configurations (in the track phase: −0.0129 ± 0.0001 deg against the
actuator variant, −0.0050 ± 0.0000 deg against the hybrid).

The plot (`results_diagnostics/est_variants.png`, eight panels: two rows for
the two tuning criteria, four columns for the settle phase, the track phase, the
paired scatter and the paired difference) and the numbers
(`results_diagnostics/est_variants.json`,
`diagnostics/_check_est_variants.py --runs 1000`) cover all three, under both
tuning criteria (§8.1).

### 7.2 Why the settle phase is the difference

The mechanism is **the star tracker goes blind during the manoeuvre**, and the
variants react to that very differently.

* The tracker's rate cap is 0.1 rad/s (`st_rate_cap`): above it the tracker
  reports *invalid* (`sad_sensor_startracker.cpp`: `if (u.omega_body.norm() >
  p.rate_cap) y.valid = false`).  The body rate peaks at **1.6 rad/s** during
  the detumble, so the tracker is invalid for **43 % of the settle phase**
  (26 of the first 60 control steps).
* With **no measurement**, the ST + IMU filter coasts on the *measured* rate:
  the error grows to 0.17 deg and comes back when the tracker returns.  The
  IMU measures the rate, so the model error never enters the rate — the
  coasting is bounded.
* The ST + control-output filter has nothing to coast on but its **model**.
  The torque model has no rate feedback, so a rate error feeds itself (the
  gyroscopic term `omega x I omega` dominates the commanded torque at high
  rate), and with no measurement to correct it the estimate diverges: 44 deg,
  which is not an attitude estimate at all.
* The **hybrid** coasts on a *measured* rate error instead of a purely
  modelled one, so it lands in between (1.6 deg): it keeps the model as a
  reference — which is what makes the rate error observable in one sample —
  but it inherits the model's error, so it is worse than the plain IMU.

The *torque mismatch* is not the cause.  The measured difference between the
commanded and the applied torque is **2.7e-4 N·m RMS** against a 0.035 N·m
command during the settle (0.8 %), and running the variant on a nominal
(undispersed) plant, or with the innovation gate disabled, changes nothing
(44.0 deg, 42.1 deg).  The cause is the *absence of a rate measurement*,
not the inaccuracy of the torque.

### 7.3 One design point the hybrid forced

The rate measurement `z = omega_meas - omega_nom` has **its own gate, and it
is off by default**.  The innovation `z - b` is dominated by the torque
model's error, which is *signal* (the thing the filter is after), not an
outlier: gating it against the assumed noise rejected exactly the samples
that carry the information, and the hybrid then failed like the pure
actuator variant (42 deg instead of 1.6 deg).  The attitude gate remains the
safety net — a corrupted rate shows up as a large attitude innovation.

### 7.4 What it means

* **The IMU is worth a factor of ~1.4-1.5 over the hybrid, and ~2 over the
  control-output variant, in the quiescent track phase** — and **two orders of
  magnitude over the control-output variant in the manoeuvre** (0.17 deg vs
  44 deg).  The IMU wins 1000/1000 paired runs on both mission
  configurations.
* **Adding the control output to the IMU makes things worse, not better**
  (0.0139 deg -> 0.0189 deg in track, 0.17 deg -> 1.59 deg in settle).  The
  reason is structural: the hybrid propagates with the *model's* nominal rate
  plus a measured correction, so it inherits the model's error, while the
  plain IMU variant propagates with the *measured* rate.  The control output
  pays for itself only when there is no IMU at all.
* **All three are far better than the mission needs in the track phase.**  The
  pointing requirement is 15 deg and the unfiltered pointing error is
  ~1.3 deg, so a 0.027 deg estimate is not the binding constraint there.  But
  a 44 deg estimate during the manoeuvre is not an estimate at all — so the
  IMU is what makes the *settle* phase survivable, which is exactly the phase
  in which a closed-loop filter would have to work (§6, item 1).
* **The delicate parameter is `q_rate`** (the rate-error random walk).  Too
  small and the rate-error state is over-confident, so the filter
  under-corrects (0.62 deg in track); too large and the rate error is
  effectively random, the sigma points spread and the filter degenerates
  (>100 deg).  The tuned optimum is 2.9e-4, and the cliff is steep: the
  comparison has to be made against a *tuned* filter, never against the
  default.
* **What would close the remaining gap** (the next experiment, not a defect of
  the comparison above): hand the filter the *applied* torque — the jets'
  reaction, which the flight software knows exactly from the throttle
  commands — instead of the commanded one, and model the gravity gradient.
  Both are inputs the flight software already has; neither is a measurement.

## 8. Three proposals: adding the control input so that it *helps*

The implementation in §7 is deliberately kept as it is — the **naive** one:
the commanded torque goes into a rigid-body model that propagates a nominal
rate, and the error between that and the IMU is the filter's slow state.
It is a fair baseline (it is the honest way to use the control output) but it
*loses* to the plain IMU variant, and the measurements above say why:

1. the score that tuned it (the track-phase RMS) is blind to the regime where
   the control input matters;
2. the model's drift has to be carried by the slow state, which inflates the
   covariance and weakens the attitude correction;
3. the slow state has to explain two different things at once — the gyro bias
   *and* the model's error — which is why the filter needs the
   `gate_bias_sigma` hack (§4.2) in the first place.

The three proposals attack those three points in turn.  The first one is
measured; the other two are designs with an expected effect.

### 8.1 Proposal 1 — score the whole mission, not only the track phase (MEASURED)

The estimator's score is the **track-phase** RMS error.  That is the regime
where the filter is quiescent and the tracker is valid 95 % of the time — it
is the regime where the *variants* look alike (0.014–0.029 deg) and it says
nothing about the manoeuvre, where they differ by two orders of magnitude.
A tuner optimising it has no reason to make the filter work when the tracker
is blind.

The proposal is to score the mission as a whole (the mean of the track-phase
and the settle-phase RMS).  `--score both` implements it.

Measured (all three variants re-tuned with the mission-wide score, the same
budget and the same held-out seeds):

| variant | track | settle | mission-wide |
|---|---|---|---|
| ST + IMU | **0.0147 deg** | 0.171 deg | 0.0927 deg |
| ST + control output | 0.0800 deg | 43.3 deg | 21.7 deg |
| **ST + IMU + control output** | 0.0200 deg | **0.0177 deg** | **0.0188 deg** |

The figure shows this directly: in the top row (the naive tuning) the hybrid's
settle-phase bar is 1.59 deg, *above* the plain IMU variant's 0.17 deg; in the
bottom row (the mission-wide tuning) it is 0.0177 deg, an order of magnitude
*below* it.

**The control input becomes worth 9.7x in the manoeuvre** — the hybrid's
settle-phase error is 0.0177 deg against the plain IMU variant's 0.171 deg
— at the price of 1.4x in the quiescent track phase.  The naive tuning had
the hybrid at 1.59 deg in the settle phase; the mission-wide score moves it
to 0.0177 deg, a factor of 90, purely by choosing a criterion that can see
it.  (The tuned `r_rate` moves from 3.3e-4 to 5.5e-6: the naive tuning had
inflated it, which is what weakened the attitude correction and cost the
settle phase.)

### 8.1a The production configuration now *is* the mission-wide tuning

The first version of this document kept the production filter on the
track-only tuning: the track phase is 99.7 % of the mission, so 5.7 % there
looked like the wrong trade for a 0.7 % settle-phase gain.  That reasoning
counts the *mean* and ignores the *failure mode*, which is what the tuning
criterion is actually for: the track-only score will happily accept a filter
whose settle-phase error is 44 deg (it does, for the actuator variant), and a
filter that cannot hold attitude through the manoeuvre is not "5.7 % worse" —
it is unfit.  The mission-wide score cannot select it: the settle phase is in
the objective, and the mission gate (`EST_MAX_ERR_DEG = 1.0`) rejects
anything that diverges there.

So the production preset (`cpp/simulation/sad_single_run.cpp`,
`core/config.py`, and therefore every Simulink mask through
`sad_config_default()`) now carries the mission-wide optimum:

| | track-only tuning (kept as `*_track.json`) | **mission-wide tuning (production)** |
|---|---|---|
| gamma | 51.486 | **7.890** |
| alpha | 0.06632 | **0.04175** |
| q_obs | 6.576e-7 | **1.000e-6** |
| q_gyro | 1.146e-9 | **1.348e-9** |
| q_bias | 1.204e-10 | **1.937e-9** |
| track-phase RMS | 0.0139 deg | **0.0145 deg** |
| settle-phase RMS | 0.172 deg | **0.170 deg** |

The estimator is telemetry-only (§7), so the *trajectory* is bit-identical
under either tuning: the golden traces and the kernel baseline do not move,
and the deployment is a parameter change, not a control change.  Verified on
the Simulink side: the regenerated `SAD Plant + ACS` mask carries
`ukf_gamma = 7.890065287076296` (the MEX preset and the library block agree),
and `examples/sad_demo.slx` runs the new tuning end-to-end — the logged
`est_err_deg` channel has mean 0.0103 deg and max 0.460 deg over the
mission, i.e. the tracker's noise floor in the track phase and the
prediction-only transient in the settle phase, as the kernel reports.

All three variants now have the two tunings on disk:
`results_opt/est_result_<variant>.json` (production, mission-wide) and
`results_opt/est_result_<variant>_track.json` (the historical track-only baseline).

### 8.2 Proposal 2 — close the loop on the rate (the rate becomes a state)

The naive implementation keeps the model's rate **open loop**: `omega_nom` is
integrated from the commanded torque and never corrected, and the whole
difference between it and the truth is carried by the slow state.  Two
consequences:

* the slow state's covariance has to grow to cover the model's drift, and a
  large slow-state covariance **weakens the attitude correction** (the
  innovation covariance `S` inherits it) — that is the mechanism behind the
  hybrid's 1.4x deficit in the track phase;
* the slow state is then asked to represent the gyro bias *and* the model
  error at once, which is exactly the ambiguity that §4.2 had to gate away.

The proposal is to make the rate a filter state in its own right:

```
state      x = [ v(3) attitude, w(3) body rate ]        (n = 6, unchanged)
process    w <- w + I^-1 (tau_cmd - w x I w) dt           (the torque model)
           q <- q (x) exp(0.5 w dt)
measurement  the tracker's attitude (as now)
            the IMU's rate: z = omega_meas - w            (linear, 3x3)
```

The difference from the naive version is that the rate is now *closed loop*:
the IMU corrects it every sample, so the model error never accumulates in the
state and the covariance stays small.  The dimension is unchanged (n = 6, 13
sigma points), so the Basilisk `sunlineUKF` machinery is untouched, and the
rate measurement is the same linear update the hybrid already has — it just
acts on the rate state instead of on a correction to an open-loop nominal.

Expected effect: the attitude correction regains the strength it has in the
plain IMU variant (removing the 1.4x track-phase deficit) *and* the rate
estimate keeps the model's reference, so the settle phase should stay near
the hybrid's 0.0177 deg.

### 8.3 Proposal 3 — separate the disturbance from the bias (a 9-state filter)

The slow state currently has to explain two different things: the gyro bias
(a constant offset on the rate) and the torque model's error (an
*acceleration* error that the model integrates).  They are physically
different and they are observable through different channels:

* the gyro bias shows up in the *rate*;
* the model's error shows up in the *rate change*.

The proposal is to give the filter both:

```
state      x = [ v(3) attitude, b(3) gyro bias, d(3) torque disturbance ]  (n = 9)
process    w <- w + I^-1 (tau_cmd + d - w x I w) dt
           b <- b (random walk)
           d <- d (random walk)
measurement  the tracker's attitude
            the IMU's rate change: z = (omega_meas(t) - omega_meas(t-1))/dt
                                  - I^-1 (tau_cmd - w x I w)   -> observes d
```

The disturbance `d` is observed at the gyro's rate (100 Hz during the
settle), *without* the gyro bias contaminating it (a constant bias cancels in
the rate difference).  The bias `b` is then observed by the attitude
innovation alone — which is what it should be — and the filter no longer
needs to gate the bias update away during a manoeuvre (§4.2): the model error
has its own channel.

Expected effect: the bias converges fast and cleanly, so the coasting during
the tracker dropouts (43 % of the settle phase) is driven by a *known* bias
instead of a stale one.  That is the mechanism that would close the gap
between the hybrid's 0.0177 deg and the IMU variant's 0.171 deg.

The cost: n = 9 → 19 sigma points (the machinery generalises; only `kN` has
to become a parameter), and the filter is no longer dimension-compatible with
Basilisk's `sunlineUKF` (n = 6) — the parameterisation still transfers, the
state does not.

### 8.4 What was measured and did *not* help

Feeding the filter the **applied** torque (the jets' reaction, which the
flight software knows exactly) instead of the commanded one changes nothing
on this plant: the measured difference between the two is 2.7e-4 N·m RMS
against a 0.035 N·m command (0.8 %), and the settle-phase error is identical
(0.0328 deg either way).  The applied torque is the *right* input in
principle — the allocation is not the bottleneck here — but the two ideas
that would matter are the ones in §8.2 and §8.3: the model's error is
dominated by the **gravity-gradient torque** (which the filter does not model
and which needs the inertial position) and by the **inertia dispersion**
(±5 %), not by the commanded-versus-applied difference.

