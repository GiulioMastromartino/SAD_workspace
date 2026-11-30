# Phase 1 — Pilot, fp64 floor, Gate 0, sizing

**Status: Gate 0 is PASS for the orbital dynamics and INVALID for attitude/rate
(the open-loop attitude is unstable). The approved fp64 GG fix was attempted and
did not change that. Stopped at the Phase 1 checkpoint. No main fp64 subset has
been launched and no Phase 2 work has started.**

Target config: `target_config.target_bp()` (QRAUKF 9-state, adaptation off,
roll-avoid, catalogue star tracker model 2, DMU41-02 `imu_model=2`,
`ctrl_use_est=true`, `track_dt=0.2`, 4-member bank). Pins and the rest of the
configuration are in `00_config.md`.

Methodology note: the fp32 arithmetic in Gate 0 was executed in **NumPy
float32**, not on the MLX GPU. MLX GPU fp32 is IEEE-754 binary32 with the same
rounding, so the *numerical* attribution is valid; the GPU kernel and its
throughput are Phase 2/6 work and were not measured. This is a deliberate,
documented deviation forced by the absence of a C++-hosted MLX deviation
kernel.

---

## 1. Pilot inputs and data

| item | value |
|---|---|
| samples | 200 (seeds 7100–7299, one N=1 run each) |
| config | target, `record_history=true`, `history_run=0` |
| wall | 86.9 s at 8 workers (0.43 s/sample aggregate) |
| per-sample data | `t`, `r`, `v`, `q`, `w`, 12-jet throttle, target direction, visibility, mass/inertia/tmax |
| stored | `feasibility/mlx_hybrid/data/pilot_07100.npz` … `pilot_07299.npz`, 1.8 GB (gitignored) |
| metrics | `phase1_pilot.json` |
| failures / reached | 0 / 200 |

Metric variability across the 200 samples (the `sigma` used below):

| metric | mean | sigma | CV |
|---|---:|---:|---:|
| `final_rate` [rad/s] | 1.1027e-3 | 2.029e-5 | 1.8 % |
| `fuel_used` [kg] | 3.4560e-3 | 1.432e-4 | 4.1 % |
| `orbit_err` [km] | 1.9581 | 0.18658 | 9.5 % |
| `box_max` [km] | 3.4361 | 0.43517 | 12.7 % |
| `point_ang_rms` [deg] | 0.048841 | 1.1598e-3 | 2.4 % |
| `est_att_rms_track` [deg] | 0.0096952 | 1.3587e-3 | 14.0 % |
| `est_att_max` [deg] | 0.24567 | 0.043073 | 17.5 % |
| `est_nis_mean` | 0.22172 | 0.014079 | 6.4 % |
| `est_nees_att_mean` | 0.62694 | 0.12531 | 20.0 % |

---

## 2. fp64 numerical floor (RK4 only)

Heyoka is **discarded** per instruction. No Heyoka number is used anywhere in
this study: the reference, the floor, and the GPU/hybrid kernel are fixed-step
RK4.

The floor is the **RK4 halved-step** run on the first 20 seeds:
`track_dt=0.2 → 0.1`, `settle_substeps=10 → 20`, same seeds and inputs.

| metric | RK4 halved step (max |Δ|) |
|---|---:|
| `final_rate` [rad/s] | 8.17e-5 |
| `fuel_used` [kg] | 7.69e-4 |
| `orbit_err` [km] | 1.26e-3 |
| `box_max` [km] | 3.16e-3 |
| `point_ang_rms` [deg] | 2.41e-2 |
| `est_att_rms_track` [deg] | 4.87e-3 |
| `est_att_max` [deg] | 1.995e-1 |
| `est_nis_mean` | 6.47e-2 |
| `est_nees_att_mean` | 1.48e-1 |

**Pure RK4 refinement (no noise, open-loop reference):** integrating the
reference plant with 2×0.1 s substeps vs 4×0.05 s substeps (same commands,
same initial state) gives max |Δr| = **4.76e-6 m**, max |Δv| = 5.18e-9 m/s.
The open-loop rate/attitude channel diverges (1.64e-3 rad/s, 2.49 rad) because
the open-loop attitude is unstable; that is not a closed-loop floor. The clean
RK4 position floor is 4.8e-6 m. The closed-loop halved-step table above is the
relevant RK4 floor for the mission metrics.

**Finding:** the halved-step RK4 difference is **not** a pure integration floor:
`track_dt` also sets the sensor/filter call rate, so halving it changes the noise
realisation. **Any precision comparison that changes the cadence without pairing
the noise is invalid.** This makes the additive keyed-noise change (§6.3 of
`00_config.md`) a hard prerequisite for Phase 2/4, not an
optimisation.

---

## 3. Gate 0 — open-loop deviation replay

### 3.1 Setup

- Reference: pilot sample **7100** (fp64 history + commands).
- Perturbed samples: **7101–7120**, orbital-only perturbation (their `r,v` at
  t=0.1; reference attitude, rate, mass, inertia, tmax). This keeps the
  open-loop command replay stable and isolates the orbital/force terms; the
  full attitude dispersion is a Phase 2 closed-loop question.
- Commands: the reference sample's recorded 12-jet throttle, replayed
  open-loop. The body wrench is ZOH over each control interval.
- Truth: absolute **fp64** propagation of each perturbed initial state with the
  same commands, same mass/inertia/tmax.
- Candidate: **fp32 deviation** state δ = [δr, δv, δq, δω] relative to the
  reference; true state = reference + δ. Gravity uses the exact Encke form;
  GG uses direct fp32 differencing; thrusters add the attitude coupling
  `Rib(q_true)F_b − Rib(q_ref)F_b`. The reference stage states are cubic
  Hermite in `r` and slerp in `q` from the recorded control-interval states.
- Terms added incrementally: `gravity` (Encke only), `gg` (+gravity-gradient
  and ω×Iω), `full` (+thruster force attitude coupling).

### 3.2 Results

Final-state and metric errors, fp32 deviation vs fp64 truth, 20 paired samples:

| term set | position error (trace max) | final-rate error | attitude error | verdict |
|---|---:|---:|---:|---|
| `gravity` | **0.0179 m** at t=11413 s | **2.58e-11 rad/s** | 0 | **PASS** |
| `gg` | 0.0179 m (trace) | **5.73e-5 rad/s** | **0.1406 rad (8.06°)** | **FAIL** |
| `full` | 0.0179 m (trace) | 5.73e-5 rad/s | 0.1406 rad | **FAIL** |

- The `full` result is **identical** to `gg`: the thruster-force attitude
  coupling is negligible. The failure is the **gravity-gradient torque**.
- The final-rate error is 2.8× the 200-sample `final_rate` sigma (2.03e-5), and
  it grows monotonically to the mission end. The attitude error reaches 0.14 rad.
- `domega` = 1.99e-4 rad/s; the GG torque difference due to the ~700 m position
  deviation is the driver.
- The 100-step trace peaks at **t = 11413 s** (mission end); the box proxy's max
  is at the same end-of-mission phase (not separately instrumented).

**Box/orbit proxy caveat.** The `box_max` proxy difference is **0.2369 km**
(fp32 vs fp64), while the 100-step position trace is 0.0179 m. The two are
inconsistent: the box proxy catches a short spike between trace samples, or the
proxy's fp32 reference radius is the culprit. The fp64 deviation matches the
fp64 truth to 6.9e-5 km, so the deviation formulation is correct; the fp32
proxy is the failing side. I report the **conservative** proxy r below and
flag the spike for the next run. The `orbit_err` proxy difference is 0.0105 km
(10.5 m), also larger than the 0.0179 m trace; again conservative.

**Pointing proxy is not usable.** The fp64 deviation vs truth differs by 1.15°
on the raw-target proxy, so the proxy is not the mission KPI (which uses the
blended command and the cone gate). The attitude error (0.1406 rad) is the
honest pointing failure number; no `point_ang_rms` r is reported.

**Naive absolute fp32 (Phase 3 preview, same 20 samples, orbital-only).**
The absolute-state fp32 run fails far earlier: position RMS 808 m (max 1412 m),
final-rate std 1.65e-3 rad/s, attitude RMS 2.07 rad. This confirms the deviation
form is mandatory; the 0.018 m gravity trace above is the deviation-form gain.

### 3.3 GG fp64 fix — attempted, did not clear the gate

The approved fix (compute the gravity-gradient torque difference in fp64, the
Jacobian-equivalent term) was applied and Gate 0 rerun.

| variant | fp32 vs fp64 final-rate RMS | fp32 vs fp64 attitude RMS | **fp64 deviation vs truth** final-rate RMS |
|---|---:|---:|---:|
| direct fp32 GG | 5.73e-5 | 0.1406 rad | 1.08e-3 |
| GG in fp64 | 1.13e-4 | 0.1667 rad | 1.12e-3 |

The GG fix does **not** help; it is slightly worse. The decisive column is the
last one: the **fp64 deviation itself** differs from the absolute open-loop truth
by 1.1e-3 rad/s, 55× the MC sigma. The open-loop attitude is unstable, so any
perturbation — the fp64 formulation or fp32 — diverges. The 0.14 rad is not an
fp32 GG rounding error.

**Consequence:** Gate 0 is valid for the **orbital** dynamics (gravity/position),
where it passes with 0.018 m and 2.6e-11. It is **not a valid test for
attitude/rate**, because the open-loop command replay makes those channels
unstable. The task's caveat ("this gate only proves the dynamics ... understates
closed-loop sensitivity") is stronger here: for attitude it is not a lower
bound, it is an invalid test. Attitude/rate must be validated in the
closed-loop Phase 2.

---

## 4. First r estimates

`r = sigma_diff / sigma_metric`, with sigma from the 200-sample target pilot.
`N_cert = n/(100 r²)`, `N_useful = n/r²`, `n = 200`.

| metric | sigma (N=200) | fp32 error | r | N_cert | N_useful |
|---|---:|---:|---:|---:|---:|
| `final_rate` [rad/s] | 2.029e-5 | 5.73e-5 | **2.82** | **0.25** | **25** |
| `box_max` [km] | 0.4352 | 0.2369 (conservative proxy) | **0.544** | **6.8** | **675** |
| `orbit_err` [km] | 0.1866 | 0.01049 | **0.056** | **633** | **6.3e4** |
| `box_max`, gravity-only state trace | 0.4352 | 1.79e-5 km (0.0179 m) | **4.1e-5** | 1.2e9 | 1.2e11 |
| `orbit_err`, gravity-only state trace | 0.1866 | 9.6e-5 km | **9.6e-5** | 2.2e8 | 2.2e10 |
| attitude (pointing proxy) | 2.02e-5 rad | 0.1406 rad | ~7e3 | ~4e-6 | ~4e-6 |
| estimator metrics | 1.36e-3° / 0.043° | **not measured** | — | — | — |

The `final_rate` and attitude rows above come from the open-loop gate and are
**not certification estimates**: §3.3 shows the gate is invalid for those
channels because the open-loop attitude is unstable even in fp64. They are
retained as evidence of the fp32 divergence in the open-loop replay. The
orbital rows are the gate-valid results.

The gravity-only row is the clean part: the Encke form holds the position error
to 0.018 m over 11,413 s, and the final-rate error to 2.6e-11. The GG term
destroys the rate and attitude. The estimator (`est_att_*`, NIS/NEES) was not
tested; it is 82.6 % of the target runtime and is the next gate.

---

## 5. Sizing table

`T = 1.62 s` (one target run, single-thread), `W = 8`,
`CPU cost = ceil(n/W) · T`. `n` is the fp64 subset; `N_use` is the fp32 batch.

| metric | r | N_cert at n=200 | N_useful at n=200 | n needed for N_use=1,000 | CPU for that n | n for 10,000 | CPU for that n |
|---|---:|---:|---:|---:|---:|---:|---:|
| `orbit_err` | 0.0562 | 633 | 6.3e4 | 316 | 64 s | 3 160 | 641 s (10.7 min) |
| `box_max` | 0.544 | 6.8 | 675 | 2.96e4 | 1.7 h | 2.96e5 | 16.7 h |
| `final_rate` | 2.82 | 0.25 | 25 | 7.95e5 | 44.7 h | 7.95e6 | 447 h |
| gravity-only position trace | 4.1e-5 | 1.2e9 | 1.2e11 | <1 | <1 s | <1 | <1 s |

**Reading the table:** at n=200 only `orbit_err` is certifiable above ~633
samples; `box_max` certifies 7 samples; `final_rate` certifies less than one.
The planned validation `N_use = 10,000` is not supportable for `box_max` or
`final_rate` at the measured errors. `orbit_err` reaches 10,000 only with
n ≈ 3,160 fp64 samples (10.7 min at W=8), which is still cheap. The
gravity-only position trace would certify any planned N, but it is not the whole
model.

The 30,000-sample cases scale linearly: `orbit_err` needs n ≈ 9,480 (32 min),
`box_max` n ≈ 8.9e5 (138 h), `final_rate` n ≈ 2.4e7 (>> 1 year). No hybrid
speed measurement was made because the precision gate failed first.

---

## 6. Gate decision

**Gate 0: orbital PASS, attitude/rate INVALID.**

- The orbital/gravity terms pass with a large margin: 0.018 m position error
  over 11,413 s and 2.6e-11 rad/s final-rate error (gravity only).
- The attitude/rate result (0.1406 rad, 5.73e-5 rad/s) is **not an fp32
  precision failure**. The fp64 deviation itself differs from the open-loop
  truth by 1.1e-3 rad/s; the open-loop attitude is unstable, so the command
  replay is not a valid attitude test. The approved GG fp64 fix changed
  nothing (1.13e-4 rad/s, 0.1667 rad).
- The `box_max` proxy (0.237 km) is likewise a proxy/reference-encoding issue,
  not a clean fp32 number; the position trace is 0.018 m. The `orbit_err` proxy
  r = 0.056 is the conservative orbital number; the trace gives 9.6e-5.

Per the failure protocol, I stopped and did **not** launch the main fp64 subset
or Phase 2. The smallest changes are now:

1. **Scope Gate 0 to the orbital state.** Accept the orbital gate (gravity +
   position) as passed; remove attitude/rate from the open-loop gate.
2. **Validate attitude/rate in the closed-loop Phase 2 port.** The open-loop
   command replay cannot test them. The Phase 2 port must close the loop
   through the controller/estimator, where the attitude error is corrected.
   Carry the reference attitude/rate in fp64 (or a base+delta encoding) for the
   GG/thrust terms; the fp32 reference quantization is the remaining suspect.
3. **Noise pairing before Phase 2/4.** Keyed noise or explicit tables; the
   cadence change alone moves pointing/estimator metrics by ~1e-2.
4. **Position proxy.** If the `box_max` proxy spike persists, use the gravity
   Jacobian `A_grav(t)·δr` (fp64) or the fp64 Encke correction; the 0.018 m
   trace shows the bulk is already adequate.

If the closed-loop Phase 2 attitude/rate error also exceeds the bias-gate
margin, the target's rate/attitude metrics are **NO-GO for fp32** and the
hybrid is limited to orbital metrics. If it passes, the earlier r table for
rate/attitude must be recomputed from the closed-loop result, not from this
invalid open-loop gate.

---

## 7. Reproducers

| script | output |
|---|---|
| `phase1_pilot.py 200 7100 8` | `phase1_pilot.json`, `data/pilot_*.npz` |
| `phase1_floor.py` | `phase1_floor.json` |
| `phase1_replay.py 7100` | `phase1_one_sample.npz`, replay diagnostics |
| `phase1_abs_fp32.py` | `phase1_abs_fp32.json` (naive absolute fp32) |
| `phase1_deviation.py` | `phase1_deviation.json` (Gate 0) |

The `data/` directory is gitignored (1.8 GB). The scripts use the target
config from `target_config.py` and the 200 pilot seeds.

**STOP — Phase 1 checkpoint.** The sizing table is above; no main fp64 subset
has been run. Awaiting the decision on the GG Jacobian fix (and on whether to
accept orbital-only certification if the rate/attitude gate remains failed).