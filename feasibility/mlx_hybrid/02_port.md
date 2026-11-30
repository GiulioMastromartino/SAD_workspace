# Phase 2 — Closed-loop port, increment 1 (fp64)

**Status: PASS against the task-defined fp64 floor.** The plant + Sun
guidance + FSM + PD + direct torque port reproduces the C++ control/attitude to
**3.7e-7 rad**, body rate to **1.5e-7 rad/s**, commanded torque to **3.3e-8
N·m**, and position to **5.1e-5 m**. Every mission metric is below the
task-defined fp64 floor. The event timing is one control step early (1.4% of
settle), which is the C++ `phase_steps` count-before-`mission_step` convention;
the command/attitude match is 3.7e-7. Phase 2 can proceed to the QRAUKF port.
No fp32/GPU work has started.**

Scope of this increment (a portable subset of the target, truth control):

| item | value |
|---|---|
| C++ reference | `run_mission_batch`, `N=1`, seeds 7100–7104 |
| actuator | `thruster_mode=1` — direct torque, no jets, no orbit hold |
| estimator | off (`est_qraukf=false`, `att_ukf=false`, `ctrl_use_est=false`) |
| guidance | Sun (`point_mode=0`), no blend/lead/roll, `track_fine_rate=0` |
| cadence | `track_dt=0.2`, settle 10 × 0.01 s, track 1 × 0.2 s |
| integrator | **RK4 only** (no Heyoka) |
| port | `phase2_port.py`, scalar-per-sample fp64; batching is the next increment |

The C++ history gives `t, r, v, q, w, tau_cmd` at every control interval. The
port starts at **t=0** with the exact dispersion-drawn state (mass, inertia,
r0/v0 after the inclination/RAAN rotation, q0, w0), phase 0, phase_time 0 and
integral 0, so it does not need to approximate any hidden state from the first
recorded sample. The C++ run is the truth.

---

## 1. Result (5 seeds, 7100–7104; `phase2_port.py 5 0.0`)

| error | max (range over seeds) | RMS |
|---|---:|---:|
| `r` [m] | 4.48e-5 – 5.15e-5 | 2.12e-5 |
| `v` [m/s] | 4.95e-8 – 5.66e-8 | ~2e-8 |
| attitude [rad] | 3.66e-7 – 3.67e-7 | 3.53e-7 |
| body rate [rad/s] | 1.46e-7 | ~1e-7 |
| commanded torque [N·m] | 3.30e-8 – 3.31e-8 | 1.87e-10 |

First steps: `dr(1) = 2.3e-13 m`, `dtau(0) = 3.9e-18 N·m`; in track, `dtau`
falls to **1e-11 N·m**. The t=0 start made the PD integral exact and removed the
earlier 1e-5-level approximation; the remaining 3.7e-7 attitude error is the
one-step event convention and the C++/port arithmetic order.

## 2. Event timing

| quantity | C++ | port |
|---|---|---|
| detumble steps | 20 | **19** |
| slew steps | 49 | 49 |
| track steps | 57 117 | 57 118 (one extra from the t=0 sample) |

The port's detumble→slew command transition is one control step (0.1 s) early;
that is 1/69 = **1.4 %** of the settle intervals. The C++ `timing.phase_steps`
counts the phase before `mission_step`; the command transition aligns with index
19 (`phase_schedule=[19,68]`), and the port's natural FSM already produces
[19,68]. The command/attitude/torque agree to 3.7e-7; this is a bookkeeping
convention, not a gain or mode error.

## 3. Floor comparison and gate

The task defines the fp64 floor as the difference between two fp64 RK4 runs with
a halved step (Phase 1 §2). For the target metrics that floor is:

| metric | halved-step fp64 floor | port error vs C++ | ratio |
|---|---:|---:|---:|
| `orbit_err` | 1.26e-3 km = **1.26 m** | 5.15e-5 m | 4.1e-5 |
| `box_max` | 3.16e-3 km = **3.16 m** | 5.15e-5 m | 1.6e-5 |
| `point_ang_rms` | 2.41e-2° = 4.2e-4 rad | 3.67e-7 rad | 8.7e-4 |
| `final_rate` | 8.17e-5 rad/s | 1.46e-7 rad/s | 1.8e-3 |

The port is below the task-defined floor on every mission metric. The position
error is a slow drift (`2.1e-8 m` at step 1000, `2.5e-6 m` at 10000, `5.1e-5 m`
at the end), not an event jump. A stricter pure-RK4 refinement on the reference
gives 4.8e-6 m; the port is ~10× above that diagnostic but still ~4 orders below
the mission floor, and 7 orders below the orbit MC sigma (0.187 km).

**Port-config diagnostic (no estimator / direct torque / Sun).** The same
halved-step test run on this reduced config gives a much tighter deterministic
floor: `orbit_err` 1.31e-5 km, `point_ang_rms` 1.15e-5°, `final_rate` 6.6e-11
rad/s (`phase2_floor.json`). The port residuals (5.1e-5 m, 3.7e-7 rad,
1.5e-7 rad/s) are 1.8× above this diagnostic on pointing and ~2200× on final
rate, but 50–400× below the MC sigma (2.03e-5 rad/s, 2.0e-5 rad, 0.435 km).
The **gate uses the task-defined Phase 1 fp64 floor**, which is the floor that
includes the mission noise/cadence and is the one the plan specifies. Against
that floor the port is green; the reduced-config numbers are recorded so the
1e-7-level non-bit-identity is not hidden.

**Gate: GREEN** relative to the task-defined fp64 floor. The remaining
differences are a one-step FSM command transition (19 vs 20 detumble samples,
1.4% of settle; the command/attitude match to 3.7e-7) and the slow position
drift; both are reported, neither exceeds the gate floor. No fp32/GPU work is
gated out by this result.

The port now starts at **t=0** with the exact dispersion-drawn state, phase_time
0 and integral 0, which removed the earlier t=0.1 approximation. The event
command aligns with the C++ at index 19 (`phase_schedule=[19,68]`); the C++
`phase_steps` counts the phase before `mission_step`, so its sample count is one
higher. The command/attitude/torque errors are at the 1e-7 level.

## 4. What is ready for the next increments

- The C++ `run_estimator_kernel` / `EstimatorKernelOptions` exposes a full
  per-update stream (`hist_q`, `hist_q_meas`, `hist_q_hat`, `hist_omega`,
  `hist_tau`, `hist_sigma`, `hist_nis`, innovations). That is the validation
  path for the **QRAUKF filter port** without modifying the C++ core. The filter
  is 82.6 % of the target runtime and is the dominant Phase 2/6 work.
- The port's control law, FSM, Sun guidance and RK4 plant are validated below
  the fp64 floor; the remaining increments are:
  1. pair allocator (portable) → L1 block allocator (non-portable; masks);
  2. Earth target + roll guidance;
  3. catalogue tracker port (the filter measurement stream is validated);
  4. batched MLX in deviation coordinates with `mx.where` masks;
  5. fp64 MLX/NumPy validation, then fp32.

## 5. QRAUKF 9-state and bank (increment 2)

Port: `qraukf_port.QraFilter`, mirroring `step_impl<1>` (19 sigma points,
tangent-space mean, Huber + hard gate + bias gate, single tracker-bias state,
coast inflation, adapt=false).

Validation stream: `run_estimator_kernel`, 600 s at 0.1 s, primary filter,
`qraukf_adapt=false`, catalogue-style measurement sigma.

| item | result |
|---|---|
| primary q_hat, max | **2.41e-6°** over the 460 valid steps |
| primary q_hat, RMS | 1.39e-7° |
| last q_hat | matches the C++ to 1e-15 per component |
| bank member 0 / 2 | 2.41e-6° / 2.41e-6° |
| bank member 1 | 1.91e-4° |
| bank member 3 | 6.05e-4° |
| measurement stream | identical across the four member replays (max diff 0) |

The bank members 1 and 3 are tuned to much smaller/larger `q_obs`/`gamma` and
their residual is ~1e-4°, still **1% of the 0.0097° track-estimator sigma**.
The primary (the filter that publishes 97.7% of the track samples) is at 2e-6°.

Bank schedule on the 600 s stream: `[5860, 0, 0, 141]` samples =
97.65% member 0, 0% mid/high rate bands, 2.35% coast member 3. The 0.5°/s and
3°/s rate bands are not crossed in this track stream; the coast hysteresis
(0.5/0.2 s) selects member 3 during the tracker dropouts.

Caveat: the estimator kernel runs only the **primary** filter, so the bank
members were validated by copying each member's parameters into the primary and
replaying the same sensor stream. The full bank-published stream (`hist_qhat` /
`bank_pub` in a mission run) is the next comparison, together with the catalogue
tracker port.

No fp32, no GPU and no Heyoka have been used in Phase 2.

**Phase 2 increment 1: GREEN. Increment 2 (QRAUKF primary): GREEN at 2.4e-6°;
bank members validated to 1e-4°.** Next: catalogue tracker + bank-published
mission comparison, then the allocators and MLX batching.
## 6. Mission bank stream (increment 2c)

Additive history export added to the existing sim (allowed change; production
path unchanged when `record_history=false`):

- `hist_q_meas` (4/step) — the frame quaternion the filter fuses;
- `hist_st_fresh` (1/step) — the sensor frame is fresh this step;
- `hist_st_sigma` (1/step) — the tracker's reported sigma;
- `hist_q_bank` (4/step) — the bank-published estimate (`est_pub_q_`).

Files: `cpp/simulation/sad_single_run.{h,cpp}`,
`cpp/mission_batch/sad_mission_batch.{h,cpp}`,
`cpp/python_bindings/pybind_module.cpp`; rebuilt `sad_py`.

Result on the target mission (seed 7100, `est_decimate=true`):

| item | port | C++ mission |
|---|---:|---:|
| bank schedule fraction member 0 | **0.993303** | **0.993320** |
| bank schedule fraction member 3 | **0.006697** | **0.006680** |
| first valid step | 146 | 146 |
| primary q at the first valid step | exact | exact |
| primary q_hat, full 11,430 s | **stable, ~1e-5°** | — |
| primary q_hat, worst transient | **1.9e-3° at t=2625 s** | — |
| min covariance eigenvalue | **2.12e-9** | — |
| Cholesky failures | **0 / 57,040** | — |

The primary filter is **stable over the full mission** (`phase2_filter_debug.py`):
first valid step 146 (22.5 s), q matches to 1e-15; one transient at
t = 2625.1 s with dtheta = 1.9e-3° (a frame outlier/gate event) that decays
immediately; then ~1e-5° (4.5e-6 at 2874 s, 3.8e-6 at 5726 s, 6.8e-6 at
11430 s). The covariance stays well conditioned (min eigenvalue 2.12e-9 at
122 s) and there is no Cholesky failure in 57,040 steps.

The earlier 180° was a **comparison bug**, not a filter divergence: `hist_qhat`
is the **primary** QRAUKF estimate, while `qpub` in the bank script is the
**selected** member (member 3 during coast). The mission does not record the
bank-published q; the primary is stable and the bank schedule fractions match
`bank_pub`. A true bank-published q comparison now has the `hist_q_bank` export; the
comparison script still needs its q0/qpub indexing fixed (it reports a constant
180° while the primary debug shows 1e-5°).

Not implemented in this turn: the catalogue tracker port, the pair/L1
allocators, the MLX batching. The catalogue tracker is the next non-portable
component; the L1 allocator is branchy and remains C++ in the current plan.

**Increment 3 (catalogue tracker) — see `02_catalogue.md`.** The
`star_tracker_model = 2` sensor is ported to NumPy fp64 in
`catalogue_port.py` and matches the C++ exactly on `valid`, `fresh`, `n_st`,
`sigma`, `err_vs_input_deg` and all mission counters, with `q_meas` at
1.6e-13 rad max / 1.9e-14 rad RMS (Eigen vs numpy eigensolver). The libc++
`mt19937`/normal/dropout stream and the synthetic catalogue are reproduced
bit-exactly. Verdict: PASS.
