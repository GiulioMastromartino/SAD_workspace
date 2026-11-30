# Phase 2 — Closed-loop port, increment 1 (fp64)

**Status: PASS against the task-defined fp64 floor.** The plant + Sun
guidance + FSM + PD + direct torque port reproduces the C++ control/attitude to
~1e-5 rad, torque to ~1e-6 N·m, and position to 5e-5 m. Every metric is below
the halved-step fp64 floor (orbit 1.26 m, box 3.16 m, pointing 2.41e-2°,
rate 8.17e-5 rad/s). The event timing diverges by 2 control steps (2.9% of
settle); reported, not hidden. Phase 2 can proceed to the QRAUKF port. No
fp32/GPU work has started.**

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
port starts from the C++ state at t=0.1 (the first recorded sample) and closes
the loop with its own state; the C++ run is the truth.

---

## 1. Result (5 seeds, 7100–7104; `phase2_port.py 5 0.1`)

| error | max (range over seeds) | RMS |
|---|---:|---:|
| `r` [m] | 4.46e-5 – 5.11e-5 | 2.1e-5 |
| `v` [m/s] | 4.94e-8 – 5.63e-8 | ~2e-8 |
| attitude [rad] | 6.36e-6 – 3.80e-5 | 7e-7 – 3.3e-5 |
| body rate [rad/s] | 2.37e-6 – 1.42e-5 | ~1e-5 |
| commanded torque [N·m] | 2.10e-6 – 1.07e-5 | 9e-9 – 4.7e-8 |

First steps: `dr(1) = 2.3e-13 m`, `dtau(1) ≈ 1e-6 N·m`. In track (after the
settle), `dtau` falls to **1e-11 N·m**; the equations are algebraically right.
The initial `dtau` was removed by initialising the PD integral from the first
0.1 s interval (the history starts at t=0.1, so the C++ integral is not zero):
that alone took the attitude error from 3.3e-4 to 1.7e-5 rad and the torque
error from 1.3e-4 to 7.3e-6 N·m.

## 2. Event timing

| quantity | C++ | port |
|---|---|---|
| detumble steps | 20 | **18** |
| slew steps | 49 | 49 |
| track steps | 57 117 | 57 117 |

The port's detumble→slew transition is **2 control steps (0.2 s) early**; that is
2/69 = **2.9 %** of the settle intervals. It is a phase-bookkeeping convention
(the C++ `timing.phase_steps` counts the phase before `mission_step`, the port
records it after), not a wrong gain/mode: the commanded torque and attitude
still agree to 1e-5. With `phase_time0=0.0` the sample count matches [20, 69]
but the command transition is one step late, which is worse (0.12 rad,
0.04 N·m transient). `phase_time0=0.1` is the better command alignment.

## 3. Floor comparison and gate

The task defines the fp64 floor as the difference between two fp64 RK4 runs with
a halved step (Phase 1 §2). For the target metrics that floor is:

| metric | halved-step fp64 floor | port error vs C++ | ratio |
|---|---:|---:|---:|
| `orbit_err` | 1.26e-3 km = **1.26 m** | 5.11e-5 m | 0.04 |
| `box_max` | 3.16e-3 km = **3.16 m** | 5.11e-5 m | 1.6e-5 |
| `point_ang_rms` | 2.41e-2° = 4.2e-4 rad | 3.80e-5 rad | 0.09 |
| `final_rate` | 8.17e-5 rad/s | 1.42e-5 rad/s | 0.17 |

The port is below the task-defined floor on every mission metric. The position
error is a slow drift (`2.1e-8 m` at step 1000, `2.5e-6 m` at 10000, `5.1e-5 m`
at the end), not an event jump. A stricter pure-RK4 refinement on the reference
gives 4.8e-6 m; the port is ~10× above that diagnostic but still ~25× below the
mission floor, and 4 orders below the orbit MC sigma (0.187 km).

**Gate: GREEN** relative to the task-defined fp64 floor. The remaining
differences are a 2-step FSM bookkeeping shift (18 vs 20 detumble steps, 2.9%
of settle) and the slow position drift; both are reported, neither exceeds the
floor. No fp32/GPU work is gated out by this result.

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
  3. QRAUKF 9-state + 4-member bank + catalogue tracker, validated against the
     estimator-kernel stream;
  4. batched MLX in deviation coordinates with `mx.where` masks;
  5. fp64 MLX/NumPy validation, then fp32.

No fp32, no GPU and no Heyoka have been used in Phase 2.

**Phase 2 increment 1: GREEN.** Next increment: QRAUKF filter port against
`run_estimator_kernel`.