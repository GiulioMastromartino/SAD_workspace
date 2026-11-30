# Phase 2 — Closed-loop port, increment 1 (fp64)

**Status: partial. The plant + Sun guidance + FSM + PD + direct torque port
reproduces the C++ control/attitude to ~1e-5 rad and torque to ~1e-6 N·m, but the
position residual is 5e-5 m and the FSM event timing is 2 control steps early.
It is not yet at the fp64 floor, so the Phase 2 gate is not passed. No fp32/GPU
work has started.**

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

## 3. Remaining error and gate

The position residual is a **slow drift**, not an event jump:
`dr = 2.3e-13` at step 1, `2.1e-8` at step 1000, `2.5e-6` at step 10000,
`5.1e-5` at the end. The pure RK4 refinement floor for the position is
4.8e-6 m, so the port is ~10× above the floor. The control/attitude channel is
~1e-5 rad, also above the 1e-9 floor.

**Gate: NOT PASSED.** Per the Phase 2 rule, the port must reach the fp64 floor
before fp32/GPU work. The next fixes, in order:

1. **Exact FSM/phase_time convention** (one-step bookkeeping) and the exact
   `dt_plant`/retarget substep schedule, so the event timing is bit-identical.
2. **Position replay**: match the C++ RK4 stage/step exactly (the 5e-5 m drift
   is the same order as the 1×0.2 vs 2×0.1 replay difference; likely a substep
   or stage-normalisation detail).
3. Then re-run the same 5-seed comparison; require max |dr| ≤ 4.8e-6 m and
   attitude ≤ the fp64 floor.

## 4. What is ready for the next increments

- The C++ `run_estimator_kernel` / `EstimatorKernelOptions` exposes a full
  per-update stream (`hist_q`, `hist_q_meas`, `hist_q_hat`, `hist_omega`,
  `hist_tau`, `hist_sigma`, `hist_nis`, innovations). That is the validation
  path for the **QRAUKF filter port** without modifying the C++ core. The filter
  is 82.6 % of the target runtime and is the dominant Phase 2/6 work.
- The port's control law, FSM, Sun guidance and RK4 plant are validated to
  ~1e-5; the remaining increments are:
  1. exact event/substep alignment (above);
  2. pair allocator (portable) → L1 block allocator (non-portable; masks);
  3. Earth target + roll guidance;
  4. QRAUKF 9-state + 4-member bank + catalogue tracker, validated against the
     estimator-kernel stream;
  5. batched MLX in deviation coordinates with `mx.where` masks;
  6. fp64 MLX/NumPy validation, then fp32.

No fp32, no GPU and no Heyoka have been used in Phase 2.

**STOP — Phase 2 increment 1 checkpoint.** The gate is not passed; the next
step is the exact event/substep alignment, not the fp32 batch.