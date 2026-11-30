# Phase 2 — Thruster allocators (fp64 NumPy) and closed-loop L1

**Status: PASS.** All three allocators are ported to NumPy fp64 and match the
C++ pybind functions at machine precision: the production **L1** block
allocator has a maximum throttle error of **2.2e-16** and a maximum applied
torque error of **1.4e-17 N·m** over 1 200 random commands, including 587
saturated/infeasible cases with bisection and active-set pins. Fed the real
C++ mission commands, the L1 output is **bit-identical** to the C++ throttles
over 57 186 steps. The closed loop
with `thruster_mode=3` reproduces the C++ mission to **3.7e-7 rad**, **1.5e-7
rad/s**, **3.3e-8 N·m** applied torque and **3.4e-7** throttle, over five seeds
— the same error level as the phase-1 direct-torque port and far below the
Phase-1 fp64 floor. The cached pseudo-inverse and pair allocators are also
green. The L1 saturation path (bisection + pins) is **not reached by the
production mission** (0 of 285 930 steps); it is covered by the unit sweep and
by an orbit-hold stress run (92 saturated steps, max 2.04 N), both of which
still match the C++ to 1.6e-8 N·m.

Port: `phase2_alloc.py`. Data: `phase2_alloc.json`
(`unit`, `unit_crosscheck`, `mission_replay`, `closed_loop`,
`closed_loop_stress`, `summary`).

---

## 1. Scope and mapping to the C++ source

| port entry point | C++ reference |
|---|---|
| `pair_allocate(tau, tmax)` | inline `thruster_mode == 2` block, `sad_single_run.cpp` 1881–1910 |
| `cached_allocate(force_b, tau, tmax)` | `thruster_allocator_init` + `thruster_allocate_cached_into`, `sad_actuator_thruster.cpp` 258–371 |
| `l1_allocate(force_b, tau, tmax)` | `build_l1_blocks` + `l1_solve_block` + `l1_solve_block_bounded` + `l1_allocate_at` + `thruster_allocate_l1_into`, 288–406 |
| `l1_allocate(...)[3]` | branch diagnostics: full-scale feasibility, bisection scale, active-set pins, fallback |

Every allocator returns `(thr[12], F_b[3], T_b[3])`: the throttle fractions
the mission feeds to `thruster_step`, and the body wrench those throttles
produce. Thrust-to-throttle conversion and the final clamp reproduce
`sad_single_run.cpp` 1924–1932 and `thruster_step` 408–456.

Nominal geometry: the 12-jet 6U preset (`POS`/`DIR` from
`sad_single_run.cpp` 70–85), `tmax_i = 0.5 N × dispersion multiplier`. The
dispersion multiplier is the same `sad::dispersion_draw` stream used by
`phase2_port.draw`; `tmax` is drawn last, so the mass/inertia/state draws are
unchanged from increment 1.

The L1 block decomposition found by the port is the one documented in
`sad_actuator_thruster.h`:

| block | commands | jets | order |
|---|---|---|---|
| 0 | `F_x, T_z` | 0–3 | first (command 0) |
| 1 | `F_y, T_x` | 8–11 | second (command 1) |
| 2 | `F_z, T_y` | 4–7 | third (command 2) |

The union-find, group order, jet order, extreme-point enumeration order,
`1e-12` / `1e-9` / `1e-15` thresholds, 8-iteration active set and 30-step
bisection are ported in the C++ order, not rearranged.

---

## 2. Unit validation vs the C++ pybind functions

`phase2_alloc.py unit 1200 424242`. 1 200 commands, each with its own
truncated-Gaussian `tmax` dispersion (the same law as `sad_dispersion`), split
into 600 in-envelope, 350 near-authority, 100 beyond-authority and 150
edge/pure-axis commands. For each command the C++ allocator is rebuilt with the
same `tmax` and called through `sad_py`; our `F_b/T_b` are recomputed from the
throttle vector with the same geometry, so the force/torque error is the
physical wrench error, not a bookkeeping difference.

| allocator | throttle max | throttle RMS | F max [N] | F RMS [N] | T max [N·m] | T RMS [N·m] |
|---|---:|---:|---:|---:|---:|---:|
| **cached pinv** | **2.89e-15** | 1.98e-16 | **1.33e-15** | 6.98e-17 | **1.42e-16** | 1.49e-17 |
| **L1 block** | **2.22e-16** | 1.20e-17 | **1.11e-16** | 1.33e-17 | **1.39e-17** | 1.60e-18 |
| **pair** (map via `thruster_step`) | — | — | **5.55e-17** | 3.87e-18 | **1.39e-17** | 5.45e-19 |

The pair allocator has **no pybind entry point** (it is inline in
`sad_single_run.cpp`), so its unit check is the throttle→wrench map through
`thruster_step`; the allocation itself is validated against the C++ mode-2
`hist_thr` in the closed loop (§4). The legacy one-shot
`thruster_allocate` also agrees with the cached path to **1.50e-15 N**.

An independent second sweep (seed `20261130`, same 1 200-command generator)
gives the same bounds: cached throttle **3.77e-15**, cached T **1.39e-16**,
L1 throttle **2.22e-16**, L1 T **2.78e-17**, pair map T **1.39e-17**, with
**585 / 1 200** infeasible and `scale` min **0.1415**. This is stored as
`unit_crosscheck` in the JSON.

### 2.1 L1 branch and saturation coverage

The command sweep deliberately crosses the authority box: **587 / 1 200
(48.9 %)** commands are infeasible at full scale.

| quantity | value |
|---|---:|
| infeasible at scale 1 | 587 / 1 200 |
| active-set pins (total) | 587 |
| bisection calls | 587 (30 iterations each) |
| fallback to pinv (`l1_usable=false`) | 0 |
| `scale` min / mean / median | 0.1311 / 0.8398 / 1.0 |
| `scale` p01 / p10 | 0.1938 / 0.4705 |
| active-set 8-iteration failure | 0 |
| delivered wrench, 613 feasible cases | max **1.39e-17 N·m** |
| delivered wrench, infeasible cases | scaled by `scale`, direction preserved |

Because the port and the C++ agree to 2.2e-16 on every command — including
every bisection and pinned case — the branch decisions themselves are the same,
not merely the delivered wrench.

### 2.2 Replay of the real mission commands (allocator only)

A second, independent check removes the controller/plant from the comparison:
take the C++ `hist_tau_cmd` of seed 7100 (force command zero), feed it to the
port allocator, and compare the resulting 12 throttles with the C++ `hist_thr`.
Every difference is the allocator itself, not trajectory drift.

| allocator | commands | throttle max | `dT` applied max | `dF` applied max | steps > 1e-12 |
|---|---:|---:|---:|---:|---:|
| **L1** | 57 186 | **0.0** | **0.0** | **0.0** | 0 |
| pair | 57 186 | **2.78e-17** | 1.73e-18 | 6.94e-18 | 0 |
| cached | 57 235 | **1.11e-16** | 6.94e-18 | 3.58e-17 | 0 |

The L1 output is **bit-identical** to the C++ on every one of the 57 186
production commands, and the L1 is feasible at scale 1 for all of them.
This is the strongest direct check of the production allocator against the
real C++ mission; the closed-loop `dthr` of §4 (3.4e-7) is the additional
effect of the controller's 3.3e-8 N·m command drift.

---

## 3. Closed-loop configuration

Borrowed from `phase2_port.py`: truth state, estimator off, `ctrl_use_est=false`,
Sun pointing (`point_mode=0`), no blend/lead/roll, `track_fine_rate=0`,
`track_dt=0.2`, settle 10 × 0.1 s, RK4, `tau_max=0.1`, seeds 7100–7104.
The only change is the actuator: `thruster_mode ∈ {3, 2, 0}`, `cached_alloc=true`,
`thruster_preset=0`, orbit hold on for modes 3/0 (`a_deadband=1000 m`, so it is
inactive in the nominal runs), truth thrust noise off. The C++ reference is
`sad_py.run_mission_batch(1, seed, bp)` with `record_history=true` and
`timing=true`; the port integrates from the exact dispersed t=0 state.

The port's controller is the phase-1 port (same PD/FSM/Sun guidance), which
already matches the C++ command to 3.3e-8 N·m. The allocator is inserted
between `tau` and the plant exactly where `sad_single_run.cpp` inserts it.

---

## 4. Closed-loop results, 5 seeds (7100–7104)

`dτ_cmd` is the commanded torque (port vs `hist_tau_cmd`); `dT`/`dF` are the
**applied** thruster wrench (port vs the wrench reconstructed from the C++
`hist_thr` and the same dispersed `tmax`); `dthr` is the per-jet throttle
difference. `max` is the maximum over seeds of the per-seed maximum; `RMS` is
the RMS of the per-seed RMS.

### 4.1 Production L1 (`thruster_mode=3`)

| error | max | RMS |
|---|---:|---:|
| `r` [m] | 4.48e-5 – 5.15e-5 | 2.16e-5 |
| `v` [m/s] | 4.95e-8 – 5.66e-8 | 2.38e-8 |
| attitude [rad] | 3.650e-7 – 3.674e-7 | 3.533e-7 |
| body rate [rad/s] | 1.463e-7 – 1.472e-7 | 2.49e-9 |
| `dτ_cmd` [N·m] | 3.303e-8 – 3.307e-8 | 1.88e-10 |
| **applied `dT`** [N·m] | **3.303e-8 – 3.307e-8** | 1.88e-10 |
| applied `dF` [N] | **2.8e-17** | 9.6e-20 |
| throttle | **3.27e-7 – 3.38e-7** | 2.67e-9 |
| fuel [kg] | 2.71e-4 – 3.77e-4 | rel. err **2.4e-7** |

The applied-force error is at the level of the geometry dot products because
the orbit-hold force is exactly zero in the production config; the applied
torque error equals the command error, i.e. the L1 allocator adds no error of
its own.

### 4.2 Pair allocator (`thruster_mode=2`)

| error | max | RMS |
|---|---:|---:|
| `r` [m] | 4.48e-5 – 5.15e-5 | 2.16e-5 |
| `v` [m/s] | 4.95e-8 – 5.66e-8 | 2.38e-8 |
| attitude [rad] | 3.650e-7 – 3.674e-7 | 3.533e-7 |
| body rate [rad/s] | 1.463e-7 – 1.472e-7 | 2.49e-9 |
| `dτ_cmd` [N·m] | 3.303e-8 – 3.307e-8 | 1.88e-10 |
| applied `dT` [N·m] | 3.303e-8 – 3.307e-8 | 1.88e-10 |
| throttle | 3.27e-7 – 3.38e-7 | 2.66e-9 |
| fuel [kg] | 4.58e-4 – 5.64e-4 | rel. err **1.4e-7** |

Mode 2 and mode 3 produce the same body torque on this mission (the L1 uses
fewer jets but the same net torque), and the orbit-hold force is zero, so the
port-vs-C++ errors are identical to the last digit. The C++ **fuel differs**
(4.96e-4 vs 3.09e-4 kg for seed 7100) — the expected L1 propellant advantage —
and the port reproduces each mode's own fuel to 1e-7 relative.

### 4.3 Cached pseudo-inverse (`thruster_mode=0`, `cached_alloc=true`)

| error | max | RMS |
|---|---:|---:|
| `r` [m] | 4.75e-5 – 5.41e-5 | 2.15e-5 |
| `v` [m/s] | 5.25e-8 – 5.94e-8 | 2.36e-8 |
| attitude [rad] | 3.931e-7 – 3.954e-7 | 3.533e-7 |
| body rate [rad/s] | 1.161e-7 – 1.176e-7 | 2.79e-9 |
| `dτ_cmd` [N·m] | 3.575e-8 – 3.646e-8 | 2.99e-10 |
| **applied `dT`** [N·m] | **1.75e-8 – 1.82e-8** | 1.49e-10 |
| throttle | **1.79e-7 – 1.83e-7** | 2.12e-9 |
| fuel [kg] | 2.54e-4 – 3.45e-4 | rel. err **2.6e-7** |

The half-authority path takes longer to settle (C++ track entry at 9.8–9.9 s
instead of 4.9–5.0 s), but the port tracks it at the same 1e-7 level.

### 4.4 Event timing

`phase_steps` is `[detumble, slew, track]` in the C++; the port's phase-change
indices are compared with the cumulative C++ counts.

| mode | C++ `phase_steps` | port transitions | shift |
|---|---|---|---|
| 3 | `[20, 49, 57117]` | `[19, 68]` | **−1, −1** |
| 2 | `[20, 49, 57117]` | `[19, 68]` | **−1, −1** |
| 0 | `[20, 98/99, 57117]` | `[19, 116–118]` | **−1, −1** |

The port's detumble→slew command is one control step (0.1 s) early in every
seed and mode. This is the same bookkeeping convention as increment 1
(`02_port.md` §2): the C++ `phase_steps` counts the phase before
`mission_step`, and the command transition aligns with index 19. It is not a
gain or allocator difference — the command, attitude and torque agree to the
levels above.

### 4.5 L1 branch / infeasibility frequency in the loop

| run | infeasible steps | pins | min `scale` | max C++ τ | max C++ throttle |
|---|---:|---:|---:|---:|---:|
| production, 5 seeds | **0 / 285 930** | 0 | 1.0 | 0.0402 N·m | 0.501 |
| orbit-hold stress, 5 seeds | 92 / 285 930 (0.032 %) | 92 | 0.410 | 0.0407 N·m | 1.000 |

The production mission never saturates the L1: the largest commanded torque is
0.0402 N·m (Z), well below `tau_max=0.1`, and the largest jet throttle is
0.501. The 0.1 N·m limit is within the X/Z block authority (0.15 / 0.10 N·m)
but **exceeds the Y block's 0.05 N·m** (0.05 m arm), so an aggressive detumble
command could reach the bisection path; this controller never does. The nominal
orbit hold never fires either (`a_deadband=1000 m`, semi-major-axis errors
below the deadband), so the force input to the allocator is exactly zero for
the whole production mission.

Consequently the closed loop alone does **not** validate the saturation branch.
That branch is validated by the unit sweep (587 bisection cases, §2.1) and by
the stress run below.

---

## 5. Orbit-hold stress: force + torque saturation in the loop

To exercise the force input and the L1 bisection in a closed loop, the same
mode-3 mission is rerun with the energy servo forced on:
`a_deadband=0`, `k_a=1e-3` (10× nominal), `max_accel=0.25 m/s²` (2 N).
Everything else is the production config, and the C++ reference is rerun with
the same overrides.

| error | max (5 seeds) | RMS |
|---|---:|---:|
| `r` [m] | 4.92e-5 – 4.96e-5 | 2.15e-5 |
| `v` [m/s] | 5.42e-8 – 5.46e-8 | 2.37e-8 |
| attitude [rad] | 3.650e-7 – 3.674e-7 | 3.533e-7 |
| body rate [rad/s] | 1.203e-7 – 1.230e-7 | 2.65e-9 |
| `dτ_cmd` [N·m] | 3.305e-8 – 3.307e-8 | 2.99e-10 |
| applied `dT` [N·m] | 1.40e-8 – 1.63e-8 | 3.54e-10 |
| applied `dF` [N] | **2.52e-8** | 2.20e-10 |
| throttle | 1.39e-7 – 1.68e-7 | 4.83e-9 |
| fuel [kg] | 1.04e-3 – 1.66e-3 | rel. err **3.6e-8** |

| L1 branch | value |
|---|---:|
| force command max | **2.04 N** |
| orbit-hold active fraction | 70.4 % |
| infeasible steps | **92** (11–23 per seed) |
| active-set pins | 92 |
| `scale` min | **0.410** |
| throttle at 1.0 | yes (jets saturate) |

The force error is 2.5e-8 N on a 2 N command (1.3e-8 relative) and the torque
error stays at 1.6e-8 N·m while the allocator is actively scaling the wrench
down by as much as 2.4×. The bisection result therefore matches the C++ in the
loop, not only in the unit sweep.

---

## 6. Non-portable notes (what will not survive a naive fp32/GPU port)

1. **L1 is data-dependent and branchy.** Union-find (once per geometry),
   extreme-point enumeration over 1- and 2-jet combinations, an active-set loop
   of up to 8 pins, and a 30-step bisection. MLX has no `while`/`for` over
   changing masks: a vectorised port needs fixed-iteration loops with
   `mx.where` masks. The good news: the production mission never enters the
   bisection, so a fast exact closed-form path for the 3-block feasible case
   plus a rare fallback is a viable design.
2. **Thresholds are absolute, not relative.** `|A_ij|>1e-12`, `det>1e-12`,
   `|a·u-b|<=1e-9`, `|bc|<=1e-15`, `u>tmax+1e-12`. In fp32,
   `eps≈1.2e-7`, so the `1e-9` equality test is only ~1e-2 of an ulp at
   unit scale and the `1e-12/1e-15` tests are below the representable
   resolution. Any fp32 port must keep these tests in fp64 (or rescale them),
   otherwise the block structure and the single-jet equality branch change.
3. **The pair allocator is epsilon-smoothed and outside the allocator
   headers.** It lives inline in `sad_single_run.cpp`, uses
   `sqrt(t²+1e-6)`, and does not clamp inside the pair formula — the clamp is
   the mission's throttle conversion. It has no pybind entry point, so its only
   direct C++ oracle is `thruster_step` plus the recorded `hist_thr`.
4. **Pinv rank threshold.** The cached path uses the Eigen `JacobiSVD::rank()`
   threshold (`eps·min(6,12)·σ_max`). On this well-conditioned rank-6 geometry
   any SVD agrees to 1e-33; on a degenerate geometry the rank decision (and
   therefore the pinv) would depend on the LAPACK/Eigen threshold.
5. **Fallback and 1-command blocks are ported but unexercised.** A geometry
   with a connected component of >2 commands sets `l1_usable=false` and falls
   back to the cached path; a component with a single command uses the
   `ncmd==1` branch. Neither occurs with the 12-jet preset, so neither is
   covered by these results.
6. **The production mission does not exercise saturation.** The L1 branchy
   core is validated by the unit sweep and the stress run, not by the nominal
   closed loop. A future regression that only replays the nominal mission would
   not catch a bisection bug.

No C++ was modified and `sad_py` was not rebuilt.

---

## 7. Verdicts

| item | result | verdict |
|---|---|---|
| pair allocator, unit mapping vs `thruster_step` | F 5.6e-17 N, T 1.4e-17 N·m | **PASS** |
| pair allocator, C++ mode-2 closed loop | dr 5.15e-5 m, dT 3.3e-8 N·m, dthr 3.4e-7 | **PASS** |
| cached pinv, unit | throttle 2.9e-15, T 1.4e-16 N·m | **PASS** |
| cached pinv, C++ mode-0 closed loop | dθ 4.0e-7 rad, dT 1.8e-8 N·m, dthr 1.8e-7 | **PASS** |
| **L1, unit (incl. 587 infeasible)** | throttle **2.2e-16**, T **1.4e-17 N·m** | **PASS** |
| **L1, mission-command replay** | throttle **0.0**, applied T **0.0** over 57 186 steps | **PASS** |
| **L1, production closed loop** | dθ **3.7e-7 rad**, dT **3.3e-8 N·m**, dthr **3.4e-7** | **PASS** |
| L1 saturation in the loop (stress) | 92 steps, min scale 0.41, dT 1.6e-8 N·m | **PASS** |
| event timing | −1 control step at both transitions, all modes/seeds | **PASS** (documented convention) |
| overall | all allocators at machine precision; closed loop at phase-1 level | **PASS** |

The Phase-1 fp64 floor is 1.26 m / 3.16 m / 4.2e-4 rad / 8.17e-5 rad/s
(`02_port.md` §3). The allocator closed loops are at 5.4e-5 m / 4.0e-7 rad /
1.5e-7 rad/s, i.e. 4–5 orders below the floor, and the L1 adds no measurable
error beyond the already-validated controller/plant.

---

## 8. Artifacts and reproduction

```sh
PYTHONPATH=.:Python/SAD_Project:Python/SAD_Project/python \
  ./Python/env/bin/python feasibility/mlx_hybrid/phase2_alloc.py unit 1200 424242
PYTHONPATH=.:Python/SAD_Project:Python/SAD_Project/python \
  ./Python/env/bin/python feasibility/mlx_hybrid/phase2_alloc.py closed 5
PYTHONPATH=.:Python/SAD_Project:Python/SAD_Project/python \
  ./Python/env/bin/python feasibility/mlx_hybrid/phase2_alloc.py stress 5
PYTHONPATH=.:Python/SAD_Project:Python/SAD_Project/python \
  ./Python/env/bin/python feasibility/mlx_hybrid/phase2_alloc.py cross 20261130
PYTHONPATH=.:Python/SAD_Project:Python/SAD_Project/python \
  ./Python/env/bin/python feasibility/mlx_hybrid/phase2_alloc.py replay 7100
```

- `phase2_alloc.py` — allocator library + both validation harnesses.
- `phase2_alloc.json` — full per-seed rows, unit aggregates, L1 branch
  statistics, and the `summary`/`meta` block (commit `00acb983`, branch
  `feasibility/mlx-hybrid`, Python 3.11.16, NumPy 2.4.6).
- `02_alloc.md` — this report.

Not modified: `phase2_port.py`, `phase2_bank_mission.py`, `catalogue_port.py`,
`phase2_mlx.py`, any C++ source, or the `sad_py` build.