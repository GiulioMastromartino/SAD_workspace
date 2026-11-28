# QRAUKF — Simulink Base-Blocks Port (bit parity roadmap)

This folder holds the specification for porting the C++ QRAUKF attitude
estimator to Simulink using **base blocks only** (no Aerospace Blockset, no
Stateflow, no custom S-functions unless stated), structured as ordered parts an
agent can add one at a time, each part integrated against the C++ kernel and
checked for bit parity before the next part starts.

## Source of truth (the golden model)

| File | Role |
|------|------|
| `Python/SAD_Project/cpp/estimation/sad_qraukf.h` | C++ header: params, state, input/output structs |
| `Python/SAD_Project/cpp/estimation/sad_qraukf.cpp` | C++ implementation: `qraukf_init`, `qraukf_reset`, `qraukf_step` |
| `Python/SAD_Project/Embedded/include/sad_qraukf.h` | Embedded mirror header (must stay in sync) |
| `Python/SAD_Project/optimization/qraukf_params.py` | Parameter space, bounds, defaults, tuned points |
| `Python/SAD_Project/optimization/online_qraukf.py` | NumPy flight-side port (`NumpyQraUkf` + `OnlineQraUkf`) |

C++ entry points (the Simulink subsystem must reproduce these exactly):

* `qraukf_init(QraUkfState&, const QraUkfParams&)` — one-time init
* `qraukf_reset(QraUkfState&)` — reset to init state
* `qraukf_step(const QraUkfInput& u, QraUkfState& s, QraUkfOutput& y, double dt)` — per-step

See the header `sad_qraukf.h:1-226` for the exact struct layouts.

## Offline vs Online mode

There is **no separate `offline_qraukf.py`**. One C++ kernel serves both modes,
gated by a single flag:

* `QraUkfParams::adapt` (`sad_qraukf.h:81`, default `true`)
  * **`false` → offline / fixed**: R and Q are fixed (Q from the Safran STIM277H
    gyro spec, Farrenkopf form). No on-line adaptation. Driven by
    `optimization/qraukf_optimizer.py:48` (`qraukf_adapt=True` → online;
    `False` → offline fixed).
  * **`true` → online / adaptive**: R is adapted step-by-step via an NIS-driven
    EWMA (`sad_qraukf.cpp:353-363`), only on clean samples
    (`w > 0.999`, not bias-gated); Q factor is held at 1.0 (decoupled from R).
    Python flight-side port: `optimization/online_qraukf.py`
    (`OnlineQraUkf` + `OnlineCMAES`, truth-free search in the
    `[TUNED/kappa, TUNED*kappa]` trust region).

Result artifacts: `Python/SAD_Project/results_opt/qraukf_result_*.json` (fixed
= offline, `*_fixed.json`), `qraukf_validation_offline_online_*.json`.

## Simulink bit-parity strategy

The Simulink model is **not** a rewrite of the math; it is a block-diagram
trace of the C++ source, line by line. Every Simulink block maps to a C++
function or line range.

* **Golden traces come from the kernel itself.** `golden/make_qraukf_golden.cpp`
  links the real `Python/SAD_Project/cpp/estimation/sad_qraukf.cpp` (built by
  `golden/build_golden.sh`) and records nine scenarios, each chosen to exercise
  a different branch of `qraukf_step`: `imu_adapt`, `actuator_fixed`,
  `hybrid_gated`, `reject_storm`, `disturbance_ff`, `jae_open`, `disabled`,
  `tight_gate`, `huber_band`. Disturbances come from a deterministic
  xorshift64\* generator and every number is written with `%.17g`, so the CSVs
  reproduce the same doubles on any machine.
* **Four groups, because one tolerance cannot serve them all**
  (`matlab/qraukf_parity.m`):

  | group | covers | tolerance |
  |-------|--------|-----------|
  | flags / counters | `updated`, `rejected`, `downweighted`, `coasting`, `jae_*`, `initialized`, `nees_valid`, counters | exact |
  | first step | every continuous field at step 1 (no recursion upstream) | `1e-13` relative |
  | vectors | quaternion, bias, rates, `r_diag`, innovations, NIS, `omega_nom` | `1e-8` relative to the column scale |
  | matrices | `P` (9x9), `S` (3x3) | `1e-10` Frobenius relative |

  A single number cannot gate a flag, a covariance off-diagonal that is
  near zero by construction, and a NEES that is a ratio of traces.
* **Regression**: both gates are re-run for all nine scenarios:
  `qraukf_parity` (block level) and `qraukf_model_parity_all` (the `.slx`).

## Incremental parts (order an agent should add them)

| Part | Simulink base blocks | C++ kernel reference | Bit-parity target |
|------|---------------------|----------------------|-------------------|
| 0 | Bus Creator, Bus Selector, Constant, MATLAB Function (struct I/O) | `QraUkfParams`, `QraUkfState`, `QraUkfInput`, `QraUkfOutput` (`sad_qraukf.h:46-211`) | Bus layout matches header field-for-field |
| 1 | MATLAB Function (qmul, qconj, qnormalize, quat_from_rotvec, quat_to_rotvec) | `sad_qraukf.cpp:26-41`, `qraukf.cpp:109-111` | Bit-exact quaternion math |
| 2 | MATLAB Function (right-looking LLT factorisation with `psd_clamp` / `1e-12` fallbacks), Matrix Concatenate | `sad_qraukf.cpp:56-100` (`build_sigma`, `psd_clamp`) | Sigma points match C++ LLT path |
| 3 | MATLAB Function (weights lambda/c, wM/wC), Gain, Sum | `sad_qraukf.cpp:196-206` (scaled-UKF weights) | Weights match Basilisk convention |
| 4 | MATLAB Function (measurement update: sigma pass, zbar, S0, Pxz, R0, innov, hard gate, Huber weight, bias gate) | `sad_qraukf.cpp:227-364` | Innov, NIS, downweighted, rejected, updated match |
| 5 | MATLAB Function (R adaptation EWMA, clamps r_min/r_max) | `sad_qraukf.cpp:353-363` | `r_diag` trace matches C++ |
| 6 | MATLAB Function (time update: predict sigma propagation, rotvec integration, process noise Q, covariance reassembly) | `sad_qraukf.cpp:396-489` | `q_hat`, `bias_hat`, P match C++ |
| 7 | MATLAB Function (dropout coast: P inflation, coast counter) | `sad_qraukf.cpp:491-502` | `coasting`, `coast_steps` match |
| 8 | MATLAB Function (nominal rate: torque model, sub-stepped Euler, rate bound) | `sad_qraukf.cpp:504-528` | `omega_nom` matches C++ (incl. sub-steps) |
| 9 | MATLAB Function (orchestrator `qraukf_step`: update-then-predict order) | `sad_qraukf.cpp:155-539` | Full `qraukf_step` output matches |
| 10 | MATLAB Function (`qraukf_init`, `qraukf_reset`) | `sad_qraukf.cpp:122-153` | Init state matches C++ |
| 11 | MATLAB Function (NEES / consistency diagnostics) | `sad_qraukf.cpp:541-566` | `qraukf_nees` / `qraukf_nees_att` match |
| 12 | Switch / MATLAB Function (rate-source selection: IMU / Actuator / Hybrid) | `sad_qraukf.h:67-68`, `cpp:161-163,368-394` | `omega_hat` per rate source matches |
| 13 | MATLAB Function (Terma T1 failure modes: sun exclusion, rate-dependent R band, meas_sigma override) | `sad_qraukf.cpp:173-193` | `q_valid_eff`, `r_base` match C++ |
| 14 | Disturbance feedforward (onboard gravity-gradient torque) | `sad_qraukf.cpp:405-450`, `dynamics/sad_disturbance.h` | `tau_dist`, `inv_I_wrong` match C++ |

Each part is a Simulink subsystem (or referenced model) whose inputs/outputs
are the C++ struct fields. The agent verifies parity for part N before starting
part N+1.

## draw.io architecture

`architecture.drawio` shows the block diagram with every part numbered and the
C++ line ranges each part traces. Open it in draw.io (app.diagrams.net) or the
desktop app.

## Verification loop (as implemented)

1. `golden/build_golden.sh` builds `make_qraukf_golden` against the real kernel and
   writes the nine trace sets to `golden/out/`.
2. `qraukf_parity` replays them through the parts (init → step → NEES) and gates
   flags exactly, step 1 at `1e-13`, vectors at `1e-8`, matrices at `1e-10`.
3. `qraukf_model_parity_all` replays the same traces through `qraukf_port.slx`
   with the same gate, so the `.slx` is proven to add wiring, not behaviour.
4. A change is kept only when both gates pass on all nine scenarios.

Latest run, block level (`qraukf_parity`):

| scenario | steps | step 1 | vec | mat | nees |
|----------|-------|--------|-----|-----|------|
| actuator_fixed | 300 | 3.1e-18 | 4.1e-09 | 6.1e-11 | 2.2e-08 |
| disabled | 40 | 0 | 0 | 0 | 0 |
| disturbance_ff | 200 | 1.1e-16 | 4.1e-10 | 8.8e-12 | 6.2e-11 |
| huber_band | 180 | 5.4e-17 | 5.9e-11 | 1.2e-11 | 5.9e-11 |
| hybrid_gated | 300 | 1.1e-16 | 1.0e-10 | 3.7e-11 | 3.1e-10 |
| imu_adapt | 320 | 3.0e-17 | 6.3e-10 | 1.3e-11 | 1.3e-10 |
| jae_open | 220 | 1.9e-17 | 4.0e-10 | 7.9e-12 | 6.3e-11 |
| reject_storm | 200 | 2.2e-15 | 5.8e-10 | 1.2e-11 | 1.1e-10 |
| tight_gate | 160 | 2.2e-17 | 4.3e-10 | 1.7e-12 | 8.3e-10 |

Model level (`qraukf_model_parity_all`) reaches the same order on every scenario:

| scenario | steps | vec | mat |
|----------|-------|-----|-----|
| imu_adapt | 320 | 9.0e-10 | 1.0e-11 |
| actuator_fixed | 300 | 4.4e-09 | 5.7e-11 |
| hybrid_gated | 300 | 9.2e-11 | 3.3e-11 |
| reject_storm | 200 | 6.1e-10 | 1.2e-11 |
| disturbance_ff | 200 | 4.3e-10 | 9.4e-12 |
| jae_open | 220 | 4.2e-10 | 5.1e-12 |
| disabled | 40 | 0 | 0 |
| tight_gate | 160 | 3.3e-10 | 2.1e-12 |
| huber_band | 180 | 1.0e-10 | 1.8e-11 |

Flags and counters are identical on every scenario (exact match).

Nothing here is bit-exact against Eigen, and the README does not claim it is: the
remaining difference is library summation order in `chol`/`eig`/`inv`
amplified by the recursion, which is what the `1e-8` / `1e-10` gates bound.

## Speed (us/step, steady state, MATLAB R2026b)

`qraukf_speed` measures three numbers for the same work: the parts interpreted,
the `.slx` simulated (marginal cost per step, two run lengths), and the C++
kernel from `golden/out/kernel_bench.csv`.

| scenario | steps | parts (interpreted) | model (sim) | cpp kernel | model / cpp |
|----------|-------|---------------------|-------------|------------|-------------|
| imu_adapt | 320 | 202 us | 6.6 us | 1.0 us | 6.4x |
| actuator_fixed | 300 | 130 us | 8.6 us | 1.2 us | 7.4x |
| hybrid_gated | 300 | 147 us | 7.8 us | 1.2 us | 6.7x |
| reject_storm | 200 | 110 us | 10.5 us | 1.1 us | 9.6x |
| disturbance_ff | 200 | 125 us | 14.6 us | 1.2 us | 12.4x |
| jae_open | 220 | 221 us | 10.7 us | 1.1 us | 9.4x |
| disabled | 40 | 10 us | 2.3 us | 0.01 us | 254.7x |
| tight_gate | 160 | 150 us | 15.9 us | 1.1 us | 14.0x |
| huber_band | 180 | 118 us | 9.8 us | 1.1 us | 8.6x |

The model runs at 6–14x the C++ kernel per step. The parts interpreted are
100–200x slower — expected for interpreted MATLAB versus compiled C++. The
`disabled` scenario is cheap everywhere because the kernel returns immediately
when `enabled == false`.


## Files

* `README.md` — this specification
* `architecture.drawio` — Simulink base-blocks architecture diagram (parts 0–14)
* `macro_blocks.drawio` — 17-page macro-block decomposition with per-block detail pages
* `qraukf_port.slx` — the built model (generated, not hand-edited; rebuild it with
  `build_qraukf_model`)
* `parts/` — `part0_bus` … `part14_dist`, the port itself, one file per part plus a
  `*_test.m` for the leaf parts. `part9_orch.m` is the orchestrator: it inlines the
  quaternion helpers, the sigma builder, the PSD clamp and the disturbance
  feedforward, because a MATLAB Function block cannot call sibling files. It is the
  script that becomes the model's `QRAUKF_STEP` block, verbatim.
* `golden/` — `make_qraukf_golden.cpp` (the generator), `build_golden.sh` (builds it
  against the real kernel + Eigen) and `out/` (nine `_params.m`, `_in.csv`,
  `_truth.csv`, `_out.csv`, `_state.csv`, `_init.csv` sets)
* `matlab/` — the harness and the model builder:
  * `qraukf_buses.m` — the four `Simulink.Bus` objects (run before using the model)
  * `build_qraukf_model.m` — builds `qraukf_port.slx` from `parts/` and `qraukf_unpack.m`
  * `qraukf_unpack.m` — trace row → `QraUkfInput` bus (the model's input boundary)
  * `qraukf_initial_state.m` — the Unit Delay initial condition (part 10)
  * `qraukf_parity.m`, `qraukf_parity_detail.m` — block-level gate and its
    per-column drill-down
  * `qraukf_model_parity.m`, `qraukf_model_parity_all.m` — model-level gate, one
    scenario or all nine

## Building and running the model

```matlab
cd SIMULINK_QRAUKF_PORT/matlab
qraukf_buses();                     % bus objects -> base workspace
build_qraukf_model();               % writes ../qraukf_port.slx (dt = 0.1 s)
qraukf_model_parity_all();          % replay all nine golden traces
```

`build_qraukf_model('Dt', dt, 'Params', par)` builds with a scenario's tuning
struct as the initial condition; the harness uses that once, then swaps
`qraukf_s0` per scenario so one model serves all nine traces.

`build_qraukf_model` ends with `set_param(mdl, 'SimulationCommand', 'update')`,
so a chart that is not codegen-clean fails at build time. That is the only
code-generation gate available here: `codegen` itself is not installed in this
environment (`ver` lists no MATLAB Coder, only MATLAB/Simulink/Compiler), so the
chart's restrictions are enforced by the block compile, not by a standalone
build. `build_qraukf_model('Update', false)` skips that step when you want to
inspect a half-built model.

The diagram is three blocks plus the state loop:

```
u_raw --> [U_UNPACK] --> u --> [QRAUKF_STEP] --y--> y
                                     |    ^
                                     s    | s_prev
                                     v    |
                                 [Unit Delay]   (IC = qraukf_s0)
```

Two deliberate departures from "everything is a bus", both forced by the base
block set:

* **The input boundary is numeric.** A root Inport typed with a `Simulink.Bus`
  object cannot be fed from the MATLAB workspace in R2026b — the external-input
  loader rejects the struct array a bus needs. `u_raw` therefore carries one
  recorded trace row (`[1 22]`, the golden CSV minus its step index) and
  `U_UNPACK` assembles `QraUkfInput` inside the diagram. Output buses log fine
  (`SaveFormat = Dataset`).
* **Bus vectors are columns** (`[3 1]`, `[4 1]`) and C++ `int`/`long long` fields
  are `double` in the buses. Columns match Eigen and keep the algorithmic layer
  free of transposes; the counters stay exact in a double far below `2^53`, which
  saves every `int32`/`int64` cast in the chart. Both are documented in
  `qraukf_buses.m` and `parts/part0_bus.m`.

## Base-block decomposition (progressive)

The monolithic `QRAUKF_STEP` MATLAB Function block is being progressively decomposed
into base Simulink blocks. Two models exist:

| Model | Description |
|-------|-------------|
| `qraukf_port.slx` | Baseline: single MATLAB Function block (all math) |
| `qraukf_port_blocks.slx` | 6 base-block subsystems added alongside the MATLAB Function block |
| `qraukf_port_decomposed.slx` | Full decomposition: smaller MATLAB Function block + base-block subsystems (build in progress) |

### What has been done

**Level 1 — Base-block subsystems added (verified parity on all 9 scenarios):**

| Subsystem | Blocks used | What it computes |
|-----------|-------------|------------------|
| `UkfWeights` | Gain, Sum, Product | lambda, c, wM, wC (scaled-UKF weights) |
| `RAdapt` | Product, Sum, MinMax | r_diag EWMA + clamp [r_min, r_max] |
| `DropoutCoast` | Product, Sum, MinMax, Switch | P inflation + coast counter + cap |
| `RateSourceSwitch` | Switch | omega_hat per rate source (IMU/Actuator/Hybrid) |
| `TermaT1` | Switch, Constant | Sun exclusion cone + rate-band R selection |
| `NomRate` | Integrator, Cross Product, Product, Sum | Sub-stepped Euler torque model |

The script `matlab/decompose_qraukf_all.m` adds these subsystems to the baseline model.
Parity verified: all 9 scenarios pass (vec ≤ 2.6e-09, mat ≤ 7.3e-11, flags exact).

**Level 2 — Smaller MATLAB Function block (stage 1: weights externalised):**

`matlab/build_qraukf_stage.m` builds `qraukf_port_stage<N>.slx` from scratch, adding
one externalised group per stage. Stage 1 moves the scaled-UKF weights (cpp:196-206)
out of the chart into a `UkfWeights` subsystem built from base blocks only
(Constant / Sum / Product / Gain / Vector Concatenate) and feeds them back through a
single numeric inport `v` = `[lambda, c, wM(19), wC(19)]` (40x1).  (The 9-state kernel uses `kN = 9`; the stage-1 model has not been re-generated for it yet.)

Two R2026b API facts, both found by introspection and both previously wrong:

* **Port numbers are per-direction.** For a MATLAB Function block, `add_line` reads a
  *source* by its **outport** and a *destination* by its **inport**. With 2 outputs
  there is no `/15` or `/16` — `QRAUKF_STEP/1` and `/2` as sources already are `y`
  and `s`. The earlier "Invalid Simulink object name 'QRAUKF_STEP/15'" was this.
* **`Stateflow.Data` has no `Size` property** in R2026b. The dimension lives on
  `d.Props.Array.Size`; `d.Size = ...` throws
  `Unrecognized property 'Size' for class 'Stateflow.Data'`.

Charts must also be typed explicitly (`type_ports`): the state port feeds a Unit Delay
that feeds it back, so inference is circular and silently degrades to
`double (assumed)` — which produces `Property 'q' is not recognized as valid ...
"s.q"` for every bus field.

Status: stage 1 **builds and compiles** (`SimulationCommand = update` clean), but
parity still **fails**: `imu_adapt` gives `vec 9.99e+00`, `mat 1.00e+00`, 1719
exact-flag mismatches. That signature — every flag false and the covariance
unrelated — is the chart taking its `if ~(c > 1e-12) return;` early exit on every
step, so the next diagnostic is to log `v` at the `UkfWeights` output and compare it
against the analytic values (`alpha=0.02, kN=6, kappa=0` →
`lambda=-5.9976`, `c=2.4e-3`, `wM=(1)=-2499`, `wM(2:)=208.33`).

`matlab/qraukf_stage_parity.m` is the stage-aware parity harness (same gate as
`qraukf_model_parity_all`, model named `qraukf_port_stage<N>`, `Cases` parameter to
run a subset).

### Next steps

1. Log `v` from `UkfWeights` and fix the value/packing mismatch (stage 1)
2. Stage 2: TermaT1 (sun exclusion + rate bands) externalised
3. Stage 3: RateSourceSwitch; stage 4: RAdapt; stage 5: NomRate; stage 6: DropoutCoast
4. Re-run `qraukf_stage_parity` after every stage; keep `qraukf_port.slx` as the
   known-good baseline

The model targets **MATLAB R2026b** (Simulink) using base blocks only, so it runs on a
standard Simulink license with no blockset add-ons. R2026b (version 26.2) was released
September 23/24, 2026 and is the current release as of this writing.

| Guideline | Rationale / 2026b note |
|-----------|------------------------|
| **MATLAB Function blocks** for all math | Supported in 2026b; use `#codegen` pragma so the block is codegen-ready for Simulink Coder / Embedded Coder if deployed to flight hardware. |
| **`chol`, `eig`, `inv` inside MATLAB Function** | Supported for code generation in 2026b, but **`try/catch` is not**. `part9_orch.m` therefore implements the Cholesky fallback chain as `chol_llt_once` returning a success flag (same right-looking algorithm and same "pivot must be positive" test as Eigen's LLT), and takes `real()` of the eigen reconstruction because `eig` is complex-typed for codegen even on a symmetric matrix. |
| **Bus objects** (`Simulink.Bus`) | Define one bus object per C++ struct (`QraUkfParams`, `QraUkfState`, `QraUkfInput`, `QraUkfOutput`) with field names/types matching `sad_qraukf.h` exactly. |
| **Sample time** | Inherited (`-1`) or fixed `dt` from `QraUkfInput.dt`; do not hard-code `0.1` — read it from the input bus so the filter runs at the simulation step. |
| **Fixed-point vs double** | Keep everything `double` for bit parity with C++; add fixed-point only in a later, separate part if flight code requires it. |
| **No Stateflow / no S-functions** | Keeps the model portable across 2026b and onward; branching inside MATLAB Function blocks (`if/else`) replaces Stateflow transitions (rate-source switch, coast, adapt gate). |
| **Code generation** | Enable `Simulink Coder` / `Embedded Coder` with `ert.tlc`; verify generated C matches the hand-written C++ kernel numerically (rel_tol 1e-12). |
| **Parity harness** | Run the Simulink model and the C++ kernel on the same golden input trajectory; log every output/trace and compare per part. |

Add a `MATLAB 2026b` note block on each detail page when you fill in the base blocks, recording any version-specific block choices.
