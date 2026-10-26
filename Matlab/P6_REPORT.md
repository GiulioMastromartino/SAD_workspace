# P6 — the closed loop, from the components

**Status: done.** The six Tier B blocks, wired the way the kernel steps its
modules, reproduce the validated `SAD Plant + ACS` trajectory. The generated
model is `Matlab/examples/sad_loop.slx`; the gate is `Matlab/tests/test_loop.m`;
the contract revision is **ABI 3**.

---

## 1. What was asked

> Generate a generated `.slx` with all the connections to replicate the single
> simulation.

The single simulation is `SAD Plant + ACS`: one block, 11 inputs, 34 outputs,
validated against the kernel at 1 ULP. The loop model is the same mission
decomposed into `Sun → Sequencer → Controller → Thruster → Plant`, with the star
tracker on the attitude as telemetry.

The point is not a picture of the wiring. The point is that a user can replace
one block and still be running *the* simulation everywhere else. That only
holds if the untouched blocks reproduce the single run, which is what this
phase establishes.

## 2. Why ABI 2 could not do it

The ABI 2 components were no-feedthrough: at step *k* they output the result of
the update with `u(k−1)`. The loop therefore ran one sample late. That is not a
cosmetic shift in a closed loop:

| Loop | dt | Result in 120 s |
|---|---:|---|
| ACS kernel | 0.1 | fuel 0.4343 g, phase 2, cone 0.0035° |
| ABI 2 loop | 0.1 | **diverges**: 95.4 g, phase stuck at 0 |
| ABI 2 loop | 0.02 | stable but 0.4724 g (+11.8 %), 10.7° peak slew error |

The detumble rate loop has a time constant of ≈ I/P ≈ 0.09 / 0.88 ≈ 0.1 s, so at
the 0.1 s sample time the extra sample of delay is exactly a destabilising
half-time-constant. Shrinking dt was rejected: it is 5× the cost, it changes the
sample grid the user sees, and it still did not match the kernel (the ABI 2 loop
at 0.02 s was 12 % high).

Two things were wrong, and both are timing:

1. **latency** — no-feedthrough components;
2. **a fixed sun roll reference** — the kernel sets `sun_.params.roll_ref` from
   the *current attitude* before every step:
   `roll_ref = quat_to_dcm(q)ᵀ · (0,1,0)`, i.e. body **+Y** in inertial. At the
   start of Track (t ≈ 4.8 s) that vector is ≈ `[-0.9998, 0.0201, 0]`; at 120 s
   it is ≈ `[-1, 7.6e-5, 1.5e-4]`. No constant can stand in for it.

## 3. ABI 3

`sad_simulink_api.h` (version 3):

- `SAD_SL_SUN_U_ROLL_REF = 1`, `SAD_SL_SUN_U_COUNT = 4`. The Sun block's input
  is now `(t, roll_ref)` where `roll_ref` is 3 doubles.
- `int sad_sl_kind_feedthrough(int kind)` — 1 for THRUSTER … SUN, 0 for PLANT
  and PLANT_ACS. The gateway and the tests read this predicate; there is no
  second list of "which kinds feed through".
- `sad_sl_eval(handle, u, y, err, len)` — produce `y(k) = f(u(k), state)` for a
  feedthrough kind **without advancing the state**.
- `sad_sl_commit(handle, err, len)` — adopt the state produced by the last
  `eval`, and publish its output.

`sad_sl_config` is unchanged in this revision. The Sun's configured
`sun_roll_ref` is now the *initial* reference (used by `init` and by the ACS
kind); the block overwrites it from the input on every step.

### 3.1 How eval/commit is implemented

The ABI already had an exact state codec: `save_kind` / `restore_kind`, the same
functions SimState uses. `sad_sl_eval` reuses it instead of duplicating the
component state in a second structure:

```
before  = save_kind(h)          // exact text blob of the live state
rc      = step_kind(h, u)       // advance the scratch copy
h->y    = publish()             // the output of this step
y       = h->y                  // hand it to the caller
pending = save_kind(h)          // the advanced state
restore_kind(h, before)         // put the live state back
```

`sad_sl_commit` restores the `pending` blob and publishes. The cost is two
serialisations per component per step; the largest blob is the star tracker
(RNG + measurement, ≈ 7 KB). For a single 120 s run at 0.1 s that is 4.8 MB of
text churn and it measures at ~2.5 s wall, so it is the right trade against a
second, drift-prone representation of every module's state.

A rejected `eval` restores `before` and returns the error; the state is
untouched. `step`, `init`, `reset` and `restore` clear a pending evaluation.
`commit` without a preceding `eval` is `SAD_SL_ERR_STATE`.

### 3.2 The gateway

`sfun_sad_block.c`:

- `ssSetInputPortDirectFeedThrough(S, i, sad_sl_kind_feedthrough(kind))`;
- `mdlOutputs`: feedthrough kinds gather `u(k)` and call `sad_sl_eval`; PLANT and
  PLANT_ACS copy `sad_sl_last_output()` as before;
- `mdlUpdate`: feedthrough kinds call `sad_sl_commit`; PLANT and PLANT_ACS gather
  `u(k)` and call `sad_sl_step`.

The loop is closed through the plant, which is a state block, so there is no
algebraic loop. Simulink would refuse to compile one; the fact that
`sad_loop.slx` runs is the structural check.

### 3.3 Signals, not parameters

The Sun block's mask no longer exposes `sun_roll_ref` (the ACS dialog still
does). The Sun's two ports are `t` and `roll_ref`, generated from the gateway's
`PortSpec` table like every other port. The library regenerated to
**87 dialog parameters** across the seven blocks (was 88).

## 4. The loop model

`Matlab/examples/make_loop.m` → `Matlab/examples/sad_loop.slx` (git-ignored,
like the library and the demo; the generator is the source of truth).

```
Clock ─────────────► Sun(t, roll_ref) ──► Sequencer(q, w, q_sun, t)
  ▲                     ▲                      │
  │                     │                      ▼
  │   roll_ref = body +Y (three Fcn blocks)  Controller(q, w, q_des, mode)
  │                     │                      │
  │                     │                      ▼
  └──────────────────  Plant(r, v, q, w) ◄── Thruster(F_des = 0, T_des = τ)
                              ▲
             Star Tracker(q, w)  (telemetry only)
```

- zero external force and torque: two `Constant` blocks and two `Sum` blocks
  (replace the constants with Inports to inject a disturbance);
- roll reference: three `Fcn` blocks implementing
  `[2(xy−wz), 1−2(x²+z²), 2(yz+wx)]` on the plant quaternion, merged by a Mux —
  the second row of the body-from-inertial DCM, no toolbox needed;
- star tracker wired and logged, but the controller uses truth, as the kernel
  does; it is telemetry, not an estimator;
- fixed-step discrete at 0.1 s, `StopTime = 120`, 17 named Outports, a Scope on
  the phase, `PreLoadFcn` path setup so the file runs from a fresh session. The
  120 s default is the same preview as the demo: track is reached at 4.8 s and
  99.7 % of the propellant is spent by 120 s (0.434322 of 0.435594 g), so the
  short run shows every phase and the whole cost. `make_loop('StopTime', 11600)`
  runs the full two-orbit mission (116 001 samples, ~29 s) and matches the ACS
  block over it: `q` max 7.9e-15, fuel 7.7e-10 g;
- instances carry the library names (`SAD Sun`, `SAD Sequencer`, …), so the
  label below a block matches the icon. The icon prints the block name, the ABI
  and `dt`, and the quaternion convention on three separate lines: the previous
  generator used three `disp` calls, which all draw at the icon centre and made
  the text overlap into an illegible blob on a 100 px wide block;
- a note on the canvas stating the timing convention and the body +Y rule.

The step order in the model is the kernel's:
`sun → sequencer → controller → thrusters → plant`. The star tracker runs too
(it is evaluated because it is wired), which is harmless: no output of it feeds
back.

## 5. Verification

### 5.1 Native

- `tests/test_abi.c`: **519 checks, 0 failures**. New in P6:
  - `sad_sl_kind_feedthrough` for all seven kinds;
  - for each component kind, `eval + commit` is bit-identical to `step`, for two
    consecutive steps;
  - two `eval`s before one `commit` return the same output and advance the star
    tracker's RNG exactly once;
  - `eval` on PLANT and PLANT_ACS is `SAD_SL_ERR_STATE`;
  - `commit` without `eval` is `SAD_SL_ERR_STATE`; a `step` clears a pending one;
  - a NaN input is rejected with `SAD_SL_ERR_NUMERIC` and leaves the state
    untouched (the next valid step matches a fresh handle bit for bit);
  - the Sun output changes when `roll_ref` changes (a roll reference parallel to
    the sun is degenerate by definition and falls back).
- `contract/abi_check.c`: compiles as C99 and as C++17 with
  `-Wall -Wextra -pedantic -Werror` at ABI 3 and sun width 4.
- `tests/make_tierb_golden.cpp` regenerated its five component traces with the
  new feedthrough alignment (row *k* = output after the step with `u_k`) and a
  varying sun `roll_ref`.

### 5.2 MATLAB

| Gate | Result |
|---|---|
| `test_tierb` (7 blocks, 87 dialog parameters, 5 golden traces) | worst **1.1e-16** relative |
| `test_loop` (loop vs ACS, 1201 samples) | worst **2.4e-15** relative |

`test_loop` compares:

| Signal | Alignment | Worst difference |
|---|---|---:|
| `r`, `v`, `w` | same row | 6.4e-33, 3.4e-31, 6.0e-16 |
| `q` (angle) | same row | 0 |
| `phase` | loop *k* = ACS *k+1* | 0 (exact) |
| `fuel_kg` | one row late | 5.0e-16 relative |
| `tau` | one row late | 2.4e-15 relative |
| `thr` (12 jets) | one row late | 1.2e-15 absolute |

The one-row shift is not a defect: the plant at row *k* is the state at `t_k`,
while the commands at row *k* act during `[t_k, t_k + dt)`. The ACS reports the
commands after the step it just took, so it shows them one row later. Plant
states need no shift.

Outcome of the generated model: phase 0 → 2, fuel **0.434322 g**, sun-cone
angle **0.0035°**, |w| **3.7e-6 rad/s** — the same mission as the single-run demo
(0.434322228 g) and the kernel.

### 5.3 Performance

Measured on the reference machine (Apple arm64, R2026b), 1200 s of mission
(12 000 steps), compile cost amortised:

| Model | Wall | Per step | Real-time factor |
|---|---:|---:|---:|
| `sad_loop` (6 blocks) | 2.73 s | 227 µs | 440× |
| `SAD Plant + ACS` | 0.10 s | 9 µs | 11 661× |

The full 11 600 s mission through the ACS block takes 0.35 s. The loop is ~25×
slower per step, which is the price of `eval`/`commit`: each component
serialises its state twice per step (the star tracker's RNG blob is the largest).
For a single simulation that is irrelevant — 120 s of mission still runs in
0.34 s — and it buys exactness without a second state representation. If the
loop ever becomes a batch tool, the codec is the thing to replace, not the
timing convention.

### 5.4 One command

`Matlab/tests/run_everything.sh` now builds the examples (step 8) and runs nine
gates; `run_all.m` includes the loop gate. Exit 0.

## 5b. P6b — the binary codec (text vs binary)

### 5b.1 What the measurement said

A bench against the shipped core (`/tmp` harness, nothing in the repo changed)
timed the state copy that `eval` and `commit` need, per component per step:

| Component | Blob | save | restore | per step |
|---|---:|---:|---:|---:|
| Star tracker | **6 760 B** | 27.6 µs | 44.7 µs | **144.7 µs** |
| Thruster | 109 B | 2.6 | 2.6 | 10.3 |
| Sequencer | 116 B | 2.2 | 2.0 | 8.4 |
| Sun | 118 B | 1.9 | 1.6 | 7.0 |
| Controller | 61 B | 1.0 | 1.1 | 4.2 |
| **total** | | | | **174.6 µs (71 % of 227 µs/step)** |

The star tracker alone is 59 % of the loop: its `std::mt19937` state is
serialised as 6 760 **decimal characters** on every eval and every commit. The
plant's RK4 step, by comparison, is 0.17 µs — 0.07 % of the step. A Heyoka
integrator cannot move that needle; a binary copy can.

### 5b.2 What was built

- `sad_sl_set_codec(h, mode)` (ABI 3, additive): `0` = the text blob (default,
  unchanged), `1` = a fixed-size binary snapshot. The snapshot copies the same
  fields the text path serialises, field for field, including the thruster's
  post-restore recompute, so the two modes restore the same bits.
- `sad_sl_save()` / `sad_sl_restore()` are **not** affected: SimState, Fast
  Restart and the golden runs still use the text blob, in both modes. A binary
  block saves the same state as a text block.
- From MATLAB: a `codec` popup (`text` / `binary`) on every block, written into
  the configuration struct as `codec_mode` and read by the gateway by name, so
  the C struct and the ABI are untouched. A popup hands the mask workspace the
  selected *index*, not the string — the mask converts it.
- `examples/make_binary_loop.m` → `examples/sad_binary_loop.slx`: the loop with
  the popup set to `binary` on all six blocks.
- `tests/test_binary_loop.m`: the P6 parity gate on the binary model, plus a
  wall-time comparison against the text model (gate: binary ≤ 0.7 × text).

### 5b.3 Measurements

| | text | binary |
|---|---:|---:|
| 120 s run, warm | 0.385 s | **0.136 s** (2.8×) |
| per step | 321 µs | 113 µs (63 µs without the model compile) |
| eval+commit, five components (C level) | 184 µs | **12.7 µs** (14.5×) |
| trajectory vs `SAD Plant + ACS` | 2.4e-15 | 2.4e-15 (identical) |

The trajectory is the same: the binary model reproduces the ACS block with the
same worst difference as the text loop (2.36e-15 over 1201 samples), and the
C ABI suite (630 checks) asserts that the two codecs produce bit-identical
outputs and bit-identical SimState blobs.

### 5b.4 What is left

The step is now dominated by Simulink's own per-block overhead (~60 µs for
six blocks, the roll-reference Fcn/Mux and the logged signals), not by the
kernel (0.5 µs of component steps). The next lever is not another codec: it is
fewer blocks (the single `SAD Plant + ACS` block is 3 µs per step) or a
variable sample time in the tracking phase, where 99.96 % of the mission steps
happen. A Heyoka/RK4 hybrid is an accuracy question, not a speed one: the
integration is 0.07 % of the step.

## 6. Decisions and rejected alternatives

| Decision | Why |
|---|---|
| Direct feedthrough on the five components | It is the kernel's timing; the plant still breaks the loop, so no algebraic loop |
| `eval` + `commit` via the existing state codec | Exact by construction and shares the SimState path; a second copyable state struct would drift |
| Sun `roll_ref` as a signal | The kernel derives it from the attitude every step; a parameter cannot reproduce the roll |
| dt stays 0.1 s | The validated sample time; shrinking it masked the bug and cost 5× |
| No unit-delay block in the loop model | It would reintroduce the latency; the plant is the natural break |
| Star tracker in the model but not in the loop | The validated kernel's controller uses truth; wiring the measurement back would be a different controller, not this simulation |
| Loop model generated, not committed | Same rule as the library and the demo: no checked-in artefact can drift from the ABI |
| Text codec stays the default | The binary codec is a speed option, not a new contract; `sad_sl_save()` keeps the text blob either way |
| The codec is a mask popup, not a second library | One library, one block set, one dialog; the choice is visible per block |

## 7. Files

```
Matlab/contract/sad_simulink_api.h        ABI 3: sun roll_ref, eval/commit, predicate, codec
Matlab/contract/abi_check.c               version/width assertions
Matlab/contract/BLOCKS.md                 ABI 3: §1, §4.6, §5, §6, §6.4, §6.5, §7, §11
Matlab/simulink/abi/sad_simulink_core.cpp sun input, eval/commit, pending state, binary codec
Matlab/simulink/blocks/sfun_sad_block.c   feedthrough flags, eval/commit dispatch, codec_mode
Matlab/lib/sad_mask_spec.m                sun_roll_ref is ACS-only
Matlab/lib/make_library.m                 ABI 3 label, codec popup
Matlab/examples/make_demo.m               ABI 3 label
Matlab/examples/make_loop.m               new: generates sad_loop.slx (Codec option)
Matlab/examples/make_binary_loop.m        new: generates sad_binary_loop.slx
Matlab/tests/test_abi.c                   ABI 3 + feedthrough + codec checks (630)
Matlab/tests/make_tierb_golden.cpp        sun inputs, feedthrough alignment
Matlab/tests/test_tierb.m                 unchanged gate, new goldens
Matlab/tests/test_loop.m                  new gate (model + codec selectable)
Matlab/tests/test_binary_loop.m           new gate: exact and faster
Matlab/tests/run_all.m                    loop gate + binary-codec gate
Matlab/tests/run_everything.sh            builds the examples, 9 steps
Matlab/README.md                          P6, the loop model, timing
Matlab/P6_REPORT.md                       this file
```

## 8. Limitations

- The loop model is fixed at 0.1 s. Changing `dt` in the masks without changing
  the solver step desynchronises the blocks (they would all still agree with each
  other, but not with the kernel's recorded run, which is at 0.1 s).
- `roll_ref` must not be parallel to the sun; the module falls back to +Z and
  then +Y. The loop's body +Y is never parallel in this mission (the body +X
  tracks the sun), so the fallback is never exercised in the nominal run.
- Accelerator and Rapid Accelerator are still refused (struct block parameter,
  no TLC). Fast Restart is the supported re-run path.
- The ABI-2-to-3 change is visible: a model built by `make_library` before this
  change has a one-input Sun block and no-feedthrough components. Regenerating
  the library is required, and the port widths fail loudly if it is not done.
