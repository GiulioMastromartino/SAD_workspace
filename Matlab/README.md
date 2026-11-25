# `Matlab/` — the Simulink product

Everything a Simulink user needs lives here. The C++ library itself stays where
it is (`Python/SAD_Project/cpp/`); this folder is the boundary, the build, the
tests and the documentation.

```
Matlab/
  sad_setup.m                put bin/ and lib/ on the path (once per session)
  contract/                  ABI + conventions (frozen at P0)
    sad_simulink_api.h         the only C interface the MEX sees
    BLOCKS.md                  ports, lifecycle, validation rules, Simulink mapping
    CONVENTIONS.md             frames, quaternions, units, known limitations
    abi_check.c                compile-only guard: proves the header is C99-clean
  build/
    sad_build.m                mex-from-source build (no CMake, no prebuilt .a)
  simulink/
    abi/sad_simulink_core.cpp    sad_sl_config <-> ScenarioSpec, lifecycle, errors
    abi/sad_config_default.cpp   MEX: the validated preset as a MATLAB struct
    blocks/sfun_sad_block.c      the S-function gateway (plain C99), all kinds
  lib/
    sad_block_kinds.m          the published blocks: key, name, kind, port tables
    sad_mask_spec.m            the mask dialogs as data: field, group, unit, kinds
    sad_block_ports.m          port names/widths, read from the gateway's tables
    make_library.m             builds lib/sad_lib.slx: all twelve masked blocks
    sad_lib.slx                generated; the blocks users drag into a model
  examples/
    make_demo.m                builds examples/sad_demo.slx: our block, wired
    make_loop.m                builds examples/sad_loop.slx: the component blocks, looped
    run_st_validation.m        runs the star-sensor harness and reports dq [arcsec]
    sad_demo.slx               generated; open it and press Run
    sad_loop.slx               generated; the Tier B loop, same trajectory
    sad_loop_stValidation.slx  local working model: colleague sensor vs the tracker
  tests/
    test_abi.c                 967 checks against the C ABI, no MATLAB needed
    run_abi_tests.sh
    test_single_run.cpp        32 kernel checks, no MATLAB needed
    run_cpp_tests.sh
    capture_baseline.py        kernel baseline capture / comparison (P1 gate)
    baseline/kernel_baseline.json   14 scenarios, 261k simulated steps
    make_golden.cpp/.sh        golden-trace generator (same sources as the MEX)
    make_tierb_golden.cpp      Tier B reference traces: calls the modules directly
    run_tierb_golden.sh
    golden/
      takeoff_dt0p1.csv        201 rows, every step (t = 0..20 s)
      mission_dt0p1.csv        1161 rows, full run, decimated to 10 s
      tierb_*.csv              one 21-row trace per component block
      manifest.txt             counts, aggregates, preset identity
    smoke_simulink.m           P2 gate: the S-function vs the golden trace
    run_mission.m              full 11 600 s mission through the block
    sad_run_block.m            throwaway-model helper for the S-function
    sad_run_lib.m              throwaway-model helper for the library block
    test_library.m             P3 gate: mask, ports, parity, dialog edit
    test_tierb.m               P5 gate: block set, masks, golden replay
    test_loop.m                P6 gate: the wired loop == SAD Plant + ACS
    test_demo.m                P3 gate: double-click, path, golden at t = 120 s
    test_negative.m            P4 gate: bad config, NaN input, two instances
    test_simstate.m            P4 gate: save at t = 5, resume, compare
    test_sim_modes.m           P4 gate: Accelerator refusal, Fast Restart
    run_all.m                  every MATLAB gate, with a summary
    run_everything.sh          native + MATLAB gates, one command
  bin/                       built MEX files (git-ignored)
```

## Status

| Phase | State |
|---|---|
| P0 — contract | **done**: frozen and versioned (**ABI 10**), C99/C++17-checked, documented.  The ABI numbers below are the value at that phase; the current header is always the truth |
| P1 — kernel extraction | **done**: `sad::SingleRun`, 14/14 baseline scenarios bit-identical |
| P2 — C ABI + MEX | **done**: block builds and runs in Simulink, 1 ULP from the kernel |
| P3 — Tier A block | **done**: masked library block, named ports, demo model, `sad_setup` |
| P4 — verification | **done on R2026b**: 6 model gates, failure modes, SimState, Fast Restart |
| P5 — Tier B blocks | **done**: ABI 2, five component blocks + plant, per-kind masks and validation, module-reference goldens |
| P6 — the loop | **done**: ABI 3, direct-feedthrough components, sun roll reference as a signal, `examples/sad_loop.slx` reproduces the ACS to 2.4e-15 |
| P6b — the binary codec | **done**: the eval/commit rollback copies a fixed-size snapshot instead of formatting the SimState blob; `examples/sad_binary_loop.slx`, 2.8x faster, same numbers |
| P7 — Simulink vs the C++ plant | **done**: ABI 6 (historical), L1 allocator by default, 100 Hz settle, orbit hold, estimator, production gains, capability switches (imu/star-tracker models, pointing, disturbance sources, QRAUKF, external environment); `MC-001_MONTE_CARLO.md` |

Evidence and decisions: **`P0_P1_REPORT.md`** (contract and kernel),
**`P2_REPORT.md`** (the block), **`P3_P4_REPORT.md`** (the product gates),
**`P5_REPORT.md`** (the component blocks), **`P6_REPORT.md`** (the closed loop).

## Quick start

```matlab
cd Matlab/build
sad_build                       % -> Matlab/bin/*.mex<ext>
cd ../lib
make_library                    % -> Matlab/lib/sad_lib.slx

cd ..
sad_setup                       % or: run('<repo>/Matlab/sad_setup.m')
```

`sad_setup` adds exactly two folders — `Matlab/bin` (the MEX) and `Matlab/lib`
(the block) — and reports what it found. Nothing else is added to the path, so
it cannot shadow a function of your own.

Then, in any model:

```matlab
add_block('sad_lib/SAD Plant + ACS', 'my_model/SAD Plant + ACS')
```

Drag it from `lib/sad_lib.slx` in the Library Browser instead, if you prefer.
Double-click the block to edit the configuration; every field has its unit in
the prompt and a one-line explanation in the tooltip. The defaults are the
validated `ACS_*` preset, not the untuned `BatchParams`.

## Block catalogue

`lib/sad_lib.slx` holds twelve blocks. The first runs the whole validated
mission; the other eleven are the same modules as separate components, for users
who want to build their own loop.

| Block | In → Out | What it does |
|---|---|---|
| **SAD Plant + ACS** | 4 ports / 11 → 14 ports / 39 | The whole loop: sensors, sequencer, controller, thrusters, plant, the in-flight orbit hold and the attitude estimator. The supported way to run the mission |
| **SAD Sun** | 2 → 2 | Sun direction and sun-pointing attitude vs (time, roll reference) |
| **SAD Star Tracker** | 2 → 2 | Truth attitude/rate (and Sun) → noisy measurement + `valid`. `star_tracker_model` 0 = project, 1 = Terma T1, 2 = catalogue (5 Hz framing, Sun/Earth exclusions, re-acquisition) |
| **SAD Attitude Filter** | 4 → 5 | Star-tracker attitude filter (EST-001), QRAUKF or UKF: measurement, `valid`, measured rate and the commanded torque in → `q_hat`, `est_valid`, `bias_hat`, `omega_hat`, and `member` (the published member when `est_bank_n > 1`) |
| **SAD IMU** | 1 → 2 | Gyro model: truth rate → measured rate + the injected bias. `imu_model` selects the project IMU or the Safran STIM277H |
| **SAD Sequencer** | 4 → 3 | Detumble → slew → track; outputs `q_des`, controller mode, phase |
| **SAD Controller (quat PD)** | 4 → 1 | Quaternion PD, three gain sets, torque saturated at `tau_max` |
| **SAD Thruster Set** | 2 → 4 | Wrench → realised force/torque, 12 throttles, fuel. The default allocator is the L1 block allocator: propellant-optimal and it delivers the whole commanded wrench |
| **SAD Orbit Hold** | 3 → 3 | In-flight orbit radius hold: state in → commanded body force out (REQ-001 option b) |
| **SAD Plant** | 2 → 4 | Body wrench → orbital state (`r`, `v`, `q`, `w`) |
| **SAD Quaternion Error** | 2 → 3 | Two attitudes → ZYX Euler difference on three ports, arcseconds |

Every block is discrete at `dt` (default 0.1 s), so use a fixed-step discrete
solver. The component blocks other than the two plants are direct feedthrough: their output at step
*k* is a function of the input at *k* and their current state, which is the
kernel's timing. `SAD Plant` and `SAD Plant + ACS` publish their state instead
and are the only blocks that advance the dynamics; use them to break a loop.
Quaternions are scalar-last, `[qx qy qz qw]`, body-from-inertial; frames and
units are in `contract/CONVENTIONS.md`. Port-by-port tables are in
`contract/BLOCKS.md` §4 and §6.1.

Wiring the components is the user's job by design: the ACS block contains the
mission wiring, and a generic component should not assume it. `examples/sad_loop.slx`
is the reference wiring — the component blocks in the kernel's order — and
`tests/test_loop.m` proves it reproduces the ACS trajectory (2.4e-15 relative),
because direct feedthrough removed the sample of loop latency that ABI 2 had.
`tests/test_tierb.m` additionally pins each component to a reference generated
by calling the module directly.

## The demo model

`examples/make_demo.m` writes `examples/sad_demo.slx`: the library block with its
four inputs at zero, its twelve outputs as named Outports, and two Scopes on the
mission metrics.

```matlab
cd Matlab/examples
make_demo                       % just write the model
make_demo('Run', true)          % write it, simulate 120 s, plot the result
make_demo('StopTime', 11600)    % the whole mission instead of the preview
```

The generated model looks after itself: its `PreLoadFcn` adds `Matlab/bin` and
`Matlab/lib` if the block cannot be resolved already, so double-clicking
`sad_demo.slx` and pressing **Run** works in a fresh session with no `addpath`.
Both folders are needed — without `bin` the S-function is missing, without `lib`
the linked block cannot load. Because the callback holds absolute paths, the
`.slx` is machine-specific: re-run `make_demo` after moving the repository.

The model is generated rather than checked in so it cannot drift from the ABI,
and all three `.slx` artefacts are git-ignored: `make_library`, `make_demo` and
`make_loop` are the committed sources of truth.

## The loop model

`examples/make_loop.m` writes `examples/sad_loop.slx`: the nine component
blocks wired into the mission loop, with a Clock, a zero force, a zero torque,
and the three `Fcn` blocks that compute the kernel's sun roll reference (body
+Y in inertial). It has 26 named Outports (`t r v q w fuel_kg phase q_des mode
tau F_b T_b thr q_meas valid sun_n q_sun f_hold rad_err a_err q_hat est_valid
bias_hat omega_hat omega_meas gyro_bias`), a Scope on the phase, and the same
`PreLoadFcn` path setup as the demo. The star tracker, the IMU and the attitude
filter are telemetry: the controller uses the true attitude, as the kernel does.

```matlab
cd Matlab/examples
make_loop                       % write the model
make_loop('Run', true)          % write it, run 120 s, plot cone angle and phase
```

The default `StopTime` is 120 s, the same preview window as the demo: the
mission enters track at t = 4.8 s and has spent 99.7 % of its propellant by
120 s, so the default run shows every phase and essentially the whole cost in
~0.3 s. The full two-orbit mission is `make_loop('StopTime', 11600)`: 116 001
samples, ~29 s of wall time, and the same match to the ACS block.

The 120 s run ends where the ACS block ends: phase 2, fuel
0.512192 g, sun-cone angle 0.0003°, |w| 3.4e-7 rad/s. The star tracker and the
attitude filter are logged alongside, and the filter's numbers are the kernel's
(track-phase mean error 0.0145°, max 0.0146°, see EST-001 §5). It is the model to start
from when you want to replace a component (a different controller, a sensor in
the loop, a disturbance on the plant) while keeping the validated kernel as the
reference.

### The binary-codec loop

`examples/make_binary_loop.m` writes `examples/sad_binary_loop.slx`: the same
blocks, the same wiring, the same numbers — with the `codec` popup of every
block set to `binary`.

```matlab
cd Matlab/examples
make_binary_loop                % write the model
```

A feedthrough component has to copy its state twice per step (once to roll the
output pass back, once to commit the update pass). With the shipped **text**
codec that copy is the self-describing blob SimState uses, and the star
tracker's 6 760 characters of RNG state dominate the step: 321 µs per step, of
which 184 µs is formatting and parsing text. With the **binary** codec the
state is copied field by field instead: the same 120 s run takes 0.136 s
instead of 0.385 s (2.8x), and the trajectory is identical to the last bit.

The popup is on every block (`text` by default, `binary` optional), so you can
switch an existing model over without regenerating it. `tests/test_binary_loop.m`
is the gate: it runs the model, compares it with the ACS block (worst 2.4e-15)
and with the text model, and fails if the binary model is not measurably
faster.

If a model of your own reports `S-Function 'sfun_sad_block' does not exist` (or
`Unable to load library 'sad_lib'`), the session cannot see the block yet:

```matlab
run('<repo>/Matlab/sad_setup.m')
```

### The star-sensor validation harness

`examples/sad_loop_stValidation.slx` runs the loop with an extra star-sensor
model next to the library one. Both are fed the same truth attitude and body
rate (`SAD Plant q`, `SAD Plant w`) at the loop's 0.1 s, and their difference is
one `SAD Quaternion Error` block:

```
dq = q_sensor - q_tracker        ZYX = [yaw pitch roll], arcseconds
```

The three components are on the "dq [arcsec]" scope (one line each) and are
logged as `dq_arcsec`. The numbers come from one command:

```matlab
cd Matlab/examples
run_st_validation               % 120 s, prints mean / rms / max per axis
run_st_validation('Plot',true)  % same, plus a figure
```

The harness is a characterisation, not a pass/fail gate: the two models carry
independent bias and noise, and the tracker holds its last measurement while it
reports `valid = 0`. The sensor's `S_b` / `R_b` inputs are unit stand-ins placed
outside its sun and Earth exclusion cones; feed body-frame sun / nadir there to
exercise that branch.

## What the mask guarantees

The dialogs are generated, not typed: `lib/sad_mask_spec.m` holds the field
list, the prompts and the blocks that expose each field; `lib/sad_block_kinds.m`
holds the block set. Every default comes from `sad_config_default()` — the MEX
that reads the C++ preset. `test_library.m` and `test_tierb.m` compare the built
dialogs back against the preset field by field, so a preset change that is not
followed by `make_library` fails the gate instead of shipping stale gains.

A component block shows only the fields its module reads: the sun block has the
four `sun_*` parameters, the star tracker has `st_*` and `seed`, and so on.
Validation is per kind in the same way, so closing a loop around the controller
never fails on a star-tracker dropout you do not use.

The mask Initialization builds a `sad_sl_config` overlay from the dialog and
leaves it in the mask workspace as `cfg`, which is the S-function's parameter.
Fields the dialog does not expose (`abi_version`, `block_kind`, `max_steps`,
`cached_alloc`, `g0`) come from the preset at compile time.

`thr_pos`, `thr_dir` and `thr_tmax` are always shown as 12 rows/elements; `n_thr`
selects how many the kernel uses. The mask checks `n_thr` and refuses a value
outside 1..12 before the block sees it.

## Behaviour when something is wrong

| Situation | What happens |
|---|---|
| a field is out of range (e.g. `mass = -1`, `dt = 0`) | the simulation stops with a message naming the field, e.g. `mass = -1 kg must be > 0` |
| a NaN/inf perturbation reaches the plant | the ACS run continues, the fault is latched, `phase` becomes `-1` (visible in a Scope). A Tier B block has no phase port, so it stops with `SAD_SL_ERR_NUMERIC` instead |
| two blocks in one model | fully independent state; each matches the same block alone, bit for bit |
| stop and resume from a saved state | exact: `ModelOperatingPoint` carries the kernel state; `StopTime` is absolute when resuming |
| Accelerator / Rapid Accelerator | **refused**: code generation rejects a struct block parameter. Use Normal, or Fast Restart to re-run quickly |

Accelerator is not a loss in practice: the kernel simulates the full two-orbit
mission in about 0.3 s of solver time.

## Why the C++ kernel is not in this folder

`Matlab/` must not own code that Python also depends on. `sad::SingleRun` is the
single simulation kernel used by *both* the pybind module (pytest, Monte Carlo,
optimisation) and the S-function. It therefore lives in the library tree at
`Python/SAD_Project/cpp/simulation/`, and `build/sad_build.m` compiles it
directly from there. Moving it here would make the C++ library depend on the
MATLAB folder and break anyone who copies only `Python/SAD_Project`.

## The two build systems, and why

| Consumer | Built by | Toolchain |
|---|---|---|
| Python (`sad_py*.so`) | CMake | the system compiler, links Heyoka optionally |
| Simulink (`*.mex*`) | `build/sad_build.m` | MATLAB's selected compiler, no optional deps |

Mixing them is the failure this plan exists to avoid: a MEX linked against a
library built by a different compiler, runtime or architecture fails at load
time with an unhelpful message. One toolchain per artefact, always.

The Simulink source set links against `libc++` and `libSystem` only. Both
`tests/make_golden.sh` and the MEX print that list (`otool -L`), so a regression
that drags in Heyoka, Boost or a Homebrew path is visible immediately.

`build/sad_build.m` compiles the gateway **on its own, in C mode**, and only
then links it with the C++ sources. Passing a `.c` file to a `mex` invocation
that also contains C++ silently compiles it as C++ (and warns), which would
reintroduce the `extern "C" { #include "simulink.c" }` requirement the contract
exists to remove.

## Verify

One command, from the repository root:

```bash
Matlab/tests/run_everything.sh
```

It runs the native gates (C ABI, kernel, Tier B golden traces, 14-scenario
baseline, pytest), rebuilds the MEX, the library and the three example models,
and then runs every MATLAB gate in `tests/run_all.m` — about 35 s for the model
gates on an M1, and it exits non-zero on the first failure.

Individually:

```bash
Matlab/tests/run_abi_tests.sh     # 783 checks: the C ABI, from a C program
Matlab/tests/run_cpp_tests.sh     #  32 checks: the kernel, determinism, save/restore
Matlab/tests/run_tierb_golden.sh  # regenerate the Tier B reference traces
Matlab/tests/make_golden.sh       # regenerate goldens + print the linkage
```

```matlab
cd Matlab/tests
run_all                 % all ten model gates (~32 s)
smoke_simulink          % 20 s: the raw S-function vs the golden trace, 1e-12
test_library            % the ACS mask, the labels, the numbers
test_tierb              % the component blocks vs their module references
test_loop               % examples/sad_loop.slx == SAD Plant + ACS
test_binary_loop        % the binary codec: same numbers, faster
test_mc                 % the Monte-Carlo model vs the batch law
test_negative           % bad config, NaN input, two instances
test_simstate           % save at 5 s, resume to 10 s, bit-identical
test_sim_modes          % Accelerator refusal, Fast Restart
run_mission             % the whole 11 600 s scenario (minutes)
```

## Supported releases

Verified on **R2026b** (macOS arm64), which is the only release installed where
this was built. The block uses only long-standing APIs (`Simulink.Mask`,
`ssGetSimState`, `PreLoadFcn`); nothing here is R2026b-specific. To add a
release, on a machine that has it:

```bash
mkdir -p /tmp/sad-R2024b && cp -R Python/SAD_Project/cpp /tmp/sad-R2024b/
/Applications/MATLAB_R2024b.app/bin/matlab -batch \
  "cd('Matlab/build'); sad_build; cd ../lib; make_library; cd ../tests; run_all"
```

## Check the contract by hand

```bash
cc -std=c99 -Wall -Wextra -pedantic -Werror -c contract/abi_check.c -o /tmp/abi.o
```

This must stay clean. It is the guard that stops an Eigen or STL dependency from
creeping into the public boundary.
