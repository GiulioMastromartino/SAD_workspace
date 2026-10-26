# P2 report — the C ABI and the S-function gateway

Date: 2026-10-20. MATLAB R2026b (`26.2.0.3386108`), macOS 27.2, Apple silicon,
Xcode Clang 21.0.0. All numbers below were measured on this machine with the
commands quoted in §6.

P2 turns the frozen contract (P0) and the extracted kernel (P1) into a block that
Simulink can run. It does that without touching the numerics: the block is the
kernel plus a translation layer, and the tests prove the translation is faithful.

---

## 1. What was built

| File | Role | Lines |
|---|---|---:|
| `simulink/abi/sad_simulink_core.cpp` | the C ABI: `sad_sl_config` → `ScenarioSpec`, validation, lifecycle, save/restore, exception translation | 772 |
| `simulink/blocks/sfun_sad_plant.c` | the S-function gateway: ports, mask struct reading, `mdlStart/Outputs/Update/Terminate`, SimState | 562 |
| `simulink/abi/sad_config_default.cpp` | MEX helper: the validated preset as a MATLAB struct | 132 |
| `build/sad_build.m` | two-language build: gateway in C, library in C++, one link | 217 |
| `tests/test_abi.c` (+ `run_abi_tests.sh`) | 112 checks against the ABI, from a C program, no MATLAB | 526 |
| `tests/smoke_simulink.m` | the P2 gate: block vs kernel golden trace, in Simulink | 147 |
| `tests/run_mission.m` | the full 11 600 s mission through the block | 77 |
| `tests/sad_run_block.m` | throwaway-model builder shared by the two MATLAB tests | 86 |

Two small kernel changes were needed, both additive and both proven not to move a
single baseline number:

- `ExternalInput` (force, torque, `q_cmd` override) in `SingleRun`, applied at the
  end of the actuators stage and overridden into `mo_.q_desired` before the
  controller. Zero/disabled by default, and the addition is skipped entirely when
  the vector is zero, so the arithmetic of an unconnected block is unchanged.
- The external input is part of the saved state and is cleared by `init()`, so a
  reset cannot inherit a disturbance from the previous run.

---

## 2. The gate

P2's stated gate was "block runs 1 step; deps clean". The block runs the whole
mission, so the gate is met with room to spare:

```
$ Matlab/tests/run_mission.m                      (R2026b, 116 000 steps)
  stop time  : 11600 s (116000 steps of 0.1 s)
  wall time  : 2.0 s first run (model compilation), 0.3 s on a warm model
  samples    : 116001, compared 1161 decimated rows
  worst diff : r_y, 1.76e-07 absolute = 2.5e-14 relative
  worst rel  : sun_ang_deg, 7.7e-12 relative
  final      : t = 11600.000000 s, fuel = 0.435594 g, phase = 2
  golden     : fuel = 0.435594 g, track max = 0.883052 deg, settle = 2.00/4.90 s
PASS
```

The mission reaches Track (`phase = 2`), burns the same 0.435594 g of propellant
as the kernel, and the attitude converges as validated. A full 3.2-hour scenario
costs 0.3 s of solver time (2.6 µs per step) and about 2 s on the first run, when
Simulink compiles the model — the block is not a bottleneck for anything a
single-simulation user will do.

```
$ Matlab/tests/smoke_simulink.m                   (20 s, every step)
  worst diff : r_y, 1.46e-11 absolute = 9.6e-17 relative
  bit-exact  : 1 of 201 samples identical in every column
PASS
```

Two *different binaries* (MATLAB's driver builds the MEX, `make_golden.sh` builds
the reference) differ by one ULP per step and then diverge as the nonlinear system
amplifies it: 1e-16 at 20 s, 8e-12 after 11 600 s. That is the honest shape of
"same code", and it is why the gate is `1e-12` relative for a short run and
`1e-9` for the full mission. Demanding bit-identity across two compilations would
be a test of the linker, not of the block.

```
$ otool -L Matlab/bin/sfun_sad_plant.mexmaca64
  /System/Library/Frameworks/Cocoa.framework/Versions/A/Cocoa
  @rpath/libmx.dylib            (weak)
  @rpath/libmex.dylib           (weak)
  @rpath/libmat.dylib           (weak)
  @rpath/libMatlabDataArray.dylib (weak)
  /usr/lib/libc++.1.dylib
  /usr/lib/libSystem.B.dylib
```

No Heyoka, no Boost, no MPFR/GMP, no Homebrew path, no Python. `Cocoa` is added by
MATLAB's own MEX driver on macOS; it is a system framework, not a dependency of
ours. The MEX is 249 kB.

```
$ Matlab/tests/run_abi_tests.sh
  112 checks, 0 failure(s)
```

These 112 checks are the part that does not need MATLAB: they compile a C99 test
program, link it against the C++ library, and exercise the contract directly —
validation messages, error codes, `step` before `init`, `reset`, two independent
handles, save/restore across handles, restore refused under a different
configuration, the external-torque path, the `q_cmd` override, and the Tier B
plant. They run in under a second and catch contract breaks before MATLAB is even
started.

---

## 3. How it is put together

```
sad_sl_config (POD, 1168 B)
      │  read_config(): 1x1 MATLAB struct → C struct, field by field
      ▼
sfun_sad_plant.c            the gateway: 4 in / 12 out ports (ACS), mdlStart/Update/Outputs
      │  11 doubles in, 34 doubles out, C linkage
      ▼
sad_simulink_core.cpp       mapping + validation + lifecycle + try/catch(...)
      │  ScenarioSpec, ExternalInput
      ▼
sad::SingleRun              the same kernel the batch and pytest run
```

Three decisions carry most of the weight:

**The gateway is C, and is compiled as C.** `sad_build.m` compiles
`sfun_sad_plant.c` with `sad_build`'s C compiler in a separate `mex -c` call and
only then links it with the C++ sources. Passing a `.c` file to a `mex` call that
also contains `.cpp` files makes clang compile it as C++ (with a deprecation
warning) and quietly reintroduces the `extern "C" { #include "simulink.c" }`
requirement the P0 decision exists to remove. The two-step build both enforces the
language and keeps the C compiler's diagnostics.

**The mask parameter is a struct that overlays the preset, not a replacement.**
`read_config()` starts from `sad_sl_config_default()` and applies only the fields
the user supplied, so `struct('tau_max', 0.05)` is a complete, valid
configuration. An empty `Parameters` field means "the validated preset", which is
how the block is usable before the P3 mask exists. A wrong type produces a message
naming the field, because that message is what appears in the diagnostic viewer.

**Ports are a partition of the flat vector, not an extension of the ABI.** The
contract keeps 11 in / 34 out as flat index ranges; the block exposes them as
named-width ports (`F_ext_b` 3, `T_ext_b` 3, `q_cmd` 4, `q_cmd_en` 1; twelve
output ports). Same numbers, usable wiring. `BLOCKS.md` §6.1 is the table, and the
`PortSpec` array in the gateway is the only place they are defined.

---

## 4. Differences from the plan, and why

| Plan | Built | Why |
|---|---|---|
| `enable` input (7 inputs) | `q_cmd` + `q_cmd_en` (11 inputs) | Already changed at P0. Pausing a plant is a solver concern; choosing the reference instead of the mission sequencer is a capability a user cannot otherwise get. |
| One flat 11-in / 34-out block | Same vector, split into ports | An S-function cannot label ports, so P3's wrapper subsystem will. Nothing in the ABI changes. |
| Config as a mask struct | Config as an *overlay* struct + `sad_config_default()` | Mask defaults must come from the validated preset, not from retyped numbers. Missing field = preset value. |
| `mex` builds the block | Two-step: `mex -c` (C), then `mex` (C++ link) | See §3. |
| — | `-output` in the build | `mex` names the file after the first source on the command line, which is a library file; the block would have been built as `sad_single_run.mexmaca64`. |

Deferred on purpose: the Tier B blocks (P5) are represented only by `block_kind = 2`
in the ABI and by a unit test that drives it with a known torque; the `PLANT` block
has no mask yet, by design.

---

## 5. Bugs the tests caught

Four of them, each found by a test that was written to check something else. This
is the part of P2 worth remembering.

1. **Silent zero output.** `mdlStart` and `mdlUpdate` are *optional* level-2
   methods: the Simulink trailer registers them only if `MDL_START` / `MDL_UPDATE`
   are defined before `#include "simulink.c"`. Without them the block compiles,
   links, loads, runs to completion, and returns zeros forever — no warning, no
   error. `MDL_SIM_STATE` is the same for save/restore. Now defined, with a comment
   explaining why the two lines matter.

2. **Segfault in `mdlUpdate`.** `ssSetInputPortOptimOpts(..., SS_REUSABLE_AND_LOCAL)`
   promises the block may reuse the input buffer after `mdlOutputs`; the pointer
   handed to `mdlUpdate` in fast-update mode is then invalid. Removed: the block
   reads its inputs at update time, which is the normal way to write a discrete
   block.

3. **`reset()` did not reproduce a fresh run.** `quatpd_init()` set the gains and
   the mode but left `QuatPDState::integral` untouched, so re-initialising a handle
   inherited the integral term of whatever ran before. A fresh process never
   noticed, which is why P1's baseline could not see it; the ABI test that compares
   a reset handle against a fresh one caught it in one step. Fixed in
   `quatpd_init`, which is where the invariant belongs: every `*_init()` fully
   defines its state.

4. **The MEX had the wrong name.** With the library sources first on the command
   line, `mex` produced `sad_single_run.mex<ext>`; Simulink would then report
   "S-function 'sfun_sad_plant' does not exist". Fixed with an explicit `-output`.

(Plus the C/C++ compilation of the gateway, §3, which was a correctness-of-design
issue rather than a bug: the MEX worked, but by compiling the "plain C" gateway as
C++.)

---

## 6. Reproduction

```bash
# no MATLAB needed
Matlab/tests/run_abi_tests.sh                    # 112 checks
Matlab/tests/run_cpp_tests.sh                    #  31 checks
Matlab/tests/make_golden.sh                      # goldens + linkage

cd Python
PYTHONPATH=.:SAD_Project/python env/bin/python \
    ../Matlab/tests/capture_baseline.py --compare ../Matlab/tests/baseline/kernel_baseline.json
env/bin/python -m pytest SAD_Project/tests -q
```

```matlab
cd Matlab/build
sad_build                       % -> Matlab/bin/sfun_sad_plant.mexmaca64, sad_config_default.mexmaca64
cd ../tests
smoke_simulink                  % seconds
run_mission                     % minutes, full scenario
```

Baseline after the two kernel changes: 14/14 scenarios bit-identical, 21 pytest,
31 kernel checks, 112 ABI checks, 0 failures.

---

## 7. What P3 needs, and what is still unproven

**P3 (next)** is presentation, not plumbing: a masked library block whose dialog
is generated from `sad_config_default()` (so no number is retyped), wrapped in a
subsystem so the twelve output ports are named, and a `sad_demo.slx` that runs
with no wiring. The S-function, the ABI and the build do not change. Two things
must be decided before the mask ships, because renaming afterwards is a breaking
change:

1. the port names in `BLOCKS.md` §6.1;
2. who the users are — a colleague in this lab, or an external partner who
   receives a ZIP and has no C++ toolchain.

**Unproven, and honest about it:**

- *SimState / Fast Restart.* `mdlGetSimState` / `mdlSetSimState` are implemented
  (and `sad_sl_save` / `restore` are covered by the ABI tests, including the
  refusal to restore under a different configuration), but the end-to-end
  Simulink round trip has not been exercised yet. It is on the P4 list, and the
  block will fail loudly rather than silently if it is wrong.
- *Other releases.* Only R2026b has been built and run. `MDL_START`-style
  registration has been stable for many releases, but "stable" is not "tested";
  R2024b is one `sad_build` + `smoke_simulink` away.
- *Accelerator / Rapid Accelerator, codegen, Windows.* Untouched (P4/P7).
- `t` accumulates `dt` instead of being `n·dt`: after 11 600 s the drift is
  1.4e-14 s. Harmless, documented, and a deliberate parity choice.

---

## 8. One-paragraph summary

P2 delivered the translation layer between the frozen C ABI and the kernel, and
proved it twice: a C test program exercises the contract without MATLAB (112
checks), and Simulink runs the full validated mission in a third of a second and lands
within 8e-12 relative of the offline kernel, with a dependency list that contains
nothing but `libc++`, `libSystem` and MATLAB itself. The four defects it found —
two of them silent — are the reason the block can be handed to someone who is not
the author.
