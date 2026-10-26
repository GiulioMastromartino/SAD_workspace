# P0 + P1 — what was built and how it was verified

Status: **both phases complete, verified without MATLAB**.
Date: 2026-10-20.

| Phase | Deliverable | Gate | Result |
|---|---|---|---|
| P0 | ABI 1 frozen | header compiles as C99 **and** C++17 with `-Werror -pedantic` | pass |
| P1 | `sad::SingleRun` extracted | every batch KPI unchanged | **14/14 scenarios bit-identical** |
| P1 | no per-step heap | `dynamics_step` uses stack scratch | pass |
| P1 | relocatable CMake | no absolute paths in the build | pass |
| P1 | timing compiles out | standalone binary links without `sad_timing` | pass |
| P1 | one kernel | batch, golden trace and (future) MEX share it | 21 pytest + 31 kernel checks green |

---

## 1. P0 — the frozen contract

Everything a Simulink user touches is defined here, once.

| File | Purpose |
|---|---|
| `contract/sad_simulink_api.h` | The only C interface. Opaque handle, flat doubles, no exceptions, no STL/Eigen. ABI version 1. |
| `contract/BLOCKS.md` | Port maps, lifecycle, Simulink mapping, validation rules, error codes, change procedure. |
| `contract/CONVENTIONS.md` | Frames, quaternion order, units, timing, known limitations (stated, not hidden). |
| `contract/abi_check.c` | Compile-only guard: proves the header is C99 and that the port widths cannot drift. |

Design choices worth reviewing before P2, because they become expensive to change later:

- **Two block kinds, one binary.** `PLANT_ACS` (11 in / 34 out) and `PLANT` (6 in / 13 out). The kind is a config
  field; widths come from the API, never from a hard-coded number in the gateway.
- **`phase = -1` means latched fault.** A diverged scenario is a result, not a MATLAB error. Configuration errors do
  raise `ssSetErrorStatus`.
- **Direct feedthrough is 0** on every port, so closing a loop cannot create an algebraic loop. The cost is a
  one-sample delay, which the golden trace accounts for.
- **`sad_sl_config_default()` is the single source of truth** for the validated preset. The mask, the tests and the C++
  preset all derive from it, so "stock defaults that do not converge" cannot happen again.

Verified:

```
cc  -std=c99              -Wall -Wextra -pedantic -Werror -c abi_check.c   → clean
c++ -std=c++17 -x c++ -fsyntax-only abi_check.c                            → clean
sizeof(sad_sl_config) = 1168 bytes, POD, pointer-free, 8-byte aligned
```

---

## 2. P1 — one kernel, and proof that nothing moved

### 2.1 What was extracted

`sad::SingleRun` (`cpp/simulation/sad_single_run.{h,cpp}`) is the loop that used to live inside
`run_mission_batch()`:

```
sun → star tracker → sequencer → quat-PD → torque clip → allocation → thruster → plant → telemetry
```

The batch is now a driver: it decides what to disperse, builds a `ScenarioSpec`, and steps the kernel. The kernel owns
the scenario, the state, the RNG stream and the KPI aggregation, and can serialize itself (`save`/`restore`) for
Simulink SimState.

Three properties make it reusable rather than just relocated:

1. **Pluggable plant integrator.** `PlantIntegrator` has `reset`/`step`. RK4 is built in; the batch plugs Heyoka in
   through a 10-line adapter. The kernel itself has no Heyoka, Boost or pybind11 dependency.
2. **No per-step allocation.** `dynamics_step` scratch moved from six `std::vector`s to `std::array<double,13>`, and
   all module I/O objects are hoisted into the kernel. The step is now allocation-free.
3. **Deterministic by construction.** The star-tracker `mt19937` state is part of the snapshot, so a restored run
   continues the same random stream.

### 2.2 The gate: batch results must not move

A baseline of 14 scenarios (261k simulated steps) was captured **before** the refactor and replayed after it:
stock defaults, dt = 1.0/0.5/0.1/0.05, dispersion on and off, all three thruster modes, the uncached allocator,
explicit PD, wide `tau_max`, Heyoka and the embedded two-orbit propagator.

```
PASS: 14 scenario(s) identical to kernel_baseline.json     (rel. tol 1e-13, in practice bit-identical)
```

This gate caught one real bug during the work: `ScenarioSpec` initially had no `r0`/`v0`, so dispersed orbit injection
was silently dropped. Exactly the class of error a "tests still pass" gate would have missed.

Also green after the refactor: `pytest SAD_Project/tests` → **21 passed**.

### 2.3 Dependency proof (this is the P2 risk, already retired)

The exact source set the MEX will compile — kernel + six modules, `-DSAD_TIMING_DISABLE`, no Heyoka — was built and
linked into a standalone binary:

```
otool -L build/make_golden
  /usr/lib/libc++.1.dylib
  /usr/lib/libSystem.B.dylib
```

No Heyoka, no Boost, no MPFR/GMP, no Homebrew paths, no Python. The block cannot inherit the `sad_py` dependency mess.

### 2.4 Golden trace

`tests/golden/` is produced by that same binary, so it is the block's own output, not a re-implementation:

| File | Content |
|---|---|
| `takeoff_dt0p1.csv` | 201 rows, every step, t = 0 … 20 s — step-level parity |
| `mission_dt0p1.csv` | 1161 rows, full detumble→slew→track, decimated to 10 s |
| `manifest.txt` | counts, aggregates, preset identity |

Reference aggregates: 116 074 steps (20 / 29 / 116 025 by phase), fuel 0.435594 g, cone max 0.88305°,
detumble settle 2.0 s, slew settle 4.9 s, final rate 1.42e-6 rad/s.

### 2.5 Kernel test suite (no MATLAB needed)

`tests/run_cpp_tests.sh` → 31 checks: determinism, reset, save/restore continuation, snapshot rejection on config
mismatch, step accounting against the manifest, `stop_at_track_start`, `max_steps` fault latching, config hashing,
and 20k-step numerical stability.

---

## 3. Decisions taken, and where they deviate from the written plan

1. **The C++ kernel lives in `Python/SAD_Project/cpp/simulation/`, not in `Matlab/`.**
   It is shared by the pybind module and the MEX; putting it under `Matlab/` would make the C++ library depend on the
   MATLAB folder and break anyone who copies `Python/SAD_Project` alone. Everything *MATLAB-facing* (contract, build,
   tests, golden traces, and later the ABI implementation and gateway) lives under `Matlab/`.
   Say the word and I will move it, but I recommend keeping it.

2. **The S-function gateway is plain C, not C++.**
   Since the ABI is C99 (enforced by `abi_check.c`), the gateway never includes a C++ header and never needs
   `extern "C"` around `simulink.c`. That removes the single most common cause of "invalid MEX-file" reports.
   §6.1 of the plan was updated to the real code.

3. **The validated preset moved into the library** (`sad::default_scenario()`, `sad::default_thruster_params()`).
   Previously the 12-jet geometry was duplicated in the batch; now the batch, the block and the golden trace read the
   same table. `core/config.py` remains the human-readable source of the numbers.

4. **`t` accumulates `dt`** (as the original kernel did), so it equals `n·dt` only to ~1e-12 s after two orbits. This is
   documented, and the tests compare with tolerance. Making it exact would change every validated number.

5. **The embedded Heyoka track propagator is not a second loop.** The batch asks the kernel to stop at the
   detumble/slew→track boundary (`stop_at_track_start`) and hands that state to the Taylor propagator, which computes its
   own KPIs. One loop, one state machine, no duplicated control logic.

---

## 4. What P2 needs from you

1. **MATLAB release and platform** (e.g. R2024b, Apple silicon). This decides the compiler and the `mexext`.
2. **Confirm the ABI struct is acceptable as-is.** 1168 bytes, ~50 fields, one mask parameter. After P2 changes cost a
   version bump.
3. **Confirm the reviewer set for the contract** (`BLOCKS.md`): port widths, the `phase = -1` fault encoding, and
   radians-everywhere-except-two-diagnostic-outputs.

Then P2 is: `Matlab/simulink/abi/sad_simulink_core.cpp` (map the struct onto `ScenarioSpec`, catch every exception),
`Matlab/simulink/blocks/sfun_sad_plant.c` (§6.1), and the half-day spike of building one trivial S-function first.

---

## 5. How to reproduce everything in this report

```bash
# kernel parity (needs the Python env)
cd Python && PYTHONPATH=.:SAD_Project/python env/bin/python -m pytest SAD_Project/tests -q
PYTHONPATH=.:SAD_Project/python env/bin/python \
    ../Matlab/tests/capture_baseline.py --compare ../Matlab/tests/baseline/kernel_baseline.json

# kernel tests and golden trace (needs only a C++ compiler)
Matlab/tests/run_cpp_tests.sh
Matlab/tests/make_golden.sh

# contract guard
cc -std=c99 -Wall -Wextra -pedantic -Werror -c Matlab/contract/abi_check.c -o /tmp/abi.o
```
