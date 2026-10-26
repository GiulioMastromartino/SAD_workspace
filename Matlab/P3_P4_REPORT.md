# P3 + P4 report — the block as a product

P2 delivered a block that works. P3 makes it usable by someone who has not read
this repository, and P4 is the gate that says so in failures, restarts and
modes, not only in the happy path.

Everything below was run on **R2026b / macOS arm64**, the only release installed
on this machine. The baseline is unchanged from P2: 112 ABI checks, 31 kernel
checks, 14/14 kernel scenarios bit-identical, 21 pytest.

---

## 1. What P3 shipped

| File | Role |
|---|---|
| `lib/sad_mask_spec.m` | the mask dialog as data: 43 fields, their section, prompt, unit, tooltip and how each maps into `sad_sl_config` |
| `lib/make_library.m` | builds `lib/sad_lib.slx`: a library with one masked subsystem, `SAD Plant + ACS` |
| `lib/sad_block_ports.m` | reads the port names and widths out of the gateway's `PortSpec` tables — one source for the ABI packing, the wrapper and the tests |
| `lib/sad_lib.slx` | generated; the block a user drags in |
| `sad_setup.m` | puts `Matlab/bin` and `Matlab/lib` on the path, and nothing else |
| `examples/make_demo.m` | now instantiates the library block instead of a bare S-function |
| `examples/sad_demo.slx` | regenerated; `PreLoadFcn` adds both folders |

The S-function, the ABI, the kernel and the build script needed no change for the
mask: the wrapper sits on top of them, and the final gateway source is the P2 one
(the debug prints that found the popup bug were added and removed during P4).

### The mask

The block is a masked subsystem containing the S-function plus four Inport and
twelve Outport blocks. The ports are named there because an S-function cannot
label its own ports; the subsystem passes those names to its boundary.

The dialog is generated from two sources, neither retyped:

- **the field list** comes from `lib/sad_mask_spec.m`;
- **every default value** comes from `sad_config_default()`, the MEX reading the
  C++ preset.

The mask Initialization builds the overlay the contract specifies
(`BLOCKS.md` §6.2):

```matlab
cfg = sad_config_default();     % preset first
cfg.dt = dt;                    % then the fields the dialog exposed
...
cfg.thr_pos = thr_pos(1:n_thr, :);
```

and leaves `cfg` in the mask workspace, which is exactly what the S-function's
`Parameters` field names. Fields the dialog does not expose (`abi_version`,
`block_kind`, `max_steps`, `cached_alloc`, `g0`) stay at the preset, so a user
cannot set them by accident.

`test_library.m` reads the built mask back and compares every field with
`sad_config_default()`. Change the preset without re-running `make_library` and
the gate fails with the field name and both values, instead of silently running
last month's gains.

### Groups are text headers, not tabs

The plan asked for a grouped dialog. In R2026b a parameter cannot be attached to
a tab programmatically:

- `parameter.TabName = 'Orbit'` raises
  `Simulink:Masking:SetTabNameNotSupported` and the value does not even survive
  in memory (read back is empty);
- `tab.addDialogControl('Type','edit',...)` rejects a parameter control
  (`Invalid inputs specified`);
- `mask.addParameter(..., 'TabName', ...)` warns and reads back empty;
- `tab.addDialogControl('Type','parameter', ...)` **segfaults MATLAB**.

So the dialog is flat, divided by non-editable `text` controls (`ORBIT`,
`SPACECRAFT`, …), which is supported and stable. This is a cosmetic deviation
from §8 of the plan; the field set, units and tooltips it asked for are all
present.

### Decisions taken (previously blocked)

| Question | Decision | Why |
|---|---|---|
| Port names (`BLOCKS.md` §6.1) | **frozen as documented** | the wrapper and its tests read them from the gateway's `PortSpec` table, and the ABI packs by index; renaming is now a visible, breaking change |
| Struct field names (§6.2) | **frozen** | same |
| Who the users are | a colleague in the lab who clones the repository and runs MATLAB | drives `sad_setup` + generated `.slx`; a ZIP hand-off is P6 |
| MATLAB releases | **R2026b** verified; R2024b one command away | only R2026b is installed here |

---

## 2. P4 — the gates

`tests/run_all.m` runs six gates and prints a summary; a failure in one does not
hide the others, and the function throws at the end so `matlab -batch` exits
non-zero. `tests/run_everything.sh` runs the native gates, the two builds and
this suite.

```
PASS  P2  S-function vs golden          20 s run, 1 ULP (9.6e-17 relative)
PASS  P3  masked library block          mask == preset, labels, 1.2e-15 parity, edits
PASS  P3  demo model, path, trace       fresh session, no addpath, golden at t = 120 s
PASS  P4  failure modes                 bad config, NaN input, two instances
PASS  P4  SimState round trip           save at 5 s, resume, bit-identical
PASS  P4  simulation modes              Accelerator refused, Fast Restart exact
6 of 6 gates passed in about 27 s
```

### Numbers

| Gate | Result |
|---|---|
| Library block, 20 s | worst deviation from the kernel golden trace **1.2e-15 relative** |
| Mask | **43 parameters in 8 sections**, every field equal to `sad_config_default()` |
| Ports | 4 in / 12 out, names and widths from the gateway tables |
| Dialog edits | `detumble_time_min = 0.5` → phase 1 at 0.6 s (preset: 0); `w0 = [0 0 0]` → \|w\| = 5.8e-11 rad/s at 1 s (preset 6.3e-04). Two fields, two subsystems: the dialog reaches both the sequencer and the plant |
| Demo | 1201 samples, phase 0→2, fuel **0.434322228 g** (golden 0.434322228 g), att err **0.003544°** (golden 0.003544°) |
| Demo path | opening the `.slx` with neither folder on the path adds both, then the run succeeds |
| Bad field | `mass = -1` → `mass = -1 kg must be > 0`; `dt = 0` → `dt = 0 s is outside (0, 10]` |
| NaN input | run completes, fault latched, `phase = -1` from the first step |
| Two instances | each **bit-identical** to the same block alone; different `w0` gives different rates |
| SimState | 51 samples, **bit-identical** to rows 51..101 of an uninterrupted 0..15 s run |
| Fast Restart | two consecutive runs, both bit-identical to Normal |

### What the failures taught us

1. **A popup parameter is not a string in the mask workspace.** With
   `Type='popup'`, `TypeOptions={'off','on'}`, the mask workspace received the
   *index*, so `double(strcmp(x,'on'))` evaluated to 0 and gravity-gradient was
   silently off. The 20 s parity gate caught it at 1e-10; nothing else would
   have. Booleans are now checkboxes (`'on'`/`'off'` in the dialog, 1/0 in the
   workspace) and the test compares them numerically.
2. **`add_line` needs a resolvable S-function parameter.** Wiring the subsystem
   while `Parameters = 'cfg'` and the mask not yet created leaves Simulink
   unable to answer port queries; port 1 connects, port 2 fails with
   `Invalid Simulink object name`. The generator wires with the preset, creates
   the mask, then sets `Parameters = 'cfg'`.
3. **A model callback is one line.** Joining two `if … end` statements with a
   space produced `end if` and a warning at load, which only `test_demo` — the
   gate that removes the folders from the path first — could see.

### SimState: what "resume" means

`SaveFinalState` + `SaveCompleteFinalSimState` stores the block's custom state
in a `ModelOperatingPoint`. Two details a user needs:

- **`StopTime` is absolute when a state is loaded.** The run covers
  `snapshotTime..StopTime`, so resuming a 5 s snapshot at `StopTime = 10`
  simulates 5 s more. A short `StopTime` is refused with an explicit message.
- **Simulink resets `StartTime` to the value stored in the operating point**
  (read-only), which is a warning, not a problem: the resumed run starts at the
  snapshot time.

The kernel's own clock is part of the state (`t` in the save blob), so the
resumed half produces the same `t` output as the uninterrupted run.

---

## 3. Deviations from the plan

| Planned | Shipped | Why |
|---|---|---|
| Tabbed mask | flat dialog with text headers | tabs cannot be driven from the API in R2026b; one call segfaults |
| `matlab.unittest` suite | function-based gates with a runner | same guarantees (assertions, non-zero exit, per-gate isolation) without a second, parallel test framework; converting later is mechanical |
| Accelerator run | Accelerator **refused by test**, Fast Restart verified | code generation rejects a struct block parameter; Fast Restart is the mode that actually re-runs the block quickly |
| Second MATLAB release | documented one-command procedure | R2024b is not installed here; claiming it without running it would be the exact failure mode this project is about |

The Accelerator message, for the record:

```
Invalid parameters for S-function '…/S-Function'. For code generation,
S-function parameters must be one or two dimensional nonsparse numeric or
character arrays unless the S-function uses a TLC file and has an mdlRTW
function.
```

Making it work means a TLC file plus `mdlRTW`, i.e. a second configuration path
next to the mask — a product decision, not a defect. It buys little: the full
mission is 0.3 s of solver time.

---

## 4. What P5 and P6 need

- **P5** (Tier B): the six per-module blocks reuse this machinery — `sad_mask_spec`
  gains a `block_kind` column, `make_library` a second loop, and `sad_block_ports`
  a `kind` argument: the parser already keys on the `SAD_SL_U_` / `SAD_SL_Y_`
  prefix, but today it only reads the ACS tables.
- **P6** (hand-off): a ZIP or Project that contains the generated `sad_lib.slx`
  and `bin/` so the recipient does not need a compiler; a `sad_startup` project
  entry instead of `sad_setup`; and a smoke test written for a machine without
  the repository history.
- **Port names**: still the one breaking change worth deciding before P5. They
  are now visible on the block, so the cost of renaming grows from here.
