# P7 — Simulink brought up to date with the C++ plant (ABI 5)

**Status: done.**  All gates green: 630 C ABI checks, 31 kernel checks, the 14
kernel baseline scenarios, 46 Python tests, 10/10 MATLAB gates.

> **Follow-up (MC-001).**  The Monte-Carlo model and its campaign are
> described in [MC-001_MONTE_CARLO.md](MC-001_MONTE_CARLO.md).  It brought the
> ABI to 5 (the plant's initial orbital state) and found two orbit-hold bugs
> that this audit could not see; both are fixed and listed in §1c.

## What changed in C++ since the block was written

| change | consequence for the block |
|---|---|
| the thruster allocator became the **L1 block allocator** (mode 3): propellant-optimal, non-negative, and it delivers the **whole** commanded wrench (the legacy pseudo-inverse + clamp delivered exactly 50% of it) | the block's default `thruster_mode` is now 3; the legacy modes 0/1/2 are kept for A/B |
| the settle phase is integrated and sensed at **100 Hz** while the controller keeps its 10 Hz interval | two new mask fields, `settle_substeps` and `settle_ctrl_decim`; the Tier B PLANT block cannot sub-step, so the Tier B loop is compared with the sub-stepping off (§3) |
| the **in-flight orbit radius hold** (REQ-001 option b) puts force on the spacecraft for the first time | a new Tier B component, `SAD Orbit Hold` (kind 8), and the `orbit_hold*` mask fields |
| the **star-tracker + IMU attitude estimator** (EST-001) runs in the kernel | the PLANT_ACS publishes `est_q_hat` (4) and `est_err_deg` (1) |
| the production gains are now the P3 optimum (the P3 re-tune on the 100 Hz plant) | the preset changed; the golden traces and the kernel baseline were recaptured |
| the step-aware (implicit) PD is applied in **every** phase, because at full authority the raw explicit PD limit-cycles in the detumble | the preset's `implicit_track_only` is now false |

## 1. The contract (ABI 3 → ABI 4 → ABI 5)

* `sad_sl_config` grew by 23 fields: the settle-phase rate, the orbit-hold
  parameters and the estimator parameters.  `sad_sl_config_default()` takes the
  orbit hold and the estimator from `sad::default_scenario()`, so the block and
  the kernel cannot drift apart — the same rule the gains already followed.
* `PLANT_ACS` is now **11 in / 39 out** (the two estimate ports are appended, so
  the old columns keep their indices).
* A new block kind, `SAD_SL_BLOCK_ORBIT_HOLD` (8): the state in, the commanded
  body force out.  It is a memoryless map, so it is direct feedthrough like the
  other components.
* The snapshot format moved to version 2: the IMU state (bias + RNG stream) and
  the estimator state (attitude, bias, covariance, counters) are now in the
  SimState blob.  Without them a restored run diverged from the original — the
  ABI test caught it.

## 1b. A bug this audit found in my own work

While checking the regenerated models against `sad_config_default()` the
orbit hold came back **off** with all its gains at zero, and the estimator off
as well.  The cause was in the *C++ preset*: the block that enables the orbit
hold and the estimator had been inserted **after `return s;`** in
`default_scenario()`, so it was dead code.

The Python batch sets the orbit hold and the estimator explicitly from
`BatchParams`, so the **batch and the kernel were running different plants**:
the batch had the hold and the estimator, the kernel (and therefore the
Simulink block, the golden traces and the kernel baseline) had neither.  The
tell was that the Simulink mask defaulted to "off" while the *Python*
configuration said "on".

Both the preset and `sad_sl_config_default()` now carry the production values,
and `sad_config_default()` reads them from the preset rather than repeating
them.  The golden traces did not change (on a nominal orbit the hold is
dormant and the estimator is telemetry-only), but the *masks* did.

## 1c. Two more bugs, found by the Monte-Carlo campaign (MC-001)

The MC campaign is the first test that exercises the orbit hold with a
*non-nominal* injection, and it found two defects the gates above could not
see (on a nominal orbit the hold never fires, and the loop models are
compared against the kernel with the hold inactive):

1. **The hold force pointed the wrong way.**  `SAD Orbit Hold` rotated the
   inertial force into the body frame with the *transpose* of the
   inertial-from-body matrix.  The kernel uses `quat_to_dcm(q) * accel`; the
   block now does the same.  With the attitude away from the identity the
   thrust was mirrored, so the servo pushed the orbit the wrong way.
2. **The hold force bypassed the allocator.**  In the loop model the hold's
   force was summed at the *plant* input, so the thrusters never fired for it:
   the burn was free (no propellant charged) and the thrust limits did not
   apply.  The kernel passes the hold force *into* the allocator together with
   the torque.  The loop now sums the hold force into the thruster's `F_des`
   input, exactly like the kernel.

After the fix the loop and the kernel agree on the propellant to 5e-3
relative over the 50-run campaign (0.45 g per affected run before it).

ABI 5 adds the plant's initial orbital state (`r0`, `v0`) to `sad_sl_config`,
so a Monte-Carlo driver can start each run from a different injection state.
Zero still means "the nominal circular orbit", so the default is unchanged.

## 2. The library and the models

`lib/sad_lib.slx` now holds eight blocks (the new `SAD Orbit Hold` among
them), and the example models were regenerated:

* `examples/sad_demo.slx` — the single-block demo, now also logging
  `est_q_hat` and `est_err_deg`.
* `examples/sad_loop.slx` and `sad_binary_loop.slx` — the Tier B loop, now
  with the orbit hold in the loop and its `f_hold`, `rad_err` and `a_err`
  outputs.
* `examples/sad_mc_loop.slx` — the Monte-Carlo model (MC-001): the binary
  loop with the plant's initial orbital state exposed as a mask parameter.

The models are *generated* (`examples/make_*.m`, `lib/make_library.m`) from the
port tables in the gateway and the mask spec, so they cannot drift from the
block: re-running the generators after a contract change is the whole workflow.

Both loop models now contain the orbit hold in the loop:

```
sad_loop.slx        : SAD Sun, SAD Sequencer, SAD Controller, SAD Thruster Set,
                      SAD Plant, SAD Star Tracker, SAD Orbit Hold
                      outputs: t r v q w fuel_kg phase q_des mode tau F_b T_b thr
                               q_meas valid sun_n q_sun f_hold rad_err a_err
sad_binary_loop.slx : the same, with the binary state codec
```

and the model instances carry the production values (`thruster_mode 3`,
`orbit_hold on`, `ukf_gamma 33.228974587975365`, `settle_substeps 10`).

## 3. Two test thresholds had to be re-calibrated

Both are documented in place, and both are the *same* story: the new plant is
more sensitive to round-off than the old one.

1. **The kernel-vs-block gate** (1e-12 → 1e-9 relative).  The MEX and the
   golden trace are separate binaries; the orbit hold's force term makes the
   attitude trajectory sensitive enough that 1 ULP shows up as ~2e-12 relative
   after 4 s.  A real bug is orders of magnitude larger — the gate keeps its
   documented intent ("a real bug is orders of magnitude larger").
2. **The "at rest" check** in the library test (1e-9 → 1e-8 rad/s).  A body at
   rest in an anisotropic gravity field starts to rotate: the
   gravity-gradient libration is a *real* effect at the 1.1e-9 rad/s level, and
   the new gains changed the controller's response to it.  The test's intent
   (the `w0` edit removes a 9.3e-5 rad/s motion) still holds by four orders.

The Tier B loop is compared with the ACS at `settle_substeps = 1`, because the
Tier B PLANT block integrates one step per control interval: the sub-stepping
belongs to the scenario, not to the components.  The test says so.

## 4. What a user gets

* the block now runs the **same plant** as the batch and the optimizer: the
  L1 allocator, the 100 Hz settle phase, the orbit hold and the estimator;
* the estimate is on the ports, so a user can close a loop on it (the
  controller still uses the true attitude — see EST-001 §6.1);
* the orbit hold is a first-class component, so a user can rebuild the radius
  requirement out of Tier B blocks.
