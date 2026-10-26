# Conventions, units and known limitations

These are the conventions the block exposes. They match the C++ library
(`cpp/core/sad_types.h`) and must not be "fixed" at the Simulink boundary
without bumping the ABI.

---

## 1. Attitude representation

| Item | Convention |
|---|---|
| Quaternion order | **scalar-last**, `q = [qx qy qz qw]` |
| Algebra | Hamilton |
| Direction | `q` is **body-from-inertial** (classical, passive) |
| DCM | `quat_to_dcm(q)` maps an inertial vector to body coordinates: `v_b = C(q) v_i` |
| Normalisation | Normalised after every integration step; norms within `1 ± 1e-12` |
| Error metric | `quat_error_vec(q_des, q_cur)` returns the vector part with the shortest arc (`qw >= 0`) |

**Simulink Aerospace Blockset uses scalar-first** `[qw qx qy qz]`. The mask has
a "quaternion port order" option; when set to scalar-first the S-function
permutes indices 7..10 on input and output. The default is scalar-last, because
that is what the library, the tests and the golden trace use. Do not mix the two
in one model.

Euler angles appear nowhere in the interface. If a user needs them, convert in
Simulink, not inside the block — the attitude path must stay quaternion-only so
that parity with the C++ kernel is exact.

---

## 2. Frames

| Symbol | Frame |
|---|---|
| `r`, `v` | Earth-centred inertial (ECI) |
| `F_ext_b`, `T_ext_b`, `tau_cmd_b`, `w` | Body frame |
| `sun_n` | Unit vector from the spacecraft to the Sun, expressed in ECI |
| Body axes | +X = boresight, +Y = solar-array normal, +Z completes the triad |

The mission requirement is expressed on body +X: keep the angle between body +X
and the sun line within 15°. `sun_ang_deg` is precisely that angle, computed as
`acos( clamp( (C(q)·sun_n)[0], −1, 1 ) )`.

---

## 3. Units

| Quantity | Unit | Never |
|---|---|---|
| Position | m | km |
| Velocity | m/s | km/s |
| Body rate | rad/s | deg/s |
| Torque | N·m | mN·m |
| Force / thrust | N | mN |
| Mass, propellant | kg | g |
| Inertia | kg·m² | g·cm² |
| Time, `dt` | s | ms |
| Angles in the interface | rad | deg — except the two outputs explicitly suffixed `_deg` |

The only degree-valued signals are `sun_ang_deg` and `att_err_deg`, because they are
human-facing diagnostics. Every internal computation and every other port is
radians or SI.

---

## 4. Time and sample rate

- The block is a **discrete fixed-step** map. `t` advances by `dt` per step.
  It is accumulated in double precision, exactly as the C++ kernel does, so
  `t = n · dt` up to rounding (about 1e-12 s after a two-orbit run). Do not
  assume `t` is bit-equal to the Simulink clock; compare with a tolerance of
  one microsecond when validating.
- Default `dt = 0.1 s`. Measured: the reference mission converges with identical
  cone compliance at 0.1 s and costs about 0.19 s of compute for 116k steps.
- The batch kernel uses 0.1 s in detumble/slew and 1.0 s in track. The block
  deliberately uses **one** value everywhere: a mask field that silently changes
  the internal step per phase is impossible for a user to reason about, and the
  dt sweep showed no benefit.
- The block never inherits its sample time (`−1`) from the parent. If a user
  wires it into a continuous subsystem the dialog reports the mismatch instead
  of integrating at an arbitrary rate.

---

## 5. Determinism and randomness

- All noise comes from `seed`, which seeds the star tracker's `std::mt19937`.
- Two runs with the same configuration produce bit-identical outputs.
- The RNG state is part of `sad_sl_save`, so a restored run continues the same
  stream rather than restarting it.

---

## 6. Thruster conventions

- `thr_pos[i]` is the jet's position in the body frame [m]; `thr_dir[i]` is the
  **exhaust** direction (unit), so the force on the spacecraft is
  `−thr_dir[i] · throttle · tmax[i]`.
- Torque about the centre of mass: `tau = pos × (−dir · F)`.
- `thr[i]` is throttle in `[0, 1]`, i.e. `F_i / tmax[i]`, after allocation and
  clamping.
- Default geometry is the validated 12-jet layout (4 per axis, ± authority),
  `tmax = 0.5 N` per jet, `Isp = 220 s`.
- `thruster_mode`:
  - `0` — pseudo-inverse allocation + direction-preserving saturation (default)
  - `1` — bypass the jets, apply `tau_cmd_b` directly (no fuel accounting)
  - `2` — smooth torque-preserving pair allocator (experimental)

---

## 7. Known limitations, stated deliberately

These are properties of the **reference kernel**, not of the wrapper. They are
documented so nobody builds a study on a false assumption.

1. **The closed loop uses the true attitude, not the star-tracker measurement.**
   `SingleRun` computes `startracker_step(...)` every step (and the telemetry is
   available), but the controller consumes `q` and `w` directly. Sensor noise
   and dropouts therefore do **not** affect the trajectory. Removing this
   simplification would change every validated number, so it stays. P5 ships
   the tracker as its own block (`SAD Star Tracker`) for users who want
   measurement noise in *their* loop; the ACS block keeps the simplification.
2. **`sad_actuator_rw` is a simplified first-order model** (`h += τ·dt`, with a
   placeholder wheel-speed expression). It is not part of the validated flight
   loop and is not exposed in ABI 3.
3. **The 40+ `SKEL` modules are not wrapped.** They exist in the library with
   passthrough physics; wrapping them would ship wrong blocks.
4. **No drag, SRP, J2 or third-body** in the ABI-3 plant: the mission is
   attitude-dominated and the validated plant is two-body + gravity gradient.
5. **No estimator.** Attitude determination is out of scope until a module is
   validated against Basilisk.

---

## 8. Logging guidance

- Log at `dt = 0.1` and decimate by 10 for scopes; a full 2-orbit run is 116k
  samples × 34 signals ≈ 32 MB.
- Always log `phase` and `t`: they make a failed run diagnosable in one glance
  (`phase = −1` is a latched fault).
- `sun_ang_deg` is the requirement metric; `att_err_deg` is the controller
  metric. They differ in Track because the reference is the sun-pointing
  quaternion, not the current attitude.
