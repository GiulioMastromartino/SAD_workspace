# Evaluation: leveraging Heyoka ensemble mode in the SAD mission batch

## What ensemble mode is

Heyoka's `ensemble_propagate_*` (scalar) and `ensemble_propagate_*_batch` (SIMD)
integrate a *family* of trajectories that share the same ODE structure but
may differ in initial conditions and parameters, in a single pass. The `gen`
callback produces the per-member `taylor_adaptive` from a template. The batch
variant uses SIMD (AVX/AVX-512) across members.

## Current usage

`cpp/mission_batch/sad_mission_batch.cpp` runs `N` runs in a serial loop,
each one a full `SingleRun` (dynamics + 12-thruster allocation + quaternion
PD + mission sequencer + sensors + estimator). The Heyoka backend replaces only
the 13-state plant integration (`propagate_for(dt)`) inside that loop, via a
cached `taylor_adaptive` (one JIT per (tol, compact) pair). It gives ~2-4x
speedup on the plant step, but the mission loop, allocation and control are
still scalar per run.

## Feasibility of ensemble mode here

Low. Three blockers:

1. **Heterogeneous per-run state machines.** Each run has its own mission
   sequencer phase, controller gains schedule, thruster allocator state and
   sensor RNG. Ensemble propagation assumes a uniform step structure across
   members; mixing phases would force padding / masking, which heyoka does not
   provide at the mission level.

2. **Per-run parameters.** Dispersions change mass, inertia, thrust
   misalignment, tip-off, orbit injection and star-tracker sigma per run.
   Heyoka ensemble members can carry different `par[]` values via the `gen`
   callback, but the integrator is then re-specialised per member, which
   largely defeats the SIMD win.

3. **Estimator/sensor coupling.** The star tracker and IMU are sampled at
   the plant rate and feed the UKF/QRAUKF, which is scalar. Batching would
   require a vectorised filter, i.e. a rewrite of `sad_att_ukf` /
   `sad_qraukf`.

## Expected benefit

Even in the best case (pure open-loop plant, identical parameters, no
control) the gain is the SIMD width (4-8x on the integration kernel only).
In this codebase the integration kernel is already a small fraction of the
mission-batch runtime (allocation + mission sequencer dominate, per
`results_diagnostics` profiling), so the end-to-end gain would be modest
(estimated < 2x) while the engineering cost is large.

## Recommendation

**Do not pursue ensemble mode for the mission batch.** Keep the current
single-trajectory Heyoka backend (cached `taylor_adaptive`, adaptive tol) for
the plant step, which is already wired (`BatchParams.use_heyoka`) and
validated by `tests/test_heyoka_backend.py`. Revisit ensemble mode only if
a pure open-loop plant benchmark (no control, no sensors) becomes the
bottleneck, in which case a standalone `heyoka` benchmark using
`ensemble_propagate_for_batch` would quantify the ceiling before committing
to a rewrite.

## Alternative, cheaper wins

- Raise `workers` in the optimizer (already supported, ~linear up to core count).
- Cache the `taylor_adaptive` per `(tol, compact)` (already done).
- Use `heyoka` compact mode / `fast_math` (already enabled in `sad_dynamics_heyoka.cpp`).
- Reduce `N` per candidate during search and validate with larger N at the end (already the practice).