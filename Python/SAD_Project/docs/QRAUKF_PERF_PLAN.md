# QRAUKF speed-up plan (branch `perf/qraukf-fast`)

Status: **implemented on the branch: the fixed-size measurement update is
2.0-2.4× faster in isolation and 3.8× on the kernel's `qraukf_step`, with the
state identical to 1e-15 and the algorithm/tuning unchanged.**  This branch
exists to make `qraukf_step` faster while keeping the filter's state, tuning
and output numerically the same.

## 1. Why the filter

At the two-head / IMU-v2 / 0.2 s design point the kernel timing registry
(`results_diagnostics/st_v3_revalidation_twohead_imu2.json`) is:

| slot | % of kernel |
| --- | ---: |
| `qraukf_step` | **93.2** |
| `dynamics_step` | 1.4 |
| `startracker_step` | 0.4 |
| everything else | <1 |

The bank runs four QRAUKF members per step (primary + three extras) and the
two-head path uses the 12-state recursion (`kSP = 25` sigma points).  A
behaviour-preserving filter speed-up is therefore the only lever that moves
the kernel without changing the mission.

## 2. Baseline

`diagnostics/bench_qraukf.py` calls the pybind `qraukf_step` directly on a
steady synthetic stream (20 000 rows, 5 Hz, 0.7" frame noise, both heads valid
80 %, primary 90 %).  Best of five:

| variant | µs/step |
| --- | ---: |
| 9-state, adaptation on | 6.43 |
| 9-state, adaptation off | 5.94 |
| 12-state, adaptation on | 9.58 |
| 12-state, adaptation off | 8.87 |

Baseline is `results_diagnostics/qraukf_bench.json`; the state checksum after
the stream is stored there so the optimised build can be compared exactly.

## 3. Where the time goes

`sample` on a loop of the replay, 4 614 samples inside `qraukf_step`:

```
qraukf_step
  + 710  (Eigen measurement-update body)
     + 262  szone_malloc_should_clear / tiny_malloc / free_tiny
     + 448  Eigen math
  ...
```

Grepping the leaf frames gives ~1 000 malloc/free samples out of 4 614:
**~20-25 % of the step is heap churn**, and the allocation is not the sigma
point machinery (`Dim::Mat`, `std::array` are stack/fixed) — it is the
measurement update.  Every fused frame builds, on the heap:

* `zs(nz, kSP)`, `zbar`, `S`, `Pxz`, `S0`, `R0`, `innov`;
* `Reff`, `Seff`, `Si`, `K`, `dx`;
* plus the Eigen temporaries (`dz = zs.col(i)-zbar`, `dz*dz'`,
  `xs[i]-xs[0]`, `Pxz*Si`, `K*Seff*K'`).

and it calls `.inverse()` three times (`S`, `Sdd`/`Scc`, `Seff`/`Si`).

The time update and `build_sigma` already use fixed-size `Dim::Mat`; the LLT
is stack-based.  The measurement update is the only dynamic-size block.

## 4. Numerics (checked, healthy)

On 3 000 two-head joint updates of the synthetic stream:

| quantity | result |
| --- | --- |
| `S` symmetry | `max |S-Sᵀ| / max|S| = 3.3e-16` |
| `cond(S)` | median 7.3, p95 9.9, max 30.7 |
| `min eig(S)` | 1.1e-8 (the R scale) |
| `P` symmetry / conditioning | exact, `cond = 4.95e3`, `min eig = 3.2e-11` |
| solve residual | `1e-15` |

So the `.inverse()` calls are numerically safe; the speed-up is not a
conditioning fix.  A fixed-size `LDLT` (or `LLT`) solve is both cheaper and
equally accurate; it is the right replacement, not a workaround.

## 5. Optimisations, in order of expected gain

All of these keep the algorithm, the sigma-point set, the weights, the
adaptation law and the gates unchanged.

1. **Fixed-size measurement update.**  Template the update on `NZ ∈ {3, 6}`
   and store `zs`, `zbar`, `S`, `Pxz`, `R0`, `K`, `dx` as fixed-size Eigen
   types.  Removes every heap allocation in the update.  Expected 1.4-1.6× on
   the 12-state path (the 20-25 % malloc share plus the `inverse()` savings).
2. **One factorisation per update.**  Replace `S.inverse()` (NIS), `Si` (gain)
   and `Seff.inverse()` with `S.ldlt()` / `Seff.ldlt()` and `.solve()`;
   reuse the factorisation when the Huber weight is 1 (`Seff == S`).
3. **No-alias symmetric updates.**  `Pbar.noalias() += wC[i]*dd*dd.transpose()`
   and `P.noalias() -= K*(Seff*K.transpose())`; keep the explicit
   symmetrisation.  Removes the 12×12 temporaries.
4. **Cache the constants.**  `wM/wC`, `lambda`, `c`, the `1/(2c)` and the
   `sqrt(c)` depend only on `params`; compute them once per parameter change,
   not per step (small, but free).
5. **Optional (separate commit, rounding changes):** replace the O(256)
   R-adaptation window scans with running sums, and skip the second
   `build_sigma` when the measurement did not change the state.  These are
   measurable but not bit-identical; keep them behind a flag or out.

Out of scope for "without changing it": reducing the bank from four members,
changing the sigma-point spread, dropping the adaptation, or fusing the two
heads differently.

## 6. Acceptance

A change is accepted only if:

* `tests/test_qraukf.py`, `tests/test_qraukf_two_heads.py`,
  `tests/test_online_qraukf.py` and `tests/test_st_performance.py` pass;
* the `qraukf_bench.py` state checksum matches the baseline to `<= 1e-12`
  (the `LDLT` solve may differ from `inverse()` in the last bits; document any
  non-zero difference);
* a mission replay (`bank_result_bank4_twohead_v2`, 0.2 s, two heads, IMU-v2)
  produces array-equal `hist_q`, `hist_est_err_deg`, `hist_st_err1_deg` to
  within the same `1e-12` bound;
* the benchmark reports the speed-up, not just the wall time of one run.

## 7. Reproduction

```bash
cd Python
PYTHONPATH=.:SAD_Project/python env/bin/python \
    -m SAD_Project.diagnostics.bench_qraukf --rows 20000 --reps 5
PYTHONPATH=.:SAD_Project/python env/bin/python \
    -m pytest SAD_Project/tests/test_qraukf.py \
               SAD_Project/tests/test_qraukf_two_heads.py -q
```

Baseline: `results_diagnostics/qraukf_bench.json` on branch
`perf/qraukf-fast`, parent `main@1301ef94`.

## 8. Implemented (first commit on the branch)

The measurement update is now a template on the measurement dimension,
`measurement_update<NST, NZ>` with `NZ = 3` (one head) or `NZ = 6` (joint
two-head).  Every matrix in it is fixed-size and stack-based; the three
`.inverse()` calls are one LDLT per covariance with `.solve()`.  The sigma
points, weights, `R0`/adaptation law, Huber weight, gate, state and covariance
formulas are unchanged.

### Microbenchmark

| variant | before µs/step | after µs/step | speed-up |
| --- | ---: | ---: | ---: |
| 9-state, adaptation on | 6.43 | 2.24 | 2.87× |
| 9-state, adaptation off | 5.94 | 1.86 | 3.19× |
| 12-state, adaptation on | 9.58 | 3.98 | 2.41× |
| 12-state, adaptation off | 8.87 | 3.40 | 2.61× |

The Python/pybind call overhead dilutes the ratio; the mission timing, which
calls the C++ step 6.5× per mission step and includes the two-head joint
update, is the number that matters:

| slot | before ms/run | after ms/run | speed-up |
| --- | ---: | ---: | ---: |
| `qraukf_step` | 3566.5 | 874.8 | **4.08×** |
| `batch_ms` | 3827.8 | 1034.8 | **3.70×** |
| `qraukf` share of kernel | 93.2 % | 84.5 % | - |

(v3 replica, two-head, IMU-v2, `ctrl_use_est=True`, six seeds, 0.2 s.)

### Numerical equivalence

* state checksum after 20 000 steps: `|Δq| ≤ 3.7e-15`, `|Δbias| ≤ 1e-14`,
  `|Δst_bias| ≤ 6.3e-15`, `|ΔΣP| ≤ 1e-20`; `measurements_used` and
  `measurements_rejected` bit-identical;
* full mission replay (two-head, v2 and v3, in-sample and out-of-sample):
  `est_track_deg` differs by `≤ 8.8e-13°`, `bias_norm_as` by `≤ 1e-8"`,
  `nis_diff_dof` by `≤ 1.1e-10`; the ST frame statistics are identical
  (they depend on truth, not on the filter);
* `test_qraukf.py`, `test_qraukf_two_heads.py`, `test_st_performance.py`,
  `test_calibration_maneuver.py`, `test_est_kernel.py` and
  `test_cpp_parity.py`: 46 passed.  `test_online_qraukf` has two failures that
  also fail on `main` (pure-numpy tuner, pre-existing).

### Next

The remaining `qraukf_step` time is the sigma-point build (two LLTs per step)
and the 25 outer products.  The next candidate is the `.noalias()` covariance
update and a cached weight/constant block; the bank-size reduction is
algorithmic and out of scope.  Keep the `qraukf_bench_optimized.json`
checksum as the regression baseline for any further change.

## 9. Component timing inside `qraukf_step`

The filter records its internals with the same `SAD_TIME` registry, so the
mission timing table now shows them as children of `qraukf_step` (the
`st_v3_revalidate_timing --mode timing` table picks them up automatically).
`diagnostics/qraukf_breakdown.py` separates the three configurations;
`results_diagnostics/qraukf_components.json` is the data.

### Design point (bank of 4: 1 x 12-state + 3 x 9-state), v3, 6 seeds

`qraukf_step` **874.8 ms/run**, 84.5 % of the 1034.8 ms/run kernel,
6.48 filter calls per mission step.

| component | ms/run | % of step | ns/call | what it is |
| --- | ---: | ---: | ---: | --- |
| `qraukf_predict` | 189.4 | **19.5** | 511 | sigma propagation, tangent mean, `Pbar` |
| `qraukf_meas_solve` | 219.6 | **22.7** | 624 | gate, NIS, LDLT gain, state/cov update |
| `qraukf_sigma_pred` | 152.8 | **15.8** | 413 | `build_sigma` for the time update (LLT) |
| `qraukf_sigma_meas` | 146.1 | **15.1** | 415 | `build_sigma` for the update (LLT) |
| `qraukf_meas_model` | 68.2 | 7.0 | 194 | per-sigma quaternion residuals |
| `qraukf_meas_cov` | 49.0 | 5.1 | 139 | `zbar`, `S`, `Pxz`, `R0` |
| `qraukf_noise` | 38.7 | 4.0 | 105 | process noise + symmetrisation |
| `qraukf_adapt` | 7.7 | 0.8 | 23 | R-adaptation window |
| `qraukf_gauge` | 1.9 | 0.2 | 34 | per-head gauge |
| `qraukf_coast` | 1.0 | 0.1 | 49 | dropout inflation |
| `qraukf_rate_model` | 0 | 0 | — | off for the IMU rate source |
| `qraukf_rate_meas` | 0 | 0 | — | off for the IMU rate source |
| **sum children** | 788.7 | 90.2 | | |
| **unattributed** | 86.1 | 9.8 | | timer reads + init/rate/output |

### Per-filter, one call per step

| component | 12-state primary (ns/call) | 9-state single (ns/call) |
| --- | ---: | ---: |
| `qraukf_predict` | 661 | 480 |
| `qraukf_meas_solve` | 940 | 581 |
| `qraukf_sigma_pred` | 552 | 386 |
| `qraukf_sigma_meas` | 555 | 387 |
| `qraukf_meas_model` | 356 | 163 |
| `qraukf_meas_cov` | 288 | 112 |
| `qraukf_noise` | 150 | 97 |
| `qraukf_adapt` | 23 | 22 |
| **step total** | **222.6 ms/run** | **134.2 ms/run** |

The 12-state primary is 1.78x the 9-state step; after the `D W D^T` change the
propagation block fell from 33.5 % to 22.3 %, and the two `build_sigma` calls
are now 27.6 % combined.

**Instrumentation caveat:** each component costs two clock reads, so the
absolute milliseconds are ~8-10 % above an untimed run and the smallest slots
are over-weighted.  The untimed filter is unchanged (`qraukf_bench_optimized`
2.24 / 3.98 µs/step), and the 46 filter/parity tests pass with the timers
compiled in (they are no-ops when `BatchParams.timing` is false).

## 10. Sigma-point pair sharing and `D W D^T`

Two changes target the two largest blocks; both are algebraic rewrites, not
algorithm changes.

1. **Pair sharing in `build_sigma`.**  The ± sigma-point pairs share the
   exponential: `exp(-r) = conj(exp(r))`, so one `quat_from_rotvec` serves
   both and the `sqrt(c) L_i` column is built once.  This halves the
   exp-map/series calls in the build (25 → 13 for the 12-state) and removes
   one pass over `xs`.  The gain is small: the corrected per-call split is
   341 ns LLT + 147 ns points (12-state), so the ±-pair exp sharing (147 ns
   of points) cannot move the build much — the LLT dominates.
2. **`Pbar = D W D^T` as one fixed-size GEMM.**  The 25 rank-1 outer products
   in the predict are replaced by `D (kN x kSP) * diag(wC) * D^T`.  The predict
   block fell from ~1130 → 661 ns/call (12-state) and ~911 → 480 (9-state),
   a 1.7-1.9× on the largest block.

The same rewrite **regressed** the measurement covariance (`S`, `Pxz`):
`NZ` is only 3 or 6 there, and the fixed-size GEMM cost 139 ms/run against
49 ms/run for the rank-1 loop.  It was reverted in the update and kept only in
the predict, where the matrices are `kN x kN`.

The two changes together: microbenchmark 2.87× / 2.41× (9/12-state, against
the original), mission `qraukf_step` 1050.6 → 874.8 ms/run (-16.7 %), and the
combined fixed-size + pair + GEMM filter is **4.08×** the original kernel
step.  State difference vs the previous commit: `|Δq| ≤ 4.4e-15`,
`|Δbias| ≤ 2.4e-14`; the 46 tests pass.

### What is left

The two `build_sigma` calls (27.6 %) and the propagation (22.3 %) are the
remaining targets:

* **Tangent-space predict.**  Propagate the sigma-point deviations linearly
  (`dθ_i + (w_i - w_0) dt`) and apply one exp for the central attitude, with
  no per-point `log`.  This is the UKF-LA idea (arXiv:2005.00385, 37.3 % of
  the baseline).  It is a first-order approximation; it needs an accuracy
  check against the exact propagation before it can replace it.
* **Second `build_sigma` reuse.**  Reusing the propagated points in the next
  update removes one LLT and one exp pass, but the update then ignores the
  process-noise spread added by the predict; test against redrawing.
* **Spherical-simplex set.**  `n+2` points (14 instead of 25 for the
  12-state) changes the sigma-point set itself and is an algorithm change;
  measure the accuracy cost in the slew/tracker-outage regimes before
  considering it.

## 11. Tangent-space predict: evaluated, kept behind a flag

`QraUkfParams::tangent_predict` (and `BatchParams::qraukf_tangent_predict`)
implements the UKF-LA-style error-state predict: build the sigma deviations,
propagate them linearly,

```
dtheta_i(t+dt) = dtheta_i(t) - (b_i - b_0) dt      (IMU rate source)
```

apply one exp for the central attitude and one for the tangent mean, and form
`Pbar = D W D^T` from the propagated deviations.  There are no per-point logs
and no per-point propagation exp.

**Accuracy** (two-head, v3, `ctrl_use_est=True`, seeds 7000-7002): the mission
metrics are identical to the printed precision — est RMS 0.020391°,
est max 0.522205°, NIS 0.6011, differential bias 1.428″, pointing 4.8424°,
final rate 1.08e-3 rad/s.  The direct 20k-step replay differs by 3.2e-10 rad in
the bias, 1.0e-10 in the per-head bias, and has identical accept/reject counts.

**Speed:** `qraukf_step` 874.8 → 856.3 ms/run (**-2.1 %**), `sigma_pred`
123.3 → 117.7, `predict` 195.2 → 185.6.  The 37.3 % from the UKF-LA paper does
not transfer here because this filter's `exp`/`log` are already small-angle
series (`|dtheta| < 0.05` rad, `|v| < 0.01` for the residual), so the
transcendentals were never the cost; the LLT and the GEMM are.  The LA predict
is therefore **not enabled by default** (the flag is off), kept only as a
verified alternative for a future regime where the deviations are large enough
for the exp-map to matter.

**Not adopted:** the second `build_sigma` reuse would need predict-then-update
ordering and drops the process-noise spread from the update; the spherical
simplex changes the sigma-point set.  Both are accuracy experiments for a
separate branch, not behaviour-preserving speed-ups.
## 12. Deep profile: LLT, `meas_solve`, and the 6.48 calls

**Correction first.**  The `ns/call` column in the earlier reports divided by
calls-per-run instead of total calls, so every per-call number was **6x too
high**.  The `ms/run` and `%` shares were correct; the tables in §9 are now
corrected, and `qraukf_components.json` is regenerated.

### Bare Cholesky (`sad_py.bench_llt`, fixed-size, Release)

| | ns |
| --- | ---: |
| 12x12 LLT | 262 |
| 12x12 + `matrixL()` copy | 230 |
| `0.5(P+Pᵀ)` + 12x12 LLT | 297 |
| 9x9 LLT | 155 |
| 9x9 + `matrixL()` copy | 158 |
| `0.5(P+Pᵀ)` + 9x9 LLT | 170 |

The in-filter `build_llt` is 341 ns (12-state) / 213 (9-state), so the bare
factor is 262/155 and the rest is the symmetrising copy and the timer.  There
is **no 2 µs of assembly overhead**: the 12-state `build_sigma` is ~490 ns
total (LLT 341 + points 147), and the LLT is ~70 % of it.  The earlier "the
LLT is the floor" claim was wrong in one direction: the LLT is the *bulk* of a
small build, not a minority.

### `meas_solve` split (12-state, per call)

| sub-block | ns |
| --- | ---: |
| gate + NIS | 192 |
| Seff factor (LDLT) | 66 |
| gain `K` | 260 |
| covariance + state | 309 |
| remainder (Huber setup/bookkeeping) | 113 |
| **total** | **940** |

- The covariance update is the **standard form** `P − K S Kᵀ`, not Joseph, so
  there is no 2x Joseph penalty.  It is symmetric; one-triangle-and-mirror
  could save ~150 ns, but the update is only 309 ns (8 % of the step).
- The gain and NIS now share one factorisation when the Huber weight is 1
  (`ldlt_eff = ldlt_S` when `w == 1`); the second LDLT is paid only on
  down-weighted frames, and the factor slot is 66 ns.
- A closed-form 3x3 solve would shave ~20-30 ns from the factor; not a
  priority.

### The 6.48 calls

`qraukf_step` is called 6.48x per mission step:

* 1 primary (12-state joint update);
* 3 bank extras (9-state, one call each);
* **2.43 second-head sequential updates on the extras at `dt = 0`**.

`qraukf_zero_predict` measures the dt=0 time update: 2.43 calls/step,
1.07 µs each, **15.4 % of the filter**.  The 9-state extras cannot fuse the
two heads jointly (the single-bias covariance is singular with `q_obs = 0`),
so the second call is structural; but the time update at dt=0 is an identity.
`qraukf_skip_zero_predict` skips it:

| | `qraukf_step` | kernel | metrics |
| --- | ---: | ---: | --- |
| skip off | 989.7 ms/run | 1153.1 ms/run | baseline |
| skip on | **835.2 ms/run** | **998.6 ms/run** | identical to printed precision |

State delta after 4 000 steps with a dt=0 call each: `|dq| 1.7e-6°`,
`|dbias| 6.8e-15`, `|dst| 2.6e-15`.  The flag is **off by default** to keep
the default path bit-identical; enabling it is a one-line change and worth
~15.6 % on `qraukf_step` / 13.4 % on the kernel.

### What is left

* `meas_solve` 22.7 % (gate 192, gain 260, cov 309 ns) — one-triangle
  covariance is the only obvious ~5 % there.
* The two σ builds 30.9 % (LLT ~340 ns each + points ~147) — a rank-1
  Cholesky update or a smaller sigma set would be the next step, both
  accuracy-sensitive.
* The bank's 3 extras are structurally 3x the primary; reducing the bank is
  an algorithm choice.

### 2-member {m0, m3} bank: full 1000-run MC

Publish fractions from the 4-member design point: **m0 95.1 %, m1 0.0 %,
m2 0.0 %, m3 (coast) 4.9 %**.  The bank is a hot standby for bands that the
0.2 s track point almost never enters.  Rebuilding it as
`est_bank_n = 2, bank1 <- m3` (mid/high/coast clamp to the last member) is
**identical to the 4-member bank** on the 4-seed A/B — estimate RMS/max, NIS,
differential bias, pass-1/2 p50/r68/r95, pointing, final rate, failures — and
**1.78x faster per run**.

Full MC, 1000 runs, 4 performance cores, seed 700000, `skip_zero_predict` on
(`diagnostics/mc_bank2.py`):

* **125.8 s wall, 7.95 runs/s** (1000 runs ≈ 2.1 min); 0 failures,
  1000/1000 reached;
* publish 95.1 % m0 / 4.9 % m3.

| metric | mean | std | p50 | p90 | worst |
| --- | ---: | ---: | ---: | ---: | ---: |
| estimate RMS track [°] | 0.0205 | 0.00021 | 0.0205 | 0.0208 | 0.0209 |
| estimate max [°] | 0.522 | 0.0033 | 0.522 | 0.527 | 0.534 |
| NIS mean | 0.634 | 0.117 | 0.541 | 0.809 | 0.823 |
| NEES att mean | 0.689 | 0.074 | 0.671 | 0.816 | 0.829 |
| NIS 95 % coverage | 1.000 | - | 1.000 | 1.000 | 1.000 |
| differential bias RMS [" ] | 1.60 | 0.30 | 1.52 | 2.08 | 2.33 |
| pointing raw RMS [°] | 4.84 | 0.0011 | 4.84 | 4.84 | 4.84 |
| final rate [rad/s] | 1.10e-3 | 2.4e-5 | 1.10e-3 | 1.13e-3 | 1.19e-3 |
| fuel [kg] | 2.65e-3 | 1.3e-4 | 2.64e-3 | 2.79e-3 | 3.51e-3 |

(Estimate RMS std is 0.7 % of the mean; the 1000-seed spread is tight.)

**Caveat:** this is the nominal 0.2 s track profile, where m1/m2 are never
selected.  The test cannot validate the m3-for-mid/high substitution in a
slew-heavy or different-cadence mission; that needs a separate A/B before the
2-member bank is adopted for every profile.  Data:
`results_diagnostics/mc1000_bank2_skip.json`.

### Per-pass p50 / r68 / r95, 1000 runs

Each run needs its own history for the ground-radius percentile, so this was
collected with single-run calls (`record_history` on) and the same
`_pass_metrics` used by `perf_calibrated_control.py`: 1 000 runs, 4 cores,
177.4 s (5.64 runs/s; slower than the 7.95 runs/s batch because of the history
and the Python ground-radius loop), 0 failures.

| pass | metric | mean | std | run-p50 | run-p90 | worst |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | p50 [" ] | 5.45 | 1.12 | 5.61 | 7.44 | 7.89 |
| 1 | r68 [m] | 368 | 98 | 362 | 517 | 607 |
| 1 | r95 [m] | 2 727 | 601 | 2 762 | 3 461 | 4 405 |
| 2 | p50 [" ] | 65.7 | 9.6 | 66.5 | 77.8 | 84.1 |
| 2 | r68 [m] | 2 103 | 79 | 2 099 | 2 210 | 2 297 |
| 2 | r95 [m] | 12 879 | 1 497 | 12 989 | 14 773 | 16 667 |

The 4-seed A/B (5.3/341/2 509 and 62.9/2 069/12 943) sits on these means.
Data: `results_diagnostics/passes1000_bank2_skip.json`.
