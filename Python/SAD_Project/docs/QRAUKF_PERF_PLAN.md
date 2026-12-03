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
| 9-state, adaptation on | 6.43 | 2.80 | 2.30× |
| 9-state, adaptation off | 5.94 | 2.44 | 2.43× |
| 12-state, adaptation on | 9.58 | 4.85 | 1.98× |
| 12-state, adaptation off | 8.87 | 3.89 | 2.28× |

The Python/pybind call overhead dilutes the ratio; the mission timing, which
calls the C++ step 6.5× per mission step and includes the two-head joint
update, is the number that matters:

| slot | before ms/run | after ms/run | speed-up |
| --- | ---: | ---: | ---: |
| `qraukf_step` | 3566.5 | 943.2 | **3.78×** |
| `batch_ms` | 3827.8 | 1109.9 | **3.45×** |
| `qraukf` share of kernel | 93.2 % | 85.0 % | - |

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

`qraukf_step` **1050.6 ms/run**, 86.7 % of the 1211.7 ms/run kernel,
6.48 filter calls per mission step.

| component | ms/run | % of step | ns/call | what it is |
| --- | ---: | ---: | ---: | --- |
| `qraukf_predict` | 351.5 | **33.5** | 5693 | sigma propagation, tangent mean, `Pbar` |
| `qraukf_meas_solve` | 192.1 | **18.3** | 3276 | gate, NIS, LDLT gain, state/cov update |
| `qraukf_sigma_pred` | 132.3 | **12.6** | 2142 | `build_sigma` for the time update (LLT) |
| `qraukf_sigma_meas` | 126.6 | **12.0** | 2159 | `build_sigma` for the update (LLT) |
| `qraukf_meas_model` | 67.2 | 6.4 | 1146 | per-sigma quaternion residuals |
| `qraukf_meas_cov` | 48.5 | 4.6 | 827 | `zbar`, `S`, `Pxz`, `R0` |
| `qraukf_noise` | 35.5 | 3.4 | 574 | process noise + symmetrisation |
| `qraukf_adapt` | 7.0 | 0.7 | 124 | R-adaptation window |
| `qraukf_gauge` | 1.8 | 0.2 | 190 | per-head gauge |
| `qraukf_coast` | 1.0 | 0.1 | 299 | dropout inflation |
| `qraukf_rate_model` | 0 | 0 | — | off for the IMU rate source |
| `qraukf_rate_meas` | 0 | 0 | — | off for the IMU rate source |
| **sum children** | 963.4 | 91.7 | | |
| **unattributed** | 87.2 | 8.3 | | timer reads + init/rate/output |

### Per-filter, one call per step

| component | 12-state primary (ns/call) | 9-state single (ns/call) |
| --- | ---: | ---: |
| `qraukf_predict` | 6778 | 5465 |
| `qraukf_meas_solve` | 5509 | 3226 |
| `qraukf_sigma_pred` | 3140 | 1938 |
| `qraukf_sigma_meas` | 3157 | 1955 |
| `qraukf_meas_model` | 2114 | 953 |
| `qraukf_meas_cov` | 1700 | 660 |
| `qraukf_noise` | 871 | 519 |
| `qraukf_adapt` | 122 | 126 |
| **step total** | **244.0 ms/run** | **149.0 ms/run** |

The 12-state primary is 1.64x the 9-state step; the two `build_sigma` calls
(2 x ~3.1 µs) are 25 % of the prime step, and the propagation + tangent mean
is the single largest block (27 %).  That is the natural next target: the
25 sigma-point quaternion/outer-product loops.

**Instrumentation caveat:** each component costs two clock reads, so the
absolute milliseconds are ~8-10 % above an untimed run and the smallest slots
are over-weighted.  The untimed filter is unchanged (`qraukf_bench_optimized`
still 2.76 / 4.56 µs/step), and the 46 filter/parity tests pass with the
timers compiled in (they are no-ops when `BatchParams.timing` is false).