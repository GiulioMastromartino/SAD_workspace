# F — fp32 matrix validation, true-fp32 NumPy, teacher-forced first error

Branch `feasibility/filter-fp32`, base `4b6be3ec` (2026-12-01 12:50:39).
One backend per process; `Python/env/bin/python3.11`; fp64 `q_rel` angles,
post-init; lane guard asserted on every comparison. Reference for fp32 is
MLX V5 fp64 CPU.

**Status: DONE (Steps 1–3 + P1/P2/P3). No fixes applied.** The fp32 matrix
is clean (fresh rerun bitwise identical, coast correct in fp32). True-fp32
NumPy fails like MLX (**18.39° vs 18.76° at 20000**), so the failure is a
genuine fp32 problem in V5, not an MLX-only difference. The first teacher-
forced quantity above 10 eps is **S3 (absolute residual z)** in both ports,
at 5.04e-4 of σ_R; the sigma-spread differences `z_i − z_0` stay at
0.2–0.7 eps, so the S0/Pxz/K path is at the floor and the error is
common-mode.

## Step 1 — contamination check: negative

### 1a. Provenance and fresh rerun

* `v5_fp32_matrix.json` written **2026-12-01 12:47:45**; its data rows:
  MLX fp32 CPU 12:42:10, GPU 12:45:52, NumPy hybrid 12:47:33.
* Commit `4b6be3ec` is **12:50:39**. The coast fix was already in the working
  tree: the MLX V5 fp64 reference `gate_mx64_20000.npz` (12:38:37) passes
  Gate P at 1.54e-12°, which requires the fix. The only edit after the fp32
  rows (`v5_mlx.py` mtime 12:49:13) added the default-off `buggy_coast`
  branch.
* Fresh process on `4b6be3ec`, N=8:
  * 0–300: **9.401885168e-5° max / 2.493755330e-5 RMS**
  * 0–3000: **2.498501152e-3 / 6.931868642e-4**
  * q histories bitwise identical to the committed matrix (max abs diff 0.0).
* Pre-fix fp64 N=8, 0–300: **1.2256e-4** (`V5_BUGGY_COAST=1`), not 9.40e-5.
  The N=2 pre-fix value was 8.25e-5 — the "identical to three digits" was a
  scale coincidence. The fp32 history is genuinely fp32: every q is exactly
  fp32-representable (round-trips through float32), the fp64 history is not,
  and q32−q64 reaches 6.03e-7 per component at step 150.
* 0–300 did not change → the 1c full redraw is not triggered. The NumPy row
  is nevertheless replaced by the true-fp32 row (Step 2).

### 1b. Every coast-inflation copy

| # | file:line | port | order | transform |
|---|---|---|---|---|
| 1 | `mlx_hybrid/phase2_qraukf.py:120,195-197` | V0 NumPy | before predict | two 3×3 blocks ×1.05 |
| 2 | `mlx_hybrid/phase2_mlx.py:227-260,411-415` | V0 MLX | before predict | `infl_block` matrix, dtype-correct |
| 3 | `mlx_hybrid/filter_fp32/v5_mlx.py:34-58,226-245` | V5 MLX | before predict | `infl_block`, fp64/fp32 by dtype; default-off `buggy_coast` keeps the old outer product |
| 4 | `mlx_hybrid/filter_fp32/v5_deviation_ukf.py:37-38,211-233` | V5 NumPy | before predict | two 3×3 blocks; `coast_after` flag for P3 |
| 5 | `mlx_hybrid/filter_fp32/phase_c_variants.py:56-57,252-254` and `:272-273,395-397` | Phase C variants (2 classes) | before predict | two 3×3 blocks |
| 6 | `mlx_hybrid/filter_fp32/v5_stage_swap.py:213-215,404-418` | diagnostic staged runner | both | both formulas |
| 7 | `Python/SAD_Project/cpp/estimation/sad_qraukf.cpp:789-818` | C++ | **after predict** | two 3×3 blocks |

The Simulink QRAUKF port exists but is not in the Python comparison path.

In the fp32 run, first coast steps: lane 1 s147, lane 0 s148, lane 5 s149,
lane 6 s161, lane 2 s163, lane 3 s166 (others later); block ratios
P_out/P_in:

| block | fp32 ratio | expected |
|---|---|---|
| att-att, bias-bias | 1.049999911 … 1.049999995 | 1.05 (fp32 1.05 is 1.04999995) |
| att-bias, att-st, bias-st, symmetric | **1.000000000** | 1.0 |
| st-st | **1.000000000** | 1.0 |

Inflation-mask dtype: **float32** in the fp32 run, float64 in the fp64 run
(printed from `DevMLX.infl_block.dtype`). No outer-product and no
float32-factor-in-fp64 remains.

### 1c

No redo. The corrected matrix is in Step 2.

## Step 2 — true-fp32 NumPy

### 2a. Audit

`v5_deviation_ukf32.py`: every state, stage array and scalar constant is
`np.float32`; the scaled-UKF weights are computed once in fp64 and cast once;
`_chk` runs at every stage boundary and raises on a non-fp32 value. Checks:
a deliberate `np.float64` is rejected (`non-fp32 intermediate: dtype
float64`); after a real step every recorded stage (`P_pre, L, S0, S, Pxz, K,
P_upd, P_pred, xs, z, zbar, dnew, dmean, Pbar`) and every state array is
float32; NumPy keeps float32 through `cholesky/solve/inv/eigh/norm/sqrt/
sum/outer`, so no silent promotion. The recording instrumentation is
bit-identical on/off (300 steps).

### 2b. Revised matrix (reference = MLX V5 fp64 CPU, N=8, post-init)

| row | 0–300 max / RMS | 0–3000 max / RMS | 0–20000 max / RMS | first 2.427e-4 crossing (per lane) |
|---|---|---|---|---|
| MLX V5 fp32 CPU | 9.40e-5 / 2.49e-5° | 2.50e-3 / 6.93e-4° | **18.76 / 5.41°** | 970, 836, 695, 1195, 951, 651, 1017, 2267 |
| MLX V5 fp32 GPU | 8.68e-5 / 2.48e-5° | 2.60e-3 / 7.09e-4° | **23.72 / 6.80°** | 970, 2211, 694, 1138, 1018, 651, 951, 1338 |
| NumPy true fp32 (all-fp32) | 9.58e-5 / 2.45e-5° | 2.58e-3 / 7.19e-4° | **18.39 / 5.36°** | 970, 2152, 694, 1157, 916, 624, 1166, 2267 |
| NumPy hybrid fp32 (fp64 weights/S0/Pxz/K) | 9.07e-6 / 3.18e-6° | 1.78e-5 / 3.56e-6° | **2.43e-5 / 3.86e-6°** | none |

Pairwise, NumPy true fp32 vs MLX fp32 CPU: 300 **4.77e-5° max / 1.57e-5
RMS**, 3000 2.84e-4 / 7.53e-5, 20000 2.50 / 0.559. The two independent
all-fp32 implementations follow each other away from fp64; the hybrid row
(fp64 accumulators) stays at 2.4e-5.

**Interpretation: fails like MLX ⇒ genuine fp32 problem in V5.** The
difference between the failing and passing NumPy rows is the accumulator
precision (weights, zbar, S0, Pxz, S/K, dx), not the state storage.

## Step 3 — teacher-forced one-step error

Method: fp64 NumPy V5 over 0–2990, sampled stride 10 plus 146–160, N=8;
each fp32 port is seeded from the fp64 entry state (cast to fp32) and runs
exactly one step. Natural scales: σ_R = 9.542e-5 for measurement-space
quantities, 1σ = sqrt(p0) for states (p0_att=1e-8, p0_bias=1e-8,
p0_st=2.35e-9 are variances), max diag for P_post, ‖ref‖ for S0/Pxz/K.
10 eps(f32) = 1.192e-6.

### First quantity above 10 eps (both backends)

| quantity | NumPy true fp32 | MLX fp32 CPU |
|---|---|---|
| S3 residual z | **step 146, lane 1, 5.039e-4 σ_R** | **step 146, lane 1, 5.039e-4 σ_R** |
| z_i − z_0 | never over 10 eps (0.69/0.20 eps at step 150) | same |
| zbar | 146/1, 5.814e-4 | 146/1, 5.814e-4 |
| S0 | 146/2, 2.349e-6 | 146/2, 2.387e-6 |
| Pxz | 146/2, 1.358e-6 | 146/2, 1.375e-6 |
| K | 146/2, 1.627e-6 | 146/2, 1.563e-6 |
| P_post | 146/2, 6.959e-6 | 146/2, 6.704e-6 |
| q (attitude angle / 1σ_att) | 146/1, 8.829e-4 | 146/1, 8.829e-4 |
| b (/1σ_b) | 146/1, 3.408e-5 | 146/1, 2.147e-5 |
| bst (/1σ_st) | 146/1, 6.901e-5 | 146/1, 5.828e-5 |

Raw step 150, max absolute residual error: lane 0 **1.224e-7** (10 764 eps
σ_R), lane 1 8.979e-8 (7 893 eps); max over the sigma-point *differences*
`|Δ(z_i − z_0)|` = **7.9e-12** (0.69 eps) and 2.2e-12 (0.20 eps).

S3 arithmetic vs state: evaluating the fp64 residual on the same fp32 entry
state differs from the fp32 residual by 9.15e-8 (lane 0) / 7.44e-8 (lane 1);
the fp32 state alone contributes 3.30e-8 / 4.07e-8. The fp32 *evaluation* of
the residual — unit quaternion products at O(1) with an O(1e-4) result — is
the first bad quantity. Its error is common-mode: it cancels in z_i − z_0
(hence S0/Pxz at 1–6 eps) but not in zbar, which then drives the bias/state
update through K.

The per-step errors are stationary over the sampled span (median over lanes):
step 150 → 2000, S3 8.3e-4→7.0e-4, zbar 1.45e-3→1.19e-3, S0 8.8e-7→1.2e-6,
K 4.6e-7→8.7e-7, P_post 2.8e-6→5.1e-6, q 1.07e-3→1.19e-3, b
8.8e-5→1.4e-3. No growing single-stage error.

### MLX vs NumPy fp32 implementation differences

1. Cholesky: `chol9` hand-written right-looking column recursion (elementwise
   ops, diagonal floor 1e-12·trace) vs LAPACK `s-potrf` (blocked, different
   summation order).
2. 3×3 inverse: `inv3` analytic adjugate normalised by the mean diagonal with
   a 1e-30 determinant floor vs LAPACK `s-getrf/s-getri`.
3. Reductions: MLX batched `matmul` over the 19 sigma points vs the strict
   NumPy loop with sequential accumulation — different association.
4. BLAS/kernels: Accelerate (NumPy) vs MLX CPU kernels; different blocking/FMA.
5. Constants: wM, wC, sqrtc, gate², gateb² are **bit-identical**; huber²
   differs by 1 ulp (MLX squares the fp64 Huber then casts; strict squares
   the fp32 Huber). Coast factor is fp32(1.05) in both.
6. Process noise: MLX computes γ·q_gyro in fp64 then × fp32 dt (one fp32
   rounding); strict multiplies three fp32 factors (two roundings).
7. NIS: `inv3(S)` then dot vs `solve(S, zbar)`.
8. Huber: `sqrt(max(nis,1e-30))` + clip vs `sqrt(nis)` + clip.
9. `q_from_rotvec`/`q_to_rotvec`: same branches/constants; `where` vs scalar
   branch.
10. Accumulation dtype: both all-fp32; the hybrid NumPy row (fp64) is the only
    fp32 path that passes, isolating the accumulator precision.

## Step 4-lite (measured, not required by the stop)

Free-run MLX fp32 vs fp64, trace(P_post) ratio (min..max over lanes):
3000 1.000, 4000 1.000–1.001, 5000 1.000–1.004, 6000 1.000–1.018,
7000 1.001–1.083, 8000 1.003–1.404, 9000 1.011–2.10, 10000 1.05–8.26,
11000 1.24–28.6, 11999 1.98–102. |K| stays 0.999–1.05 through 11999;
|zbar| within 0.31–2.17. **P departs first (≈4000–5000), K follows later**;
the 0.01° q crossings begin at 4721–8094. This is a measured sequence, not a
causal proof.

## P1 — C++ pybind baseline (CPU)

`p1_cpp_bench.py`, `run_mission_batch`, 57 186 steps/run, timing registry.
`lane-steps/s` uses the batch-total step count (the timing `steps` field is
the batch total).

| bank | batch 1 | 2 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|---|
| 1 (primary) lane-steps/s | 91 820 | 90 972 | 92 254 | 91 301 | 92 244 | 92 517 |
| 4 (bank) lane-steps/s | 34 837 | 34 720 | 34 792 | 34 987 | 35 037 | 34 834 |

* Single-sim time T: **0.623 s** (primary), **1.642 s** (4-member bank).
* qraukf_step share of loop time: **0.555** (primary), **0.825–0.827**
  (4-member bank) — **confirms 82.6%** for the bank.
* Knee W: **none up to 32**; wall scales linearly with batch (1.64 s × 32 =
  52.5 s), so the pybind batch path gives no concurrency speedup.

## P2 — GPU throughput needed for 3× whole-sim

With the 82.6% bank filter serial: non-filter = 17.4% of 28.7 µs/lane-step =
5.0 µs. A 3× whole-sim target = 9.57 µs/lane-step leaves **4.57 µs** for the
filter → **≈2.19e5 filter lane-steps/s** (5.2× the C++ filter, which runs at
1/23.7 µs ≈ 4.22e4 lane-steps/s). Equivalent whole-sim throughput
3 × 34.8k ≈ **1.05e5 lane-steps/s**. The ideal Amdahl ceiling with the 17.4%
serial part is 5.75×.

## P3 — coast order vs the 2625 s event

`p3_coast_order.py`, NumPy V5, N=8, full span, base (before predict) vs
C++ order (after predict), vs C++ `q_hat`.

| variant | window 13150–13160 max | q err 13156 lane 0 | q err 13160 max | full-span max / RMS | first >0.01° |
|---|---|---|---|---|---|
| before predict | 2.072e-3° | 1.88e-4° | 2.00e-3° | 5.208e-3 / 6.223e-5° | none |
| after predict | 2.076e-3° | 1.80e-4° | 1.48e-3° (lane 0) / 2.08e-3 (max) | 5.120e-3 / 4.786e-5° | none |

The 0.002° event at 2625 s (step 13156: 1.88e-4° in the base, matching D0a)
**does not disappear** with the C++ coast order; the window max is unchanged
(2.07e-3°). The order is not the cause of the event. By the stated rule
("Tier 1 stays unbuilt unless P3 fails to close the event") Tier 1 is now
justified; it is **not built in this pass** (the stop list ends at Steps
1–3), and the obstacle remains as stated in E: the existing
`record_filter_diag` exports only post-update quantities, so a stage export
needs ~2.7 kB/step published from `step_impl` through `QraUkfState`/
`QraUkfOutput`, new buffers in `sad_single_run`/`sad_mission_batch`, pybind
fields and an extension rebuild.

## Stop state

No fixes applied. No Phase E, bank lift, or MLX speed work. The next decision
is which fp32 component to harden: the evidence points at the accumulator/
residual precision (S3 common-mode, S0/Pxz/K at the floor, hybrid passes),
not the state storage. Artifacts: `v5_deviation_ukf32.py`,
`v5_teacher.py`, `v5_fp32_matrix_update.py`, `p1_cpp_bench.py`,
`p3_coast_order.py`; results `v5_fp32_matrix_true.json`, `v5_teacher.json`,
`p1_cpp_bench.json`, `p3_coast_order.json`, data
`teacher_{ref,numpy32s,mlx32}.npz`, `np32s_{300,20000}.npz`,
`gate_mx{32_cpu,32_gpu,64}_12000.npz`.