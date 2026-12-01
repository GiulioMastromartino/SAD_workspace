# G — fp32 stage ablation, the two drift phenomena, baseline/throughput, C++ exports

Branch `feasibility/filter-fp32`, base `263759ee`. One backend per process;
`Python/env/bin/python3.11`; lane guard on every comparison; fp64 `q_rel`
angles; reference = MLX V5 fp64 CPU. N=8 unless stated.

**Status: DONE for Steps 1–3, 5, 6. Step 4 not applied: the ablation points to
two stages (constants/weights and the predict sums/Q), so per the rule the
fix is stopped and reported.** No Phase E or bank lift.

## Step 1 — the hybrid, operation by operation

Audited at step 150 of `DevUKF(dtype=np.float32)` by printing every recorded
stage and state dtype.

| operation | dtype in the hybrid |
|---|---|
| input q_meas / omega / dt / sigma | float64 from the mission; not globally cast |
| initial state | q cast to fp32 at init; b/bst/P0/r stored fp32 |
| constants (wM, wC, sqrtc, gamma, q_*, p0_*, gate, huber, coast factor) | **float64** |
| sigma points / Q0 | fp32 (Pmat fp32 → `np.linalg.cholesky` fp32; xs fp32) |
| Cholesky | **fp32** (LAPACK on the fp32 P) |
| S3 deviations (R, R@bst, R@d, qe) | fp32 (q fp32, R fp32, q_from_rotvec fp32) |
| absolute residual z | r = qmul(q_meas fp64, conj(q) fp32) → fp64; z = rotvec(...) fp64; **stored in zs fp32** |
| z_i − z_0 / centering (`dz = z_i − zbar`, `xs−xs0`) | **float64** (z fp32 − zbar fp64; outer products fp64) |
| zbar | **float64** (wM fp64 × zs fp32) |
| S0 | **float64** accumulator |
| Pxz | **float64** (outer of fp32 xdev and fp64 dz) |
| S assembly, inverse, K | **float64** |
| dx | **float64** |
| P_pre construction (dnew storage fp32, dmean, Pbar, Q) | **float64** |
| P update `P − K S Kᵀ`, symmetrisation | **float64** (Pmat fp32 − fp64 product) |
| q_bar / b / bst (update and predict) | computed **float64**, stored fp32 at the end of the step |
| coast inflation | **fp32** (in-place on fp32 Pmat) |
| state storage between steps | **fp32** |

So the hybrid's fp64 set is: **zbar, centering, S0, Pxz, S/inverse/K, dx,
predict means/Pbar/Q, P update, symmetrisation, q/b/bst compute**; its fp32
set is: input state, sigma/Cholesky, S3 deviations, z/dnew storage, coast,
state storage, P0.

## Step 2 — ablation (decisive)

`v5_ablation.py`: one implementation with a dtype switch per stage
(`inputs, const, chol, sigma, dev, z, zbar, center, S0, Pxz, sinvk, dx, pupd,
sym, qbar, ppre, coast, state`). Calibration: **ALL32 is bitwise identical to
the strict all-fp32 port**; ALL64 matches DevUKF fp64 at 1.0e-13 and MLX fp64
at 9.4e-14; HYBRID_model (the switch set matching the audited hybrid) stays in
the passing class.

### 3000 steps, N=8, max/RMS vs MLX fp64, first 1e-4 and 2.427e-4 crossing

| row | max | RMS | first 1e-4 | first 2.427e-4 |
|---|---|---|---|---|
| ALL64 | 1.99e-13 | 5.17e-14 | none | none |
| ALL32 | 2.579e-3 | 7.190e-4 | 314 | 624 |
| HYBRID_model | 2.482e-5 | 5.20e-6 | none | none |
| (c) fp64 + inputs fp32 only | 4.690e-6 | 2.03e-6 | none | none |
| (d) fp64 + z/zbar fp32 only | 5.427e-5 | 8.30e-6 | none | none |
| (a) hybrid + const fp32 | **2.487e-3** | 7.08e-4 | 336 | 651 |
| (a) hybrid + ppre fp32 | **2.448e-3** | 6.97e-4 | 314 | 647 |
| (a) hybrid + zbar fp32 | 5.485e-5 | 8.48e-6 | none | none |
| (a) hybrid + center fp32 | 2.191e-5 | 5.20e-6 | none | none |
| (a) hybrid + S0 fp32 | 2.188e-5 | 5.17e-6 | none | none |
| (a) hybrid + Pxz fp32 | 2.007e-5 | 5.17e-6 | none | none |
| (a) hybrid + sinvk fp32 | 2.240e-5 | 5.21e-6 | none | none |
| (a) hybrid + dx fp32 | 2.004e-5 | 5.20e-6 | none | none |
| (a) hybrid + pupd fp32 | 2.079e-5 | 5.17e-6 | none | none |
| (a) hybrid + sym fp32 | 2.482e-5 | 5.20e-6 | none | none |
| (a) hybrid + qbar fp32 | 2.917e-5 | 7.50e-6 | none | none |
| (a) hybrid + inputs f32 | 2.057e-5 | 5.20e-6 | none | none |
| (b) ALL32 + chol fp64 | 2.579e-3 | 7.190e-4 | 314 | 624 |
| (b) ALL32 + sigma fp64 | 2.468e-3 | 6.81e-4 | 337 | 651 |
| (b) ALL32 + dev fp64 | 2.558e-3 | 7.10e-4 | 336 | 651 |
| (b) ALL32 + z fp64 | 2.394e-3 | 6.87e-4 | 326 | 651 |
| (b) ALL32 + coast fp64 | 2.579e-3 | 7.190e-4 | 314 | 624 |
| (b) ALL32 + state fp64 | 2.579e-3 | 7.190e-4 | 314 | 624 |

**(a)** Reverting exactly one fp64 stage of the passing hybrid to fp32
reproduces the failure for **const** (2.49e-3) and **ppre** (2.45e-3); every
other single stage stays at 2–3e-5. **(b)** Flipping exactly one fp32 stage of
ALL32 to fp64 removes the failure for none (all 2.39–2.58e-3). **(c)** Rounding
the inputs alone does not reproduce it (4.7e-6); **(d)** z/zbar alone does not
(5.4e-5). The pairwise NumPy-vs-MLX gap (4.8e-5 at 300) is smaller than each
port's error vs fp64 (9.4e-5), i.e. a shared systematic component, but it is
not the cause.

### Greedy minimal set (ALL32 + stages flipped to fp64)

3000 steps: `const` alone fails (2.575e-3); `ppre` alone fails (2.469e-3);
**`const+ppre` passes (5.587e-5, no crossings)**. Adding zbar, center, S0 or
Pxz does not change that at 3000.

20000 steps: `const+ppre` **fails at ~10k** (max 4.756e-4, first
2.427e-4 crossings 9987–10217). Adding zbar, center, S0, Pxz, sinvk, dx or
pupd still crosses at ~10k (4.7–6.1e-4). Adding **qbar** passes:
**4.840e-5 max, 5.25e-6 RMS, no 2.427e-4 crossings** (and adding inputs
after it: 5.98e-5). The greedy minimal 20000 set is
**{const, ppre, zbar, center, S0, Pxz, sinvk, dx, pupd, qbar}** in fp64;
sym, inputs, chol, sigma, dev, z, coast and state stay fp32. The full
HYBRID_model passes at 5.98e-5. Ablation rows at 20000: `const` f32 with the
hybrid base → **180°**, `ppre` f32 → 18.2°, both → 18.6°.

## Step 3 — the two phenomena

### 3a. Early drift (0–3000; ALL32 vs ALL64)

Per lane: the fp32 state starts with q error **5.1e-8 rad** (the init cast),
b/bst error 0 at init. Time to 10% of each state's max error, median over 8
lanes: **gyro bias step 212**, **attitude step 480**, **tracker bias step
867**. `|cos(q error, b_err)|` = **0.40** (q error is partly, not solely,
along the gyro-bias error direction). q_max 2.35e-5 rad, b_max 7.6e-6.

### 3b. Late covariance growth (0–12000)

Per-block trace(P) ratio f32/f64, median over lanes:

| step | att | bias | st | PD margin f32 | PD margin f64 | events (coast/hard/reset) |
|---|---|---|---|---|---|---|
| 3000 | 1.000 | 1.000 | 1.001 | 1.36e-2 | 1.35e-2 | 38 / 0 / 0 |
| 5000 | 1.001 | 1.000 | 1.014 | 1.37e-2 | 1.36e-2 | 48 / 0 / 0 |
| 6000 | 1.003 | 1.000 | 1.062 | 1.41e-2 | 1.37e-2 | 37 / 0 / 0 |
| 7000 | 1.015 | 1.000 | 1.293 | 1.48e-2 | 1.37e-2 | 34 / 0 / 0 |
| 8000 | 1.066 | 1.000 | 2.277 | 1.74e-2 | 1.35e-2 | 49 / 0 / 0 |
| 9000 | 1.255 | 1.001 | 5.928 | 1.56e-2 | 1.37e-2 | 34 / 0 / 0 |
| 10000 | 2.120 | 1.004 | 22.72 | 1.12e-2 | 1.34e-2 | 43 / 0 / 0 |
| 11000 | 5.907 | 1.011 | 96.03 | 4.96e-3 | 1.36e-2 | 41 / 0 / 0 |

The **tracker-bias block departs first** (1.014 at 5000, 1.06 at 6000, 1.29
at 7000), the attitude block follows (1.015 at 7000), the gyro-bias block
stays ~1.000. The fp32 PD margin departs from the f64 value (1.35e-2): it
rises to 1.74e-2 at 8000 with the P inflation, then collapses to 4.96e-3 at
11000. No hard/reset/bias events occur; coast steps run throughout
(26–49 per 100-step window) with no change preceding the departure: the
growth is a gradual accumulation, not an event-triggered branch.

### 3c. Signed teacher-forced errors (steps 150–3000)

`mean` = signed mean of (fp32 − fp64), `rms` = RMS; bias fraction = |mean|/RMS.

| quantity | NumPy true fp32 | MLX fp32 |
|---|---|---|
| P_att | mean 3.16e-14, RMS 1.30e-13, **bias 0.242** | 2.98e-14 / 1.29e-13, 0.231 |
| P_bias | 5.20e-17 / 1.32e-15, 0.040 | 4.56e-17 / 1.32e-15, 0.035 |
| P_st | 3.14e-18 / 1.19e-16, 0.026 | 3.14e-18 / 1.19e-16, 0.026 |
| K | 8.49e-7 / 3.20e-6, **0.265** | 8.26e-7 / 3.17e-6, 0.260 |
| zbar | 2.55e-9 / 1.79e-7, 0.014 | 2.79e-9 / 1.79e-7, 0.016 |
| dx | 2.24e-9 / 1.44e-7, 0.016 | 2.39e-9 / 1.44e-7, 0.017 |

The attitude covariance and K carry a **systematic component of ~25–27% of
their RMS**; zbar and dx are noise-dominated (1.4–1.7%). P_bias/P_st are
small-bias.

### 3d. Injection into the fp64 filter (3000 steps, N=8)

| injection | max | RMS | q at 3000 |
|---|---|---|---|
| constant zbar +5e-8 | 9.59e-5 | 9.01e-6 | 1.56e-5 |
| white zbar 5e-8 | 9.48e-5 | 8.68e-6 | 1.38e-5 |
| P_post × (1+1e-6) per step | 9.37e-5 | 7.65e-6 | 1.28e-5 |
| K × (1+1e-6) per step | 9.37e-5 | 7.65e-6 | 1.28e-5 |

None reproduces the fp32 closed-loop error at 3000 (**2.58e-3 max, 7.19e-4
RMS**). At the specified magnitudes these single mechanisms are 25–80× too
weak; the fp32 drift is not a linear accumulation of one such perturbation.

## Step 4 — not applied

The ablation isolates **two** stages (`const`, `ppre`), and at 20000 no single
fp64 stage removes the failure; per the rule ("if the ablation points to
several stages, stop and report") no fix is applied.

## Step 5 — baseline and throughput

### 5a. Concurrency (independent processes and threads)

Each task is one batch=1 mission (the pybind batch path is serial).

| bank | kind | 1 | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|---|
| 4 | processes, lane-steps/s | 22 456 | 43 047 | 71 954 | 88 985 | 98 515 |
| 4 | threads, lane-steps/s | 32 983 | 63 003 | 100 810 | 137 680 | — |
| 1 | processes, lane-steps/s | 36 562 | 73 222 | 122 474 | 168 155 | 168 469 |

Per-process time bank 4: 1.73 s at size 1, 2.04 s at 4, 3.27 s at 8, 5.98 s
at 16. Bank 1: 0.66–0.68 s at low sizes, 1.09 s at 8, 2.13 s at 16. Scaling
efficiency (bank 4 processes): 1.00, 0.96, 0.80, 0.50, 0.27; threads are
better (no spawn) and reach 137.7k at 8. **Knee W ≈ 4** (4→8 threads +37%,
8→16 processes +11%; per-task time is already inflating at 8). The binding
releases the GIL, so threads do scale; the machine (~10 cores) saturates at
~8.

### 5b. 3× Amdahl target (consistent units)

**A bank sim lane-step = 4 filter lane-steps** (4-member bank). Bank 4 filter
share = 0.825.
* Per single sim (thread, T = 1.73 s): 3× target = 0.577 s; non-filter =
  0.174×1.73 = 0.301 s; filter budget 0.276 s for 231 352 filter steps ⇒
  **838k filter lane-steps/s**.
* Against the best whole-sim throughput (8 threads, 137 680 sim lane-steps/s):
  3× = 413 040 sim lane-steps/s; per lane-step 2.42 µs, non-filter 1.27 µs,
  filter budget 1.15 µs for 4 filter steps ⇒ **3.47M filter lane-steps/s**.
The two numbers differ only by whether the CPU baseline is one sim or the
8-thread aggregate; both are stated.

### 5c. Existing MLX V5 fp32 GPU throughput (no optimization)

Final curve: 10 steps (median of steps 2–9), **q,P,hard,reset evaluated
every step**, cache cleared every step. The earlier 200-step run reached
N=64/1024 only and was killed at N=8192.

| N | ms/step | lane-steps/s | note |
|---|---|---|---|
| 64 | 4.11 | 15 571 | launch-bound |
| 1024 | 5.53 | 185 085 | launch-bound |
| 2048 | 6.23 | 328 962 | launch-bound/onset |
| 4096 | 10.65 | 384 587 | compute onset |
| 8192 | — | — | **SIGKILL (exit 137)**, no throughput |
| 32768 | — | — | not attempted |

The per-step floor is 4–6 ms up to N=2048 (Python/graph launch bound); at
4096 it is 10.65 ms, so compute starts to dominate. The as-is path cannot run
N=8192/32768 in this environment (process killed during setup/first step), so
the large-batch knee is not measurable. Arithmetic estimate: ~1e4 FLOP per
filter lane-step (2 Cholesky 9×9, 19 sigma points, S0/Pxz outer products, 3×3
inverse, K/dx, P update, predict means/Pbar).

## Step 6 — C++ exports vs port, 13150–13160

`p6_cpp_exports.py`, 2 lanes, record_filter_diag on. The C++ diag arrays are
n×9 / n×36 flat and align 1:1 with the port steps (57186=57186).

**The 13.41 vs 9.18 is a one-step alignment artifact, not a filter
difference.** At matching step indices the C++ NIS recomputed from its own
exported innov and S and the port NIS agree:

| step | C++ NIS (export) | port NIS |
|---|---|---|
| 13156 | 9.1809 | 9.1837 |
| 13157 | 13.4121 | 13.5096 |
| 13159 | 19.7925 | 20.5780 |
| 13160 | 10.5849 | 11.2768 |

13.4121/9.1809 = **1.461**, exactly the quoted ratio: the two values are
consecutive steps (13157/13156), not C++ vs port. Same S (3×3, S_full's 3×3
block equals S to 0), same definition (innov S⁻¹ innov), same head (nz=3,
heads=1).

First quantity that differs in step order (lane 0, step 13150): R exactly
equal (0), st_bias 7.5e-9, qpred 1.3e-6°, innovation 3.3e-8 (7.3e-4
relative), S 4.2e-12 (5.0e-5 relative). The innovation is the first nonzero
difference, at the fp64 arithmetic floor; it grows to 3.4e-5 (3.5e-2 rel) by
13160, with qpred 1.9e-3° — the real 2625 s event, shared by both (the NIS
excursion at 13157 is present in both). No missing export quantity is needed
to localize this.

## Artifacts

Scripts: `v5_ablation.py`, `v5_ablation_sets.py`, `v5_ablation_chain20000.py`,
`v5_step3.py`, `p1b_concurrency.py`, `p5c_gpu_throughput.py`,
`p6_cpp_exports.py`. Results: `v5_ablation_3000.json`,
`v5_ablation_sets.json`, `v5_ablation_chain20000.json`,
`v5_ablation_chain_par.json`, `v5_step3a/b/c/d.json`,
`p1b_concurrency.json`, `p5c_gpu_throughput.json`, `p6_cpp_exports.json`.