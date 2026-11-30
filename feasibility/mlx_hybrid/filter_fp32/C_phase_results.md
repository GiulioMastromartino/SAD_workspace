# Phase C — trimmed/amended results (post-C0, branch feasibility/filter-fp32)

Base commit `b5ea91bf`. All numbers are post-init masked unless stated.
Reference: C++ primary QRAUKF, `est_bank_n=1`, `est_decimate=1`, same lane.
Angles in fp64 via `q_rel = q_a⊗conj(q_b)`, `2 atan2(|vec|,|w|)`.
Accepted gates: max 2.427e-4°, RMS 9.708e-5° (sigma_trk 0.004854°).

## 0. Corrections R1–R4

**R1 (masking and fp64 port).** All C0/C1/C2/C3/C7/C9/C10 statistics below are
masked to frames at/after the first valid/init. The pre-init 95.2° (V0) is
reported separately; the fp64 port shows the same 95.2° there because the
decimated port holds q at identity while the C++ q̂ is propagated at the
filter subrate before init. From init onward the fp64 port matches C++ to the
floor until **step 13157/13154 (t=2624.7/2624.1 s)**, where it diverges to
95.34° max / 6.32° RMS by 14k steps (MLX fp64 CPU vs C++). This is a
port/C++ **filter-logic** discrepancy (reset/consistent path), not fp32; it is
the dominant cause of the 0.002° "base" floor in the tables. It must be
fixed or the C++ reference variant added before Phase D validation.

**R2 (post-init crossings).**
V0 fp32 GPU, N=2: 1e-3° at 22.5/22.3 s; 0.1° at 22.9/56.9 s; 1° and 10° at
90.3 s (lane 0; lane 1 is event-like and the threshold scan sees no single
crossing); 180° threshold not reached (max 179.998°).
V1b full-covariance fp32 GPU: 1e-3° at 22.5/22.3 s; 1° and 10° at
22.7/22.5 s (immediate).
Growth is **event-like**, not gradual: the MLX V0 log step 484→485 is
0.0298°→171.44°.

**R3 (what V1b re-centered).** The first V1b run re-centered only the state
means (`zbar`, `dmean`); it did **not** re-center `S0`, `Pxz`, or `Pbar`.
The new full V1b re-centers means and covariances via the exact centered
identities. Full V1b fp32 GPU, N=2, full mission: **179.9999° max /
128.651° RMS**, first gate exceed 146/145; the means-only V1b was
179.998° / 97.154°. Full covariance re-centering is **worse**, so H3 remains
"insufficient alone; H2×H3 interaction open".

**R4 (decimated vs production truth error).** C++ q̂ vs plant truth, N=8,
t≥30 s, valid, same window:

| path | 3D RMS | p99 angle | max |
|---|---|---|---|
| decimated | 0.004854° | 0.013313° | 0.060905° |
| production | 0.004842° | 0.013383° | 0.058439° |

Decimated vs production q̂: 0.04197° max / 0.004517° RMS. The decimated path is
a valid **statistical** surrogate (σ 0.26%, p99 0.52% difference), not a
per-lane surrogate.

## 1. C0d (finished)

* `c = N + λ`, `λ = α²(N+κ) − N`, and **√c multiplies the sigma displacement**
  `d = √c L_i` (`sad_qraukf.cpp:143`; `phase2_mlx.py:280`). √c=0.02046;
  `√c·L = 2.046e-6, 2.046e-6, 9.918e-7 rad`; quaternion components
  `1.023e-6, 1.023e-6, 4.959e-7`; fp32 spacing 5.96e-8 → **5.83%, 5.83%,
  12.02%** per sigma point.
* **γ multiplies q_gyro/q_bias in the process noise**, not the point spread
  (`sad_qraukf.cpp:758-767`; `phase2_mlx.py:422-424`); q_st is not γ-scaled.
  γ=208.12 is a process-noise scale; √c=0.02046 is the sigma scale.

## 2. Phase C table

| Variant | masked max / RMS vs C++ | first > gate | cond(S) | first lane | P_pre / zbar / S0 rel @147 |
|---|---|---|---|---|---|
| V0 fp32 GPU full | **179.998° / 90.783°** | 146/145 (22.5/22.3 s) | 61.27 | both | 4.0 / 14.9 / 41.8 |
| V1b means fp32 GPU full | 179.998° / 97.154° | 146/145 | 61.27 | both | — |
| V1b full-cov fp32 GPU full | 179.9999° / 128.651° | 146/145 | — | both | — |
| C1 σ-quaternions only fp32 | 0.069864° / 0.019426° | 146/145 | 4.275 | both | 1.685 / 6.235 / 2.422 |
| C1b measurement z only fp32 | 0.00199585° / 3.0599e-5° | 13157/13154 (base event) | 1.0000006 | both | 0 / 2.34e-4 / 3.24e-7 |
| C2 P+Cholesky fp32 | 0.00200179° / 3.0512e-5° | 13157/13154 (base event) | 1.0000000 | both | 2.16e-8 / 2.62e-8 / 1.69e-8 |
| C3 sums/cov/S fp32 | 0.00200180° / 3.0515e-5° | 13157/13154 (base event) | 1.0000000 | both | 3.18e-9 / 1.52e-8 / 9.14e-9 |
| C10 q rounded fp32 each step | 0.00200301° / 3.0604e-5° | 13157/13154 (base event) | 1.0000000 | both | 0 / 7.78e-4 / 6.26e-11 |
| base fp64 | 0.00200179° / 3.0512e-5° | 13157/13154 (base event) | 1.0000000 | both | 0 / 0 / 0 |
| C8 MLX V0 fp32 (actual) | 171.444° (lane 0, 600 steps) | 146/145; 1° at 485 (90.3 s) | 3.389 (all32 proxy) | lane 0 | — |
| C9 Joseph (linear tangent KF) | 0.778909° / 0.093970° | 147/146 | 1.0000000 | both | 5.13e-6 / 2.65e-8 / 8.84e-10 |
| C9 Potter (sequential) | 7.087268° / 0.172014° | 147/146 | 1.0000000 | both | 5.13e-6 / 2.65e-8 / 8.84e-10 |
| C0b open loop fp32 vs fp64, N=8 | 0.003911° / 0.002461° | 111.9–236.7 s | n/a | 8/8 | n/a |
| C7 fp32 CPU vs C++ (300) | 0.105710° / 0.044147° | 146/145 | — | both | — |
| C7 fp32 GPU vs C++ (300) | 0.097079° / 0.046022° | 146/145 | — | both | — |
| C7 CPU vs GPU (same code, 300) | 0.190044° / 0.047070° | — | — | — | — |

C5: no separate run; state 1σ = 1e-4/1e-4/4.85e-5 and fp64 cond(S)=1.000;
dimensionless scaling is an exact similarity in fp64. H5 predicted irrelevant.
C4/H6: N/A (adapt=false, 9-state tangent).

C8 detail (actual MLX V0, fp32 vs fp64): the fp32 error jumps 0.0298°→171.44°
at step 485. At that step the fp64/fp32 decision flags are **identical**
(hard false, bias false, reset false, Huber weight 1.0); NIS 1.1476 vs 0.0697;
|K| 1.903 vs 1.412; S0 trace 1.6e-5 vs ~0. The growth is **wrong
gain/covariance**, not gate flips, reset logic, or coast logic. The first
decision-flag difference in the C8 window is **none** (the all-fp32 proxy
first differs only at step 1847/1040, Huber weight 0.904 vs 1.0).

## 3. Hypotheses

| H | Status | Evidence |
|---|---|---|
| H1 P/Cholesky conditioning | **confirmed in full fp32; not sufficient alone** | V0 cond(S)=61.27, P_pre 4.0×; but C2 (P+Chol fp32) cond 1.0, P_pre 2.2e-8; C1b/C3 clean at 147 |
| H2 σ-point quaternion quantization | **confirmed contributory** | C1 alone 0.0699° max, P_pre 1.69×, L 0.59×, zbar 6.2×, S0 2.42×; never 1° alone |
| H3 huge cancelling weights | **insufficient alone; H2×H3 open** | means-only V1b 97.15° RMS; full-cov V1b 128.65° RMS (worse) |
| H5 nondimensionalization | **rejected as relevant** | fp64 cond(S)=1.0; state scales within 2× |
| H7 attitude storage/propagation | **not needed in closed loop** | open loop no-update 0.0039° max; C10 closed-loop q rounding adds only ~1.2e-6° over base |
| H8 UT unnecessary (linear model) | **rejected** | C9 Joseph 0.779° max, NEES 24.6, NIS 22.5; C9 Potter 7.09°; H_ut vs analytic H max diff **1.109** (F diff 1.95e-5) |
| H9 MLX/GPU-specific numerical path | **confirmed** | same NumPy all-fp32 proxy reaches only 0.0569°/0.0182°; MLX V0 reaches 171° at 485 with identical decision flags; CPU-vs-GPU differs 0.19° |
| H10 fp64 port/C++ filter logic | **confirmed, blocking** | fp64 MLX vs C++ diverges at 2625 s to 95.34°; NumPy base does the same; first bad 13157/13154 |

## 4. What the evidence supports for Phase D

Order supported by the data:

1. **(b) V2 equal-weight points + V5 deviation-form UKF.** The tangent-space
   linear KF (a) fails the section-1 equivalence (C9 Joseph max 0.779°,
   NEES 24.6; the UT H differs from the analytic H by 1.109). C9 is rejected.
2. **(c) square-root variants only if conditioning matters.** It does matter
   in full fp32 (cond(S) 61.3, P_pre 4×), but C2 alone is clean, so the
   square-root update is a fallback rather than the first move.
3. **(a) V0b is not needed** per C10: closed-loop fp32 q storage adds only
   ~1.2e-6° over the base; the 0.0039° open-loop number is a pessimistic
   no-update bound. C10 says do not spend Phase D on V0b first.

Before any Phase D variant is called equivalent, the **fp64 port/C++ reset
logic discrepancy at 2625 s must be fixed** (or the C++ formulation option
added and used as baseline). Until then the fp64 base fails the section-1
criterion (0.0020° max > 2.4e-5°) and the NEES/NIS are low
(base NEES 0.156, NIS 0.219; C1 0.549/0.744).

## 5. Additive production-path export needed before Phase D (not built)

On the production 57,838-call path, `record_history`-gated, default off,
bit-identical when off:

* per filter call: `t`, `q_meas`, `valid`, `fresh`, `sigma`, `omega`, `dt`,
  predicted/updated `q`, `b`, `bst`, full `P`, `NIS`, innovation `zbar`,
  `S0`/`S`, `|K|`, `trace(P)`;
* gate decisions: 5σ hard, 3σ bias, Huber weight, coast counter, reset flag,
  reset-consistent counter;
* primary and bank-published `q_hat`, and the bank selection/coast state.

This is required for the accept/reject discordance counts in the section-1
equivalence test, which are currently unavailable (C++ flags not exported).

## 6. Stop

Stopped at end of Phase C. No Phase D work started. Table and hypotheses
above; awaiting approval of the Phase D path (recommended (b), with the fp64
port/C++ reset discrepancy fixed first).