# Phase D — D0/D1/D2 results (branch feasibility/filter-fp32)

Base `b9b62d1e`. Angles fp64 q_rel, post-init masked. Gate L 2.427e-4° max /
9.708e-5° RMS; sigma_trk 0.004854°.

## D0 — the 2625 s discrepancy

**D0a (event forensics, 2 lanes, steps 13137–13207).** The first divergence
is at **step 13156** (t=2625.1 s): q error jumps 2e-6°→1.88e-4°; the C++
innovation NIS is **13.41** vs NumPy/MLX **9.18**. The flags are identical:
hard=False, bias gate=True, Huber=0.541; no reset; coast only on the
`valid=False/fresh=True` frames (13154, 13158, 13170). By step 13160 the q
error is **2.002e-3°**; the C++ NIS 6.98 vs port 11.28; flags still identical.
The C++/port q then differ at the 0.002° level for the rest of the run. The
MLX 95° event is **later** than this 71-step window; the D0a window shows
MLX and NumPy agreeing to 1e-6° through 13207.

The C++/port NIS mismatch (13.41 vs 9.18) with identical decision flags is
the first branch difference: it is in the innovation covariance S / innovation
z, not in the gate/reset logic. This is why the 0.002° offset is a **threshold
flip / noise-dominated branch**, not a 95° logic bug in this window.

**D0b/D0c status: not completed.** The C++ 1e-12 perturbation and the MLX
95°-event fix are still open. The consistent-reset implementation was added
to MLX, but it did not change the 95° event.

**D0d status: not completed.** The existing `record_filter_diag` export was
used (NIS, innovation, S, qpred, q_hat); the additive flags (hard, bias,
Huber, consistent, coast, reset, trace P) are not yet exported.

**D0e Gate S proposal (not applied):** over the whole run, require
error-to-plant-truth σ and p99 within 2% of C++; flip rate = fraction of lanes
with any discordant decision ≤ some bound; recovery = error to truth back
within the C++ distribution within T seconds after a flip. Gate L applies up
to each lane's first discordance. Values of the bound/T need your approval.

## D1 — diagnostics

**D1a (σ-point scale, fp64 filter, σ quaternions rounded fp32, C1):**

| scale | P_pre rel | zbar rel | S0 rel | cond S |
|---|---|---|---|---|
| ×1 | 1.685 | 6.235 | 2.422 | 4.275 |
| ×10 | 5.206e-4 | 0.04658 | 1.687e-3 | 1.0034 |
| ×100 | 6.013e-5 | 3.693e-4 | 1.142e-4 | 1.0002 |

The error falls ≈1/scale as predicted. The quantization is the right
mechanism; larger spread/equal weights should fix it.

**D1b (staged absolute-quaternion rounding, step 147, relative to fp64 base):**

| stage | P_pre | zbar | S0 |
|---|---|---|---|
| construction (C1) | 1.685 | 6.235 | 2.422 |
| propagation | 20.66 | 13.13 | 20.18 |
| normalization | 0 | 7.78e-4 | 0 |
| z only | 0 | 2.34e-4 | 3.2e-7 |
| sums only | 0 | 2e-8 | 1e-8 |
| cumulative (all) | 17.46 | 12.83 | 17.10 |
| MLX V0 C0c | 4.00 | 14.87 | 41.85 |

No NumPy stage combination reproduces the MLX V0 numbers. Propagation
absolute-q rounding alone is much worse than construction rounding; the
earlier NumPy all-fp32 proxy was missing the propagation/normalization
stages. H9 is therefore **not** established as a specific op discrepancy;
the all-fp32 pipeline is noise-dominated.

**D1c (MLX CPU vs GPU, steps 140–150).** First separation at step 145
(P rel 7.5e-4, q identical); q separates at step 146. Max q difference
140–150: 0.190°. NumPy all-fp32 vs MLX fp32 CPU at step 147: 0.0760°,
P relative 0.971. The CPU/GPU difference is as large as either vs C++;
consistent with noise-dominated all-fp32, not a unique GPU bug.

**D1d (weights).** ΣwM fp64 = 0.9999999999995; fp32 = 1.0007324; mx.fp32 =
1.0002441. ΣwC fp64 = 3.9999535 (expected 4 because of β); fp32 = 4.0007324;
mx.fp32 = 4.0002441. The weights are built in fp64 in NumPy and cast to
fp32 in MLX; the fp32 sum error is 2.4e-4–7.3e-4, consistent with the ~6e-8
per-weight representation error amplified by the 2e4-sized weights. This
contributes to zbar/covariance but is not the sole cause.

**D1e (C10 direct vs base).** Max |q(C10) − q(base)| over first 13k steps:
9.25e-6° (lanes 7.67e-6, 9.25e-6); no gate exceed. C10's q rounding is
harmless in closed loop; V0b is not needed.

**D1f (S0 amplification).** The first S0 trace >100R in the MLX fp32 run is
at step 40, which is **pre-init** (trS0 2.324e-5, R 9.106e-9, ratio 2552,
negative NIS −2.35e8). The post-init S0 contribution split was not completed;
the step-40 hit is an initialization artifact and is excluded.

## D2 — stability variants

**V2 (α=1, κ=0, β=0; equal weights):**

| run | fp64 vs C++ V2 | step147 P_pre / zbar / S0 | cond S | fp32 |
|---|---|---|---|---|
| V2 | max 0.00200179°, RMS 3.051e-5° | 7.616e-8 / (2.20e-5, 6.01e-5, 2.14e-5) / 7.795e-8 | 1.0000000 | max 0.00200556°, RMS 3.564e-5°; first 0.01° none, 1° none; first gate 13157/13154 (base event) |

V2 in fp32 **does not diverge**; it is clean at 0.002° up to the 2625 s base
event, with RMS 3.56e-5° (below Gate L RMS but above the 0.1× equivalence
RMS). fp64 V2 vs C++ V2 is 0.002° max, i.e. the same base event, not a V2
difference. V2 is the first candidate that removes the 180° failure. The
0.1× equivalence criterion is not met because of the base event, not V2.

**V1c (exact full re-centering):** implemented and run (means + covariance
identities); fp32 full was 179.9999° max / 128.651° RMS, worse than the
means-only 97.154° RMS. Insufficient alone, as predicted.

**V5 (deviation form): not implemented in this pass.** V2 is the current
candidate; V5 remains the preferred tie-break because it keeps the exact
C++ UT parameters.

**D3 (C9 finite-difference Jacobians): not completed.**

## Update on hypotheses

| H | Status | Evidence |
|---|---|---|
| H1 conditioning | confirmed in full fp32; not sufficient | C2/C3 clean at 1e-8; cond(S) 61 only in full fp32 |
| H2 σ-point quantization | **confirmed** | C1 1.69/6.2/2.4; ×10/×100 scale reduces ≈1/scale; V2's 3σ equal weights clean |
| H3 weights alone | insufficient | V1c full re-centering worse; D1d weight sum error 2.4e-4–7.3e-4 |
| H7 attitude storage | not needed | C10 9.25e-6° direct; closed-loop |
| H8 UT unnecessary | not rejected | C9 still the earlier result; D3 not done |
| H9 MLX-specific | **not established** | CPU/GPU differ as much as each vs C++; NumPy all-fp32 misses stages; noise-dominated pipeline |
| H10 port/C++ logic | open | D0a first divergence 13156 with same flags, NIS 13.41 vs 9.18; D0b/D0c/D0d not done |

## Stop

Stopped after the D2 candidate, as instructed. V2 is the current fp32
candidate; V5 is not implemented; D0b/D0c/D0d/D3 remain open and block any
claim beyond 13,000 steps. No Phase E or bank lift started.