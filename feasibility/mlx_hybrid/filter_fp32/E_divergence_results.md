# E — second-update divergence: stage-swap bisection and fix

Branch `feasibility/filter-fp32`, base `fc597188`. One backend per process;
all runs below use `Python/env/bin/python3.11` (the 3.12 extension predates
`BatchParams.st_mount_cant_deg`). Angles are fp64 `q_rel` (`dtheta_rel_deg`),
post-init. Gate P tolerance 1e-9 deg.

**Result: DONE.** The divergence was the MLX coast-inflation stage. It is
fixed; MLX V5 fp64 vs NumPy V5 fp64 is **1.54e-12 deg max** over 0–20000
steps, N=8 (Gate P pass, 650× margin). The fp32 matrix was then run: MLX
fp32 still fails (18.8°/23.7° at 20000), NumPy fp32 stays at 2.4e-5°; the
remaining fp32 failure is MLX-specific, not the algorithm.

## Step 0 — lane guard (added; did not exist before)

`v5_lane_guard.py` is now used by every comparison (`v5_step_probe.py`,
`v5_step1_compare.py`, `v5_gate_run.py`, `v5_gate_compare.py`,
`v5_fp32_matrix.py`, `v5_stage_swap.py`):

* per-lane sha256 of the five inputs (`q_meas`, `omega`, `sigma`, `dt_arr`,
  `st_valid`) over the compared slice, plus `init_step`, `first_update_step`,
  `n_valid`;
* per-step sha256 of all five inputs (probe and gate runners);
* `assert_guard` requires both ports' records to be equal, and each probe
  checks its own recorded `first` mask against the input-derived init step.

Example (N=8, 20000 steps, lane 0): `q_meas` hash
`d6f18109…44ad2f`, init 146, first update 147; every per-step hash equal
between the NumPy and MLX gate runs. All comparisons below passed the guard.

## Step 1 — predict vs update

Pre-fix probes, N=2, steps 143–155. Points: **A** = state entering the step
(output of the previous predict), **B** = after the update before reset,
**C** = after reset, **D** = after predict (with `dmean`, `P_pred`).

| lane | step | what | A q / P | B q / P | C q / P | D q / P |
|---|---|---|---|---|---|---|
| 0 | 147 | **first update** | 0 / 1e-16 | **0 / 1.7e-15** | 0 / 1.7e-15 | 0 / 6e-16 |
| 1 | 146 | **first update** | 0 / 0 | **0 / 8e-16** | 0 / 8e-16 | 1e-16 / 2e-16 |
| 1 | 147 | **coast** | 5.6e-17 / 2.1e-16 | — | — | **6.1e-15 / 3.111e-2** |
| 0 | 148 | **coast** | 0 / 5.8e-16 | — | — | **6.1e-15 / 3.092e-2** |
| 1 | 148 | **second update** | 6.1e-15 / 3.111e-2 | **6.98e-8 / 3.164e-2** | 6.98e-8 / 3.164e-2 | 7.92e-8 / 1.165e-2 |
| 0 | 149 | **second update** | 6.1e-15 / 3.092e-2 | **2.01e-7 / 3.295e-2** | 2.01e-7 / 3.295e-2 | 2.29e-7 / 1.183e-2 |

The first exceedance is **D_P at the coast step** (lane 1 step 147, lane 0
step 148), not at the update: q still agrees to 6e-15 there, P is off by
3.0e-2 (relative to the NumPy reference; the stage-swap table uses the same
denominator). The q divergence at the second update (6.98e-8 / 2.01e-7) is
inherited from that P. The b/bst and zbar entries above 1e-12 are absolute
1e-16..1e-17 (1–2 ulp of the innovation), i.e. the fp64 floor.

## Step 2 — stage-swap bisection

Pre-fix numbers are reproducible with `V5_BUGGY_COAST=1` (probe and staged
runner). Post-fix the same lane 1 / step 147 run gives baseline
dq 5.6e-17, dP_out 2.6e-15 and the coast substitution is a no-op
(`v5_stage_swap_postfix.json`).

`v5_stage_swap.py` runs two staged one-step runners (NumPy and MLX) that
reproduce each production port bit-exactly from the same entry state
(self-check dq 0, dP ≤1.3e-17), then substitutes one stage at a time.

**Lane 1 step 147 (coast).** Baseline MLX vs NumPy: dq 3.61e-15,
**dP_out 3.11e-2, dP_coast 5.04e-2**.

| stage | forward: all MLX, this stage NumPy | converse: all NumPy, this stage MLX |
|---|---|---|
| sigma construction | not executed (no update) | not executed |
| S3 (residual z) | not executed | not executed |
| DCM | not executed | not executed |
| S4 (S=S0+R0, NIS) | not executed | not executed |
| weighted sums (zbar) | not executed | not executed |
| S0/Pxz | not executed | not executed |
| K (Huber, Seff, dx) | not executed | not executed |
| state update (q,b,bst) | not executed | not executed |
| reset | not executed | not executed |
| P update | not executed | not executed |
| **coast inflation** | **dq 0, dP 1.4e-16** | **dq 3.6e-15, dP 3.11e-2** |
| predict sigma | dq 0, dP 1.4e-16 | dq 0, dP 1.2e-17 |
| predict S3 | dq 0, dP 1.4e-16 | dq 0, dP 0 |
| predict weighted sums | dq 0, dP 0 | dq 0, dP 1.4e-16 |
| process noise | dq 3.6e-15, dP 0 | dq 0, dP 0 |
| predict state | dq 0, dP 0 | dq 0, dP 0 |

Lane 0 step 148 is the same: baseline dP_coast 5.04e-2, forward coast
dP 6.4e-17, converse coast dP 3.09e-2; all other stages ≤6.3e-17.
The predict-stage substitutions also remove the forward divergence because
the value they receive already carries NumPy's coasted P; the converse
(one MLX stage evaluated from NumPy upstream values) isolates them and shows
they are clean (≤1.4e-16).

**Update-step control (lane 1 step 148, both ports seeded from the NumPy
state).** Baseline dq 0, dP 1.3e-16. Every forward and converse substitution
(including sigma, S3, DCM, S4, zbar, S0/Pxz, K, state, reset, P update) is
≤1.3e-16. The update stages are not at fault.

**Two-step chain (the decisive test).** Step 147 → 148, lane 1:

| chain | q at 148 | P at 148 | P_coast at 147 |
|---|---|---|---|
| baseline (MLX 147 + MLX 148) | 6.61e-8 | 1.17e-2 | 5.04e-2 |
| coast replaced by NumPy at 147 | **5.55e-17** | **2.55e-15** | **0** |

Lane 0, step 148 → 149: baseline 1.96e-7 / 1.18e-2 → coast-sub 1.67e-16 /
3.6e-15. Substituting the coast output removes the subsequent-update
divergence exactly.

## Step 3 — the culprit

`v5_culprit_values.json`. Culprit stage: **coast inflation** in
`v5_mlx.DevMLX.step`. Its input (posterior P) is identical in both ports
(2.1e-16); its output differs.

Lane 1 step 147 (coast, valid=False, coast_in=0), `P[0,0]`:

| quantity | value |
|---|---|
| `P_in[0,0]` (both ports) | 4.260672261205450e-08 |
| NumPy `P_out[0,0]` | 4.473705874265722e-08 = `P_in * 1.05` |
| MLX `P_out[0,0]` (pre-fix) | 4.697390741333177e-08 = `P_in * 1.102499899864199` |
| `float32(1.05)` | 1.0499999523162842 |
| `float32(1.05)^2` | **1.102499899864199** |

The observed pre-fix probe ratio is exactly `float32(1.05)^2`. Block norms
(buggy MLX / NumPy): att-att **1.05**, att-bias **1.1025**, att-st **1.05**,
bias-bias **1.05**, bias-st **1.05**, st-st **1.0**; coast-output P relative
error **5.04e-2** (predict-output 3.11e-2). Lane 0 step 148: same ratios,
5.04e-2 coast / 3.09e-2 predict.

Cause, two defects in one stage:

1. `blk = concat([broadcast_to(1.05, (n,3)), broadcast_to(1.05, (n,3)), ones])`
   then `P * (blk[:, :, None] * blk[:, None, :])`. The outer product scales
   the attitude and gyro-bias **diagonal blocks by 1.05²** and multiplies
   every cross block with an index in 0:6 by 1.05. NumPy scales only the two
   diagonal blocks by 1.05 and leaves the cross blocks untouched.
2. `mx.broadcast_to(1.05, …)` stores the factor at the default dtype
   (float32), so even the fp64 run uses `float32(1.05)`; the concatenate
   promotes to fp64 after the bits are lost. The logged proof is the exact
   ratio 1.102499899864199 = `float32(1.05)²`.

**C++ check (ground truth, `sad_qraukf.cpp`).** Reset convention matches:
`s.q = quat_normalize(quat_mul(s.q, quat_from_rotvec(dtheta)))` with
`dx = -K*innov` (line 498, right multiplication, same sign), bias and
st_bias add `dx` (503–507), `P = P - K Seff K^T`, symmetrised (509–510);
reset sets `q = q_meas`, biases zero, `P = P0` (**no P transform**),
`r_diag = r_base` (424–441). Ports do exactly this. The coast transform in
C++ is `P.block(0,0) *= inflate; P.block(3,3) *= inflate; sym` (801–803),
i.e. the NumPy block scale, not an outer product.

Separate item, not part of Gate P: **C++ applies coast after the time
update (789–818); both ports apply it before predict.** Same transform,
different time. Gate P (MLX vs NumPy) is unaffected; C++ agreement (Tier 1)
will see it. Not changed here, because the Gate P reference is the NumPy V5.

**Inter-step container.** `v5_state_carry.py`: for both ports, every step's
entry state equals the previous step's exit state bit-exactly for
q, b, bst, P, r_diag, init and the coast counter (max carry difference 0.0,
0 bad pairs, 160 steps × 2 lanes). The persistent state is
`q,b,bst,Pmat,initf,r_diag,coast,streak,consistent,prev`; each is written
every step through `mx.where`. `self.last` is diagnostics only: `step` never
reads it, and `run()` clears it every non-capture step. The missing `z` key
in the capture list (`v5_mlx.py:266`) is a missing diagnostic entry, not
stale state. No lane/step carry was found.

## Step 4 — fix and Gate P

Fix in `v5_mlx.DevMLX.__init__` / `step`:

```python
M = np.ones((N, N)); M[0:3,0:3] = self.coast_inflate; M[3:6,3:6] = self.coast_inflate
self.infl_block = mx.array(M, dtype=dtype)          # fp64 in the fp64 run
...
Pn = mx.where(infl[:, None, None], Pn * self.infl_block[None], Pn)
self.Pmat = sym(Pn)
```

Gate P, MLX V5 fp64 vs NumPy V5 fp64, N=8, post-init:

| span | max dtheta | RMS | max step / lane | pass 1e-9 |
|---|---|---|---|---|
| 0–300 | 9.13e-14° | 3.11e-14° | 201 / 5 | yes |
| 0–3000 | 1.82e-13° | 5.39e-14° | 1310 / 2 | yes |
| 0–20000 | **1.54e-12°** | 1.12e-13° | 13190 / 3 | yes |

No lane crosses 1e-9, 1e-4 or the 2.427e-4 gate at any span; the first
1e-12 crossing is at step 9983–13190 (peak 1.5e-12), 650× below the gate.
Per-quantity at step 19999 (rel): P_pre 9.2e-15, L 1.0e-14, S0 4.4e-15,
S 3.7e-15, K 3.7e-15, P_upd 3.2e-14, q_upd 1.3e-15, P_post 1.1e-14,
q_post 1.2e-15, zbar 6.9e-12 (abs 2.1e-15), b_upd 3.5e-11 (abs 5.7e-15),
bst_upd 6.4e-10 (abs 7.3e-15). The 1e-11..1e-10 relative entries are
absolute fp64 floor of small quantities, not drift.

The 20000-step run includes the 2625 s branch event (~step 13150); the peak
1.54e-12° is at 13190, i.e. the ports now agree through the event.

## fp32 matrix (reference = MLX V5 fp64)

> Superseded by `F_fp32_validation.md`: the NumPy fp32 row below is a hybrid
> (fp64 weights/accumulators), not a true-fp32 test. F has the revised matrix
> with a strict all-fp32 NumPy row.

Rows are the three fp32 paths, N=8, post-init, spans 300/3000/20000. Each
run its own process; guard asserted. `v5_fp32_matrix.json`.

| row | 0–300 max / RMS | 0–3000 max / RMS | 0–20000 max / RMS | first 2.427e-4 crossing over 0–20000 (per lane) |
|---|---|---|---|---|
| MLX V5 fp32 CPU | 9.40e-5 / 2.49e-5° | 2.50e-3 / 6.93e-4° | **18.76 / 5.41°** | 970, 836, 695, 1195, 951, 651, 1017, 2267 |
| MLX V5 fp32 GPU | 8.68e-5 / 2.48e-5° | 2.60e-3 / 7.09e-4° | **23.72 / 6.80°** | 970, 2211, 694, 1138, 1018, 651, 951, 1338 |
| NumPy V5 fp32 (state fp32, weights fp64) | 9.07e-6 / 3.18e-6° | 1.78e-5 / 3.56e-6° | **2.43e-5 / 3.86e-6°** | none |

At 300 steps both MLX fp32 paths are below the 2.427e-4 gate but at about
0.4× of it; at 3000 they exceed it on all lanes; by 20000 they are 19–24°.
NumPy fp32 with the same equations and fp64 weights is clean to 2.4e-5° at
20000, so the remaining failure is the MLX fp32 code path (fp32 weights /
sigma construction / arithmetic), not fp32 per se. This matches the earlier
H2/H9 diagnosis and is the next blocker; no fix attempted in this pass.

## Tier 1 (default-off C++ per-step export)

Not built. Obstacle: the existing `record_filter_diag` path
(`sad_single_run.cpp:992-1033`) exports only post-update quantities of the
samples that reached the update (innovation 3, R 3, S 9, S_full 36, heads,
pre-update st_bias 6, qpred 4; NaN on coast/predict-only steps). A stage-swap
needs, per step, the update sigma (L 9x9, xs 19x9), all 19 residuals z, S0,
Pxz, K, dx, the pre-reset and post-reset state, the coast mask, and the
predict sigma/dnew/dmean/Pbar. That requires publishing ~2.7 kB/step from
`step_impl` through `QraUkfState`/`QraUkfOutput`, new buffers in
`sad_single_run` and `sad_mission_batch`, new pybind fields, and a rebuild
of the extension (CMake → `Python/env/bin/python3.11`). It touches the flight
header hot path (default-off, but still a rebuild and a full regression of
the C++ mission). Deferred; the reset/coast conventions above were settled
by reading `sad_qraukf.cpp` directly.

## Artifacts

Scripts: `v5_lane_guard.py`, `v5_step_probe.py`, `v5_step1_compare.py`,
`v5_stage_swap.py`, `v5_culprit_values.py`, `v5_state_carry.py`,
`v5_gate_run.py`, `v5_gate_compare.py`, `v5_fp32_matrix.py`.
Results: `v5_step1_buggy.json` (pre-fix), `v5_step1_fixed.json`,
`v5_stage_swap.json` (lane 1/147), `v5_stage_swap_l0.json` (lane 0/148),
`v5_stage_swap_u1.json` (update control), `v5_culprit_values.json`,
`v5_state_carry.json`, `v5_gate_p_300/3000/20000.json`, `v5_fp32_matrix.json`.
Data: `data/probe_np64.npz`, `data/probe_mx64.npz`,
`data/gate_{np64,mx64,mx32_cpu,mx32_gpu,np32}_20000.npz`.