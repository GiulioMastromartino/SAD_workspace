# Phase C0 — fp32 gross-failure isolation (QRAUKF primary, decimated mission)

Branch `feasibility/filter-fp32`, base `6596100d`, previous commit `6ed8575e`.
Date 2026-11-30. All C0 runs are eager (`compile_step=False`); no `mx.compile`
on the 9×9 graph. Every run below is under `timeout`.

**Stop rule applied:** C0 isolated the first failing quantity to the
covariance/Cholesky/sigma-point path, so I stopped here and did **not** run
C1–C6 or Phase D. The C1–C6 confirmation/ablation is the next step and needs
your go-ahead.

---

## 0. Reference, data, and the decimated-path caveat

* Reference: C++ primary QRAUKF, `est_bank_n=1`, `est_decimate=1`, target
  mission, same seed/lane, `record_history=1`. The primary 9-state filter only.
* Port reference: NumPy/MLX `QraBatch`; fp64 on CPU, fp32 on GPU/CPU. Angles
  are computed in fp64 from quaternions cast up, using
  `q_rel = q_a ⊗ conj(q_b)`, `angle = 2 atan2(|vec|, |w|)` (new
  `dtheta_rel_deg`); **not** `2 acos(dot)`. The old metric was used nowhere in
  the C0 numbers below.
* Mission decimated path: 57,186 control steps, 11,430 s, filter at 5 Hz,
  primary only.
* **Decimated vs production C++ (decision 5):** C++ `est_decimate=1` q̂ vs
  C++ `est_decimate=0` q̂, N=2, 57,186 valid steps, same seeds:
  **0.03139° max, 0.005221° RMS**. This is not a floor match; the decimated
  path is a distinct measurement realization. I therefore use the **C++
  decimated** filter as the Phase C reference and report the production
  difference explicitly. Phase E must use the production path (57,838 filter
  calls); the 652 substeps (1.13%) are not represented in the 5 Hz history.
* Data are ignored by `feasibility/mlx_hybrid/filter_fp32/.gitignore` (`data/`);
  the 1 GB Phase-A lane data remain untracked. Checksums in §7.

## 1. sigma_trk and gates (decision 1)

Computed definition: 3D RMS of the C++ fp64 primary q̂ error to plant truth,
after convergence (`t >= 30 s`), valid samples, all N=8 lanes:

| quantity | what vs what | precision | N / span | value |
|---|---|---|---|---|
| sigma_trk | C++ q̂ vs plant truth, 3D RMS, t≥30 s | C++ fp64 | 8 lanes, 430,539 valid lane-times | **0.004854°** |
| target figure | unverified Phase B value | — | — | 0.0103° |
| ratio | computed / target | — | — | **0.471 (47%)** |
| max gate | 0.05 × computed sigma_trk | — | — | **2.427e-4°** |
| RMS gate | 0.02 × computed sigma_trk | — | — | **9.708e-5°** |

The 0.0103° figure is **not confirmed** (it is 2.12× the computed value), so
per decision 1 I used the computed 0.004854° and these tighter gates. The N=2
value is 0.004683°, consistent. This flag matters for every pass/fail below.

## 2. C0a — every control step, before/at/after first valid

Run: fp32 GPU (`mx.float32`, MLX Metal), N=2, 57,186 steps, 11,430 s,
eager; comparison fp32 q̂ vs C++ fp64 q̂, same lane/time, angle in fp64.

| quantity | value |
|---|---|
| valid-frame error | **179.998° max, 90.783° RMS** (gate 2.427e-4 / 9.708e-5) |
| first over gate, all steps | step 0, t=0.1 s (pre-valid) |
| pre-valid max | 95.2° (lane 0) / 95.3° (lane 1) |
| first fp32-specific over gate after init | **146 / 145**, t=22.5 / 22.3 s, 0.02235° |
| first update after init | 147 / 146, t=22.7 s |
| q0 norms, port vs C++ | 1.0 / 1.0 |
| q0 dot, port vs C++ | 0.99999999 / 0.99999999 |
| non-finite steps | 0 |

The pre-valid 95° is **not a precision failure**: the fp64 port has the same
pre-valid difference (95.34° at the same steps) and matches C++ to 0.000000°
at the first valid. The C++ q̂ is propagated before the first valid at the
filter subrate; the decimated port has only the 5 Hz sampled ω and holds q at
identity until init. The first-valid q initialization is correct in fp64
(q0 norms/dot above). I tested publishing the predicted q before init (q_out);
it over-rotated to 158° because the 5 Hz ω sample cannot reproduce the
subrate propagation, so the experiment was reverted. **The first fp32-only
failure is at the init+predict step 146 (0.022°) and the first update 147.**

## 3. C0b — open-loop fp32 propagation, full production horizon

Run: NumPy fp32 open loop vs NumPy fp64 open loop, N=8, 57,186 control steps
from each lane's C++ q̂ at the first valid, b=0, no updates. (The full
production filter path is 57,838 substeps; 57,186 is the 5 Hz control history,
the 652 missing substeps are stated above. The C++ filter q̂ includes updates,
so it is not an open-loop reference; the open-loop comparison is fp32 vs fp64.)

| quantity | value |
|---|---|
| fp32 vs fp64 open loop | **0.003911° max, 0.002461° RMS** |
| gate | 2.427e-4° max / 9.708e-5° RMS |
| ratio | 16.1× max, 25.4× RMS |
| first over gate | lanes at **111.9–236.7 s** (steps 593–1217); all 8 lanes |
| wall | 3.49 s fp32 / 2.73 s fp64 (NumPy, N=8) |

**H7 (attitude storage/propagation) confirmed:** fp32 alone fails the gate on
every lane in ~2–4 minutes, long before the full mission. This is a real
gate-level contributor and requires V0b (reference-relative or hi/lo
quaternion) or the V5 error-state reset for the final solution.

## 4. C0c — single-step forensic at the first update

Lane 0, first update step 147 (t=22.7 s; first valid 146). State at 146, then
the measurement-update math in fp64 CPU and fp32 GPU. Relative difference
`||a32−a64||/||a64||`, in reporting order:

| quantity | rel. diff fp32 vs fp64 | note |
|---|---|---|
| q_pre (angle) | 1.95e-4 (0.02235°) | below 1e-3 |
| **P_pre** | **3.999** | **first >1e-3** |
| Cholesky L | 1.066 | already 107% |
| sigma spread | 1.066 | already 107% |
| z | 5.773 | |
| zbar | 14.87 | |
| S0 | 41.85 | |
| S | 34.81 | |
| Seff | 34.81 | |
| K | 0.7805 | |
| dx | 5.272 | |
| P_upd | 2.961 | |
| **q_upd** | **7.35e-5** (angle 0.00842°) | **the q update itself is fine** |

| diagnostic | fp64 | fp32 |
|---|---|---|
| cond(S) | 1.000 | **61.27** |
| L diag (att 3) | 2.065e-4 each | 2.293e-4, 2.752e-4, 3.979e-4 |
| P_upd diag (att 3) | — | 3.149e-8, 4.234e-8, 2.550e-8 |

**The first failing quantity is the pre-update covariance P_pre (4.0×); the
Cholesky factor and sigma spread are already 1.07× wrong, while the q update
is correct to 7.35e-5 relative (0.0084°).** The filter does not fail because
the update mean is wrong; it fails because the covariance/Cholesky/sigma path
is corrupted, which then feeds the next predict. This confirms H1 and H2 and
rejects H3 as the sole cause.

## 5. C0d — sigma-point / weight / fp32-spacing numbers

Target config: α=0.006819, β=2, κ=0, λ=−8.99958, c=4.185e-4,
√c=0.02046, wM0=−21504.717, wC0=−21501.717, w_i=1194.762, γ=208.124.

| quantity | value |
|---|---|
| P0 1σ (att, bias, st) | 1.0e-4, 1.0e-4, 4.848e-5 |
| sigma displacement √c·σ (rad) | 2.046e-6, 2.046e-6, 9.918e-7 |
| quaternion component displacement (rad) | 1.023e-6, 1.023e-6, 4.959e-7 |
| fp32 spacing near 1 | 5.960e-8 |
| quantization per sigma point | **5.83%, 5.83%, 12.02%** |
| weights | 1194.8 (i>0), −21504.7 (wM0) |

γ=208.12 is the process-noise scale, not the sigma spread; the sigma uses
√c=0.02046. The two are different scales. The per-sigma-point quantization
(5.8–12%) is then amplified by the ~1.2e3/2.15e4 weights. H2 is confirmed as
a contributing mechanism; C1 will isolate it by quantizing only the quaternion
sigma components.

## 6. C0e — V1b re-centered weighted sums

V1b: `x̄ = x0 + Σ w_i (x_i − x0)`, covariance from the same deviations, for
both the update mean and the time-update tangent mean. In fp64 this is an
algebraic identity.

| run | comparison | precision / N / span | result |
|---|---|---|---|
| V1b fp32 GPU | fp32 q̂ vs C++ q̂, valid | fp32 GPU, N=2, 57,186 steps (11,430 s) | **179.998° max, 97.154° RMS**; first after init 146/145 |
| V1b fp32 CPU | fp32 q̂ vs C++ q̂, valid | fp32 CPU, N=2, first 300 steps (t≤53.1 s) | **0.09394° max, 0.04535° RMS**; first after init 146/145 |
| V1b fp64 vs standard | fp64 q̂ vs C++ q̂, valid | fp64 CPU, N=2, first 300 steps | max 1.653376e-5° vs 1.653378e-5°; RMS 4.037011e-6° vs 4.037010e-6°; **difference 2e-11°** |

The re-centering is exact in fp64 but does **not** fix fp32: H3 (huge
cancelling weights alone) is rejected as the cause. The P/Cholesky/sigma path
is unchanged by re-centering the mean. The CPU full mission was not run (the
first 300 steps already fail; the GPU full run is the full-horizon result).

## 7. C0 table

Gate for all rows: max ≤ 2.427e-4°, RMS ≤ 9.708e-5° (N=8 computed σ_trk =
0.004854°). The C0a/C0e runs use the same N=2/N=8 computed σ within 3.5%;
the 4-digit gate difference does not change any pass/fail.

| Run | what vs what | precision | N / span | max, RMS | First > gate | cond(S) | PD/rank/nonfinite | Lanes fail | Hypothesis |
|---|---|---|---|---|---|---|---|---|---|
| V0 fp32 GPU | q̂ vs C++ q̂ | fp32 GPU / C++ fp64 | 2 / 57,186 (11,430 s) | **179.998°, 90.783°** | all step 0 pre-valid; fp32-specific 146/145 | 61.27 at first update | 0 nonfinite; L diag >0 | 2/2 | H1, H2, H7 |
| V1b fp32 GPU | q̂ vs C++ q̂ | fp32 GPU / C++ fp64 | 2 / 57,186 | **179.998°, 97.154°** | 146/145 | 61.27 (P path unchanged) | 0 nonfinite | 2/2 | H3 rejected |
| V1b fp32 CPU | q̂ vs C++ q̂ | fp32 CPU / C++ fp64 | 2 / first 300 (≤53.1 s) | **0.09394°, 0.04535°** | 146/145 | — | 0 nonfinite | 2/2 | H3 rejected |
| open loop fp32 | fp32 vs fp64 propagation | fp32 / fp64 NumPy | 8 / 57,186 (11,430 s) | **0.003911°, 0.002461°** | 111.9–236.7 s; 8/8 | n/a | no | 8/8 | H7 confirmed |
| V1b fp64 | q̂ vs C++ q̂ (vs standard) | fp64 CPU | 2 / first 300 | 1.653e-5°, 4.037e-6°; diff 2e-11° | none | n/a | no | 0/2 | identity proved |
| C0c forensic | P_pre, L, σ-spread, q_upd | fp64 CPU vs fp32 GPU | 1 / step 147 | P_pre 4.0×; L 1.07×; q_upd 7.35e-5 | P_pre first | 61.27 vs 1.000 | L diag >0 | lane 0 | H1, H2 |

Hypothesis status:

| H | Status | Evidence |
|---|---|---|
| H1 P/Cholesky conditioning | **confirmed** | P_pre 4.0×, L 1.07×, cond(S) 61.27 vs 1.000, P_upd 2.96× at the first update |
| H2 sigma-point quaternion quantization + huge weights | **confirmed contributing** | σ-spread 1.07×, per-point quantization 5.83%/12.02%, weights 1.2e3/2.15e4; C1 ablation pending |
| H3 huge cancelling weights alone | **rejected as sole cause** | V1b exact in fp64 (2e-11°) but fp32 still 180°; q_upd fine |
| H4 Q/R adaptation | n/a | target `qraukf_adapt=False` |
| H5 nondimensionalization | untested | C5 |
| H6 λ/w0 analytic | not a separate cause | w0=−21504.7; V1b covers the mean; C6 |
| H7 attitude storage/propagation | **confirmed** | open loop 0.003911° max; first over gate 111.9–236.7 s on 8/8 lanes; V0b/V5 needed |
| H8 pre-valid init/cadence | harness/cadence, not precision | fp64 port also 95° pre-valid; first-valid q matches C++ exactly in fp64 |

## 8. First-failure narrative

1. Pre-valid 95°: decimated port has only the 5 Hz sampled ω and holds q at
   identity until init; the C++ q̂ is propagated at the filter subrate. The
   fp64 port shows the same 95°; this is not fp32 and not the update.
2. First valid step 146: fp64 matches C++ to 0.000000°; fp32 q̂ is 0.02235°
   off after the init+predict.
3. First update 147: the q update is fine (0.00842°, relative 7.35e-5); the
   pre-update P is 4.0× wrong, the Cholesky/sigma spread 1.07× wrong,
   cond(S) 61.27 vs 1.000.
4. The corrupted P feeds the next predict; the q error then grows and the
   full run reaches 180°. The update mean is not the failure; the
   covariance/Cholesky/sigma path is.
5. Separately, open-loop fp32 propagation fails the gate on all 8 lanes by
   111.9–236.7 s, so even a perfect update path will need V0b/V5 for the
   final gate.

## 9. Additive changes (C0)

C++ simulation: **none in C0.** The branch already uses the additive,
`record_history`-gated exports from the earlier Phase A/B work
(`sad_single_run.cpp`: `hist_q_meas`, `hist_q_bank`, `hist_st_fresh`,
`hist_st_sigma`, `hist_qhat`, `hist_q`, `hist_omega_imu`; `est_bank_n=1`,
`est_decimate`; `q_valid=valid && fresh`; `meas_sigma`). No default behavior
changed; no `formulation` switch was needed or used; no C++ regression test
was changed. The `formulation` switch remains for Phase D.

Feasibility code:

* new `mission_lanes.py` — per-lane decimated/production mission streams,
  seeds 7100+i, primary only, cached under `data/` (gitignored).
* new `phase_c0.py` — C0a/C0b/C0d/C0e runner; writes `phase_c0.json`.
* new `phase_c0_forensic.py` — C0c single-step forensic; writes
  `phase_c0_forensic.json`.
* `lanes_mlx.py`: added optional per-lane `dt_arr`; existing scalar-`dt`
  path unchanged.
* `phase2_mlx.py`: added `dtheta_rel_deg` (new, fp64 atan2 metric);
  added `QraBatch(recenter=False)` (default off; fp64 identity; fp64 port
  vs standard 2e-11° on 300 steps). `dtheta_deg` unchanged; the pre-init
  `q_out` experiment was reverted; default `QraBatch` behavior unchanged.

## 10. Data, regeneration, checksums

Regeneration:

```bash
cd /Users/giuliomastromartino/Documents/Polimi/MAGISTRALE/SAD/Project
PYTHONPATH=. ./Python/env/bin/python feasibility/mlx_hybrid/filter_fp32/mission_lanes.py --n 2 --decimate 1 --force
PYTHONPATH=. ./Python/env/bin/python feasibility/mlx_hybrid/filter_fp32/mission_lanes.py --n 2 --decimate 0 --force
PYTHONPATH=. ./Python/env/bin/python feasibility/mlx_hybrid/filter_fp32/mission_lanes.py --n 8 --decimate 1 --force
```

Seeds 7100..7107; `target_bp(history=True)`; `est_qraukf=True`,
`est_bank_n=1`, `est_decimate` as above, `qraukf_adapt=False`.

SHA-256:

| file | sha256 |
|---|---|
| mission_N2_dec1.npz | d4a7497fcd93545f57c30c37ff38a4a43b75dfef7809f3aebf3883cbf48e0183 |
| mission_N2_dec0.npz | 71a5625caf20cea19ed389d289b1a836e5289bbacefb1472538b1808b29ba393 |
| mission_N8_dec1.npz | 0fac926998d4d9a091cefea6e72e76888d9eb392384dcaed45015dab93df55d2 |
| lanes_N2_T600.npz | 58289ee1ce6c5fbf29a895736ab21aa570f575c2b15b314edd9ac5ae683cb0d5 |
| lanes_N8_T600.npz | 9b8406142ce868fee246375f9404b70c9ee383b0070ed67bad18c1553f4cecac |
| lanes_N64_T600.npz | 89bebcd01602ecbdbf259b84ffbad6e7c1cedb9b90847e019c7e0c43e3f64c04 |
| lanes_N1024_T600.npz | b4cbbac55e450aab51419d24aff6177245180fd24781082a48befee08ea053f8 |

All under `feasibility/mlx_hybrid/filter_fp32/data/` and ignored by the local
`.gitignore` (`data/`).

## 11. Stopped here

Per the stop rule, I am not starting C1–C6 or Phase D. The C0 result points to
the covariance/Cholesky/sigma-point path (H1/H2), with H3 rejected and H7
confirmed. The next planned sequence, if you approve, is:

1. C1 quantize only the quaternion sigma components; C2 fp32 P/Cholesky;
   C3 fp32 weighted covariance/S; C5 nondimensionalization; C7 CPU-vs-GPU.
2. Add the decision-2 metrics for the Phase C table: fp32 vs C++ error to
   plant truth (2% RMS/p99), and accept/reject discordance for the 5σ hard
   gate, 3σ bias gate, and Huber weight.
3. Then V0b/V5 and the Phase D candidate. No Phase D before your approval of
   the Phase C table.