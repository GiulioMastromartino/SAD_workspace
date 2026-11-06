# Plan: QRAUKF IMU variant debug, adaptation decoupling, and report fixes

## Goal

Diagnose why the IMU variant achieves 53″ track RMS when theory says ~1–2″, decouple R and Q adaptation so model error no longer inflates the bias channel, fix Hybrid variant structure (9-state Gauss-Markov or drop), and correct the report inconsistencies identified in code review. The end state is a trustworthy baseline (IMU + tracker near the noise floor) plus an honest report.

## Context

The project is a spacecraft attitude estimation/simulation kernel (C++ core + Python bindings + optimization layer). The QRAUKF (quaternion robust adaptive UKF) runs in three variants: IMU (tracker + IMU), Actuator (tracker only, rate from torque command), Hybrid (tracker + IMU + torque model). A CMA-ES offline tuner and an online CMA-ES loop (QRAUKF-002) tune filter parameters. A Monte Carlo campaign (N=1000, seed=100042) compares offline vs online QRAUKF. Full PREFIRE-like disturbance preset (all five sources: gravity gradient, drag, magnetic, third-body, SRP) was recently enabled.

Key finding from code review: the IMU variant's 53″ track RMS is **not** gyro-noise limited. Correcting the ARW unit error gives theoretical steady state ~1–2″; 53″ ≈ pure ARW integration after ~35 s, meaning the tracker barely corrects the filter. Something in the update chain (R adaptation, Huber, q-factor, gate rejection, or model-sim mismatch) is suppressing tracker influence.

## Confirmed design decisions

1. **IMU variant is the baseline.** It integrates measured rate directly (no torque model), so it is not exposed to the τ_cmd-only mismatch that breaks Actuator/Hybrid. It is the right architecture to fix first.
2. **Hybrid variant is problematic.** Its second state conflates gyro bias and rate error (different dynamics), and ω_nom integrates τ_cmd in open loop with no reset. Recommended: drop Hybrid or reposition as gyro-outage fallback only. Replace with 9-state [δθ, b_gyro, d] Gauss-Markov only if gyro-outage operation is required.
3. **R and Q adaptation are coupled and masking model error.** R-adaptation (`rdiag ← (1−ρ)rdiag + ρ(z̄⊙z̄ + diag(S0))`) puts process-model error into R. q-factor ← NIS/3 scales both P_att and P_slow, leaking attitude error into bias process noise. NIS ≈ 3 by construction, so guardrails never fire.
4. **Tracker latency is not modeled** in `sensors.py` — both Basilisk and Terma T1 models return the quaternion at the update epoch with no timestamp offset. Latency drops off the suspect list.
5. **Fig. 5 likely plots degrees labeled as arcsec.** 21.7″ RMS = 6e-3°, matching curve scale; 0.72″ floor line on arcsec scale is mismatched. Same likely for Fig. 6 IMU track CDF.
6. **Disturbance preset must be stated explicitly** — PREFIRE-like (gravity gradient, drag, magnetic dipole, third-body Sun/Moon, solar radiation pressure), all five enabled.
7. **Report fixes:** Actuator best-run discrepancy (34.88″ vs 33.58″), Figures 6–9 relabeled as legacy, Fig. 1 schematic aligned with NLL objective (`log det S + zᵀS⁻¹z`).

## Open questions (ask user before finalizing)

### Q1: Hybrid variant fate — RESOLVED
**Decision:** Keep Hybrid stale. No drop, no 9-state implementation. Hybrid variant is left as-is; Task 7 is removed from scope.

### Q2: Scope of C++ adaptation decoupling — RESOLVED
**Decision:** Implement R-only adaptation + fixed-Q decoupling in C++ now (Tasks 5–6 in scope).

### Q3: Online tuning scope — RESOLVED
**Decision:** Defer online tuning changes until the offline IMU baseline is fixed. QRAUKF-002 online changes remain out of scope for this plan.

## Confirmed facts from source (read-only verification)

- `cpp/simulation/sad_single_run.cpp:1039`: whole-mission residual recording was gated to Track phase; now records detumble+slew+track (whole mission).
- `cpp/estimation/sad_qraukf.cpp:350-362`: R-adaptation only when `w > 0.999` and not bias-gated; q-factor ← NIS/3 scales both channels.
- `cpp/estimation/sad_qraukf.h:82-86`: adaptation clamps r_min=1e-10, r_max=1e-4, q_factor_min=0.1, q_factor_max=10.0.
- `cpp/estimation/sad_qraukf.cpp:479`: ω_nom integrates `u.torque_cmd` only (commanded torque, not applied + disturbance).
- `Python/SAD_Project/core/sensors.py`: tracker models return exact quaternion at update epoch, no latency. IMU `safran_imu_measure` uses `SAFRAN_GYRO_ARW/np.sqrt(dt)` per-sample noise (correct for ARW).
- `Python/SAD_Project/core/config.py`: SAFRAN_GYRO_ARW = 4.36e-5 rad/√s; TERMA_STAR_SIGMA_STATIC = 3.5e-6 rad (~0.72″); TERMA_STAR_DROPOUT = 0.0.
- STIM277H ARW = 0.15°/√hr = 4.36e-5 rad/√s. Per-step angle noise = ARW·√dt = 1.38e-5 rad ≈ 2.8″ at dt=0.1s.
- Theoretical steady state: scalar P² + qP − qR = 0 with q=(2.8″)², R=(0.72″)² → σ≈0.7″/axis, ~1.2″ RMS 3-axis.
- 53″ ≈ pure ARW drift for ~35 s → tracker barely correcting.
- Report PDF: `Report/full_disturbance.pdf`, source: `Report/full_disturbance.tex`.
- MC artifact: `Python/SAD_Project/results_opt/qraukf_result_imu_pergenseed_online_N1000.json`.

## Implementation plan (ordered tasks)

### Phase 1: IMU baseline diagnosis (offline, no disturbances or gravity-gradient-only)

**Task 1 — Bare-bones IMU run.** Disable R-adaptation, qfactor adaptation, and Huber in QRAUKF. Use datasheet R (TERMA_STAR_SIGMA_STATIC²) and Q from STIM277H spec (ARW, bias walk). Run MC N=100 with no disturbances. Expected: track RMS ~1–2″.
- File: `cpp/estimation/sad_qraukf.cpp` (adaptation on/off via params), `Python/SAD_Project/optimization/qraukf_params.py` (default Q values)
- Success criterion: track RMS p50 < 5″

**Task 2 — Bisect by re-enabling features.** Re-enable R-adaptation only, then qfactor only, then Huber only, each with N=100 MC. Identify which feature causes the jump to 53″.
- File: `cpp/estimation/sad_qraukf.cpp` adaptation blocks
- Success criterion: identify culprit feature

**Task 3 — Log R_eff, Huber weight, gate rejections, coast count.** Add logging to QRAUKF output: adapted `r_diag`, Huber `w`, hard-gate rejections, coast steps. Log fraction of updates with w < 1.
- File: `cpp/estimation/sad_qraukf.h` (QraUkfOutput fields), `cpp/estimation/sad_qraukf.cpp` (logging)
- Success criterion: diagnostic data available for N=100 runs

**Task 4 — Compare innovation to prediction.** Log innovation std per run; compare to √(P⁻ + R) ≈ 3″ expected. If tens of arcseconds, propagation model disagrees with sim.
- File: `cpp/estimation/sad_qraukf.cpp` (innovation logging), analysis script
- Success criterion: innovation std measured and compared

### Phase 2: Adaptation decoupling (conditional on Task 1-4 findings)

**Task 5 — Decouple R and Q.** Adapt R only (slow, tight clamps around datasheet value). Fix Q from gyro spec using Farrenkopf form (σ_v, σ_u), with CMA-ES tuning only bounded scale factors (not free R/Q).
- File: `cpp/estimation/sad_qraukf.cpp` (remove q-factor cross-channel scaling), `cpp/estimation/sad_qraukf.h` (parameter clamps)
- Success criterion: R stays near datasheet value, Q fixed, innovation whiteness passes

**Task 6 — Verify with NEES against truth.** Use NEES against truth plus innovation whiteness for consistency checks (not NIS alone).
- File: analysis script using `hist_nees`, `hist_nees_att` from MC results
- Success criterion: NEES within chi-square bounds, innovation white

### Phase 3: Hybrid variant — RESOLVED (kept stale)
**Hybrid variant kept as-is.** No drop, no 9-state implementation. Task 7 removed from scope; nothing to change in `cpp/estimation/sad_qraukf.{h,cpp}`, `qraukf_params.py`, or `qraukf_optimizer.py` for Hybrid.

### Phase 4: Report fixes

**Task 8 — Correct §3.5/3.7 disturbance preset statement.** Explicitly state PREFIRE-like preset, all five sources enabled. Fix τ_b = τ_cmd + τ_gg contradiction (legacy vs aggregator form).
- File: `Report/full_disturbance.tex` Section 3.x

**Task 9 — Fix Actuator best-run discrepancy.** Reconcile 34.88″ (5.2%, Table 6) vs 33.58″ (8.8%, §7.1). Use N=1000 whole-mission JSON as source of truth.
- File: `Report/full_disturbance.tex`

**Task 10 — Relabel Figures 6–9 as legacy.** State they are 200-run, different campaign, do not evidence Tables 2–5.
- File: `Report/full_disturbance.tex` figure captions

**Task 11 — Align Fig. 1 schematic with implemented NLL.** Schematic shows mean ‖z‖²_{S⁻¹}; implemented code computes `log det S + zᵀS⁻¹z`. Update schematic text.
- File: `Report/full_disturbance.tex` schematic description

**Task 12 — Fix Fig. 5/Fig. 6 units note.** Flag likely degrees-labeled-as-arcsec; add caption caveat.
- File: `Report/full_disturbance.tex` figure captions

### Phase 5: Validation

**Task 13 — Re-run N=1000 MC with fixed IMU baseline.** Confirm track RMS near 1–5″ (not 53″) with all five disturbances active (or gravity-gradient-only if disturbances still overwhelm).
- File: `Python/SAD_Project/optimization/qraukf_optimizer_fulldist.py` or direct `run_mission_batch`
- Success criterion: track RMS p50 < 10″ with all disturbances (or clear path to it)

**Task 14 — Compile report.** Run `tectonic full_disturbance.tex`. Verify PDF generates without errors.
- File: `Report/full_disturbance.tex` → `Report/full_disturbance.pdf`

## Files affected

### Source (C++ / Python)
- `Python/SAD_Project/optimization/qraukf_optimizer_fulldist.py` — may need Q fixes
- `Python/SAD_Project/optimization/qraukf_params.py` — Q defaults, variant spaces
- `Python/SAD_Project/optimization/qraukf_optimizer.py` — apply_theta (if Hybrid changes)
- `cpp/estimation/sad_qraukf.h` — QraUkfOutput logging fields, parameter clamps
- `cpp/estimation/sad_qraukf.cpp` — adaptation decoupling (R-only, fixed-Q), logging, innovation output
- `cpp/simulation/sad_single_run.cpp` — if estimator-in-loop changes needed

### Report
- `Report/full_disturbance.tex` — §3.5 preset statement, Task 8–12 fixes, Task 14 compile

### Data / artifacts
- `Python/SAD_Project/results_opt/` — new MC validation JSONs
- `Report/full_disturbance.pdf` — recompiled report

## Risks & mitigations

- **Bare-bones run still >5″:** The culprit may be in the sim (gyro double-scaling, dt mismatch) not the filter. Mitigation: Task 4 checks sim gyro noise generation; Task 5 checks innovation vs prediction.
- **Hybrid kept stale:** No filter variant changes needed; no risk from Task 7.
- **All five disturbances still overwhelm even after fix:** The filter has no disturbance torque terms in its process model. Mitigation: if offline baseline can't reach <10″ with all disturbances, the correct fix is disturbance feedforward (add torque model to QRAUKF), which is out of scope for this plan.

## Validation plan

- Task 1: bare-bones IMU MC N=100 → track RMS p50 < 5″
- Task 2: bisect identifies culprit feature
- Task 3: diagnostic logs confirm R_eff/Huber/gate behavior
- Task 5: R stays near datasheet (3.5e-6 rad), Q fixed, innovation white
- Task 6: NEES within chi-square bounds
- Task 13: N=1000 MC with fixed baseline → track RMS p50 < 10″ (or documented path)
- Task 14: `tectonic full_disturbance.tex` compiles, PDF at `Report/full_disturbance.pdf`

## Out of scope

- Online QRAUKF-002 tuning changes (deferred until offline baseline fixed — see Q3)
- Disturbance feedforward / adding torque model to QRAUKF process model (may be needed if baseline can't reach <10″ with all disturbances — separate plan)
- MLX batch rewrite (separate plan: `1793871745994-mlx-batch-plan.md`)
- Disturbing-torque comparison script (separate plan: `1793207311075-disturbing-torques-basilisk-plan.md`)

## Open questions — None

Q1 (Hybrid kept stale), Q2 (decoupling implemented now), Q3 (online tuning deferred) are all resolved. No remaining open questions.