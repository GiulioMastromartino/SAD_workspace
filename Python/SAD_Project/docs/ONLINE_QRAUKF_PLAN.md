# Plan — leveraging `est_kernel_optimizer.py` for on-line QRAUKF tuning

Companion to `docs/online_qraukf_proposal.tex` (QRAUKF-002).

Status: **proposed**. No code changed yet; this document is the execution plan.

> **Update (implementation).** All six work packages are implemented. The
> plan's design survived two findings that changed it: the on-line objective
> had to become the innovation **negative log-likelihood** (mean NIS is
> degenerate), and the replay buffer needed the tracker sigma. See §10 for the
> results, the amendments, and the acceptance numbers.

---

## 1. What `est_kernel_optimizer.py` actually is

It is an **off-line, batch, truth-scored CMA-ES driver**. Everything it does
assumes a whole mission run exists up front:

| Property | Where | Consequence for on-line use |
|---|---|---|
| Scores **truth-referenced** attitude RMS (`track`, `settle`, `both`) | `evaluate_kernel` (`est_kernel_optimizer.py:177-203`) | On board there is no truth. The score cannot be the on-line objective. |
| Calls the kernel **once per candidate, whole run** (`t_end`, default 600 s) | `evaluate_kernel:188` | No way to score a horizon, or to change θ mid-run. |
| CMA-ES in **log space**, bounds from `qraukf_params.space()` | `main:240-241`, `261-269` | Reusable as-is for the on-line search kernel. |
| Common random numbers + `WhiteGaussianNoise` | `main:248`, `277` | CRN is a *bench* device; on-line there is one stream, not N. |
| Held-out validation on fresh seeds | `_validate:206-216`, `main:300-307` | Reusable as the acceptance test for the on-line loop. |
| Reports NIS/NEES but **deliberately excludes them from the cost** | docstring `:20-23` | The proposal makes an innovation statistic *the* objective. This inversion is the central design tension. |
| Hard gate `EST_MAX_ERR_DEG = 1.0` → cost 50.0 | `:201-202` | Truth-dependent; **not implementable on board**. |

So the honest framing is:

> `est_kernel_optimizer.py` is not the on-line optimizer. It is the
> **calibration and acceptance rig** that makes the on-line optimizer
> trustworthy, because it is the only place in the codebase where the
> innovation-based proxy and the true attitude RMS are available
> *simultaneously, on the same run*.

That framing drives the whole plan.

---

## 2. Five gaps between the proposal and the code

These are blockers, not polish. Each is fixed by a work package in §4.

### G1 — The kernel cannot model a horizon, or a parameter change mid-run

`run_estimator_kernel` builds the filter once (`sad_est_kernel.cpp:302`) and
runs `k = 0 … nsteps` with a fixed `BatchParams`. There is no `t_start`, no
segment boundary, no way to reload θ while keeping filter state.

The proposal's core mechanism — "the optimizer is relaunched from the best
point at the horizon boundary" (§3.4) — has **no representation in the
kernel**. A relaunch that resets the filter would be a different experiment
(warm start vs. cold start).

### G2 — The innovation vector and `R̂` are not exposed

The filter computes both, then throws them away:

- `innov = zbar` and `S` are local to the update (`sad_qraukf.cpp:235-255`);
- only the scalar `nis_raw = innov' S⁻¹ innov` is stored (`:255-257`, `sad_qraukf.h:120`);
- the adapted measurement covariance lives in `QraUkfState::r_diag` (`sad_qraukf.h:112`), but is **not** in `QraUkfOutput` (`:158-169`) and not in the kernel history.

`EstimatorKernelResult` records `hist_nis` only (`sad_est_kernel.h:125`).
The proposal's objective `J = (1/M)Σ‖z_k‖²_{R̂⁻¹}` needs `z_k` (3-vector) and
`R̂_k` (3-vector diagonal). Neither is reachable from Python today.

### G3 — The proposal's objective normalizes by the wrong matrix

Proposal §3.3:

```
J(θ) = (1/M) Σ ‖z_k(θ)‖²_{R̂_k⁻¹} + λ‖Δθ‖²
```

The filter's own consistency statistic is `z' S⁻¹ z` with `S = P_zz + R`
(`sad_qraukf.cpp:242-255`). Normalizing by `R̂` alone discards the
sigma-point spread `P_zz` — which is exactly the quantity that `alpha` and
`gamma` control. Consequences:

- `J` and the NIS gate that the proposal uses as its **regime-change detector**
  measure different things. The gate can fire while `J` says "optimal", and
  vice versa.
- `J` is biased toward small `P_zz`, i.e. it rewards over-confident filters —
  the failure mode `EST_MAX_ERR_DEG` exists to prevent.

Must be resolved before any on-line code: either adopt `S⁻¹` (recommended, it
matches the gate) or keep `R⁻¹` and justify it. The plan measures both (§4, WP3).

### G4 — "Reuse the innovation stream" is not free

Proposal §3.3: *"Because the same innovation stream is reused, the on-line
objective is cheap to evaluate and does not require re-running the mission."*

Changing θ changes `z_k` (the prediction changes) **and** `R̂_k` (`rho` and
`delta` drive the adaptation, `sad_qraukf.cpp:341-348`). A cached `z` scored
against new θ is a frozen-innovation approximation whose bias is unquantified.

Two options, and the kernel can price the difference:

- **(a) frozen innovation** — O(1) memory, biased, cheap;
- **(b) horizon replay** — re-run the filter per candidate on the buffered
  inputs, unbiased, needs a buffer (§5 sizing).

Recommendation: implement (b), and use the kernel to *measure* (a)'s bias so
the choice is evidence-based rather than assumed.

### G5 — Two tuned parameters sit on their bounds, so "clamp to the off-line box" is unsafe

Measured with `qraukf_params.TUNED` against `qraukf_params.BOUNDS`:

| variant | parameter | tuned | position in log-box | note |
|---|---|---|---|---|
| imu | `delta` | 1.00066 | **0.000** | pinned at lb = 1.0 |
| imu | `alpha` | 0.005655 | **0.023** | effectively pinned at lb = 0.005 |
| actuator | `delta` | 1.00075 | **0.000** | pinned at lb = 1.0 |
| actuator | `q_obs` | 9.06e-7 | **0.989** | pinned at ub = 1e-6 |

The off-line search ran `delta` to the floor of its box and `alpha` to within
0.6 % of it. The proposal's safety argument — *"every candidate is clamped to
the same bounds the off-line CMA-ES used"* (§4) — therefore clamps the two
most sensitive robustness knobs **at the starting point**. An on-line search
launched at `sigma0 = 0.4` (a factor 1.49 per σ) would clamp on its first
downward step for `alpha`, and can only move `delta` upward.

Fix: the on-line search needs a **trust region around `TUNED`**, not the raw
off-line box (details in §4, WP4).

---

## 3. Measured budget (this is what makes the plan affordable)

Measured on this machine with the current build:

| quantity | measured |
|---|---|
| filter step | **1.6 µs** |
| one 600 s run @ 0.1 s (6000 steps) | **9.9 ms** |
| `N=20` runs, 600 s | 0.198 s |
| current full campaign (30 gen × 10 pop × 20 runs) | ~59 s |

Derived per horizon (`H = 10⁴` updates):

| item | value |
|---|---|
| one candidate replay | 16 ms |
| popsize 10 × 5 generations | 50 evals → **0.8 s** |
| horizon wall time @ 1 Hz | 10⁴ s ≈ 2.8 h |
| compute duty cycle | **≈ 0.008 %** |
| replay buffer, 12 doubles/step | **≈ 960 KB** |

Conclusion: **CPU is not the constraint — memory is.** That inverts the
proposal's open item 3 ("computational budget must be sized against the
on-board processor"): the thing to size is the input ring buffer, and it is
what decides between option (a) and (b) in G4.

---

## 4. Work packages

Sequenced so each one is independently testable. WP1–WP3 are the kernel
enabling work; WP4–WP5 are the on-line loop and its acceptance study.

### WP1 — Segmented kernel: let θ change at horizon boundaries

*Files:* `cpp/est_kernel/sad_est_kernel.{h,cpp}`, `cpp/python_bindings/pybind_module.cpp`

Add a segmented entry point that carries filter state across segments and
re-reads the filter parameters at each boundary:

```cpp
struct EstimatorKernelSegment {
    BatchParams bp;   // filter fields re-read at the segment start
    int n_steps;      // steps in this segment
};

void run_estimator_kernel_segmented(
    int N, unsigned seed,
    const std::vector<EstimatorKernelSegment>& segments,
    const EstimatorKernelOptions& opt,
    EstimatorKernelResult& out);
```

Implementation notes:

- Loop over segments, then steps; keep `q`, `qra`, `ukf`, `terma`, `safran`,
  accumulators **outside** the segment loop (they are per-run state).
- At a segment boundary copy the filter-tuning fields of `bp` into
  `QraUkfState::params` **without** touching `q`, `bias`, `P`, `r_diag`,
  `q_factor`, `coast_steps`. A cold re-init would be a different experiment.
- Keep the existing `run_estimator_kernel` as a thin wrapper with one segment,
  so all current callers and `tests/test_est_kernel.py` are untouched.

*Acceptance:* `segmented([{bp, nsteps}])` is bit-identical to
`run_estimator_kernel` with `t_end = nsteps*dt`; a two-segment run with
identical `bp` is also bit-identical.

### WP2 — Expose the innovation and the adapted `R̂`

*Files:* `cpp/estimation/sad_qraukf.{h,cpp}`, `cpp/est_kernel/sad_est_kernel.{h,cpp}`, bindings

- Add to `QraUkfState`: `Vec3 last_innov`, `Vec3 last_r_diag`, `Mat3 last_S`
  (or `Vec3 last_s_diag` if only the diagonal is needed — decide in WP3).
- Add to `QraUkfOutput`: `Vec3 innov`, `Vec3 r_diag`, `double nis`.
- Add to `EstimatorKernelResult`: `hist_innov` (3/sample), `hist_r_diag`
  (3/sample), populated under the existing `record_history` flag
  (`sad_est_kernel.cpp:478-502`).
- Populate only when `record_history` is set, so the hot path is unchanged.

*Acceptance:* `hist_innov` and `hist_r_diag` length match `hist_t`; recomputing
`z' S⁻¹ z` from `hist_innov`/`hist_r_diag` reproduces `hist_nis` to within
1e-9 on a seeded run.

### WP3 — Reconcile the objective, and emit (proxy, truth) pairs

*Files:* `optimization/est_kernel_optimizer.py`

This is the highest-value change in the plan, because it is what the kernel is
uniquely able to do.

1. Add `score='innov'` to `evaluate_kernel`, returning the proposal's `J`
   computed from `hist_innov` / `hist_r_diag` of a single recorded run.
2. Add `--proxy-norm {R,S}` so both normalizations of G3 are measurable.
3. Make the returned diagnostics carry **both** the proxy `J` and the
   truth-based `track/settle` RMS **from the same run**, and write both into
   the result JSON (`out['proxy']`).
4. Add `--proxy-only` mode: a fast run that skips held-out validation, for the
   correlation sweep.

Then a new small driver (or a `--corr-sweep` flag) samples ~200 θ in and around
the trust region, and reports the **Spearman rank correlation** between `J` and
the true `track+settle` RMS, for both normalizations.

*Acceptance:* a correlation table in `results_opt/online_proxy_corr.json` with
Spearman ρ per variant and per normalization.

**Decision gate D1.** If ρ(S⁻¹) < 0.6, the on-line loop as proposed is not
viable and should be demoted to adaptive-noise-only (`rho`, `delta`, `q_*`),
leaving `alpha`/`gamma` to the off-line campaign. This gate is deliberately
placed *before* WP4 so the expensive work is not done on an unvalidated proxy.

### WP4 — The on-line engine

*Files:* new `optimization/online_qraukf.py`, `optimization/qraukf_params.py`, `core/config.py`

```python
class OnlineCMAES:
    def __init__(self, variant='imu', start=None, sigma0=0.15, popsize=6,
                 horizon=10_000, nis_gate=16.27, nis_window=50,
                 trust_region=0.5, lam=0.1): ...
    def step(self, innov, r_diag, s_diag, dt) -> str | None:
        """Consume one fused update. Returns None, 'horizon' or 'nis_gate'."""
    def relaunch(self, reason): ...
    @property
    def best_theta(self): ...
```

Design points:

- **Log-space CMA-ES, same skeleton as `main:261-269`**, so the off-line and
  on-line searches are the same algorithm in the same coordinates. Reuse
  `qraukf_params.space()` for names/bounds.
- **Trust region instead of the raw box (fixes G5).** Build the on-line box as
  `[TUNED/κ, TUNED·κ] ∩ [lb, ub]` with `κ = 2` (configurable). This is the
  "safe region validated by the off-line search" that the proposal intends,
  and it is the only version of it that is not degenerate for `alpha`/`delta`.
- **`sigma0` shrinks on relaunch**: 0.4 on the first launch, 0.15 afterwards
  (proposal §3.4, "reduced initial sigma").
- **NIS gate**: sustained violation over `W = 50` consecutive fused updates
  → `relaunch('nis_gate')`. Use the filter's own `last_nis`, not a recomputed
  one, so the detector and the filter agree.
- **`J` uses `S⁻¹`** (pending D1), plus `λ‖Δθ‖²` with `Δθ` in log space.
- **Replay** (option b of G4) via a ring buffer of `(q_meas, omega_meas,
  tau, valid, dt)` sized `H`; falls back to frozen-innovation scoring when
  the buffer is disabled.
- **No import of the kernel.** This module is numpy + `cma` only. The kernel
  is the rig, not the runtime.

Config additions (`core/config.py`, next to `QRAUKF_ENABLED:141`):

```python
QRAUKF_ONLINE_OPT = False
QRAUKF_ONLINE_HORIZON = 10_000
QRAUKF_ONLINE_NIS_GATE = 16.27     # chi2(3, 0.999)
QRAUKF_ONLINE_NIS_WINDOW = 50
QRAUKF_ONLINE_SIGMA0 = 0.15
QRAUKF_ONLINE_TRUST_REGION = 2.0
```

`qraukf_params.py` gains `ONLINE_TUNED` (separate from `TUNED`, per proposal
§5) and `online_tuned_theta(variant)`.

*Acceptance:* unit tests in §6; no change to `QRAUKF_ENABLED` behaviour.

### WP5 — The acceptance study (where the kernel earns its place)

*Files:* new `optimization/online_qraukf_bench.py`, small additions to
`sad_est_kernel.cpp`

Add two scenario knobs to `EstimatorKernelOptions` so drift and anomalies can
be *emulated* with truth available:

```cpp
double st_sigma_drift = 1.0;   // tracker sigma multiplier at t_end, ramped
double anomaly_at_t = -1.0;    // inject a noise/bias step here
double anomaly_scale = 1.0;
```

Then the bench runs, on common random numbers:

1. **Static `TUNED`** (the QRAUKF-001 preset) — the reference.
2. **On-line loop**, replaying the same sensor stream, relaunching at horizon
   ends and on NIS-gate trips.
3. **Off-line oracle** — a full `est_kernel_optimizer` campaign on the drifted
   scenario, as the achievable ceiling.

Report, per proposal §6:

| criterion | measured as |
|---|---|
| settle under drift | on-line settle RMS vs static, ratio; target ≤ 1.10 |
| anomaly recovery | updates to return within 10 % of nominal settle |
| no regression (nominal) | on-line track RMS vs `TUNED`, target ≤ 1.10; max err < 1° |
| proxy fidelity | Spearman ρ from WP3, carried through |

The **off-line oracle** row is the addition that makes this a real study: it
separates "the on-line loop is badly tuned" from "the parameter set cannot do
better on this scenario".

*Acceptance:* `results_opt/online_bench_<variant>.json` with the three criteria
and the oracle gap, plus one figure per criterion.

### WP6 — Truth-free safety fallback (fixes the last part of G5 / proposal §4)

The proposal's fallback — *"if the estimate diverges (max attitude error above
1°) fall back to TUNED"* — cannot run on board. Replace with truth-free rules:

1. **Covariance consistency**: attitude NEES-proxy from the filter's own `P`
   vs. the innovation history (no truth needed).
2. **Sustained rejection**: `measurements_rejected / measurements_used` above a
   threshold over a window → revert.
3. **Gate persistence**: NIS-gate relaunches `K` times without improving `J`
   → revert to `TUNED` and disable on-line until re-enabled.

`EST_MAX_ERR_DEG` stays exactly where it is: an **off-line** acceptance gate in
`est_kernel_optimizer.py` and the bench. It is not an on-board check.

---

## 5. Sizing the horizon (proposal §3.2, with the arithmetic done)

The proposal sets `H = 10⁴` and calls it *"about one orbit at the 1 Hz track
rate"*. At 1 Hz, 10⁴ updates is 10⁴ s ≈ 2.8 h ≈ **1.9 LEO orbits** (period
≈ 5400 s), not one. Either `H ≈ 5400` for one orbit, or the text should say
"about two orbits". Minor, but it is the number the acceptance criteria are
keyed to, so fix it before the bench is run.

Recommendation: make `H` a bench *output*, not an input. WP5 sweeps
`H ∈ {2500, 5400, 10⁴, 2·10⁴}` and picks the smallest `H` that keeps the
settle-under-drift ratio ≤ 1.10. That is what "selected off line from campaign
data" (§3.2) should mean, and the kernel is fast enough to do the sweep
(4 values × 3 variants ≈ minutes).

---

## 6. Test plan

Extend `tests/test_est_kernel.py` (already has the right fixtures):

- `test_segmented_matches_single_segment` — WP1 bit-identity.
- `test_segment_boundary_keeps_filter_state` — `q`, `P`, `r_diag` continuous
  across a boundary; only `params` change.
- `test_innovation_history_reproduces_nis` — WP2, 1e-9.

New `tests/test_online_qraukf.py`:

- horizon termination fires exactly at `H` fused updates;
- NIS gate fires only on `W` *consecutive* violations, not on `W` scattered;
- every candidate is inside the trust region **and** the off-line box;
- relaunch from `TUNED` never moves `alpha` below `TUNED/κ` (the G5 regression);
- revert-to-`TUNED` on sustained rejection;
- `QRAUKF_ONLINE_OPT = False` leaves the filter bit-identical to `TUNED`.

---

## 7. Risks

| risk | impact | mitigation |
|---|---|---|
| Proxy `J` does not rank like true RMS | on-line loop optimizes the wrong thing | **D1 gate** (WP3) before WP4 |
| Frozen-innovation bias is large | cheap path is unusable → 960 KB buffer | WP3 measures the bias; WP5 decides |
| `delta`/`alpha` pinned at bounds | on-line search clamps immediately | trust region, WP4 |
| NIS gate and `J` disagree (G3) | relaunch storms, wasted horizons | single normalization (`S⁻¹`) for both |
| Drift scenarios are synthetic | bench passes, flight does not | keep the off-line oracle row; re-run on real telemetry when available |
| On-board memory | 960 KB may exceed budget | decimate the buffer, or frozen-innovation with measured bias |

---

## 8. Sequencing

```
WP1 ──► WP2 ──► WP3 ──► [D1 gate] ──► WP4 ──► WP5 ──► WP6
segmented   innov     proxy/truth      on-line   bench    truth-free
kernel      exposed   correlation      engine    study    fallback
```

WP1+WP2 are ~1 day and unblock everything. WP3 is the decision point and should
not be skipped: it is the only step that can invalidate the proposal cheaply.
WP5 without the off-line oracle row is not an acceptance study.

---

## 9. One-paragraph summary

`est_kernel_optimizer.py` cannot be the on-line optimizer — it scores against
truth and runs whole missions with a fixed θ. Its real value is that it is the
only rig where the proposal's innovation-based objective and the true attitude
RMS can be compared on the same run, which is exactly the proposal's open item
1. So: teach the kernel to change θ at horizon boundaries and to expose the
innovation (WP1, WP2); use it to validate and choose the proxy objective and
the horizon (WP3, WP5) with an off-line oracle as the ceiling; and only then
write the on-line loop (WP4) as a separate, kernel-free module with a trust
region around `TUNED` instead of the degenerate off-line box.

---

## 10. Implementation notes and results

All six work packages are implemented. This section records what the
implementation changed about the plan, and what the acceptance study measured.
Everything here is reproducible from the commands in §10.8.

### 10.1 Five amendments forced by measurement

1. **The on-line objective is the innovation negative log-likelihood, not the
   mean NIS.**  §3 of this plan chose `J = mean z'(P_zz + R0)^-1 z`.  Measured,
   that objective is *degenerate*: inflating the predicted covariance lowers
   `J` monotonically while the attitude error grows, because a filter that
   reports large `S` is rewarded for it.  A one-dimensional scan at 3x tracker
   drift, imu, holds everything at `TUNED` and varies `gamma`:

   | `gamma` | mean NIS | NLL | track RMS [deg] |
   |---|---|---|---|
   | 0.5x | 2.516 | -51.09 | 0.00577 |
   | 1.0x | 1.655 | -50.59 | 0.00603 |
   | 2.0x | 1.086 | -49.80 | 0.00632 |

   Mean NIS says "2x is best", truth says "0.5x is best".  The innovation
   negative log-likelihood,

       NLL = mean( log det S + z' S^-1 z ),

   orders the three correctly.  The log-determinant term is what charges for
   over-conservatism, so the minimum sits at the true covariance instead of at
   the edge of the trust region.  It is the proper scoring rule for the
   innovations (maximum-likelihood noise identification, Mehra 1972), it is
   still truth-free, and it is still computed only from `z` and `S`.
   `j_norm` is a first-class knob (`QRAUKF_ONLINE_J_NORM`); `'S'` and `'R'`
   remain for the D1 study.

2. **The replay buffer stores the tracker sigma (13 doubles, 1.04 MB at
   H = 10^4, not 12 / 960 kB).**  The flight filter is handed `meas_sigma`
   every step and `qraukf_step` uses it *instead of* `q_obs` as the
   measurement-noise base.  A replay that omits it silently scores a different
   filter: `r_base` falls back to `q_obs` (~1e-8) instead of `sigma^2`
   (~6e-11).  The first version of the buffer had exactly this bug and the
   tuner optimised a filter that was not running.  `test_replay_matches_the_live_filter`
   now pins replay and live to within 5 %.

3. **A relaunch is compared against the parameters actually running, not
   against `TUNED`.**  With `TUNED` as the reference, a generation that beats
   `TUNED` but loses to the applied θ is still accepted, and the loop walks
   downhill in `J` one generation at a time.  The trust-region penalty is
   still anchored at `TUNED`; only the acceptance test moved.

4. **The anomaly is transient by default (`anomaly_duration`, 60 s) and
   recovery is measured against the nominal *track* RMS.**  A permanent
   star-tracker bias is an alignment fault that no filter without an attitude
   bias state can remove: it shows up as a steady-state bias error, not as a
   recovery.  The first version measured "updates to return within 10 % of the
   nominal *settle* RMS", which compares a track error with a detumble/slew
   error and passes trivially.  `anomaly_duration <= 0` restores the permanent
   step for anyone who wants the steady-state number.

5. **`st_sigma_drift` is expressed against the 1e-4 rad mission tracker spec,
   not as a multiplier of the tracker's own sigma.**  The Terma sigma is
   rate-dependent and tiny (2.9e-5 during the slew, 7.7e-6 in track), so a
   multiplicative drift of 3x was still an order of magnitude below the spec
   and had no effect.  The inflated sigma is now folded into both the sample
   noise and the filter's `meas_sigma`, so the filter sees a consistent but
   noisier sensor.

### 10.2 Decision gate D1

200 log-space samples around `TUNED`, sigma 0.35, inside the trust region,
N = 4 common random numbers, 600 s, track phase only
(`results_opt/online_proxy_corr{,_drift}.json`).  Spearman rho between each
proxy and the track RMS of the same run; D1 asks for rho >= 0.6.

**Nominal tracker (drift = 1.0):**

| variant | track spread | rho NLL | rho S^-1 | rho R^-1 | D1 |
|---|---|---|---|---|---|
| imu | 1.2 % | -0.958 | **+0.957** | +0.957 | S |
| actuator | 12.1 % | -1.000 | **+1.000** | +1.000 | S |
| hybrid | 8.5 % | -0.744 | +0.915 | **+0.993** | S |

**Drifted tracker (drift = 3.0):**

| variant | track spread | rho NLL | rho S^-1 | rho R^-1 | D1 |
|---|---|---|---|---|---|
| imu | 17.0 % | **+0.938** | -0.949 | -0.964 | NLL |
| actuator | 3.2 % | -0.999 | **+0.999** | +0.999 | S |
| hybrid | 24.1 % | **+0.934** | -0.865 | +1.000 | NLL |

Three things follow, and the second is the important one.

* **The proxies are almost perfectly anti-correlated with each other.**  The
  mean NIS is minimised by inflating covariance; the NLL is minimised by the
  log-determinant, which does the opposite.  They are not two estimates of the
  same quantity, they are two opposite failure modes.  Reporting only one of
  them, as §3 of this plan did, would have hidden that.
* **D1's verdict depends on the regime, and the spread says whether the
  question is even meaningful.**  The imu nominal cell has a 1.2 % spread over
  200 samples: the rho there is ranking numerical noise, not a signal.  The
  actuator drifted cell is 3.2 % and likewise uninformative -- which is why
  the actuator bench shows ~0.3 % headroom in every scenario.  Where the
  spread is real (>= 8 %), the pattern is consistent: mean NIS wins on the
  nominal tracker, NLL wins on the drifted one.
* **The on-line loop only ever runs in the drifted regime**, so the drifted
  column is the one that matters for the choice, and it says NLL for imu and
  hybrid.

### 10.3 WP5 acceptance study

`online_qraukf_bench.py`, 600 s, 10 Hz, horizon 2500 updates, popsize 6,
2 generations per relaunch, off-line oracle 12 generations, common random
numbers.  Track RMS in degrees; ratios are against static `TUNED` on the same
scenario.  `recov` is updates after the anomaly clears until the windowed
track RMS is within 10 % of the nominal track RMS.

| variant | scenario | static | on-line | oracle | on/st | orc/st | recov |
|---|---|---|---|---|---|---|---|
| imu | nominal | 0.00279 | 0.00280 | 0.00280 | 1.003 | 1.001 | -- |
| imu | drift | 0.00603 | 0.00587 | 0.00570 | **0.973** | 0.945 | -- |
| imu | anomaly | 0.02004 | 0.02004 | 0.02004 | 1.000 | 1.000 | 10 |
| imu | both | 0.02079 | 0.02074 | 0.02076 | 0.998 | 0.999 | never |
| actuator | nominal | 0.00675 | 0.00697 | 0.00660 | 1.033 | 0.978 | -- |
| actuator | drift | 0.01199 | 0.01204 | 0.01195 | 1.003 | 0.996 | -- |
| actuator | anomaly | 0.02234 | 0.02241 | 0.02224 | 1.003 | 0.996 | 107 |
| actuator | both | 0.02451 | 0.02453 | 0.02443 | 1.001 | 0.997 | never |
| hybrid | nominal | 0.00286 | 0.00291 | 0.00264 | 1.018 | 0.921 | -- |
| hybrid | drift | 0.00976 | 0.00899 | 0.00840 | **0.921** | 0.860 | -- |
| hybrid | anomaly | 0.02000 | 0.02000 | 0.01999 | 1.000 | 1.000 | 1 |
| hybrid | both | 0.02213 | 0.02180 | 0.02155 | 0.985 | 0.974 | never |

Against the criteria in §WP5:

| criterion | target | measured |
|---|---|---|
| settle under drift | on/st <= 1.10 | 1.000 in all 12 cells -- **inert by construction**, see below |
| anomaly recovery | finite | 10 / 107 / 1 updates; `never` on `both`, where the drift does not clear and the error cannot return to nominal |
| no regression, nominal | on/st <= 1.10, max err < 1 deg | worst 1.033 (actuator); max err 0.298 deg everywhere |
| proxy fidelity | rho >= 0.6 | see 10.2; passes for the regime each variant actually runs in |

**Criterion 1 cannot fail, and that is a defect in the criterion.**  The
settle phase ends at 75 s; the first horizon relaunch is at 250 s.  The on-line
loop has not run a single generation while settle is being measured, so the
ratio is 1.000 by construction in every cell.  It is reported because §WP5
asked for it, and the figure says so, but it carries no information.  A
criterion that can measure the loop's effect on the acquisition phase would
need a disturbance *during* settle and a relaunch triggered by it -- which is
what the NIS-gate path is for, and it is not exercised by any scenario here.

**The honest reading.**  The preset is already close to optimal.  The off-line
oracle -- 72 kernel runs with truth in hand -- buys 5.5 % on imu drift and 14 %
on hybrid drift, and essentially nothing on actuator (0.3 %) or on the anomaly
scenarios.  The on-line loop, with 12 candidate evaluations per relaunch (2 generations
of 6) and two relaunches in 600 s, captures about 40 % of the imu headroom and
55 % of the hybrid headroom.  That
is a real but modest win, and it is concentrated exactly where the plan said
it should be: on the drifted tracker, in track, for the variants that have an
IMU.

The anomaly rows are the negative result.  QRAUKF-001 already adapts `R` from
the innovations with `rho = 0.17`, so a tracker bias step is absorbed by the
existing R-adaptation within a few samples and there is nothing left for the
on-line loop to do.  On-line tuning adds value to *slow* drift, not to *fast*
transients.

### 10.4 Why `nll` and not `S`, decided on the bench

Same bench, the only change is `--j-norm`.  Ratios are on-line / static track
RMS, lower is better.

| variant | scenario | `nll` | `S` |
|---|---|---|---|
| imu | nominal | 1.003 | ~1.000 |
| imu | drift | **0.973** | 1.083 |
| actuator | nominal | 1.033 | **1.000** |
| actuator | drift | 1.003 | 1.003 |
| hybrid | nominal | 1.018 | 1.018 |
| hybrid | drift | **0.921** | 1.004 |

`S` is better in exactly the cell where there is no headroom to win (actuator,
oracle gap 0.3 %) and loses badly in the two cells where there is (imu 5.5 %,
hybrid 14 %).  `nll` is the default; the actuator nominal 3.3 % regression
stays inside the 1.10 target and is the price of the choice.

### 10.5 Two rig findings that outlive this work

* **`q_obs` is inert on the kernel path.**  `sad_est_kernel.cpp:483` sets
  `ui.meas_sigma = st_sigma`, and `qraukf_step` prefers `meas_sigma` over
  `q_obs` whenever it is positive (`sad_qraukf.cpp:181-182`).  With the Terma tracker it always is, so
  `q_obs` never enters the update.  Setting it to 1e-12 and to 1e-4 gives a
  **bit-identical** 120 s run (max |diff| = 0.0).  The off-line QRAUKF-001
  campaign was therefore optimising a six-dimensional problem while reporting
  seven, and the on-line CMA-ES spends a free direction on it.  It is kept in
  the search space because the flight filter can see `meas_sigma == 0` when
  the tracker coasts, but nobody should read a tuned `q_obs` as a result.
* **The settle transient inverts the proxy correlation.**  The first D1 run
  averaged over the whole run and gave rho = -0.543 (imu), +0.090 (hybrid):
  the settle phase contributes a large, nearly candidate-independent error that
  dilutes and then flips the rank order.  D1 is only meaningful on the track
  phase.  Whole-run numbers are still emitted (`rho_*_vs_truth0`) for the
  record, and they should not be used to judge a proxy.

### 10.6 Test coverage

84 tests pass.  The new ones, mapped to the §6 plan:

| plan item | test |
|---|---|
| segmented == single segment, bit-identical | `test_segmented_matches_single_segment` |
| boundary carries q / bias / P / r_diag | `test_segment_boundary_keeps_filter_state` |
| `z' S^-1 z` reproduces `hist_nis` | `test_innovation_history_reproduces_nis` (1.8e-15) |
| horizon termination | `test_horizon_fires_exactly_at_h` |
| NIS gate needs `nis_window` consecutive trips | `test_nis_gate_needs_consecutive_violations` |
| every candidate inside the trust region and the off-line box | `test_trust_region_is_inside_the_offline_box_and_non_degenerate` |
| `alpha` never below `TUNED / kappa` | same test (G5 assertion) |
| revert to `TUNED` on sustained rejection | `test_revert_to_tuned_on_sustained_rejection` |
| `QRAUKF_ONLINE_OPT = False` is bit-identical | `test_online_opt_off_leaves_the_filter_identical_to_tuned` |
| (added) replay scores the filter that is running | `test_replay_matches_the_live_filter` |
| (added) NLL ranks with truth where mean NIS does not | `test_nll_objective_ranks_with_accuracy_where_mean_nis_does_not` |
| (added) engine defaults match `core/config.py` | `test_online_defaults_track_core_config` |
| (added) `ONLINE_TUNED` is a frozen copy of `TUNED` | `test_online_tuned_is_a_frozen_copy_of_tuned` |
| (added) numpy port matches the C++ filter | `test_numpy_filter_matches_cpp` (1.1e-9 deg) |

### 10.7 What is not done, and the recommendation

* The on-line loop is validated only in the kernel rig, with truth available
  for scoring.  It has never flown a closed loop where its own output feeds
  the controller.  The trust region and the covariance-consistency fallback
  are the mitigation, not a substitute for that test.
* The anomaly result says the loop is redundant with QRAUKF-001's R-adaptation
  for transients.  If the goal is transient robustness, the lever is `rho`, and
  that is an off-line question.
* **Recommendation.**  Ship it behind `QRAUKF_ONLINE_OPT`, default off, with
  `QRAUKF_ONLINE_J_NORM = 'nll'`, for the imu and hybrid variants only.  Do not
  enable it for actuator: the D1 table says the proxy is not informative there
  and the bench says there is nothing to win.

### 10.8 Reproducing

```sh
cd Python/SAD_Project/build && make sad_py -j8
cd Python

# D1, both regimes
env/bin/python3.11 -m SAD_Project.optimization.est_kernel_optimizer \
    --filter qraukf --corr-all --corr-n 200 --N 4
env/bin/python3.11 -m SAD_Project.optimization.est_kernel_optimizer \
    --filter qraukf --corr-all --corr-n 200 --N 4 --corr-drift 3.0

# acceptance matrix, then the four figures
for v in imu actuator hybrid; do for s in nominal drift anomaly both; do
  env/bin/python3.11 -m SAD_Project.optimization.online_qraukf_bench \
      --variant $v --scenario $s --drift 3.0 --anomaly-at 200 \
      --anomaly-duration 60 --duration 600 --horizon 2500 --popsize 6 \
      --N 2 --oracle-generations 12
done; done
env/bin/python3.11 -m SAD_Project.optimization.online_qraukf_bench --plot

# report figures, on-line vs off-line
env/bin/python3.11 -m SAD_Project.diagnostics.make_online_offline --all

env/bin/python3.11 -m pytest SAD_Project/tests -q
```

Report figures: `Report/Figures/fig_online_offline_<variant>_drift.png`, from
`diagnostics/make_online_offline.py`.  Same 2x2 broken-axis layout as
`make_golden_run.py` -- settle on the left, track on the right, absolute error
in arcsec above, error normalised by the run maximum below, 1 deg gate and
Terma floor lines -- with three curves instead of two: off-line `TUNED`,
on-line, and the off-line oracle.  Triangles mark the relaunches that moved
theta.  Track RMS, drift 3x:

| variant | off-line | on-line | oracle |
|---|---|---|---|
| imu | 21.71" | 21.13" (0.973x) | 20.52" (0.945x) |
| actuator | 43.18" | 43.33" (1.003x) | 43.02" (0.996x) |
| hybrid | 35.15" | 32.38" (0.921x) | 30.24" (0.860x) |

Artefacts: `results_opt/online_proxy_corr{,_drift}.json` (D1 tables),
`results_opt/online_proxy_corr_qraukf_<variant>{,_drift}.json` (per-variant
points), `results_opt/online_bench_<variant>_<scenario>.json` (acceptance),
`results_opt/figures/*.png` (one per criterion).
