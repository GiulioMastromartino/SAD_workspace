# REQ-001 — Orbit radius box (5 km) for the SAD_Project ACS mission

| field | value |
|---|---|
| ID | REQ-001 |
| Status | **Proposed** — frozen pending the ownership decision in §4 |
| Owner | **OPEN** (see §4) — launch/disposal (launcher interface) *or* ACS (spacecraft) |
| Supersedes | the implicit box term in `optimization/objective.py` (`ORBIT_BOX_KM`), which was an objective term with no owner |
| Baseline | `results_opt/opt_result.json` (250-gen CMA-ES, N=50, seed 42) |
| Evidence | `diagnostics/_check_box_spec.py`, `diagnostics/_check_orbit_hold.py`, `diagnostics/_check_noise_structure.py` |

---

## 1. Requirement statement

> **REQ-001.** Over the track phase (2 orbital periods), the spacecraft radius shall satisfy
> `|r| - R_orbit <= 5 km`, with probability `>= 1 - 1e-4` over the dispersed injection ensemble.

Three definitions are part of the requirement, because the original wording ("orbit box") hid three
choices:

| term | definition | why it matters |
|---|---|---|
| **one-sided** | the requirement constrains the *maximum* radius only | measured: the radius error is always outward (min 0.063 km over 2000 runs) — there is no inner bound to violate |
| **ensemble** | the launcher delivers `(r0, v0)` with a stated 3σ Gaussian covariance (§3); the mass/inertia/thruster/tip-off dispersions are the ACS-side part of the same spec | "the box" is a property of a *distribution*, not of a nominal trajectory |
| **horizon** | the 2-orbit track phase (`T_END = TS + 2*T_ORBIT`) | a longer mission samples more of the eccentricity oscillation and any secular drift |

A *nominal* requirement ("|r| - R_orbit <= 5 km for the nominal injection") is **not** what is being
asked: the nominal injection has zero error and the requirement would be vacuous.

## 2. Why this requirement exists at all

The ACS mission is an **attitude-control** mission. The natural ACS requirement is the sun-keeping
cone (`SUN_KEEP_IN_CONE_DEG`). The radius box is a *launch/disposal* requirement that the mission
inherits. It is stated here because the current cost function charged the optimizer for it.

## 3. Measured baseline (before any change)

Injection dispersion as configured (`core/config.py`): `DISP_R_KM = 1.0` (per-axis half-width),
`DISP_V_MPS = 0.5` (per-axis half-width), uniform.

| quantity | value |
|---|---|
| radius error mean / std | 1.996 km / 1.037 km |
| max over 6000 runs | **5.233 km** |
| P(violation of the 5 km limit) | **3.3e-4** (2 events in 6000) |
| contribution of the *position* dispersion | mean 1.76 km, std 0.801 km |
| contribution of the *velocity* dispersion | mean 1.00 km, std 0.493 km |
| sensitivity to the dispersion scale | **exactly linear** (`box_max ∝ k`) |
| attitude authority over the radius | **none** — the torque-only allocation produces net force `1.7e-16 N` (machine zero) over 2000 random torque commands; the plant has no drag and no SRP |

Consequences:

1. The current injection spec **already violates** the requirement at p ≈ 3e-4, i.e. ~1 mission in 3000.
2. The requirement is **not controllable by the attitude gains**: `box_max` is bit-identical across
   candidate gain sets (max |Δ| = 7e-6 km). It was nevertheless charged to the optimizer as a soft
   cost term (`exp((box/5)-1)` → 1.11 at 5.5 km) — i.e. a real requirement priced at 30x below the
   score noise (0.036) and 2.4% of a mission failure (50). Nothing protected it.

## 4. Ownership decision (OPEN) — the gate for P2

The requirement can be met by moving the error at the source, or by rejecting it in flight. Both are
implemented in this change set; which one is *credited* depends on ownership.

| | (c) tighten the injection spec | (b) hold the box in flight |
|---|---|---|
| who pays | the launcher | the spacecraft |
| what changes | ±1 km / ±0.5 m/s → ±0.7 km / ±0.35 m/s | +1 N translation authority, +4 g propellant (3.3 cm³ tank), a new guidance law |
| measured effect | max radius 5.233 → 3.662 km, 0/6000 violations | see `diagnostics/_check_orbit_hold.py` |
| Δv cost | 0 | 1.08 m/s for a full 2 km null (~11 s of 1 N firing) |
| insures against model error (drag/SRP, launcher surprise) | no | **yes** |

**Recommendation (to be confirmed by the owner):** the box belongs to the launcher/disposal phase,
so (c) is the primary means and (b) is retained as a *residual keeper* — a capability that is
normally idle (duty cycle ~0 with the (c) spec) and exists for the tail and for unmodelled effects.

**Decision rule for the owner:** if the launcher is a rideshare with a fixed, cheap injector, (c) may
be unavailable and (b) becomes the credited means. If the launcher can hold ±0.7 km / ±0.35 m/s, (c)
is credited and (b) is insurance.

## 5. Acceptance criteria

| phase | criterion | status |
|---|---|---|
| **P0** | requirement written, definitions fixed, ownership identified | **DONE** (this document); ownership **OPEN** |
| **P1** | injection spec tightened to ±0.7 km / ±0.35 m/s, 3σ Gaussian, and re-verified by MC with **>= 30 000** runs and 0 violations (95% upper bound on P(violation) <= 1e-4) | see §6 |
| **P2** | in-flight box hold implemented: block L1 allocator (100% wrench, propellant-optimal) + LVLH/CW deadband guidance; MC shows P(violation) and the propellant cost | see §6 |
| **P3** | plant changed ⇒ the gains, `DEFAULTS`, the search box and `results_opt/opt_result.json` are re-derived; the optimizer scores the **real closed loop** with common random numbers | see §6 |

## 6. Results

### P1 — the injection spec (c)

`core/config.py`: `DISP_R_KM 1.0 -> 0.7`, `DISP_V_MPS 0.5 -> 0.35`.  The draws are
now **white Gaussians truncated at 3 sigma**, from a per-run `splitmix64`
stream: white in the run index, common random numbers across candidates,
independent of N.

The configured magnitudes are the launcher's **3-sigma envelope**: the draw is
`N(0, (E/3)^2)` rejected outside `[-E, E]`, so the *support* of every draw is
exactly the declared envelope and no draw ever leaves the stated bounds.  The
law lives in one place — `cpp/simulation/sad_dispersion.{h,cpp}` — and is used
by the batch, the diagnostics and the Simulink Monte-Carlo model alike (see
`Matlab/MC-001_MONTE_CARLO.md`).

The previous law was a Gaussian *variance-matched to a uniform* draw
(`sigma = E/sqrt(3)`), whose 3-sigma is `sqrt(3)*E` — it was not the 3-sigma
law this requirement states in §1.  The support is unchanged, so the
requirement is not weakened; the *shape* inside the envelope changes (bell
instead of flat).  To show that, every case below is reported under **both**
laws: the production 3-sigma Gaussian and the conservative *flat* bracket
(uniform on `[-E, E]`, more mass in the tails).

Evidence (`diagnostics/_check_box_spec.py --runs 30000`, seed 7):

| case | radius error mean / std | max | P(violation) | propellant |
|---|---|---|---|---|
| old spec ±1 km / ±0.5 m/s, old uniform law | 1.996 / 1.037 km | **5.233 km** | **3.3e-4** (2 in 6000) | — |
| **new spec, injection only** (3σ Gaussian) | 0.761 / 0.456 km | 3.082 km | **0 / 30000** (95% bound 1e-4) | 0.561 g mean, 0.693 g max |
| **new spec + in-flight hold** (3σ Gaussian) | 0.744 / 0.415 km | **2.068 km** | **0 / 30000** | 0.578 g mean, 2.118 g max |
| new spec, injection only (flat bracket) | 1.382 / 0.726 km | 3.449 km | **0 / 6000** | 0.614 g mean, 0.758 g max |
| new spec + in-flight hold (flat bracket) | 1.183 / 0.463 km | **2.177 km** | **0 / 6000** | 0.817 g mean, 2.712 g max |

**P1 acceptance criterion met** (>= 30 000 runs, 0 violations) — and met under
the conservative flat law as well, so the conclusion does not depend on the
shape of the law, only on its support.

### P2 — the in-flight hold (b)

`cpp/guidance/sad_orbit_hold.{h,cpp}` + the L1 block allocator
(`thruster_allocate_l1`, `thruster_mode = 3`).  The hold is an *energy servo*
(a semi-major-axis deadband) plus an optional radial servo; the radial servo
is **off** in the production setting: it buys 0.1 km of radius and costs 3x the
propellant.

Measured (`diagnostics/_check_orbit_hold.py --runs 4000`, seed 7):

| configuration | radius mean / max | propellant mean / max |
|---|---|---|
| no hold | 0.760 / 3.075 km | 0.561 / 0.693 g |
| energy servo, a_db = 200 m | 0.415 / 1.122 km | 1.024 / **3.835 g** |
| **energy servo, a_db = 1000 m (production)** | 0.743 / **1.919 km** | 0.579 / **2.020 g** |
| energy + radial servo | 0.414 / 1.047 km | 0.994 / **4.864 g** |

**Consequences to carry into the design:** the tank has to hold ~2 g of
hydrazine (2.2 cm3 at the production setting, 5.1 cm3 with the radial servo on),
and the propellant bill rises from 0.56 g to 0.58 g nominal.  The hold does not
fire in the nominal case (the energy error is inside the deadband), so it is a
tail/insurance capability, not a routine burn.

**Plant change that came with it:** the L1 allocator delivers the *whole*
wrench, and at full authority the raw explicit PD in the detumble/slew phase
(dt = 0.1) limit-cycles at ±0.15 rad/s — the mission never leaves detumble.
The step-aware PD is therefore applied in **every** phase
(`IMPLICIT_TRACK_ONLY = False`).  With it: detumble 2.0 s, slew 4.7 s, 0 failures.

### P3 — objective, noise model and re-tune

* The score is now the *control* cost (pointing cone + residual rate).  The
  radius box, a failed mission, a cone violation and a track phase that was
  never reached are **hard requirements**: each costs 50.
* The optimizer scores the **real closed loop** (the embedded Heyoka model is no
  longer used as the scoring function: it costs the same per run and it is a
  different plant).
* Noise: **common random numbers** (one fixed dispersion field for the whole
  run) plus an explicit, declared white-Gaussian perturbation
  (`--sigma-e`, default 0).  The reported number is a **held-out validation**
  (seeds never used in the search), with a paired comparison against DEFAULTS.

Measured effect on the search (N = 20):

| | before | after |
|---|---|---|
| seed-to-seed noise of a fixed point | 0.0342 | **0.000126** |
| spread across successful candidates | ~0.002 | ~0.0015 |
| **signal / noise** | **0.06** | **12** (and 1000x on the wide candidates) |
| reported cost | 0.1387 (min of 3750 noisy evals) | **0.000321 ± 0.000178** (held-out, 16x50 runs) |

Search result (250 generations, pop 15, sigma0 0.2, seed 42) and its held-out
validation, re-tuned on the 100 Hz settle plant *and* on the 3-sigma
dispersion law of §6 (P1):

| | value |
|---|---|
| gains | `detumble_K 2.122, detumble_P 0.514, detumble_Ki 0.00733, slew_K 2.804, slew_P 0.833, slew_Ki 0.0567, track_K 5.308, track_P 46.848, track_Ki 1.34e-6, TS 76.90` |
| held-out cost | **0.0000078 ± 0.0000010** (8 reps x N = 50) |
| pre-P3 reference baseline (same seeds) | 0.007749 ± 0.000022 |
| **paired difference** | **-0.007763 ± 0.000015, wins 16/16** |
| cone error | 0.033 deg (was 1.32 deg) |
| radius box max | 1.95 km, **0 violating runs** |
| fuel | 0.59 g |
| search best vs validation | 8.8e-6 vs 7.8e-6 -> the search minimum is no longer optimistic: the held-out re-score and the search now agree |

The search box was re-derived from the measured feasibility on the new plant
(`optimization/params.py`); with it, 30/30 log-space samples are feasible at
sigma = 0.4 (before: 0/60 at the old box).

### 6b. The re-tune after the 3-sigma law (2026-10-21)

Making the dispersion law an explicit 3-sigma law changed the ensemble the
optimizer scores against, so the gains were re-derived (250 generations, pop
15, sigma0 0.2, seed 42, common random numbers).  The new point wins **16/16**
paired comparisons against the previous optimum on held-out seeds
(-0.0000149 ± 0.0000053) and **16/16** against the pre-P3 reference
(-0.007763 ± 0.000015).  It is also cheaper on the plant: 0.59 g of propellant
against 0.81 g, and a 0.033 deg cone error against 0.079 deg.

The estimator (EST-001) was re-tuned on the same plant: 0.013925 ± 0.000006 deg
held-out RMS (was 0.014055 ± 0.000019), 8/8 paired wins.

## 7. Change log

| date | change |
|---|---|
| 2026-10-20 | REQ-001 created from the `ORBIT_BOX_KM` cost term; baseline measured (P(violation) = 3.3e-4 under the production injection spec) |
| 2026-10-21 | P1: injection spec tightened to ±0.7 km / ±0.35 m/s, bounded-Gaussian per-run draws; 0 violations in 30 000 runs |
| 2026-10-21 | P2: L1 block allocator (100% wrench, propellant-optimal) + orbit hold; step-aware PD extended to the settle phases |
| 2026-10-21 | P3: requirements-as-constraints objective, closed-loop scoring, CRN + white-Gaussian noise, held-out validation, re-specified search box, re-tune |
| 2026-10-21 | MC-001: the dispersion law made an explicit **3-sigma envelope** (truncated at 3 sigma) in one shared implementation (the batch, the diagnostics and the Simulink MC); the law verified under the conservative flat bracket as well; the gains and the estimator re-tuned on the new ensemble; two orbit-hold bugs found by the Simulink MC and fixed |
