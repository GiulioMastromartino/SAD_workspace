# QRAUKF-001 — implementation report

Status: **implemented through step 5** of `docs/QRAUKF_PROPOSAL.tex`. The
Simulink block and its mask defaults (step 6) are deliberately **not** part of
this work.

The filter is `sad::QraUkf` in `cpp/estimation/sad_qraukf.{h,cpp}`. It is
opt-in (`BatchParams.est_qraukf`, `ScenarioSpec.qraukf.enabled`); the
production estimator remains `sad::AttUkf`.

## 1. Campaign

The campaign is the same one EST-001 §8.1 uses: paired Monte Carlo, common
random numbers, the mission-wide score `0.5 * (track RMS + settle RMS)`, and a
held-out seed set that the search never sees.

| field | value |
|---|---|
| variants | `imu` (ST + IMU), `actuator` (ST + control output), `hybrid` (ST + IMU + control output) |
| search budget | 60 generations, pop 10, N = 20, `qraukf_optimizer.py` |
| held-out validation | 5 seeds × N = 50 = **250 runs per filter and variant** |
| seeds | 200000 … 200004 (none used in the search) |
| mission | `optimization/params.py::DEFAULTS`, `core/config.py` plant |
| artifact | `results_opt/qraukf_validation.json` |

The three filters in each row see the same initial condition and the same
star-tracker/IMU realisation, so the per-run difference is meaningful.

## 2. Held-out results

RMS attitude error in degrees. `max` is the worst single-run error over the
250 runs (track and settle combined).

| variant | filter | track | settle | mission-wide | max |
|---|---|---:|---:|---:|---:|
| **imu** | AttUkf (production) | 0.014541 | 0.169930 | 0.092236 | 0.473 |
| | QRAUKF (start) | 0.014881 | 0.174686 | 0.094784 | 0.480 |
| | **QRAUKF (tuned)** | 0.014689 | **0.169681** | **0.092185** | 0.475 |
| **actuator** | AttUkf | 0.079687 | 43.199144 | 21.639416 | 84.427 |
| | QRAUKF (start) | 3.248642 | 2.033377 | 2.641010 | 180.000 |
| | **QRAUKF (tuned)** | **0.065347** | **1.276582** | **0.670965** | 10.241 |
| **hybrid** | AttUkf | 0.020130 | **0.017543** | **0.018837** | 0.269 |
| | QRAUKF (start) | 0.029941 | 0.159206 | 0.094574 | 0.444 |
| | **QRAUKF (tuned)** | **0.019389** | 0.021527 | 0.020458 | 0.252 |

Paired difference, QRAUKF (tuned) − AttUkf:

| variant | track | settle | track wins | settle wins |
|---|---:|---:|---:|---:|
| imu | +0.000147 ± 0.000002 | −0.000249 ± 0.000115 | 0 / 250 | 141 / 250 |
| actuator | −0.014340 ± 0.003046 | −41.922562 ± 0.049910 | 173 / 250 | **250 / 250** |
| hybrid | −0.000740 ± 0.000009 | +0.003983 ± 0.000142 | **250 / 250** | 9 / 250 |

The tuned parameters are in `optimization/qraukf_params.py` (`TUNED`) and in
`results_opt/qraukf_result_*.json`. The `imu` values are also the production
preset in `core/config.py`; `QRAUKF_ENABLED` stays `False`.

## 3. Acceptance criteria

The criteria are those of `QRAUKF_PROPOSAL.tex` §8.

1. **Settle-phase RMS below the production AttUkf, no divergence (max < 1°).**
   - `imu`: **passes** on RMS (0.169681 vs 0.169930) and on max (0.475°).
   - `actuator`: passes on RMS by 34× (1.277 vs 43.199) and the max drops
     from 84.4° to 10.2°, but **fails the strict max < 1° clause**. Without a
     gyro, the high-rate detumble still has runs that exceed 1°.
   - `hybrid`: the absolute RMS is far below 0.170° and max is 0.252°, but it
     is slightly **worse than the hybrid AttUkf** (0.0215 vs 0.0175).
2. **Track-phase RMS within 10% of the production AttUkf (0.0145°).**
   - `imu`: 0.014689 (+1.0%) — **passes**.
   - `actuator`: 0.065347 vs 0.079687 — **passes** (better).
   - `hybrid`: 0.019389 vs 0.020130 — **passes** (better).
3. **Tier-B golden-trace replay.** Not run: the EST-001 Tier-B trace is a
   Simulink/MATLAB test, and step 6 is out of scope. The mechanism it would
   exercise (Huber weighting, the two gates, dropout coast, NaN rejection) is
   covered by `tests/test_qraukf.py`.

**Decision.** The QRAUKF is **not adopted as the production filter**. It ties
the AttUkf on the IMU variant (mission-wide 0.092185 vs 0.092236) and loses
slightly on the hybrid (0.020458 vs 0.018837). Its clear win is the
`actuator` variant, where it removes a 43° settle-phase divergence and cuts
the RMS by 34×; that is a useful fallback for a star-tracker-only mission, not
a reason to replace the IMU production path.

## 4. Implementation notes worth keeping

- **Nominal-rate propagation.** At the 1 s track step an explicit Euler
  update of the gyroscopic term in `omega_nom` is unstable. Over the two-orbit
  track the quadratic term ran away, the state went to NaN, and the filter
  reset to the identity quaternion — the late-track 35–61° RMS that the first
  campaign showed. The fix is sub-stepping (`dt <= 0.02 s`) plus a 10 rad/s
  bound in `qraukf_time_update`; the rate-error state absorbs the remaining
  model error.
- **Torque-model inertia.** The `actuator` variant uses the nominal inertia
  (no rate measurement: the model has to be as accurate as possible). The
  `hybrid` variant uses the unit-inertia reference that the AttUkf and its
  CMA-ES optimum were built on; the rate measurement corrects the model, and
  the nominal inertia made the hybrid worse (0.17° vs 0.02° settle) because
  the commanded torque is not the applied torque. This is selected in
  `sad_mission_batch.cpp` from `est_variant` (see this section).
- **Huber covariance.** The measurement weight is applied as `R / w²`
  (information form), not the literal `R / w` of the proposal, so that
  down-weighting actually reduces the update.
- **Default snapshots stay compatible.** QRAUKF state is serialised only when
  the filter is enabled, so AttUkf snapshots and hashes are unchanged.

## 5. Reproduction

```sh
# build
cd Python/SAD_Project/build && cmake .. && make -j8

# unit tests
cd Python && PYTHONPATH=.:SAD_Project/python env/bin/python -m pytest \
    SAD_Project/tests -q

# re-tune one variant (writes results_opt/qraukf_result_<variant>.json)
cd Python && PYTHONPATH=.:SAD_Project/python env/bin/python -m \
    SAD_Project.optimization.qraukf_optimizer --generations 60 --popsize 10 \
    --N 20 --workers 4 --val-reps 4 --val-N 30 --variant hybrid --score both \
    --seed 7

# held-out paired validation (writes results_opt/qraukf_validation.json)
cd Python && PYTHONPATH=.:SAD_Project/python env/bin/python \
    SAD_Project/diagnostics/check_qraukf.py --reps 5 --N 50
```

## 7. Full-disturbance retune with magnetic feedforward (2026)

The controller was extended with a magnetic-torque feedforward
(`feedforward_mag`) and a continuous long-path attitude error
(`att_error_form=2`).  Under the five-source disturbance budget this removes
the 180° anti-sun limit cycle entirely:

| variant | track p50 (arcsec) | settle p50 (arcsec) | failed |
|---|---:|---:|---:|
| IMU | 55.0 | 645.2 | 0/1000 |
| hybrid | 69.7 | 609.5 | 0/1000 |
| actuator | 488.6 | 4388.6 | 0/1000 |

(Online/offline ratios 1.001–1.004.)  Params in
`results_opt/qraukf_result_<variant>_fulldist.json` (25 gens, pop 25, N=50,
seed 7, `--score both`, `att_error_form=2`, `feedforward_mag`).

## 6. Open items (updated)

- The `actuator` max-error clause (10.2° > 1°) needs either a max-aware
  scoring term or an acceptance-criterion change; the RMS win is unambiguous.
- The adaptation is not exercised by the current mission because the star
  tracker noise is stationary. An eclipse/outlier scenario would test it.
- Step 6 (Simulink block `SAD_SL_BLOCK_QRAUKF`, mask defaults, Tier-B replay)
  is not started.
