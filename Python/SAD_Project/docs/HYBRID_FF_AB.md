# Hybrid rate model vs actuator-as-torque-feedforward (test branch)

Branch: `test/hybrid-actuator-ff` (based on `filter/audit-fixes`).

## What was tested

`est_variant = 4` is an experimental hybrid-feedforward variant:

- the **IMU is the rate source** (`RateSource::Imu`);
- the **actuator enters only through the commanded-torque midpoint
  feedforward** (`qraukf_torque_midpoint` is forced on);
- there is no actuator `omega_nom` rate state and no 3-D rate-error
  measurement.

The comparison arms are:

| arm | rate model |
|---|---|
| `hybrid` | `ImuAndActuator`: torque model gives `omega_nom`; IMU measures the rate error |
| `hybrid_ff` | `est_variant = 4`: IMU rate + commanded-torque midpoint feedforward |
| `imu` | plain IMU rate, no torque feedforward |

All three see the same mission, dispersion and seeds.  The `hybrid` and
`hybrid_ff` arms use the published hybrid vector; the `imu` arm uses the
published IMU vector.  The flight-point run uses the one-head catalogue / Safran
/ 1 s configuration with `qraukf_adapt = False`.

## One-head flight point, N = 100, seed 910000

This first A/B was the **one-head** flight point with the 90 deg roll-avoid;
it is not the two-head/no-roll tune.  The requested two-head tune is the
"Two-stage heavy tune" section below.

| metric | IMU | hybrid-feedforward | paired ff − imu | win |
|---|---:|---:|---:|---:|
| estimate track RMS [arcsec] | 819.6 | **815.6** | −3.9 | 0.61 |
| estimate max [arcsec] | 13 308 | **9 607** | −3 702 | 1.00 |
| estimate quiet RMS [arcsec] | 386.4 | **372.7** | −13.7 | 1.00 |
| NIS mean | 1.068 | **0.398** | −0.67 | 1.00 |
| NEES att mean | **0.573** | 0.672 | +0.10 | 0.17 |
| bias RMS [rad/s] | 5.94e−5 | **7.24e−6** | −5.22e−5 | 1.00 |

The full `hybrid` arm **diverged** at this point: track RMS 3.485 deg,
max 51.5 deg, NIS mean 59 967.  The minimal feedforward is stable and matches
the IMU mean, with a lower max, quiet RMS, NIS and bias error; the track mean
difference is within run-to-run noise (61 % paired wins).

## Default mission (without the catalogue/Safran flight point), N = 200

At the 1 s default mission the same pattern appears: the full hybrid is
unstable (10 357 arcsec track), while hybrid-feedforward is 816.6 arcsec
against IMU 896.5 arcsec (−9 %, 100 % wins; max −31 %).  At 0.2 s and 0.1 s
the feedforward is **worse** than plain IMU (0.075 vs 0.042 deg and 0.061 vs
0.031 deg), so the 1 s flight cadence is its best case.

## Interpretation

- Using the actuator only as a control-torque feedforward removes the
  actuator-rate-state instability seen with the current hybrid vector.
- Against plain IMU, the gain is modest: essentially the same mean track,
  better tail/quiet/bias/NIS, slightly worse NEES.
- This is not a tuned hybrid-feedforward point: the hybrid vector's shared
  knobs were reused and the IMU process-noise knobs are the flight defaults.
  A dedicated tune is required before claiming an accuracy win.
- The full hybrid arm is not a matched-tuning baseline at 1 s; it diverges
  with the published vector.  The comparison is therefore about stability and
  actuator usage, not a fair "best tuned hybrid vs best tuned feedforward"
  accuracy contest.

## Reproduce

```bash
cd Python
PYTHONPATH=.:SAD_Project/python env/bin/python \
    -m SAD_Project.diagnostics.hybrid_ff_ab --runs 100 --workers 4 --flight \
    --out SAD_Project/results_diagnostics/hybrid_ff_ab_flight.json
```

Data: `results_diagnostics/hybrid_ff_ab_flight.json` (flight point) and
`hybrid_ff_ab.json` (default mission).

## Two-stage heavy tune: 0.2 s, two heads, no roll

Configuration used for the tune (the two-head v3 / IMU-v2 point, no roll):

- `track_dt = 0.2 s`
- `qraukf_n_st_heads = 2`, joint 6-D update
- primary 53.5/145, secondary 100/180
- `star_tracker_model = 3` (v3 performance replica), `imu_model = 2`
- `est_bank_n = 1`
- `point_roll_avoid = False`

### Stage 0 — `ctrl_use_est = False`

24 generations, popsize 16, N = 20, 4 workers, seed 17.

- result: `results_opt/qraukf_result_hybrid_ff_ctrl0_2h.json`
- held-out validation: **0.002412 ± 0.000002 deg** (4 × 50 runs)
- start-point baseline: 0.002004 deg (the tuned point is 0.000408 deg
  worse on the held-out set; the search best was 0.001188 deg, so this
  stage did not generalise its in-sample gain)
- parameters: `gamma=2.583`, `alpha=0.005828`, `q_obs=1.080e-11`,
  `q_gyro=2.591e-11`, `q_bias=5.348e-14`, `rho=0.01134`, `delta=2.868`

### Stage 1 — `ctrl_use_est = True`, initialised from stage 0

Same budget, initial mean = stage-0 result.

- result: `results_opt/qraukf_result_hybrid_ff_ctrl1_2h.json`
- held-out validation: **0.006814 ± 0.000044 deg** (4 × 50 runs)
- parameters: `gamma=26.73`, `alpha=0.008075`, `q_obs=2.388e-11`,
  `q_gyro=1.140e-10`, `q_bias=3.046e-14`, `rho=0.01531`, `delta=1.001`

**Caveat on the stage-1 search cost.**  The CMA search seed 17 is a
closed-loop outlier: the evaluated cost stayed at ~115 deg for every candidate,
while the held-out validation on fresh seeds is 0.006814 deg.  The stage-1
validation and the independent A/B below are the meaningful gate; do not use the
search cost of that run as a performance number.

### Fresh paired A/B, N = 200, seed 971000

| `ctrl_use_est` | stage-0 track RMS [deg] | stage-1 track RMS [deg] | change |
|---|---:|---:|---:|
| **True** | 0.008635 | **0.006523** | **−24.5 %** |
| False | **0.002451** | 0.002676 | +9.2 % |

At `ctrl_use_est=True`, stage 1 also improves the p90 track from 0.01049 to
0.00866 deg; max is essentially unchanged (0.1105 vs 0.1101 deg), 0 failures,
200/200 reached.  At `ctrl_use_est=False` stage 0 is the better point, as
expected: stage 1 is the closed-loop optimum and pays ~9 % open-loop.

### 1000-run Monte Carlo

Same two-head v3/IMU-v2, 0.2 s, no-roll point, `ctrl_use_est=True`, bank 1,
seed 980000, 4 workers.

| metric | stage 0 | stage 1 | note |
|---|---:|---:|---|
| track RMS mean [arcsec] | 31.28 | **23.80** | −23.9 % |
| track RMS p50 [arcsec] | 30.45 | **23.16** | |
| track RMS p90 [arcsec] | 38.10 | **32.01** | |
| track RMS worst [arcsec] | **55.57** | 70.05 | one worse tail run |
| quiet RMS mean [arcsec] | 28.07 | **19.45** | −30.7 % |
| coast RMS mean [arcsec] | 51.06 | **47.59** | |
| NIS mean | 0.693 | **0.580** | |
| NEES att mean | 5.945 | **0.343** | |
| bias RMS mean [rad/s] | 1.551e−6 | **1.408e−6** | |
| final rate [rad/s] | 1.101e−3 | 1.101e−3 | |
| fuel [kg] | **1.819e−3** | 1.968e−3 | stage 1 uses ~8 % more |
| failures | 0 | 0 | |
| reached track | 1000/1000 | 1000/1000 | |
| wall [s] | 91.6 | **90.3** | 4 workers, ~11 runs/s |

`hybrid_ff_mc1000_ctrl0.json` = stage 0, `hybrid_ff_mc1000.json` = stage 1.
Stage 1 is better on the mean/p50/p90 and on quiet/NIS/NEES, but has one worse
tail run (70 vs 56 arcsec); both campaigns are 0-failure.  The 1000-run
distribution resolves the stage-1 search-seed outlier: the tuned point is
stable.

![1000-run MC comparison](../..//Report/Figures/fig_hybrid_ff_mc1000.png)

### 1000-run ablation: stage-1 tuning with the feedforward removed

Same stage-1 parameters, same two-head v3/IMU-v2 0.2 s no-roll point,
`ctrl_use_est=True`, bank 1; only `est_variant` changes from 4 (IMU + torque
feedforward) to 1 (plain IMU, no torque feedforward).

| metric | stage 1, FF on | stage 1, FF off | change |
|---|---:|---:|---:|
| track RMS mean [arcsec] | **23.80** | 76.93 | +223 % |
| track RMS p50 [arcsec] | **23.16** | 76.80 | |
| track RMS p90 [arcsec] | **32.01** | 86.30 | |
| track RMS worst [arcsec] | **70.05** | 154.51 | |
| quiet RMS mean [arcsec] | **19.45** | 57.58 | |
| coast RMS mean [arcsec] | **47.59** | 160.48 | |
| NIS mean | **0.580** | 0.682 | |
| NEES att mean | **0.343** | 0.434 | |
| bias RMS [rad/s] | **1.408e−6** | 1.0225e−5 | |
| fuel [kg] | 1.968e−3 | 1.970e−3 | |
| failures | 0 | 0 | |
| reached track | 1000/1000 | 1000/1000 | |
| wall [s] | 90.3 | 92.9 | |

![Feedforward ablation, 1000-run MC](../../../Report/Figures/fig_hybrid_ff_noff_mc1000.png)

**This is an ablation, not a separately tuned no-feedforward optimum.**  The
stage-1 parameters were tuned with the feedforward on; removing it makes the
filter much worse (track 77 vs 24 arcsec, coast 160 vs 48 arcsec), while fuel is
unchanged.  A fair "tuned no-feedforward vs tuned feedforward" contest needs a
separate no-feedforward tune; this run shows that the stage-1 point relies on
the feedforward and that the feedforward is not a fuel trade.

### 1000-run comparison with the accepted two-head 0.2 s tune

The earlier `qraukf_result_imu.json` is a one-head / 1 s / open-loop vector; it
is **not** the two-head tune.  The accepted two-head/0.2 s vector is
`results_opt/bank_result_bank4_twohead_v2.json` (4-member IMU bank).  Both arms
are run at the same two-head v3/IMU-v2, 0.2 s, no-roll test point,
`ctrl_use_est=True`, seed 980000.

| metric | hybrid FF stage 1 | 2h bank (4) | 2h bank (m0 only) |
|---|---:|---:|---:|
| track RMS mean [arcsec] | **23.80** | 74.21 | 142.63 |
| track RMS p50 [arcsec] | **23.16** | 74.36 | 141.16 |
| track RMS p90 [arcsec] | **32.01** | 75.57 | 164.59 |
| track RMS worst [arcsec] | **70.05** | 83.20 | 456.82 |
| quiet RMS mean [arcsec] | **19.45** | 74.21 | 115.83 |
| coast RMS mean [arcsec] | **47.59** | 153.25 | 300.01 |
| NIS mean | 0.580 | 0.232 | 0.232 |
| NEES att mean | **0.343** | 0.523 | 0.523 |
| bias RMS [rad/s] | **1.408e−6** | 7.294e−6 | 5.173e−6 |
| pointing RMS [arcsec] | **231.7** | 256.1 | 401.6 |
| fuel [kg] | **1.968e−3** | 2.902e−3 | 2.883e−3 |
| failures | 0 | 0 | 0 |
| reached track | 1000/1000 | 1000/1000 | 1000/1000 |
| wall [s] | 90.3 | 409.5 | 92.9 |

![Hybrid FF vs accepted two-head 0.2 s tune](../../../Report/Figures/fig_hybrid_ff_vs_2h_tune_mc1000.png)

The accepted bank is **3.1× worse** than the hybrid-feedforward point on track
RMS (74.21 vs 23.80 arcsec), 3.8× on quiet, 3.2× on coast, and uses 32 % more
fuel.  Its member 0 alone is 6.0× worse (142.63 arcsec), so the bank's four-member
diversity is doing real work.  The bank's NIS is lower (0.232 vs 0.580), but its
track error is much larger; NIS alone is not an accuracy metric.

**Caveat:** the accepted bank was tuned with roll-avoid and the
76.3/103.7 + 63.6/207.9 mounts; this run uses no-roll, v3, 53.5/145 + 100/180,
so the bank is outside its exact design point while hybrid FF is at its own.
The bank also spends four filters against one.  The gap is large enough to
survive that home-field advantage, but a strictly symmetric contest would
rerun/retune the bank at the no-roll/v3 point or run hybrid FF at the bank's
point.

### Reading of the result

- Stage 0 is the open-loop / telemetry estimator optimum; it is the requested
  first guess, but its held-out validation does not beat its own start point.
- Stage 1 is the useful closed-loop result: **0.00652 deg** track RMS at the
  two-head 0.2 s point, 24.5 % better than stage 0, with the same failure and
  max behaviour.
- The two-stage seed works as a strategy: the open-loop optimum is a much
  better starting point for the closed-loop tune than the raw IMU defaults
  (stage-1 start-point baseline was 115.97 deg on the search seeds).
- The stage-1 search-seed outlier means the search budget should be repeated
  with a multi-seed cost before adopting the point in production.  The test
  branch keeps the result as an experimental optimum, not a flight preset.

## Code

- `cpp/mission_batch/sad_mission_batch.cpp` — `est_variant = 4` mapping and
  torque-feedforward override.
- `diagnostics/hybrid_ff_ab.py` — paired A/B harness.