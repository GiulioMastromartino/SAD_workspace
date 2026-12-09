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

## Flight point, N = 100, seed 910000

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

## Code

- `cpp/mission_batch/sad_mission_batch.cpp` — `est_variant = 4` mapping and
  torque-feedforward override.
- `diagnostics/hybrid_ff_ab.py` — paired A/B harness.