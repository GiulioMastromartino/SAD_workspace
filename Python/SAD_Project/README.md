# SAD_Project

6U CubeSat attitude dynamics. Modular C++ library (first-class Simulink blocks) + Python reference + parity tests.

## Build

```bash
cd Python/SAD_Project
rm -rf build && mkdir build && cd build
cmake .. && make -j8
```

Produces `python/sad_py*.so` (pybind module) for Python parity tests.

The mission batch has a fixed-step RK4 backend (default) and an optional
Heyoka Taylor backend.  CMake enables Heyoka automatically when it finds it in
`Python/env`; disable with `-DSAD_WITH_HEYOKA=OFF`.  In Python, set
`BatchParams.use_heyoka = True` (and optionally `heyoka_tol`).  Benchmark both:

```bash
cd Python
PYTHONPATH=.:SAD_Project/python env/bin/python \
    SAD_Project/diagnostics/bench_integrators.py --N 300 --repeats 3
```

See `diagnostics/README.md` and `results_bench/README.md` for numbers.

## Run mission

```bash
cd Python
PYTHONPATH=. env/bin/python SAD_Project/missions/run_detumble_slew.py
```

## Production configuration

The validated production attitude-control stack is **estimator-driven**:

- **Estimator**: QRAUKF (`est_qraukf = True`) in **Imu** mode (`est_variant = 1`)
  - Rate source: IMU measurements only (no torque model in prediction)
  - Attitude source: star tracker
  - The torque model is NOT used in the prediction step — this avoids the
    feedback loop that occurs when the controller's torque commands feed
    back into the filter's prediction model.
- **Control**: `ctrl_use_est = True` — the controller tracks the filter's `q_hat`
  instead of the true state, closing the loop through the estimator.
- **Prediction fix**: `ctrl_predict = True` — predicts `q_hat` forward by one
  step before the controller reads it, eliminating the 1-step delay.
- **Estimator**: runs in all phases (`est_track_only = False`) at the control rate.

This configuration was validated at N=1000 (8 workers): 0 failures, 1000/1000
reached track, final rate 2.17e-05 rad/s, fuel 0.000680 kg, track error 0.38°,
estimator RMS 0.0346°.  *(Recorded 2026-11, before the mounting, guidance-blend,
5 Hz framing and cadence work; the current vectors and their Monte-Carlo
evidence live in `results_opt/` — do not quote these as the present state.)*

Key parameters:
```python
bp.est_qraukf = True
bp.est_variant = 1          # Imu (IMU rate for prediction, no torque model)
bp.att_ukf = False
bp.ctrl_use_est = True
bp.ctrl_predict = True      # predict q_hat forward one step (eliminates 1-step delay)
bp.est_track_only = False
```

Note: `est_variant = 3` (ImuAndActuator) and `est_variant = 2` (Actuator) are
**not viable** for estimator-driven control — the torque model creates a
positive feedback loop through the 1-step prediction delay.  Measured again on
the current plant they are not viable in *observer* mode either: with the
catalogue tracker the Actuator variant reaches 116 deg RMS even open loop (it
has no gyro, so the unmodelled disturbance torque integrates freely), and the
Hybrid variant holds 0.54 deg RMS but with a 19.5 deg transient through a
tracker outage and a NIS of ~0 (over-conservative, not consistent).  See
`optimization/variant_comparison.py`.

The 1-step delay was the root cause: the controller reads `q_hat` from the
previous step (filter runs after controller in the step loop). Injecting a
1-step delay into observer mode reproduces the failure identically. Predicting
`q_hat` forward by one step before the controller eliminates most of the
divergence.

Performance: estimator-driven is ~20% more fuel and ~28× worse final rate
vs. observer mode (ctrl_use_est=False). Use observer mode for best performance;
estimator-driven for applications requiring closed-loop estimation.

## Tests

```bash
cd Python
PYTHONPATH=. env/bin/python -m pytest SAD_Project/tests/ -q
```

## Simulink

Each module ships a Level-2 C MEX S-function in `cpp/simulink/`. Build with MATLAB's `mex` against the module headers. See `../SAD_Project_SIMULINK_PLAN.html` for the module inventory and roadmap.

## Structure

- `cpp/` - C++ modules (core, dynamics, actuators, sensors, environment, control, mission, python_bindings, simulink)
- `python/` - pybind module output
- `SAD_Project/` - Python reference package (config, core, control, missions, tests)
- `tests/` - pytest suite
