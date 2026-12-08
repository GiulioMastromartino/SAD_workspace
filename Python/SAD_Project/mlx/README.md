# MLX Monte Carlo Batch — SAD QRAUKF Project

Python + Apple MLX port of the SAD C++ mission batch (`cpp/mission_batch/`).
Runs N-run Monte Carlo on the Metal GPU with batched MLX arrays.

## Files

| File | Purpose |
|------|---------|
| `model_mlx.py` | MLX physics kernel: dynamics, kinematics, sun, Q-PD controller, thrusters, mission sequencer, QRAUKF estimator, sensors |
| `mc_mlx.py` | Monte Carlo driver: batched GPU execution, KPI accumulation, summary output |
| `validate_mlx.py` | Validation: finite/range checks, determinism check |
| `README.md` | This file |

## Prerequisites

```bash
pip install mlx numpy
```

MLX requires Apple Silicon (M1/M2/M3) with macOS. The code runs on the GPU
(`mx.gpu`) by default.

## Quick Start

```bash
cd Python/SAD_Project/mlx

# Run N=1000 Monte Carlo, seed 100042, horizon 1000 s
python mc_mlx.py 1000 100042 1000

# With QRAUKF estimator enabled
python mc_mlx.py 1000 100042 1000 1.0 estimator

# Noise-free run
python mc_mlx.py 1000 100042 1000 1.0 baseline nonoise

# Validate (finite/range/determinism checks)
python validate_mlx.py 100 100042
```

## CLI Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| N | 1000 | Number of Monte Carlo runs |
| SEED | 100042 | Random seed (common random numbers) |
| HORIZON | 1000.0 | Mission horizon [s] |
| DT_TRACK | 1.0 | Track-phase step size [s] (detumble/slew fixed at 0.1 s) |
| MODE | baseline | `estimator` enables QRAUKF; `baseline` runs open-loop control |
| NOISE | true | `nonoise` disables sensor/process noise |

## Precision

MLX on Metal GPU is float32-only. To avoid ~1e-4 relative error at LEO
positions (~7000 km), all positions are in **km** and velocities in **km/s**.
This keeps absolute position error under ~1 m, which is adequate for Monte
Carlo statistics.

Validated against the C++ float64 kernel (see `validate_mlx.py`).

## Architecture

### Batch dimension
All MLX arrays carry the run index N as the first axis:
- `(N, 3)` for vectors (position, velocity, rate, torque)
- `(N, 4)` for quaternions (scalar-last)
- `(N, 3, 3)` for per-lane matrices (covariance, DCM)

### Per-lane control flow
Mission phases (detumble/slew/track) diverge per run. Branching uses
`mx.where` with expanded conditions `(cond)[:, None]` so MLX can broadcast
(N,) conditions against (N,4) values.

### Graph size control
`mx.eval()` is called every `EVAL_EVERY` steps (default 200) to limit the
MLX computation graph size and control GPU-CPU sync overhead.

### Physics step
The compiled physics step (`mx.compile`) combines:
1. Mission sequencer (detumble → slew → track FSM)
2. Q-PD attitude controller (step-aware implicit gains)
3. Thruster allocation (pseudo-inverse with saturation)
4. RK4 plant integration (translational + rotational EOM)
5. QRAUKF estimator (optional)

## Known Limitations

1. **Float32 precision**: Positions in km give ~1 m absolute error at LEO.
   Suitable for MC statistics; not for precision trajectory analysis.
2. **Thruster allocation**: Uses pseudo-inverse (least-squares) rather than
   the full L1 block allocator from the C++ kernel. Delivers the wrench in
   the least-squares sense; saturation scaling is applied.
3. **No online tuning**: The QRAUKF-002 online CMA-ES tuning hook is not
   ported. Baseline batch only.
4. **No trajectory storage**: Only KPIs are accumulated; no per-step
   trajectory is kept (memory would be GBs for large N).
5. **Determinism**: MLX random ops use a global RNG; results are reproducible
   for the same seed but may differ from the C++ kernel's RNG stream.

## Performance

Typical performance on Apple M2 Pro:
- N=1000, horizon=1000 s: ~1-2 s wall (1-2 ms/run)
- N=10000, horizon=1000 s: ~10-20 s wall (1-2 ms/run)

Significantly faster than the C++ sequential batch (~10-50 ms/run on CPU).

## Comparison with astrograd/mlx

This port follows the same pattern as `External/astrograd/mlx/`:
- `model_mlx.py` ↔ `model_mlx_batch.py` (physics kernel)
- `mc_mlx.py` ↔ `mc_mlx.py` (Monte Carlo driver)
- `mx.compile` for the physics step
- `mx.eval()` every EVAL_EVERY steps
- Batch dimension N as first axis

Key differences from astrograd/mlx:
- SAD includes Q-PD controller, mission sequencer, QRAUKF estimator
- SAD uses km units (astrograd uses m)
- SAD thrusters: 12-jet monoprop (astrograd: MTQ + reaction wheels)
- SAD disturbances: gravity gradient + magnetic dipole (astrograd: full drag/SRP/albedo/third-body)
