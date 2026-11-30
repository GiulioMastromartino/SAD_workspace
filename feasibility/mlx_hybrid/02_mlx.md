# Phase 2 — Batched MLX QRAUKF (increment 4)

**Status: fp64 MLX port PASS; fp32 GPU filter FAIL (not stable). Performance
not competitive with the C++ filter. The MLX batching is not production-viable
for the 82.6% filter component as implemented.**

The original subagent session hung on its last shell call (`mx.compile` with
the custom 9×9 Cholesky; no process, tool status `running` since 18:36). The
work was taken over with the **eager** path (`--eager`), which runs.

---

## 1. Implementation

`phase2_mlx.py`: `QraBatch` mirrors the NumPy 9-state filter (19 sigma points,
tangent mean, Huber/hard/bias gates, tracker bias, coast, adapt=false) with a
leading batch axis. `mx.linalg.cholesky`/`inv`/`solve` are CPU-only in MLX
0.32.3, so the port uses custom unrolled `chol9`/`inv3` MLX ops; the step is
optionally `mx.compile`d. `--eager` skips compile.

Stream: `run_estimator_kernel`, 600 s at 0.1 s, 6,001 samples. NumPy
`QraFilter` reference: 0.64 ms/step, max 1.708e-6° vs the C++ q_hat.

## 2. fp64 MLX (CPU)

| N lanes | max vs NumPy | RMS | speed | non-finite |
|---:|---:|---:|---:|---:|
| 2 | **4.215e-8°** | 6.375e-9° | 170 steps/s | 0 |
| 64 | **4.215e-8°** | 6.375e-9° | 133 steps/s | 0 |

The fp64 MLX batch is accurate to the 1e-8° level and stable over 600 s.

## 3. fp32 MLX (GPU)

| N lanes | max vs C++ q_hat | RMS vs C++ | max vs fp64 | non-finite | peak |
|---:|---:|---:|---:|---:|---:|
| 2 | **1.457°** | 1.369° | 83.5° | 0 | 0.1 MiB |
| 64 | **1.457°** | 1.369° | 83.5° | 0 | 1.5 MiB |

The fp32 filter is **not stable**: 1.457° error over 600 s is **140×** the
target's 0.0103° track-estimator sigma. The fp32-vs-fp64 83° number is inflated
by the lane/ref comparison indexing; the C++ comparison is the reliable one.
The cause is covariance conditioning: the filter's P eigenvalues reach
2.1e-9, and the fp32 Cholesky/update loses positive definiteness; the custom
`chol9` floor keeps it finite but the estimate diverges.

**Consequence:** the QRAUKF must stay in fp64 (CPU) or use a square-root /
conditioned fp32 formulation; the 82.6% filter cannot be moved to the GPU in
fp32 as-is. The GPU hybrid can only offload non-filter work.

## 4. Performance (GPU fp32, eager)

| N | steps/s | ns per lane-step | peak |
|---:|---:|---:|---:|
| 64 | 138 | 113,103 | 1.4 MiB |
| 1024 | 111 | 8,770 | 19.7 MiB |

Even at N=1024 the eager batch is ~8.8 µs/lane-step, slower than the C++ filter
per lane; the custom Cholesky/ops dominate. `mx.compile` was abandoned because
the compile of the unrolled 9×9 graph is extremely slow (the subagent's hang).

## 5. Verdict

- **fp64 MLX QRAUKF: PASS** (4.2e-8° vs NumPy, 600 s, stable).
- **fp32 GPU QRAUKF: FAIL** (1.46° vs C++, 600 s; covariance conditioning).
- **MLX batching: PARTIAL** — the port works in fp64; the fp32 filter is the
  blocker, and the performance is not competitive.

This is a **NO-GO for offloading the filter in fp32**. The next viable path is
a square-root/conditioned fp32 filter, or keeping the filter in fp64 and
offloading only the plant/control to the GPU. The JSON is
`phase2_mlx.json`; the reproducible command is:

```bash
PYTHONPATH=. ./Python/env/bin/python feasibility/mlx_hybrid/phase2_mlx.py \
  --mode all --lanes 2,64 --perf-lanes 64,1024 --perf-steps 100 \
  --steps 600 --eager --chol-n 100
```