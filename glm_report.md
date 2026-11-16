# GLM Report — Parallelization & SIMD in SAD Batch Kernel

## 1. Current architecture

- Kernel: `run_mission_batch` in `Python/SAD_Project/cpp/mission_batch/sad_mission_batch.cpp`
- Outer loop is **serial**:

```cpp
for (int run = 0; run < N; ++run) {
    ...
}
```

- Cross-run parallelism happens in Python via `ProcessPoolExecutor`/`ThreadPoolExecutor` (e.g. `diagnostics/mc8_workers.py`, `diagnostics/mc8_threads.py`).
- Intra-run SIMD comes from Eigen auto-vectorization and (optionally) Heyoka `force_avx512`.

## 2. Proposal evaluation

### P1 — SoA batching across runs (highest impact)

**Idea:** make the run index the vectorized dimension (SoA instead of AoS).

```cpp
// Option A: row-major so the run index is contiguous
using B3 = Eigen::Matrix<float, 3, Eigen::Dynamic, Eigen::RowMajor>;
// Option B (simplest, fastest): one contiguous 1-D array per component
float* pos_x; // aligned, length N_pad; ops are pure elementwise
```

**Correction:** `Eigen::Matrix<float,3,Dynamic>` defaults to column-major, so a row (components across runs) is strided by 3 floats → gather, not packet-load. Use Option A or (preferred) Option B, which removes Eigen storage-order subtleties entirely: every RK4 op becomes elementwise on aligned 1-D arrays, which the loop vectorizer handles trivially.

**Padding lanes** must be initialized to valid finite values (copy run 0), not left uninitialized — NaN padding poisons horizontal reductions, denormal padding burns cycles, and with `-ffinite-math-only` (P4) NaN lanes become formally UB.

**Evaluation:** Correct and high-value. `Vec3`/`Mat3` fixed-size ops barely fill SIMD lanes, so per-run state (~13 floats) leaves lanes idle. SoA turns one RK4 step into elementwise ops across N runs. Expected 3–6× on integrator. **Cost:** event-driven logic (phase transitions, burns) requires mask-and-select or compaction; non-trivial refactor.

### P2 — Mask-and-select + compaction for divergent runs

**Idea:** keep lockstep across runs; mask inactive lanes; compact active set every K steps.

**Evaluation:** Necessary companion to P1. Rare events favor masking at 4–8 lanes. Compaction avoids burning lanes on finished/crashed runs. Risk: overhead if events are frequent; must measure.

### P3 — Cached thruster pseudo-inverse (already done, verify B)

```cpp
// BatchParams
bool cached_alloc = true;  // precomputed pseudo-inverse (production)
```

**Evaluation:** Already production default. Legacy per-step JacobiSVD only used for A/B (`cached_alloc=false`). **Addition:** if MC runs inject per-run thruster failures/configs, the cached pseudo-inverse must be keyed per configuration — otherwise `cached_alloc=true` silently caches the wrong matrix for some runs. If `B` is global, ignore.

### P4 — Granular fast-math (not wholesale `-ffast-math`)

**Correction:** bundle flags granularly; `-ffinite-math-only` is dangerous for filter-consistency studies because it optimizes away `std::isfinite`/NaN guards — exactly how a diverging estimator silently corrupts NIS/NEES statistics.

```bash
-ffp-contract=fast        # FMA: most of the win, no semantic surprises
-fno-signed-zeros -freciprocal-math   # usually safe for MC
# avoid: -ffinite-math-only, -ffast-math unless measured necessary
```

### P5 — OpenMP with `schedule(dynamic)` inside C++

**Evaluation:** If parallelism moves into C++, dynamic scheduling is required on Apple Silicon to avoid E-core stragglers. On Apple clang, OpenMP isn't bundled (needs `brew install libomp` + `-Xpreprocessor -fopenmp -lomp`), or just use `std::thread` over chunks. Composes with SoA (OpenMP chunks × SIMD lanes). Currently not used; Python-level parallelism is preferred for process isolation.

### P6 — Verify SIMD with compiler remarks (SLP, not just loop vectorizer)

**Correction:** fixed-size Eigen ops are inline-expanded straight-line code — the loop vectorizer isn't what handles them, **SLP** is:

```bash
-Rpass=loop-vectorize -Rpass-missed=loop-vectorize -Rpass-analysis=loop-vectorize
-Rpass=slp-vectorizer    # this is where the current RK4 chain shows up
```

**Evaluation:** Cheap, high-value diagnostic. Confirms where lanes actually go before investing in SoA. Recommended first step.

### P7 — Equivalence harness before refactoring (addition)

Gate P1/P4 on statistics, not bit-identity (FMA contraction alone changes bits). Same seeds before/after → compare trajectories with tolerance **and** the NIS/NEES distributions within MC error bars. Turns the "explicit decision" on P4 from vibes into a test.

### P8 — heyoka batch mode spike first (addition)

heyoka natively integrates N ODE systems in SIMD lockstep (batch mode) with event support — essentially P1+P2 as a library. If the dynamics can be expressed in heyoka (they can if already using it for propagation), this could replace the hand-rolled SoA refactor. Custom SoA RK4 still wins if tight control over attitude/mask logic is needed, but measure heyoka-batch before writing ~2k lines.

## 3. Recommendation order (revised)

1. P6 with SLP flag → confirm where lanes actually go.
2. Equivalence harness (P7) → baseline distributions.
3. heyoka batch-mode spike (P8) → 1-day measurement, not a commitment.
4. P4 granular flags, gated on harness.
5. P1+P2 with Option B layout + compaction, gated on ≥3× integrator speedup and harness pass.
6. P5 (threads in C++) only after P1 lands — composition order matters, SIMD first.

## 4. Relevant snippets

Serial loop (sad_mission_batch.cpp):
```cpp
for (int run = 0; run < N; ++run) { ... }
```

Cached allocator flag (sad_mission_batch.h):
```cpp
bool cached_alloc = true;  // precomputed pseudo-inverse (production)
```
