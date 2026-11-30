# B — Filter configuration and corrected harness (Phase A + Phase B)

**Status: Phase A complete; Phase B complete. STOPPED for confirmation before
Phase C.**

Pins: branch `feasibility/filter-fp32`, base commit `6596100d`, MLX 0.32.3,
Python 3.11.16, macOS 27.2, seeds 7100+i, T=600 s, dt=0.1 s,
`sigma_trk = 0.0103 deg` (to confirm). Everything in
`feasibility/mlx_hybrid/filter_fp32/`; existing code untouched (the harness
imports the existing `phase2_mlx.QraBatch` and `phase2_qraukf.filter_port`).

---

## 1. Phase A — harness repair

### 1.1 What was wrong

1. **No lane dispersion.** `phase2_mlx.run_batch` replicated **one** C++
   stream across all `n_lanes`; N=2 and N=64 were identical by construction.
   `filter_fp32/lane_streams.py` now runs **one distinct C++ estimator-kernel
   lane per seed** (`run_estimator_kernel(1, 7100+i, ...)`), each with its own
   truth profile (`profile_dispersion=0.1`) and sensor-noise realization.
2. **Lane/ref indexing (the 83° figure).** The old fp32-vs-fp64 comparison
   used one reference array and a 2-D validity mask against a `(T,N,4)`
   history; the mask was applied to the wrong axis and the reference was
   broadcast. `lanes_mlx.compare_lanes` now compares each lane to **its own**
   C++ `q_hat` `(N,T,4)`, with the `(N,T)` mask transposed to `(T,N)`.
   The corrected V0 has `fp32-vs-C++ == fp32-vs-fp64` (they agree to the last
   digit), so the comparison is self-consistent.

### 1.2 Corrected baseline V0

All comparisons are **port q_hat vs the C++ q_hat of the same lane**, same
inputs and noise, 600 s; the gate is `0.05 sigma_trk = 5.15e-4 deg`.

| N | unique lanes (q0) | NumPy fp64 vs C++ | MLX fp64 vs C++ | fp32 vs C++ | fp32 vs fp64 | lanes over gate | first bad |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 2 | 2.41e-6° max / 1.58e-7 RMS | 2.41e-6 / 2.03e-7 | **178.20° / 92.46°** | 178.20 / 92.46 | 2/2 | 14.0 s |
| 8 | 8 | 2.41e-6 / 1.73e-7 | 2.41e-6 / 2.26e-7 | **179.51° / 88.60°** | 179.51 / 88.60 | 8/8 | 12.5 s |
| 64 | 64 | not run (time) | 2.96e-6 / 2.43e-7 | **179.98° / 87.95°** | 179.98 / 87.95 | 64/64 | 11.9 s |
| 1024 | 1024 | not run (time) | 2.96e-6 / 2.46e-7 | **180.00° / 87.84°** | 180.00 / 87.84 | 1024/1024 | 11.7 s |

- The fp64 port is at the C++ floor: **2.4–3.0e-6° max, 2.0–2.5e-7° RMS**.
  The NumPy and MLX fp64 errors agree; the port is not the 1.457° source.
- The fp32 filter fails at the **first valid frame** (11.7–14.2 s) and all
  lanes are over the gate; the max degrades with N because the worst lane is
  sampled (178.2 → 180.0).
- The old "1.457°" was the broadcast harness; the repaired V0 is 178–180°.
  This is a real fp32 failure, not a comparison artifact.

Reproducers:

```bash
PYTHONPATH=. timeout 600 ./Python/env/bin/python feasibility/mlx_hybrid/filter_fp32/phase_a.py --n 2
PYTHONPATH=. timeout 600 ./Python/env/bin/python feasibility/mlx_hybrid/filter_fp32/phase_a.py --n 8
PYTHONPATH=. timeout 600 ./Python/env/bin/python feasibility/mlx_hybrid/filter_fp32/phase_a.py --n 64 --no-numpy
PYTHONPATH=. timeout 600 ./Python/env/bin/python feasibility/mlx_hybrid/filter_fp32/phase_a.py --n 1024 --no-numpy
```

Data: `filter_fp32/data/lanes_N*_T600.npz` (gitignored); results
`filter_fp32/phase_a.json`.

---

## 2. Phase B — filter configuration

Source: `cpp/estimation/sad_qraukf.{h,cpp}`, `cpp/simulation/sad_single_run.cpp`,
`cpp/mission_batch/sad_mission_batch.{h,cpp}`, `cpp/estimation/sad_filter_bank.cpp`;
target values from `feasibility/mlx_hybrid/target_config.py`
(`target_bp()`, m0 of `bank_result_bank4_twohead_v2.json`).

### 2.1 States

The filter carries the quaternion `q` **outside** the covariance; the 9
covariance states are a tangent error state (`sad_qraukf.h:187-290`,
`sad_qraukf.cpp:84-94,497-500`):

| # | state | units | initial 1σ | note |
|---|---|---|---|---|
| 0–2 | attitude error δθ | rad | 1.0e-4 (`sqrt(p0_att=1e-8)`) | tangent at the current q; `q <- q ⊗ exp(δθ)` |
| 3–5 | gyro bias b | rad/s | 1.0e-4 (`sqrt(p0_bias=1e-8)`) | IMU-rate variant |
| 6–8 | tracker bias b_st | rad | 4.848e-5 (10 arcsec; `sqrt(p0_st=2.35044305390979e-9)`) | one head |

`q` is updated multiplicatively and renormalized; it is **not** a covariance
state. H6 (quaternion in P) is rejected: P is 9×9 and has no singular
quaternion block.

### 2.2 UT parameters and weights

Target m0 (`target_bp()`):

| parameter | value |
|---|---:|
| α | 0.0068190368860280475 |
| β | 2.0 |
| κ | 0.0 |
| γ (process-noise scale) | 208.1236087261761 |
| n / sigma points | 9 / 19 |
| λ = α²(n+κ)−n | **−8.999581506623523** |
| c = n+λ | **4.1849337647725804e-4** |
| wM[0] | **−21504.716711119996** |
| wC[0] | **−21501.71675761926** |
| wM[i]=wC[i], i>0 | 1194.7620395066665 |

The zeroth covariance weight is **large and negative** (`wC0 − wM0 = 3`), and
the 18 non-central weights are ~1195. This is the H3 cancellation candidate:
the weighted covariance is a difference of ~2e4-scale terms.

### 2.3 "QR", Cholesky, P vs S

The C++ filter is **covariance-form**, not square-root:

- `build_sigma` forms `Ps = 0.5(P+Pᵀ)` and takes an **Eigen LLT (Cholesky) of
  P** (`sad_qraukf.cpp:121-151`); sigma points `x0 ± sqrt(c) L[:,i]`.
- The measurement update forms `S = S0 + R0`, `S0 = Σ wC dz dzᵀ`,
  `Pxz = Σ wC (x−x0) dzᵀ`, `K = Pxz S⁻¹`, `P ← P − K Seff Kᵀ`
  (`:313-321,465-518`).
- The time update forms `Pbar = Σ wC dd ddᵀ` and adds diagonal process noise
  (`:752-786`).
- There is **no QR**, **no cholupdate**, and **no S carried across steps**;
  P is formed every step and Cholesky-factored in `build_sigma` for the next
  sigma points. S is formed only inside the measurement update.

So H1 is structurally plausible: the port's Cholesky is of **P**, whose
condition number is the square of the square-root factor's. The square-root
`tria` variants (V3/V4) are new numerics, not a port of existing C++ code.

### 2.4 Measurements

| item | value |
|---|---|
| dimension m | 3 (one star-tracker head) |
| form | vector quaternion measurement |
| model | `qm = q_meas ⊗ conj(exp(−b_st,i))`; `z = rotvec(qm ⊗ conj(q_sigma_i))` (`sad_qraukf.cpp:299-311`) |
| R | diagonal 3×3 `r_diag`; scalar `r_base` from `u.meas_sigma²` if >0, else `q_obs`, else rate-band σ² (`:210-221`) |
| target `q_obs` | 3.494442466140432e-11 rad² |
| estimator-kernel σ | bands 3.5e-6 / 8.1e-6 / 2.9e-5 rad; `hist_sigma` uses these |
| mission σ | constant 9.542429995328267e-5 rad (the mission overrides `sigma_static = spec.star.sigma = 1e-4`; the band table is masked) |
| availability | `q_valid = sto.valid && sto.fresh` (`sad_single_run.cpp:2052-2062`); dropout 5 %; Sun/Earth/rate validity in the sensor |
| rate | estimator kernel 0.1 s; mission 5 Hz track / 10 Hz settle; with `est_decimate=false` the filter runs per plant substep (57 838 calls/run) |
| gates | hard 5σ (`nis > 25`), bias-state gate 3σ, Huber δ=1.639638479084718 |

### 2.5 Q/R adaptation, floors, inflation

- Target `qraukf_adapt = False`; `q_factor = 1`; R is fixed at `r_base`.
- The C++ code **does** contain adaptation (`sad_qraukf.cpp:523-618`): a
  single-head 256-sample window for R, a two-head differential estimator, and a
  q-factor clamp. It is disabled by the target config; H4 is therefore **not
  active** unless a variant enables it.
- Covariance floors: `psd_clamp` floor 1e-18 only when LLT fails
  (`:101-119`); no per-step PSD clamp.
- Dropout coast: `coast_inflate = 1.05`, cap 50 steps (`:789-809`).
- Reset: after 10 consecutive hard rejects, or 3 consistent rejects
  (`reset_consistent_after=3`, tol 0.25) (`:401-445`).
- Symmetrization: after P update and Pbar.
- No jitter, no fading memory in the target.

### 2.6 Process model

- IMU-rate variant (`est_variant=1`, `rate_source=Imu`): for each sigma point
  `w = omega_meas − b_i`; `qpred_i = normalize(qs_i ⊗ exp(w dt))`; b and b_st
  are constant; no torque model, no RK4, no plant integration inside the
  filter (`sad_qraukf.cpp:711-741`).
- Process noise: `var_att = γ q_gyro dt q_factor`,
  `var_slow = γ q_bias dt q_factor`, `var_st = q_st dt q_factor`, added to the
  diagonal (`:758-771`). Target: `q_gyro=7.748e-10`, `q_bias=7.926e-13`,
  `q_st=1.63e-15`.
- The plant/sensor truth is separate (estimator kernel truth profile or the
  mission); the filter never integrates the plant.

### 2.7 Noise tables

- The filter has no lookup tables; it uses the scalar Q/R above and the
  per-frame `meas_sigma` supplied by the sensor.
- The estimator-kernel streams carry `sigma` from the catalogue bands
  (3.5e-6 / 8.1e-6 / 2.9e-5); the mission carries the constant 9.542e-5.
- The plant/sensor noise realizations come from the C++ sensor models; the
  Phase A harness uses one C++ lane per seed.

### 2.8 Additive switch point

Yes. `QraUkfParams` (`sad_qraukf.h:73-185`) already carries `alpha/beta/kappa/
gamma/q_* /p0_* /gate_* /adapt`. A new `formulation` enum/flag can branch in
`qraukf_step`/`step_impl<1>` (`sad_qraukf.cpp:180-847`), be exposed through
`BatchParams` (`sad_mission_batch.h:156-235`) and pybind
(`pybind_module.cpp`), and be set by `target_config`/a new C++ preset. The bank
members already rebuild `QraUkfParams` per member (`sad_filter_bank.cpp`), so a
variant can apply to the primary and the bank uniformly. This is an additive
change: default `formulation=0` keeps the current bit-identical path.

### 2.9 Bank context

The target config has `est_bank_n=4` (primary + bank1..3) with
`bank_w_lo=5.0`, `bank_w_hi=11.685642631987132`, `bank_coast_enter=10.0`,
`bank_coast_exit=0.12485864592498323`, `bank_handover=true`. Member 0 is the
primary above; bank 1/2/3 parameters are in `target_bp().bank1/2/3` (α, γ,
q_obs, q_gyro, q_bias, ρ, δ, gate 5, IMU rate). The Phase A streams run the
**primary** (estimator kernel); the 82.6 % C++ filter cost is the **four-member
bank**, so the speed accounting must specify which is being replaced.

---

## 3. Questions (batched; stop before Phase C)

1. **`sigma_trk`**: confirm **0.0103 deg** and that it is the target mission's
   track estimator RMS (primary/filter vs plant truth), not the bank-published
   q_hat vs primary. The gate 0.05σ = 5.15e-4 deg, 0.02σ = 2.06e-4 deg.
2. **"Track error vs C++ truth"**: confirm the precision metric is the angle
   between the fp32 q_hat and the **C++ q_hat** of the same lane/time (Phase A),
   and report the difference of their errors to the plant truth q separately.
   (Using q_hat vs plant truth directly would be ~0.01 deg, above the gate.)
3. **Primary vs bank**: Phase C/D reference = the **primary 9-state** QRAUKF
   (the estimator-kernel streams), or the **4-member bank**? The target mission
   publishes the bank; the C++ filter cost 82.6 % is the bank. The Phase A
   harness is primary-only.
4. **Measurement sigma**: certify with the estimator-kernel band σ
   (3.5e-6/8.1e-6/2.9e-5) or the mission constant 9.542e-5 (the
   `sigma_static=1e-4` override)? The answer changes cond(S)/the fp32 stress.
5. **Phase E scenario**: use the production mission (11 430 s, bank, roll,
   estimator-driven) with `est_decimate=true` (filter at the control rate,
   histories align) or `est_decimate=false` (57 838 filter calls/run) plus an
   additive per-substep history export? And is N=1024 × 11 430 s of C++
   per-lane streams acceptable (≈27 min) or should it use N=64 + distribution?
6. **Phase E per-lane histories**: `run_mission_batch` records only one run;
   approve N separate `run_mission_batch(1, seed+i, record_history=True)` calls
   (no C++ change), or an additive all-run history export?
7. **V2 UT variant** (α=1, κ=0, β=0, λ=0, 2n equal weights): if the fp64
   track/consistency differs from the current QRAUKF, approve the additive C++
   `formulation` option so the baseline is C++ running the same variant.
8. **Additive C++ changes**: approve a `QraUkfParams::formulation` enum +
   `BatchParams` field + pybind `def_readwrite` + a preset in `target_config`,
   defaulting to the current filter (bit-identical). No other C++ changes are
   planned for Phase C.
9. **Speed baseline**: the 3× end-to-end gate compares the fp32 GPU filter to
   the C++ **4-member bank** (82.6 % of runtime) or the primary filter only?
   The Phase A fp32 port is one member; a bank-port speedup must be multiplied.
10. **C++ filter floor**: accept the Phase A port-vs-C++ **2.4–3.0e-6 deg** as
    the fp64 floor for the filter (the C++ filter is the reference; a
    halved-`dt` estimator kernel changes the sensor/filter sequence, not a
    convergence limit)? If not, specify the tighter-tolerance rerun to use.
11. **Bank schedule**: the target `bank_w_lo=5.0` / `w_hi=11.6856` /
    `coast_enter=10.0` / `coast_exit=0.12486` (from
    `bank_result_bank4_twohead_v2.json`) — confirm these, not the 0.5/3.0,
    0.5/0.2 header defaults used in the older reports.
12. **Branch/base**: `feasibility/filter-fp32` at base `6596100d`; the Phase A
    data in `filter_fp32/data/` is gitignored (≈1 GB for N=1024). Confirm the
    storage/retention.

**STOP — end of Phase B.** No Phase C work has started; the next step is the
one-at-a-time precision bisection on the MLX CPU stream after the answers
above.