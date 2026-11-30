# Phase 2 — Bank-published mission comparison (increment 2c)

**Verdict: PASS.** The four-member QRAUKF bank replayed on the full target
mission reproduces the C++ **bank-published** estimate (`hist_q_bank`,
`est_pub_q_`) to **7.09e-3° max / 2.95e-4° RMS** over the 11,430 s mission
(57,186 control steps). The primary estimate (`filters[0].q` vs `hist_qhat`)
matches to **2.00e-3° max / 3.44e-5° RMS**; the worst point is the known
frame gate event at t = 2625.3 s. The per-member published fractions are
**bit-identical** to `bank_pub` (56,804 / 0 / 0 / 382 samples), and the first
valid step (146, t = 22.5 s) matches exactly. No filter divergence (the
primary debug run recorded 0 Cholesky failures in 57,040 steps). The former
constant 180° was a comparison bug (`qnorm` on a 2-D slice used the Frobenius
norm), not a filter problem.

No C++ was modified and `sad_py` was not rebuilt in this turn.

---

## 1. Method

### 1.1 Mission and streams

`target_bp(history=True)`, `est_decimate=True`, seed 7100: 57,186 control
steps over 11,430.3 s (68 × 0.1 s detumble/slew, 57,117 × 0.2 s track).
Recorded streams used verbatim:

| stream | use |
|---|---|
| `hist_q_meas` (4/step) | frame quaternion fused by the filter |
| `hist_st_valid` & `hist_st_fresh` (1/step) | `q_valid` (both must be set) |
| `hist_st_sigma` (1/step) | reported tracker sigma, **9.542429995328267e-05 rad** constant |
| `hist_omega_imu` (3/step) | IMU rate input |
| `hist_qhat` (4/step) | **primary** QRAUKF estimate (comparison A) |
| `hist_q_bank` (4/step) | **bank-published** `est_pub_q_` (comparison B) |
| `bank_pub` (N × 4) | per-run published fraction per member |

### 1.2 Replay rules

- **Member 0** is the primary filter. It receives the reported sigma
  (`use_sigma=True`), exactly like `qraukfi_.meas_sigma = sto_.sigma`.
- **Members 1–3** are stepped exactly as `sad_single_run::step_filter_bank_`
  does for the single-head configuration: `meas_sigma = 0`, `st_rate = 0`,
  i.e. they use their own tuned `q_obs` (not the rate-banded sigma). Passing
  the omega rate into the extras was an earlier script bug; the C++ bank path
  explicitly zeroes `st_rate`.
- **dt** is the forward timestamp difference rounded to 1e-6 s. C++ passes
  the exact control dt (0.1 / 0.2 s); the recorded timestamps carry ~1e-12
  round-off, which is enough to flip the 10 s coast threshold by one step.
- **Schedule**: the target bp's actual values, taken from
  `bank_result_bank4_twohead_v2.json`:

  | parameter | value |
  |---|---:|
  | `bank_w_lo` | 5.0 °/s |
  | `bank_w_hi` | 11.685642631987132 °/s |
  | `bank_coast_enter` | 10.000000000000002 s |
  | `bank_coast_exit` | 0.12485864592498323 s |
  | `bank_handover` | true |
  | `est_bank_n` | 4 |

  These are **not** the `FilterBankParams` defaults (0.5 / 3.0 °/s, 0.5 / 0.2 s)
  quoted in the task header. The mission runs the optimised vector, and because
  `ctrl_use_est=true` the published member feeds the controller, so the port
  must use these exact numbers to reproduce the same trajectory. With them the
  port's schedule matches `bank_pub` exactly (§2.4).
- **Cold-start handover**: C++ semantics — on a switch, copy q / bias /
  tracker bias / P only into an **uninitialised** member
  (`filter_bank_handover`). It never fired (0 copies): all four members are
  stepped every sample and initialise together at the first frame, so every
  member is warm at every switch.

### 1.3 Port fidelity fix (member 3)

`qraukf_port.QraFilter` was missing the C++ `reset_consistent_after` rule
(`QraUkfParams` default 3, `reset_consistent_tol` 0.25): after consecutive
hard rejects whose innovations agree, the filter re-anchors to the frame
instead of waiting for the 10-sample streak. This branch has no effect on the
primary (0 hard rejects in 57,186 steps, numbers unchanged), but the extras
run with `q_obs ≈ 1e-11` and reject often. Member 3 had 6,000 hard rejects /
16 consistent resets; without the branch its mission residual was
**0.0976° max / 0.0632° RMS**, with it **7.09e-3° / 4.56e-3°** (§3). The fix is
in `feasibility/mlx_hybrid/qraukf_port.py`.

### 1.4 Comparison definitions

For each step from the first valid frame (146):

- comparison A: angle between `filters[0].q` and `hist_qhat`;
- comparison B: angle between `filters[want].q` (the published member) and
  `hist_q_bank`;

both as `2·acos(|q_a·q_b|)` with row-wise normalisation, in degrees. The first
valid step is the first index with `hist_st_valid && hist_st_fresh`; before it
the C++ publishes the uninitialised member 3 (identity propagated by IMU), so
no meaningful comparison exists there.

---

## 2. Results (`phase2_bank_mission.json`)

### 2.1 First valid step

| item | value |
|---|---:|
| first valid step | **146** |
| t | **22.499999999999844 s** |
| `filters[0].q · hist_qhat` at step 146 | **1.0000000000000002** |

### 2.2 Primary `q_hat` vs `hist_qhat` (11,430 s)

| statistic | value |
|---|---:|
| max | **2.0017931656885557e-03°** (step 13,160, t = 2625.3 s) |
| RMS | **3.436328086949776e-05°** |
| median | **4.182619578303746e-06°** |
| checkpoints | 4.5e-6° at 2874 s, 3.8e-6° at 5726 s, 6.8e-6° at 11,430 s |

The single 2.0e-3° point is the known t = 2625.3 s frame gate event; it decays
immediately. This reproduces `phase2_filter_debug.py` (2.0e-3° transient,
~1e-5° elsewhere). The frame measurement itself differs from `q_hat` by
**0.505° max / 0.0429° RMS** (3-D), so `q_hat` is doing real filtering, not
copying the frame.

### 2.3 Bank-published `q` vs `hist_q_bank` (11,430 s)

| statistic | value |
|---|---:|
| max | **7.092436172027849e-03°** (step 41,843, t = 8361.9 s) |
| RMS | **2.949860763922154e-04°** |
| median | **4.182619578303746e-06°** |

The overall max/RMS are dominated by the 236 samples where member 3 is
published; on the 99.33 % of samples where member 0 is published the bank
estimate is the primary estimate and the error is the 2.0e-3° / 3.3e-5° row
below.

### 2.4 Per-member validation and published fractions

| member | published steps | fraction (port) | fraction (`bank_pub`) | max ° | RMS ° |
|---:|---:|---:|---:|---:|---:|
| 0 (primary) | 56,804 | 0.9933200433672578 | 0.9933200433672578 | 2.0018e-03 | 3.2822e-05 |
| 1 (mid rate) | 0 | 0 | 0 | — | — |
| 2 (high rate) | 0 | 0 | 0 | — | — |
| 3 (coast) | 236 | 0.0066799566327422795* | 0.0066799566327422795 | 7.0924e-03 | 4.5577e-03 |

\*member 3 has 382 scheduled steps in total: 146 before the first frame plus
236 after it (1 at t = 7626.9 s and 235 at t = 8314.9–8361.9 s). The fraction
column counts all 382.

The port fractions are **identical** to `bank_pub` (difference 0.0 on every
member). The old JSON reported 0.927 / 0.073 only because it ran `n_use=2000`
(the first 400 s), not because of a schedule mismatch.

Members 1 and 2 are never selected on this mission: the only 72 steps above
5 °/s are t = 2.0–12.5 s (peak 59.4 °/s at 7.9 s), all before the first valid
frame, where the schedule is in coast (member 3). After acquisition the peak
rate is 2.55 °/s, below `w_lo`. Their parameters remain validated by the 600 s
estimator-kernel replay (`phase2_bank.py`, re-run with the patched port):

| member | kernel replay max | kernel replay RMS |
|---:|---:|---:|
| 0 | 2.4148e-06° | 1.3930e-07° |
| 1 | 1.9067e-04° | 3.7011e-05° |
| 2 | 2.4148e-06° | 1.4456e-07° |
| 3 | 6.0494e-04° | 1.4557e-04° |

(That replay runs each member as the primary with the reported sigma; it is a
parameter validation, not the `q_obs` mission path. The mission comparison
above is the first direct test of the `q_obs` path.)

### 2.5 Schedule match

```
port counts   [56804, 0, 0, 382]   n = 57186
mission       [0.9933200433672578, 0, 0, 0.0066799566327422795]
port          [0.9933200433672578, 0, 0, 0.0066799566327422795]
difference    [0.0, 0.0, 0.0, 0.0]
```

### 2.6 The two bugs behind the old 180°

1. **The 180° itself: `qnorm` on a 2-D slice.** The summary did
   `qnorm(q0[start:n_use])`; `np.linalg.norm` of an `(N,4)` array is the
   Frobenius norm, so every row was divided by the norm of the whole matrix
   (~1/√N). The row dot products collapsed to ~5.4e-4 and `2·acos` gave a
   constant **179.93819225211305°** on both comparisons. Replaced by row-wise
   normalisation (`row_unit`) in `phase2_bank_mission.py`.
2. **Wrong member inputs.** The extras were stepped with
   `rate=|omega|, use_sigma=False`, which selects the rate-banded sigma
   (2.8e-6–2.9e-5 rad) instead of the bank's tuned `q_obs`
   (1.14e-11–1.48e-10). The C++ bank passes `meas_sigma=0, st_rate=0`; the
   port now does too.

The old diagnosis that `hist_qhat` is the primary and `qpub` the selected
member was correct; the published comparison simply needed `hist_q_bank` (and
the row-wise angle).

---

## 3. Member-3 residual (the only non-primary published samples)

Member 3 is the coast member: `q_obs = 1.2356169511219823e-11`,
`gamma = 16.4303`, `huber = 2.0603`. On the mission it hard-rejects 6,000
frames and re-anchors 16 times; between frames it is effectively open loop.

On its 236 published steps (47 s of coast):

| quantity | value |
|---|---:|
| port member 3 vs C++ `hist_q_bank`, RMS | **4.5577e-03°** |
| port member 3 vs C++ `hist_q_bank`, max | **7.0924e-03°** |
| port member 3 vs truth, RMS / max | **0.141866° / 0.289004°** |
| C++ member 3 vs truth, RMS / max | **0.139700° / 0.285236°** |
| **port-vs-C++ as fraction of the filter's own truth error** | **3.3 % RMS / 2.5 % max** |

So the 7.1e-3° is not a semantic mismatch: both filters carry a ~0.14° coast
error against truth, and the port reproduces the C++ member to ~3 % of that.
The residual is accumulated numerically over 8,300 s of near-open-loop
updates (the one-step coast episode at t = 7626.9 s already shows 5.9e-3°),
not a schedule or parameter error. For context, the C++ `q_bank` differs from
the primary `qhat` on these coast steps by 0.0371° max / 0.02154° RMS, which is
exactly why comparing the published q to `hist_qhat` was the wrong test.

---

## 4. Verdict

**PASS.**

- schedule: exact (counts and fractions identical to `bank_pub`);
- first valid step: exact (146, 22.5 s, first q to 1e-15);
- primary `q_hat`: 2.00e-3° max / 3.44e-5° RMS over 11,430 s;
- bank-published q: 7.09e-3° max / 2.95e-4° RMS; member 0 (99.33 % of
  samples) 2.00e-3° max / 3.28e-5° RMS; member 3 (0.67 %, coast) 7.09e-3° max
  / 4.56e-3° RMS, which is 3.3 % of that filter's own 0.14° truth error.

Explicit limits, not failures: members 1 and 2 are never selected by this
mission (no post-acquisition rate-band crossing), so their mission-stream
`q_obs` path is untested; their parameter validation is the 600 s kernel
replay. The member-3 residual is numerical sensitivity of a near-open-loop
filter, reported rather than hidden.

## 5. Files and reproduction

```
cd feasibility/mlx_hybrid
PYTHONPATH=../..:../../Python/SAD_Project ../../Python/env/bin/python \
    phase2_bank_mission.py 7100
```

- `phase2_bank_mission.py` — corrected replay/comparison (row-wise angles,
  exact dt, C++ extras inputs, cold handover, per-member report).
- `phase2_bank_mission.json` — the numbers above.
- `qraukf_port.py` — added the C++ `reset_consistent_after` /
  `reset_consistent_tol` re-anchor (primary unchanged: 0 rejects).
- `phase2_bank.py` / `phase2_bank.json` — 600 s member replay, unchanged.

No C++ source was touched and `sad_py` was not rebuilt.