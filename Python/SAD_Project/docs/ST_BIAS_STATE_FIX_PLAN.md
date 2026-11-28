# Star-tracker bias: fix plan for the per-head and common-mode deficiencies

Status: **proposed, not implemented**.  Follows the 9-state implementation
recorded in `ST_BIAS_STATE_PLAN.md` section 7.

The 9-state filter is mathematically sound, but its two acceptance failures are
not tuning problems:

1. the two star sensors draw **independent** biases, while the filter has
   **one** tracker-bias state;
2. the **common mode** of those biases is a gauge freedom: no filter can
   estimate it without an independent attitude reference.

This plan separates the two.  It fixes what can be fixed (the per-head
differential and the diagnostics), states what cannot (the absolute common
mode), and puts a measured floor under the 13" target before more code is
written.

## 1. What is actually broken

| # | deficiency | evidence |
| --- | --- | --- |
| D1 | the sensor draws one bias per head; the filter has one `st_bias` | `sad_single_run.cpp:718` seeds the second head independently; `sad_qraukf.h:175` has one state; the two `qraukf_step` calls in `sad_single_run.cpp` share it |
| D2 | the common-mode bias is unobservable | the estimate stays at 0.05-0.23" against 5-12" drawn biases (`ST_BIAS_STATE_PLAN.md` section 7) |
| D3 | the 13" target may be below the measured fused floor | no-bias two-head quiet is 16.0" with the shipped bank; 13" leaves no room for the common-mode bias |

D1 is a modelling error and is fixable.  D2 is a property of the measurement
geometry, not a bug.  D3 is a budget question that must be settled before the
filter work, or the project will chase a target the sensor cannot meet.

## 2. What is observable

For one head the measurement residual is, to first order,

```
z = dtheta - b_st
```

where `dtheta` is the attitude error and `b_st` the constant body-frame tracker
bias.  A constant body rotation `c` gives `dtheta = c`, `b_st = c`, `z = 0` at
every step: it rotates the whole attitude trajectory and leaves the body rate
unchanged.  That is a gauge direction, not an estimation problem.

For `N` heads the measurement set is `z_j = dtheta - b_st[j]`:

* the **common mode** `mean_j b_st[j]` (equivalently, the attitude gauge) is
  unobservable;
* the **N-1 differentials** `b_st[j] - b_st[0]` are observable.

Consequences:

* a single state can only estimate one scalar bias; with two independent heads
  it fits a compromise and cannot remove the differential;
* any number of star trackers still leaves the common mode unobservable — a
  third head does **not** fix it;
* an independent attitude reference would fix it, but it must be accurate at
  the 10" level to be useful.  The available attitude references are the
  commanded target (0.1-1 deg) and a hypothetical sun/horizon sensor
  (arcminutes); neither is close.

So the fix is **per-head states plus a declared gauge**, not a better single
state and not a cleverer integrator.

## 3. Target decision (needed before implementation)

The two possible goals imply different acceptance criteria:

| goal | what is achievable | acceptance change |
| --- | --- | --- |
| **A. attitude accuracy** (recommended) | per-head states remove the differential; the common mode stays at the prior; fused attitude improves by the differential term and during one-head outages | #4 becomes "the per-head difference matches the drawn difference"; #2 uses the measured floor |
| **B. absolute bias estimate** | impossible with the current sensor suite; needs an independent 10" reference | system-level sensor/trade study, not a filter change |

The original #4 ("the fused bias estimate lands near each head's drawn bias")
is goal B.  Under goal A it must be rewritten; otherwise the plan will keep
failing against a quantity the hardware cannot observe.

### 3.1 Floor audit (phase 0)

The plan's 12" estimate splits the fused error into bias (`10/sqrt2` = 7.1")
and noise (`14/sqrt2` = 9.9").  The measured no-bias floor in the shipped
two-head point is 16.0", so the 13" target is `sqrt(floor^2 + common^2)`
inconsistent with the current filter.  Phase 0 measures:

* per-head frame noise (in-band) and the fused two-head no-bias quiet;
* the quiet split between both-heads, one-head, and coast samples;
* the per-head and averaged bias 3D norms (uniform ±10" gives 10" per head,
  7.1" for the average).

The target is then one of:

```
A2a  quiet <= 13"                     (only if the no-bias floor is <= 10.9")
A2b  quiet <= sqrt(floor^2 + 7.1^2)   (floor-audited target, expected ~17.5")
A2c  improve the sensor/mounting      (if 13" is a hard requirement)
```

Do not start phase 1 until A2a/b/c is chosen.

### 3.2 Current numbers (the starting point)

From `results_opt/st_bias_state_check.json` (shipped `bank_current.json`,
two-head fused point, 0.2 s, seeds 600000-600005):

| quantity | 6-state | 9-state |
| --- | ---: | ---: |
| quiet per-sample median, bias_max 10" [arcsec] | 20.4 | 20.4 |
| quiet per-sample median, bias_max 0 [arcsec] | 16.0 | 16.0 |
| bias estimate vs head 1 drawn [arcsec] | 5.6 | 5.6 |
| bias estimate vs head 2 drawn [arcsec] | 6.2 | 6.2 |
| no-bias state estimate [arcsec] | 0 | 0.06 |

The in-band per-head frame is ~19.4" 3D (`st_meas_rms_band`).  The gap
`sqrt(20.4^2 - 16.0^2) = 12.6"` is the bias term the state is supposed to
remove; the average-bias 3D norm is 7.1", so per-head states can at best take
the biased median to `sqrt(16.0^2 + 7.1^2) = 17.5"`.  Reaching 13" requires
the no-bias floor to fall to 10.9" first.

Phase 0 must add two options to `diagnostics/check_st_bias_state.py`:
`--heads {1,2}` (set `st_secondary = 0` for 1) and `--bias-max` (the current
script hard-codes 10" and 0 in two blocks).  Record the no-bias 1-head and
2-head medians, the frame band, and the both-head/one-head/coast split.

## 4. Design: per-head QRAUKF

### 4.1 State

```
x = [ dtheta (3) | b_gyro (3) | b_st[0] (3) ... b_st[N-1] (3) ]
```

* `N = 1` is the current 9-state filter (19 sigma points).
* `N = 2` is the fused point: 12 states, 25 sigma points, `P` 12x12.
* `kMaxStHeads = 2` (`N = 3+` is not needed by the mission; keep the loop
  general but cap the storage).

The tracker-bias blocks are constant per run:

```
P[i,i] += q_st * dt          for every b_st block
```

with `q_st` the same bias-stability floor as today.

### 4.2 Measurement model

For the head `j` that produced the frame:

```
q_meas_j_corrected = q_meas_j (x) conj(exp(-b_st[j] / 2))
z_j = rotvec(q_meas_j_corrected (x) conj(q_sigma))
```

The correction stays inside the sigma-point loop, one bias block per head.
`QraUkfInput` gains `int st_head = 0`; `QraUkfOutput` publishes
`st_bias_hat[kMaxStHeads]` (the first `N` valid).

The simulation's second-head call (`sad_single_run.cpp`,
`i2.q_meas = catalogue_out2_.q_meas`) sets `i2.st_head = 1`; the filter-bank
`step_member` does the same for its second measurement.

### 4.3 Initialisation and gauge

The first epoch fixes the gauge.  If both heads are valid:

1. align the two quaternion signs (scalar part positive);
2. set `q_hat` to the normalised average (Markley or the simple normalised
   sum for two nearly equal frames);
3. set every `b_st[j] = 0`, `P` blocks to `p0_st`.

If only one head is valid, the gauge is that head; the other state starts at
zero and the differential becomes observable when its first frame arrives.

This is the honest choice: the average of the two biases is the part the
attitude absorbs, and the per-head states represent the deviations from it.
The filter must **not** try to drive the common mode to the drawn values; the
data cannot support it.

### 4.4 Consistency / NEES

`nees_P` is 12x12.  `qraukf_nees` keeps using the attitude + gyro 6x6 block;
the bias block has an unobservable sum direction and must not enter a NEES
against truth unless the reference fixes the gauge.  Document this next to the
function.

### 4.5 API and storage

```cpp
struct QraUkfParams {
    int    n_st_heads = 1;      // 1 = current 9-state, 2 = fused
    double q_st       = 1.63e-15;
    double p0_st      = 2.35044305390979e-9;
};

struct QraUkfState {
    Vec3 st_bias[kMaxStHeads];
    QraUkfMat P;                 // 12x12; only the top-left kN_eff is used
};

struct QraUkfInput  { int st_head = 0; };
struct QraUkfOutput { Vec3 st_bias_hat[kMaxStHeads]; };
```

`kN_eff = 3 + 3 + 3 * n_st_heads`; the sigma builder and every loop use
`kN_eff`, not the storage bound.  The PSD/LLT path works on the
`kN_eff x kN_eff` block and leaves the unused rows zero.

`BatchParams` gains `qraukf_n_st_heads` (default 1), `qraukf_q_st` and
`qraukf_p0_st` already exist.  The fused point sets `n_st_heads = 2`.

## 5. Work breakdown

Each phase ends with a gate; do not start the next one until it is green.

### Phase 0 — floor audit (no filter changes)

* Run `diagnostics/check_st_bias_state.py` with `bias_max = 0`, `n_st = 1`
  and `n_st = 2`, both-heads and one-head masks.
* Report the per-head frame noise, the fused no-bias floor, and the
  common-mode 3D norm.
* Choose A2a/b/c from section 3.1.
* **Gate:** a one-page table in this document; no code.

### Phase 1 — per-head core

Files: `cpp/estimation/sad_qraukf.{h,cpp}`.

* Add `kMaxStHeads`, `n_st_heads`, `st_bias[]`, `P` 12x12, `st_head`.
* Generalise `build_sigma`, `mean_tangent`, the measurement correction, the
  time update, the rate update, the coast and the non-finite guards to
  `kN_eff`.
* Keep `n_st_heads = 1` bit-compatible with today's 9-state filter (regression
  test: a 1-head run must match the current kernel to its old tolerances).
* **Gate:** new synthetic tests: two different biases with a known attitude
  move each state toward its own bias; with an unknown attitude the
  differential converges and the common mode stays at the prior.

### Phase 2 — simulation, snapshot, KPI

Files: `sad_single_run.{h,cpp}`, `sad_sensor_catalogue_startracker.*`.

* Set `i2.st_head = 1` in the fusion path.
* Initialise `q_hat` from the average of the first valid frames (4.3).
* Snapshot version 5: `st_bias[2]`, 12x12 `P`, `n_st_heads`.
* KPI: per-head estimate, per-head drawn bias, **difference error**
  (`(b_st[1]-b_st[0]) - (theta[1]-theta[0])`), common-mode estimate (known
  unobservable; report it, do not gate it).
* **Gate:** the restored run is identical; the KPI is finite; the no-bias run
  leaves the states at ~0.

### Phase 3 — batch, bindings, online port

Files: `mission_batch/*`, `python_bindings/pybind_module.cpp`,
`optimization/online_qraukf.py`.

* `BatchParams`: `qraukf_n_st_heads`, per-head KPI arrays.
* `est_kernel`: pass the head index.
* Numpy port: same 12-state recursion; `test_numpy_filter_matches_cpp` must
  pass for `n_st_heads = 2`.
* **Gate:** Python tests + the 1-head parity regression.

### Phase 4 — ABI and Simulink

Files: `Matlab/simulink/abi/sad_simulink_core.cpp`, `Matlab/contract/*`,
`SIMULINK_QRAUKF_PORT/*`.

* Estimator state blob v4: `st_bias[2]`, 12x12 `P`, head count.
* Bus `st_bias` becomes `[3 2]` or two fields; `QraUkfInput` gains `st_head`.
* `st_bias_hat` becomes the per-head array; the model's second head sets it.
* Regenerate the golden traces and rebuild `qraukf_port.slx`; the parity gates
  must pass on all nine scenarios.
* **Gate:** `run_abi_tests`, `qraukf_parity`, `qraukf_model_parity_all`.

### Phase 5 — acceptance and documentation

* Run the fused point with `n_st_heads = 2`, `bias_max = 10"`, 6 seeds.
* Compare against the 6-state, the 9-state, and the no-bias floor.
* Update `ST_BIAS_STATE_PLAN.md` section 7 and this document with the measured
  table.
* **Gate:** A1/A3/A5/A6, plus A2a/b/c and the revised A4.

## 6. Acceptance (revised)

| # | criterion | change |
| --- | --- | --- |
| A1 | `test_qraukf`, `run_cpp_tests`, `run_abi_tests`, `test_tierb`, `test_loop`, `qraukf_parity`, `qraukf_model_parity_all` green | unchanged |
| A2 | fused quiet <= 13" **or** the floor-audited target **or** a sensor/mounting change | phase 0 decides |
| A3 | flight point unchanged within noise | unchanged |
| A4 | **difference** `(b_st[1]-b_st[0])` matches `(theta_1-theta_0)` within 3" per axis; the common mode is reported, not gated | replaces the absolute-bias wording |
| A5 | `bias_max = 0`: states stay ~0 and the quiet numbers are unchanged | unchanged |
| A6 | the 1-head `n_st_heads = 1` path is bit-compatible with the current 9-state kernel | new regression |

If absolute bias is a hard requirement (goal B), add A7: an independent
attitude reference with a 1-sigma error <= 3", otherwise A4 cannot be met;
that is a sensor/system change outside this filter plan.

## 7. Cost and risks

* Sigma points: 25 vs 19 (1.32x vs the current 9-state) and 25 vs 13 (1.92x
  vs the 6-state).  The bank runs up to four filters, so this is a real
  flight-CPU item.
* `P` becomes 12x12; the conditioning is worse than 9x9 because the common
  mode has no information.  Use the `kN_eff` block, a floor in `psd_clamp`,
  and never invert the full 12x12 for the NEES.
* The both-head fused attitude may improve little: the differential is already
  averaged out by fusing both heads.  The real gains are (a) one-head outage
  correction, (b) correct per-head diagnostics, (c) not forcing one state to
  fit two independent biases.  Phase 0 quantifies this.
* If A2a is kept and the floor audit says the no-bias floor is 16", the target
  is not reachable by any bias filter; the honest options are A2b or a
  sensor/mounting change.  Do not tune the filter to hide a floor.

## 8. Alternatives considered

| alternative | why not |
| --- | --- |
| keep one state, schedule the active head | the state chases the active bias and jumps at every hand-over; the differential is still unmodelled |
| two independent 9-state filters, one per head, fuse the attitudes | the fusion already averages the differential; it gives the same both-head attitude but no per-head bias diagnostics and twice the filter state |
| a third star tracker | does not break the common mode; all star trackers share it |
| sun/horizon sensor as the reference | arcminute accuracy, two orders of magnitude too coarse to resolve 10" |
| scale/align the star catalogue to fix the bias | the bias is a rotation of the solved frame, not a catalogue scale; the sensor model is already a rotation |

## 9. Open decisions

1. Goal A (attitude accuracy + differential diagnostics) or goal B (absolute
   bias, requiring a new reference)?
2. Is the 13" target a requirement, a derived estimate, or a hope?  Phase 0
   must answer with the measured floor.
3. Is the 1.92x sigma-point cost acceptable for the flight bank, or should the
   per-head states be limited to the primary filter and the bank keep one
   state?
4. Does the fused point need per-head states at all, or is the current
   9-state + a corrected acceptance table enough?  Phase 0's both-head vs
   one-head split answers this.

Until those are decided, the safe state is the current `p0_st = q_st = 0`
freeze: it keeps the validated 6-state numbers and makes the 9-state code
inert rather than wrong.
## 10. Immediate actions (before any code)

1. **Choose goal A or B.**  If B, stop here and open a sensor/trade study; no
   filter change can estimate an absolute 10" bias without a reference at that
   level.
2. **Freeze the current 9-state state in production.**  Until the per-head
   design lands, set `qraukf_p0_st = 0` and `qraukf_q_st = 0` in the shipped
   presets and bank vectors.  That is the validated 6-state recursion and
   keeps the 20.4"/16.0" numbers from moving for the wrong reason.
3. **Run phase 0** on the shipped two-head point and write the floor table
   into section 3.2.  Decide A2a/b/c from that table.
4. **Do not add a sun/horizon sensor as a bias reference** unless its 1-sigma
   error is below ~3".  An arcminute sensor cannot resolve a 10" bias; it will
   only replace one gauge with a noisier one.

The one-line summary: **the per-head state is a modelling fix, the common mode
is a physics limit, and the 13" target is a budget question.**  Phase 0 answers
the budget before phase 1 spends the sigma points.

---

## 10. Outcome (implemented, measured)

Phases 1-3 are implemented on `feature/st-bias-9state`; phase 4 is the C++
ABI state blob (v4, per-head bias), the Simulink/MATLAB port is untouched (no
MATLAB in the toolchain here).  The measured acceptance, 6 seeds, the fused
design point (`bank_current.json`, 0.2 s, heads at 53.5/145 and 100/180):

| case | quiet p50 | track rms | diff err (A4) | head-1 err | head-2 err |
| --- | --- | --- | --- | --- | --- |
| 1 head, filter 1, bias off | 19.2" | 61 984" | - | 0.1" | - |
| 1 head, filter 1, bias 10" | 21.5" | 64 942" | - | 5.6" | - |
| 2 heads, filter 1, bias off | 17.7" | 1 193" | - | 0.1" | 0.1" |
| 2 heads, filter 1, bias 10" | 19.3" | 1 282" | - | 5.6" | 6.2" |
| 2 heads, filter 2, bias off | 17.7" | 1 191" | **0.1"** | 0.1" | 0.1" |
| 2 heads, filter 2, bias 10" | 19.2" | 1 268" | **1.4"** | 4.3" | 4.4" |

* A4 (differential within 3" per axis): **pass**, 1.4" 3D with the full 10"
  draw (0.1" with no bias).
* A5 (no bias -> states stay ~0, quiet unchanged): **pass** (0.1").
* A2a (13"): **impossible** -- the measured no-bias floor is 17.7", so it would
  need a floor <= 10.9".  A2b (floor-audited) is `sqrt(17.7^2 + 7.1^2)` = 19.1";
  the per-head filter measures 19.2", i.e. at the target.  A2c (sensor or
  mounting change) is required only if 13" is a hard requirement.
* Attitude: the per-head filter matches the 9-state filter (19.2 vs 19.3"); the
  gain is the *diagnostics* and the 52x track-rms improvement of the fused pair
  over a single head (1 191" vs 61 984", i.e. the second head covers the first
  head's outage) -- exactly risk (a) in section 7.

### 10.1 What the implementation had to fix on the way

1. **Bias correction sign.** The measurement model applied
   `conj(exp(-b))` = `exp(+b)`, i.e. it *added* the estimate.  With one head
   the bias direction is absorbed by the attitude and the state stays at zero,
   so the sign was invisible; with two heads the differential is observable
   and the estimate converged to `-b`.  The correction is `conj(exp(+b))`.
2. **Fusion epoch.** The second head was fused after the step that propagates
   to the next epoch, i.e. one `dt` stale.  In track that is w*dt ~ 45"; the
   bias states absorbed it (a deterministic -45" z drift, seed-independent).
   Both heads are now fused at the same epoch, before the propagate.
3. **KPI epoch.** The published estimate is the posterior at the frame epoch
   propagated to the *next* control epoch (the controller reads it one step
   later).  The estimator error was scored against the *older* truth, charging
   w*dt (~45") to the filter.  The KPI now scores each estimate against the
   truth of its own epoch (one step delayed).  This is why the published quiet
   numbers moved from the 12.8" recorded earlier to 17.7": the 12.8" was an
   artefact of the stale second-head update pulling the state back onto the
   truth it was scored against.
4. **R must be real for a fused pair.** The optimised bank runs its members
   with `q_obs = 0` (deliberately: the bank is a tuned follower).  With two
   heads that means R = 0 for the primary, the innovation covariance becomes
   singular in the differential direction and the bias state absorbs the
   frame noise.  The fused-pair configuration uses the sensor's own sigma for
   both heads; the single-head bank keeps its tuning.
5. **Bias KPI frame and sign.** The sensor draws `theta` in the sensor frame
   and applies a rotation by `-theta`; the filter's state is a body-frame
   vector.  The KPI now compares with the effective body bias
   (`CatalogueStarTrackerState::bias_body`), which removed a 20" apparent
   error that was a frame mismatch.
6. **Declared gauge (section 4.3).** After every update the common mode is
   moved into the attitude (`q <- q exp(-c)`, `b_j <- b_j - c`,
   `c = mean_j b_j`).  Every residual is invariant under this shift, so it
   cannot bias the estimate; it fixes the representation.  The covariance is
   deliberately not transformed: the null direction's variance is arbitrary
   and leaving it keeps the LLT well conditioned.

### 10.2 Deviations from this plan

* The storage is `kQraUkfN = 12` wide in all builds, not `kN_eff` with a
  variable-width `P`.  The kernel is templated on the head count, so the
  *arithmetic* for `n_st_heads = 1` is the 9-state recursion exactly (verified:
  the pre-refactor audit numbers reproduce bit-for-bit), while the stored
  covariance is 12x12 with the trailing block zero.
* Snapshot version 5 (mission) and estimator blob v4 (ABI) carry both bias
  blocks and the 12x12 covariance; version 4 / v3 blobs are rejected.
* The numpy port (`optimization/online_qraukf.py`) mirrors the same recursion
  and the gauge; `tests/test_qraukf_two_heads.py` checks step-by-step parity
  against the C++ kernel for 1 and 2 heads.

### 10.3 The per-head filter also gives the R estimator (follow-up)

The two-head filter supplies the observable that made R adaptation impossible
with one head: `z1 - z2` cancels the common attitude error, so
`R = var_window(z1 - z2)/2` needs no `P_zz`.  The kernel now fuses both frames
in one 6-d update (both innovations against the same prior) and adapts R from
the differential.  On the mission this takes R from the reported 19.9" to the
actual ~10", NIS 0.49 -> 0.77, quiet 17.8 -> 18.3"; the quiet band does not
improve because the residual over-conservatism is in P, not R.  Design,
measurements and the remaining loop coupling: `R_ADAPT_PROPOSAL.md` section 8.
