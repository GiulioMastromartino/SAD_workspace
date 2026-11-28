# Star-tracker bias: proof that a state is required, and the design to add it

Status: **implemented** (C++ kernel, snapshots, C ABI, Simulink QRAUKF port).
Measured result: the 9-state augmentation does **not** remove the common-mode
tracker bias; the acceptance criteria 2 and 4 are not met.  Section 7 records
the measurement and the observability reason.  The state is kept because it is
harmless and because it is the right home for a bias that *is* observable (an
independently known attitude, or a per-head differential); `p0_st = q_st = 0`
recovers the old 6-state recursion exactly.

## 1. The measurement bias is real hardware

The catalogue tracker draws a fixed rotation per run from `bias_max = 10 arcsec`
per axis (`CatalogueStarTrackerParams::bias_max`, `draw_bias()`), applied as
`A_eps` in the body frame.  With the `k_N` fix in place the sensor's realised
error is **19"** (its 20.6" datasheet floor), and the rotation-vector diagnostics
(`hist_st_err_vec`) show that error is **bias-dominated**: a 10" mean with
sub-arcsecond scatter about it.

So the bias cannot be removed by averaging and cannot be reduced by any tuning
knob.  It has to be estimated.

## 2. An innovation integrator cannot estimate it — measured

A per-head observer was implemented on the filter's own innovation:

```
if tau > 0 and last_nis_valid:
    bias_hat += (dt / tau) * last_innov;  clamp to +-18"
q_meas_corrected = q_meas * conj(rotvec(-bias_hat))
```

Result on the fused point (two heads, 0.2 s, closed on the estimate, 6 seeds):

| tau | quiet median | track rms |
| --- | --- | --- |
| 0 (off) | 16.8" | 48" |
| 60 s | 16.8" | 48" |
| 200 s | 16.8" | 48" |
| 600 s | 16.8" | 48" |
| 0.01 s (saturates in one step) | 19.2" | 41" |

Byte-identical for every finite time constant.  The observer is not badly tuned;
it is integrating **zero**.

**Why**: the filter carries an attitude state and a *gyro-bias* state.  A constant
rotation on the star-tracker measurement is indistinguishable from an attitude
offset, so the filter absorbs it into `q_hat` and the innovation decays to ~0
after convergence.  The bias is then *inside the estimate* — which is exactly what
the quiet band shows: 16.8" against a 10" hardware bias.

Observability requires a state that the attitude cannot absorb.

## 3. The design: 9-state filter

State: attitude tangent (3) + gyro bias (3) + **tracker bias (3)**, `P` 6x6 -> 9x9.

```
x = [ dtheta (3) | b_gyro (3) | b_st (3) ]
```

* process: `b_st` is constant per run, so `q_st` is a small random walk
  (spec: bias stability, start at `(0.5 arcsec/sqrt(h))^2`-equivalent per step;
  sweep it — the filter must be slow enough not to chase noise, fast enough to
  converge inside one pass).
* measurement: `q_meas_corrected = q_meas * conj(rotvec(-b_st))`, evaluated per
  sigma point, so the Jacobian comes out of the existing sigma-point machinery.
* initialisation: `p0_st = (10 arcsec)^2` per axis (the spec, not a guess).

Expected gain, bounded by the noise/bias split:

```
fused quiet  sqrt( (10/sqrt2)^2 + (14/sqrt2)^2 ) ~ 12"   from 16.8"   (x1.4)
```

so this is a ~1.4x change, not the 2.4x first estimated.

## 4. Implementation sites

| file | what |
| --- | --- |
| `cpp/estimation/sad_qraukf.cpp` | `kN = 6 -> 9`, `kSP = 19`; `Mat6/Vec6 -> MatN/VecN` (38 sites); `build_sigma` packs `xs[0] = [0,0,0,b]` -> add `b_st`; `mean_tangent` packs `[dtheta, b]` -> `[dtheta, b, b_st]`; the measurement at `qraukfi_.q_meas` gets the `-b_st` rotation; `P`/`Q` blocks for the new states |
| `cpp/estimation/sad_qraukf.h` | `QraUkfState`: `Vec3 st_bias`, `P` 9x9; `QraUkfParams`: `q_st`, `p0_st` |
| `cpp/simulation/sad_single_run.cpp` | snapshot `save()/restore()` (bump the version), the `q_meas` correction, the bias KPI |
| `SIMULINK_QRAUKF_PORT` + ABI | the block mirrors the state, so the snapshot and the tier-B golden vectors must be regenerated together — this is the item that makes it a project |
| `tests/test_qraukf.py`, `run_abi_tests.sh` | new state in the golden vectors; parity of the extra 3 states |

## 5. Acceptance

1. `run_cpp_tests`, `run_abi_tests`, `test_tierb`, `test_loop` green.
2. Fused quiet median <= 13" with the bias state on, against 16.8" now.
3. Flight point unchanged within noise (its quiet band is lag-dominated at 235").
4. Two heads: the fused bias estimate should land near each head's drawn bias;
   with the two heads' biases independent, the fused estimate should split them.
5. A no-bias run (`bias_max = 0`) must not degrade: the state should converge to
   ~0 and leave the 6-state numbers unchanged.

## 6. Why it is worth doing at all

Everything else is at a plateau: the controller gains, the process-noise knobs and
the bank are flat (factor-two perturbations move nothing), the placement is
optimal, and the sensor now meets its spec.  The tracker bias is the last term
above the measurement floor, and it is the only one that a filter change can
remove.
## 7. Implementation result (measured)

> **Status: superseded for the fused pair.**  The single tracker-bias state is
> the *flight* configuration (`n_st_heads = 1`, verified bit-identical to the
> 9-state recursion).  For the fused pair the bias is estimated per head
> (`n_st_heads = 2`, 12 states) with a declared common-mode gauge; the design,
> the fixes it required and the measured acceptance are in
> `ST_BIAS_STATE_FIX_PLAN.md` section 10.  Key numbers: differential error
> 1.4" against the 3" target, quiet 19.2" against the 19.1" floor-audited
> target, states at ~0 with no bias drawn.

Implemented:

* `cpp/estimation/sad_qraukf.{h,cpp}` — `kN = 9`, `kSP = 19`, `P` 9x9,
  `QraUkfState::st_bias`, `QraUkfOutput::st_bias_hat`, `q_st` / `p0_st`.
  The measurement correction `q_meas (x) conj(exp(-b_st/2))` is evaluated per
  sigma point; the rate update selects columns 4-6 explicitly; the coast
  inflates only the attitude and gyro/rate-error blocks.
* `cpp/simulation/sad_single_run.{h,cpp}` — snapshot version 4 (st_bias, 9x9
  `P`), a tracker-bias KPI (`est_st_bias_hat`, the drawn bias of both heads,
  the RMS error against each), and the external innovation-observer removed:
  it would now correct the same rotation twice.
* `cpp/mission_batch`, `cpp/est_kernel`, `cpp/python_bindings` — `qraukf_q_st`,
  `qraukf_p0_st`, `st_bias_max`, the new KPI arrays and `hist_st_bias_hat`.
* `Matlab/simulink/abi/sad_simulink_core.cpp` — estimator state blob v3 with
  the tracker bias and the 9x9 covariance (text and binary codecs).
* `SIMULINK_QRAUKF_PORT` — buses, parts, golden generator and the `.slx`
  rebuilt for 9 states; `qraukf_parity` and `qraukf_model_parity_all` pass on
  all nine scenarios (vectors <= 4.4e-9, matrices <= 6.1e-11, flags exact).
* `tests/test_qraukf.py`, `Matlab/tests/test_single_run.cpp`,
  `Matlab/tests/test_abi.c` — nine-state shape, a known-attitude bias case,
  the mission KPI, snapshot/ABI round trips, and the no-bias regression.

Acceptance, measured with `diagnostics/check_st_bias_state.py` on the shipped
bank at the two-head fused point (`bank_current.json`, 0.2 s, closed on the
estimate, seeds 600000-600005).  "6-state" is the same code with
`p0_st = q_st = 0`.

| quantity | 6-state | 9-state |
| --- | --- | --- |
| quiet per-sample median [arcsec] | 20.4 | 20.4 |
| quiet RMS KPI [arcsec] | 1499 | 1500 |
| track RMS [arcsec] | 2296 | 2230 |
| bias-estimate error, head 1 [arcsec] | 5.6 | 5.6 |
| bias-estimate error, head 2 [arcsec] | 6.2 | 6.2 |
| no-bias quiet median [arcsec] | 16.0 | 16.0 |
| no-bias bias estimate [arcsec] | 0 | 0.06 |

1. `run_cpp_tests`, `run_abi_tests`, `qraukf_parity` and
   `qraukf_model_parity_all`: **pass**.
2. Fused quiet median <= 13": **not met** (20.4"), and the state does not
   improve the 6-state number.  The plan's 16.8" is close to the no-bias row
   (16.0") here: the remaining gap is the per-run bias, which the state leaves
   in the attitude.
3. Flight point unchanged within noise: this configuration is the fused point;
   the no-bias block shows the 9-state filter is within noise (19.6 vs 19.9").
4. The fused bias estimate near each head's drawn bias: **not met**.  The
   estimate stays at 0.05-0.23" against drawn biases of 5-12", i.e. it does not
   move at all; the innovation has no independent attitude reference to push
   it.
5. No-bias run: the quiet KPI is unchanged (16.0" both), and the bias estimate
   stays at 0.06" instead of drifting.  On the `bank_two_head.json` vector the
   estimate drifted to ~2.5" with the same settings; the difference is how
   much the fused schedule excites the gauge, not a different filter.  Keeping
   `q_st` at the spec floor (1.63e-15) is what keeps this small; larger values
   made it worse in the sweep (1e-12 -> ~3.4", 1e-10 -> ~78").

### Why the state cannot remove the common-mode bias

The filter initialises `q_hat` on the first star-tracker frame.  If the sensor
measurement is `q_meas = q_true (x) exp(-b_st/2)`, the state `q_hat =
q_meas`, `b_st = 0` explains *every* subsequent measurement exactly, because a
constant body-frame rotation is a gauge freedom: it rotates the whole attitude
trajectory and leaves the body rate unchanged.  The measurement only sees
`delta_theta - b_st`; the pair `(delta_theta, b_st)` has a three-dimensional
unobservable subspace along that common rotation.  The prior (`p0_st = (10")^2`)
fixes the split at initialisation, and no amount of data moves it.  This is the
same degeneracy section 2 identified for the external observer; adding a state
does not break it because the state has no independent observation.

The state *does* work when the attitude is independently known.  The synthetic
test in `tests/test_qraukf.py` (known initial attitude, a 5.4" drawn bias,
`p0_st` on) moves the estimate toward the bias and lowers the attitude error
by ~4.5%; with the mission initialisation the same state stays near zero.

Two ways to make the bias observable, if it ever has to be removed:

* an independent attitude reference (a sun sensor, or a known initial
  attitude from the launcher) with a covariance tight enough to matter at the
  10" level — the mission target/commanded attitude is 0.1-1 deg, far too
  coarse;
* per-head bias states plus a gauge-fixing reference.  The *differential*
  between the two heads is observable, but a single 3-state block cannot
  represent it; the common mode would still need the reference above.

Until then, the honest claim is the one in section 2: the bias is in the
estimate, and the 9-state filter is a faithful implementation of a state that
the mission configuration cannot observe.  It costs 19/13 = 1.46x the sigma
points per step; keep `p0_st = q_st = 0` if that cost is not wanted.

The follow-up plan for the two deficiencies (independent per-head biases and
the common-mode gauge), including the floor audit that has to precede the
per-head filter, is `ST_BIAS_STATE_FIX_PLAN.md`.
