# Star-tracker bias: proof that a state is required, and the design to add it

Status: **proof complete, augmentation designed, not implemented**.
Written after the innovation-observer experiment described below.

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