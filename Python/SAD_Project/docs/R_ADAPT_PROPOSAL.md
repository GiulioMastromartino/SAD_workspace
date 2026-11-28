# R adaptation: why the current form biases R, and the form that should help

Status: **proposal**, with the acceptance test that decides it.
Context: `sad_qraukf.cpp`, the `p.adapt` block; `r_base = meas_sigma^2` is the R
actually used (not `q_obs`).

## 1. What is wrong with the current estimator

For a measurement `z = Hx + v`, `v ~ N(0,R)`, the innovation is `dz ~ N(0,S)` with

```
S = H P H' + R  =  P_zz + R .
```

So `E[dz dz'] = P_zz + R`, and the unbiased estimator of the measurement covariance
is

```
R_hat = dz dz'  -  P_zz                                    (1)
```

The code uses

```
target = innov.^2 + diag(S0)        // S0 = sigma-point spread = P_zz
```

which is `R + 2 P_zz` in expectation, i.e. **it over-estimates R by twice the
predicted attitude variance**. That is exactly the 1.5" quiet-band penalty and the
11" track penalty measured with the corrected sensor: the filter is told its
measurements are worse than they are, so it under-weights them.

## 2. Why the naive unbiased form deadlocks (already seen)

Using (1) directly fails when `P_zz` is over-estimated: `R_hat` goes negative, is
clamped to `r_min`, R collapses, the NIS explodes, the 5-sigma gate starts
rejecting every frame, and with no accepted frames R never recovers. That is the
deadlock recorded earlier (NIS 5301). It is a property of the estimator, not of the
gate.

## 3. Proposed estimator

Three changes, each aimed at one failure of (1):

**(a) Subtract the windowed mean, not the instantaneous innovation.**  A constant
attitude offset (very common here: the loop carries a lag along the track) sits in
`dz` as a DC term and inflates any mean-square estimator. Use the *variance about
the window mean*:

```
dz_bar = mean_window(dz)
R_hat  = mean_window( (dz - dz_bar).^2 )  -  mean_window( diag(P_zz) )
```

That makes the estimator insensitive to a constant bias, which is precisely the
error the filter cannot distinguish from a measurement error.

**(b) Anchor and bound it on the sensor's own specification.**  The catalogue
tracker states `sigma = max(band(|w|), sigma_static)`, so

```
r_floor = (0.3 sigma)^2      r_cap = (3 sigma)^2
```

A drift beyond 3x the datasheet is a sensor fault, not a noise level, and should be
reported rather than absorbed. The bounds also guarantee (1) can never collapse.

**(c) Slow, per-axis, and frozen when the frame is suspect.**  `rho ~ 2e-3` (a
500-frame time constant at 5 Hz), per-axis R, and no update from a frame that was
Huber-down-weighted, gated, or fused during a coast. Only clean samples teach the
noise model -- the same rule the current code already applies to `!bias_gated`.

Net:

```
R_i  <-  (1 - rho) R_i + rho * clamp( var_window(dz_i) - mean_window(P_zz,ii),
                                      (0.3 sigma)^2, (3 sigma)^2 )
```

with `var_window` over ~200 frames (40 s at 5 Hz).

## 4. Acceptance test (this decides whether it earns its place)

There is no point shipping an adaptation that only matches a fixed R. It has to
earn its keep when R is *wrong*, which is the case it exists for.

| case | fixed R (current, adapt off) | target for the adaptive version |
| --- | --- | --- |
| R at the true 19" | 16.6" quiet / 28" track | **within 0.5" of that** (must not degrade) |
| R 3x too large (57") | measured, expect worse | within 1" of the true-R result |
| R 3x too small (6") | measured, expect gated/diverged | within 1" of the true-R result |
| R drifting linearly 19" -> 57" over the mission | degrades in the second half | tracks it; no NIS growth |

The 3x-injected cases are reachable today by setting `st_sigma_static` in the batch
(the sensor's reported sigma feeds R directly), so the test needs no filter change
-- only the estimator.

## 5. What it should buy

With R correctly estimated, the fused quiet band should reach the measurement
floor computed from the noise/bias split, `sqrt((10/sqrt2)^2 + (14/sqrt2)^2) ~ 12"`,
instead of today's 16.6". The adaptation is the only mechanism that can both *reach*
that floor and *stay* there when the sensor's noise band drifts with temperature or
ageing, which a fixed R cannot do.

## 6. Where it goes

| file | change |
| --- | --- |
| `cpp/estimation/sad_qraukf.cpp` | replace the `p.adapt` block with (a)+(b)+(c); keep the per-axis `r_diag` and the existing clamps |
| `cpp/estimation/sad_qraukf.h` | add the window buffers (`dz` and `P_zz` history, ~200 samples) and a `var_window` accessor; `rho` and the bounds are already parameters |
| `QRAUKF_ADAPT` (config) | already added; becomes the switch for the new estimator |
| tests | a unit test on a synthetic linear model: given a known R, the estimator must converge to it within 5x; given a 3x-wrong initial R, within 10 % |

Acceptance gate for the change: the table in section 4, plus `NIS` staying within
`3 +- 1` throughout (the current adaptive form runs at 4.75 on the cadence vector,
which is the signature of an over-estimated R).