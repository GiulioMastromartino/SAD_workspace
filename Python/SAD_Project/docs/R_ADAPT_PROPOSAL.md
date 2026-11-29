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

## 7. Result: implemented, measured, and it fails the acceptance test

The estimator of section 3 was implemented (windowed variance minus windowed P_zz,
bounded to (0.3 sigma)^2 .. (3 sigma)^2, per-axis, rho unchanged) and the matrix of
section 4 was run on the fused point, 6 seeds.  The third and fourth columns are the
consistency KPI `est_nis_mean` (fixed R sits at 1.07, i.e. ~3.2 raw, so the KPI is
roughly NIS/3).

| injected R | adaptive (new) | fixed R | NIS adaptive | NIS fixed |
| --- | --- | --- | --- | --- |
| true, 19" | 16.0" quiet / 37" track | **15.6" / 27"** | 11.25 | **1.07** |
| 3x large, 57" | 35.1" / 48" | 31.2" / 43" | 1.88 | 0.35 |
| 3x small, 6" | 11.0" / 34" | 11.0" / 34" | 126.19 | 11.43 |

Verdict: it does not recover a wrong R.  It *collapses* R instead of inflating it,
because `var(dz) - P_zz` is small when P_zz is over-estimated -- the mirror image of
the old form's bias.  The third row is a trap: a 3x-small sigma gives the best quiet
band with NIS 126, i.e. a filter that follows the measurement more closely while
being badly inconsistent.  Judging by that row alone would repeat the mistake the
pointing KPIs made.

The real conclusion: **R and P are not jointly identifiable from the innovation.**
Any R estimator built from dz inherits P's error -- the mean-square form upward, the
variance form downward.  With a sensor whose sigma is specified and verified
(19" against a 20.6" datasheet) the correct configuration is a fixed R = sigma^2,
which is both the best performer and the only consistent one.

Hence `QRAUKF_ADAPT = False` in core/config.py, with these numbers in the comment.
The windowed estimator is kept in the filter (it is strictly better than the old
form: 16.0" against 18.0") so that a future run with a *trustworthy P* can use it.
---

## 8. The measured gap, and the observable that closes it

Section 7 said R and P are not jointly identifiable.  This section puts numbers on
the gap and shows the one observable that avoids it.  Both come from the mission
(nothing synthetic): `diagnostics/r_adapt_gap.py` records the innovation z, the R
used and S = P_zz + R from the published filter, and `diagnostics/r_adapt_diff.py`
tests the two-head differential against the real kernel.

### 8.1 The gap on the flight mission

Per axis, track phase, flight vector at the 0.2 s design cadence:

| quantity | measured |
| --- | --- |
| R actually used | 395 arcsec^2 (19.9" per axis) |
| innovation std, var(z) | 16.4 / 15.3 / 16.5" (260-270 arcsec^2) |
| mean diag(P_zz) | 15 941 arcsec^2 (126") |
| **P_zz / R** | **40** |
| var(z) / (P_zz + R) | 0.015 |
| raw NIS (per 3 dof) | 0.04 |
| **R_hat = var(z) - P_zz** | **-15 600 arcsec^2  ->  R_hat/R = -40** |

The filter is *massively over-conservative*: its covariance claims 126" while it
delivers 20".  The innovation therefore carries almost none of R -- it is 1/60 of
P_zz -- and the unbiased estimator returns a negative number, which the clamps
pin to `r_min`.  It is not a tuning problem: with P_zz/R = 40, a 2.5 % error in
the process model is already 100 % of R.

The process-noise sweep (single seed, same mission) shows why this cannot be
fixed by adaptation alone:

| gamma | quiet p50 | NIS | P_zz/R | var(z)/(P+R) | R_hat/R | windows usable |
| --- | --- | --- | --- | --- | --- | --- |
| 463 (flight) | 20.7" | 0.04 | 40.4 | 0.016 | -39.7 | 0 % |
| 100 | 20.3" | 0.16 | 9.4 | 0.061 | -8.8 | 0 % |
| 30 | 19.8" | 0.37 | 3.3 | 0.142 | -2.8 | 0 % |
| 10 | 21.1" | 0.68 | 1.5 | 0.254 | -0.9 | 0 % |
| 3 | 24.7" | 1.18 | 0.7 | 0.445 | -0.02 | 4 % |

gamma is a *loop* knob: it is tuned against the pointing/estimate trade, not to
calibrate P.  The filter only becomes consistent (NIS ~ 1) around gamma = 3, and
there the quiet error is 4" worse (24.7" vs 20.7") because a smoother estimate
increases the loop lag.  Even at that point the 256-sample window (51 s at 0.2 s)
removes the correlated part of the innovation, so the variance form still reads
R_hat ~ 0.  That is the second, independent gap: the window must be long compared
with the error correlation time, and the error is correlated over the whole pass.

### 8.2 The observable that closes it: the two-head difference

Two heads observe the same attitude at the same epoch.  Their innovations share
the attitude error and differ in their own biases and noise:

    z1 - z2 = (e1 - e2) + (b1 - b2)        the common attitude error cancels

so, about the window mean (which removes the constant bias difference),

    R = var_window(z1 - z2) / 2

with **no P_zz term at all**.  Demonstrated on the real kernel with two copies of
the same prior state (each head updated once from it, i.e. what a joint
two-measurement update computes), 4000 trials, 19" per-axis noise:

| quantity | measured | predicted |
| --- | --- | --- |
| var(z1) | 15 956 / 15 767 / 16 224 arcsec^2 | P_zz + R = 17 379 |
| **var(z1 - z2)** | **709 / 713 / 728 arcsec^2** | **2R = 722** |
| R from the difference | 355 / 356 / 364 arcsec^2 | 361 |
| R from var(z1) - P_zz | -1062 / -1251 / -794 arcsec^2 | unusable |

The differential recovers R to better than 2 % while the single-head form is
negative.  The requirement is that both innovations be formed against the *same*
prior attitude: that is exactly a **joint two-measurement update**, which the
per-head (12-state) filter makes natural.  Until that update exists, the honest
configuration stays `R = sigma^2` (fixed, `QRAUKF_ADAPT = False`).

### 8.3 What to implement, if adaptation is wanted

1. Fuse the two heads in one update (6-d innovation, block-diagonal R) instead of
   two sequential updates; or, minimally, record both innovations before either
   update.
2. Estimate `R = var_window(z1 - z2)/2` with a window longer than the pass-scale
   correlation (thousands of samples) and a hard clamp of, say, [0.5, 2] R_nom.
3. Keep the single-head path on fixed R.  The differential observable does not
   exist with one head, and no window length recovers it there.

### 8.4 Implemented, with the measured outcome

The joint update and the differential estimator are implemented on
`feature/st-bias-9state`:

* `QraUkfInput::q_meas2 / q_valid2 / meas_sigma2 / st_head2`; one 3- or 6-d
  update, block-diagonal R, `Pxz` over both frames.  Either head alone still
  fuses (outage coverage unchanged), and the single-head arithmetic is the
  same 3-d path as before.
* `p.adapt` on a fused pair runs `R = var_window(z1 - z2)/2` with a
  `[0.25, 4] * sigma_nom^2` clamp and the `rho` smoothing.  A fused-pair
  filter that has only one frame this step does **not** fall back to the
  single-head form (it is negative by construction there and collapses R);
  the single-head form is gated to `n_st_heads = 1`.

Mission, fused point, one seed.  The sensor *reports* 19.9" per axis and
*delivers* 9.0" (the floor is the legacy 3-sigma value, 2.2x high):

| | R used | raw NIS | quiet p50 | track rms |
| --- | --- | --- | --- | --- |
| adaptation off | 19.9" | 0.49 | 17.8" | 21" |
| adaptation on | **10.0"** | **0.77** | 18.3" | 22" |

So R now follows the **actual** frame noise instead of the reported sigma.  The
offline check on the recorded innovations (both heads, track only) confirms it:
`var(d)/2` gives 7.9 / 9.5 / 10.7" against a true 9.0 / 8.3 / 9.0" at
`st_noise_scale = 1`, and 14.6 / 18.0 / 20.6" against 18.2 / 16.7 / 18.2" at
`st_noise_scale = 2`.  A synthetic recovery run holds R at 18.1-19.8" against
19" over 1200 joint samples.

Two things this does **not** do:

* it does not lower the quiet band (17.8 -> 18.3"): the residual
  over-conservatism is in **P** (`P_zz/R = 40`), and only a gamma/P
  recalibration or a faster cadence moves that;
* the mission's adapted value (10.0") is below the offline 8-11" band at
  `noise_scale = 1` only because the two agree within the window spread; at
  `noise_scale = 2` the closed-loop value read 11.1" against an offline 15-21",
  i.e. the estimator and the loop are still coupled through the bias-state
  transient.  The clamp and the slow `rho` keep it stable; a production
  deployment should freeze the adapted R after convergence (or use the median
  of several windows) rather than track it continuously.

Regression tests: `tests/test_qraukf_two_heads.py` -- the joint update is not
worse than the sequential approximation on the differential, and the
differential estimator recovers the actual noise (9" delivered, 19.9"
reported).

### 8.5 Verification of the implemented estimator (two-head design point)

Kernel, synthetic joint feed (1500 samples, reported sigma held at 9"):

| true noise | reported | R used |
| --- | --- | --- |
| 9" | 9" | 9.59" |
| 18" | 9" | **18.00"** |
| 9" | 18" | **9.59"** |

The differential estimator follows the ACTUAL noise, not the report, in both
directions.

Mission, two-head candidate vector, one seed, track phase:

| case | R used | actual noise | NIS | quiet | track |
| --- | --- | --- | --- | --- | --- |
| noise x1, adapt off | 19.9" | 8.8" | 0.75 | 17.3" | 20" |
| noise x1, adapt **on** | **10.5"** | 8.8-9.3" | **1.12** | 17.9" | 21" |
| noise x2, adapt off | 19.9" | 17.6" | 2.49 | 21.8" | 26" |
| noise x2, adapt **on** | 10.8" | 17.6" | 3.83 | 23.4" | 29" |

Offline on the same runs, `std(z1-z2)/sqrt2` = 9.3" at x1 and **17.5"** at x2
against a true 8.8" / 17.6", so the observable is correct at both levels.  The
failure at x2 is in the closed loop: the 256-sample window mixes the
bias-difference drift with the noise, and the adapted R feeds back into the
gain, so the estimator settles low (10.8" for 17.6") and the filter
over-trusts (NIS 2.49 -> 3.83).

Verdict: **R adaptation works at the design point** -- it corrects the
over-reported 19.9" to the actual ~10" and moves the NIS from 0.75 to 1.12 --
and the observable itself is unbiased.  It is **not robust to a large (2x)
misreport in the closed loop**.  Production therefore keeps
`QRAUKF_ADAPT = False`; if adaptive R is wanted, freeze it after convergence
(or use a median of windows) and keep the [0.5, 2] sigma clamps.

Also fixed in the same pass: the bank MEMBERS hardcoded `adapt = true`
(`sad_mission_batch.cpp`), against the production `QRAUKF_ADAPT = False`; they
now follow the same switch as the primary.

### 8.6 Where the estimator was broken, and why fixing it changes nothing

The first fixed-noise campaign (six seeds, two-head design point) showed the
adapted R not responding to the noise: 10.6" at noise x1 and 10.9" at x2
against true values of 8.9" and 17.6".  Reading the adaptation block against
the mission's parameters explains both:

1. **The filter's Huber weight censored the estimator.**  The gate was
   `p.adapt && !bias_gated && w > 0.999`, and the vector's `huber_delta` is
   **1.64** (threshold 2.69 on the raw NIS).  At x2 a majority of samples have
   NIS > 2.69 and are down-weighted, so they never entered the window: the
   estimator learned from the small-innovation tail only, which biases the
   variance low.  (Not the hard gate -- raw NIS ~3.8 against 25, and 9 for the
   bias gate.)
2. **The clamp floor sat above the truth.**  `lo = 0.25 * sigma_nom^2` fixes
   sigma_min = 0.5 * 19.9 = 9.95".  The actual noise at x1 is 8.9", so R was
   held at the floor (10.0-10.6), not estimated.  The synthetic table was on
   the clamps too: 18.00 = 2x9 (the old upper clamp) and 9.59 ~ 0.53x18 (the
   lower), not convergence.

Fixes (kept -- they make the estimator a correct diagnostic):
* the estimator uses every non-hard-rejected sample; the Huber weight protects
  the state update, not the noise estimate;
* the clamp is sigma in [0.25, 4] x the reported sigma (it bounds a misreport,
  not a 0.45x one).

With those:
| case | R used | true noise | quiet | track | NIS/dof |
| --- | --- | --- | --- | --- | --- |
| x1 adapt off | 20.0" | 8.8" | 17.3" | 20" | 0.13 |
| x1 adapt on | **9.7"** | 8.8" | 17.4" | 20" | 0.44 |
| x2 adapt off | 20.0" | 17.6" | 21.8" | 27" | 0.41 |
| x2 adapt on | **18.1"** | 17.6" | 21.9" | 26" | 0.50 |

The estimator now follows the actual noise at both levels.  **And the mission
still does not care:**

| case | quiet | track |
| --- | --- | --- |
| x2, fixed R = 19.9" (reported) | 21.8" | 26" |
| x2, fixed R = 17.9" (the true noise) | 21.9" | 26" |
| x1, fixed R = 19.9" (reported) | 17.3" | 20" |
| x1, fixed R = 9.4" (calibrated) | 17.5" | 20" |

A *perfect* R buys 0.0-0.1" at x2 and costs 0.2" at x1.  After the
asymmetric-pair fix (section 8.7) continuous adaptation costs 0.0-0.1" -- see
that section; the earlier 0.7-1.0" was the pair miscalibration, not the
fluctuation.  Calibrate-then-freeze with the differential estimate
(`freeze@100/500/2000`) is likewise within 0.1-0.2" of the fixed reported
value and still no gain, because the reported value is within 0.2" of the
optimum.

Verdict (final): **there is nothing for R adaptation to win.**  Fixing the
estimator was necessary and is kept (it is a correct, P-free noise diagnostic),
but the closed-loop performance is R-insensitive, so neither continuous nor
frozen adaptation improves the mission.  `QRAUKF_ADAPT = False` stands; the
NIS and the differential estimate are the read-outs.  If consistency is the
goal, the lever is **P** (the process noise), not R: the consistent point is
R ~ 6" -- below the true 8.9" noise -- which is the P/R identifiability problem
of section 7.

Full per-run data: `diagnostics/r_adapt_evidence.py` ->
`results_opt/r_adapt_evidence.{csv,json,md}` and `fig_r_adapt_*.png`.

### 8.7 The 1" cost was the asymmetric pair; the Huber is correctly scaled

Three things settled after the first campaign, each with the data:

**The ~1" adaptation cost was not the mean R.**  The joint update applied the
adapted R to the head-1 block only; head 2 kept the raw reported sigma
(`R0` block 1 = `r_diag`, block 2 = `sigma_2^2`).  With adaptation on the pair
was therefore 9.7" against 20.6" -- a miscalibrated fusion, worth the 1" the
data showed.  Fix: with `p.adapt` both blocks use the adapted value (the
differential estimator measures the common R by construction).  Measured
(six seeds, medians):

| case | R used | quiet | track | NIS/dof |
| --- | --- | --- | --- | --- |
| x1 off | 20.0" | 17.3" | 20" | 0.13 |
| x1 on | 9.7" | **17.4"** | 20" | 0.44 |
| x2 off | 20.0" | 21.9" | 27" | 0.42 |
| x2 on | 18.1" | **21.9"** | 26" | 0.50 |

Adaptation is now free (0.0-0.1") and still buys nothing.  The per-axis
values scatter ~+-20 % around the true mean (7.1/9.8/10.7" against a true
8.99/8.31/8.99" at x1); the *mean* is right, so the dimensionless
`k = mean((d/sigma_rep)^2)/2` refinement is not needed for this sensor.

**The Hughes delta is not mis-scaled for the joint 6-d update** (it is 1.64 ->
threshold 2.69 on the 6-d NIS, below the chi-square_6 median).  Sweeping it at
fixed R, adapt off:

| huber delta (threshold) | x1 quiet | x2 quiet | x2 track |
| --- | --- | --- | --- |
| 1.64 (2.7) | 17.28" | **21.81"** | **26.4"** |
| 2.32 (5.4) | 17.33" | 22.20" | 26.9" |
| 3.00 (9.0) | 17.33" | 22.33" | 27.3" |
| off | 17.33" | 22.36" | 27.4" |

At x1 it is inert (the raw NIS is below it); at x2 the tight threshold *helps*
by down-weighting the contaminated samples.  Scaling it for 6 dof would cost
0.5"/1".  Keep `huber_delta = 1.64`.

**The synthetic estimator is unbiased** (the single-draw 9.59 was scatter).
Twelve seeds, 1500 joint samples each, per-axis mean +- SEM:

| true / reported | R mean | SEM |
| --- | --- | --- |
| 9" / 9" | 8.97 / 8.84 / 8.97" | 0.14 / 0.12 / 0.15 |
| 18" / 18" | 17.94 / 17.68 / 17.94" | 0.29 / 0.23 / 0.30 |
| 9" / 18" | 8.97 / 8.84 / 8.97" | - |
| 18" / 9" | 17.94 / 17.68 / 17.94" | - |

i.e. 0.992x the truth, independent of the reported sigma.

**What is left.**  With adaptation free but valueless, the only remaining lever
for the NIS (0.13-0.44) is P: the consistent point is R ~ 6", *below* the true
8.8", so gamma/the process noise is ~8x too conservative for the innovation
covariance it produces.  That is a P re-calibration with a controller co-tune,
not an R estimator.

### 8.8 Mode-resolved NIS, the truth floor, and the colour of d

The `est_nis_mean/6` used in 8.6/8.7 mixed phases and both update forms (3-dof
single-head steps, 6-dof joint steps) and is not a chi-square per dof; the
"consistent R ~ 6" read from it was an accounting artefact.  The joint update now
reports its two modes separately (kernel: `last_nis_diff`, `last_nis_common`;
summary: `est_nis_{diff,common}_per_dof`, track phase, both-head updates only):

    d = (z1 - z2)/sqrt2,  Sdd = (R1 + R2)/2          (independent of P)
    c = (z1 + z2)/sqrt2,  Scc = 2P + (R1 + R2)/2

| case (6 seeds, track) | R used | NIS diff/3 | NIS comm/3 | quiet |
| --- | --- | --- | --- | --- |
| x1 adapt off | 20.0" | 0.20 | 0.10 | 17.3" |
| x1 adapt on | 9.7" | **1.01** | 0.11 | 17.4" |
| x2 adapt off | 20.0" | 0.82 | 0.21 | 21.9" |
| x2 adapt on | 18.1" | **1.05** | 0.21 | 21.9" |

* The difference mode is calibrated (1.01/1.05) once R follows the noise: R is
  right.  At the reported 20" it reads 0.20 (x1) as expected.
* The common mode is 0.10-0.21, *independent of R*: P is ~5-10x
  over-conservative.  That is now a supported statement (it was not before).

**The truth floor: the controller is not the limit, but the loop amplifies.**
Loop on truth (`ctrl_use_est = False`), same cadence/heads: pointing quiet p50
= **1.0"** at both noise levels, against **81"** with the loop on the estimate.
So the pointing is estimator-limited -- and the estimate error (17") is
amplified ~5x into the pointing.  A smoother estimate is worth more than a
noisier-but-unbiased one; that is why the over-conservative P may be a
deliberate loop choice, and why a gamma correction must be judged on the
*pointing*, not on NIS_common alone.

**The colour of d: white.**  Integrated autocorrelation time of `d` = 1.0
sample per axis, so a 64-sample window has N_eff = 64 and the +-18 % per-axis
scatter of R is pure chi-square sampling (std 17.7 %).  The time-averaged
axis-mean is the right anchor for any calibration; instantaneous per-axis values
are not.

**Winsorised recovery is not slowed by a bad start.**  Starting 4x low
(reported 9", true 36") R reaches 35" by step 300; starting 4x high (reported
36", true 9") it reaches 9" by step 300.

**Open item.**  The only remaining calibration gap is P (NIS_common).  Whether
correcting it helps the mission is now a pointing question, not a filter
question: the 5x amplification says it probably does not, unless the controller
is re-tuned with it.  That is the next experiment, not an R estimator.

### 8.9 The gamma sweep (0.03-2), the raw average, and the 5x question

With R calibrated, the only remaining NIS gap is P.  Six gamma multipliers,
three seeds, two-head design point, R fixed at the reported sigma:

| gamma x | NIS comm/3 | NIS diff/3 | estimate quiet (3-D) | pointing | track |
| --- | --- | --- | --- | --- | --- |
| 0.03 | 0.82 | 0.21 | 22.2" | 81.6" | 27" |
| 0.10 | 0.42 | 0.20 | 18.6" | 81.9" | 23" |
| 0.25 | 0.25 | 0.20 | 17.5" | 81.4" | 21" |
| 0.50 | 0.16 | 0.20 | 17.3" | 81.4" | 20" |
| 1.00 | 0.10 | 0.21 | **17.3"** | 81.7" | **20"** |
| 2.00 | 0.05 | 0.21 | 17.4" | 81.8" | 20" |

* Reaching NIS_common = 1 needs gamma x ~ 0.02-0.03 (the 0.03 row is 0.82), as
  estimated.
* The estimate does get *smoother* in its noise as gamma falls, but the quiet
  error *grows* (17.3 -> 22.2"): the lag takes over.  The total, not the noise,
  decides.
* **The pointing is flat** (81.4-81.9") across the whole sweep.  No gamma
  improves the mission.

**Is the filter worse than no filter?**  No.  The raw two-head average
(normalised q1+q2, no filter) has p50 46.5" (p90 55") against the filter's
17.1" (p90 28.5").  The per-head biases are large and real; the per-head bias
states remove them.  The filter is 2.7x better than the raw average, and the
raw average is *not* the ~10" of the naive estimate -- the per-head frame
errors are bias-dominated, which is exactly what the per-head states exist for.

**The 5x (17" estimate -> 83" pointing) is not a lag or a bias.**  The estimate
against the truth at index shifts of +-3 samples: the minimum is at shift 0
(17.2" against 48.8" at one sample), and the mean error vector at shift 0 is
0.1" -- the estimate is unbiased and unlagged at the record epoch.  So the loop
responds to the estimate's error *spectrum*, not its amplitude: the white-loop
gain would be ~1-2, and the extra must come from the controller's derivative
path acting on the estimate noise.  The controller gains are not exposed in the
batch (only `pd_integral_limit`), so the kd test needs a spec field; it is the
next experiment, and it belongs to the controller, not the filter.

**Isotropic R.**  The catalogue frame error is isotropic (8.99/8.31/8.99" at
x1), so the differential estimator now uses the scalar axis mean.  Measured:
R = 9.17/9.17/9.17" (x1) and 18.14" (x2), NIS_diff = 1.05 at both, quiet
unchanged (17.4/21.9").  A scalar R cuts the estimator's sampling variance 3x
for information the sensor does not have.

Verdict unchanged: R is calibrated and free to adapt, but the mission is
insensitive to it; P calibration is a statistical exercise with no pointing
payoff at this cadence; the remaining pointing is a controller/loop question.

### 8.10 The pointing is a one-step controller hand-off error (ctrl_predict)

Three claims in earlier versions of this section are retracted, each replaced by
measurement: (i) the "noise colour" explanation; (ii) the "one-step reference
epoch, fixed by leading the guidance" reading, which is a workaround; and (iii)
the use of the blended `point_ang` as a performance metric.  The root cause is the
**controller hand-off**: `ctrl_predict = true` makes the controller consume the
estimate predicted one step forward with `omega_hat`, while the reference is at the
control epoch.

**The physical metric.**  Two histories exist:

* `hist_point_raw_ang_deg` -- truth body at the end of the interval vs the WGS84
  LOS at the *same* end-of-interval time.
* `hist_point_ang_deg` -- truth body at the end of the interval vs `point_dir_i_`,
  the guidance direction evaluated at the *start* of the interval.

The first is the physical pointing: recomputing it independently from the logged
`hist_t`, `hist_r`, `hist_q` and the WGS84 ephemeris reproduces the raw history to
the last digit in every run below.  The second is a *stale-epoch command-tracking*
signal: when the loop is physically good it necessarily reads one step of target
motion (~133"), and when the loop lags one step it reads ~0.  It is anti-correlated
with the physical pointing by construction and must not be quoted as performance.
The pointing maps already use the raw metric.

**Controller facts (0.2 s track interval).**  P and I act on
`e = q_desired^-1 (x) q_current`; D on `omega - omega_ref` with `omega` the true
gyro rate, so the estimate error enters only P and I.  The gains are the implicit
step-aware ones; the integral clamp is 0.5, the torque clamp 0.1 N m and is never
reached.  With `ctrl_predict = true` (the batch default), `q_current` is
`q_hat (x) exp(omega_hat dt)` -- the attitude one control step ahead.  The
published and logged estimate are the same object (`y.q_hat = s.q`), and both the
9-state and two-head paths publish the primary; there is no publication lag.

**The estimate itself is not stale.**  The logged estimate aligns with the truth at
shift 0 (17.4" p50; 48.8" at +/-1 sample), so the filter's epoch is the control
epoch.  The mismatch is added at the controller hand-off.

**Decisive test (two-head 12-state, visible samples, ephemeris metric).**

| configuration | physical p50 | command p50 | est err |
|---|---|---|---|
| `predict T`, lead 0 (current default) | 132.2" | 6.2" | 17.4" |
| **`predict F`, lead 0** | **4.1"** | 133.9" | 17.4" |
| `predict F`, lead +1 | 134.6" | 267.5" | 17.3" |
| `predict F`, est shift +1 | 133.4" | 3.5" | 17.3" |
| `predict F`, est shift -1 | 133.4" | 266.9" | 17.2" |
| `predict T`, lead +1 (the workaround) | 6.6" | 135.1" | 17.4" |

Removing the prediction gives the **best physical pointing, 4.1", with the
estimate unchanged at 17.4"**.  The est-shift +1 reproduces the prediction
(133.4"): the shift is the same operation.  Leading the reference by one step
(+1 with the prediction left on) reaches only 6.6" and is inferior; it was a
workaround for the hand-off, not a fix.

**The 9-state reference.**  One head, `predict T` -> 168.2"; `predict F` -> 6.3"
(est err 23.9").  The report's historical ~11" is the no-prediction loop; the
168"/132" values are the default prediction, i.e. a recent configuration
regression, not a model property.

**Dose response (truth loop, white attitude noise on the control input).**
The knob is in **degrees**: 0.05 / 0.25 / 1.0 deg/axis -> 53.6 / 267.4 / 1065.8"
(visible p50).  That is a ~0.30 pass-through (1069" per 1 deg), linear.  The
earlier "1070x per arcsecond" was a 3600x unit slip (the sigma is in degrees,
not arcseconds); the "knife-edge"/"cliff" reading is withdrawn (0.05 deg is 180"
and the loop simply passes ~0.3 of it).  The low-pass result (4.1/12 ~ 0.34)
agrees.

**gamma and R on the fixed loop** (`predict F`, two-head vector, ephemeris metric;
the old tables used the inverted command metric):

| gamma | true pointing p50 | est err |
|---|---|---|
| x0.03 | 22.00" | 38.16" |
| x0.1 | 12.78" | 26.66" |
| x0.3 | 8.12" | 20.70" |
| x1 | 5.52" | 17.79" |
| x2 | 4.82" | 17.26" |
| x4 | 4.37" | 17.29" |
| x8 | 4.03" | 17.38" |

| R scale | true pointing p50 | est err |
|---|---|---|
| x1/16 | 3.78" | 17.60" |
| x1/4 | 3.81" | 17.48" |
| x1 | 4.08" | 17.36" |
| x4 | 4.97" | 17.71" |
| x16 | 6.82" | 19.07" |

The one-seed numbers above are superseded by the paired six-seed sweep and the
cross-boresight metric in 8.11.  The "plateau" and "mildly better" readings were
an artifact of one seed and of the 3-D (roll-dominated) error; on the paired
physical metric the adaptation wins and gamma keeps giving a little through x64.

**Actuators.**  Torque p50 0.034 mN m, p99 0.10 mN m, max 152 mN m; the clamp is
reached on 7e-5 of steps.  No saturation.  A 2.36 Hz torque ripple (P-term
response to the 5 Hz estimate noise) coexists with a 0.002 Hz pointing drift.

**lqg_ordering** degrades both the estimate and the pointing; not the fix.

**Gates.**  The 19 full-suite failures were reproduced byte-for-byte at the
pre-work commit (`9a485f74`): same 19 test IDs, so they pre-date this work.  See
8.11 for the current numbers.

**Action.**  `ctrl_predict` now defaults to false and `pointing_map.py` sets it
explicitly; the maps carry the setting.  Regenerate them before approval.  The
diagnostics (`ctrl_lead_ref_steps`, `ctrl_est_shift_steps`,
`ctrl_noise_sigma_deg`, `ctrl_predict_true_rate`, `ctrl_use_imu_rate`) stay
default-off.


### 8.11 Paired seeds, cross-boresight, adaptation, and rate sources

**Method.**  Six seeds (600000-600005), paired by seed against the reference
configuration: the accepted vector's gamma (208.12), R = the reported sensor
sigma, adapt off, `ctrl_predict` off.  The physical metric is the ephemeris
pointing.  The new **cross-boresight estimate error** is the angle between the
estimated and true body +X -- the part of the estimate error that moves the LOS;
the 3-D `hist_est_err_deg` is roll-dominated and hides it.  Script:
`diagnostics/pointing_sweep.py` -> `results_opt/pointing_sweep.json`.

**gamma (6 seeds, paired).**

| gamma | pointing p50 | cross-boresight | 3-D err | d vs 208 | seeds better |
|---|---|---|---|---|---|
| 30 | 5.63" | 12.96" | 17.89" | +1.54" | 0/6 |
| 120 | 4.36" | 12.03" | 17.28" | +0.25" | 0/6 |
| **208 (tuned)** | **4.10"** | **12.01"** | **17.33"** | - | - |
| 240 | 4.05" | 11.97" | 17.36" | -0.05" | 6/6 |
| 480 | 3.96" | 11.91" | 17.36" | -0.20" | 6/6 |
| 960 | 3.88" | 11.91" | 17.55" | -0.30" | 6/6 |
| 1920 | 3.83" | 11.91" | 17.64" | -0.34" | 6/6 |

The pointing is still falling at x64 of the old base, so it is not a plateau.
But the cross-LOS estimate error is flat from gamma ~240 (11.9") while the 3-D
error rises: the residual pointing gain (-0.34" total, 8%) is a loop/targeting
effect, not a better estimate.  No "optimum" is claimed until the metric
decomposition below is applied to every gamma point (see 8.12).

**R (6 seeds, paired).**

| R scale | pointing p50 | cross-boresight | d vs x1 | seeds better |
|---|---|---|---|---|
| x1/4 | 3.90" | 11.90" | -0.27" | 6/6 |
| x1 | 4.10" | 12.01" | - | - |
| x4 | 4.99" | 12.46" | +0.89" | 0/6 |
| x16 | 6.98" | 14.19" | +2.80" | 0/6 |

A badly mis-reported sensor does cost (R x16: +2.8"), which the old masked metric
hid.

**R adaptation (6 seeds, paired).**

| configuration | pointing p50 | paired diff | seeds better |
|---|---|---|---|
| nominal R, adapt off | 4.10" | - | - |
| nominal R, adapt on | 3.86" | **-0.30"** | 6/6 |
| R x4 misreport, adapt off | 4.99" | - | - |
| R x4 misreport, adapt on | 3.92" | **-1.14"** | 6/6 |

At the calibrated R the adaptation's gain (3.86 vs 4.10, -0.30, 6/6) is matched
by a fixed R x0.25 (3.90) and nearly by a fixed R x0.5 (3.99; the adaptation is
0.15" better).  At the nominal it therefore acts as a smaller-R tuning constant,
not as a unique robustness gain.  The real value is the misreported sensor:
R x4 4.99 -> 3.92 (-1.14, 6/6), R x16 6.98 -> 4.12 (-2.85, 6/6).  A x2 *actual*
noise with R reported nominal (an under-report) improves only 4.56 -> 4.50
(-0.11, 6/6).  So the production decision should not be reversed on a claimed
nominal gain: the adaptation is a misreport safeguard, and its limitations
(8.12) are the shared R, the outage freeze and common-mode blindness.

**The bank cost.**  `bank_optimizer.evaluate` scores `est_att_rms_track/settle` --
the published estimate's 3-D mission error -- not the pointing and not the
blended metric.  The vector was therefore not tuned on the broken loop.  But the
3-D objective is roll-dominated: the cross-boresight table shows the tuning room
left is <=0.1" (gamma), so no re-optimisation is needed for the pointing.  The
Huber and x2 decisions were judged on the 3-D error and remain valid for it;
re-adjudicating them on the cross-boresight metric is a separate, small exercise.

**Rate sources (flight caveat).**  One seed (the effects are three orders of
magnitude):

| D rate / prediction | pointing p50 |
|---|---|
| D on the true rate (the results above) | 4.1" |
| true rate delayed one control step (`ctrl_rate_delay_steps`) | 17 844" (diverged) |
| rate noise only, 0.006 deg/s on the D input | 12.0" |
| D on the estimated rate (`ctrl_use_est_rate`) | 1528.6" |
| D on the IMU rate (`ctrl_use_imu_rate`, model 0) | 1567.1" |
| D on the IMU rate (`ctrl_use_imu_rate`, model 1) | 1587.3" |
| predict with the estimated rate + lead +1 | 6.6" |
| predict with the true rate + lead +1 | 3.9" |
| predict with the true rate + lead 0 | 133.4" |

The failure is a **rate epoch**, not noise.  Injecting white noise on the true
rate gives ~1300-1870" per (deg/s) of D-rate noise; the measured IMU error has a
0.006 deg/s residual noise, which predicts only ~12.0".  The IMU rate error is
correlated with d(omega)/dt at -0.79..-0.97, i.e. it is a *lagged* sample: the
fit gives ~0.10-0.14 s for the Safran model and 0.28-0.52 s for the simple
model.  A one-control-step delay of the *true* rate diverges the loop
(17 844").  So the 1500" is the D term running on a held/filtered rate; a
correctly timed noisy rate would leave ~12".  The 4.1" remains conditional on
the true rate.  The fix is the rate epoch (a sample at the control epoch, or a
one-step rate prediction), not a rate filter and not a low-pass on the attitude
input.  The prediction-rate test confirms the 2.5" gap between the lead-paired
forms is the `omega_hat` noise (3.9" with the true rate).

**Gates.**  The 19 full-suite failures were reproduced byte-for-byte at the
pre-work commit `9a485f74` (same build, same 19 test IDs): pre-existing and
unrelated to this work.  `test_qraukf` + `test_qraukf_two_heads` +
`test_est_kernel`: 28/28.  `test_cpp_parity` + `test_est_kernel` (the ABI/kernel
interface): 20/20.  The reproducible ABI/kernel-interface gate is `test_est_kernel` (9/9); the C ABI
structs were not modified.  Earlier claims of a separate ABI assertion count are
withdrawn as untraceable (no script, test or artifact in the tree produces one).  The batch default is now `ctrl_predict = false`, and
`tests/test_pointing_handoff.py` locks it and asserts the reference scenario's
physical pointing < 20" (2/2 passed, 1.7 s).  MATLAB/Simulink golden gates remain
blocked (no MATLAB).

**Figure.**  `pointing_map.py` sets `ctrl_predict` explicitly (CLI
`--ctrl-predict`, default off), prints it, and annotates every figure with
`hand-off: ctrl_predict=%s`.  Regenerate the maps before approving them.

### 8.12 Filtered metric, rate margin, fusion split

**P_true is a filtered view, not the estimate error.**  Low-passing the
cross-LOS error vector gives 2.1 / 2.8 / 3.7 / 5.0 / 7.2 / 9.4" at 0.02 / 0.05 /
0.1 / 0.2 / 0.5 / 1.0 Hz; P_true is 4.1".  Only 3-12% of the cross-LOS error
power sits below 0.1-0.2 Hz, so the loop passes the low-frequency tail and
rejects the rest.  "The estimate is 12.6" off the LOS" and "the error is 12"" are
the same geometric fact once P_true ~ 0 (which forces P_est ~ |error|); there is
no cancellation mechanism to claim.  P_true therefore cannot validate the
estimate or a flight pointing in this sim; the estimate error must be quoted
separately.

**Injection (units corrected).**  `ctrl_noise_sigma_deg` is in **degrees**:
1 / 4 / 8.8 / 16 deg/axis -> 1084 / 6801 / 9738 / 18527" (visible p50), i.e. a
~0.30 pass-through (1084" per 1 deg = 0.30 deg/deg).  This matches the low-pass
result (4.1/12 ~ 0.34) and is all the injection says: the loop passes about 0.3
of a white attitude input.  The earlier "1070x per arcsecond" was a 3600x unit
slip; the "timing sensitivity"/"filter attenuates 8.8 inches" reinterpretations
are withdrawn.  Delay sensitivity is established by the delay tests, not by the
injection.

**Rate margin.**  A half-step (0.5) delay of the true rate is tolerated (4.1" at
every gain scale from 1 down to 1/8); a full-step delay diverges at 1, 1/2, 1/4
and 1/8, reaching only 137" at 1/8.  The loop therefore has about half a step of
rate-delay margin, and detuning the gains does not buy a full step.  The
half-step extrapolation `w + e(w - w_prev)` is harmless on the true rate (4.25"
at e=0.5) but does not rescue a realistic rate: Safran e=0.3 -> 1240", e=0.5 ->
6526"; simple model e=0.5 -> 6791", e=1.5 -> 3939".  A correctly timed noisy
rate (0.006 deg/s added to the true rate) gives 12.0-12.3".  The flight-relevant
floor is therefore ~12" *after the epoch is fixed*; the Safran 2.42/6.08" numbers
use the ideal rate and are not flight numbers.

**Fusion split (frame epoch).**  At the frame epochs the raw two-head average
error (the common part) is 5.07", the head-to-head angle (the differential) is
10.33", and the per-head frame error is 5.41".  For independent heads with
sigma ~ 7.3" the average would be 5.2" -- the two heads are independent and the
common mode is *not* the 12".  The fused filter's cross-LOS error (12.0") is
*worse* than the raw average (5.1"): in the no-fixed-bias scenario the filter adds
~7".  The white-noise-limited fusion is already achieved by the raw average; the fused
filter adds ~7" in this no-bias scenario.  Zeroing the ST-bias prior/process noise
(p0_st = 1e-14, q_st = 0) changes nothing, so the bias states are not the cause.
The cause is the R over-report of 8.13: the reported sigma is the legacy 20.6"
fallback against a realized 5-9" frame error, so the filter underweights the
frames; fixed R x0.25 (5.2") recovers the frame level.  Scenario note: these runs use `st_bias_max = 0`.  With the production
default (10" drawn bias) the raw average is 15.1" and the filter 14.1" -- the
filter only marginally removes the bias, and the earlier "17.1" vs 46.5" pair is
not reproduced by this configuration.  The common-mode hypothesis is therefore
not supported (the common part is 5", not 12"), and the bias removal is a
separate open item.

**Adaptation cross-LOS (6 seeds).**

| configuration | cross-LOS |
|---|---|
| nominal off / on | 12.01" / 11.92" (-0.09") |
| R x4 off -> on | 12.46" -> 11.90" (-0.56") |
| R x16 off -> on | 14.19" -> 11.94" (-2.25") |
| actual noise x2, R nominal off -> on | 13.34" -> 13.35" (none) |

So at the nominal the adaptation is the same ~0.1" tuning constant (fixed R
x0.25 gives 11.90"), the *reported*-misreport recovery is real estimate accuracy,
and the *actual*-noise under-report is not recovered (open).  A x4-x16 sigma
misreport is not expected from a characterised flight unit, so this is a
safeguard, not a nominal feature: keep `QRAUKF_ADAPT = False`.

**Adaptation limits (stated, not tested away).**

* *Shared R.*  The joint differential gives only the mean of the two heads'
  variances; a head made noisy inflates the R applied to the good head.
* *One head out.*  The differential requires the joint 6-d update.  With one
  head valid the fused-pair filter takes the single-head measurement path and the
  code deliberately does not fall back to the single-head window (negative by
  construction there); R is frozen at its last value.  Outage performance is not
  characterised by these runs.
* *Common-mode error.*  The differential cancels it by construction, so R is
  under-estimated against any common-mode error source.


### 8.13 Where the 12" actually comes from: the reported sigma, not the filter

**Sub-step epoch: rejected.**  The boresight estimate error (12.5" p50, the DCM
row difference -- the `quat_error_vec` 0.15" was a pybind-convention artifact)
decomposes as: along-track mean **+0.00"**, cross-track **12.48"**.  Interpolating
the truth at t+delta gives a symmetric minimum at **0 ms** (12.5 at 0, 14.2/14.4
at +/-5, 18.2/18.4 at +/-10, 29.8/30.4 at +/-20).  There is no sub-step epoch
offset: the 12" is a cross-track estimate error.  The raw-average 5.07" is a 3-D
error at the frame epoch; the fused 12.5" is the cross-track error at the control
epoch.  The raw average's cross-track is bounded by its 3-D norm (5.07"), so the
filter is worse like-for-like by ~7"; this is not a 3-D/2-D artifact.

**Per-head: the heads are equal.**  Head 1 frame error 5.41", head 2 4.86"
(3-D, frame epochs, both against truth).  The head-to-head angle is 10.33" versus
7.27" expected from independent 5.41/4.86 heads: a mild anti-correlation (roll
geometry), not a noisy second head.  The shared-R concern is therefore secondary
(the heads are similar); the optimal equal-weight fusion would be ~3.6-4.6", far
from the filter's 12.5".

**The real cause: the reported sigma is the legacy fallback.**  The catalogue
tracker's `sigma_static` is 0 by default, and `sad_single_run.cpp` replaces it
with the legacy `spec_.star.sigma` = 1e-4 rad = **20.6"** ("only when the
catalogue's own floor is unset").  The realized frame error is 5-9".  The filter
therefore uses R = (20.6")^2, underweights the frames, and its posterior is the
model prediction (12.5") rather than the frames (5-9").  This explains:
the 12" floor; why fixed R x0.25 (5.2" ~ the actual) drops the pointing to 3.8-
3.9"; why the adaptation at the nominal (3.86") matches fixed R x0.25 (3.90");
and why the raw average (5.07") beats the filter.  **The lever is the R
calibration** (report the realized frame error, or set the catalogue
`sigma_static` to the datasheet floor and stop the legacy fallback), not gamma,
R adaptation or the filter structure.

**Adaptation on real under-reports (actual noise x4/x8, R reported 20.6").**
Off -> on: x4 5.9" -> 6.2", x8 8.8" -> 9.9".  The adaptation raises R toward the
true noise, but the pointing objective prefers a smaller R (a higher gain, less
lag), so it slightly hurts.  The adaptation's only clear win is the *reported*
over-report (R x4/x16: -1.14"/-2.85"), i.e. when R is already too large.  With
the sigma calibrated, keep `QRAUKF_ADAPT = False`.

**Rate decomposition and the gain law.**

| configuration | P_true |
|---|---|
| lag 0.5 step only | 4.1" |
| lag 0.7 step only | 4.4" |
| noise 0.006 deg/s only | 12.0" |
| lag 0.5 + noise | 12.4" |
| lag 0.5 + noise, extrap 0.5 | 12.3" |
| lag 0.7 + noise, extrap 0.7 (a lead) | 29 017" (diverged) |
| Safran actual | 1587.3" |
| Safran + extrap 0.3 | 1240.3" |
| Safran + extrap 0.7 | 288 117" (diverged) |

The pure lag (4.1-4.4") and the pure noise (12.0") add (12.4"); the extrapolation
is harmless at the matching e (12.3") but an over-extrapolation is a lead, and a
0.7-step lead diverges just as a 1-step lag does -- the loop is symmetric in
lead/lag.  The Safran's 1587" is *not* the pure lag+white-noise (which gives
12.4"); its rate error has a structural/coloured part that the simple model does
not reproduce.

For the delay margin, the *law* matters: uniform scaling of K and P (my earlier
"1/8") never tolerates a full step (17.5 km at 1/2, 16.2 km at 1/4), but the
**bandwidth law K x g^2, P x g** at g = 0.25 gives **3.5"** with the 1-step
delay.  Reducing the attitude bandwidth while keeping the damping ratio is the
lever; detuning D alone is not.  A rate state (or a correctly timed model-based
rate) remains the flight answer, together with that bandwidth margin.


### 8.14 One error metric: corrections and the open comparison

**One metric, unit-tested.**  `quat_to_rotvec` returns the rotation angle (a
known 10" rotation reads 10.000"), while `quat_error_vec` returns theta/2 (it
reads 5.000" for the same input).  The 0.15" vs 12" discrepancy was the two
functions being compared, not a pybind artifact.  `diagnostics/error_metric.py`
implements one function, theta = 2 asin(|vec(conj(q1) (x) q2)|), with
`tests/test_error_metric.py` (a known 10" rotation reads 10"; a roll about the
boresight gives 0 cross-LOS; a 10" pitch gives 10" cross-LOS).  Every number
below uses it.

**Per-head / average / differential (frame epoch, one function).**

| quantity | p50 | rms |
|---|---|---|
| head 1 | 5.41" | 12.27" |
| head 2 | 4.86" | 11.89" |
| raw two-head average | 5.07" | 8.56" |
| head-to-head differential | 10.33" | 17.05" |

The vector identity holds exactly at the rms: mean|a|^2 = (|e1|^2+|e2|^2)/2 -
|d|^2/4 = 73.2"^2.  With the rms, head 1 and head 2 (12.27/11.89) give an
expected differential of 17.1" (measured 17.05") and an expected average of
8.55" (measured 8.56") -- **the heads are independent and equal (rho ~ 0)**.
The "mild anti-correlation" and the "7.24 per head" readings came from treating
the p50s as rms; both are withdrawn.

**The R over-report root cause is withdrawn.**  Fixed R x1/16, x1/64 leaves the
estimate cross-LOS at ~12" (11.88, 12.24 at the record epoch), and the R -> 1
test does not converge to the raw average.  At the adapt-on point (R ~ 9.7",
NIS_common ~ 0.11) the filter is a *follower* (P ~ 20", K ~ 0.8), so the
"posterior = model prediction" story is also withdrawn.  The estimate-vs-raw
comparison is **open**: the frame-epoch estimate logging shows ~172" at the
frame against 17.4" at the record, i.e. the published estimate is a step old
relative to the frame truth in the logs -- an epoch/comparison issue, not an R
issue.  The next step is the offline bisection on the recorded frames (pure
frame average -> add propagation -> add the update), as proposed.

**Scenario.**  All tables above use `st_bias_max = 0` (no fixed tracking bias).
The bank was tuned at the default 10" bias.  At 10": estimate cross-LOS 14.05"
and the raw average 15.14" -- the filter is slightly better; the zero-bias
"filter worse than raw" is a scenario the bank was not tuned for.  Tables must
state which bias is in use.

**Adaptation on real under-reports (estimate metric).**

| actual noise | off (p50 / rms) | on (p50 / rms) |
|---|---|---|
| x4 (36") | 16.63 / 21.12" | 16.36 / 20.46" |
| x8 (71") | 22.71 / 30.43" | 21.19 / 26.69" |

With the estimate metric (not P_true), the adaptation **does** improve the
estimate when the noise is truly higher, as theory predicts.  The earlier
"adapted is worse" was the P_true (discarded) reading.  The production decision
therefore depends on whether the flight sensor can under-report; the estimate
benefit is real, and the reported-misreport case (x4/x16) remains the strong win.

**Bandwidth law: no delay-margin benefit shown.**  With the estimate metric the
1-step delay and the bandwidth law (K x g^2, P x g at g = 0.25) leave the
estimate cross-LOS unchanged (11.75-12.14"), while P_true reads 3.5" -- the
lower P_true is the lower bandwidth low-passing the same error, not a delay
margin.  The slew-settling-disturbance trade was not tested (the track estimate
RMS stays ~0.0056 deg); the "bandwidth is the answer" claim is withdrawn.

**Safran rate: white after the lag.**  Removing the 0.12 s lag leaves a rate
error with std 0.0059 deg/s and ACF lags 1-5 of 0.08/-0.03/-0.03/0.00/0.02, with a
flat PSD (low/high band ratio 1.28): a pure lag plus white noise, not a
structural/coloured error.  The "coloured" claim is withdrawn.  The lag+white
reproduction gives 12.4", while the actual Safran rate gives 1587" -- that
remaining discrepancy is unresolved (bias/epoch/scale in the Safran path).


### 8.15 Fair baseline, tails, per-axis units, 10" bias, Safran components

**Fair raw baseline (no bisection needed for the gap).**  Carrying the raw
two-head average from the frame epoch to the record epoch with the *true* delta
q (zero added noise) and scoring both with the one function at the record epoch:

| at the record epoch | p50 | rms |
|---|---|---|
| raw average (truth-carried) | 5.07" | 8.56" |
| filter (published estimate) | 17.36" | 20.24" |

The 17.4" is the **p50**; the **rms is 20.24"**, and the bank cost
(`est_att_rms_*`) uses the rms.  The filter-vs-raw gap is real (2.4x at the
rms) and is not an epoch artifact; R x1/16..x1/64 does not close it, so the
bisection now has to explain a genuine processing gap, not a comparison error.

**The tails are real, not sigma heteroscedasticity.**  Per-head error
(head 1): kurtosis **6.1**, percentiles [5.4, 21.0, 36.4, 46.8]" at
[50, 90, 99, 99.9]%, rms/p50 **2.27**.  Normalising by the rate-band sigma
gives rms/p50 2.26 -- unchanged -- so the tail is not the reported sigma varying
with the rate; it is heavy-tailed or time-varying in a way the band does not
capture.  Consequences: the Huber's x2 win rests on real tails (supported); the
winsorised R estimator measures the **core**, not the rms the filter's R is
meant to represent (a mismatch); every p50 table hides the tail.  Report the rms
and the kurtosis, not only the p50.

**Per-axis units do not reconcile.**  From the one function the frame rms is
12.27"/sqrt(3) = **7.08" per axis**; the head-to-head differential gives
17.05"/sqrt(2*3) = **6.96" per axis**.  The kernel's differential NIS at
R = (9.7")^2 is 1.01-1.05, implying ~**9.7" per axis** -- about 38% higher.
The realized frame-based R is ~7.1^2 = 50"^2, not 9.7^2 = 94"^2.  "R calibrated"
is therefore established only in the kernel's own (differential-innovation)
units; the two quantities/windows differ (bias-state contribution, track phase,
possibly roll anisotropy).  Recompute the differential observable and
`true_frame_sigma` with the one function before quoting a calibrated R.

**10" bias spot check (6 seeds, estimate cross-LOS p50/rms).**

| configuration | p50 | rms |
|---|---|---|
| base | 12.99" | 15.64" |
| adapt on | 12.93" | 15.57" |
| gamma x2 | 13.00" | 15.61" |
| R x0.25 | 12.94" | 15.57" |

All within 0.1": the gamma/R/adaptation flatness seen at zero bias holds at the
default 10" bias too (spot check).  The full six-seed gamma/R tables and the
per-head bias-state error at 10" remain to be run; the "no gamma/R gain" and
"keep adaptation off" statements are now supported at both biases, but the
complete tables are still pending.

**Safran components.**  The mean rate error is [2.05e-3, 2.8e-5, -1.3e-3] deg/s
and the regression slopes of omega_imu on omega_true are [0.993, 0.949, 1.000]
(axis 1 has a ~5% scale error).  A steady rate bias of 2e-3 deg/s maps to an
attitude offset of (rate gain/attitude gain) x delta_omega ~ 6", and the scale's
steady offset is ~32" -- **neither can produce 1587" as a steady offset**.  The
lag + white model gives 12.4".  The remaining candidate is the ~5% scale error
acting on the *damping* of a loop that sits near its stability boundary; the
component replay (true rate + mean, + scale, + lag) is the next test and should
replace the unresolved "structural/coloured" wording.

**R adaptation: the honest framing.**  Established: the estimator is unbiased
(1.003x over 8 seeds), calibrated in the kernel's NIS_diff terms (1.01-1.05),
harmless with the head-2 fix, recovers real accuracy under x4-x16 *reported*
misreports, and helps modestly when the true noise is x8 (-1.5" p50).  Not yet
established: whether R = 9.7" matches the realized frame noise (8.15 above says
the frame-based value is ~7.1"), and the behaviour at nonzero bias beyond the
spot check.  `QRAUKF_ADAPT = False` stays; the report frames it as a validated
safeguard against sigma misreporting, not a nominal performance feature.


### 8.16 Pre-report checks: what must not be claimed yet

**1. The 2.4x filter-vs-raw gap is not like-for-like.**  The true-dq-carried raw
average is 5.07/8.56" (p50/rms); the filter at the record epoch is 17.36/20.24".
But the raw was propagated with the *true* delta q (zero error) while the filter
propagated with the IMU rate (noise, bias, scale, lag).  A crude propagation of
the raw with the raw IMU gives 24.1" p50 and a huge tail -- i.e. the propagation
is a first-order term, but the crude version is *not* the filter's propagation
(the filter uses the bias-corrected rate and the model).  The clean comparison
needs the filter's **posterior at the frame epoch, before propagation**; the
current frame logging (`hist_qhat_frame`) is one step old (172" vs 17.4" at the
record), so the hook is wrong.  **Do not report the 2.4x gap** until the frame
posterior is logged correctly and the raw is propagated with the same omega-hat.
The filter is near-Gaussian (17.36/20.24 = 1.17) while the raw is heavy-tailed
(5.07/8.56); the p50 gap (3.4x) is the one to explain, and the propagation
asymmetry can account for part of it.

**2. Tail vs NIS: the two data sources still disagree.**  Per-head frame
rms/p50 is 2.27, the differential 1.65, the average 1.69 (heavy tails).  The
kernel's `NIS_diff` is 1.01 against a winsorised R.  The kernel's per-axis is
9.4-9.7" (CSV/NIS), the new frame metric 7.0-7.1" for both the frame and its
differential; the old `true_frame_sigma` 8.87" agreed with the kernel.  Likely
separator: the kernel's innovation difference carries a **state-error
projection leak** (the two heads are measured through different mounts, so the
common attitude error does not cancel exactly); the quadrature 9.7^2 ~ 7.0^2 +
6.7^2 is consistent with a ~6.7" leak.  The "calibrated" wording must stay out of
the report, and R=9.7" must not be called the true sensor noise (the frame-based
value is 7.0").  Reproduce the old 8.87" and the kernel's innovation on the same
window (track, both heads valid, same samples); check `nu1-nu2 = e1-e2` sample by
sample; if the leak is confirmed, R is over-estimated relative to the sensor.

**3. Winsorised R targeting the core is the consistent choice.**  With a Huber
update already down-weighting tails, R should represent the core scale; an rms R
would double-count the tails.  Keep the winsorised estimator; report `NIS_diff`
on the raw samples *and* underline the core-vs-tail distinction (this corrects
the "mismatch" wording of 8.15).

**4. The 10" flatness is the common-mode floor.**  A constant per-head bias is
unobservable in common mode, so the 14.05" vs 15.14" floor cannot move with
gamma, R or adaptation; the differential part is the observable one.  The spot
check confirms the floor, not that R/gamma do not matter.  The full tables must
report the estimated differential bias against its truth.

**5. Safran: the lag does not explain 1587" and the scale is weak.**  The pure
delays of 0.10-0.14 s (0.5-0.7 step) give 4.1-4.4", and a first-order lag of the
same time constant has *less* phase than the pure delay, so it cannot produce
1587" either.  The 5% axis-1 scale is weak (the uniform 1/8 gain is harmless at
zero delay).  The 1587" remains unexplained; the next tests are the in-loop rate
logging (the exact `qi_.omega` each control step) and the closed-loop pole
computation with the actual first-order rate filter.

**R adaptation: final framing.**  `QRAUKF_ADAPT = False` stays.  The report may
say: the estimator is unbiased in the synthetic case (1.003x), the adaptation
recovers real accuracy under x4-x16 *reported* sigma misreports, and it is
harmless with the head-2 fix.  It may **not** say that R=9.7" is the true sensor
noise or that the estimator is "calibrated" until the differential/innovation
leak of check 2 is resolved.


### 8.17 Propagation floor, mount leak, and the 1500-1590 ceiling

**The 24.1" raw+IMU result is the propagation floor, not a filter defect.**  The
raw average carried with the raw IMU over one step gives 24.1" p50 (and a heavy
tail); the filter at the record epoch is 17.4".  The filter is therefore *better*
than the naive propagation, and the remaining gap against the true-dq-carried
raw (5.07") is dominated by the one-step propagation cost: gyro noise
(~0.006 deg/s -> ~4"/axis/step, ~7.5" 3-D rms), the 5% axis-1 scale on a 133"
step, and the lag.  This also explains the record-epoch error being flat across
K ~ 0.3-1, gamma x0.25-x64 and R x1/64-x1: those act on the posterior, while the
record error = posterior + propagation, and the propagation depends only on the
gyro.  The filter's near-Gaussian shape (17.36/20.24 = 1.17) against the raw's
heavy tail (5.07/8.56 = 1.69) is what a white gyro term dominating the record
error looks like.  A steady-state Kalman estimate with 0.006 deg/s gyro noise and
R = 7" gives a ~6.5" 3-D posterior, below the raw 8.6"; the ~20" is added after
the update.  **The 2.4x and 3.4x gap figures stay out of the report** until the
two tests are done: (1) the filter with the true rate in the propagation (ideal
gyro) -- if the record error falls toward 6-8", the floor is confirmed; (2) the
frame-epoch posterior hook fixed so the error is measured before propagation.

**The mount leak is the leading explanation of the 38% units gap.**  The
kernel's differential is 9.7"/axis, the frame-based value 7.0"; the quadrature
9.7^2 ~ 7.0^2 + 6.7^2 is consistent with a ~6.7" state-error projection leak
when the two heads' innovations are formed in their own sensor frames (different
mounts) and then subtracted.  Test: regress the recorded `nu1-nu2` on the filter
error `delta x`; a slope of ~0.55 of the 12" error confirms it; the gamma x0.03
run (38" error) should show the adapted R inflated.  If confirmed, the "P-free"
differential is not P-free in the kernel; build the difference in a common frame
(or apply H1-H2 explicitly) before the R estimator.  Until then "calibrated"
stays out and R = 9.7" is not the sensor noise.

**The 1500-1590" band is a loop limit cycle, not a ceiling artifact.**  In the
Safran-rate case: torque p50 8.6 mN m (vs 0.034 at the nominal), max 152 mN m,
the 100 mN m clamp hit on <0.1% of steps, so the actuator is not the bound; the
pointing p50 is 1587" with max 5294" and 87% of the visible samples within 1 deg,
so the in-cone mask is not the bound either.  The three rate sources landing
within 4% reflects a shared dynamical amplitude.  The simple model (tau
0.28-0.52 s = 1.4-2.6 steps) is already explained by the >1-step delay result;
only the Safran case (tau ~0.12 s) needs the closed-loop pole calculation with
the actual first-order rate filter.

**Report guidance.**  Quote the estimate error at the record epoch together with
the frame-epoch posterior, and label the propagation floor explicitly.  Keep
"calibrated" and the "2.4x gap" out until tests 1-2 and the mount-leak
regression are resolved.  The adaptation remains framed as a validated
misreport safeguard, `QRAUKF_ADAPT = False`.


### 8.18 Untested explanations: downgrade to hypotheses

The three explanations in 8.17 were framed too strongly.  None has been tested;
the record is corrected here.

**1. The propagation budget does not close.**  The raw+raw-IMU result of 24.1"
p50 minus the 5.07" raw floor in quadrature leaves ~23.6" of propagation error.
The budget is: gyro noise ~7.5" 3-D rms, the 5% axis-1 scale <= 6.7" on a 133"
step, and the mean rate error 1-6" -- about 11-12" rms, half the measured value.
A term is missing: a mean-vs-instantaneous rate convention, the lag, or a
frame/epoch issue on the IMU path.  The 0.006 deg/s figure is the *lag-removed*
residual; the budget must use the **total** rate-error rms (lag, mean, scale
included) x dt, per axis.  The "~6.5" posterior" is a back-of-envelope guess, so
"the ~20" is added after the update" is a hypothesis, not a result.  The
arbiter is the ideal-gyro run; if the record error stays >= 15" it is not the
propagation floor.  The replay must be done one component at a time (true rate +
mean, + scale, + lag, + noise), through the **filter propagation** and then the
**controller D path**; the unexplained 23.6" and the 1587" both live on the IMU
path, so one experiment may resolve both.

**2. The mount leak is not established; the CSV argues against it.**  The old
per-run data show the kernel differential tracking the frame sigma closely:
9.4/8.87 = 1.06 at x1 and 17.7/17.8 = 0.99 at x2.  A 6.7" leak in quadrature
would predict ~11.1" at x1 and ~19.0" at x2 -- neither is observed.  The relation
9.7^2 = 7.0^2 + 6.7^2 has one free parameter and is not evidence.  The 38% gap
is more likely *definitional*: the old 8.87" is a std about the mean over a
window, the new 7.08" is an rms/sqrt(3) over the track phase.  Order: reproduce
8.87" with the new function on the same window; then compare var(nu1-nu2) with
var(e1-e2) sample by sample -- if they agree within a few percent there is no
leak.  If a leak is real, compute its size from the mount matrices (a ~100 deg
cant gives ~1.25x the common error per axis; the earlier "0.55 slope" was loose
and must not be the test).  A real leak would create positive feedback
(R up -> K down -> error up -> leak up -> R up), bounded only by the
[0.25, 4] sigma clamp.  "Calibrated" stays out either way until this is resolved.

**3. "Limit cycle" is a label, not a finding.**  No periodicity has been shown.
A bounded amplitude with no actuator clamp (torque p50 8.6 mN m, clamp hit
<0.1%) and no mask bound (87% within 1 deg, max 5294") needs another bound to be
identified: the integral clamp (0.5), the quaternion shortest-path sign flip in
e = q_des^-1 (x) q, or the step-aware gain structure.  Three rate sources landing
within 4% points to a bound not tied to the rate error.  The tests are the
pointing/torque PSD (a 2.5 Hz Nyquist peak or a subharmonic would support a
cycle) and the same runs with the integral clamp removed.  Until then the word
is withdrawn from the report.

**4. Report wording (final).**  Hold the 2.4x/3.4x gap, "calibrated", and also
"propagation floor" until the ideal-gyro run; label the IMU-path term as
unexplained.  The R-adaptation line stands: a validated misreport safeguard,
QRAUKF_ADAPT = False.


### 8.19 Run 1 and run 2, and the claims table

**Run 1 (same-window reconciliation).**  On the old window (visible, |w| <
0.16 deg/s, head 1, per-axis std about the mean) the new one-function reproduces
the old value *exactly*: 8.963" vs 8.963".  The track-only rms/sqrt(3) is
7.083".  The 38% was the window/statistic, not a leak.  var(nu1-nu2)/var(e1-e2)
= 1.24 (3-D mean; per-axis 0.44/3.30/2.44, i.e. the two frames are rotated
relative to each other), sigma_d = 9.38" (innovations) vs 8.44" (frame errors):
a ~11% sigma excess, not the 6.7" (38%) a leak predicted.  R = 9.7" is
consistent with the whole-window frame sigma 8.96" plus that ~8-11% excess; the
track-only 7.08" is a narrower window.  "Calibrated" can be restored only in the
whole-window/innovation units, with the frame rotation noted.

**Run 2 (ideal gyro, `est_ideal_rate`).**

| | 3-D p50 | 3-D rms | cross-LOS p50 | cross-LOS rms |
|---|---|---|---|---|
| nominal (IMU) | 17.36" | 20.24" | 11.98" | 14.46" |
| ideal (true rate) | 7.52" | 11.27" | 3.16" | 4.91" |

The propagation is the floor: the record error falls by ~10" p50 / ~9" rms 3-D
and the cross-LOS by ~8.8"/9.6", and the ideal posterior (7.52" p50 / 3.16"
cross-LOS) is near the raw average (5.07" / 2.38" cross-LOS).  The record error
= posterior + propagation; the flatness across K/gamma/R is because those act on
the posterior while the record error is the propagation.  The "2.4x gap" is
therefore the propagation, not a filter defect: like-for-like, the posterior
matches the raw average and the record error is the gyro path.

**Claims table.**

| # | claim | evidence | status | what would change it |
|---|---|---|---|---|
| 1 | `ctrl_predict=false` collapses the pointing 132 -> 4.1" | lead test | established | none |
| 2 | reference lead is inferior to removing the prediction | lead test | established | none |
| 3 | pointing 4.1 / 3.86" with the true-rate D | paired seeds | established, conditional on the true rate | rate path |
| 4 | flight pointing ~12" with a correctly timed noisy rate | rate-noise sweep | established, conditional | epoch fix |
| 5 | posterior (ideal gyro) 7.5" p50 / 3.2" cross-LOS | run 2 | established | frame-hook fix |
| 6 | record error = posterior + propagation | run 2 | established | frame-hook fix |
| 7 | "2.4x filter-vs-raw gap" | run 2 (posterior near raw) | withdrawn | none |
| 8 | R over-report as the root cause | R x1/16..x1/64 flat; run 2 | withdrawn | none |
| 9 | 38% units gap is definitional; ~11% innovation excess | run 1 | established | mount-matrix sizing |
| 10 | R = 9.7" calibrated | run 1 (whole-window 8.96 + excess) | tentative, kernel units only | bias/outage tables |
| 11 | gamma/R pointing flatness (bias 0 and 10") | paired seeds + spot | established | full 10" tables |
| 12 | adaptation: misreport safeguard; nominal = tuning constant | x4/x16 + R x0.25 | established | sensor misreport risk |
| 13 | rate margin 0.5 step; 1-step delay diverges | delay x gain | established | first-order-lag poles |
| 14 | bandwidth law gives delay margin | estimate unchanged | withdrawn | slew/settle tests |
| 15 | 1500-1590" band is a limit cycle | torque/mask ruled out | hypothesis | PSD + integral-clamp rerun |
| 16 | the ABI assertion-count claim | no artifact in the tree | withdrawn | none |
| 17 | Safran mean/scale explains 1587" | magnitudes | withdrawn | D-path replay |
| 18 | propagation budget closes | measured 16.8-23.6" vs ~11-12" | open (does not close) | component replay |


### 8.20 Ideal-rate results: the tuning was covering the propagation

**Innovation differential and R window (adapt on).**  The trace ratio
var(nu1-nu2)/var(e1-e2) drops from **1.239** (nominal) to **1.085** (ideal rate):
the 24% excess is mostly the prediction/state leak, and the extra per head
(9.41^2 - 8.46^2 = 16.9"^2 -> 8.78^2 - 8.43^2 = 5.9"^2) falls from **4.1" to
2.4"**, as predicted.  The adapted R in the ideal run is 9.36" over the whole
window, 9.46" in the quiet window (|w| < 0.16 deg/s) and 8.31" in the visible
window; the same-window comparison (quiet R 9.46" vs the quiet two-head
sigma_d = 8.43") is **+12%**, not +37%.  The R tracks the window; the
two-head comparator is sigma_d = 8.43", not head 1's 8.96".

**Ideal-gyro sweep (6 paired seeds; estimate error at the record epoch, one
function).**

| config | p50 | rms |
|---|---|---|
| gamma 30 | **5.74"** | **8.23"** |
| gamma 208 (tuned) | 7.60" | 11.35" |
| gamma 960 | 8.38" | 12.71" |
| R x0.25 | 8.27" | 12.45" |
| R x4 | **6.38"** | **9.34"** |
| adapt on | 8.35" | 12.64" |
| adapt + R x4 | 8.27" | 12.45" |

With the ideal rate the record error is strongly gamma/R-sensitive and the
optimum has moved: gamma 30 (small process noise, trusting the model) is best;
the tuned gamma 208 (large process noise, trusting the frames) is ~30% worse;
a larger R helps because the model is exact; the adaptation (which lowers R
toward the measured noise) *hurts* the posterior.  So gamma = 208 was covering
the real IMU propagation error; the earlier flatness was the propagation masking
the tuning.  The flight fix is a better rate source followed by a re-tune; the
adaptation stays a misreport safeguard, not a posterior feature.

**Gates with the new flag.**  Full suite **117/136** (the same 19 pre-existing,
byte-identical at 9a485f74); filter/parity/kernel/handoff/metric subset
**45/45**.  `est_ideal_rate` is default-off.

**Claims-table updates.**  Row 11 (gamma/R flatness): *conditional on the IMU
rate; with the ideal rate the optimum moves to gamma ~30 / larger R*.  Row 12
(adaptation): *the nominal lower-R is a tuning constant; it hurts the ideal-rate
posterior; safeguard only*.  Row 10 (R = 9.7"): *+12% over the same-window
sigma_d = 8.43" (quiet), window-dependent; not the track 7.08"*.  Rows 5/6
(posterior/record): *supported, one seed and one flag; the quadrature IMU term
is 15.6" p50 / 16.8" rms, leaving ~12" of the propagation budget unresolved*.
