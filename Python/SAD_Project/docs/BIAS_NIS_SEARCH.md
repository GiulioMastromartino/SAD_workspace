# NIS-selected star-tracker bias in a mid-track nadir window

Status: **initial experiment, completed**.  Branch `feat/bias-nis-search`,
based on `feature/st-bias-9state` at `49d369ef`.

This is the first test of a proposed feature: during nadir pointing, sweep
candidate star-tracker bias values and use the filter's own NIS to select the
candidate closest to the drawn truth.  The two-head result is negative for the
*absolute* per-head bias and positive for the *differential*: the window NIS
reproduces the filter's state, the absolute error is the unobservable common
mode, and the observable differential is already estimated better by the
filter than by the 120 s window search.  The single-head control (section 5.5)
is negative for every component: with one head the entire bias is the gauge,
so there is no differential to recover.  The truth-seeded control (section
5.6) shows why the NIS cannot be used as an absolute objective: even with the
true bias and attitude, `NIS/dof` is 0.198, not 1, and the nominal wrong state
scores 0.200.

## 1. Question

The 12-state two-head QRAUKF carries one constant body-frame bias block per
star-tracker head.  The tracker draws independent biases per run.  With no
independent attitude reference the **common mode** of the two biases is a gauge
and the **difference** is observable (`docs/ST_BIAS_STATE_FIX_PLAN.md` §2).
The experiment asks a narrower, operational question:

> Given only the innovations and the innovation covariance recorded by the
> filter during a quiet mid-pass window, does a candidate bias that minimises
> the window NIS land closer to the drawn truth than the filter's own bias
> state?

If yes, the NIS could be used in flight to re-anchor the bias after a manoeuvre
or a tracker swap.  If no, the negative result says why and what would be
needed instead.

## 2. Configuration

| item | value |
| --- | --- |
| bank | `results_opt/bank_result_bank4_twohead_v2.json` (4 members; member 0 is the primary filter whose NIS/bias KPIs are recorded) |
| filter | 12-state two-head QRAUKF, per-head bias blocks (`qraukf_n_st_heads = 2`) |
| heads | 2: catalogue heads at (53.5°, 145°) and (100°, 180°) |
| star tracker | model 2 (catalogue / Wahba reference) |
| track step | 0.2 s (the bank's two-head design point) |
| `QRAUKF_ADAPT` | **False** (production default) |
| `ctrl_predict` | **False** (production default) |
| controller | `ctrl_use_est = True`, filter in all phases (`est_track_only = False`) |
| drawn bias | `st_bias_max = 10"` per axis, uniform, per head |
| seeds | 700001-700006 |

The recorder is enabled for the selected history run only
(`record_history = True`, `record_filter_diag = True`, `history_run = 0`).
The production defaults are not changed.  The NIS/bias KPIs in the batch
(`est_st_bias_hat`, `est_nis_*`) also refer to the primary filter, member 0.
The measured body rate is 0.063 deg/s, far below the bank's schedule threshold
`w_lo = 5 deg/s`, and no dropout in the window reaches the 10 s coast gate, so
member 0 stays scheduled there (it is published 95 % of the whole track; the
other 5 % is the bank's high-rate/coast tail).

The single-head control in section 5.5 is a separate configuration: one
catalogue head (`st_secondary = 0`), the 9-state filter
(`qraukf_n_st_heads = 1`).  It is run both at the matched 0.2 s cadence and at
the 9-state production cadence (1.0 s); everything else is identical.

## 3. Window

Selection rule, implemented in `select_window`:

1. `track_start` is the first history sample with a defined pointing target.
   The mission enters Track when the slew settles; in these runs it is
   `t = 6.9 s`.
2. Pass 1 is `[track_start, track_start + T_ORBIT]` with
   `T_ORBIT = 5711.7 s`.
3. The window is 120 s long and centred on `track_start + 0.5 T_ORBIT`
   (`--window-center-frac 0.5`).  Candidate windows are scanned in 10 s steps
   within the middle half of pass 1; the exact centred window is always
   included.  A window is eligible when its mean body rate is ≤ 0.5 deg/s
   (the tracker's full-performance band) and at least 90 % of its expected
   5 Hz samples carry a fused frame.
4. Among eligible windows, the one closest to the requested centre wins.
   If none is eligible, the rate bound is relaxed to 1 deg/s and the coverage
   bound to 50 %, and the JSON records `relaxed: true`.

For all six seeds the same window was selected:

| quantity | value |
| --- | ---: |
| window | 2802.74 - 2922.74 s (mid-pass of orbit 1) |
| filter samples | 600 |
| joint two-head frames (6 dof) | 541-556 |
| single-head frames (3 dof) | 43-58 |
| empty samples (no fused frame) | 0-2 |
| NIS dof in the window | 3420-3465 |
| mean body rate | 0.063 deg/s |
| p95 body rate | 0.066 deg/s |
| valid fraction | 99.7 % |

The 47 or so single-head frames are mostly one head dropping out while the
other remains valid.  They use the correct 3-dof statistic and the correct
head's bias shift; the joint frames use the 6-dof statistic.

## 4. Innovation model and the NIS-vs-bias shift

### 4.1 Measurement model and sign

The filter forms the residual

```
q_meas_corr = q_meas (x) exp(b_used)
z           = rotvec(q_meas_corr (x) conj(q_pred))
```

where `q_pred` is the predicted body-from-inertial attitude and `b_used` the
pre-update bias state.  The catalogue tracker reports
`q_meas = q_true (x) exp(-b_true + noise)`, so to first order

```
z_body = C_bi z = eta + (b_used - b_true) + v
```

with `C_bi = quat_to_dcm(q_pred)` and `eta` the body-frame attitude error.
The recorded `z` is an **inertial** rotation vector; the body-frame residual is
`C_bi z`.  This sign and frame were verified against `qraukf_step` (see
`tests/test_bias_nis_search.py`); the shift is `+delta`, not `-delta`, and the
rotation by `C_bi` cannot be dropped over a 120 s window because the body
rotates by ~7° in inertial space.

### 4.2 Analytic candidate shift

For a candidate absolute bias `b_cand = b_used + delta`, the body-frame
innovation becomes

```
z_body(cand) = z_body + delta
```

(per head, with `delta` constant in the body frame).  For a joint two-head
frame both blocks are stacked:

```
z6(cand) = [z1 + delta1 ; z2 + delta2]
```

and the innovation covariance is rotated to the body frame with
`S_body = R6 S R6'`, `R6 = blkdiag(C_bi, C_bi)`.  The mission is **not**
re-run for a candidate; the recorded `z` and `S` are reused.  The S update
caused by the candidate is second order in `delta` and is ignored.

The unit test checks this against the C++ kernel over ±20" on one head and on
a joint frame: the body-frame shift matches to < 0.03", and the analytic NIS
matches the kernel's raw `last_nis` to 1e-6.

### 4.3 NIS and dof

For each fused frame `k`:

```
NIS_k(delta) = z_body,k(delta)' S_body,k^-1 z_body,k(delta)
```

The window statistic is the sum, normalised by the number of estimated
components:

```
NIS/dof = sum_k NIS_k / sum_k dof_k ,   dof_k = 3 (single head) or 6 (joint)
```

`NIS/dof` has expectation 1 when the filter's `S` matches the innovation
statistics and the candidate is at the truth.  The nominally consistent value
is therefore `1.0`, not `0`.  The NIS is evaluated *before* the Huber weight,
which is what the filter records.

### 4.4 Objective and search

The primary selection is the maximum-likelihood / generalised-least-squares
candidate:

```
delta_ML = argmin_delta  NIS_total(delta)
```

This is a convex quadratic in the 6-vector `delta = [delta1 | delta2]`, so the
search does not need a mission rerun or a stochastic optimiser:

* coarse grid: each axis independently at offsets `-20, -15, ..., +20"`
  (5" step), with the other axes at the current point;
* coordinate refinement at 1.0", 0.2", 0.05", up to three sweeps per step;
* the coarse axis grid is recorded in the JSON `search.surface` (phase, axis,
  delta, NIS/dof, NIS total, dof).  The refinement is deterministic from that
  grid and only the final delta is stored, to keep the result file small.

All six seeds stayed strictly inside the ±20" band; no candidate hit the band
edge.  The selected shift norm was 0.87-1.74" (mean 1.37").

**Secondary "closest to expected" rule.**  The NIS minimum is unique, but the
set `NIS/dof = 1` is a shell, not a point.  We make the secondary rule
well-defined on the segment from the nominal (filter) bias to the ML
candidate: if the minimum is above 1, return the ML point; if the nominal and
the minimum are both below 1, the segment moves away from 1 and the nominal is
the closest point; if the segment crosses 1, return the last crossing.  In
this experiment the nominal is already 0.20 and the minimum is 0.20, so the
secondary rule returns the **nominal** filter bias for every seed.  The two
rules therefore disagree in the sense that "closest to expected" does not
move, while "minimise" moves by ~1.4".  Both scores are reported.

**Gauge-preserving diagnostic.**  A second 3-D search keeps the filter's
zero-mean gauge, `b1 = b_ref1 + d`, `b2 = b_ref2 - d`, and searches only the
observable differential.  This separates "the NIS cannot see the common mode"
from "the NIS cannot see anything".

### 4.5 Truth metrics

For each seed the JSON records:

* `truth.head1_as`, `truth.head2_as`: the drawn biases
  (`est_st_bias_drawn`, `est_st_bias2_drawn`);
* `filter.b_hat1_as`, `b_hat2_as`: the window mean of the filter's published
  bias state (`hist_st_bias_hat`; the gauge enforces `b2 = -b1`);
* `selected.b1_as`, `b2_as`: `b_ref + delta_ML`;
* per-axis and 3-vector-norm errors for both heads;
* the same errors for the differential half `(b1 - b2)/2` and the common mode
  `(b1 + b2)/2`;
* the NIS/dof at the nominal, ML, truth and secondary candidate;
* the model-based 1-sigma of the window estimate, from the Hessian
  `2 sum S_body^-1` (3-vector per-head and differential/common combinations).

The batch's `est_st_bias_err_rms` is a **per-axis RMS** (`sqrt(sum |e|^2 /
(3 n))`); the errors in this note are 3-vector norms, so a per-axis RMS of
5.6" corresponds to a norm of about 9.7".

## 5. Initial results (6 seeds)

### 5.1 Bias errors against the drawn truth

Head 1, arcsec (filter own state vs NIS-selected candidate):

| seed | filter e1 (x, y, z) | \|e1\| | selected e1 | \|e1\| |
| ---: | --- | ---: | --- | ---: |
| 700001 | +3.58 -7.99 -3.70 | 9.50 | +3.03 -8.09 -3.15 | 9.19 |
| 700002 | +2.96 +5.80 -3.74 | 7.51 | +3.46 +5.25 -3.79 | 7.34 |
| 700003 | +8.09 +1.64 +6.72 | 10.65 | +7.64 +0.94 +7.17 | 10.52 |
| 700004 | +5.22 +2.15 +0.47 | 5.66 | +4.72 +1.00 +0.57 | 4.86 |
| 700005 | +5.55 +1.32 +7.18 | 9.17 | +5.30 +1.47 +7.13 | 9.00 |
| 700006 | -1.15 -4.14 -4.29 | 6.08 | -0.60 -4.84 -5.34 | 7.24 |

Head 2, arcsec:

| seed | filter e2 (x, y, z) | \|e2\| | selected e2 | \|e2\| |
| ---: | --- | ---: | --- | ---: |
| 700001 | +3.57 -8.13 -3.98 | 9.73 | +2.47 -8.48 -3.28 | 9.42 |
| 700002 | +2.67 +5.91 -3.62 | 7.43 | +3.82 +5.76 -3.17 | 7.60 |
| 700003 | +8.05 +1.62 +6.78 | 10.65 | +7.65 +0.47 +6.78 | 10.23 |
| 700004 | +5.47 +2.11 +0.51 | 5.89 | +4.32 +1.31 +0.86 | 4.60 |
| 700005 | +5.55 +1.17 +7.02 | 9.02 | +6.30 +1.12 +6.67 | 9.24 |
| 700006 | -1.05 -4.13 -4.20 | 5.98 | -0.95 -4.28 -4.90 | 6.58 |

Summary over the six seeds (mean ± sd of the 3-vector norms, arcsec):

| quantity | filter own state | NIS-selected | change |
| --- | ---: | ---: | ---: |
| head 1 absolute error | 8.09 ± 1.83 | 8.03 ± 1.81 | -0.07 |
| head 2 absolute error | 8.12 ± 1.82 | 7.94 ± 1.93 | -0.18 |
| differential half `(b1-b2)/2` | **0.11 ± 0.05** | 0.39 ± 0.10 | **+0.28** |
| common mode `(b1+b2)/2` | 8.10 ± 1.82 | 7.98 ± 1.86 | -0.13 |

The per-seed absolute changes are within the seed-to-seed scatter (sd ≈ 1.8").
The NIS selection does not recover the absolute bias.  The differential is
already estimated to 0.11" by the filter; the 120 s window NIS moves it away
from the truth by 0.28" on average (0.16-0.47" per seed).

### 5.2 Window NIS

| seed | nominal | selected (ML) | truth | truth - nominal |
| ---: | ---: | ---: | ---: | ---: |
| 700001 | 0.209 | 0.209 | 0.217 | +0.0079 |
| 700002 | 0.187 | 0.187 | 0.192 | +0.0051 |
| 700003 | 0.198 | 0.198 | 0.208 | +0.0100 |
| 700004 | 0.198 | 0.198 | 0.200 | +0.0019 |
| 700005 | 0.200 | 0.200 | 0.209 | +0.0086 |
| 700006 | 0.208 | 0.208 | 0.212 | +0.0042 |

Mean `NIS/dof`: nominal 0.200 ± 0.007, ML 0.200 ± 0.007, truth 0.206 ± 0.008.
The truth is **disfavoured** by the window NIS in every seed, by
+0.0063 ± 0.0028 per dof (about +22 total NIS over 3447 dof).  The filter's own
bias state is the NIS-consistent one.

The numbers use the corrected lone-head-2 NIS slot: a frame where only head 2
is valid stores its innovation in the head-1 slot, and the earlier diagnostic
used the zero head-2 slot.  The fix (`_nis_parts` in
`diagnostics/bias_nis_search.py`) raises the NIS estimate by ~0.003/dof; it is
covered by `test_lone_head2_uses_the_stored_head1_slot`.

The model-based 1-sigma of the window bias estimate is 1.86" per absolute
axis, 0.62" for the differential half and 1.75" for the common mode.  The
truth common error (8.10") is 4.6σ_common: relative to the filter's recorded
attitude history, the truth is statistically excluded.  This is not evidence
that the truth is wrong; it is evidence that the filter's attitude absorbed
the common mode and the innovations are consistent with that trajectory.

### 5.3 Why: `S` is inflated at this design point

The window runs at `NIS/dof ≈ 0.20`, not 1.  The whole-track diagnostics agree:
`est_nis_track_mean` is 0.75 per sample (about 0.13 per dof if every frame
were joint), with `est_nis_diff_per_dof = 0.203` (R mode) and
`est_nis_common_per_dof = 0.097` (P mode).  The filter's `S = P_zz + R` is
several times larger in variance than the observed innovation spread
(`NIS/dof ≈ 0.2`).  Two consequences:

* the NIS surface is locally well determined (the model 1-sigma is 1.86" per
  axis and a ±20" shift raises `NIS/dof` from 0.209 to about 0.29), but the
  minimum sits only ~1.4" from the filter's state and the truth is *above*
  the minimum; the parameter estimate is driven by the innovations' residual
  mean, not by the common-mode truth;
* the expected value `NIS/dof = 1` is outside the whole ±20" band (the band
  maximum is about 0.30), so the "closest to expected" rule cannot move (it
  returns the nominal for all seeds).

A scalar rescaling of `S` would make `NIS/dof` land at 1 but would not change
the ML candidate, because the GLS minimiser is invariant to a global scale.
The limiting factor is the *information content of the innovations relative
to the filter's own attitude history*, not the calibration of `S`.

### 5.4 Why: the absolute bias is the common mode

The filter's gauge step (`sad_qraukf.cpp`, "declared gauge") moves the mean of
the two per-head bias blocks into the attitude after every update, so the
published state satisfies `b2 = -b1`.  Its absolute error against the truth is
therefore

```
b1_hat - b1_true = -common_true + (diff_hat - diff_true)/2
```

The table shows this exactly: the absolute error norm (8.09"/8.12") equals the
common-mode truth norm (8.10"), while the differential error is 0.11".  The
common mode cannot be observed by any star-tracker-only filter: it is a
constant rotation of the whole attitude trajectory and leaves every innovation
unchanged (ST_BIAS_STATE_FIX_PLAN §2).  A window NIS built from those same
innovations inherits the gauge.

The differential-only search confirms that the observable part is visible but
not improved by this window: it scores 0.40" on the differential, versus 0.11"
for the filter's full-mission state.  The filter has already used the whole
mission; a 120 s window adds noise, not information.

### 5.5 Single-head control: no observable component at all

The two-head case splits the 6 bias components into **3 observable
(differential) + 3 gauge (common)**.  With one head the split is **0 + 3**:
the entire bias vector is the gauge, and there is no differential to fall
back on.  The algebra is immediate from

```
z_body = eta + b_used - b_true
```

A simultaneous gauge shift

```
q_pred -> q_pred (x) exp(c),    b_used -> b_used + c
```

changes `eta -> eta - c` and leaves every innovation unchanged for any 3-vector
`c`.  In the two-head case the *same* `c` is applied to both heads, so it
cancels in `z1 - z2` and only the common mode is lost.  With one head there is
no second measurement to cancel against: every component of `b` is
unobservable.  The filter's bias state is therefore a gauge choice (the prior
split), not an estimate of the physical bias; the attitude absorbs the truth.
The NIS search can move that state along the residual mean, but the residual
mean is the filter's attitude error, not the bias.

Matched control at the same 0.2 s track step as the two-head run
(`--heads 1 --track-dt 0.2`, seeds 700001-700006).  The filter is the 9-state
single-bias QRAUKF, so the "bias state" is one 3-vector and there is no head-2
or differential column.  The control keeps the two-head bank vector (member 0)
and changes only the head count, so the comparison isolates the measurement
geometry; the 9-state production bank has a different tuning, but the gauge
argument is tuning-independent and the documented 9-state estimate also stays
near zero (`ST_BIAS_STATE_FIX_PLAN.md` §7).

| seed | truth norm | filter \|e1\| | selected \|e1\| | selected shift | NIS/dof nominal | NIS/dof truth |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 700001 | 12.03 | 12.00 | 12.02 | 1.33 | 0.144 | 0.165 |
| 700002 | 9.89 | 10.87 | 11.35 | 1.42 | 0.136 | 0.155 |
| 700003 | 11.25 | 10.78 | 10.47 | 1.11 | 0.159 | 0.175 |
| 700004 | 9.04 | 9.49 | 10.54 | 1.51 | 0.151 | 0.167 |
| 700005 | 10.82 | 11.35 | 11.31 | 1.02 | 0.157 | 0.176 |
| 700006 | 9.51 | 9.94 | 10.69 | 0.85 | 0.163 | 0.179 |
| **mean** | **10.42** | **10.74** | **11.06** | **1.21** | **0.152** | **0.170** |

The filter's bias state stays within ~1.6" of zero, so its absolute error is
essentially the truth norm (10.42"): the prior/gauge split, not an estimate.
The NIS-selected shift is only 1.21" on average and does not bridge the ~10"
error; it makes the error slightly worse (10.74" -> 11.06") and the truth is
again disfavoured (`NIS/dof` 0.152 nominal vs 0.170 truth, +0.018/dof).

At the 9-state production cadence (1.0 s, `--heads 1` without `--track-dt`)
the same conclusion is stronger: the filter error is 10.30 ± 1.26", the
NIS-selected error 14.51 ± 5.07", and the selected shift 7.80 ± 1.83".  With
fewer updates the attitude error is larger and the NIS fit attributes ~8" of
it to the bias, moving away from the truth.  One seed (700002) shifts its
window by 22 s to satisfy the 90 % coverage rule at the 1.0 s cadence.  This is
the clearest single-head demonstration: the NIS is fitting the gauge, not the
sensor bias.

**Consequence.**  A single head cannot estimate *any* component of its bias
from star-tracker data alone.  The two-head differential is not a property of
"having a bias state"; it is a property of having a second independent
measurement of the same attitude.  Adding heads is therefore necessary for
the differential trick, but even infinitely many heads leave the common mode
unobservable without an independent attitude reference.

### 5.6 Feasibility control: feed the drawn truth

The decisive test of the proposed feature is not a candidate evaluation but a
**truth-seeded run**: put the filter at the true attitude and the true
per-head biases at the window start, run the mission again with the same
seed, and ask what the NIS does.  The diagnostic fields are
`qraukf_seed_truth_t_s` and `qraukf_disable_gauge`.

Two variants are run:

* **gauge on** (production): the declared gauge immediately moves the common
  mode of the seeded biases into the attitude.  The bias state returns to the
  same differential split the nominal filter has.
* **gauge off**: the gauge projection is skipped, so the true biases stay in
  the bias blocks.  This is the "perfect guess" state; the attitude is also
  seeded to the truth.

| seed | gauge on NIS/dof at filter | at truth | bias err | qhat err | gauge off NIS/dof at filter | at truth | bias err | qhat err |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 700001 | 0.209 | 0.217 | 9.61 | 21.2 | 0.207 | 0.207 | 0.06 | 19.0 |
| 700002 | 0.187 | 0.192 | 7.47 | 20.2 | 0.188 | 0.188 | 0.03 | 18.6 |
| 700003 | 0.198 | 0.208 | 10.65 | 22.0 | 0.189 | 0.189 | 0.04 | 19.0 |
| 700004 | 0.198 | 0.200 | 5.79 | 19.3 | 0.196 | 0.196 | 0.03 | 18.9 |
| 700005 | 0.200 | 0.209 | 9.10 | 20.8 | 0.197 | 0.197 | 0.03 | 19.1 |
| 700006 | 0.207 | 0.212 | 6.03 | 20.7 | 0.207 | 0.207 | 0.05 | 19.6 |
| **mean** | **0.200** | **0.206** | **8.11** | **20.7** | **0.198** | **0.198** | **0.04** | **19.0** |

Bias error is the window bias-state error norm [arcsec]; qhat error is the
primary filter's attitude error against the true attitude over the window
[arcsec mean].  The NIS is evaluated over the same window from the seeded
filter's own innovations.

**Gauge on.**  The seed does not survive: the window bias error is 8.11"
(the common mode), exactly the nominal error, and the NIS is 0.200 -- the same
as the nominal run to 1e-4.  The gauge has moved the truth's common mode into
the attitude; the bias state is the same differential split as before.

**Gauge off.**  The truth is preserved: the window bias error is **0.04"**,
and the attitude error falls from 20.7" to 19.0" (the common-mode offset is
removed; the residual 19" is the filter's own noise floor, not bias).  Yet the
window NIS is **0.198**, not 1.  It is 0.002/dof *lower* than the nominal
0.200, and the NIS at the true candidate is also 0.198.  A perfect bias and
attitude guess does not produce a consistent NIS.

This is the feasibility answer: the NIS is not calibrated at this design
point.  `S` is several times too large in variance, so the true state scores
0.2/dof, the same as the wrong state.  The absolute truth candidate is even
slightly disfavoured (0.206 vs 0.200) because the innovations are consistent
with the gauge-equivalent nominal trajectory.  The NIS cannot be used as an
absolute bias objective until `S`/P are calibrated to make the true state
score 1; and even then the common mode remains a gauge with no star-tracker
signature.  A calibrated NIS could at best sharpen the differential estimate,
which the full-mission filter already gets to 0.11".

The exact NIS-versus-error law and the single-head sweeps are in
[`BIAS_NIS_LAW.md`](BIAS_NIS_LAW.md): for one head the quadratic is centred on
the window estimate (`e_ml` = 11-15"), not on the truth, and the NIS=1 shell
is 17-38σ away.

## 6. Interpretation

1. **The NIS sweep does not select a bias closer to the truth than the
   filter's own state.**  The NIS minimum is ~1.4" from the filter state, while
   the absolute error is ~8".  The selected and filter errors are
   indistinguishable at the seed scatter.
2. **The failure is structural, not numerical.**  The absolute error is the
   common mode, which is a gauge of the two-head star-tracker problem.  No
   candidate in the innovation space can recover it without an independent
   attitude reference.  The filter's own state is already the NIS-consistent
   estimate.
3. **The observable differential is recovered by the filter, not by the
   window NIS.**  The filter's differential error is 0.11"; the window search
   is 0.38".  The window is too short and `S` is too conservative.  With one
   head even the differential disappears: the whole 3-vector is the gauge
   (section 5.5), and the matched-cadence NIS selection is 11.06" vs the
   filter's 10.74" against a 10.42" truth norm.
4. **The "closest to expected NIS" rule is not usable at this design point.**
   The window and the whole track run at NIS/dof ≈ 0.2, so the expected value
   is not reachable inside a ±20" band; the rule returns the nominal.  The
   truth-seeded control makes this exact: with the true bias and attitude,
   `NIS/dof` is 0.198, not 1, and the nominal state is 0.200.  This is a real
   diagnostic finding for the R/P calibration, not a search bug.
5. **What would change the answer:** an independent attitude reference at the
   10" level (to pin the common mode), or a full-mission batch/smoother that
   at least improves the differential estimate and the calibration of `S`.
   A smoother still cannot recover the common mode: it is a gauge of the
   star-tracker-only problem, not a window-length or estimator-quality issue.

## 7. Caveats

* One window (120 s, mid-pass of orbit 1) per seed; six seeds.  The nominal
  run is one mission per seed; the truth-seeded control adds two more
  (gauge on/off).  No Monte-Carlo.
* The truth-seeded control seeds the primary filter at the window start.
  With the gauge off the bias state is the truth through the window (0.04"
  error), but the common mode is unobservable and the state can drift later
  (2.6" mean final error); the window NIS is the quantity reported.
* The bias is constant per run (the sensor model draws it once), so the truth
  metric is well-defined but the experiment says nothing about bias drift.
* The analytic shift holds `S` fixed.  The candidate changes the sigma-point
  spread and therefore `S` at second order in `delta`; the unit test bounds
  the first-order error at ±20".
* The recorder exposes the primary bank member's innovations.  In this window
  member 0 is the published member (rate 0.063 deg/s ≪ `w_lo = 5 deg/s`); a
  window during a fast slew would need the published member's stream instead.
* The single-head frames include lone head-2 frames.  The recorder stores
  their innovation in the head-1 slot, as the kernel does; the `head mask`
  field disambiguates them and the diagnostic applies the head-2 shift.
* `est_st_bias_hat` is the window mean of the published state; the batch's
  `est_st_bias_err_rms` is a whole-track per-axis RMS, not the same quantity.
* The truth comparison uses the per-run drawn bias (`catalogue_star_.bias_body`),
  which is the body-frame vector the filter's state is defined against; the
  sign convention was verified against the kernel.

## 8. Reproduction

The C++ extension must be built from this branch (the diagnostic fields are
new).  From `Python/`:

```bash
# build (only needed if the C++ changed)
cd SAD_Project/build && cmake .. -DCMAKE_BUILD_TYPE=Release -DSAD_WITH_HEYOKA=OFF && make -j8
cd ..

# six seeds, ~60 s with the truth-seeded control
../Python/env/bin/python -m SAD_Project.diagnostics.bias_nis_search \
    --runs 6 --seed 700001 --seed-truth \
    --out SAD_Project/results_diagnostics/bias_nis_search_initial.json

# single-head control at the matched 0.2 s cadence (section 5.5)
../Python/env/bin/python -m SAD_Project.diagnostics.bias_nis_search \
    --runs 6 --seed 700001 --heads 1 --track-dt 0.2 \
    --out SAD_Project/results_diagnostics/bias_nis_search_single_head_dt02.json

# single-head at the 9-state production cadence (1.0 s)
../Python/env/bin/python -m SAD_Project.diagnostics.bias_nis_search \
    --runs 6 --seed 700001 --heads 1 \
    --out SAD_Project/results_diagnostics/bias_nis_search_single_head.json

# the JSON is resumable: re-running the same command skips finished seeds.
# use --force to start over.

# synthetic tests (no missions, < 1 s)
../Python/env/bin/python -m pytest SAD_Project/tests/test_bias_nis_search.py -q
```

Useful options: `--bank`, `--tracker-model {2,3}`, `--heads {1,2}`,
`--bias-max-as`, `--window-len`, `--window-center-frac`, `--window-step`,
`--max-rate`, `--band-as`, `--grid-as`, `--refine-as`, `--out`, `--force`,
`--seed-truth`, `--save-frames`.

## 9. Files and diagnostic changes

* `diagnostics/bias_nis_search.py` - mission runner, window selector, analytic
  NIS, coordinate search, truth scoring, resumable JSON.
* `tests/test_bias_nis_search.py` - five synthetic tests: body-frame shift vs
  the C++ kernel (single and joint), NIS vs the kernel, 3/6-dof normalisation,
  exact recovery of the bias without an attitude error, and the gauge
  (differential recovered, common offset by `eta`).
* `results_diagnostics/bias_nis_search_initial.json` - the six-seed two-head
  result, including the search surface and the truth-seeded control
  (`truth_seeded.gauge_on` / `gauge_off`).
* `results_diagnostics/bias_nis_search_single_head_dt02.json` - the matched
  0.2 s single-head control (0 observable components).
* `results_diagnostics/bias_nis_search_single_head.json` - the single-head
  control at the 9-state production 1.0 s cadence.
* `diagnostics/bias_nis_law.py` and `docs/BIAS_NIS_LAW.md` - the exact
  NIS-versus-bias-error law and the single-head sweeps at 1.0 s / 0.2 s.
* `results_diagnostics/bias_nis_law_1h_dt1.json`,
  `results_diagnostics/bias_nis_law_1h_dt02.json` - the law coefficients,
  per-seed fits and sweep data (the `.npz`/PNGs are generated artifacts).
* C++ diagnostic only (no recursion change with the defaults):
  * `QraUkfState::last_S_full`, `last_nz`, `last_heads`,
    `last_st_bias_prior`, `last_q_pred`;
  * `hist_filt_S_full` (36 per sample), `hist_filt_nz`, `hist_filt_heads`,
    `hist_filt_st_bias` (6 per sample), `hist_filt_qpred` (4 per sample) in
    `sad_single_run` / `sad_mission_batch` / pybind;
  * the batch now copies `hist_st_bias_hat` (it was declared but never
    appended; the field was empty in the batch output before);
  * the truth-seeded control adds `BatchParams::qraukf_seed_truth_t_s`
    (inject q and the drawn biases at a mission time),
    `BatchParams::qraukf_disable_gauge` / `QraUkfParams::disable_gauge`
    (skip the per-head gauge projection), and `SingleRun::truth_seeded_`;
  * the 9-state and 12-state QRAUKF parity tests
    (`tests/test_qraukf.py`, `tests/test_qraukf_two_heads.py`) still pass;
    the extra fields are written after the update and never read by it, and
    the gauge/seed flags default off.