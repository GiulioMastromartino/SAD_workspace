# NIS versus bias error: the quadratic law (single head)

Status: **experiment, completed**.  Companion to
[`BIAS_NIS_SEARCH.md`](BIAS_NIS_SEARCH.md) §5.5 (single-head gauge) and §5.6
(truth-seeded control).  Branch `feat/bias-nis-search`.

The question here is narrower than the search: not "does the NIS pick the
right bias" but "what is the functional relation between the window NIS and
the error between the chosen bias and the real one, and can it be inverted?"

The answer is an exact quadratic, but the quadratic is centred on the
**filter's own window estimate**, not on the truth.  For one head that centre
is the gauge/window fit, ~11-15 arcsec away from the drawn truth, so the law
cannot be inverted for the real bias.  The plots show both the law and the
offset.

## 1. Data

Six seeds (700001-700006), one catalogue head (9-state filter), same 120 s
mid-pass window as the main experiment (2802.74-2922.74 s).  Two cadences:

| cadence | track step | window frames | dof | frame NIS/dof |
| --- | ---: | ---: | ---: | ---: |
| production 9-state | 1.0 s | 112.3 | 337 | ~0.10 |
| matched control | 0.2 s | 572.5 | 1717.5 | ~0.15 |

The candidates are absolute biases in the body frame, in arcsec.  Each seed
evaluates: 3 axis sweeps at 2" steps over ±30", a 25x25 grid in each pair of
axes, and 1000 random 3-vectors in the ±30" box around the truth.  All NIS
values are exact from the recorded per-frame `S` and `z`; no mission is re-run
for a candidate.  The total data set is ~18k candidates per cadence.

## 2. The law

For a window with `K` frames and active innovation covariance `S_k`, define

```
H     = sum_k S_k^-1                       (3x3 for one head, rad^-2)
g     = sum_k S_k^-1 (z_k + c_k)           (rad^-1)
NIS(b) = c0 + 2 g'd + d'Hd,   d = b - b_ref
```

where `c_k` is the small per-frame pre-update bias correction.  Completing
the square gives the exact law

```
NIS(b) = NIS_min + (b - b_ml)' H (b - b_ml),
d_ml   = -H^-1 g,   b_ml = b_ref + d_ml,
NIS_min = c0 - g'H^-1 g.
```

Writing the chosen error against the real bias, `e = b - b_true`, and the
window estimate's own error, `e_ml = b_ml - b_true`:

```
NIS(e) = NIS_min + (e - e_ml)' H (e - e_ml).
```

This is the law for NIS and the real-vs-chosen bias error.  It is a quadratic
in the **Mahalanobis metric H**, not in the Euclidean error.  For one head H
is isotropic to numerical precision (the three `1/sigma` values agree to
1e-9), so the law is a 3-D isotropic parabola centred on `e_ml`.

The 1-D curvature gives the per-axis 1-sigma:

```
sigma_i = 1 / sqrt(H_ii) [rad]
```

and a candidate at error `e` has

```
NIS - NIS_min = ||e - e_ml||_H^2,
NIS/dof       = NIS_min/dof + ||e - e_ml||_H^2 / dof.
```

The quadratic is not a fit: it reproduces the frame-based NIS to
`2e-14` (1.0 s) / `8e-13` (0.2 s) in the checks.  The axis sweeps are exact
parabolas; the collapse plot is the identity line.

## 3. Results

Aggregate over the six seeds:

| cadence | sigma ["] | \|e_filter\| ["] | \|e_ml\| ["] | truth ["] | NIS_min/dof | NIS@truth/dof | Δ/dof | truth-to-`b_ml` [sigma] | NIS=1 radius [sigma] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1.0 s | 8.59 | 10.30 | **14.53** | 10.42 | 0.101 | 0.110 | +0.0095 | 1.7 | 17.4 |
| 0.2 s | 1.98 | 10.74 | **11.06** | 10.42 | 0.151 | 0.170 | +0.0183 | 5.6 | 38.2 |

* `e_filter = b_filter - b_true` is the 9-state filter's bias-state error; it
  is ~the truth norm because the state sits near zero.
* `e_ml = b_ml - b_true` is the error of the **window NIS minimum**.  It is
  11-15" — as large as the truth, and at 1.0 s *larger* than the filter's own
  error.  The NIS minimum is not the filter state and is not the truth.
* The truth is 1.8σ (1.0 s) / 5.6σ (0.2 s) from the NIS minimum, but the
  NIS/dof at truth is only 0.11 / 0.17, not 1: `S` is inflated.
* The NIS=1 shell is 17σ / 38σ from the minimum.  The drawn bias is a
  ~10" draw; the consistent-NIS shell is far outside the physically reachable
  error.  This is why the "closest to expected NIS" rule cannot move.

Per-seed, 0.2 s (the cadence that resolves the law best):

| seed | truth ["] | e_filter ["] | e_ml ["] | NIS_min/dof | NIS@truth/dof | Δ/dof |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 700001 | 12.03 | 12.00 | 12.02 | 0.143 | 0.165 | +0.0217 |
| 700002 | 9.89 | 10.87 | 11.33 | 0.136 | 0.155 | +0.0194 |
| 700003 | 11.25 | 10.78 | 10.50 | 0.159 | 0.175 | +0.0160 |
| 700004 | 9.04 | 9.49 | 10.52 | 0.151 | 0.167 | +0.0167 |
| 700005 | 10.82 | 11.35 | 11.33 | 0.157 | 0.176 | +0.0196 |
| 700006 | 9.51 | 9.94 | 10.67 | 0.163 | 0.179 | +0.0166 |

The 1.0 s rows are in the JSON; their `e_ml` is 8.3-23.0" because with only
~112 frames the window fit absorbs a larger attitude error into the bias.

## 4. Interpretation

1. **The law is exact and simple:** NIS is a quadratic form in the
   Mahalanobis distance between the candidate bias and the window's NIS
   minimum.  The relevant error is `e - e_ml`, not `e = b - b_true`.
2. **The minimum is not the truth.**  For one head the minimum is the window's
   best fit to the filter's own innovations; `e_ml` is 11-15" on average,
   comparable to the truth.  The truth sits on the rising side of the
   parabola.  The NIS at truth is 0.11-0.17/dof; a perfect truth seed gives
   0.198/dof in the separate control (`BIAS_NIS_SEARCH.md` §5.6).
3. **The absolute scale is wrong.**  NIS=1 is 17σ/38σ away from the minimum;
   the truth is 1.2σ/5.4σ from the filter state and 1.7σ/5.6σ from the NIS
   minimum.  Even if the parabola were centred on the truth, the NIS value at
   the truth would not be 1.  `S` (and hence H) is several times too large in
   variance; the law's *shape* is correct but its *normalisation* is not.
4. **The 1.0 s case is worse than 0.2 s.**  Fewer frames and a larger
   per-frame attitude error make the window fit absorb ~14.5" of error into
   the bias; at 0.2 s the fit is ~11.1".  Neither is an estimate of the real
   bias — the single-head bias is a gauge, not a physical state.
5. **What would make the law invertible:** calibrate `S`/P so the truth
   scores NIS/dof ≈ 1 (the normalisation), and add an independent attitude
   reference to pin `e_ml` (the offset).  The first alone only rescales the
   parabola; it does not move its minimum.  The second is the gauge fix.
   Without both, the NIS law cannot recover the real bias from the chosen
   one.

## 5. Plots

The figures are generated by `bias_nis_law.py` and deliberately not committed
(branch policy: code/experiment only).  Regenerate with the commands below.

* `bias_nis_law_1h_dt02_fig1_axis_sweeps.png` - NIS/dof vs the signed error
  `b_i - b_i^true` for the three body axes, all six seeds.  Each parabola's
  minimum is the slice minimum (near the filter state); the truth is the
  dashed vertical line at 0.  The expected NIS/dof = 1 is far above.
* `bias_nis_law_1h_dt02_fig2_2d.png` - NIS/dof contour in the (error x, error
  y) plane for seed 700001.  The contours are centred on the filter state,
  the truth is offset by ~10".
* `bias_nis_law_1h_dt02_fig3_collapse.png` - left: NIS/dof vs the Euclidean
  `|e|` (no single curve); right: `(NIS-NIS_min)/dof` vs the Mahalanobis
  distance `(b-b_ml)'H(b-b_ml)/dof` (the identity line).
* The same three figures exist with the `_dt1` suffix for the 1.0 s
  production cadence; there the parabolas are shallower (sigma 8.59").

## 6. Reproduction

From `Python/`:

```bash
# 9-state production cadence (1.0 s)
../Python/env/bin/python -m SAD_Project.diagnostics.bias_nis_law \
    --runs 6 --seed 700001 --heads 1 --track-dt 1.0 \
    --out-prefix SAD_Project/results_diagnostics/bias_nis_law_1h_dt1

# matched 0.2 s cadence
../Python/env/bin/python -m SAD_Project.diagnostics.bias_nis_law \
    --runs 6 --seed 700001 --heads 1 --track-dt 0.2 \
    --out-prefix SAD_Project/results_diagnostics/bias_nis_law_1h_dt02
```

Each command writes `<prefix>.json` (H, g, b_ml, sigma, per-sweep fits),
`<prefix>.npz` (every candidate) and the three PNGs.  Use `--no-plots` for
data only.  The script default is `--heads 1`.

## 7. Files

* `diagnostics/bias_nis_law.py` - data generation, exact quadratic terms,
  sweep fits, plots.
* `results_diagnostics/bias_nis_law_1h_dt1.json` - 1.0 s law data (committed;
  the `.npz` and PNGs are generated artifacts).
* `results_diagnostics/bias_nis_law_1h_dt02.json` - 0.2 s law data.
* `docs/BIAS_NIS_SEARCH.md` - the search and truth-seeded results this law
  explains.
* `docs/GYRO_BIAS_CALIBRATION.md` - the deliberate nadir-section slew maneuver
  that makes the additive body-frame bias observable from the tracker/gyro
  relative rotations (the attack surface the stationary NIS window lacks).