# QRAUKF mathematics: what the equations say vs what the filter needs

Read of `sad_qraukf.cpp` against the measurements.  Three findings, one of them
actionable, two of them "do not change this, and here is why".

## 1. The R adaptation must stay biased (actionable: keep it, do not "fix" it)

Update law, on every clean sample (`w > 0.999`, not bias-gated):

    target = innov∘innov + diag(P_zz)          [current]
    R      = (1-ρ) R + ρ target,  clamp [r_min, r_max]

The textbook sample estimator of the measurement variance is
`innov² - diag(P_zz)`, because `E[innov innovᵀ] = P_zz + R`.  I implemented that
behind `QraUkfParams::adapt_unbiased` and measured it on the two-head point
(100 paired runs):

| law | quiet | mission | NIS |
|---|---|---|---|
| biased `+ diag(P_zz)` (current) | **62.0"** | **98.4"** | **4.78** |
| unbiased `- diag(P_zz)`, r_min 1e-12 | 136.2" | 156.1" | 5301 |
| unbiased, r_min 1e-8 | 90.2" | 116.2" | 23.7 |
| unbiased, r_min 1e-7 | 64.7" | 101.1" | 6.1 |

Why the unbiased law fails here, in order of importance:

1. **Deadlock with the gate.**  On the first samples `P_zz` exceeds the
   innovation, the estimate goes negative, the clamp pins R to `r_min`, the
   5-sigma gate then rejects every frame -- and only *accepted* samples teach R,
   so R can never climb back.  Raising `r_min` removes the collapse but not the
   loss.
2. **The star-tracker error is correlated, not white.**  Measured
   autocorrelation 0.12 at 1 s and ~0.06-0.08 out to 20 s, and a 20-frame moving
   average of 44" against 124"/frame.  A sample-covariance law estimates the
   *white* part; the conservative `+P_zz` bias is standing in for the
   correlated part.  The principled fix is a state augmentation (a
   first-order Gauss-Markov measurement-error term, 3 more states), not a sign
   change.

## 2. The update rebuilds its sigma points (speed, with an accuracy question)

`predict` builds the 13 sigma points from `P`, propagates them, forms the mean
and `P⁻`; `update` then *rebuilds* sigma points from the re-approximated
Gaussian `(q⁻, P⁻)`.  The textbook UKF re-uses the propagated points, which
costs nothing extra and keeps the non-Gaussian information.  Here the rebuild is
a clean "re-Gaussianise" choice -- defensible, but it costs a 6x6 Cholesky plus
13 sigma-point constructions per step.  Re-using the propagated points is the
single cheapest remaining speed lever inside the filter (~10-15 %), and it is an
accuracy question (small attitude errors make it likely neutral) rather than a
pure optimisation.  Not taken in this branch: it changes the recursion, so it
needs its own A/B.

## 3. Micro: two 3x3 inverses per update

`S.inverse()` is used for the NIS, and `Seff.inverse()` again for the gain, even
though `Seff == S` whenever no Huber weight is applied (the common case).  One
inverse can be skipped; it is a few percent at most -- below the noise of the
measurements above, so not pursued.

## What the maths says about the steady-state floor

With white measurement error the floor is `(Q R)^{1/4}` = 27" for the delivered
124-135" frames; a 20-frame average reaches 44".  The filter sits at 62", i.e.
1.4x its own achievable floor, and the gap is exactly the correlated part of the
frame error that the Gaussian filter cannot model.  That is the honest ceiling of
this architecture without a correlated-noise state, and it is why a second head
(which halves the *white* part and re-rolls the correlated part) buys more than
any further tuning of the same sensor.
