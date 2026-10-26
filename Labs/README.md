# `Labs/` — course laboratory sessions

Each lab is a self-contained Python script that solves the assignment of the
lab sheet and **validates its own results against an independent reference**
(the "real" solution), reporting the deviation against an estimated tolerance.

```
Labs/
  lab5.py                 torque-free rigid body: 312 kinematics + pointing error
  lab6.py                 attitude error of a spinner tracking an orbital frame
  lab7.py                 gravity gradient: attitude error + stability region
  README.md               this file
  results/                csv traces and figures produced by lab5/6/7.py
```

Run everything with the project environment (it carries heyoka 7.12, numpy,
scipy and matplotlib):

```bash
Python/env/bin/python Labs/lab5.py              # full report + figures
Python/env/bin/python Labs/lab5.py --quick      # no figures
Python/env/bin/python Labs/lab5.py --poll-factor 40 --t-final 20

Python/env/bin/python Labs/lab6.py              # full report + figures
Python/env/bin/python Labs/lab6.py --quick      # no figures
Python/env/bin/python Labs/lab6.py --orbits 5 --altitude 800e3

Python/env/bin/python Labs/lab7.py              # full report + figures
Python/env/bin/python Labs/lab7.py --quick      # no figures
Python/env/bin/python Labs/lab7.py --orbits 20 --grid 81
```

---

## Lab 5 — torque-free rigid body, 312 Euler-angle kinematics, pointing error

### 1. Problem (lab sheet)

| | |
|---|---|
| principal moments | `I_x = 0.0700`, `I_y = 0.0550`, `I_z = 0.0250` kg m² |
| initial body rates | `w_x(0) = ±C`, `w_y(0) = w_z(0) = 0.1` rad/s, `C ∈ [0.2, 2π]` rad/s |
| dynamics | Euler equations, torque free (body frame) |
| kinematics | 312 Euler angles (first rotation `phi` about axis 3, second `theta` about axis 1, third `psi` about axis 2) |
| initial attitude | choose the 312 angles so that, **in the inertial frame**, `h(0) ∥ [1,0,0]ᵀ` |
| task 1 | simulate the kinematics **accounting for the singularities** |
| task 2 | compute the **pointing error** w.r.t. the nominal direction `[1,0,0]ᵀ` (inertial) |

The kinematic equations of the sheet,

```
phi'   = (w_z cos psi - w_x sin psi) / cos theta
theta' = w_x cos psi + w_z sin psi
psi'   = w_y - (w_z cos psi - w_x sin psi) tan theta
```

are those of the **312** (Tait–Bryan) sequence, hence they are singular for
`theta = ±90°`: there `cos theta → 0`, the pair `(phi, psi)` becomes degenerate
and `phi'`, `psi'` blow up. This is the core difficulty of the lab: for
`C = 2π` the body whirls once per second and the gimbal lock is crossed
**six times in ten seconds**.

### 2. Conventions used (and how they were fixed)

The sheet gives the rates but not the direction cosine matrix, so the DCM was
*identified numerically* and is checked at every run:

```
A_{B/N}(phi, theta, psi) = R2(-psi) · R1(-theta) · R3(-phi)
```

with `Ri(a)` the rotation of `a` about axis `i`.  `check_convention()` in the
script verifies, on 20 random states, that this DCM satisfies

```
dA/dt = -[w x] A
```

(max. residual `2.0e-10`), i.e. it is consistent with the kinematic equations
of the sheet.  The 312 angles are recovered from a DCM with

```
theta = asin(A12),   phi = atan2(-A10, A11),   psi = atan2(-A02, A22)
```

(the *principal* branch; the continuous branch is restored by continuity of
`theta' = w_x cos psi + w_z sin psi`).

**Initial attitude.**  The constraint `h(0) = |h| e_x` (inertial) is
`A(0) h_B = |h| e_x`, i.e. the inertial `x` axis seen from the body must be
parallel to `h_B`.  With the canonical choice `theta_0 = 0` this has the
closed form

```
phi_0 = -asin(H_y),   psi_0 = atan2(H_z, H_x),   H = h_B / |h_B|
```

which the script checks to `5.6e-17` (`|h(0) - |h| e_x|`).

### 3. Method

* **Symbolic model with heyoka.**  Two heyoka systems are written with
  `heyoka.expression` objects and `heyoka.par` for the inertia:
  * the **312 Euler-angle system** (6 states) — the equations of the sheet;
  * the **quaternion system** (7 states) — `q' = ½ Omega(w) q`, the
    singularity-free carrier used to cross the gimbal lock.
* **Integration from t = 0 with polling.**  The state is polled every
  `dt_poll = T_fast / n`, with `T_fast = 2π/w_max` the fastest characteristic
  period of the motion (the body whirl) and `n = 20` the poll factor: the
  state is therefore polled 20 times per period of the fastest frequency
  change of the derivative (28.6 polls per nutation period for `C = 2π`).
  The grid is *additionally* refined to `dt_poll ≤ eps/(2 w_max)`
  (`eps = 0.05` rad) so that the gimbal-lock windows — `2·eps` wide in
  `theta`, and `|theta'| ≤ w_max` — are always resolved by the polls; this
  refinement is what makes the window detection and the re-initialisation
  reliable for any poll factor.  The polls are the *deliverable* of the
  integration (they are what the CSV traces contain).
* **Singularity accounting.**  The 312 system is integrated **window by
  window** on the regular set `|cos theta| > eps` (`eps = 0.05`); inside a
  singular window the equations are not integrable, so the attitude is carried
  by the quaternion run and the 312 angles are re-initialised at the exit of
  the window from it (the gimbal lock shows up as the expected jump of the
  `(phi, psi)` pair, ≈ ±π).
* **Validation against the real reference.**  Every heyoka result is confronted
  with an *independent* SciPy **DOP853** integration of the same physics
  written in a different formulation (direction cosine matrix, 12 states,
  explicit RK8, `rtol = 1e-13`).  The estimated tolerance is `1e-6`; the
  script prints the actual deviations and exits with a non-zero status if the
  tolerance is not met.

### 4. Results (`C = 2π`, `w_x(0) > 0`, 10 s, `n = 20`)

| quantity | value |
|---|---|
| `\|h\|` | 0.439864464 kg m²/s |
| initial kinetic energy | 1.382144616 J |
| initial 312 angles | `phi_0 = -0.012504`, `theta_0 = 0`, `psi_0 = +0.005684` rad |
| `\|h(0) - \|h\| e_x\|` | 5.6e-17 |
| pointing error (body x-axis vs nominal) | mean 0.802°, min 0.429°, max 1.101° |
| pointing error of the momentum axis | 1.9e-6 deg (h stays on the nominal axis) |
| nutation frequency (measured / theory) | 4.40202 / 4.40231 rad/s (0.006 % error) |
| pointing-error dominant frequency | 8.793 rad/s ≈ 2·nu = 8.805 rad/s |
| gimbal locks crossed in 10 s | 20 (21 regular windows integrated) |

**Validation** (heyoka vs the independent SciPy/DOP853 reference):

| deviation | max | rms |
|---|---:|---:|
| `\|w_heyoka - w_ref\|` | 2.8e-14 | 9.3e-15 |
| `\|A_heyoka - A_ref\|` | 3.9e-13 | 9.9e-14 |
| pointing error difference | 4.5e-14 | 1.6e-14 |
| 312 windows `\|A_312 - A_ref\|` | 4.1e-13 | 1.1e-13 |
| `\|h\|` drift / energy drift | 1.8e-15 / 1.2e-14 | — |
| `\|q\|` norm drift | 1.4e-15 | — |

All of them are **6 to 7 orders of magnitude below the 1e-6 tolerance** ⇒ the
estimated tolerance is *satisfied* with a large margin, and the accuracy is
limited by the integrator tolerance, not by the polling.

### 5. Parametric sweep over `C ∈ [0.2, 2π]`

| `C` [rad/s] | `\|h\|` | pointing error mean / max [deg] | nu meas / theory [rad/s] | gimbal locks | max deviation vs reference |
|---:|---:|---:|---:|---:|---:|
| 0.2 | 0.015248 | 23.75 / 33.68 | n/a / 0.140 | 0 | 2.5e-13 |
| 0.5 | 0.035518 | 9.73 / 13.77 | 0.3494 / 0.3503 | 0 | 1.5e-13 |
| 1.0 | 0.070260 | 5.04 / 6.91 | 0.7003 / 0.7007 | 3 | 1.1e-13 |
| 2.0 | 0.140130 | 2.52 / 3.46 | 1.4020 / 1.4013 | 6 | 1.2e-13 |
| 4.0 | 0.280065 | 1.26 / 1.73 | 2.8025 / 2.8026 | 10 | 1.1e-13 |
| 2π | 0.439864 | 0.80 / 1.10 | 4.4042 / 4.4023 | 16 (8 s) | 2.1e-13 |

The pointing error scales like `1/C`: the larger the spin about the maximum
inertia axis, the smaller the cone traced by the body `x` axis around the
momentum axis, and the faster the nutation
`nu = w_x sqrt((I_x - I_y)(I_x - I_z) / (I_y I_z))`.

The branch `w_x(0) < 0` is also simulated: the constraint `h(0) = |h| e_x`
then forces the body `x` axis to be *anti-parallel* to the nominal direction
(pointing error ≈ 180°), the momentum axis still lying on the nominal
direction.

### 6. Outputs

```
Labs/results/lab5_case_C2pi.csv   polled state of the main case + the reference
Labs/results/lab5_sweep.csv       sweep table (pointing error, nu, locks, error)
Labs/results/lab5_C0p200.png      rates, pointing error, theta with the locked
Labs/results/lab5_C6p283.png      windows shaded, and the validation residual
Labs/results/lab5_sweep.png       pointing error and nutation frequency vs C
```

---

## Lab 6 — attitude error of a spinner tracking an orbital reference frame

### 1. Problem (lab sheet)

| | |
|---|---|
| principal moments | `I_x ∈ {0.040, 0.060}`, `I_y ∈ {0.060, 0.080}`, `I_z ∈ {0.080, 0.040}` kg m² |
| initial body rates | `w_x(0) ∈ {0, 1e-6}`, `w_y(0) ∈ {0, 1e-6}` rad/s, `w_z(0) = n` rad/s |
| orbit | `n² = GM_t/R³`, `R = R_E + H` (default `H = 500 km`) |
| dynamics | Euler equations, torque free (body frame) |
| kinematics | `dA_{B\|N}/dt = -[w] A(t)` |
| reference | `A_{L\|N}(t) = [[cos nt, sin nt, 0], [-sin nt, cos nt, 0], [0, 0, 1]]`, `w_{L\|N} = [0,0,n]ᵀ` |
| initial attitude | `A_{B\|N}(0) = A_{L\|N}(0)` |
| task | compute, at each time step, the attitude error `A_{B\|L} = A_{B\|N} A_{L\|N}ᵀ` and the angular-velocity error `w_{B\|L} = w_B - A_{B\|L} w_L` |

The sheet gives *sets* of admissible values: the script simulates all the
2×2×2 = 8 corners of the inertia box and all the 4 transverse initial
conditions (the perturbation `1e-6` rad/s and the unperturbed case).

### 2. Conventions used (and how they were fixed)

* the reference attitude is checked to satisfy `dA_{L\|N}/dt = -[w_L] A_{L\|N}`
  (max residual `5.1e-11`);
* the DCM rebuilt from the quaternion is checked to satisfy
  `dA/dt = -[w×] A` (max residual `3.4e-10`);
* the *computed* error is checked to satisfy `dA_{B\|L}/dt = -[w_{B\|L}] A_{B\|L}`
  on the polled samples (max residual `7.4e-10`).

The error angle is the norm of the rotation vector of `A_{B\|L}` and **not**
`acos((tr-1)/2)`: the latter loses all of its digits for the small angles of
this lab (the unperturbed case gives `2.4e-15` rad instead of `0`).

### 3. Method

* **Symbolic model with heyoka** (7 states): the torque-free Euler equations
  coupled with the attitude quaternion, the inertia entering through
  `heyoka.par`; the state is polled every `dt_poll = T_orb/n_poll`
  (`n_poll = 100` polls per orbit, 301 samples over 3 orbits).
* **Validation against the real reference**: an independent SciPy **DOP853**
  integration of the same physics in a different formulation (direction cosine
  matrix, 12 states, `rtol = 1e-13`).  The estimated tolerance is `1e-6`; the
  script prints the actual deviations and exits non-zero if it is not met.
* **Linear model of the error** (4 states, SciPy): the first-order expansion
  of the error dynamics, `δ̇₁ = -w_x + n δ₂`, `δ̇₂ = -w_y - n δ₁`,
  `ẇ_x = a n w_y`, `ẇ_y = b n w_x` with `a = (I_y-I_z)/I_x`,
  `b = (I_z-I_x)/I_y`; its eigenvalues are `±i n` (orbital mode) and
  `± n √(ab)` (transverse mode).
* **Modal analysis**: the computed error is projected (least squares) on the
  basis `{1, t, t², cos nt, sin nt}` + `{cos Ωt, sin Ωt}`, so the amplitude of
  each predicted mode is measured on the nonlinear run.

### 4. Results (`H = 500 km`, `n = 1.108508e-03` rad/s, `T_orb = 5668.1` s, 3 orbits)

Main case `I = (0.040, 0.060, 0.080)` kg m², `w_x(0) = w_y(0) = 1e-6` rad/s:

| quantity | value |
|---|---|
| attitude error angle | mean 0.063°, min 0.000°, max 0.105° (bounded) |
| modal content | orbital mode `n` → `8.1e-4` rad, transverse mode `Ω = n/3 = 6.400e-4` rad/s → `8.7e-4` rad |
| FFT peak of the error angle | `1.84e-3` rad/s = the `n + Ω` combination (within one bin) |
| angular-velocity error | `\|w_{B\|L}\| ≤ 1.6e-6` rad/s |
| unperturbed case (`w_x = w_y = 0`) | attitude error `2.4e-15` rad (identically zero) |
| transverse rates | oscillate with the constant amplitude `√2·1e-6` rad/s |

**Validation** (heyoka vs the independent SciPy/DOP853 reference):

| deviation | max | rms |
|---|---:|---:|
| `\|w_heyoka - w_ref\|` | 2.0e-18 | 5.6e-19 |
| `\|A_heyoka - A_ref\|` | 3.0e-13 | 8.4e-14 |
| attitude error difference | 1.5e-14 | 2.3e-15 |
| `\|h\|` drift / energy drift | 1.5e-19 / 1.4e-22 | — |
| `\|q\|` norm drift | 8.9e-16 | — |

All of them are **6 to 7 orders of magnitude below the 1e-6 tolerance** ⇒ the
estimated tolerance is *satisfied* with a large margin.

### 5. The 8 corners of the inertia box (main perturbation)

| `I_x` | `I_y` | `I_z` | mode | `Ω` / rate [rad/s] | max err [deg] | end err [deg] |
|---:|---:|---:|---|---:|---:|---:|
| 0.040 | 0.060 | 0.080 | oscillatory | 6.400e-04 | 0.105 | 0.088 |
| 0.040 | 0.060 | 0.040 | secular | — | 0.583 | 0.487 |
| 0.040 | 0.080 | 0.080 | secular | — | 0.512 | 0.487 |
| 0.040 | 0.080 | 0.040 | secular | — | 1.050 | 0.974 |
| 0.060 | 0.060 | 0.080 | oscillatory | 3.695e-04 | 0.110 | 0.001 |
| 0.060 | 0.060 | 0.040 | oscillatory | 3.695e-04 | 0.219 | 0.001 |
| 0.060 | 0.080 | 0.080 | secular | — | 0.318 | 0.244 |
| 0.060 | 0.080 | 0.040 | oscillatory | 4.525e-04 | 0.267 | 0.161 |

Worst deviation over the whole sweep: `3.3e-13` (tolerance `1e-6`).

**Reading of the table.**  For every corner of the box the `z` axis carries
either the largest or the smallest moment of inertia, so `a b ≤ 0` and the
transverse motion is *not* exponentially unstable.  When `a b < 0` the
transverse rates oscillate with the constant amplitude of the perturbation and
the attitude error stays **bounded** (≤ 0.27°): the spacecraft keeps tracking
the reference frame.  In the degenerate corners (`I_x = I_z` or `I_y = I_z`)
one transverse rate grows linearly and the attitude error **drifts away**
(1.05° after three orbits and still growing) — the practical warning of the
lab: with a 1e-6 rad/s perturbation the inertia configuration decides whether
the pointing error is harmless or not.

### 6. Outputs

```
Labs/results/lab6_case_main.csv     polled state, attitude and velocity error
Labs/results/lab6_perturbation.csv  the 4 transverse initial conditions
Labs/results/lab6_inertia.csv       the 8 corners of the inertia box
Labs/results/lab6_main.png          rates, attitude error, w_B/L, validation
Labs/results/lab6_perturbation.png  error vs the initial perturbation
Labs/results/lab6_inertia.png       error for the 8 corners and max-error bars
```

---

## Lab 7 — gravity-gradient perturbation: attitude error and stability region

### 1. Problem (lab sheet)

| | |
|---|---|
| dynamics | Euler equations **+ gravity gradient**, `w_x' = (I_y-I_z)/I_x w_y w_z - (3GM_t/R^3)(I_y-I_z)/I_x c_2 c_3` (and cyclic) |
| | with `[c1 c2 c3]ᵀ = A_{B\|L} [1 0 0]ᵀ` — the sheet asks for the **vectorial form** |
| principal moments | `I_x ∈ {0.040, 0.060}`, `I_y ∈ {0.060, 0.080}`, `I_z ∈ {0.080, 0.040}` kg m² |
| normalized differences | `K_x = (I_z-I_y)/I_x`, `K_y = (I_z-I_x)/I_y`, `K_z = (I_y-I_x)/I_z` |
| reference | LVLH-like frame `L` rotating at `n = √(GM_t/R³)`, `w_{L\|N} = [0,0,n]ᵀ` |
| task 1 | simulate the dynamics and kinematics under the gravity-gradient perturbation |
| task 2 | compute the attitude error w.r.t. the reference attitude |
| task 3 | validate some points in the stability region diagram (the `(K_r, K_y)` plane) |

### 2. The model

The gravity-gradient torque is implemented in the **vectorial form** suggested
by the sheet,

```
tau_gg = 3 n² ( c × I c ) ,     c = A_{B|L} e_1
```

and is checked against the component form printed on the sheet
(max deviation `5.3e-23`).  The attitude error `A_{B|L}` is the state itself
(7 states: the quaternion of `A_{B|L}` + the three body rates), with

```
dA_{B|L}/dt = -[w_{B|L}] A_{B|L} ,    w_{B|L} = w_B - A_{B|L} w_L
```

The nominal state is the *unwrapped* gravity-gradient equilibrium: the body
x-axis points at the zenith, the body z-axis is the orbit normal and the
spacecraft spins about it at the orbital rate `n`, so that it follows the
reference exactly (`A_{B|L}(0) = I`).

### 3. Method

* **Symbolic model with heyoka** (7 states, quaternion + rates, the inertia
  and `n` through `heyoka.par`), polled every `T_orb/n_poll` (20 polls per
  orbital period).
* **Validation against the real reference**: an independent SciPy **DOP853**
  integration of the same physics in a different formulation (direction cosine
  matrix, 12 states, `rtol = 1e-13`).
* **Linearisation** about the nominal state, checked against the
  finite-difference Jacobian of the *nonlinear* model (`2.7e-16`).
* **Stability sweep**: the `(K_r, K_y)` plane is swept on an 81×81 grid, every
  point is classified from the modes, and a 21×21 grid is repeated with the
  full nonlinear simulation to measure the growth rates.

The chart used for the diagram is the one in which the three straight
boundaries of the sheet's figure are the three *inertia-equality* lines:

```
K_r = (I_y - I_x)/I_z   (= the K_z of the equations),   K_y = (I_z - I_x)/I_y
K_r = 0  <->  I_x = I_y      K_y = 0  <->  I_x = I_z      K_y = K_r <->  I_y = I_z
```

(the whole square `[-1,1]²` is then a valid inertia box).

### 4. Results (`H = 500 km`, `n = 1.108508e-03` rad/s, `T_orb = 5668.1` s)

Nominal case `I = (0.040, 0.060, 0.080)` kg m², `w_x(0) = w_y(0) = 1e-6` rad/s:

| quantity | value |
|---|---|
| attitude error angle | max **0.081°**, end 0.070° (bounded over 20 orbits) |
| transverse modes | `±1.6937 i n`, `±0.6818 i n` (bounded oscillation) |
| angular-velocity error | `\|w_{B\|L}\| ≤ 1.4e-06` rad/s |
| unperturbed case | attitude error `0` (exact) |

**Validation** (heyoka vs the independent SciPy/DOP853 reference):

| deviation | max |
|---|---:|
| `\|w_heyoka - w_ref\|` | 8.1e-17 |
| `\|A_heyoka - A_ref\|` | 5.5e-14 |
| `\|AᵀA - I\|` / `\|det A - 1\|` | 2.2e-16 / 3.3e-16 |
| gravity-gradient torque | `≤ 9.8e-11` N m |

### 5. Stability region (the sweep)

The linearised error dynamics splits into two blocks:

* **transverse** (pointing): `l⁴ + n²l²(K_xK_y + 3K_y + 1) + 4K_xK_y n⁴ = 0`
  → bounded when `K_xK_y > 0` and `K_xK_y + 3K_y + 1 > 0`, divergent
  oscillation when the discriminant is negative, exponential growth otherwise;
* **spin axis**: `d3'' + 3n²K_z d3 = 0` → the gravity gradient tips the body
  z-axis away from the orbit normal when `K_z < 0` (i.e. `I_y < I_x`), with
  the rate `n√(3|K_z|)`.

Sweep of the 81×81 grid: **892 stable**, 125 marginal and 5382 unstable
points; the nonlinear simulation on the 21×21 grid agrees with the modes on
**321/368** points (the marginal ones excluded) and the measured growth rates
match the predicted ones to `1.2e-03 /s` (i.e. to ~`n`).

Validation of the eight numbered regions of the sheet:

| region | `(K_r, K_y)` | `K_x` | `K_y` | `K_z` | class (this script) | sheet colour | `max Re λ/n` | measured [1/s] |
|---:|---:|---:|---:|---:|---|---|---:|---:|
| 1 | (+0.70, +0.25) | −0.546 | +0.250 | +0.700 | unstable/exp | white | +0.00059 | 5.4e-04 |
| 2 | (+0.08, −0.18) | −0.256 | −0.180 | +0.080 | unstable/flutter | white | +0.00033 | 3.2e-04 |
| 3 | (+0.70, −0.60) | −0.915 | −0.600 | +0.700 | unstable/flutter | blue | +0.00099 | 9.5e-04 |
| 4 | (−0.55, −0.75) | −0.340 | −0.750 | −0.550 | unstable/flutter | red | +0.00142 | 8.5e-04 |
| 5 | (−0.80, −0.30) | +0.658 | −0.300 | −0.800 | unstable/exp | green | +0.00172 | 9.6e-04 |
| 6 | (−0.35, −0.12) | +0.240 | −0.120 | −0.350 | unstable/exp | green | +0.00114 | 3.4e-04 |
| 7 | (−0.70, +0.60) | +0.916 | +0.600 | −0.700 | unstable/spin | green | +0.00161 | 7.3e-04 |
| 8 | (+0.55, +0.60) | +0.075 | +0.600 | +0.550 | **stable** | green | 0 | −2.7e-07 |

The regions 1–4 and 8 behave as the colours of the sheet suggest (three
different instability mechanisms — exponential, divergent oscillation and
the spin-axis tipping — plus one stable region).  The regions 5, 6 and 7,
which the sheet shades as the stable one, are **unstable** for the model of
the sheet: the transverse modes are exponentially divergent (5, 6) or the
gravity gradient tips the spin axis away from the orbit normal (7).  This is
exactly the kind of discrepancy the third task of the lab asks to look for.

### 6. Outputs

```
Labs/results/lab7_case_main.csv     polled state, attitude error, w_B/L, tau_gg
Labs/results/lab7_sweep.csv         the (K_r, K_y) sweep, point by point
Labs/results/lab7_regions.csv       the eight regions of the sheet, validated
Labs/results/lab7_main.png          rates, attitude error, error vector, residual
Labs/results/lab7_stability.png     stability map, predicted and measured growth
```
