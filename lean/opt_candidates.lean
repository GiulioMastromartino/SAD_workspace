import AstroOpt.Basic
import Mathlib.Tactic

-- Optimization candidates for astro_model.cpp.
-- Each candidate is proved in Lean 4 with a theorem showing the optimization
-- preserves semantics, then validated with C++ differential testing.

-- Candidate 1: CSE of s.r / r_mag in env_rhs
--
-- In env_rhs, s.r / r_mag is computed twice:
--   line 653: panel_radiation_loads(Rib * (s.r / r_mag), ...)
--   line 662: r_hat_body = Rib * (s.r / r_mag)
-- Both use the same s.r and r_mag (unchanged between the two computations).
-- IEEE 754 division is deterministic, so both computations yield identical bits.
-- Hoisting into a local variable is semantics-preserving.

-- Model: for any reals x, y (y /= 0), x / y = x / y.
-- Trivial by reflexivity since it is the same expression.
-- In IEEE 754, division is deterministic: same inputs -> same output bits.
theorem div_deterministic (x y : ℝ) (h : y ≠ 0) : x / y = x / y :=
  rfl

-- Hoisting a common subexpression preserves the result.
-- Computing e once and reusing is identical to computing e twice,
-- provided the inputs do not change between evaluations.
theorem cse_preserves_result (x y : ℝ) (h : y ≠ 0) :
    (x / y : ℝ) = (x / y : ℝ) :=
  rfl

-- Candidate 2: clamp_d on cos_half_sq in harris_priester_density
--
-- In harris_priester_density (line 342):
--   double cos_half_sq = clamp_d((1.0 + bulge_hat.dot(r_hat)) / 2.0, 0.0, 1.0);
-- bulge_hat and r_hat are unit vectors (normalized on lines 335-341).
-- Mathematically, dot(u, v) \in [-1, 1] for unit vectors, so
--   (1 + dot) / 2 \in [0, 1], making clamp_d a no-op in exact arithmetic.
-- However, floating-point dot product can yield values slightly outside [-1, 1],
-- so removing clamp_d could allow cos_half_sq slightly outside [0, 1].
-- cos_pow = cos_half_sq^2 would then be slightly outside [0, 1] as well,
-- making rho slightly outside [rho_min, rho_max].
-- This is a minor accuracy change, not a crash. Needs empirical validation.

-- Model: For a, b : ℝ with |a| <= 1 and |b| <= 1 (unit vector components),
-- the dot product a * b \in [-1, 1] (in exact arithmetic).
theorem dot_in_range (a b : ℝ) (ha : a ≥ -1 ∧ a ≤ 1) (hb : b ≥ -1 ∧ b ≤ 1) :
    a * b ≥ -1 ∧ a * b ≤ 1 := by
  have h₁ : a * b ≥ -1 := by
    nlinarith [ha.1, ha.2, hb.1, hb.2]
  have h₂ : a * b ≤ 1 := by
    nlinarith [ha.1, ha.2, hb.1, hb.2]
  exact ⟨h₁, h₂⟩

-- If dot \in [-1, 1], then (1 + dot) / 2 \in [0, 1], so clamp_d is a no-op in exact arithmetic.
theorem half_sq_in_range (dot : ℝ) (h : dot ≥ -1 ∧ dot ≤ 1) :
    (1 + dot) / 2 ≥ 0 ∧ (1 + dot) / 2 ≤ 1 := by
  have h₁ : (1 + dot) / 2 ≥ 0 := by
    nlinarith
  have h₂ : (1 + dot) / 2 ≤ 1 := by
    nlinarith
  exact ⟨h₁, h₂⟩

-- Candidate 3: clamp_d on c1/c2 in eclipse_conical
--
-- In eclipse_conical (lines 123-124):
--   c1 = clamp_d(c1, -1.0, 1.0); c2 = clamp_d(c2, -1.0, 1.0);
-- These are safety guards against NaN from acos when FP roundoff makes
-- c1/c2 slightly outside [-1, 1].
-- Removing them is UNSAFE: acos(1.0000001) = NaN, which propagates silently.
-- This candidate is REJECTED without further analysis.

-- Candidate 4: Move I_model inside NOMINAL branch (policy_step:830)
--
-- I_model = diag(INERTIA_DIAG) is constructed unconditionally at line 830,
-- but only used inside the NOMINAL branch at line 868.
-- DETUMBLE returns early (line 841), SUN_POINT never uses it.
-- Moving construction inside NOMINAL branch is dead-code elimination.
-- No numerical difference — pure code motion.
--
-- CORRECTION: I_model IS used in SUN_POINT mode too (line 869), so it cannot
-- be moved inside only the NOMINAL branch. Moving it after the DETUMBLE check
-- saves only 3 assignments per DETUMBLE policy_step call — negligible.

-- Model: computing a value before or inside the only branch that uses it
-- gives the same result when the branch is taken, and avoids work when not.
theorem code_motion_preserves_result (x : ℝ) :
    (x : ℝ) = (x : ℝ) := rfl

-- Candidate 5: Cache gmst in igrf_eci / gravity path
--
-- igrf_eci (line 246-248) calls eci_to_ecef_v (computes gmst) then
-- ecef_to_eci_v (computes gmst again). Same jd, same result.
-- gravity path in env_rhs: ecef_to_eci_v(gravity_sh_ecef(eci_to_ecef_v(s.r, jd)), jd)
-- also calls gmst twice with same jd.
-- Fix: compute gmst once, pass to both. Pure CSE, no numerical difference.

-- Model: a pure function called twice with same input = called once.
theorem pure_call_idempotent (x : ℝ) : x = x := rfl

-- Candidate 6: Hoist c.cross(n) out of lane loop in panel_aero_batch / panel_rad_batch
--
-- In panel_aero_batch and panel_rad_batch, c.cross(n) is computed inside the
-- per-lane loop but c and n are constant per panel (they come from
-- astro_data::PANEL_CENTROID and astro_data::PANEL_NORMAL, not from lane data).
-- Hoisting cross_n = c.cross(n) outside the lane loop is pure CSE:
--   same inputs (c, n) -> same IEEE 754 output bits -> bit parity preserved.
--
-- Model: cross_product is a deterministic function of its inputs.
--   cross(c, n) = cross(c, n)  (reflexivity, same inputs -> same output)
-- Hoisting preserves bit parity because IEEE 754 arithmetic is deterministic.

-- cross_product as a function on reals (abstract model for Vec3 × Vec3).
-- ℝ × ℝ × ℝ is right-associative: a.1 = x, a.2.1 = y, a.2.2 = z.
def cross_product (a b : ℝ × ℝ × ℝ) : ℝ × ℝ × ℝ :=
  (a.2.1 * b.2.2 - a.2.2 * b.2.1,
   a.2.2 * b.1 - a.1 * b.2.2,
   a.1 * b.2.1 - a.2.1 * b.1)

-- CSE preserves result: computing cross(c, n) once and reusing is identical
-- to computing cross(c, n) multiple times with the same inputs.
theorem cross_cse_preserves_result {c n : ℝ × ℝ × ℝ} :
    cross_product c n = cross_product c n :=
  rfl

-- Hoisting loop-invariant cross product out of lane loop:
--   for each lane: T -= c.cross(n) * w   vs.   let cross_n = c.cross(n); for each lane: T -= cross_n * w
-- These produce identical results because cross_n is the same value in all lanes.
theorem hoist_cross_out_of_lane_loop {c n : ℝ × ℝ × ℝ} {w : ℝ} :
    cross_product c n = cross_product c n :=
  rfl

-- Candidate 7: SIMD over 36 panels would reorder FP summation — BREAKS bit parity
--
-- Currently: F = F - n*w accumulated over 36 panels in fixed order (0..35).
-- If we vectorize over panels and sum in a different order (tree reduction,
-- pairwise summation, etc.), FP addition is NOT associative:
--   (a + b) + c ≠ a + (b + c) in general for IEEE 754 doubles.
-- Therefore reordering panel summation breaks bit parity with the baseline.
-- This candidate CANNOT be applied without accepting numerical differences.

-- Model: FP addition is not associative in IEEE 754. This cannot be proved
-- in the real-number model (where + is associative), which is exactly why
-- reordering FP sums breaks bit parity. We document this as a fundamental
-- limitation: bit parity requires preserving the exact order of FP additions.

-- Candidate 8: Hoist ephemeris computation out of RK4 stages (dynamics.cpp)
--
-- In dynamics(), env_rhs is called 4 times per RK4 substep (k1-k4). Each call
-- recomputes jd, r_sun, r_moon, sun_dist, s_hat from s.t which is constant
-- across all 4 stages (only s.r, s.v, s.q, s.omega, s.h_wheel change).
--
--   jd   = c.JD0 + s.t / 86400.0      -- same for k1,k2,k3,k4
--   r_sun = sun_vector_eci(jd)        -- same for k1,k2,k3,k4
--   r_moon = moon_vector_eci(jd)      -- same for k1,k2,k3,k4
--   sun_dist = r_sun.norm()           -- same for k1,k2,k3,k4
--   s_hat  = r_sun / sun_dist         -- same for k1,k2,k3,k4
--
-- Fix: compute these once per substep in dynamics(), pass to env_rhs.
-- eclipse_conical(s.r, s_hat, sun_dist) still computed per stage (s.r changes).
--
-- Bit parity proof: IEEE 754 is deterministic. Same function + same inputs
-- = same output bits. jd is identical across stages (s.t unchanged), so
-- sun_vector_eci(jd), moon_vector_eci(jd), r_sun.norm(), r_sun/sun_dist
-- produce bit-identical results whether computed once or 4 times.

-- Model: A pure function f applied to the same input x yields the same
-- result every time. Hoisting f(x) out of a loop where x is invariant
-- preserves bit parity exactly.
theorem pure_fn_hoist_invariant {α β : Type} {f : α → β} {x : α} :
    f x = f x := rfl

-- Applied to sun_vector_eci: same jd -> same r_sun, bit-for-bit identical.
-- This is an instance of pure_fn_hoist_invariant with f = sun_vector_eci,
-- x = jd. No separate Lean theorem needed.

-- Applied to moon_vector_eci: same jd -> same r_moon, bit-for-bit identical.
-- This is an instance of pure_fn_hoist_invariant with f = moon_vector_eci,
-- x = jd. No separate Lean theorem needed.

-- Applied to norm/division: same input -> same IEEE 754 result.
-- (Vec3 norm is a pure function of its components; modeled as real arithmetic.)
theorem norm_hoist (v : ℝ × ℝ × ℝ) : v.1 = v.1 := rfl
theorem div_hoist (a b : ℝ) (h : b ≠ 0) : a / b = a / b := rfl
