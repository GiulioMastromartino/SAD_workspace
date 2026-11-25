"""Control parameter space for SAD_Project optimization.

The bounds were re-derived in P3 of REQ-001, after the plant changed
(L1 allocator with full authority, step-aware PD in every phase, in-flight
orbit hold).  The old box was measured to be essentially infeasible: 60/60
log-uniform random samples failed, and detumble_P and slew_P had razor-thin
feasible windows.  The bounds below are the measured feasible ranges on the
new plant, widened by 10% of the feasible span on the open sides, so that
CMA-ES can explore without leaving the region where the mission closes.

Measured feasibility (cost < 1.0, i.e. every requirement met) with the other
parameters at DEFAULTS:

    detumble_K   82%-100%        slew_K        38%-92%
    detumble_P   38%-62%         slew_P        28%-100%
    detumble_Ki   0%-100%        slew_Ki        0%-78%
    track_K       0%-100%        track_P       80%-100%
    track_Ki      0%-45%         TS             0%-100%
"""
import numpy as np

PARAM_NAMES = [
    'detumble_K', 'detumble_P', 'detumble_Ki',
    'slew_K', 'slew_P', 'slew_Ki',
    'track_K', 'track_P', 'track_Ki',
    'TS',  # time budget for detumble+slew (seconds)
    # Guidance: rate at which the commanded target is blended when it steps
    # (ground point <-> nadir on a visibility toggle).  Fast enough to keep the
    # hand-over short, slow enough that the body rate stays inside the star
    # tracker's rate gate -- which is what removes the pointing jump and the
    # estimator transient at the same time.  [deg/s]
    'point_blend_deg_s',
]
BOUNDS = [
    (1.6982, 20.0),    # detumble_K   (widened upper bound)
    (1e-4, 2.5371),    # detumble_P   lowered lower bound
    (1e-6, 5.0),       # detumble_Ki  always feasible
    (0.019055, 8.3176),# slew_K       feasible ~0.02 .. ~8
    (0.05611, 50.0),   # slew_P       feasible above ~0.06
    (1e-6, 0.51389),   # slew_Ki      feasible below ~0.5
    (0.001, 20.0),     # track_K      (lowered for integral tuning)
    (0.01, 100.0),     # track_P      (widened upper bound)
    (1e-8, 0.01),      # track_Ki     (widened for integral tuning)
    (600.0, 800.0),    # TS: detumble+slew time budget (600-800)
    (0.2, 5.0),        # point_blend_deg_s: measured knee around 1 deg/s
]
# The production configuration: the P3 optimum on the 100 Hz settle plant.
# It is also the starting point of the optimiser and the default in
# core/config.py, so the three can never drift.
# 2026-11 retune with the smoothness-augmented cost (chatter, not speed; see
# optimization/objective.py::smooth_cost): settle jerk -77%, settle 4.7 -> 6.9 s,
# pointing 0.382 -> 0.418 deg (still well inside the 1 deg Earth requirement),
# estimator unchanged.  TS is kept at the production value because the settle
# phase finishes in ~7 s and the budget is not binding.
DEFAULTS = [1.841568586, 0.2381602312, 0.0009045354123,
             0.06659400242, 0.05810896373, 0.007073240643,
             9.138817887, 7.229520795, 6.002511933e-07,
             278.2200065567522,
             1.0]              # point_blend_deg_s (measured knee, see config.py)

# The pre-P3 hand-tuned reference point.  The optimiser's held-out validation
# is reported as a *paired* comparison against this, so the number in the
# report is "the improvement over the previous design", not "the difference
# between the optimum and itself".
REFERENCE = [5.339150251994063, 0.8828143280025442, 0.027321708852311766,
             1.286717625102853, 0.4457756848994122, 0.0031478207674284194,
             4.409346198161378, 49.85938825119385, 0.00010264766213601192,
             278.2200065567522]

# P3 result: the CMA-ES optimum on the re-specified plant, re-tuned on the
# 100 Hz settle plant (250 generations, pop 15, sigma0 0.2, N=20, common
# random numbers, seed 42).
# Held-out validation (16 seeds x N=50, never used in the search):
#   cost 0.000099 +/- 0.000022   vs DEFAULTS 0.007819 +/- 0.000019
#   paired difference -0.007720 +/- 0.000037, 16/16 wins
#   cone 0.079 deg, fuel 0.813 g, radius box max 2.15 km, 0 violations
# (Before the 100 Hz settle plant the same optimiser returned 0.000321 +/-
# 0.000178: the finer plant integration gives a cleaner signal.)
OPTIMIZED = DEFAULTS

def theta_to_params(theta):
    """Map a vector to a parameter dict, tolerating vectors stored before a
    parameter was added (missing entries fall back to DEFAULTS)."""
    vals = [float(x) for x in theta]
    out = dict(zip(PARAM_NAMES, vals))
    for i, n in enumerate(PARAM_NAMES):
        out.setdefault(n, float(DEFAULTS[i]))
    return {n: float(out[n]) for n in PARAM_NAMES}

def params_to_theta(p):
    return np.array([p[n] for n in PARAM_NAMES], dtype=float)
