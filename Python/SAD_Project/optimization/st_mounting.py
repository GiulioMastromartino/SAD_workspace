"""Star-tracker mounting as tuning knobs for the offline mission optimiser.

The catalogue sensor (``star_tracker_model = 2``) selects a synthetic star
catalogue inside its field of view, so where the boresight points decides how
often the Sun and the Earth limb blind it.  The two knobs are the boresight in
the body frame:

    st_cant_deg   angle between the boresight (z_S) and body +Z
    st_azim_deg   azimuth of the boresight about body +Z, from body +X

They are appended to the estimator parameter vector *only* when the catalogue
sensor is selected, so every existing space, bound and stored result keeps its
meaning.  ``apply()`` writes them into ``BatchParams``, which the mission
kernel maps onto ``CatalogueStarTrackerParams.mount_*`` and from there onto
``A_SB = [x_S; y_S; z_S]`` (cpp/sensors/sad_sensor_catalogue_startracker.cpp).

(45, 0) reproduces the lab mounting z_S = [1 0 1]/sqrt(2), x_S = body +Y.
"""
import numpy as np

from SAD_Project.core import config as C


NAMES = ['st_cant_deg', 'st_azim_deg']

# Cant is kept off the body +-Z axis (where the roll reference x_S degenerates)
# and away from the nadir half so the optimiser does not waste samples on a
# boresight that is inside the Earth disk all the time; the azimuth spans a
# full turn.
#
# Both bounds are strictly positive because the CMA-ES drivers search in log
# space (they optimise log(theta) for every parameter), so a zero lower bound
# would be -inf.  The consequence is a multiplicative search in the angles:
# fine for the cant, and for the azimuth it simply clusters samples at the low
# end of the turn.  Switch the drivers to a linear transform for these two
# indices if you want a uniform sweep instead.
BOUNDS = [
    (20.0, 160.0),   # st_cant_deg
    (1.0, 359.0),    # st_azim_deg
]

DEFAULTS = [45.0, 0.0]


def enabled():
    """True when the mission runs the catalogue sensor."""
    return getattr(C, 'STAR_TRACKER_MODEL', 'basilisk') == 'catalogue'


def extend(names, bounds, defaults, on=None):
    """Append the mounting knobs to a parameter space (no-op when off)."""
    if on is None:
        on = enabled()
    if not on:
        return list(names), list(bounds), list(defaults)
    return (list(names) + NAMES, list(bounds) + BOUNDS, list(defaults) + DEFAULTS)


def apply(bp, p):
    """Write st_cant_deg / st_azim_deg from a parameter dict into BatchParams.

    A space without the knobs is left alone, so callers do not have to know
    whether the catalogue sensor is on.
    """
    if 'st_cant_deg' in p:
        bp.st_mount_cant_deg = float(p['st_cant_deg'])
    if 'st_azim_deg' in p:
        bp.st_mount_azim_deg = float(p['st_azim_deg'])
    return bp


def boresight(cant_deg, azim_deg):
    """Unit boresight in the body frame, for plots and tests."""
    import math
    c, a = math.radians(cant_deg), math.radians(azim_deg)
    return [math.sin(c) * math.cos(a), math.sin(c) * math.sin(a), math.cos(c)]

# ---------------------------------------------------------------------------
# Validity cost
# ---------------------------------------------------------------------------
# The mounting is scored on the star tracker's *geometric* duty cycle v (the
# fraction of sensor frames where the rate limit, the Sun cone, the Earth limb
# and the star count all allow a measurement: ``st_geom_frac`` in the mission
# result).  The penalty P(v) is piecewise, continuous and C1:
#
#   v >= 98%          linear        (the normal operating point, a gentle slope)
#   90% <= v < 98%    quadratic     (a noticeable excursion)
#   v < 90%           exponential   (the sensor is blind often enough to be a design fault)
#
# v = 1 - u, with u the blind fraction.  The pieces are written as
#
#   u <= u1        P = a*u
#   u1 < u <= u2   P = A*(u-u1)^2 + a*(u-u1) + P_LINEAR     (tangent to the line at u1)
#   u > u2         P = P_QUAD + (b/k)*(exp(k*(u-u2)) - 1)   (tangent to the quad at u2)
#
# so the value and the slope are continuous at both breakpoints.  Anchors:
# P(98%) = P_LINEAR and P(90%) = P_QUAD; k sets how fast the exponential blows up.
V_LINEAR = 0.98      # linear above this duty cycle
V_QUAD   = 0.90      # quadratic between V_QUAD and V_LINEAR, exponential below
P_LINEAR = 0.05      # penalty at v = 98% [deg]
P_QUAD   = 1.00      # penalty at v = 90% [deg]
K_EXP    = 6.3       # exponential rate below 90%: P(0%) ~ 1e3 deg
P_MAX    = 1.0e3     # cap, the same order as the mission-failure cost


def _coefficients():
    u1 = 1.0 - V_LINEAR
    u2 = 1.0 - V_QUAD
    a = P_LINEAR / u1
    A = (P_QUAD - P_LINEAR - a * (u2 - u1)) / (u2 - u1) ** 2
    b = 2.0 * A * (u2 - u1) + a
    return u1, u2, a, A, b


def penalty(v):
    """Validity penalty [deg] of a geometric duty cycle ``v`` (scalar or array).

    A duty of 1 costs nothing.  NaN (the model does not report a duty, i.e.
    star_tracker_model 0/1) costs nothing either, so the term is inert unless
    the catalogue sensor is running.  An array is averaged first, which matches
    the mean-over-runs convention of every other mission metric.
    """
    v = np.asarray(v, dtype=float).ravel()
    if v.size == 0 or np.all(np.isnan(v)):
        return 0.0
    v = np.clip(np.nanmean(v), 0.0, 1.0)
    u = 1.0 - v
    u1, u2, a, A, b = _coefficients()
    if u <= u1:
        p = a * u
    elif u <= u2:
        p = A * (u - u1) ** 2 + a * (u - u1) + P_LINEAR
    else:
        p = P_QUAD + (b / K_EXP) * (np.exp(K_EXP * (u - u2)) - 1.0)
    return float(min(p, P_MAX))


def report(v):
    """One line for the optimiser log: duty and the penalty it earns."""
    v = np.asarray(v, dtype=float).ravel()
    if v.size == 0 or np.all(np.isnan(v)):
        return 'star tracker duty: n/a (model 0/1)'
    m = float(np.nanmean(v))
    regime = 'linear' if m >= V_LINEAR else ('quadratic' if m >= V_QUAD else 'exponential')
    return 'star tracker duty %.2f%% -> penalty %.3f deg (%s)' % (100.0 * m, penalty(v), regime)


# ---------------------------------------------------------------------------
# Measurement-accuracy cost
# ---------------------------------------------------------------------------
# The duty cycle says how often a frame exists; it says nothing about how good
# that frame is.  With the catalogue sensor the star geometry inside the field
# of view depends on where the boresight points, so the mounting also sets the
# per-frame attitude error (roll especially: a 20 deg FOV is weak about the
# boresight).  That error is what the filter can reach, so it belongs in the
# same cost.
#
# Assembling the surface is the optimiser's job; this module only scores it:
#
#   cost = penalty(duty) + TRANSFER * sigma_frame        [deg, deg]
#
# TRANSFER is the measured ratio between the quiet-period estimate error and
# the frame error on the canonical run (251 arcsec / 129 arcsec = 1.9), so the
# accuracy term lands in the same units and at the same scale as the mission
# score and the duty penalty.  The filter's steady-state floor follows the
# frame error as (Q*R)^(1/4) ~ sigma_frame^(1/2); floor_deg() reports it.
TRANSFER = 1.9
Q_GYRO = 1.6e-9      # tuned attitude random walk [rad^2/s], for the ladder only


def _mean_field(res, key, fallback=None):
    """Mean over runs of one result field; NaN when the model does not report it."""
    if res is None:
        return float('nan')
    v = res.get(key)
    if v is None and fallback is not None:
        v = res.get(fallback)
    if v is None:
        return float('nan')
    v = np.asarray(v, dtype=float).ravel()
    v = v[np.isfinite(v)]
    return float(np.mean(v)) if v.size else float('nan')


def frame_error_deg(res):
    """In-band star-tracker frame error the mounting produces [deg]."""
    return _mean_field(res, 'st_meas_rms_band', fallback='st_meas_rms')


def accuracy(res, transfer=TRANSFER):
    """Accuracy penalty [deg]: the frame error the mounting buys, transferred to
    the estimate error.  Zero when the model does not report frame errors."""
    f = frame_error_deg(res)
    if not np.isfinite(f):
        return 0.0
    return float(transfer * f)


def floor_deg(res, q_gyro=Q_GYRO):
    """Effective one-axis floor (Q R)^(1/4) [deg] for those frames."""
    f = frame_error_deg(res)
    if not np.isfinite(f):
        return float('nan')
    r = np.deg2rad(f) ** 2
    return float(np.rad2deg((q_gyro * r) ** 0.25))


# ---------------------------------------------------------------------------
# Longest blind gap
# ---------------------------------------------------------------------------
# The duty cycle averages time away: 96 % availability can still mean a
# seven-minute hole once per orbit, and through that hole the filter
# dead-reckons and the attitude drifts at its residual bias rate.  The gap is
# therefore scored in the same unit as everything else on this surface -- the
# drift it causes, in degrees:
#
#   outage_cost = W * DRIFT * max(gap - ALLOW, 0)          [deg]
#
# DRIFT is the measured coast drift of the tuned bank (0.004 deg/s, i.e. its
# residual gyro-bias error), ALLOW is the free allowance (a re-acquisition),
# and W keeps the term comparable to the duty penalty rather than letting it
# dominate the search.
MOUNT_DRIFT_DEG_S = 0.004
MOUNT_OUTAGE_ALLOW_S = 150.0
MOUNT_W_OUTAGE = 0.25


def outage_s(res):
    """Longest contiguous blind gap [s]; NaN when the model does not report it."""
    return _mean_field(res, 'st_max_outage_s')


def outage_penalty(res):
    """Drift penalty [deg] of the longest blind gap."""
    gap = outage_s(res)
    if not np.isfinite(gap):
        return 0.0
    excess = max(gap - float(getattr(C, 'MOUNT_OUTAGE_ALLOW_S', MOUNT_OUTAGE_ALLOW_S)), 0.0)
    return (float(getattr(C, 'MOUNT_W_OUTAGE', MOUNT_W_OUTAGE)) *
            float(getattr(C, 'MOUNT_DRIFT_DEG_S', MOUNT_DRIFT_DEG_S)) * excess)


def cost(res):
    """Total mounting cost [deg]: duty + frame accuracy + outage drift."""
    if res is None:
        return 0.0
    return (penalty(res.get('st_geom_frac', [])) + accuracy(res) +
            outage_penalty(res))


def report_cost(res):
    """One line for the optimiser log: duty, frame error, floor, total cost."""
    if res is None:
        return 'star tracker mounting: n/a'
    return ('mounting: duty %.2f%% (pen %.3f) + frame %.1f arcsec (acc %.3f) '
            '+ gap %.0f s (out %.3f) = %.3f deg   [floor %.1f arcsec]'
            % (100.0 * float(np.nanmean(np.asarray(res.get('st_geom_frac', [np.nan]),
                                                    dtype=float))),
               penalty(res.get('st_geom_frac', [])),
               3600.0 * frame_error_deg(res), accuracy(res),
               outage_s(res), outage_penalty(res), cost(res),
               3600.0 * floor_deg(res)))
