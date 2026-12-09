"""Tuning parameters of the QRAUKF attitude estimator (QRAUKF-001).

The filter is the quaternion robust adaptive UKF implemented in
``cpp/estimation/sad_qraukf.{h,cpp}``.  It keeps the scaled-UKF
parameterisation of EST-001 / Basilisk ``sunlineUKF`` (so the same CMA-ES
skeleton drives it) and adds the robustness and adaptation knobs described in
``docs/QRAUKF_PROPOSAL.tex``.

Three variants share the machinery exactly like the AttUkf ones:

    'imu'       star tracker + IMU; the second state is the gyro bias.
    'actuator'  star tracker only; the rate comes from the control output,
                and the second state is the rate error.
    'hybrid'    both; the IMU measures the rate error against the torque model.

The parameter vector is deliberately the same width as the corresponding
AttUkf space, plus the adaptation and robustness knobs which the on-line
adaptation cannot set itself.

Q defaults follow the Farrenkopf form from the Safran STIM277H gyro spec:

    q_gyro = ARW^2        (attitude random walk, [(rad/s)^2 s])
    q_bias = bias_walk^2  (gyro-bias random walk, [(rad/s)^2 / s])

with ARW = 4.36e-5 rad/sqrt(s) and bias_walk = 4.0e-6 rad/s/sqrt(s).
R (q_obs) is initialised from the Terma T1 datasheet static error and adapted
on line with tight clamps around the datasheet value; Q is fixed from spec
and is *not* adapted on line (q_factor adaptation removed).
"""
import numpy as np

from SAD_Project.optimization import st_mounting

# ---- Safran STIM277H gyro spec (Farrenkopf form) ----
# ARW = 0.15 deg/sqrt(hr) = 4.36e-5 rad/sqrt(s)  -> q_gyro = ARW^2
# bias_walk = 4.0e-6 rad/s/sqrt(s)               -> q_bias = bias_walk^2
_Q_GYRO_SPEC = (4.36e-5) ** 2      # 1.90096e-9 rad^2/s
# The Safran model in cpp/sensors/sad_sensor_safran_imu.{h,cpp} integrates a pure
# RRW of 2.4241e-7 rad/s/sqrt(s), so the bias random walk the filter must assume
# is 5.88e-14 variance/s -- not the 4.0e-6 rad/s/sqrt(s) datasheet figure
# (1.6e-11) that was used here.  Assuming 270x too much bias motion is what let
# the estimate drift ~2 deg through the 412 s Earth-limb outage.
_Q_BIAS_SPEC = (2.4241e-7) ** 2    # 5.876e-14 rad^2/s^3
# Terma T1 static spatial error (1-sigma) -> initial R
_Q_OBS_SPEC = (3.5e-6) ** 2        # 1.225e-11 rad^2

# ---------------------------------------------------------------------------
# IMU variant
# ---------------------------------------------------------------------------
PARAM_NAMES = [
    'gamma',    # process-noise scale
    'alpha',    # sigma-point spread
    'q_obs',    # initial measurement-noise variance [rad^2]
    'q_gyro',   # attitude random walk [(rad/s)^2 s]
    'q_bias',   # gyro-bias random walk [(rad/s)^2 / s]
    'rho',      # adaptation forgetting factor
    'delta',    # Huber threshold [sigma]
]

BOUNDS = [
    (0.1, 1.0e4),      # gamma
    (0.005, 1.0),      # alpha
    (1e-12, 1e-4),     # q_obs (datasheet R ~1.2e-11 .. the tracker's real error)
    (1.9e-11, 1.9e-7), # q_gyro (bounded scale around ARW^2 ~1.9e-9)
    (3.0e-14, 1.2e-12), # q_bias: the Safran's RRW is 2.42e-7 rad/s/sqrt(s), i.e.
                        # 5.9e-14 variance/s.  This is a *measured hardware*
                        # property, not a tuning knob: bound the search to +-5x
                        # around it.  The old window (1.6e-13 .. 1.6e-9) sat
                        # entirely above the hardware, so every vector drifted
                        # ~2 deg through the 412 s Earth-limb outage.
    (0.01, 1.0),       # rho
    (1.0, 8.0),        # delta
]

DEFAULTS = [30.0, 0.02, _Q_OBS_SPEC, _Q_GYRO_SPEC, _Q_BIAS_SPEC, 0.1, 3.0]

# ---------------------------------------------------------------------------
# Actuator variant (no IMU)
# ---------------------------------------------------------------------------
ACTUATOR_PARAM_NAMES = [
    'gamma', 'alpha', 'q_obs', 'q_rate', 'q_att', 'rho', 'delta',
]
ACTUATOR_BOUNDS = [
    (0.1, 1.0e4),      # gamma
    (0.005, 1.0),      # alpha
    (1e-10, 1e-4),     # q_obs
    (1e-8, 1e-1),      # q_rate
    (1e-10, 1e-2),     # q_att
    (0.01, 1.0),       # rho
    (1.0, 8.0),        # delta
]
ACTUATOR_DEFAULTS = [30.0, 0.5, 1e-7, 1e-4, 1e-8, 0.1, 3.0]

# ---------------------------------------------------------------------------
# Hybrid variant (IMU + control output)
# ---------------------------------------------------------------------------
HYBRID_PARAM_NAMES = [
    'gamma', 'alpha', 'q_obs', 'q_rate', 'q_att', 'r_rate', 'rho', 'delta',
]
HYBRID_BOUNDS = [
    (0.1, 1.0e4),      # gamma
    (0.005, 1.0),      # alpha
    (1e-10, 1e-4),     # q_obs
    (1e-8, 1e-1),      # q_rate
    (1e-10, 1e-1),     # q_att  (wider upper bound for faster transient convergence)
    (1e-8, 1e-1),      # r_rate
    (0.01, 1.0),       # rho
    (1.0, 8.0),        # delta
]
HYBRID_DEFAULTS = [30.0, 0.5, 1e-7, 1e-4, 1e-8, 1e-6, 0.1, 3.0]

VARIANT_CODE = {'imu': 1, 'actuator': 2, 'hybrid': 3, 'hybrid_ff': 4}

# The mission-wide CMA-ES optima (results_opt/qraukf_result_*.json).  DEFAULTS
# above are the start points of the search (QRAUKF_PROPOSAL section 6); these
# are the points the design is shipped with.  Keep the two separate so a new
# campaign still explores instead of restarting at the previous optimum.
#
# The 9-state tracker-bias knobs (``q_st``, ``p0_st``) are deliberately not in
# the vector: they are the sensor specification (bias stability and a 10"
# prior), not a tuning knob.  BatchParams exposes them for the manual sweep
# recorded in docs/ST_BIAS_STATE_PLAN.md section 7.
TUNED = {
    'imu': {
        'gamma': 37.28870631160345,
        'alpha': 0.005654771079971104,
        'q_obs': 1.1586328595315525e-08,
        'q_gyro': 5.4719761451792385e-09,
        'q_bias': 2.620209300415231e-10,
        'rho': 0.1684777281285375,
        'delta': 1.0006600069038458,
    },
    'actuator': {
        'gamma': 10.725405081379794,
        'alpha': 0.24898999872325273,
        'q_obs': 9.06331249326748e-07,
        'q_rate': 4.696090344156804e-05,
        'q_att': 1.6653312109970516e-09,
        'rho': 0.24325244383756728,
        'delta': 1.0007500885206533,
    },
    'hybrid': {
        'gamma': 2506.451607704807,
        'alpha': 0.010369039289237865,
        'q_obs': 4.962358207022073e-09,
        'q_rate': 0.005216888526752403,
        'q_att': 1.874613588718982e-06,
        'r_rate': 0.012204509167020398,
        'rho': 0.10532886860540681,
        'delta': 1.3752914549331121,
    },
}


# Hybrid-feedforward: same IMU-source parameter space as 'imu'; the actuator
# enters only through the fixed commanded-torque midpoint feedforward.
TUNED['hybrid_ff'] = dict(TUNED['imu'])

def tuned_theta(variant='imu'):
    """The tuned point of a variant as a vector in its own parameter order."""
    names, _, _ = space(variant)
    return np.array([TUNED[variant][n] for n in names], dtype=float)


# The start point of the *on-line* loop (QRAUKF-002).  It is a frozen copy of
# TUNED, kept separate on purpose: the on-line loop must not silently change
# what it starts from when a later off-line campaign moves TUNED.  When the
# off-line preset is deliberately re-baselined, copy it here and bump the
# provenance note in docs/ONLINE_QRAUKF_PLAN.md.
#
# Source: the mission-wide CMA-ES optima in results_opt/qraukf_result_*.json
# (QRAUKF-001, 60 generations, pop 10, N = 20, held out).
ONLINE_TUNED = {
    'imu': dict(TUNED['imu']),
    'actuator': dict(TUNED['actuator']),
    'hybrid': dict(TUNED['hybrid']),
    'hybrid_ff': dict(TUNED['hybrid_ff']),
}


def online_tuned_theta(variant='imu'):
    """The on-line loop's start point, in the variant's parameter order."""
    names, _, _ = space(variant)
    return np.array([ONLINE_TUNED[variant][n] for n in names], dtype=float)



def space(variant):
    """The (names, bounds, defaults) of a QRAUKF variant's tuning space.

    With ``STAR_TRACKER_MODEL = 'catalogue'`` the star-tracker mounting
    (st_cant_deg, st_azim_deg) is appended: see optimization/st_mounting.py.
    """
    if variant == 'actuator':
        base = (ACTUATOR_PARAM_NAMES, ACTUATOR_BOUNDS, ACTUATOR_DEFAULTS)
    elif variant in ('hybrid', 'imu+actuator'):
        base = (HYBRID_PARAM_NAMES, HYBRID_BOUNDS, HYBRID_DEFAULTS)
    elif variant == 'hybrid_ff':
        # IMU rate source + fixed commanded-torque midpoint feedforward.
        base = (PARAM_NAMES, BOUNDS, DEFAULTS)
    else:
        base = (PARAM_NAMES, BOUNDS, DEFAULTS)
    return st_mounting.extend(*base)


def theta_to_params(theta):
    names, _, _ = space('imu')
    return dict(zip(names, [float(x) for x in theta]))


def params_to_theta(p):
    names, _, _ = space('imu')
    return np.array([p[n] for n in names], dtype=float)
