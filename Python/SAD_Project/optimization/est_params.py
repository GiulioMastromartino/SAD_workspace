"""Tuning parameters of the star-tracker + IMU attitude estimator.

The filter is a scaled unscented Kalman filter in the parameterisation
Basilisk uses for its `sunlineUKF` module (see
docs/EST-001_ATTITUDE_ESTIMATOR.md), so the tuning transfers one-for-one:

    alpha, beta, kappa   the sigma-point parameters (Basilisk: 0.02 / 2 / 0)
    gamma                the process-noise scale of the time update
    q_obs                the measurement-noise variance

Here the state is the attitude (modified-Rodrigues parameters) plus the gyro
bias, and the measurement is the star tracker's attitude.

TWO VARIANTS
------------
The same filter can take its rate from two places, and the two need different
process-noise parameters (see `cpp/estimation/sad_att_ukf.h`):

    'imu'       the rate is measured by the IMU; the second state slot is the
                gyro bias.  Tuned on (gamma, alpha, q_obs, q_gyro, q_bias).

    'actuator'  there is no IMU at all: the star tracker is the only sensor
                and the rate comes from the *control output* -- the commanded
                body torque -- propagated through the rigid-body model by the
                filter itself.  The second state slot is then the *rate
                error* (the commanded torque is not the applied one), and the
                process noise is (gamma, alpha, q_obs, q_rate, q_att).

Both spaces have five parameters, so the same optimiser drives both; only the
meaning of the last two slots changes.
"""
import numpy as np

from SAD_Project.optimization import st_mounting

PARAM_NAMES = [
    'gamma',    # process-noise scale (the headline tuning knob)
    'alpha',    # sigma-point spread
    'q_obs',    # measurement noise variance [rad^2]
    'q_gyro',   # attitude random walk [(rad/s)^2 s]
    'q_bias',   # gyro bias random walk [(rad/s)^2 / s]
]

# The bounds are the measured useful ranges: below gamma ~ 10 the filter is
# over-confident and cannot recover; above ~1e3 the process noise dominates
# and the estimate becomes tracker-limited.
BOUNDS = [
    (0.1, 1.0e4),      # gamma
    (0.005, 1.0),      # alpha
    (1e-10, 1e-6),     # q_obs
    (1e-11, 1e-6),     # q_gyro
    (1e-13, 1e-8),     # q_bias
]

# The starting point: gamma in the flat, converged regime, Basilisk's
# recommended sigma-point parameters, and the physically consistent noise
# densities (the IMU's 1e-4 rad/s/sqrt(Hz) angle random walk and 1e-5
# rad/s/sqrt(Hz) bias walk).
DEFAULTS = [30.0, 0.02, 1e-8, 1e-8, 1e-10]

# ---------------------------------------------------------------------------
# The actuator variant: no IMU, the rate comes from the control output.
# ---------------------------------------------------------------------------
ACTUATOR_PARAM_NAMES = [
    'gamma',    # process-noise scale
    'alpha',    # sigma-point spread
    'q_obs',    # measurement noise variance [rad^2]
    'q_rate',   # rate-error random walk [(rad/s)^2 s]
    'q_att',    # attitude random walk [rad^2 s]
]

# q_rate is the delicate one.  Too small and the rate-error state is
# over-confident, so the filter under-corrects (the attitude lags by the
# unmodelled torque); too large and the rate error is effectively random, the
# sigma points spread and the filter degenerates.  The measured optimum is
# near 1e-4.
ACTUATOR_BOUNDS = [
    (0.1, 1.0e4),      # gamma
    (0.005, 1.0),      # alpha
    (1e-10, 1e-6),     # q_obs
    (1e-8, 1e-1),      # q_rate
    (1e-10, 1e-2),     # q_att
]

ACTUATOR_DEFAULTS = [30.0, 0.5, 1e-7, 1e-4, 1e-8]

# ---------------------------------------------------------------------------
# The hybrid variant: the IMU *and* the control output.  The torque model
# gives the nominal rate and the IMU measures the rate error against it, so
# the slow state is observable in one sample.  It needs one more parameter
# than the actuator variant: the noise of that rate measurement.
# ---------------------------------------------------------------------------
HYBRID_PARAM_NAMES = [
    'gamma',    # process-noise scale
    'alpha',    # sigma-point spread
    'q_obs',    # measurement noise variance [rad^2]
    'q_rate',   # rate-error random walk [(rad/s)^2 s]
    'q_att',    # attitude random walk [rad^2 s]
    'r_rate',   # rate-measurement noise variance [(rad/s)^2]
]

HYBRID_BOUNDS = [
    (0.1, 1.0e4),      # gamma
    (0.005, 1.0),      # alpha
    (1e-10, 1e-6),     # q_obs
    (1e-8, 1e-1),      # q_rate
    (1e-10, 1e-2),     # q_att
    (1e-8, 1e-1),      # r_rate
]

HYBRID_DEFAULTS = [30.0, 0.5, 1e-7, 1e-4, 1e-8, 1e-6]


def theta_to_params(theta):
    return dict(zip(PARAM_NAMES, [float(x) for x in theta]))


def params_to_theta(p):
    return np.array([p[n] for n in PARAM_NAMES], dtype=float)


def space(variant):
    """The (names, bounds, defaults) of a variant's tuning space.

    With ``STAR_TRACKER_MODEL = 'catalogue'`` the star-tracker mounting
    (st_cant_deg, st_azim_deg) is appended: see optimization/st_mounting.py.
    """
    if variant == 'actuator':
        base = (ACTUATOR_PARAM_NAMES, ACTUATOR_BOUNDS, ACTUATOR_DEFAULTS)
    elif variant in ('hybrid', 'imu+actuator'):
        base = (HYBRID_PARAM_NAMES, HYBRID_BOUNDS, HYBRID_DEFAULTS)
    else:
        base = (PARAM_NAMES, BOUNDS, DEFAULTS)
    return st_mounting.extend(*base)


# The variant code used by BatchParams::est_variant.
VARIANT_CODE = {'imu': 1, 'actuator': 2, 'hybrid': 3}

