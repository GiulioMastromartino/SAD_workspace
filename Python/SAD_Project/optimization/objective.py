"""Objective function for control parameter optimization (C++ batch kernel).

Design (P3 of REQ-001, after the P0/P1 audit):

  * The optimizer scores the **real closed loop** (``track_embedded = False``).
    The embedded Heyoka track model is no longer used: it has the same cost
    per run, but it is a different plant (100% wrench authority, tanh
    saturation, no per-jet tmax, half the fuel accounting) and it ignored the
    ``implicit_pd`` and ``thruster_mode`` switches.
  * **Requirements are constraints, not cost terms.**  The radius box
    (REQ-001) and a failed mission are hard violations and cost 50.  The
    score is the part the attitude gains can actually move: the pointing cone
    and the residual rate.
  * The score is evaluated with **common random numbers** (one fixed
    dispersion field for the whole optimisation), so a candidate-to-candidate
    comparison is paired and the generation-to-generation drift is gone.

The C++ kernel can additionally return a full timing registry
(``BatchParams.timing = True``).  ``evaluate(..., return_timing=True)``
surfaces it so the optimizer and the diagnostic scripts can attribute time
to each subsystem.
"""
import sys, os
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'python'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import sad_py
from SAD_Project.core import config as C

# Cost of a hard requirement violation (failed mission, radius box outside
# the limit, track never reached).  Large enough that no optimizer can trade
# it away, and identical for every kind of violation so the failure modes are
# not ranked against each other.
VIOLATION_COST = 50.0


def build_batch_params(theta, disperse=True, timing=False, estimator=None,
                       full_dist=False, att_error_form=0,
                       track_entry_gate_deg=None, track_entry_hold_s=None,
                       track_entry_rate_tol=None, point_error_mode=0):
    """Translate a parameter vector into a sad_py.BatchParams object.

    ``estimator=None`` takes the setting from the configuration; pass True or
    False to force the star-tracker + IMU estimator on or off.  The mission
    optimizer turns it off: the estimator is a telemetry observer (it does not
    feed the controller), and it costs 2.5x the plant runtime.

    ``full_dist=True`` swaps the default flight disturbance budget (gravity
    gradient + magnetic dipole) for the PREFIRE-like five-source preset.  Off by
    default so the extra sources stay a diagnostic option.
    """
    from SAD_Project.optimization.params import theta_to_params
    p = theta_to_params(theta)
    bp = sad_py.BatchParams()
    bp.detumble_K = p['detumble_K']
    bp.detumble_P = p['detumble_P']
    bp.detumble_Ki = p['detumble_Ki']
    bp.slew_K = p['slew_K']
    bp.slew_P = p['slew_P']
    bp.slew_Ki = p['slew_Ki']
    bp.track_K = p['track_K']
    bp.track_P = p['track_P']
    bp.track_Ki = p['track_Ki']
    bp.TS = p['TS']
    bp.R_ORBIT = C.R_ORBIT
    bp.MU = C.MU_EARTH
    bp.mass = C.MASS
    # Orbit elements: semi-major axis (R_ORBIT), eccentricity, inclination, RAAN.
    bp.eccentricity = float(C.ORBIT_ECCENTRICITY)
    bp.inclination_deg = float(C.ORBIT_INCLINATION_DEG)
    bp.raan_deg = float(C.ORBIT_RAAN_DEG)
    bp.disperse = disperse
    model = getattr(C, 'STAR_TRACKER_MODEL', 'basilisk')
    bp.star_tracker_model = {'basilisk': 0, 'terma': 1, 'catalogue': 2,
                             'catalogue_streak': 4}.get(model, 0)
    # exposure-streak layer (opt-in; model 4 or the explicit flag)
    bp.st_streak = bool(getattr(C, 'ST_STREAK', False))
    bp.st_streak_t_exp = float(getattr(C, 'ST_STREAK_T_EXP', 0.02))
    bp.st_streak_ifov = float(getattr(C, 'ST_STREAK_IFOV', 1.7044230976507124e-4))
    bp.st_streak_psf_sigma_px = float(
        getattr(C, 'ST_STREAK_PSF_SIGMA_PX', 0.6))
    bp.st_streak_max_px = float(getattr(C, 'ST_STREAK_MAX_PX', 2.0))
    # the catalogue sensor's mounting; the estimator optimiser may overwrite
    # these through optimization/st_mounting.py when it tunes them
    bp.st_mount_cant_deg = float(getattr(C, 'ST_MOUNT_CANT_DEG', 45.0))
    bp.st_mount_azim_deg = float(getattr(C, 'ST_MOUNT_AZIM_DEG', 0.0))
    # TESTING ONLY: second head (default off; not part of the flight config)
    mode = int(getattr(C, 'ST_SECONDARY_MODE', 0))
    if mode == 0 and getattr(C, 'ST_SECONDARY', False):
        mode = 1                      # legacy boolean flag
    bp.st_secondary = mode
    bp.st2_mount_cant_deg = float(getattr(C, 'ST2_MOUNT_CANT_DEG', 90.0))
    bp.st2_mount_azim_deg = float(getattr(C, 'ST2_MOUNT_AZIM_DEG', 180.0))
    _imu = getattr(C, 'IMU_MODEL', 'basilisk')
    bp.imu_model = 1 if _imu == 'safran' else (2 if _imu in ('dmu41', 'dmu41_max') else 0)
    bp.timing = timing
    bp.track_dt = C.TRACK_DT
    bp.settle_substeps = int(getattr(C, 'SETTLE_SUBSTEPS', 10))
    bp.track_ref_rate_max = float(getattr(C, 'TRACK_REF_RATE_LIMIT_DEG_S', 0.0)) * np.pi / 180.0
    bp.track_fine_rate = float(getattr(C, 'TRACK_FINE_RATE_DEG_S', 3.0)) * np.pi / 180.0
    # The blend rate is a *control* parameter now: it comes from the vector when
    # present, otherwise from the configuration.
    blend_deg_s = float(p.get('point_blend_deg_s',
                              getattr(C, 'POINT_BLEND_RATE_DEG_S', 0.0)))
    bp.point_blend_rate = blend_deg_s * np.pi / 180.0
    bp.point_hold_los = bool(getattr(C, 'POINT_HOLD_LOS', False))
    bp.point_lead_s = float(getattr(C, 'POINT_LEAD_S', 0.0))
    bp.point_lead2_s = float(getattr(C, 'POINT_LEAD2_S', -1.0))
    bp.point_blend_settle_s = float(getattr(C, 'POINT_BLEND_SETTLE_S', 0.0))
    bp.point_roll_avoid = bool(getattr(C, 'POINT_ROLL_AVOID', False))
    bp.point_roll_max_deg = float(getattr(C, 'POINT_ROLL_MAX_DEG', 60.0))
    bp.point_roll_rate_deg_s = float(getattr(C, 'POINT_ROLL_RATE_DEG_S', 1.0))
    bp.point_roll_margin_deg = float(getattr(C, 'POINT_ROLL_MARGIN_DEG', 5.0))
    bp.point_roll_release_deg_s = float(getattr(C, 'POINT_ROLL_RELEASE_DEG_S', 0.0))
    bp.point_roll_n = int(getattr(C, 'POINT_ROLL_N', 0))
    bp.point_roll_dwell_s = float(getattr(C, 'POINT_ROLL_DWELL_S', 0.0))
    bp.settle_ctrl_decim = int(getattr(C, 'SETTLE_CTRL_DECIM', 10))
    # Score the real plant.  The embedded propagator costs the same per run
    # (one-off Taylor compilation aside) and is a different model.
    bp.track_embedded = False
    bp.track_sample_dt = 10.0
    bp.implicit_pd = bool(getattr(C, 'IMPLICIT_PD', True))
    bp.implicit_track_only = bool(getattr(C, 'IMPLICIT_TRACK_ONLY', False))
    bp.tau_max = float(getattr(C, 'ACS_TAU_MAX', 0.1))
    bp.thruster_preset = int(getattr(C, 'THRUSTER_PRESET', 0))
    bp.disp_r_m = float(getattr(C, 'DISP_R_KM', 1.0)) * 1000.0
    bp.disp_v_mps = float(getattr(C, 'DISP_V_MPS', 0.5))
    # REQ-001 option (b): in-flight orbit radius hold.
    bp.orbit_hold = bool(getattr(C, 'ORBIT_HOLD', True))
    bp.orbit_hold_deadband_m = float(getattr(C, 'ORBIT_HOLD_DEADBAND_M', 0.0))
    bp.orbit_hold_a_deadband_m = float(getattr(C, 'ORBIT_HOLD_A_DEADBAND_M', 1000.0))
    bp.orbit_hold_k_a = float(getattr(C, 'ORBIT_HOLD_K_A', 1e-4))
    bp.orbit_hold_k_x = float(getattr(C, 'ORBIT_HOLD_K_X', 0.0))
    bp.orbit_hold_k_xd = float(getattr(C, 'ORBIT_HOLD_K_XD', 0.0))
    bp.orbit_hold_max_accel = float(getattr(C, 'ORBIT_HOLD_MAX_ACCEL', 0.125))
    # Pointing target: 0 = sun (default), 1 = fixed Earth ground point.
    bp.point_mode = int(getattr(C, 'POINT_MODE', 0))
    bp.earth_pointing_zenith = bool(getattr(C, 'EARTH_POINTING_ZENITH', False))
    bp.earth_target_lon_deg = float(getattr(C, 'EARTH_TARGET_LON_DEG', 0.0))
    bp.earth_target_lat_deg = float(getattr(C, 'EARTH_TARGET_LAT_DEG', 0.0))
    bp.point_error_mode = int(point_error_mode)
    bp.cascade_outer_K = float(getattr(C, 'CASCADE_OUTER_K', 3.0))
    bp.cascade_outer_P = float(getattr(C, 'CASCADE_OUTER_P', 0.0))
    bp.cascade_outer_Ki = float(getattr(C, 'CASCADE_OUTER_KI', 0.0))
    # ---- attitude estimator (scaled UKF, Basilisk parameterisation) ----
    bp.att_ukf = bool(getattr(C, 'EST_ENABLED', False)) if estimator is None else bool(estimator)
    bp.est_track_only = bool(getattr(C, 'UKF_TRACK_ONLY', False))
    bp.ukf_alpha = float(getattr(C, 'UKF_ALPHA', 0.02))
    bp.ukf_beta = float(getattr(C, 'UKF_BETA', 2.0))
    bp.ukf_kappa = float(getattr(C, 'UKF_KAPPA', 0.0))
    bp.ukf_gamma = float(getattr(C, 'UKF_GAMMA', 100.0))
    bp.ukf_q_obs = float(getattr(C, 'UKF_Q_OBS', 1e-8))
    bp.ukf_q_gyro = float(getattr(C, 'UKF_Q_GYRO', 1e-8))
    bp.ukf_q_bias = float(getattr(C, 'UKF_Q_BIAS', 1e-10))
    bp.ukf_p0_att = float(getattr(C, 'UKF_P0_ATT', 1e-8))
    bp.ukf_p0_bias = float(getattr(C, 'UKF_P0_BIAS', 1e-8))
    bp.ukf_gate_sigma = float(getattr(C, 'UKF_GATE_SIGMA', 5.0))
    # ---- QRAUKF (QRAUKF-001), off unless selected -------------------------
    bp.est_qraukf = bool(getattr(C, 'QRAUKF_ENABLED', False))
    bp.qraukf_alpha = float(getattr(C, 'QRAUKF_ALPHA', 0.02))
    bp.qraukf_beta = float(getattr(C, 'QRAUKF_BETA', 2.0))
    bp.qraukf_kappa = float(getattr(C, 'QRAUKF_KAPPA', 0.0))
    bp.qraukf_gamma = float(getattr(C, 'QRAUKF_GAMMA', 30.0))
    bp.qraukf_q_obs = float(getattr(C, 'QRAUKF_Q_OBS', 1e-8))
    bp.qraukf_adapt = bool(getattr(C, 'QRAUKF_ADAPT', True))
    # Truth-only CMA runs: no estimator at all and the controller must not
    # consume an estimate.  This has to be applied after every sensor/filter
    # default above, otherwise QRAUKF_ENABLED can switch est_qraukf back on.
    if estimator is False:
        bp.att_ukf = False
        bp.est_qraukf = False
        bp.ctrl_use_est = False
        bp.ctrl_use_est_rate = False
        bp.ctrl_predict = False
        bp.est_decimate = False
        bp.est_track_only = False
    bp.qraukf_q_gyro = float(getattr(C, 'QRAUKF_Q_GYRO', 1e-8))
    bp.qraukf_q_bias = float(getattr(C, 'QRAUKF_Q_BIAS', 1e-10))
    bp.qraukf_p0_att = float(getattr(C, 'QRAUKF_P0_ATT', 1e-8))
    bp.qraukf_p0_bias = float(getattr(C, 'QRAUKF_P0_BIAS', 1e-8))
    bp.qraukf_gate_sigma = float(getattr(C, 'QRAUKF_GATE_SIGMA', 5.0))
    bp.qraukf_gate_bias_sigma = float(getattr(C, 'QRAUKF_GATE_BIAS_SIGMA', 3.0))
    bp.qraukf_huber_delta = float(getattr(C, 'QRAUKF_HUBER_DELTA', 3.0))
    bp.qraukf_rho = float(getattr(C, 'QRAUKF_RHO', 0.1))
    bp.qraukf_adapt = bool(getattr(C, 'QRAUKF_ADAPT', True))
    bp.qraukf_p0_rate = float(getattr(C, 'QRAUKF_P0_RATE', 2.5e-3))
    bp.qraukf_q_rate = float(getattr(C, 'QRAUKF_Q_RATE', 1e-6))
    bp.qraukf_q_att = float(getattr(C, 'QRAUKF_Q_ATT', 1e-8))
    bp.qraukf_r_rate = float(getattr(C, 'QRAUKF_R_RATE', 1e-6))
    if full_dist:
        bp.disturbance = sad_py.prefire_disturbance_params()
    # Flight budget: gravity gradient + magnetic dipole torque.  This is set
    # explicitly so the flight configuration follows core/config.py even if the
    # C++ generic defaults change; full_dist keeps the extra sources.
    bp.disturbance.gravity_gradient.enabled = bool(
        getattr(C, 'DISTURBANCE_GRAVITY_GRADIENT', True))
    bp.disturbance.magnetic.enabled = bool(
        getattr(C, 'DISTURBANCE_MAGNETIC', True))
    bp.att_error_form = int(att_error_form)
    bp.pd_integral_limit = float(getattr(C, 'PD_INTEGRAL_LIMIT', 0.5))
    bp.use_rw = bool(getattr(C, 'USE_RW', False))
    bp.rw_tau_max = float(getattr(C, 'RW_TAU_MAX', 0.1))
    bp.rw_momentum_max = float(getattr(C, 'RW_MOMENTUM_MAX', 0.1))
    bp.feedforward_mag = bool(getattr(C, 'FEEDFORWARD_MAG', False))
    bp.feedforward_analytic = bool(getattr(C, 'FEEDFORWARD_ANALYTIC', False))
    # Track-KPI entry gate (0 disables).  None falls back to the module
    # defaults so the optimizer CLI can set them once per process.
    if track_entry_gate_deg is None:
        track_entry_gate_deg = getattr(C, 'TRACK_ENTRY_GATE_DEG', 0.0)
    if track_entry_hold_s is None:
        track_entry_hold_s = getattr(C, 'TRACK_ENTRY_HOLD_S', 0.0)
    if track_entry_rate_tol is None:
        track_entry_rate_tol = getattr(C, 'TRACK_ENTRY_RATE_TOL', 0.0)
    bp.track_entry_gate_deg = float(track_entry_gate_deg)
    bp.track_entry_hold_s = float(track_entry_hold_s)
    bp.track_entry_rate_tol = float(track_entry_rate_tol)
    return bp, p


def threshold_cost(value, limit, weight=1.0, rate=1.0, cap=None):
    """Quadratic inside ``limit``, exponential outside (continuous at the boundary).

    ``value`` and ``limit`` are in the same units.  At ``value == limit`` both
    branches return ``weight``.  ``cap`` bounds the exponential branch: a
    grossly violated requirement must not produce a cost of 1e8, which would
    wreck the CMA-ES covariance update.
    """
    if not np.isfinite(value):
        return 0.0
    x = max(float(value), 0.0) / float(limit)
    if x <= 1.0:
        return float(weight) * x * x
    out = float(weight) * float(np.exp(float(rate) * (x - 1.0)))
    if cap is not None:
        out = min(out, float(cap))
    return out


def smooth_cost(res, run_index, weights=None):
    """Smoothness penalty [cost units] of one run.

    Smooth means *chatter-free*, not slow.  A peak-rate term is the wrong
    lever: slowing a slew keeps the star tracker blind (it gates on rate) for
    longer, so a peak-rate objective buys silence by handing the estimator a
    longer dead-reckoning window -- measured, it slowed the settle from 4.7 s
    to 120 s and the estimate got 4x worse.  The terms here are therefore

      * jerk   -- RMS of the second difference of the body rate (chatter),
      * time   -- the settle duration, so smoothness cannot be paid for with
                  a slower manoeuvre,
      * blind  -- fraction of the settle phase above the tracker rate limit,
                  so it cannot be paid for with a longer blind window,
      * switch -- thruster on/off transitions per second.

    All are quadratic *excesses* over design targets: free inside the target,
    steering above it.

    Targets live in core/config.py (SMOOTH_*), so a mission that needs faster
    manoeuvres can raise them without touching this file.
    """
    if weights is None:
        weights = {
            'jerk_settle': float(getattr(C, 'SMOOTH_W_JERK_SETTLE', 0.30)),
            'jerk_track': float(getattr(C, 'SMOOTH_W_JERK_TRACK', 0.20)),
            'time': float(getattr(C, 'SMOOTH_W_SETTLE_TIME', 0.25)),
            'blind': float(getattr(C, 'SMOOTH_W_BLIND', 0.15)),
            'switch': float(getattr(C, 'SMOOTH_W_SWITCH', 0.10)),
        }
    lim = {
        'jerk_settle': float(getattr(C, 'SMOOTH_JERK_SETTLE_DEG_S3', 100.0)),
        'jerk_track': float(getattr(C, 'SMOOTH_JERK_TRACK_DEG_S3', 8.0)),
        'time': float(getattr(C, 'SMOOTH_SETTLE_TIME_S', 6.0)),
        'blind': float(getattr(C, 'SMOOTH_BLIND_FRAC', 0.55)),
        'switch': float(getattr(C, 'SMOOTH_SWITCH_PER_S', 1.0)),
    }
    field = {
        'jerk_settle': 'ctrl_jerk_rms_settle_deg_s3',
        'jerk_track': 'ctrl_jerk_rms_track_deg_s3',
        'time': 'slew_settle',
        'blind': 'settle_blind_frac',
        'switch': 'thr_switch_per_s_settle',
    }

    def value(key):
        arr = res.get(field[key])
        if arr is None:
            return float('nan')
        a = np.asarray(arr, dtype=float)
        return float(a[run_index]) if run_index < a.size else float('nan')

    total = 0.0
    for key, w in weights.items():
        x = value(key)
        if not np.isfinite(x):
            continue
        r = max(x / max(lim[key], 1e-9) - 1.0, 0.0)
        total += w * r * r
    return float(total)


def reduce_costs(res, floor=False):
    """Apply the optimizer cost rule to a raw batch result.

    Hard requirements (a failed mission, the REQ-001 radius box, a track
    phase that was never reached) cost ``VIOLATION_COST``.  The score is the
    control cost: the pointing cone plus the residual rate.

    ``POINT_COST_MODE='ground'`` replaces the angle cone with the WGS84
    ground-distance p50 and p95 (``point_ground_p50_m`` and
    ``point_ground_p95_m``).  The objective is p50 <= 10 m and p95 <= 120 m;
    both are hard constraints and both terms enter the soft cost.

    ``floor=True`` is a diagnostic mode: a pointing violation no longer
    collapses to the flat ``VIOLATION_COST``; it scores
    ``final_rate + sum(metric/limit)`` so a search can see which candidate
    points *least badly*.  Use it to measure the controller floor under a
    scenario the requirements cannot meet; leave it False for production
    scoring.

    Returns ``(costs, run_data)`` where ``run_data`` carries the diagnostics
    that are reported but not optimised (fuel, box error, settle time).
    """
    final_rate = np.array(res['final_rate'], dtype=float)
    fuel = np.array(res['fuel_used'], dtype=float)
    box = np.array(res.get('box_max', res.get('orbit_err', np.zeros_like(final_rate))), dtype=float)
    # The cone metric depends on *which* target the mission points at: the
    # REQ's 0.2 deg Sun cone applies in Sun-pointing mode (point_mode 0), while
    # an Earth-target mission is judged on its pointing error to the ground
    # point.  Selecting on "does point_ang_rms exist" was wrong: the point KPIs
    # are computed in both modes, so Sun pointing silently scored a cone
    # violation and every candidate came back as VIOLATION_COST.
    point_mode = int(getattr(C, 'POINT_MODE', 0))
    cost_mode = str(getattr(C, 'POINT_COST_MODE', 'angle')).lower()
    ground = (cost_mode == 'ground' and point_mode == 1)
    p50 = p95 = None
    if ground:
        # Judge the ground controller on both the centre and the tail of the
        # WGS84 ground-error distribution.  The angle cone alone hid the
        # low-elevation tail; a p95-only ground cost then hid the median.
        p50_src = res.get('point_ground_p50_m', None)
        p95_src = res.get('point_ground_p95_m', None)
        if (p50_src is None or p95_src is None
                or len(np.asarray(p50_src)) != len(final_rate)
                or len(np.asarray(p95_src)) != len(final_rate)):
            raise RuntimeError('POINT_COST_MODE=ground needs point_ground_p50_m '
                               'and point_ground_p95_m from the C++ ground KPI '
                               '(point_mode=1)')
        p50 = np.asarray(p50_src, dtype=float)
        p95 = np.asarray(p95_src, dtype=float)
        # Keep cone/cone_limit as the p95 aliases for existing diagnostics.
        cone = p95
    else:
        cone_src = res.get('point_ang_rms', None)
        if cone_src is not None and len(np.asarray(cone_src)) == len(final_rate):
            cone = np.asarray(cone_src, dtype=float)      # error to the commanded target
        else:
            cone = np.array(res.get('track_ang_max', np.zeros_like(final_rate)), dtype=float)
    reached = np.array(res['reached_track'])
    failed = np.array(res['failed'])
    settle = np.array(res.get('slew_settle', np.zeros_like(final_rate)), dtype=float)
    box_limit = float(getattr(C, 'ORBIT_BOX_KM', 5.0))
    # The limit must match the target: the 0.2 deg Sun cone does not bound an
    # Earth-pointing mission, whose pointing error is a different requirement.
    if ground:
        p50_limit = float(getattr(C, 'EARTH_POINT_GROUND_P50_LIMIT_M', 10.0))
        cone_limit = float(getattr(C, 'EARTH_POINT_GROUND_LIMIT_M', 120.0))  # p95
    elif point_mode == 1:
        p50_limit = float('nan')
        cone_limit = float(getattr(C, 'EARTH_POINT_CONE_DEG', 1.0))
    else:
        p50_limit = float('nan')
        cone_limit = float(getattr(C, 'SUN_KEEP_IN_CONE_DEG', 0.2))
    box_w = float(getattr(C, 'COST_BOX_WEIGHT', 1.0))
    cone_w = float(getattr(C, 'COST_CONE_WEIGHT', 1.0))
    exp_rate = float(getattr(C, 'COST_EXP_RATE', 1.0))
    costs, run_data = [], []
    for i in range(len(final_rate)):
        t_settle = float(settle[i]) if i < settle.size else 0.0
        if not np.isfinite(t_settle) or t_settle <= 0.0:
            t_settle = 0.0
        box_cost = threshold_cost(box[i], box_limit, box_w, exp_rate, cap=VIOLATION_COST)
        if ground:
            p50_cost = threshold_cost(p50[i], p50_limit, cone_w, exp_rate,
                                      cap=VIOLATION_COST)
            p95_cost = threshold_cost(p95[i], cone_limit, cone_w, exp_rate,
                                      cap=VIOLATION_COST)
            cone_cost = p50_cost + p95_cost
            point_bad = (not np.isfinite(p50[i])) or (not np.isfinite(p95[i]))
            point_violation = (point_bad or p50[i] > p50_limit
                               or p95[i] > cone_limit)
            point_floor = (p50[i] / max(p50_limit, 1e-9)
                           + p95[i] / max(cone_limit, 1e-9))
            why_key = 'ground'
        else:
            p50_cost = 0.0
            p95_cost = 0.0
            cone_cost = threshold_cost(cone[i], cone_limit, cone_w, exp_rate,
                                       cap=VIOLATION_COST)
            point_violation = bool(np.isfinite(cone[i]) and cone[i] > cone_limit)
            point_floor = cone[i] / max(cone_limit, 1e-9)
            why_key = 'cone'
        # hard requirement violations
        box_violation = bool(np.isfinite(box[i]) and box[i] > box_limit)
        if failed[i] or not np.isfinite(final_rate[i]):
            cost = VIOLATION_COST
            why = 'failed'
        elif box_violation:
            cost = VIOLATION_COST
            why = 'box'
        elif point_violation:
            if floor:
                cost = float(final_rate[i]) + point_floor
                why = f'{why_key}_floor'
            else:
                cost = VIOLATION_COST
                why = why_key
        elif not reached[i]:
            cost = VIOLATION_COST
            why = 'not_reached'
        else:
            smooth = smooth_cost(res, i)
            cost = float(final_rate[i]) + cone_cost + smooth
            why = ''
        costs.append(cost)
        smooth = smooth_cost(res, i) if (not failed[i] and reached[i]) else float('nan')
        run_data.append({'fuel': float(fuel[i]), 'time': t_settle,
                         'box_km': float(box[i]),
                         'cone_deg': float(p95[i] if ground else cone[i]),
                         'ground_p50_m': float(p50[i]) if ground else float('nan'),
                         'ground_p95_m': float(p95[i]) if ground else float('nan'),
                         'point_cost_mode': cost_mode,
                         'point_cost_value': float(p95[i] if ground else cone[i]),
                         'point_p50_cost': float(p50_cost),
                         'point_p95_cost': float(p95_cost),
                         'box_cost': float(box_cost), 'cone_cost': float(cone_cost),
                         'smooth_cost': float(smooth) if np.isfinite(smooth) else 0.0,
                         'rate_max_settle': float(np.asarray(res.get('ctrl_rate_max_settle_deg_s', [np.nan]), float)[i])
                             if 'ctrl_rate_max_settle_deg_s' in res else float('nan'),
                         'accel_max_settle': float(np.asarray(res.get('ctrl_accel_max_settle_deg_s2', [np.nan]), float)[i])
                             if 'ctrl_accel_max_settle_deg_s2' in res else float('nan'),
                         'rate_max_track': float(np.asarray(res.get('ctrl_rate_max_track_deg_s', [np.nan]), float)[i])
                             if 'ctrl_rate_max_track_deg_s' in res else float('nan'),
                         'cost': float(cost), 'why': why})
    return np.array(costs, dtype=float), run_data


def evaluate(theta, N=5, seed=123, return_timing=False, estimator=None,
             full_dist=False, floor=False, att_error_form=0,
             track_entry_gate_deg=None, track_entry_hold_s=None,
             track_entry_rate_tol=None, point_error_mode=0):
    """Return (scalar cost, run_data) or (cost, run_data, timing) if requested."""
    bp, _ = build_batch_params(theta, disperse=True, timing=return_timing,
                               estimator=estimator, full_dist=full_dist,
                               att_error_form=att_error_form,
                               track_entry_gate_deg=track_entry_gate_deg,
                               track_entry_hold_s=track_entry_hold_s,
                               track_entry_rate_tol=track_entry_rate_tol,
                               point_error_mode=point_error_mode)
    res = sad_py.run_mission_batch(N, seed, bp)
    costs, run_data = reduce_costs(res, floor=floor)
    m = float(np.mean(costs))
    m = m if np.isfinite(m) else VIOLATION_COST
    if return_timing:
        return m, run_data, res.get('timing')
    return m, run_data
