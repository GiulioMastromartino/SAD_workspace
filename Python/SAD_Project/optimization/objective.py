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
                       track_entry_rate_tol=None):
    """Translate a parameter vector into a sad_py.BatchParams object.

    ``estimator=None`` takes the setting from the configuration; pass True or
    False to force the star-tracker + IMU estimator on or off.  The mission
    optimizer turns it off: the estimator is a telemetry observer (it does not
    feed the controller), and it costs 2.5x the plant runtime.

    ``full_dist=True`` swaps the default disturbance budget (gravity gradient
    only) for the PREFIRE-like five-source preset.  Off by default so every
    existing caller keeps the historical scenario.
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
    bp.disperse = disperse
    bp.star_tracker_model = 1 if getattr(C, 'STAR_TRACKER_MODEL', 'basilisk') == 'terma' else 0
    bp.imu_model = 1 if getattr(C, 'IMU_MODEL', 'basilisk') == 'safran' else 0
    bp.timing = timing
    bp.track_dt = C.TRACK_DT
    bp.settle_substeps = int(getattr(C, 'SETTLE_SUBSTEPS', 10))
    bp.settle_ctrl_decim = int(getattr(C, 'SETTLE_CTRL_DECIM', 10))
    # Score the real plant.  The embedded propagator costs the same per run
    # (one-off Taylor compilation aside) and is a different model.
    bp.track_embedded = False
    bp.track_sample_dt = 10.0
    bp.implicit_pd = bool(getattr(C, 'IMPLICIT_PD', True))
    bp.implicit_track_only = bool(getattr(C, 'IMPLICIT_TRACK_ONLY', False))
    bp.tau_max = float(getattr(C, 'ACS_TAU_MAX', 0.1))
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
    bp.att_error_form = int(att_error_form)
    bp.pd_integral_limit = float(getattr(C, 'PD_INTEGRAL_LIMIT', 0.5))
    bp.use_rw = bool(getattr(C, 'USE_RW', False))
    bp.rw_tau_max = float(getattr(C, 'RW_TAU_MAX', 0.1))
    bp.rw_momentum_max = float(getattr(C, 'RW_MOMENTUM_MAX', 0.1))
    bp.feedforward_mag = bool(getattr(C, 'FEEDFORWARD_MAG', False))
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


def reduce_costs(res, floor=False):
    """Apply the optimizer cost rule to a raw batch result.

    Hard requirements (a failed mission, the REQ-001 radius box, a track
    phase that was never reached) cost ``VIOLATION_COST``.  The score is the
    control cost: the pointing cone plus the residual rate.

    ``floor=True`` is a diagnostic mode: a cone violation no longer collapses
    to the flat ``VIOLATION_COST``; it scores ``final_rate + cone/cone_limit``
    so a search can see which candidate points *least badly*.  Use it to
    measure the controller floor under a scenario the requirements cannot
    meet; leave it False for production scoring.

    Returns ``(costs, run_data)`` where ``run_data`` carries the diagnostics
    that are reported but not optimised (fuel, box error, settle time).
    """
    final_rate = np.array(res['final_rate'], dtype=float)
    fuel = np.array(res['fuel_used'], dtype=float)
    box = np.array(res.get('box_max', res.get('orbit_err', np.zeros_like(final_rate))), dtype=float)
    cone = np.array(res.get('track_ang_max', np.zeros_like(final_rate)), dtype=float)
    reached = np.array(res['reached_track'])
    failed = np.array(res['failed'])
    settle = np.array(res.get('slew_settle', np.zeros_like(final_rate)), dtype=float)
    box_limit = float(getattr(C, 'ORBIT_BOX_KM', 5.0))
    cone_limit = float(getattr(C, 'SUN_KEEP_IN_CONE_DEG', 15.0))
    box_w = float(getattr(C, 'COST_BOX_WEIGHT', 1.0))
    cone_w = float(getattr(C, 'COST_CONE_WEIGHT', 1.0))
    exp_rate = float(getattr(C, 'COST_EXP_RATE', 1.0))
    costs, run_data = [], []
    for i in range(len(final_rate)):
        t_settle = float(settle[i]) if i < settle.size else 0.0
        if not np.isfinite(t_settle) or t_settle <= 0.0:
            t_settle = 0.0
        box_cost = threshold_cost(box[i], box_limit, box_w, exp_rate, cap=VIOLATION_COST)
        cone_cost = threshold_cost(cone[i], cone_limit, cone_w, exp_rate, cap=VIOLATION_COST)
        # hard requirement violations
        box_violation = bool(np.isfinite(box[i]) and box[i] > box_limit)
        cone_violation = bool(np.isfinite(cone[i]) and cone[i] > cone_limit)
        if failed[i] or not np.isfinite(final_rate[i]):
            cost = VIOLATION_COST
            why = 'failed'
        elif box_violation:
            cost = VIOLATION_COST
            why = 'box'
        elif cone_violation:
            if floor:
                cost = float(final_rate[i]) + cone[i] / max(cone_limit, 1e-9)
                why = 'cone_floor'
            else:
                cost = VIOLATION_COST
                why = 'cone'
        elif not reached[i]:
            cost = VIOLATION_COST
            why = 'not_reached'
        else:
            cost = float(final_rate[i]) + cone_cost
            why = ''
        costs.append(cost)
        run_data.append({'fuel': float(fuel[i]), 'time': t_settle,
                         'box_km': float(box[i]), 'cone_deg': float(cone[i]),
                         'box_cost': float(box_cost), 'cone_cost': float(cone_cost),
                         'cost': float(cost), 'why': why})
    return np.array(costs, dtype=float), run_data


def evaluate(theta, N=5, seed=123, return_timing=False, estimator=None,
             full_dist=False, floor=False, att_error_form=0,
             track_entry_gate_deg=None, track_entry_hold_s=None,
             track_entry_rate_tol=None):
    """Return (scalar cost, run_data) or (cost, run_data, timing) if requested."""
    bp, _ = build_batch_params(theta, disperse=True, timing=return_timing,
                               estimator=estimator, full_dist=full_dist,
                               att_error_form=att_error_form,
                               track_entry_gate_deg=track_entry_gate_deg,
                               track_entry_hold_s=track_entry_hold_s,
                               track_entry_rate_tol=track_entry_rate_tol)
    res = sad_py.run_mission_batch(N, seed, bp)
    costs, run_data = reduce_costs(res, floor=floor)
    m = float(np.mean(costs))
    m = m if np.isfinite(m) else VIOLATION_COST
    if return_timing:
        return m, run_data, res.get('timing')
    return m, run_data
