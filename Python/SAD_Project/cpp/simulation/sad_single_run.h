#pragma once
// sad::SingleRun — the one-simulation kernel.
//
// This is the loop that the batch driver, the pytest suite and the Simulink
// S-function all execute.  It exists so that "one mission, one clock" has a
// single implementation: anything that calls it gets the same numbers.
//
// Contract (see Matlab/contract/BLOCKS.md):
//   * no I/O, no globals, no wall-clock timing, no dispersion
//   * deterministic: the same spec always produces the same trajectory
//   * one instance owns all of its state, including its RNG stream
//   * the plant integrator is pluggable (RK4 by default, Heyoka offline)
//
// Step order, which must not be reordered:
//   sun -> star tracker -> sequencer -> quat-PD -> torque clip
//       -> allocation -> thruster -> plant advance -> telemetry

#include "sad_types.h"
#include "sad_dynamics.h"
#include "sad_disturbance.h"
#include "sad_actuator_thruster.h"
#include "sad_sensor_startracker.h"
#include "sad_sensor_terma_startracker.h"
#include "sad_sensor_catalogue_startracker.h"
#include "sad_filter_bank.h"
#include "sad_sensor_safran_imu.h"
#include "sad_env_sun.h"
#include "sad_controller_quat_pd.h"
#include "sad_controller_lab_detumble.h"
#include "sad_controller_lab_pointing.h"
#include "sad_mission_sequencer.h"
#include "sad_orbit_hold.h"
#include "sad_sensor_imu.h"
#include "sad_att_ukf.h"
#include "sad_qraukf.h"

#include <array>
#include <cmath>
#include <cstdint>
#include <deque>
#include <functional>
#include <string>
#include <utility>

namespace sad {

// Ground-pointing Jacobian and per-axis error in the target's local tangent
// frame.  Axes: e_cross = normal x in-plane, e_inplane = projection of the
// target line of sight on the local tangent plane.
struct GroundPointing {
    bool valid = false;
    Vec3 hit_ecef = Vec3::Zero();
    Vec3 normal_ecef = Vec3::Zero();
    Vec3 cross_axis_eci = Vec3::Zero();
    Vec3 inplane_axis_eci = Vec3::Zero();
    double range_m = 0.0;
    double angle_rad = 0.0;
    double ground_cross_m = 0.0;
    double ground_inplane_m = 0.0;
    double ground_distance_m = 0.0;
    // d(ground cross/in-plane)/d(theta inertial), 2x3.
    double J[2][3] = {{0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}};
};

// Evaluate the WGS84 intercept, per-axis ground error and Jacobian.  floor_deg
// clips the 1/sin(elevation) denominator; 0 disables the clip.
GroundPointing ground_pointing_eci(double t, const Vec3& r_eci,
                                   const Vec3& dir_eci, double lon_deg,
                                   double lat_deg, double floor_deg);

// Task-space rotation command: delta_theta = J^T (J J^T + lambda I)^-1 K e.
// e is the desired ground correction in the target cross/in-plane axes [m];
// lambda_rel is the Tikhonov multiplier times half the trace(J J^T).
Vec3 task_ground_rotation(const double J[2][3], double e_cross_m,
                          double e_inplane_m, double lambda_rel,
                          double k_cross, double k_inplane);

// ---------------------------------------------------------------------------
// Pluggable plant integrator.  The default RK4 path is what Simulink uses;
// the offline batch may substitute Heyoka without changing the loop.
// ---------------------------------------------------------------------------
struct PlantIntegrator {
    virtual ~PlantIntegrator() = default;
    virtual void reset(const DynamicsState& s) = 0;
    virtual void step(const DynamicsInput& u, DynamicsState& s,
                      DynamicsOutput& y, double dt) = 0;
};

struct Rk4Integrator final : PlantIntegrator {
    void reset(const DynamicsState&) override {}
    void step(const DynamicsInput& u, DynamicsState& s,
              DynamicsOutput& y, double dt) override {
        dynamics_step(u, s, y, dt);
    }
};

// ---------------------------------------------------------------------------
// Scenario.  Everything a single run needs, and nothing else.
// ---------------------------------------------------------------------------
struct ScenarioSpec {
    // orbit
    double R_orbit = 6978137.0;
    double mu      = 3.986004418e14;

    // spacecraft
    double mass          = 8.0;
    Mat3   inertia       = Mat3::Identity();
    Vec4   q0            = Vec4(0, 0, 0, 1);
    Vec3   w0            = Vec3::Zero();
    // Initial orbital state.  A zero vector means "nominal circular orbit at
    // R_orbit", which is what the Simulink block uses; the batch sets them
    // explicitly when it disperses the injection state.
    Vec3   r0            = Vec3::Zero();
    Vec3   v0            = Vec3::Zero();
    // Legacy master switch for the gravity-gradient term.  The plant now
    // delegates every disturbance torque to `disturbance`; this flag is
    // folded into disturbance.gravity_gradient.enabled at init() so older
    // callers (batch, tests, S-function wrappers) keep their meaning.
    bool   gravity_gradient = true;
    // The full five-source attitude disturbance budget.  Gravity gradient is
    // on by default; the PREFIRE-like preset enables all five (see
    // sad_disturbance_config.h).
    DisturbanceParams disturbance;

    // control
    QuatPDParams pd;
    double tau_max = 0.1;

    // actuators
    ThrusterParams thrusters;
    // 0 pseudo-inverse (legacy, half authority), 1 direct torque,
    // 2 smooth pair allocator, 3 L1 block allocator (production)
    int  thruster_mode = 3;
    bool cached_alloc  = true;

    // orbit radius hold (REQ-001 option b): gives the thrusters a translation
    // duty so the radius requirement can be enforced in flight
    double phase_semimajor_offset_m = 0.0;
    double phase_start_s = 0.0;
    double phase_end_s = 0.0;
    OrbitHoldParams orbit_hold;

    // attitude filter bank (Lab 2 Task 6 architecture applied to the
    // estimator): n_total = 1 is today's single filter; n_total > 1 adds
    // extra members scheduled on |omega| and the age of the last fused frame
    FilterBankParams bank;

    // sensors
    StarTrackerParams star;
    // 0 = Basilisk (simple), 1 = Terma T1 (rotation error), 2 = catalogue
    // (pseudo-realistic: star vectors + Wahba, like the course Simulink model)
    // Thruster set.  0 = the validated 0.5 N block (sized by the detumble and
    // by nothing else: the track-phase demand is 3-8 mN m at p99.9, i.e. 2 % of
    // the authority, so every pulse is coarse relative to what the control law
    // asks for).  1 = 50 mN, 2 = 20 mN, same 12-jet geometry and allocator, so
    // only the impulse bit and the authority scale change.
    int thruster_preset = 0;
    int star_tracker_model = 0;
    // Geometry/noise of model 2 (catalogue).  The fields that overlap the
    // Simulink ABI (sigma, rate_cap, dropout, acq/failure) are filled from the
    // spec below; the catalogue-only numbers keep the lab defaults.
    CatalogueStarTrackerParams catalogue_star;
    // Terma T1 star tracker acquisition/failure model (mirrors
    // TermaStarTrackerParams; 0 = disabled).
    double st_acq_rate          = 0.0;  // acquisition rate [Hz]
    double st_acq_rate_sigma    = 0.0;  // acquisition interval jitter [s], 3-sigma
    // DIAGNOSTIC: re-initialise the estimator at this mission time [s].  0 = off.
    // Used to separate "the filter has converged" from "the geometry changed" when
    // comparing the two passes: a cold filter at the second pass must lose the
    // converged state, the adapted R and the bias estimate.
    double est_reset_t_s        = 0.0;
    // The star tracker's measurement bias is real hardware (up to 10" per axis)
    // and the QRAUKF now estimates it as a filter state; no external observer is
    // needed (an innovation integrator is a structural no-op here, see
    // docs/ST_BIAS_STATE_PLAN.md).
    double st_failure_rate      = 0.0;  // failure hazard [1/s]
    double st_reacq_time        = 0.0;  // reacquisition time [s]
    double st_reacq_time_sigma  = 0.0;  // reacquisition time jitter [s], 3-sigma
    bool record_history = false;
    bool record_torque_diag = false;  // offline-only plant/model comparison
    // DIAGNOSTIC: record the filter's innovation, the R it used and the
    // innovation covariance S per fused sample (3+3+9 doubles per sample),
    // off by default -- it is only for the R-adaptation analysis.
    bool record_filter_diag = false;
    // DIAGNOSTIC: white attitude noise (1-sigma per axis, deg) injected
    // into the attitude the controller sees, with no filter involved:
    // isolates the loop's transfer from estimate error to pointing.
    double ctrl_noise_sigma_deg = 0.0;
    // DIAGNOSTIC: white rate noise on the D input [deg/s per axis].
    // The slope of pointing vs this sigma is compared with the measured
    // IMU rate error to separate noise amplification from an epoch/frame bug.
    double ctrl_rate_noise_sigma_deg_s = 0.0;
    // DIAGNOSTIC: lead the commanded reference by N control steps along the
    // analytic target LOS rate (omega_ref).  The guidance evaluates the
    // target at the start of the interval while the pointing is scored at
    // the end; 1 removes that one-step phase lag.
    int ctrl_lead_ref_steps = 0;
    // DIAGNOSTIC: shift the published estimate by N control steps along the
    // body rate before the controller consumes it (+1 = propagate forward).
    // Isolates the epoch of the hand-off from the filter itself.
    Vec3 ctrl_st_common_bias = Vec3::Zero();
    double ctrl_st_common_bias_epoch_s = 0.0;
    Vec3 ctrl_st_common_bias_second = Vec3::Zero();
    double ctrl_st_common_bias_second_epoch_s = 0.0;
    int ctrl_est_shift_steps = 0;
    // DIAGNOSTIC: fractional control-step delay on the D rate (epoch test).
    // 0.5 = the average of the current and previous rate (a half-step hold).
    double ctrl_rate_delay_steps = 0.0;
    // DIAGNOSTIC: half-step extrapolation of the D rate, w + e*(w - w_prev).
    // 0.5 cancels an interval-averaged (dt/2) rate; the derivative adds noise.
    double ctrl_rate_extrap_steps = 0.0;
    IMUParams imu;
    int imu_model = 0; // 0 = Basilisk-style, 1 = Safran STIM277H
    // Pointing target mode: 0 = sun (default), 1 = Earth (nadir/target).
    int point_mode = 0;
    bool earth_pointing_zenith = false;
    double earth_target_lon_deg = 0.0;
    double earth_target_lat_deg = 0.0;
    // Track pointing-error KPI (point_mode == 1 only):
    //   * the visible-window error is accumulated while the ground target is
    //     above the local horizon;
    //   * the cone subset keeps only the samples inside `point_cone_deg`
    //     (the 15 deg requirement half-cone, SUN_KEEP_IN_CONE_DEG).
    // `point_hold_nadir` holds nadir while the target is occluded, instead of
    // commanding the spacecraft through the Earth (which would demand a
    // > 0.1 rad/s slew, above the star-tracker rate cap).
    double point_cone_deg = 15.0;
    // Ground-distance check gate [deg].  Usually 1 deg: within that cone the
    // WGS84 intercept is well-conditioned; outside it the ground radius runs
    // to the horizon.
    double point_ground_cone_deg = 1.0;
    // 0 = PID on the boresight angle (legacy), 1 = PID on the ground-distance
    // Jacobian: the attitude error is scaled by J/J0, J = ground_m/angle_rad.
    int point_error_mode = 0;    // 3 = ground-error correction, 4 = rotating valley, 5 = geometry lead, 6 = PID rollout, 7 = distance-weighted rollout
    double ground_outer_gain = 0.35;
    double ground_prediction_s = 1.6;
    double ground_pass2_weight = 1.0;
    double ground_requirement_m = 0.0;  // positive enables per-orbit coverage and r95
    // Cascade mode 2: outer angle PID produces a ground-distance setpoint
    // d_ref; the inner distance loop maps the residual to an equivalent
    // attitude error, and the track quat-PD supplies the torque.  Gains are
    // intentionally separate from the single-loop angle/distance gains.
    double cascade_outer_K = 3.0;
    double cascade_outer_P = 0.0;
    double cascade_outer_Ki = 0.0;
    // Per-axis LOS KPI (Phase 1), default off so the baseline is unchanged.
    bool point_axis_kpi = false;
    double point_axis_floor_deg = 1.0;  // clip 1/sin(el) denominator
    // Phase 3 task-space controller, default off.  0 = legacy scalar PID.
    bool lab10_detumble = false;
    bool lab10_pointing = false;
    int point_controller = 0;  // 0 = PID, 1 = task PD, 2 = direct intercept, 3 = direct with low-elevation control
    double intercept_horizon_s = 1.0;
    double intercept_capture_m = 25.0;
    double intercept_low_horizon_s = 0.5;
    double intercept_low_capture_m = 10.0;
    double intercept_torque_fraction = 0.25;
    double point_task_lambda = 1e-6;   // relative Tikhonov multiplier
    double point_task_floor_deg = 1.0; // ground Jacobian 1/sin floor
    double point_task_kp_cross = 0.5;  // torque/rad, target cross axis
    double point_task_kp_inplane = 0.5;
    double point_task_kd_cross = 2.0;
    double point_task_kd_inplane = 2.0;
    double point_task_ki_cross = 0.0;
    double point_task_ki_inplane = 0.0;
    // Phase 3 v2: LOS-frame gain matrix on the existing quaternion error.
    // Equal gains (1,1) bypass the transform and reproduce the baseline.
    int point_controller_v2 = 0;
    double point_los_gain_cross = 1.0;
    double point_los_gain_inplane = 1.0;
    // Identity diagnostic: overwrite the plant attitude with the guidance
    // reference at the end of every track step, then score the ground KPI.
    bool identity_attitude = false;
    bool   point_hold_nadir = true;
    // When the ground target is occluded, keep the *last valid line of sight*
    // instead of falling back to nadir.  The command then does not step at the
    // occlusion (the step is what produces the pointing jump and the estimator
    // transient); it only steps when the target reappears, which the target
    // blend smooths.  Takes precedence over point_hold_nadir.
    bool   point_hold_los = false;
    // Predictive hand-over: start the slew towards the ground target this many
    // seconds *before* it rises, using a straight-line propagation of the orbit
    // (r + v*tau, the Earth rotation over tau is a fraction of a degree).  Without
    // it, holding nadir through the occultation leaves a 50-64 deg step at the
    // rise, and the guidance blend then spends tens of seconds covering it --
    // exactly the first part of the pass.
    double point_lead_s = 0.0;
    // Second-pass (second half of the track) lead.  -1 keeps point_lead_s, so
    // the default behaviour is unchanged.  The passes need different leads:
    // pass 1 is better with a short lead, pass 2 with a long one.
    double point_lead2_s = -1.0;
    // Bound the hand-over *duration*: the blend rate is raised, for large steps
    // only, to angle / point_blend_settle_s.  A 1 deg/s blend alone needs 64 s to
    // cover the 64 deg nadir -> ground-point step, which is most of a pass.
    // 0 disables (the blend rate alone applies).
    double point_blend_settle_s = 0.0;
    // ---- roll about the target line of sight ---------------------------
    // The payload only constrains where body +X points; the roll is free.  The
    // star tracker's boresight therefore sweeps a cone of half-angle equal to
    // its mount cant around +X, and the roll can be chosen to keep it off the
    // Earth's limb: at the pass-2 outage the canted face sits 3 deg above the
    // limb, inside the 30 deg keep-out, and rolling about +X brings it back.
    // Enabled by `point_roll_avoid`; the bias is rate limited and clamped.
    bool   point_roll_avoid = false;
    double point_roll_max_deg = 40.0;      // |bias| clamp [deg]
    double point_roll_rate_deg_s = 0.5;    // bias slew limit [deg/s]
    double point_roll_margin_deg = 5.0;    // clearance wanted above the keep-out
    // Unwinding the bias is asymmetric: engaging must be quick (the keep-out is
    // arriving), releasing has the whole coast to complete and a fast unwind
    // costs a ~1 s estimator lag at 2 deg/s -- 2 deg of error, which is larger
    // than the fused pair's entire floor.  <= 0 means "same as the engage rate".
    double point_roll_release_deg_s = 0.0;
    // Manoeuvre budget: how many bias engagements the roll law may make, and
    // the dwell between them.  0 = unlimited / no dwell (the old continuous
    // greedy law).  The optimiser trades the gap these buy against propellant.
    int    point_roll_n = 0;
    double point_roll_dwell_s = 0.0;
    bool   point_raw_kpi = true;      // also report the error to the raw target
    // star-tracker + IMU attitude estimator (scaled UKF, Basilisk-style
    // parameterisation).  Disabled by default: it is a sensor chain, not part
    // of the control loop.
    AttUkfParams att_ukf;
    // The QRAUKF alternative (QRAUKF-001).  It is a separate filter, selected
    // by setting `enabled` here; when enabled it replaces att_ukf in the
    // sensor chain.  The two share the same input/output contract, so the
    // batch and the telemetry do not care which one is running.
    QraUkfParams qraukf;
    // DIAGNOSTIC: seed q and the per-head tracker biases from the drawn truth
    // at this mission time [s]; 0 = off.  See BatchParams for the intent.
    double qraukf_seed_truth_t_s = 0.0;
    double qraukf_seed_truth_t2_s = 0.0;   // second calibration epoch
    // ---- truth-free calibration maneuver ---------------------------------
    // A closed three-axis attitude block flown through the guidance reference
    // in the track phase.  From the nadir attitude captured at `t0`, hold
    // `hold_s`, then slew 90 deg about +x, -y, +z, -z, +y, -x (each over
    // `slew_s`, smoothstep rate profile), with a `hold_s` still hold between
    // slews and one at the end: 570 s for the defaults.  The estimator sees
    // only the star tracker and the gyro; the command is built from the
    // captured reference attitude and the sequence, never from truth.
    // 0 = off (production default).  A second, independent block can be
    // scheduled with `maneuver_t2_s` (e.g. 6840 s, ending 7410 s before the
    // second pass); each block captures its own start attitude.
    double maneuver_t0_s = 0.0;
    double maneuver_t2_s = 0.0;
    std::vector<double> inertia_coast_start_s;  // 2 s excitation, then 10 s torque-free coast
    std::vector<double> maneuver_starts_s;
    std::vector<double> common_bias_update_epochs_s;
    std::vector<Vec3> common_bias_updates;
    double maneuver_hold_s = 30.0;         // still hold between slews [s]
    double maneuver_slew_s = 60.0;         // per 90 deg slew [s]
    std::array<int, 3> maneuver_axes{{1, -2, 3}}; // signed body axes, then reversed
    double maneuver_angle_deg = 90.0;      // slew size [deg]
    // The estimator's rate source.  With RateSource::Actuator there is *no
    // IMU* in the loop: the star tracker is the only sensor and the rate
    // comes from the control output (the commanded body torque) propagated
    // through the rigid-body model.  The filter is told the *commanded*
    // torque, not the applied one, so the difference between them is a model
    // error the filter has to absorb.
    // (The flag lives in AttUkfParams::rate_source; this comment is here so
    // the scenario carries the reference.)
    // Run the estimator only in the track phase.  During detumble/slew the
    // closed loop runs at ~9 rad/s with dt=0.1 s, so the rate-only process
    // model is the dominant error (3-12 mrad against the tracker's 0.17 mrad)
    // and the star tracker is invalid anyway (its rate cap is 0.1 rad/s).
    // Running the filter there corrupts the state and it does not recover.
    bool   est_track_only = true;
    // When true, the controller uses the estimator's q_hat instead of the
    // true state.  Requires att_ukf or est_qraukf to be enabled.
    bool   ctrl_use_est = false;
    // When true, predict q_hat forward by one step before the controller
    // (proper LQG ordering, replaces the 1-step delay).
    // Predict the *truth* state one step ahead before the PD uses it -- the same
    // ordering the estimate path applies with ctrl_predict.  Off by default so the
    // production truth loop keeps its published behaviour; switched on, it removes
    // the one-step zero-order hold and makes the truth loop a fair control floor
    // against the estimate loop.
    bool   ctrl_predict_truth = false;
    // One-step prediction of q_hat at the controller hand-off.  DEFAULT OFF:
    // the estimate aligns with the control epoch (shift 0), so the prediction
    // is a one-step lead unless the reference is evaluated at the same epoch.
    // Left on silently it cost 132-168" in the pointing; see R_ADAPT_PROPOSAL
    // 8.10.  In flight, enable it only together with a matching reference lead.
    bool   ctrl_predict = false;
    bool   ctrl_predict_true_rate = false;  // DIAGNOSTIC: predict with the true rate
    bool   ctrl_use_imu_rate = false;       // DIAGNOSTIC: D on the IMU rate
    // Proper LQG ordering: run filter predict+measure before controller.
    bool   lqg_ordering = false;
    // When true, the controller uses the estimator's omega_hat for rate.
    double est_primary_sigma_scale = 1.0; // assumed tracker noise, not sensor noise
    bool   est_command_midpoint = false;  // use commanded torque and nominal inertia for IMU propagation
    Vec3 est_command_torque_gain = Vec3::Ones();
    double est_command_torque_gain_epoch_s = 0.0;
    double est_disturbance_observer_tau_s = 0.0;  // 0 disables the gyro residual observer
    double est_disturbance_observer_epoch_s = 0.0;
    bool est_disturbance_observer_rate = false;
    bool est_disturbance_observer_attitude = true;
    bool est_rigid_body_midpoint = false;
    bool ctrl_disturbance_rejection = false;
    bool diagnostic_truth_net_torque = false;  // simulator oracle only
    double ctrl_disturbance_rejection_gain = 1.0;
    bool   ctrl_use_est_rate = false;
    double ctrl_attitude_window_s = 0.0;  // 0 publishes the raw QRAUKF attitude
    bool ctrl_attitude_tracker_fit = false;
    double tracker_fit_pair_sigma_arcsec = 6.5;
    double tracker_fit_drift_sigma_arcsec_s = 0.;
    bool ctrl_attitude_window_rate = false;  // differentiate the transported mean correction
    bool ctrl_attitude_window_linear = false;  // fit transport drift at the current epoch
    double ctrl_transport_rate_tau_s = 0.;
    double ctrl_attitude_weight_tau_s = 0.;  // 0 uses uniform window weights
    // Magnetic-torque feedforward: subtract the expected magnetic torque from
    // the controller command before actuation.
    bool   feedforward_mag = false;
    // Analytic feedforward: tau_ff = I*alpha_ref + omega_ref x I*omega_ref
    // computed from the analytically known target LOS trajectory.
    bool   feedforward_analytic = false;
    // Reaction-wheel actuator (behind a flag): when true, the commanded torque
    // is applied by a simple 3-axis wheel bank instead of the thrusters.
    bool   use_rw = false;
    double rw_tau_max = 0.1;       // per-axis torque limit [Nm]
    double rw_momentum_max = 0.1;  // per-axis momentum limit [Nms]
    // Diagnostic: delay the controller's q_current by one step
    bool   ctrl_delay = false;
    // Decimate the star-tracker + IMU + UKF chain to the control rate
    // (every ctrl_decim-th plant sub-step) instead of running it at the
    // plant rate.  Behaviour change: est_* KPIs differ; mission KPIs
    // (fuel, final_rate, box_max, ...) are unaffected because the
    // controller uses the true state, not q_hat.
    bool   est_decimate = false;
    // DIAGNOSTIC: feed the filter the true body rate (ideal gyro).
    bool   est_ideal_rate = false;
    unsigned seed = 12345;

    // environment
    SunParams sun;
    // mission
    MissionParams mission;
    Vec4 q_slew = Vec4(0, 0, std::sin(3.141592653589793 / 4.0),
                             std::cos(3.141592653589793 / 4.0));
    // Track-KPI entry gate (diagnostic).  The pointing-cone KPI starts
    // accumulating only after the true sun-pointing angle has stayed at or
    // below `track_entry_gate_deg` for `track_entry_hold_s` continuous
    // seconds.  This separates the track-acquisition transient from the
    // settled pointing performance.  Zero disables the gate, so the legacy
    // KPI is unchanged.
    double track_entry_gate_deg = 0.0;
    double track_entry_hold_s   = 0.0;
    // Optional rate condition for the gate [rad/s].  Zero ignores the rate.
    double track_entry_rate_tol = 0.0;

    // Rate limit on the *reference* attitude in track [rad/s].  The commanded
    // target steps when the ground point becomes visible or is occluded (it
    // switches to nadir), which asks the controller for ~45 deg/s in one
    // control interval: the star tracker gates on rate, the attitude filter
    // samples the gyro once per interval and therefore loses ~13 deg, and the
    // structure sees the whole step.  Limiting the reference speed turns that
    // into an ordinary slew.  0 = off (the lab/ABI default, bit-identical).
    double track_ref_rate_max = 0.0;
    // Guidance blend of the commanded target [rad/s].  The target direction
    // steps when the ground point is occluded and the command falls back to
    // nadir; that step *is* the pointing jump (and the estimator's transient).
    // Slew the target direction at this rate instead, so the reference is a
    // continuous trajectory.  0 = off (lab/ABI default, bit-identical).
    double point_blend_rate = 0.0;
    // Retarget look-ahead.  The controller runs before the plant, so when it
    // commands a torque that will change the body rate above this threshold
    // inside the current control interval, the plant/sensors/filter are refined
    // to dt_settle for that interval.  Without it the gyro is sampled once at
    // the start of the ramp and the estimate lags by |Dw|*dt (a 25 deg/s
    // retarget inside a 1 s track step).  0 disables; inert when
    // dt_track <= 1.5*dt_settle.
    double track_fine_rate = 0.0;   // 0 = off; see the note in the header
    // Manoeuvre gate for the filter's mean-rate prediction: when the commanded
    // torque changes the body rate by more than this inside one control
    // interval, the predict uses w + 0.5*J^-1*tau*dt (the interval's mean rate)
    // instead of the start rate.  0 disables.
    // Measured 2026-11: the gated mean-rate predict does not change the mission
    // metric in this configuration (it fixes the local retarget lag but the
    // episodes are then re-shaped elsewhere), so it ships off.  Keep it for
    // experiments only.
    double est_torque_midpoint_rate = 0.0;
    // Fuse the frame at the epoch it was taken, then propagate: the measurement
    // is sampled at the start of the interval while the state is carried at the
    // end of it, and at the 0.06 deg/s track rate that one-step age is ~230",
    // twice the frame noise, which no amount of averaging can remove.
    bool est_update_then_predict = false;

    // TESTING ONLY (default off): a second catalogue tracker mounted
    // independently, fused by selection (the valid frame with the smaller
    // reported sigma wins).  Used to answer "what would a second head buy"
    // without touching the production configuration.
    int    st_secondary = 0;
    double st2_mount_cant_deg = 90.0;
    double st2_mount_azim_deg = 180.0;

    // timing
    double dt_settle     = 0.1;   // detumble + slew *control* interval [s]
    double dt_track      = 1.0;   // track step [s]
    // The settle phase is integrated (and sensed) faster than the control
    // loop.  The attitude loop runs at 8-13 rad/s, which at dt=0.1 s is
    // 0.8-1.3 rad of phase advance per sample: RK4 barely resolves it and
    // the star tracker cannot be sampled fast enough for the attitude filter
    // to be sensor-limited.  The plant (and the sensor chain) therefore run
    // at dt_settle / settle_substeps while the controller keeps the control
    // interval dt_settle.
    //
    //   settle_substeps    plant sub-steps per control interval (10 -> 100 Hz)
    //   settle_ctrl_decim  plant sub-steps between control updates
    //                      (10 -> the control stays at 10 Hz;
    //                       1 -> the control runs at the plant rate)
    int    settle_substeps   = 10;
    int    settle_ctrl_decim = 10;
    double t_settle_budget = 300.0;
    double t_track       = 0.0;   // 0 => two orbital periods
    double t_timeout_extra = 60.0;
    int    max_steps     = 0;     // 0 => unlimited

    // Stop as soon as the Track phase begins, without stepping it.  Used by the
    // offline embedded propagator, which replaces the whole track phase.
    bool   stop_at_track_start = false;
};

// ---------------------------------------------------------------------------
// Runtime inputs from the outside world (Simulink ports, a test, a controller
// in the loop).  Zero/disabled is the default, so a run with no inputs is
// bit-identical to the offline batch.
// ---------------------------------------------------------------------------
struct ExternalInput {
    Vec3 force_b        = Vec3::Zero();   // added to the plant, body frame [N]
    Vec3 torque_b       = Vec3::Zero();   // added to the plant, body frame [N m]
    Vec4 q_cmd          = Vec4(0, 0, 0, 1);
    bool q_cmd_enable   = false;          // replace the sequencer reference
};

// ---------------------------------------------------------------------------
// Live environment provider: defined next to DisturbanceInput in
// sad_disturbance.h (rho from NRLMSISE-00/JB2008, b_field_i from IGRF-13,
// solar_flux, eclipse, ...).  It is a runtime input, not configuration: not
// part of config_hash(), not serialised by save()/restore(), and preserved by
// reset().  Install it before the first step; the batch installs one per run.
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Per-step telemetry: exactly the information the ABI exposes.
// ---------------------------------------------------------------------------
struct RunTelemetry {
    double t = 0.0;
    Vec3   r = Vec3::Zero();
    Vec3   v = Vec3::Zero();
    Vec4   q = Vec4(0, 0, 0, 1);
    Vec3   w = Vec3::Zero();
    double fuel_kg      = 0.0;
    // attitude estimate of the star-tracker + IMU filter (EST-001)
    Vec4   est_q_hat    = Vec4(0, 0, 0, 1);
    double est_att_err_deg = 0.0;   // |q_true - q_hat| [deg]
    bool   est_valid    = false;    // the filter has an estimate
    int    phase        = 0;
    double sun_ang_deg  = 0.0;
    double att_err_deg  = 0.0;
    // angle between the boresight (body +X) and the commanded track target
    // [deg].  For point_mode 1 this is the Earth ground point (or nadir while
    // it is occluded); `point_target_vis` says whether the ground target is
    // above the local horizon.
    double point_ang_deg = 0.0;
    bool   point_target_vis = false;
    Vec3   tau_cmd_b    = Vec3::Zero();
    double tau_mag      = 0.0;
    std::array<double, kMaxThrusters> thr{};
};

// ---------------------------------------------------------------------------
// End-of-run aggregates, computed incrementally (no trajectory storage).
// ---------------------------------------------------------------------------
struct RunSummary {
    double final_rate      = 0.0;
    double fuel_used       = 0.0;
    double detumble_settle = 0.0;
    double slew_settle     = 0.0;
    double track_ang_mean  = 0.0;
    double track_ang_max   = 0.0;
    // Pointing error of the boresight (body +X) against the *commanded track
    // target*: the Sun in point_mode 0, the Earth ground point in point_mode 1.
    // Only samples where the ground target is visible above the local horizon
    // are accumulated (point_mode 1); the cone subset keeps the samples whose
    // error is inside `point_cone_deg`.  NaN when there is nothing to report.
    double point_ang_rms_deg   = std::nan("1");
    double point_ang_mean_deg  = std::nan("1");
    double point_ang_max_deg   = std::nan("1");
    // Pointing error to the *raw* target (before any guidance blend).  With a
    // blend the commanded reference is smooth by construction, so the KPI
    // against it cannot tell a 12 s hand-over from a 60 s one; this is the
    // physical error the blend actually costs.
    double point_raw_rms_deg   = std::nan("1");
    double point_raw_max_deg   = std::nan("1");
    // Direct ground-distance check: boresight WGS84 intercept vs the target,
    // measured in the local ENU frame.  Visible ground-target samples only.
    double point_ground_rms_m   = std::nan("1");
    double point_ground_mean_m  = std::nan("1");
    double point_ground_max_m   = std::nan("1");
    double point_ground_p50_m   = std::nan("1");
    double point_ground_p68_m   = std::nan("1");
    double point_ground_p95_m   = std::nan("1");
    std::array<double, 2> ground_pass_r95_m{{NAN, NAN}};
    std::array<double, 2> ground_pass_coverage{{0.0, 0.0}};
    std::array<long long, 2> ground_pass_visible{{0, 0}};
    double point_axis_cross_p50_m = std::nan("1");
    double point_axis_cross_p95_m = std::nan("1");
    double point_axis_inplane_p50_m = std::nan("1");
    double point_axis_inplane_p95_m = std::nan("1");
    double point_cone_rms_deg  = std::nan("1");
    double point_cone_max_deg  = std::nan("1");
    double point_cone_frac     = std::nan("1");  // inside cone / visible
    double point_visible_frac  = std::nan("1");  // visible / track samples
    // Entry gate state: gate opens when pointing error has stayed inside
    // `track_entry_gate_deg` for `track_entry_hold_s` continuous seconds.
    // Once open, only post-gate samples accumulate into point_ang_*.
    int    track_gate_open   = 0;   // 1 if the gate opened during the run
    long long track_gate_count = 0; // number of settled (post-gate) samples
    double track_gate_ang_max  = std::nan("1"); // max settled pointing error [deg]
    double orbit_err_mean  = 0.0;
    double orbit_box_max   = 0.0;
    // attitude estimation error (the UKF estimate against the truth)
    double est_att_rms_deg = 0.0;   // RMS over the run
    double est_att_max_deg = 0.0;   // worst over the run
    double est_bias_rms    = 0.0;   // RMS gyro-bias error [rad/s]
    // 9-state QRAUKF tracker-bias diagnostics: the final estimate, the drawn
    // bias of each head (the catalogue model's theta), and the RMS of the
    // estimate error against each head over the run [rad].  The estimate is a
    // single common-mode vector: with two independent heads it lands between
    // their biases, and the RMS against each is the honest measure.  NaN for
    // the second head when st_secondary != 2.
    Vec3   est_st_bias_hat      = Vec3::Zero();
    Vec3   est_st_bias2_hat     = Vec3::Zero();
    Vec3   est_st_bias_drawn    = Vec3::Zero();
    Vec3   est_st_bias2_drawn   = Vec3::Zero();
    double est_st_bias_err_rms  = std::nan("1");
    double est_st_bias2_err_rms = std::nan("1");
    // The observable combination with two heads: (b2 - b1) against the drawn
    // difference.  The common mode is a gauge and is not scored
    // (docs/ST_BIAS_STATE_FIX_PLAN.md section 3).
    double est_st_bias_diff_err_rms = std::nan("1");
    // Mode-resolved NIS per dof, track phase, both-head joint updates only:
    // diff tests R (independent of P), common tests P.
    double est_nis_diff_per_dof = std::nan("1");
    double est_nis_common_per_dof = std::nan("1");
    // Star-tracker duty cycle: fraction of the sensor frames where the geometry
    // (rate limit, Sun cone, Earth limb, minimum star count) allows a
    // measurement.  NaN when the run does not use the catalogue model.
    double st_geom_frac    = std::nan("1");
    // Exposure-streak diagnostics (model 4 / the streak flag): mean streak
    // length [px], mean geometric sigma_c [rad] and mean (post-loss) stars
    // per frame.  NaN when the run does not use the catalogue model.
    double st_streak_px    = std::nan("1");
    double st_sig_geom     = std::nan("1");
    double st_n_st         = std::nan("1");
    // filter bank: per member (0 = the primary) the RMS/worst attitude error
    // and the fraction of steps it was the published estimate
    int    bank_n = 1;
    double bank_rms_deg[4] = {0, 0, 0, 0};
    double bank_max_deg[4] = {0, 0, 0, 0};
    double bank_pub_frac[4] = {0, 0, 0, 0};
    long long jae_faults   = 0;     // JAE chi-square fault detections
    // The track phase is where the estimator is actually useful: during
    // detumble/slew the closed loop runs at 9 rad/s with dt=0.1, so the
    // process model (a rate-only gyro) cannot track the rate change and the
    // estimate is model-limited, not sensor-limited.
    double est_att_rms_track_deg = 0.0;   // RMS over the track phase
    double est_att_max_track_deg = 0.0;   // worst over the track phase
    double est_att_max_detumble_deg = 0.0; // worst over the detumble phase
    double est_att_max_slew_deg = 0.0;    // worst over the slew phase
    double est_att_rms_settle_deg = 0.0;  // RMS over detumble + slew
    double est_att_rms_detumble_deg = 0.0; // RMS over detumble phase
    double est_att_rms_slew_deg = 0.0;     // RMS over slew phase
    // Where that error actually lives.  The star tracker is blind during the
    // detumble/slew envelope and while it re-acquires, so a single RMS over the
    // mission is dominated by samples the flight software can only dead-reckon
    // through.  These split it by measurement availability, and give the time
    // of the worst sample and of the first accepted fix, so the numbers can be
    // compared with the filter floor instead of with the mission geometry.
    // Estimate error in *quiet* tracking: |w| below the bank's low band (or
    // 0.5 deg/s with a single filter).  This is the steady-state figure the
    // Monte-Carlo validation is about; the mission RMS is transient-dominated.
    double est_att_rms_quiet_deg = std::nan("1");
    double est_att_rms_obs_deg   = std::nan("1"); // fresh tracker frame
    double est_att_rms_coast_deg = std::nan("1"); // coasting on the gyro
    double est_t_first_fix_s     = std::nan("1");
    double est_t_max_s           = std::nan("1");
    long long est_n_obs          = 0;
    long long est_n_coast        = 0;
    // The sensor side of the same question: the attitude error of the star
    // tracker frame the filter actually receives (stale-ness included), so the
    // filter floor can be compared with the measurement, not with the datasheet.
    double st_meas_rms_deg   = std::nan("1");
    double st_meas_max_deg   = std::nan("1");
    double st_meas_last_deg  = std::nan("1");
    long long st_meas_n      = 0;
    // In-band frames only (inside the sensor's own rate limit).  The mounting
    // sets the star geometry inside the field of view, so it decides how good a
    // frame is and not only how many there are: this is the number the mounting
    // optimiser scores next to the duty cycle.
    double st_meas_rms_band_deg = std::nan("1");
    double st_meas_max_band_deg = std::nan("1");
    long long st_meas_band_n    = 0;
    // ---- control smoothness (the PD optimiser scores this) ---------------
    // Mean and peak angular acceleration of the *step* (what the attitude
    // filter sees as an un-modelled rate change), peak rate, thruster firing
    // duty and switching rate, split settle / track.
    double ctrl_accel_rms_settle_deg_s2 = 0.0;
    double ctrl_accel_rms_track_deg_s2  = 0.0;
    double ctrl_accel_max_settle_deg_s2 = 0.0;
    double ctrl_accel_max_track_deg_s2  = 0.0;
    double ctrl_rate_max_settle_deg_s   = 0.0;
    double ctrl_rate_max_track_deg_s    = 0.0;
    double thr_fire_frac_settle         = 0.0;
    double thr_fire_frac_track          = 0.0;
    double thr_switch_per_s_settle      = 0.0;
    double thr_switch_per_s_track       = 0.0;
    // Chatter, not speed: RMS of the second difference of the body rate.  A
    // peak-rate term is the wrong lever -- slowing a slew keeps the star
    // tracker blind for longer, which is what hurts the estimate -- so the
    // smoothness objective uses jerk and the blind fraction instead.
    double ctrl_jerk_rms_settle_deg_s3  = 0.0;
    double ctrl_jerk_rms_track_deg_s3   = 0.0;
    double settle_blind_frac            = 0.0;
    // Star-tracker availability in detail: the longest contiguous blind gap and
    // the reason each unusable frame was rejected.
    double st_max_outage_s              = 0.0;
    double st_frames_total              = 0.0;
    double st_frames_valid              = 0.0;
    double st_bad_rate                  = 0.0;
    double st_bad_stars                 = 0.0;
    double st_bad_sun                   = 0.0;
    double st_bad_earth                 = 0.0;
    double st_unacquired                = 0.0;
    double st_dropout                   = 0.0;
    double st_failed                    = 0.0;
    // Consistency diagnostics: NIS (3-DOF star-tracker innovation, no truth
    // needed) and NEES (6-DOF full state and 3-DOF attitude, truth required).
    // Values are per-run means; NaN when the run produced no samples.
    double est_nis_mean = std::nan("1");
    double est_nis_track_mean = std::nan("1");
    double est_nis_cover95 = std::nan("1");
    double est_nees_mean = std::nan("1");
    double est_nees_track_mean = std::nan("1");
    double est_nees_cover95 = std::nan("1");
    double est_nees_att_mean = std::nan("1");
    double est_nees_att_track_mean = std::nan("1");
    double est_nees_att_cover95 = std::nan("1");
    int    reached_track   = 0;
    int    failed          = 0;
    long long steps        = 0;
    std::array<long long, 3> phase_steps{};
};

// ---------------------------------------------------------------------------
// Validated 6U mission preset.  Single source of truth for the default block
// configuration, the golden trace and the C ABI's sad_sl_config_default().
// Values mirror Python/SAD_Project/core/config.py (ACS_* and the 6U box).
// ---------------------------------------------------------------------------
ThrusterParams default_thruster_params(int preset = 0);
ScenarioSpec   default_scenario();
// PREFIRE-like 6U disturbance preset; parameters live in
// sad_disturbance_config.h.
ScenarioSpec   prefire_scenario();

// ---------------------------------------------------------------------------
// Online QRAUKF tuning (QRAUKF-002), mission side.  The run records the
// *fused measurement stream* at filter rate so that an external optimiser can
// replay it, and it exposes a horizon boundary at which the caller may hand
// back new filter parameters.  The search itself deliberately lives outside
// the simulation: this struct only buffers and applies.
struct OnlineTuneCfg {
    bool   enabled     = false;
    int    horizon     = 1000;   // fused updates between relaunches
    int    min_updates = 200;    // never relaunch on less data than this
    int    nis_window  = 50;     // consecutive NIS > gate => early relaunch
    double nis_gate    = 16.27;  // chi2(3, 99.9%)
};

class SingleRun {
public:
    SingleRun() = default;

    // Optional: substitute the plant integrator (e.g. a Heyoka adapter).
    // Passing nullptr restores the built-in RK4.
    void set_integrator(PlantIntegrator* integ);

    // Install (or clear, with an empty function) the live environment
    // provider.  See EnvironmentProvider above.
    void set_environment_provider(EnvironmentProvider p) {
        env_provider_ = std::move(p);
    }
    const EnvironmentProvider& environment_provider() const {
        return env_provider_;
    }

    // Throws std::invalid_argument on an inconsistent spec (e.g. non-SPD
    // inertia, n_thr out of range).  Throws nothing else.
    void init(const ScenarioSpec& spec);

    // Re-derive every state from the stored spec, as if init() was called
    // again.  t returns to 0, the RNG returns to the start of its stream.
    // No-op when the run has never been configured (check configured()).
    void reset();

    // Advance exactly one step (dt_settle or dt_track, chosen by phase).
    // No-op once done().  Telemetry is valid after the first call.
    void step();

    // Runtime inputs applied by the next step().  Normalised and stored.
    void set_external(const ExternalInput& ext);
    const ExternalInput& external() const { return ext_; }

    const RunTelemetry& telemetry() const { return tel_; }
    const RunSummary&   summary()   const { return sum_; }
    const ScenarioSpec& spec()      const { return spec_; }

    double t()          const { return t_; }
    double last_dt()    const { return last_dt_; }
    int    phase()      const { return static_cast<int>(ms_.phase); }
    bool   failed()     const { return failed_; }
    bool   finished()   const { return finished_; }
    bool   done()       const { return failed_ || finished_; }
    bool   started()    const { return stepped_; }
    bool   configured() const { return cfg_hash_ != 0; }

    // Read-only access to the live subsystem states.  Exposed for the offline
    // embedded propagator, which hands the state at the track boundary to a
    // different integrator; the S-function never needs these.
    const DynamicsState&    state()      const { return dyn_; }
    const DisturbanceState& disturbance_state() const { return dist_; }
    const DisturbanceOutput& disturbance() const { return dist_out_; }
    const ThrusterState&    thruster()   const { return thr_; }
    const QuatPDState&      controller() const { return pd_; }
    const MissionState&     mission()    const { return ms_; }
    // Diagnostics: the live estimator state (whichever filter is enabled).
    const AttUkfState&      att_ukf_state() const { return ukf_; }
    const QraUkfState&      qraukf_state() const { return qraukf_; }

    // ---- online QRAUKF tuning (QRAUKF-002) ----------------------------
    // Arm the filter-rate recorder.  Rows are only collected in the track
    // phase, where the filter runs once per control interval.
    void enable_online_tuning(const OnlineTuneCfg& c) { tune_cfg_ = c; }
    // True once the horizon (or a sustained-rejection window) is complete.
    bool tuner_due() const;
    // The recorded rows: 13 doubles per fused update --
    //   q_meas(4), omega_meas(3), torque_cmd(3), q_valid(1), dt(1), meas_sigma(1)
    // i.e. exactly the columns the off-line replay buffer stores.
    const std::vector<double>& tuner_rows() const { return tune_rows_; }
    int  tuner_updates() const {
        return static_cast<int>(tune_rows_.size() / 13);
    }
    void clear_tuner_rows();
    // Swap the filter tuning without touching the filter state (q, P, bias,
    // r_diag, q_factor, coast_steps all carry over).  This is the boundary
    // semantics validated for the segmented off-line kernel.
    void apply_qraukf_params(const QraUkfParams& p);

    // Deterministic text snapshot (Simulink SimState).  restore() requires the
    // same configuration and reports a mismatch rather than accepting it.
    std::string save() const;
    bool restore(const std::string& blob, std::string* err = nullptr);

    // FNV-1a over every configuration field that affects the trajectory.
    std::uint64_t config_hash() const { return cfg_hash_; }

    // Orbital period implied by the spec; useful for t_track defaults.
    double orbital_period() const;

    // Scale only the commanded torque seen by the estimator.
    Vec3 modeled_command_torque(const Vec3& command) const {
        if (spec_.est_command_midpoint && t_ >= spec_.est_command_torque_gain_epoch_s) {
            if (command_model_dynamic_) return command_model_mean_;
            return spec_.est_command_torque_gain.cwiseProduct(command);
        }
        return command;
    }

    Vec3 estimator_command_torque(const Vec3& command) const {
        if (spec_.diagnostic_truth_net_torque && t_ >= spec_.est_disturbance_observer_epoch_s)
            return diagnostic_net_torque_;
        if (spec_.est_disturbance_observer_attitude && spec_.est_disturbance_observer_tau_s > 0.)
            return modeled_command_torque(command) + disturbance_observer_torque_;
        return modeled_command_torque(command);
    }

    // Change the estimator's rigid-body model, independent of plant inertia.
    void apply_command_model_calibration(const Vec3& inertia, const Vec3& torque_gain,
                                         const Vec3& lag, const Vec3& deadband) {
        if (!command_model_dynamic_) {
            command_model_end_ = torque_gain.cwiseProduct(last_tau_);
            command_model_mean_ = command_model_end_;
        }
        command_model_dynamic_ = lag.maxCoeff() > 0.0 || deadband.maxCoeff() > 0.0;
        command_model_lag_ = lag;
        command_model_deadband_ = deadband;
        qraukf_.params.inertia = inertia;
        ukf_.params.inertia = inertia;
        for (int i = 0; i < bank_.n_extra; ++i) {
            auto& member = bank_.extra[i];
            member.qs.params.inertia = inertia;
            member.as.params.inertia = inertia;
        }
        spec_.est_command_torque_gain = torque_gain;
        spec_.est_command_torque_gain_epoch_s = t_;
    }

    // Apply an onboard calibration result to subsequent controller samples.
    void apply_head_mount_calibration(const Vec3& first, const Vec3& second) {
        tracker_mount_corrections_[0] = first;
        tracker_mount_corrections_[1] = second;
        tracker_fit_calibrated_ = true;
        tracker_fit_history_.clear();
        ctrl_attitude_mean_t_ = -1.;
    }

    void apply_common_bias_calibration(const Vec3& bias) {
        spec_.ctrl_st_common_bias = bias;
        spec_.ctrl_st_common_bias_epoch_s = t_;
    }

    // ---- history accessors (public, for pybind / batch kernel) ---------
    const std::vector<double>& hist_t()    const { return hist_t_; }
    const std::vector<double>& hist_r()    const { return hist_r_; }
    const std::vector<double>& hist_v()    const { return hist_v_; }
    const std::vector<double>& hist_q()    const { return hist_q_; }
    const std::vector<double>& hist_w()    const { return hist_w_; }
    const std::vector<double>& hist_omega_imu() const { return hist_omega_imu_; }
    const std::vector<double>& hist_thr()  const { return hist_thr_; }
    const std::vector<double>& hist_qhat() const { return hist_qhat_; }
    const std::vector<int>& hist_est_valid() const { return hist_est_valid_; }
    const std::vector<double>& hist_est_err_deg() const { return hist_est_err_deg_; }
    const std::vector<double>& hist_st_err_deg() const { return hist_st_err_deg_; }
    const std::vector<double>& hist_st_diff_err_deg() const { return hist_st_diff_err_deg_; }
    const std::vector<double>& hist_st_err1_deg() const { return hist_st_err1_deg_; }
    const std::vector<double>& hist_st_err2_deg() const { return hist_st_err2_deg_; }
    const std::vector<double>& hist_q1() const { return hist_q1_; }
    const std::vector<double>& hist_q2() const { return hist_q2_; }
    const std::vector<double>& hist_q_frame() const { return hist_q_frame_; }
    const std::vector<double>& hist_qhat_frame() const { return hist_qhat_frame_; }
    const std::vector<double>& hist_st_valid() const { return hist_st_valid_; }
    const std::vector<double>& hist_st_err_vec() const { return hist_st_err_vec_; }
    const std::vector<double>& hist_st_frame_err() const { return hist_st_frame_err_; }
    const std::vector<double>& hist_st_n_st() const { return hist_st_n_st_; }
    const std::vector<double>& hist_point_ang_deg() const { return hist_point_ang_deg_; }
    // Ground-target visibility and the error to the *raw* target (before the
    // guidance blend).  The blended-error history is smooth by construction:
    // during a pass hand-over it says nothing about how long the spacecraft
    // actually spends off the target.
    const std::vector<double>& hist_point_vis() const { return hist_point_vis_; }
    const std::vector<double>& hist_point_raw_ang_deg() const { return hist_point_raw_ang_deg_; }
    const std::vector<double>& hist_point_ground_m() const { return hist_point_ground_m_; }
    const std::vector<double>& hist_point_axis_cross_m() const { return hist_point_axis_cross_m_; }
    const std::vector<double>& hist_point_axis_inplane_m() const { return hist_point_axis_inplane_m_; }
    const std::vector<double>& hist_point_roll_deg() const { return hist_point_roll_deg_; }
    const std::vector<double>& hist_point_alt_ang_deg() const { return hist_point_alt_ang_deg_; }
    const std::vector<double>& hist_point_raw_dir() const { return hist_point_raw_dir_; }
    const std::vector<double>& hist_kpi_q() const { return hist_kpi_q_; }
    const std::vector<double>& hist_tau_cmd() const { return hist_tau_cmd_; }
    const std::vector<double>& hist_actuator_tau() const { return hist_actuator_tau_; }
    const std::vector<double>& hist_model_tau() const { return hist_model_tau_; }
    const std::vector<double>& hist_net_tau() const { return hist_net_tau_; }
    const std::vector<double>& hist_feedback_rate() const { return hist_feedback_rate_; }
    const std::vector<double>& hist_feedback_q() const { return hist_feedback_q_; }
    const std::vector<double>& hist_window_raw_q() const { return hist_window_raw_q_; }
    const std::vector<double>& hist_window_samples() const { return hist_window_samples_; }
    const std::vector<double>& hist_window_gyro_q() const { return hist_window_gyro_q_; }
    Vec3 plant_inertia_diag() const { return dyn_.params.inertia.diagonal(); }
    const std::vector<double>& hist_bias_hat() const { return hist_bias_hat_; }
    const std::vector<double>& hist_st_bias_hat() const { return hist_st_bias_hat_; }
    const std::vector<double>& hist_st_avg_err_deg() const { return hist_st_avg_err_deg_; }
    const std::vector<double>& hist_filt_t() const { return hist_filt_t_; }
    const std::vector<double>& hist_filt_innov() const { return hist_filt_innov_; }
    const std::vector<double>& hist_filt_innov2() const { return hist_filt_innov2_; }
    const std::vector<double>& hist_filt_r() const { return hist_filt_r_; }
    const std::vector<double>& hist_filt_S() const { return hist_filt_S_; }
    const std::vector<double>& hist_filt_S_full() const { return hist_filt_S_full_; }
    const std::vector<int>& hist_filt_nz() const { return hist_filt_nz_; }
    const std::vector<int>& hist_filt_heads() const { return hist_filt_heads_; }
    const std::vector<double>& hist_filt_st_bias() const { return hist_filt_st_bias_; }
    const std::vector<double>& hist_filt_qpred() const { return hist_filt_qpred_; }
    // Consistency history has its own time vector: NIS is evaluated at the
    // measurement time, before the plant advances, so it cannot share the
    // post-step hist_t() timestamp.
    const std::vector<double>& hist_cons_t() const { return hist_cons_t_; }
    const std::vector<double>& hist_nis() const { return hist_nis_; }
    const std::vector<double>& hist_nees() const { return hist_nees_; }
    const std::vector<double>& hist_nees_att() const { return hist_nees_att_; }
    int hist_n_thr() const { return hist_n_thr_; }

private:
    void preview_telemetry();
    void fill_telemetry();
    // Populate dist_in_ from the live plant/sun state and the reference
    // constants, reset the injectable environment fields, then call the
    // environment provider (if any).  Must run once per control interval,
    // before both the magnetic feedforward and the disturbance aggregator.
    void fill_environment_();
    // Fold the active filter's consistency (NIS/NEES) and truth-vs-estimate
    // attitude/bias errors into the run summary.  Must be called at filter
    // time, i.e. while dyn_ still holds the truth state the measurement came
    // from (before the plant advance).
    void accumulate_est_diagnostics(bool bias_is_gyro);
    // Step the extra bank members, apply the handover and publish the member
    // the gate selected into est_pub_*.  `prim_*` describe member 0.
    void step_filter_bank_(const Vec3& omega_meas, const Vec3& tau, double dt,
                           bool use_qraukf, const Vec4& prim_q,
                           const Vec3& prim_bias, bool prim_init);
    // Append one fused QRAUKF update to the on-line tuner buffer.  Must be
    // called immediately after qraukf_step(), while qraukfi_/qraukfo_ still
    // hold that update.  ``dt_filter`` is the filter step (plant rate in the
    // non-LQG path, control rate in the LQG path).
    void record_tuner_row(double dt_filter);
    void finish_summary();
    void latch_fault();
    void validate(const ScenarioSpec& s) const;
    // Calibration maneuver (ScenarioSpec::maneuver_t0_s).  `tau` is the
    // elapsed block time; the cumulative body rotation is the ordered
    // product of the six axis slews, never a sum of rotation vectors.
    double maneuver_duration_() const;
    Vec4   maneuver_rotation_(double tau) const;

    ScenarioSpec spec_;
    std::uint64_t cfg_hash_ = 0;
    double track_dur_ = 0.0;

    Rk4Integrator rk4_;
    PlantIntegrator* integ_ = &rk4_;

    DynamicsState     dyn_;
    ThrusterState     thr_;
    ThrusterAllocator alloc_;
    SunState          sun_;
    StarTrackerState  star_;
    TermaStarTrackerState terma_star_;
    CatalogueStarTrackerState catalogue_star_;
    FilterBankState bank_;
    Vec4 est_pub_q_ = Vec4(0, 0, 0, 1);
    Vec3 est_pub_bias_ = Vec3::Zero();
    Vec3 est_pub_omega_ = Vec3::Zero();
    bool est_pub_init_ = false;
    bool truth_seeded_ = false;
    bool truth_seeded2_ = false;   // qraukf_seed_truth_t_s applied once
    int  est_pub_member_ = 0;
    struct TransportedAttitude {
        double time;
        Vec4 gyro_aligned;
    };
    std::deque<TransportedAttitude> ctrl_attitude_history_;
    std::deque<TransportedAttitude> tracker_fit_history_;
    std::array<Vec3,2> tracker_mount_corrections_{Vec3::Zero(), Vec3::Zero()};
    bool tracker_fit_calibrated_ = false;
    void collect_tracker_fit_sample_();
    Vec4 tracker_fit_mean_(const Vec4& reference);
    Vec4 ctrl_attitude_gyro_ = Vec4(0., 0., 0., 1.);
    Vec3 ctrl_transport_rate_ = Vec3::Zero();
    bool ctrl_transport_rate_valid_ = false;
    Vec3 ctrl_attitude_bias_ = Vec3::Zero();
    int ctrl_attitude_member_ = -1;
    Vec4 ctrl_attitude_mean_ = Vec4(0., 0., 0., 1.);
    double ctrl_attitude_mean_t_ = -1.;
    Vec3 ctrl_attitude_rate_delta_ = Vec3::Zero();
    Vec4 smooth_controller_attitude_(const Vec4& q, const Vec3& mount_bias);
    CatalogueStarTrackerInput catalogue_in_;
    CatalogueStarTrackerOutput catalogue_out_;
    // second head (spec_.st_secondary)
    CatalogueStarTrackerState  catalogue_star2_;
    CatalogueStarTrackerInput  catalogue_in2_;
    CatalogueStarTrackerOutput catalogue_out2_;
    void select_measurement_(double dt);
    // Any usable measurement this step: the primary frame, or in fusion mode
    // the second head's.  Used by the outage / coasting diagnostics, which must
    // describe the data the filter actually had, not one sensor's stream.
    // A frame may be held across fast sub-steps; only a new one is fused.
    bool meas_fresh_() const { return sto_.fresh; }
    // True in an interval whose commanded torque is a manoeuvre (see
    // ScenarioSpec::est_torque_midpoint_rate).
    bool manoeuvre_interval_() const {
        if (spec_.est_torque_midpoint_rate <= 0.0) return false;
        const Vec3 accel = spec_.inertia.ldlt().solve(last_tau_);
        return (dyn_.w + accel * spec_.dt_track).norm() >
               spec_.est_torque_midpoint_rate;
    }
    bool meas_valid_() const {
        return sto_.valid || (spec_.st_secondary == 2 && catalogue_out2_.valid);
    }
    IMUState          imu_;
    SafranIMUState    safran_imu_;
    AttUkfState       ukf_;
    QraUkfState       qraukf_;
    QuatPDState       pd_;
    LabDetumbleState lab_detumble_;
    LabPointingState lab_pointing_;
    Vec3 ground_outer_i_ = Vec3::Zero();
    std::array<std::vector<double>, 2> ground_pass_samples_;
    std::array<long long, 2> ground_pass_in_requirement_{{0, 0}};
    double ground_pass_boundary_s_ = 0.0;
    Vec4 lab_ref_q_ = Vec4(0, 0, 0, 1);
    Vec3 lab_ref_rate_i_ = Vec3::Zero();
    double lab_ref_t_ = -1.0;
    bool lab_ref_rate_valid_ = false;
    CtrlMode lab_ref_mode_ = CtrlMode::Detumble;
    MissionState      ms_;

    // hoisted scratch: the step must not allocate
    ThrusterInput  ti_;
    ThrusterOutput to_;
    DynamicsInput  ui_;
    DynamicsOutput uo_;
    SunInput       si_;
    SunOutput      so_;
    StarTrackerInput  sti_;
    StarTrackerOutput sto_;
    TermaStarTrackerInput  termai_;
    TermaStarTrackerOutput termao_;
    IMUInput          imui_;
    IMUOutput         imuo_;
    SafranIMUInput    safrani_;
    SafranIMUOutput   safrano_;
    MissionInput   mi_;
    MissionOutput  mo_;
    QuatPDInput    qi_;
    QuatPDOutput   qo_;
    AttUkfInput    ukfi_;
    AttUkfOutput   ukfo_;
    QraUkfInput    qraukfi_;
    QraUkfOutput   qraukfo_;
    std::array<double, kMaxThrusters> thr_buf_{};

    ExternalInput ext_;
    // calibration maneuver: the reference captured at each block start and
    // whether it has been captured (a block is armed by its start > 0)
    bool maneuver_started_ = false;
    Vec4 maneuver_q_start_ = Vec4(0, 0, 0, 1);
    bool maneuver_started2_ = false;
    Vec4 maneuver_q_start2_ = Vec4(0, 0, 0, 1);
    EnvironmentProvider env_provider_;
    DisturbanceState  dist_;
    DisturbanceInput  dist_in_;
    DisturbanceOutput dist_out_;
    // Magnetic-only disturbance state for the feedforward path.
    DisturbanceState  mag_dist_;
    DisturbanceOutput mag_dist_out_;

    RunTelemetry tel_;
    RunSummary   sum_;
    Vec3         last_tau_ = Vec3::Zero();
    bool command_model_dynamic_ = false;
    Vec3 command_model_lag_ = Vec3::Zero();
    Vec3 command_model_deadband_ = Vec3::Zero();
    Vec3 command_model_end_ = Vec3::Zero();
    Vec3 command_model_mean_ = Vec3::Zero();
    void advance_command_model_(const Vec3& command, double dt);
    double disturbance_observer_prev_t_ = -1.;
    Vec3 disturbance_observer_prev_gyro_ = Vec3::Zero();
    Vec3 disturbance_observer_prev_command_ = Vec3::Zero();
    Vec3 disturbance_observer_torque_ = Vec3::Zero();
    Vec3 diagnostic_net_torque_ = Vec3::Zero();
    void update_disturbance_observer_(const Vec3& gyro, const Vec3& command, double dt);


    // online tuning buffer (QRAUKF-002); empty unless enabled
    OnlineTuneCfg      tune_cfg_{};
    std::vector<double> tune_rows_;
    int                tune_nis_streak_ = 0;

    // estimator error accumulators (private; folded into the summary)
    double est_att_sq_ = 0.0;
    double est_att_max_ = 0.0;
    double est_att_sq_track_ = 0.0;
    double est_att_max_track_ = 0.0;
    long long est_n_track_ = 0;
    double est_att_sq_obs_ = 0.0, est_att_sq_coast_ = 0.0;
    double est_att_sq_quiet_ = 0.0;
    long long est_n_quiet_ = 0;
    long long est_n_obs_ = 0, est_n_coast_ = 0;
    double est_t_first_fix_ = -1.0, est_t_max_ = std::nan("1");
    double st_meas_sq_ = 0.0, st_meas_max_ = 0.0, st_meas_last_deg_ = std::nan("1");
    double st_avg_err_last_deg_ = std::nan("1");   // raw two-head average vs truth
    double st_diff_err_last_deg_ = std::nan("1");  // head1 vs head2 frame angle
    double st_err1_last_deg_ = std::nan("1");      // head 1 frame vs truth
    double st_err2_last_deg_ = std::nan("1");      // head 2 frame vs truth
    Vec4 last_q1_ = Vec4(0,0,0,1);                 // raw head 1 frame
    Vec4 last_q2_ = Vec4(0,0,0,1);                 // raw head 2 frame
    bool last_q12_valid_ = false;
    Vec4 last_q_frame_ = Vec4(0,0,0,1);       // truth at the frame epoch
    Vec4 last_qhat_frame_ = Vec4(0,0,0,1);    // published estimate at the frame epoch
    bool   st_valid_last_ = false;
    long long st_meas_n_ = 0;
    double st_meas_band_sq_ = 0.0, st_meas_band_max_ = 0.0;
    long long st_meas_band_n_ = 0;
    // smoothness accumulators: [0] = settle (detumble + slew), [1] = track
    double ctrl_accel_sq_[2] = {0.0, 0.0}, ctrl_accel_max_sq_[2] = {0.0, 0.0};
    double ctrl_jerk_sq_[2] = {0.0, 0.0};
    long long ctrl_blind_steps_ = 0;
    // seconds, not steps: the settle phase runs at 0.1 s and the track phase at
    // up to 1 s, so a step count times dt_track is not a duration.
    double st_bad_time_ = 0.0, st_max_outage_time_ = 0.0;
    Vec3 prev_w_start_ = Vec3::Zero();
    double ctrl_rate_max_[2] = {0.0, 0.0}, ctrl_t_[2] = {0.0, 0.0};
    long long ctrl_n_[2] = {0, 0}, thr_fire_steps_[2] = {0, 0}, thr_switch_[2] = {0, 0};
    Vec3 prev_tau_cmd_ = Vec3::Zero();
    int  prev_n_thr_ = 0;
    double est_att_sq_settle_ = 0.0;
    long long est_n_settle_ = 0;
    double est_att_sq_detumble_ = 0.0;
    long long est_n_detumble_ = 0;
    double est_att_max_detumble_ = 0.0;
    double est_att_sq_slew_ = 0.0;
    long long est_n_slew_ = 0;
    double est_att_max_slew_ = 0.0;

    // recorded history (when spec_.record_history)
    bool record_history_ = false;
    bool record_filter_diag_ = false;
    Vec4         prev_q_ = Vec4(0,0,0,1);   // for ctrl_delay diagnostic
    Vec3         last_omega_meas_ = Vec3::Zero();
    bool         last_omega_valid_ = false;
    bool         est_initialized_ = false;
    double est_err_last_deg_ = std::nan("1");
    // One-step-delayed scoring: the published estimate is the posterior at
    // this frame epoch propagated to the next control epoch, so it is
    // compared with the truth of THAT epoch (see accumulate_est_diagnostics).
    Vec4   est_prev_q_ = Vec4(0, 0, 0, 1);
    bool   est_prev_valid_ = false;
    double est_prev_t_ = -1.0;
    std::mt19937 ctrl_noise_rng_{1u};
    std::normal_distribution<double> ctrl_noise_nd_{0.0, 1.0};
    std::mt19937 ctrl_rate_noise_rng_{2u};
    std::normal_distribution<double> ctrl_rate_noise_nd_{0.0, 1.0};
    Vec3         prev_ctrl_rate_ = Vec3::Zero();
    bool         prev_ctrl_rate_valid_ = false;
    // cascade-mode outer/inner PID state (reset in init())
    double       cascade_prev_theta_ = 0.0;
    bool         cascade_prev_theta_valid_ = false;
    double       cascade_theta_integral_ = 0.0;
    std::vector<double> hist_t_;
    std::vector<double> hist_r_;   // 3 per step
    std::vector<double> hist_v_;
    std::vector<double> hist_q_;   // 4 per step
    std::vector<double> hist_w_;   // 3 per step
    std::vector<double> hist_omega_imu_;  // 3 per step: last IMU sample
    std::vector<double> hist_thr_; // n_thr per step
    std::vector<double> hist_qhat_; // 4 per step (QRAUKF estimate)
    std::vector<int> hist_est_valid_; // 1 per step: filter initialized
    std::vector<double> hist_est_err_deg_; // 1 per step: estimate error at filter time
    std::vector<double> hist_st_err_deg_;  // 1 per step: tracker frame error (NaN if none)
    // DIAGNOSTIC: the RAW two-head average (normalised q1+q2) against truth:
    // the no-filter reference the estimate is compared with.
    std::vector<double> hist_st_avg_err_deg_;
    // DIAGNOSTIC: the frame error as a rotation vector in the body frame (3 per
    // step, NaN when no valid frame), so a fixed direction can be told apart from
    // isotropic noise.
    std::vector<double> hist_st_diff_err_deg_;  // 1 per step: head1-head2 angle
    std::vector<double> hist_st_err1_deg_;      // 1 per step: head 1 frame error
    std::vector<double> hist_st_err2_deg_;      // 1 per step: head 2 frame error
    std::vector<double> hist_q1_;               // 4 per step: raw head 1 frame
    std::vector<double> hist_q2_;               // 4 per step: raw head 2 frame
    std::vector<double> hist_q_frame_;          // 4 per step: truth at the frame epoch
    std::vector<double> hist_qhat_frame_;       // 4 per step: estimate at the frame epoch
    std::vector<double> hist_st_err_vec_;
    std::vector<double> hist_st_frame_err_;
    std::vector<double> hist_st_n_st_;
    std::vector<double> hist_st_valid_;    // 1 per step: the tracker frame's valid flag
    std::vector<double> hist_point_ang_deg_; // 1 per step: pointing error to target (deg)
    std::vector<double> hist_point_vis_;     // 1 per step: ground target above horizon
    std::vector<double> hist_point_raw_ang_deg_; // 1 per step: error to the raw target (deg)
    std::vector<double> hist_point_ground_m_;    // 1 per step: ground distance [m]
    std::vector<double> hist_point_axis_cross_m_;
    std::vector<double> hist_point_axis_inplane_m_;
    std::vector<double> hist_point_alt_ang_deg_; // 1 per step: same error, transposed DCM
    // INSTRUMENT: the inputs the angle is computed from, captured at the same
    // instant, so a discrepancy can be attributed without reconstruction.
    std::vector<double> hist_point_raw_dir_;     // 3 per step: point_raw_i_
    std::vector<double> hist_kpi_q_;             // 4 per step: dyn_.q at the KPI
    std::vector<double> hist_point_roll_deg_;    // 1 per step: roll bias about +X (deg)
    std::vector<double> hist_tau_cmd_;      // 1 per step: commanded torque (3 per step)
    std::vector<double> hist_actuator_tau_, hist_model_tau_, hist_net_tau_;
    std::vector<double> hist_feedback_rate_, hist_feedback_q_;
    std::vector<double> hist_window_raw_q_, hist_window_samples_;
    std::vector<double> hist_window_gyro_q_;
    Vec4 window_gyro_q_ = Vec4(0.,0.,0.,1.);
    Vec4 window_raw_q_ = Vec4(0.,0.,0.,1.);
    std::vector<double> hist_bias_hat_;     // 1 per step: estimated rate error (3 per step)
    std::vector<double> hist_st_bias_hat_;  // 3 per step: tracker-bias estimate
    // Filter diagnostics for the R-adaptation analysis (record_filter_diag):
    // the innovation z, the R actually used, and S = P_zz + R (row-major).
    std::vector<double> hist_filt_t_;       // 1 per sample (estimator epoch)
    std::vector<double> hist_filt_innov_;   // 3 per sample (head 1)
    std::vector<double> hist_filt_innov2_;  // 3 per sample (head 2, NaN if none)
    std::vector<double> hist_filt_r_;       // 3 per sample
    std::vector<double> hist_filt_S_;       // 9 per sample
    // Joint-update variant of the S diagnostic: 36 doubles (6x6 row-major,
    // zero outside the active block) plus the active dimension (3 or 6).
    std::vector<double> hist_filt_S_full_;  // 36 per sample
    std::vector<int>    hist_filt_nz_;      // 1 per sample
    std::vector<int>    hist_filt_heads_;   // 1 per sample (bit mask)
    std::vector<double> hist_filt_st_bias_; // 6 per sample (head 1 xyz, head 2 xyz)
    std::vector<double> hist_filt_qpred_;   // 4 per sample (predicted attitude)
    // consistency history (measurement-time timestamps)
    std::vector<double> hist_cons_t_;
    std::vector<double> hist_nis_;
    std::vector<double> hist_nees_;
    std::vector<double> hist_nees_att_;
    int hist_n_thr_ = 0;
    std::vector<double> last_thr_;
    double est_bias_sq_ = 0.0;
    long long est_n_ = 0;
    long long est_bias_n_ = 0;
    // tracker-bias estimate error accumulators (against each head's drawn
    // bias), one 3-vector per sample, summed as squared norms.
    double est_st_bias_sq_ = 0.0;
    double est_st_bias2_sq_ = 0.0;
    double est_st_bias_diff_sq_ = 0.0;
    double est_nis_diff_sum_ = 0.0;
    double est_nis_common_sum_ = 0.0;
    long long est_nis_modes_n_ = 0;
    long long est_st_bias_n_ = 0;
    long long est_st_bias2_n_ = 0;
    long long est_st_bias_diff_n_ = 0;
    double point_roll_bias_ = 0.0;              // current roll bias about +X [rad]
    int    point_roll_count_ = 0;               // bias engagements used
    double point_roll_last_t_ = -1.0e9;         // last engagement time [s]
    double point_roll_target_ = 0.0;            // commanded bias target [rad]
    double last_point_ang_deg_ = std::nan("1"); // last pointing error to target (deg)
    bool   est_reset_done_ = false;
    Vec3   last_st_err_vec_ = Vec3(std::nan("1"), std::nan("1"), std::nan("1"));
    double last_st_frame_err_deg_ = std::nan("1");   // DIAGNOSTIC: frame vs its own input
    double last_st_n_st_ = std::nan("1");            // DIAGNOSTIC: stars in the frame
    double last_point_raw_ang_deg_ = std::nan("1"); // last error to the raw target (deg)
    double last_point_ground_m_ = std::nan("1");    // last ground distance [m]
    double last_point_axis_cross_m_ = std::nan("1");
    double last_point_axis_inplane_m_ = std::nan("1");
    double last_point_alt_ang_deg_ = std::nan("1"); // same with the DCM transposed

    // consistency accumulators
    double est_nis_last_ = std::nan("1");
    double est_nees_last_ = std::nan("1");
    double est_nees_att_last_ = std::nan("1");
    double est_nis_sum_ = 0.0;
    double est_nis_track_sum_ = 0.0;
    long long est_nis_n_ = 0;
    long long est_nis_track_n_ = 0;
    long long est_nis_cover95_ = 0;
    double est_nees_sum_ = 0.0;
    double est_nees_track_sum_ = 0.0;
    long long est_nees_n_ = 0;
    long long est_nees_track_n_ = 0;
    long long est_nees_cover95_ = 0;
    double est_nees_att_sum_ = 0.0;
    double est_nees_att_track_sum_ = 0.0;
    long long est_nees_att_n_ = 0;
    long long est_nees_att_track_n_ = 0;
    long long est_nees_att_cover95_ = 0;

    double t_ = 0.0;
    double last_dt_ = 0.0;
    double track_start_ = -1.0;
    long long track_count_ = 0;
    double track_ang_sum_ = 0.0;
    // Pointing-error accumulators (body +X vs the commanded track target).
    Vec3   point_dir_i_ = Vec3(1, 0, 0);  // target direction, inertial
    // rate-limited track reference (see ScenarioSpec::track_ref_rate_max)
    Vec4   q_ref_lim_ = Vec4(0, 0, 0, 1);
    bool   q_ref_lim_init_ = false;
    // blended target direction (see ScenarioSpec::point_blend_rate)
    Vec3   point_blend_dir_ = Vec3(1, 0, 0);
    bool   point_blend_init_ = false;
    bool   point_vis_ = true;             // ground target above the horizon
    Vec3   point_last_los_ = Vec3(1, 0, 0);// last valid ground LOS (point_hold_los)
    Vec3   point_raw_i_ = Vec3(1, 0, 0);   // raw (unblended) target, inertial
    double task_integral_cross_ = 0.0;   // target-frame task integral [rad]
    double task_integral_inplane_ = 0.0;
    double point_raw_sq_ = 0.0, point_raw_max_ = 0.0;
    long long point_raw_n_ = 0;
    bool   point_last_los_valid_ = false;
    long long point_vis_n_ = 0;
    double point_ang_sum_ = 0.0;
    double point_ang_sq_ = 0.0;
    double point_ang_max_ = 0.0;
    long long point_ground_n_ = 0;
    double point_ground_sum_ = 0.0;
    double point_ground_sq_ = 0.0;
    double point_ground_max_ = 0.0;
    std::vector<double> point_ground_samples_;
    std::vector<double> point_axis_cross_samples_;
    std::vector<double> point_axis_inplane_samples_;
    long long point_cone_n_ = 0;
    double point_cone_sq_ = 0.0;
    double point_cone_max_ = 0.0;
    // Analytic feedforward state: numerical differentiation of target LOS.
    Vec3   prev_point_dir_i_ = Vec3::Zero();
    Vec3   prev_omega_ref_   = Vec3::Zero();
    bool   feedforward_analytic_initialized_ = false;
    // Reaction-wheel state (used when spec_.use_rw is set).
    Vec3 rw_momentum_ = Vec3::Zero();
    double track_ang_max_ = 0.0;       // ungated running max
    // Gated track-KPI accumulators (see track_entry_gate_deg in ScenarioSpec).
    bool   track_gate_open_ = false;
    double track_gate_timer_ = 0.0;
    long long track_gate_count_ = 0;
    double track_gate_ang_sum_ = 0.0;
    double track_gate_ang_max_ = 0.0;  // running max after the gate opens
    double orbit_sum_ = 0.0;
    long long orbit_n_ = 0;
    bool stepped_ = false;
    bool failed_ = false;
    bool finished_ = false;
};

} // namespace sad
