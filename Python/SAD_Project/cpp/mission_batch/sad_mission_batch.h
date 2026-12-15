#pragma once
#include "sad_types.h"
#include "sad_timing.h"
#include "sad_dynamics.h"
#include "sad_disturbance.h"
#include "sad_actuator_thruster.h"
#include "sad_sensor_startracker.h"
#include "sad_env_sun.h"
#include "sad_controller_quat_pd.h"
#include "sad_mission_sequencer.h"
#include "external_environment/sad_external_environment.h"
#include <array>
#include <cstdint>
#include <functional>
#include <random>
#include <vector>
#include "sad_qraukf.h"

namespace sad {
// One extra bank member, as the optimiser sees it: the QRAUKF knobs that
// actually move the estimate (the rest keep their preset).  kind: 1 = AttUkf,
// 2 = QRAUKF.
struct BankMemberBatch {
    int    kind = 2;
    double alpha = 0.005654771079971104;
    double gamma = 37.28870631160345;
    double q_obs = 1.225e-11;
    double q_gyro = 1.90096e-09;
    double q_bias = 1.6e-11;
    double rho = 0.1;
    double delta = 3.0;          // Huber threshold
    double gate_sigma = 5.0;
    int    rate_source = 0;      // 0 = IMU, 1 = actuator, 2 = both
};

struct BatchParams {
    // control gains
    double detumble_K=0.5, detumble_P=2.0, detumble_Ki=0.0;
    double slew_K=0.5, slew_P=2.0, slew_Ki=0.0;
    double track_K=0.5, track_P=2.0, track_Ki=0.0;
    double TS = 300.0;  // detumble+slew time budget (s)
    // orbit
    double R_ORBIT = 6978137.0; // 600km
    double MU = 3.986004418e14;
    // spacecraft
    double mass = 8.0;
    // initial orbit inclination [deg]; 0 = the legacy equatorial setup
    double inclination_deg = 0.0;
    // orbit eccentricity; 0 = circular
    double eccentricity = 0.0;
    // right ascension of the ascending node [deg]; 0 = legacy setup
    double raan_deg = 0.0;
    // body box [m]; used for the legacy inertia derivation.  Set to the
    // PREFIRE 6U envelope by prefire_batch_params().
    double box_x = 0.10, box_y = 0.20, box_z = 0.30;
    // Principal inertia override [kg m^2]; <= 0 means "derive from mass/box"
    // (legacy 6U behaviour).
    double inertia_xx = 0.0, inertia_yy = 0.0, inertia_zz = 0.0;
    Vec3 initial_body_rate = Vec3(0.017, 0.0087, -0.0087);  // rad/s
    // dispersion flags
    bool disperse = true;
    // thruster truth model: per-run misalignment and per-command thrust noise.
    // Disabled by default so the ideal geometry remains the reference.
    ThrusterTruthParams thruster_truth;
    // five-source disturbance budget (default: GG on, other four off)
    DisturbanceParams disturbance;
    // allocator path: true = precomputed pseudo-inverse (production),
    // false = legacy per-step JacobiSVD solve (kept for A/B validation)
    bool cached_alloc = true;
    // instrumentation
    bool timing = false;   // when true, collect the full timing registry
    // integration step during the track phase (s); detumble/slew always use 0.1
    double track_dt = 1.0;
    double track_duration_s = 0.0;  // 0 uses the standard two-orbit duration
    // The settle phase (detumble + slew) is integrated and sensed faster
    // than the control loop: the attitude loop runs at 8-13 rad/s, which at
    // dt=0.1 s is 0.8-1.3 rad of phase advance per sample.
    int settle_substeps   = 10;   // plant sub-steps per control interval (100 Hz)
    // Reference rate limit in track [rad/s]; 0 = off (lab/ABI default)
    double track_ref_rate_max = 0.0;
    // Guidance blend of the commanded target [rad/s]; 0 disables
    double point_blend_rate = 0.0;
    // Retarget look-ahead threshold [rad/s]; 0 disables
    double track_fine_rate = 0.0;
    // Manoeuvre gate for the filter's mean-rate (midpoint) predict [rad/s]
    double est_torque_midpoint_rate = 0.0;   // off: no measured gain, see ScenarioSpec
    bool est_update_then_predict = false;    // fuse at the frame epoch, then propagate
    // TESTING ONLY: second independently mounted catalogue tracker
    int    st_secondary = 0;
    // Per-frame dropout of the project tracker (model 0/2).  It interacts with
    // the 10 s *consecutive*-frame acquisition: at 5 % the expected wait for a
    // clean 50-frame run is ~1 min, which is what the residual "85 s gap" is.
    double st_dropout_prob = 0.05;
    double st2_mount_cant_deg = 90.0;
    double st2_mount_azim_deg = 180.0;
    // QRAUKF process-model options (see QraUkfParams)
    int thruster_preset = 0;   // 0 = 0.5 N, 1 = 50 mN, 2 = 20 mN (same geometry)
    int qraukf_torque_midpoint   = 0;   // mean-rate predict with the commanded torque
    double qraukf_torque_scale   = 1.0; // v2 feedforward scale on that term
    double qraukf_torque_lead    = 0.0; // torque-command lead [fraction of dt]
    int qraukf_reset_consistent  = 3;   // agreeing rejects before a divergence reset
    int settle_ctrl_decim = 10;   // plant sub-steps between control updates
    // step-aware (backward-Euler equivalent) PD gains; false = legacy explicit PD
    bool implicit_pd = true;
    // attitude-error parameterisation: 0 = quaternion vector, 1 = MRP,
    // 2 = continuous long-path quaternion, 3 = Basilisk MRP feedback
    int att_error_form = 0;
    // Reaction-wheel actuator (behind a flag).
    bool use_rw = false;
    double rw_tau_max = 0.1;
    double rw_momentum_max = 0.1;
    bool feedforward_mag = false;
    // Analytic feedforward: tau_ff = I*alpha_ref + omega_ref x I*omega_ref
    // computed from the analytically known target LOS trajectory.
    bool feedforward_analytic = false;
    // Integral clamp for the MRP feedback (Basilisk mrpFeedback integralLimit).
    double pd_integral_limit = 0.5;
    // Track-KPI entry gate (diagnostic): accumulate the pointing-cone KPI only
    // after the sun-pointing angle has stayed <= this cone for the hold time.
    // Zero disables the gate (legacy KPI).
    double track_entry_gate_deg = 0.0;
    double track_entry_hold_s = 0.0;
    double track_entry_rate_tol = 0.0;
    // Scale only the track phase?  Since the L1 allocator gives the plant its
    // full authority, the detumble/slew loop (dt=0.1) needs the step-aware
    // scaling too: with the raw explicit PD it limit-cycles at +/-0.15 rad/s
    // and the mission never leaves the detumble phase.
    bool implicit_track_only = false;
    // per-axis body torque command limit (Nm); clipping well below the
    // allocator saturation region avoids clamp-induced slew limit cycles
    double tau_max = 0.1;
    // orbit injection dispersion: the 3-sigma envelope on each ECI axis.
    // The draw is a white Gaussian truncated at 3 sigma (see
    // cpp/simulation/sad_dispersion.h); disp_flat switches to the baseline
    // uniform law, which is the conservative bracket of the requirement.
    double disp_r_m = 1000.0;    // 3-sigma envelope, m, on each position axis
    double disp_v_mps = 0.5;     // 3-sigma envelope, m/s, on each velocity axis
    bool   disp_flat = false;
    // integrator backend: false = fixed-step RK4 (baseline), true = Heyoka
    bool use_heyoka = false;
    // thruster handling mode:
    //   0 = pseudo-inverse + negative clamp (legacy; delivers half the wrench)
    //   1 = direct commanded torque (no thruster allocation; fuel not comparable)
    //   2 = smooth torque-preserving pair allocator (legacy A/B)
    //   3 = L1 block allocator (production: exact, propellant-optimal)
    int thruster_mode = 3;
    // Orbit radius hold (REQ-001 option b): the in-flight half of the radius
    // requirement.  Defaults to the "residual keeper" setting -- it only
    // burns when the energy error is already worse than the deadband, so the
    // nominal case costs ~0.1 g and a launcher that misses spec is corrected
    // instead of lost.  The radial servo is off: it buys 0.1 km of radius and
    // costs 3x the propellant.
    double phase_semimajor_offset_m = 0.0;
    double phase_start_s = 0.0;
    double phase_end_s = 0.0;
    bool orbit_hold = true;
    double orbit_hold_deadband_m = 0.0;     // radial deadband [m] (servo off)
    double orbit_hold_a_deadband_m = 1000.0;// energy deadband [m]
    double orbit_hold_k_a = 1e-4;           // energy servo gain [1/s^2]
    double orbit_hold_k_x = 0.0;            // radial position gain [1/s^2]
    double orbit_hold_k_xd = 0.0;           // radial rate gain [1/s]
    double orbit_hold_max_accel = 0.125;    // acceleration limit [m/s^2]
    // ---- attitude estimator (scaled UKF, Basilisk parameterisation) ----
    bool att_ukf = false;                   // run the star-tracker + IMU estimator
    bool est_track_only = false;            // run the estimator only in the track phase
    // When true, the controller uses the estimator's q_hat instead of the
    // true state.  Requires att_ukf or est_qraukf to be enabled.
    bool ctrl_use_est = false;
    bool ctrl_predict = false;            // one-step q_hat prediction (off: see R_ADAPT_PROPOSAL 8.10)
    bool ctrl_predict_true_rate = false;  // DIAGNOSTIC: predict with the true rate
    bool ctrl_use_imu_rate = false;       // DIAGNOSTIC: D on the IMU rate
    bool ctrl_predict_truth = false;      // same prediction applied to the truth state
    double est_primary_sigma_scale = 1.0;
    bool est_command_midpoint = false;    // align the attitude propagation over the plant step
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
    bool lqg_ordering = false;            // proper LQG: filter predict+measure before controller
    bool ctrl_use_est_rate = false;       // controller uses estimator omega_hat for rate
    double ctrl_attitude_window_s = 0.0;  // 0 publishes the raw QRAUKF attitude
    bool ctrl_attitude_tracker_fit = false;
    double tracker_fit_pair_sigma_arcsec = 6.5;
    double tracker_fit_drift_sigma_arcsec_s = 0.;
    bool ctrl_attitude_window_rate = false;  // differentiate the transported mean correction
    bool ctrl_attitude_window_linear = false;  // fit transport drift at the current epoch
    double ctrl_transport_rate_tau_s = 0.;
    double ctrl_attitude_weight_tau_s = 0.;  // 0 uses uniform window weights
    bool ctrl_delay = false;              // diagnostic: delay controller q_current by 1 step
    // Decimate the star-tracker + IMU + UKF chain to the control rate.
    // Behaviour change: est_* KPIs differ; mission KPIs are unaffected.
    bool est_decimate = false;
    bool est_ideal_rate = false;   // DIAGNOSTIC: true body rate into the filter
    // The estimator's rate source:
    //   1  the star tracker + the IMU (the validated design).
    //   2  the star tracker only: there is *no IMU*, and the rate comes from
    //      the control output (the commanded body torque) propagated through
    //      the rigid-body model by the filter.  The filter is told the
    //      commanded torque, not the applied one, so the difference between
    //      them is a model error it has to absorb.
    //   3  both: the torque model gives the nominal rate and the IMU
    //      measures the rate error against it.
    //   4  hybrid-feedforward: the IMU is the rate source and the actuator
    //      enters only as the commanded-torque midpoint feedforward (no
    //      actuator rate state, no rate measurement).  Experimental.
    int  est_variant = 1;
    // Select the QRAUKF (QRAUKF-001) instead of the scaled-UKF AttUkf.  The
    // two share the input/output contract and the est_* KPIs; only the filter
    // in the sensor chain changes.
    bool est_qraukf = false;
    // ---- online QRAUKF tuning (QRAUKF-002) -----------------------------
    // Record the track-phase fused measurement stream and hand it to an
    // external optimiser at horizon boundaries.  Off by default: the
    // off-line preset is bit-identical when this is false.
    bool   online_tune        = false;
    int    online_horizon     = 1000;
    int    online_min_updates = 200;
    int    online_nis_window  = 50;
    double online_nis_gate    = 16.27;
    double qraukf_alpha = 0.02;
    double qraukf_beta  = 2.0;
    double qraukf_kappa = 0.0;
    double qraukf_gamma = 30.0;
    double qraukf_q_obs = 1e-8;
    double qraukf_q_gyro = 1e-8;
    double qraukf_q_bias = 1e-10;
    // star-tracker bias state (9-state QRAUKF)
    double qraukf_q_st = 1.63e-15;         // bias random walk [rad^2/s]
    double qraukf_p0_st = 2.35044305390979e-9;  // (10 arcsec)^2 [rad^2]
    // Number of tracker-bias blocks: 1 = the 9-state filter (default,
    // flight), 2 = per-head states for the fused pair (12 states).
    int    qraukf_n_st_heads = 1;
    double qraukf_p0_att = 1e-8;
    double qraukf_p0_bias = 1e-8;
    double qraukf_gate_sigma = 5.0;
    double qraukf_gate_bias_sigma = 3.0;
    double qraukf_huber_delta = 3.0;
    double qraukf_rho = 0.1;
    bool   qraukf_adapt = true;
    // EXPERIMENTAL: first-order tangent-space time update (see
    // QraUkfParams::tangent_predict).  Off by default.
    bool   qraukf_tangent_predict = false;
    bool   qraukf_skip_zero_predict = false;
    // DIAGNOSTIC: initialise the tracker-bias state (and optionally the
    // attitude) from the drawn truth at this mission time [s]; 0 = off.
    // Used to ask "what would the NIS be if the bias guess were the truth?".
    double qraukf_seed_truth_t_s = 0.0;
    double qraukf_seed_truth_t2_s = 0.0;
    // ---- truth-free calibration maneuver (ScenarioSpec) -----------------
    // 570 s closed three-axis blocks starting at maneuver_t0_s and (optionally)
    // maneuver_t2_s; 0 = off.  See ScenarioSpec::maneuver_t0_s for the
    // sequence.  Both blocks share the hold/slew/angle parameters.
    double maneuver_t0_s = 0.0;
    double maneuver_t2_s = 0.0;
    std::vector<double> inertia_coast_start_s;  // 2 s excitation, then 10 s torque-free coast
    std::vector<double> maneuver_starts_s;
    std::vector<double> common_bias_update_epochs_s;
    std::vector<std::array<double, 3>> common_bias_updates;
    double maneuver_hold_s = 30.0;
    double maneuver_slew_s = 60.0;
    std::array<int, 3> maneuver_axes{{1, -2, 3}};
    double maneuver_angle_deg = 90.0;
    // DIAGNOSTIC: skip the per-head gauge projection (b2 = -b1).  With this on
    // the seeded truth stays in the bias blocks; off is the production gauge.
    bool   qraukf_disable_gauge = false;
    // Adapt-then-freeze: stop updating R after this many accepted samples
    // (0 = continuous).  Continuous adaptation makes the gain fluctuate
    // and costs ~2" of quiet error at the two-head design point.
    int    qraukf_adapt_freeze = 0;
    bool   qraukf_jae_fault_detect = false;
    double qraukf_jae_chi2_threshold = 11.34;
    double qraukf_p0_rate = 2.5e-3;
    double qraukf_q_rate = 1e-6;
    double qraukf_q_att = 1e-8;
    double qraukf_r_rate = 1e-6;
    bool   qraukf_disturbance_feedforward = false;
    double qraukf_inertia_error_pct = 0.07;
    double ukf_alpha = 0.02;                // Basilisk's recommended value
    double ukf_beta  = 2.0;                 // Basilisk's recommended value
    double ukf_kappa = 0.0;                 // Basilisk's recommended value
    double ukf_gamma = 100.0;              // process-noise scale (the tuning knob)
    double ukf_q_obs = 1e-8;                // measurement noise variance [rad^2]
    double ukf_q_gyro = 1e-10;              // attitude random walk (IMU mode)
    double ukf_q_bias = 1e-12;              // gyro bias random walk (IMU mode)
    double ukf_p0_att = 1e-4;               // initial attitude variance [rad^2]
    double ukf_p0_bias = 1e-6;              // initial bias variance (IMU mode)
    double ukf_gate_sigma = 5.0;            // innovation gate [sigma]
    // The actuator mode's own parameters.
    double ukf_p0_rate = 2.5e-3;            // initial rate-error variance
    double ukf_q_rate = 1e-6;               // rate-error random walk
    double ukf_q_att = 1e-8;                // attitude random walk (actuator mode)
    double ukf_r_rate = 1e-6;               // rate-measurement noise (variant 3)
    double heyoka_tol = 1e-12;  // Taylor adaptive tolerance
    bool track_embedded = false;
    double track_sample_dt = 10.0;
    bool heyoka_compact = false;
    // ---- attitude filter bank (Lab 2 Task 6 architecture) ----------------
    // est_bank_n = 1 is the single filter of today; > 1 adds members 1..3,
    // scheduled on the *measured rate* (deg/s) and the age of the last fused
    // frame (s).  Every number here is an optimiser free variable.
    int    est_bank_n = 1;
    double bank_w_lo = 0.5;      // full tracker performance below [deg/s]
    double bank_w_hi = 3.0;      // tracker blind above           [deg/s]
    double bank_coast_enter = 0.5;   // s since the last fused frame
    double bank_coast_exit  = 0.2;   // hysteresis
    bool   bank_handover = true;
    BankMemberBatch bank1, bank2, bank3;

    // star tracker model: 0 = Basilisk starTracker, 1 = Terma T1,
    // 2 = catalogue (pseudo-realistic: star vectors + Wahba)
    int star_tracker_model = 0;
    // catalogue sensor mounting, the knobs optimization/st_mounting.py tunes:
    // boresight cant from body +Z and azimuth about +Z, both in degrees
    // (45, 0) = the lab mounting z_S = [1 0 1]/sqrt(2)
    // catalogue size: the star density drives the per-frame Wahba error
    // (sigma ~ 1/sqrt(N_stars in FOV)), so it is the lever on the angle floor.
    int    st_n_cat = 1500;
    // floor on the catalogue tracker's attitude sigma [rad]; 0 keeps the sensor's
    // own band table.  Diagnostic: the frame error can be traced to this input.
    double st_sigma_static = -1.0;
    double st_noise_scale = 1.0;   // DIAGNOSTIC: 0 = noiseless frame solve

    // ---- performance star-tracker replica (star_tracker_model = 3) ------
    // Calibrated from the catalogue model (st_performance_v2.json).  The
    // flat 3-vectors are the per-run body-bias samples in degrees.
    std::vector<double> st_perf_bias_deg;    // primary head, 3 per sample
    std::vector<double> st_perf_bias2_deg;   // secondary head
    std::vector<double> st_perf_sigma_deg;   // 6: primary xyz, secondary xyz
    double st_perf_bad_stars = 0.0;          // too-few-stars probability
    double st_perf_sigma_report = 1e-4;      // reported 1-sigma [rad]
    std::vector<double> st_perf_white_deg;   // empirical residual samples
    std::vector<double> st_perf_white2_deg;  // secondary (scaled)
    std::vector<unsigned> st_perf_seeds;      // calibration seed order
    int st_perf_white_run_len = 0;           // samples per run
    // DIAGNOSTIC: white rate noise on the D input [deg/s per axis].
    double ctrl_rate_noise_sigma_deg_s = 0.0;
    double ctrl_rate_delay_steps = 0.0;  // DIAGNOSTIC: fractional D-rate delay
    double ctrl_rate_extrap_steps = 0.0; // DIAGNOSTIC: half-step extrapolation
    // DIAGNOSTIC: scale the sigma REPORTED to the filter, noise unchanged
    // (a fixed-noise R sweep).
    double st_sigma_report_scale = 1.0;
    // ---- exposure streak (opt-in: star_tracker_model = 4, or the flag) ---
    // L = |omega| t_exp / IFOV; sigma_c = sqrt((L/sqrt12)^2+psf^2) IFOV;
    // sigma_eff = sqrt(band^2 + sigma_c^2).  Stars are lost for L >
    // st_streak_max_px.  Default off: the flight path is unchanged.
    bool   st_streak = false;
    double st_streak_t_exp = 0.02;         // exposure [s]
    double st_streak_ifov = 1.7044230976507124e-4; // 20 deg / 2048 px [rad/px]
    double st_streak_psf_sigma_px = 0.6;   // optical PSF sigma [px]
    double st_streak_max_px = 2.0;         // star-loss knee [px]
    // DIAGNOSTIC: white attitude noise (per axis, deg) on the control input
    double ctrl_noise_sigma_deg = 0.0;
    int ctrl_lead_ref_steps = 0;
    std::array<double, 3> ctrl_st_common_bias{{0., 0., 0.}};
    double ctrl_st_common_bias_epoch_s = 0.0;
    std::array<double, 3> ctrl_st_common_bias_second{{0., 0., 0.}};
    double ctrl_st_common_bias_second_epoch_s = 0.0;
    int ctrl_est_shift_steps = 0;
    // catalogue tracker drawn bias envelope per axis [rad]; 0 = no bias run
    double st_bias_max = 4.84813681109536e-05;  // 10 arcsec
    double st_mount_cant_deg = 45.0;
    double st_mount_azim_deg = 0.0;
    // IMU model: 0 = Basilisk-style, 1 = Safran STIM277H
    int imu_model = 0;
    double imu_noise_scale = 1.0;  // DIAGNOSTIC: 0 = perfect gyro (no ARW/bias)
    // Pointing target mode: 0 = sun (default), 1 = Earth (nadir/zenith).
    int point_mode = 0;
    // Earth pointing direction: false = nadir (toward Earth), true = zenith.
    bool earth_pointing_zenith = false;
    double earth_target_lon_deg = 0.0;
    double earth_target_lat_deg = 0.0;
    // Pointing-error KPI: requirement half-cone [deg] and whether to hold
    // nadir while the ground target is below the horizon.
    double point_cone_deg = 15.0;
    double point_ground_cone_deg = 1.0;
    int point_error_mode = 0;    // 3 = ground-error correction, 4 = rotating valley, 5 = geometry lead, 6 = PID rollout, 7 = distance-weighted rollout
    double ground_outer_gain = 0.35;
    double ground_prediction_s = 1.6;
    double ground_pass2_weight = 1.0;
    double ground_requirement_m = 0.0;  // positive enables per-orbit coverage and r95
    double cascade_outer_K = 3.0;
    double cascade_outer_P = 0.0;
    double cascade_outer_Ki = 0.0;
    bool point_axis_kpi = false;
    double point_axis_floor_deg = 1.0;
    bool lab10_detumble = false;
    bool lab10_pointing = false;
    int point_controller = 0;  // 0 = PID, 1 = task PD, 2 = direct intercept, 3 = direct with low-elevation control
    double intercept_horizon_s = 1.0;
    double intercept_capture_m = 25.0;
    double intercept_low_horizon_s = 0.5;
    double intercept_low_capture_m = 10.0;
    double intercept_torque_fraction = 0.25;
    double point_task_lambda = 1e-6;
    double point_task_floor_deg = 1.0;
    double point_task_kp_cross = 0.5;
    double point_task_kp_inplane = 0.5;
    double point_task_kd_cross = 2.0;
    double point_task_kd_inplane = 2.0;
    double point_task_ki_cross = 0.0;
    double point_task_ki_inplane = 0.0;
    int point_controller_v2 = 0;
    double point_los_gain_cross = 1.0;
    double point_los_gain_inplane = 1.0;
    bool identity_attitude = false;
    bool point_hold_nadir = true;
    double point_lead_s = 0.0;      // predictive hand-over lead [s]
    double point_lead2_s = -1.0;    // second-pass lead [s]; -1 = point_lead_s
    double point_blend_settle_s = 0.0; // bounded hand-over duration [s]
    // TESTING: roll about the target line of sight to keep the tracker off the
    // Earth's limb (see ScenarioSpec::point_roll_avoid).
    // DIAGNOSTIC: reset the estimator at this mission time [s]; 0 = never.
    double est_reset_t_s = 0.0;
    bool   point_roll_avoid = false;
    double point_roll_max_deg = 40.0;
    double point_roll_rate_deg_s = 0.5;
    double point_roll_margin_deg = 5.0;
    double point_roll_release_deg_s = 0.0;  // <=0: same as the engage rate
    // Manoeuvre budget: maximum bias engagements, dwell between them.
    int    point_roll_n = 0;
    double point_roll_dwell_s = 0.0;
    bool point_hold_los = false;      // hold the last valid ground LOS instead
    // record full trajectory history (for Vizard playback)
    bool record_history = false;
    bool record_torque_diag = false;  // offline-only plant/model comparison
    // Also record the filter's innovation / R / S per fused sample (see
    // ScenarioSpec::record_filter_diag); requires record_history.
    bool record_filter_diag = false;
    // Optional live NRLMSISE-00 + IGRF-13 environment, evaluated in C++ once
    // per control interval.  When enabled, run_mission_batch installs the
    // provider on every run; an explicit EnvironmentProvider argument wins.
    ExternalEnvironmentParams external_environment;
    // which run's history to record when record_history is set (0 = first run)
    int history_run = 0;
    // Global run-index offset.  A chunked Monte Carlo calls run_mission_batch
    // with N runs and run_offset = the first global run index, so the
    // dispersion stream splitmix64(seed*K + run_global) is exactly the one a
    // single long N_total call would use (common random numbers across chunks).
    int run_offset = 0;
};

// Fine-grained timing payload returned alongside the KPIs.
struct BatchTiming {
    bool enabled = false;
    double batch_ms = 0.0;
    long long steps = 0;
    std::array<long long, 3> phase_steps{};      // detumble, slew, track
    std::array<double, TCount> ns{};
    std::array<long long, TCount> calls{};
    std::array<double, TCount * 3> phase_ns{};   // [slot*3 + phase]
    std::array<long long, TCount * 3> phase_calls{};
    std::vector<double> run_ms;                  // per-run wall time
    std::vector<double> run_setup_ms;            // per-run construction
    std::vector<double> run_dispersion_ms;       // per-run dispersion draws
    std::vector<int> run_steps;                  // per-run integration steps
    std::vector<std::array<int, 3>> run_phase_steps; // per-run steps per phase
    long long heyoka_track_steps = 0;
    double heyoka_track_min_step = 0.0;
    double heyoka_track_max_step = 0.0;
    int failed_runs = 0;
    int reached_runs = 0;
};

struct BatchResult {
    std::vector<double> final_rate;
    std::vector<double> fuel_used;
    std::vector<double> detumble_settle;
    std::vector<double> slew_settle;
    std::vector<double> orbit_err;
    std::vector<double> box_max;
    // track pointing: body +X angle to the sun, degrees, over the track phase
    std::vector<double> track_ang_mean;
    std::vector<double> track_ang_max;
    // pointing error against the commanded track target (Sun in point_mode 0,
    // Earth ground point in point_mode 1), degrees.  NaN when there is no
    // visible-target sample.
    std::vector<double> point_ang_rms;
    std::vector<double> point_raw_rms_deg;
    std::vector<double> point_raw_max_deg;
    std::vector<double> point_ground_rms_m;
    std::vector<double> point_ground_mean_m;
    std::vector<double> point_ground_max_m;
    std::vector<double> point_ground_p50_m;
    std::vector<double> point_ground_p68_m;
    std::vector<double> point_ground_p95_m;
    std::vector<std::array<double, 2>> ground_pass_r95_m;
    std::vector<std::array<double, 2>> ground_pass_coverage;
    std::vector<std::array<long long, 2>> ground_pass_visible;
    std::vector<double> point_axis_cross_p50_m;
    std::vector<double> point_axis_cross_p95_m;
    std::vector<double> point_axis_inplane_p50_m;
    std::vector<double> point_axis_inplane_p95_m;

    std::vector<double> point_ang_mean;
    std::vector<double> point_ang_max;
    std::vector<double> point_cone_rms;
    std::vector<double> point_cone_max;
    std::vector<double> point_cone_frac;
    std::vector<double> point_visible_frac;
    // attitude-estimation error (the UKF estimate against the truth)
    std::vector<double> est_att_rms;
    std::vector<double> est_att_max;
    std::vector<double> est_att_rms_track;
    std::vector<double> est_att_rms_settle;
    // measurement-availability split (see SingleRun::Diagnostics)
    std::vector<double> est_att_rms_obs;
    std::vector<double> est_att_rms_quiet;

    std::vector<double> est_att_rms_coast;
    std::vector<double> est_t_first_fix;
    std::vector<double> est_t_max;
    std::vector<double> st_meas_rms;
    std::vector<double> st_meas_max;
    // in-band frames only: what the mounting actually buys
    std::vector<double> st_meas_rms_band;
    std::vector<double> st_meas_max_band;
    // control smoothness (see SingleRun::RunSummary)
    std::vector<double> ctrl_accel_rms_settle_deg_s2;
    std::vector<double> ctrl_accel_rms_track_deg_s2;
    std::vector<double> ctrl_accel_max_settle_deg_s2;
    std::vector<double> ctrl_accel_max_track_deg_s2;
    std::vector<double> ctrl_rate_max_settle_deg_s;
    std::vector<double> ctrl_rate_max_track_deg_s;
    std::vector<double> thr_fire_frac_settle;
    std::vector<double> thr_fire_frac_track;
    std::vector<double> thr_switch_per_s_settle;
    std::vector<double> thr_switch_per_s_track;
    std::vector<double> ctrl_jerk_rms_settle_deg_s3;
    std::vector<double> ctrl_jerk_rms_track_deg_s3;
    std::vector<double> settle_blind_frac;
    std::vector<double> st_max_outage_s;
    std::vector<double> st_frames_total;
    std::vector<double> st_frames_valid;
    std::vector<double> st_bad_rate;
    std::vector<double> st_bad_stars;
    std::vector<double> st_bad_sun;
    std::vector<double> st_bad_earth;
    std::vector<double> st_unacquired;
    std::vector<double> st_dropout;
    std::vector<double> st_failed;



    std::vector<double> est_att_rms_detumble;
    std::vector<double> est_att_rms_slew;
    std::vector<double> est_att_max_detumble;
    std::vector<double> est_att_max_slew;
    std::vector<double> est_att_max_track;
    std::vector<double> est_bias_rms;
    // 9-state QRAUKF star-tracker-bias diagnostics.  The estimate and the
    // drawn bias of each head are 3-vectors in the body frame [rad]; the
    // error RMS is against the primary (head 1) and, when the second head is
    // fused, against head 2.  NaN when the filter is not QRAUKF.
    std::vector<double> est_st_bias_hat;     // 3 per run
    std::vector<double> est_st_bias2_hat;    // 3 per run (secondary head)
    std::vector<double> est_st_bias_drawn;   // 3 per run (primary head)
    std::vector<double> est_st_bias2_drawn;  // 3 per run (secondary head)
    std::vector<double> est_st_bias_err_rms; // per run [rad]
    std::vector<double> est_st_bias2_err_rms; // per run [rad], NaN if no head 2
    // R-adaptation diagnostic (record_filter_diag): 3+3+9 per sample, the
    // selected history run only.
    std::vector<double> hist_st_avg_err_deg;
    std::vector<double> hist_filt_t;
    std::vector<double> hist_filt_innov;
    std::vector<double> hist_filt_innov2;
    std::vector<double> hist_filt_r;
    std::vector<double> hist_filt_S;
    std::vector<double> hist_filt_S_full;   // 36 per sample, 6x6 row-major
    std::vector<int>    hist_filt_nz;       // 1 per sample (3 or 6)
    std::vector<int>    hist_filt_heads;    // 1 per sample (head bit mask)
    std::vector<double> hist_filt_st_bias; // 6 per sample (pre-update bias)
    std::vector<double> hist_filt_qpred;   // 4 per sample (predicted attitude)
    std::vector<double> est_st_bias_diff_err_rms;  // per run [rad], NaN if < 2 heads
    std::vector<double> est_nis_diff_per_dof;      // R-mode NIS / 3
    std::vector<double> est_nis_common_per_dof;    // P-mode NIS / 3
    std::vector<double> st_geom_frac;   // catalogue tracker geometric duty
    // exposure-streak diagnostics, one value per run (NaN when unavailable)
    std::vector<double> st_streak_px;   // mean L over frames [px]
    std::vector<double> st_sig_geom;    // mean sigma_c over frames [rad]
    std::vector<double> st_n_st;        // mean stars per frame
    // filter bank, N x 4 row-major: per-member RMS/worst error [deg] and the
    // fraction of steps each member was the published estimate
    std::vector<double> bank_rms, bank_max, bank_pub;
    // consistency diagnostics, one value per run (NaN when unavailable)
    std::vector<double> est_nis_mean;
    std::vector<double> est_nis_track_mean;
    std::vector<double> est_nis_cover95;
    std::vector<double> est_nees_mean;
    std::vector<double> est_nees_track_mean;
    std::vector<double> est_nees_cover95;
    std::vector<double> est_nees_att_mean;
    std::vector<double> est_nees_att_track_mean;
    std::vector<double> est_nees_att_cover95;
    std::vector<long long> jae_faults;
    std::vector<int> reached_track;
    std::vector<int> failed;
    // Gate state: whether the settled-tracking entry gate opened, and how many
    // settled samples accumulated after it opened.
    std::vector<int> track_gate_open;
    std::vector<long long> track_gate_count;
    std::vector<double> track_gate_ang_max;
    BatchTiming timing;

    // optional full trajectory history (populated only when
    // BatchParams::record_history is set, for the first run)
    bool has_history = false;
    std::vector<double> hist_t;
    std::vector<double> hist_r;   // 3 per step
    std::vector<double> hist_v;   // 3 per step
    std::vector<double> hist_q;   // 4 per step
    std::vector<double> hist_w;   // 3 per step
    std::vector<double> hist_omega_imu;  // 3 per step: last IMU sample
    std::vector<double> hist_thr; // n_thr per step
    std::vector<double> hist_qhat; // 4 per step (QRAUKF estimate)
    std::vector<double> hist_tau_cmd;   // 3 per step: commanded torque
    std::vector<double> hist_actuator_tau, hist_model_tau, hist_net_tau;
    std::vector<double> hist_feedback_rate, hist_feedback_q;
    std::vector<double> hist_window_raw_q, hist_window_samples;
    std::vector<double> hist_window_gyro_q;
    Vec3 plant_inertia_diag = Vec3::Zero();
    std::vector<double> hist_bias_hat;  // 3 per step: estimated rate error (QRAUKF)
    std::vector<double> hist_st_bias_hat; // 3 per step: tracker-bias estimate (QRAUKF)
    std::vector<int> hist_est_valid; // 1 per step: filter initialized
    std::vector<double> hist_est_err_deg; // 1 per step: estimate error at filter time
    std::vector<double> hist_st_err_deg;
    std::vector<double> hist_st_diff_err_deg;  // 1 per step
    std::vector<double> hist_st_err1_deg;
    std::vector<double> hist_st_err2_deg;
    std::vector<double> hist_q1;   // 4 per step
    std::vector<double> hist_q2;   // 4 per step
    std::vector<double> hist_q_frame;     // 4 per step
    std::vector<double> hist_qhat_frame;  // 4 per step  // 1 per step: tracker frame error (NaN if none)
    std::vector<double> hist_st_valid;    // 1 per step: the frame's valid flag
    std::vector<double> hist_st_err_vec;  // 3 per step: frame error rotvec, body [deg]
    std::vector<double> hist_st_frame_err; // 1 per step: frame vs the truth it was solved from
    std::vector<double> hist_st_n_st;      // 1 per step: stars per frame
    std::vector<double> hist_point_ang_deg; // 1 per step: pointing error to target (deg)
    std::vector<double> hist_point_vis;     // 1 per step: ground target above horizon
    std::vector<double> hist_point_raw_ang_deg; // 1 per step: error to the raw target (deg)
    std::vector<double> hist_point_ground_m;    // 1 per step: ground distance [m]
    std::vector<double> hist_point_axis_cross_m;
    std::vector<double> hist_point_axis_inplane_m;
    std::vector<double> hist_point_alt_ang_deg; // 1 per step: same, transposed DCM
    std::vector<double> hist_point_raw_dir;     // 3 per step: point_raw_i_
    std::vector<double> hist_kpi_q;             // 4 per step: attitude at the KPI
    std::vector<double> hist_point_roll_deg;    // 1 per step: roll bias about +X (deg)
    std::vector<double> hist_cons_t;      // measurement-time timestamps
    std::vector<double> hist_nis;         // 1 per filter sample
    std::vector<double> hist_nees;        // 1 per filter sample (6-DOF)
    std::vector<double> hist_nees_att;    // 1 per filter sample (3-DOF)
    int hist_n_thr = 0;
};

// Called at every on-line horizon boundary with the recorded track-phase
// stream (13 doubles per fused update) and the parameters currently running.
// Returns the parameters to apply for the next segment.  Returning `current`
// unchanged leaves the filter alone.
using TunerHook = std::function<QraUkfParams(
    int run, double t, const std::vector<double>& rows,
    const QraUkfParams& current)>;

// Called before the first control step at or after each calibration epoch.
class SingleRun;
using CalibrationHook = std::function<void(std::size_t epoch_index, SingleRun&)>;

// PREFIRE-like 6U preset for the batch driver.  All numbers come from
// sad_disturbance_config.h.
BatchParams prefire_batch_params();

// "Complete" 6U batch preset: all five disturbance sources active, with the
// atmosphere and magnetic field reference values taken from NRLMSISE-00/JB2008
// and IGRF-13 (represented by their reference density/field at the 520 km
// orbit).  To use the real models instead of the reference values, install an
// EnvironmentProvider (sad_disturbance.h) through the run_mission_batch
// overloads below.
BatchParams complete_batch_params();

void run_mission_batch(int N, unsigned seed, const BatchParams &bp, BatchResult &out);

// As above, with the QRAUKF-002 on-line tuning hook.  Requires
// `bp.online_tune`; without it the hook is never called and the result is
// bit-identical to the two-argument form.
void run_mission_batch(int N, unsigned seed, const BatchParams &bp, BatchResult &out,
                       const TunerHook &hook);

// As above, with a live environment provider installed on every run.  The
// provider is called once per control interval and may inject a
// NRLMSISE-00/JB2008 density, an IGRF-13 field, the solar flux or the eclipse
// flag (see EnvironmentProvider in sad_disturbance.h).  Without a provider the
// built-in fallbacks are used and the result is bit-identical to the call
// without one.
void run_mission_batch(int N, unsigned seed, const BatchParams &bp, BatchResult &out,
                       const EnvironmentProvider &env);

// With optional causal calibration at fixed mission epochs.
void run_mission_batch(int N, unsigned seed, const BatchParams &bp, BatchResult &out,
                       const TunerHook &hook, const EnvironmentProvider &env,
                       const std::vector<double>& calibration_epochs = {},
                       const CalibrationHook& calibration = {});

// True when the library was compiled with the optional Heyoka backend.
bool heyoka_available();
} // namespace sad
