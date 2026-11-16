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
    // body box [m]; used for the legacy inertia derivation.  Set to the
    // PREFIRE 6U envelope by prefire_batch_params().
    double box_x = 0.10, box_y = 0.20, box_z = 0.30;
    // Principal inertia override [kg m^2]; <= 0 means "derive from mass/box"
    // (legacy 6U behaviour).
    double inertia_xx = 0.0, inertia_yy = 0.0, inertia_zz = 0.0;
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
    // The settle phase (detumble + slew) is integrated and sensed faster
    // than the control loop: the attitude loop runs at 8-13 rad/s, which at
    // dt=0.1 s is 0.8-1.3 rad of phase advance per sample.
    int settle_substeps   = 10;   // plant sub-steps per control interval (100 Hz)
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
    bool ctrl_predict = true;             // predict q_hat forward before controller (LQG ordering)
    bool lqg_ordering = false;            // proper LQG: filter predict+measure before controller
    bool ctrl_use_est_rate = false;       // controller uses estimator omega_hat for rate
    bool ctrl_delay = false;              // diagnostic: delay controller q_current by 1 step
    // Decimate the star-tracker + IMU + UKF chain to the control rate.
    // Behaviour change: est_* KPIs differ; mission KPIs are unaffected.
    bool est_decimate = false;
    // The estimator's rate source:
    //   1  the star tracker + the IMU (the validated design).
    //   2  the star tracker only: there is *no IMU*, and the rate comes from
    //      the control output (the commanded body torque) propagated through
    //      the rigid-body model by the filter.  The filter is told the
    //      commanded torque, not the applied one, so the difference between
    //      them is a model error it has to absorb.
    //   3  both: the torque model gives the nominal rate and the IMU
    //      measures the rate error against it.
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
    double qraukf_p0_att = 1e-8;
    double qraukf_p0_bias = 1e-8;
    double qraukf_gate_sigma = 5.0;
    double qraukf_gate_bias_sigma = 3.0;
    double qraukf_huber_delta = 3.0;
    double qraukf_rho = 0.1;
    bool   qraukf_adapt = true;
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
    // star tracker model: 0 = Basilisk starTracker, 1 = Terma T1
    int star_tracker_model = 0;
    // IMU model: 0 = Basilisk-style, 1 = Safran STIM277H
    int imu_model = 0;
    // Pointing target mode: 0 = sun (default), 1 = Earth (nadir/zenith).
    int point_mode = 0;
    // Earth pointing direction: false = nadir (toward Earth), true = zenith.
    bool earth_pointing_zenith = false;
    double earth_target_lon_deg = 0.0;
    double earth_target_lat_deg = 0.0;
    // record full trajectory history (for Vizard playback)
    bool record_history = false;
    // Optional live NRLMSISE-00 + IGRF-13 environment, evaluated in C++ once
    // per control interval.  When enabled, run_mission_batch installs the
    // provider on every run; an explicit EnvironmentProvider argument wins.
    ExternalEnvironmentParams external_environment;
    // which run's history to record when record_history is set (0 = first run)
    int history_run = 0;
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
    // attitude-estimation error (the UKF estimate against the truth)
    std::vector<double> est_att_rms;
    std::vector<double> est_att_max;
    std::vector<double> est_att_rms_track;
    std::vector<double> est_att_rms_settle;
    std::vector<double> est_att_rms_detumble;
    std::vector<double> est_att_rms_slew;
    std::vector<double> est_att_max_detumble;
    std::vector<double> est_att_max_slew;
    std::vector<double> est_att_max_track;
    std::vector<double> est_bias_rms;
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
    BatchTiming timing;

    // optional full trajectory history (populated only when
    // BatchParams::record_history is set, for the first run)
    bool has_history = false;
    std::vector<double> hist_t;
    std::vector<double> hist_r;   // 3 per step
    std::vector<double> hist_v;   // 3 per step
    std::vector<double> hist_q;   // 4 per step
    std::vector<double> hist_w;   // 3 per step
    std::vector<double> hist_thr; // n_thr per step
    std::vector<double> hist_qhat; // 4 per step (QRAUKF estimate)
    std::vector<double> hist_tau_cmd;   // 3 per step: commanded torque
    std::vector<double> hist_bias_hat;  // 3 per step: estimated rate error (QRAUKF)
    std::vector<int> hist_est_valid; // 1 per step: filter initialized
    std::vector<double> hist_est_err_deg; // 1 per step: estimate error at filter time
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

// As above, with both hooks.
void run_mission_batch(int N, unsigned seed, const BatchParams &bp, BatchResult &out,
                       const TunerHook &hook, const EnvironmentProvider &env);

// True when the library was compiled with the optional Heyoka backend.
bool heyoka_available();
} // namespace sad
