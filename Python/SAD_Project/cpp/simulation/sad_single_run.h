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
#include "sad_sensor_safran_imu.h"
#include "sad_env_sun.h"
#include "sad_controller_quat_pd.h"
#include "sad_mission_sequencer.h"
#include "sad_orbit_hold.h"
#include "sad_sensor_imu.h"
#include "sad_att_ukf.h"
#include "sad_qraukf.h"

#include <array>
#include <cmath>
#include <cstdint>
#include <functional>
#include <string>
#include <utility>

namespace sad {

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
    OrbitHoldParams orbit_hold;

    // sensors
    StarTrackerParams star;
    int star_tracker_model = 0; // 0 = Basilisk, 1 = Terma T1
    bool record_history = false;
    IMUParams imu;
    int imu_model = 0; // 0 = Basilisk-style, 1 = Safran STIM277H
    // Pointing target mode: 0 = sun (default), 1 = Earth (nadir/target).
    int point_mode = 0;
    bool earth_pointing_zenith = false;
    double earth_target_lon_deg = 0.0;
    double earth_target_lat_deg = 0.0;
    // star-tracker + IMU attitude estimator (scaled UKF, Basilisk-style
    // parameterisation).  Disabled by default: it is a sensor chain, not part
    // of the control loop.
    AttUkfParams att_ukf;
    // The QRAUKF alternative (QRAUKF-001).  It is a separate filter, selected
    // by setting `enabled` here; when enabled it replaces att_ukf in the
    // sensor chain.  The two share the same input/output contract, so the
    // batch and the telemetry do not care which one is running.
    QraUkfParams qraukf;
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
    bool   ctrl_predict = true;
    // Proper LQG ordering: run filter predict+measure before controller.
    bool   lqg_ordering = false;
    // When true, the controller uses the estimator's omega_hat for rate.
    bool   ctrl_use_est_rate = false;
    // Magnetic-torque feedforward: subtract the expected magnetic torque from
    // the controller command before actuation.
    bool   feedforward_mag = false;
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
    double orbit_err_mean  = 0.0;
    double orbit_box_max   = 0.0;
    // attitude estimation error (the UKF estimate against the truth)
    double est_att_rms_deg = 0.0;   // RMS over the run
    double est_att_max_deg = 0.0;   // worst over the run
    double est_bias_rms    = 0.0;   // RMS gyro-bias error [rad/s]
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
ThrusterParams default_thruster_params();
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

    // ---- history accessors (public, for pybind / batch kernel) ---------
    const std::vector<double>& hist_t()    const { return hist_t_; }
    const std::vector<double>& hist_r()    const { return hist_r_; }
    const std::vector<double>& hist_v()    const { return hist_v_; }
    const std::vector<double>& hist_q()    const { return hist_q_; }
    const std::vector<double>& hist_w()    const { return hist_w_; }
    const std::vector<double>& hist_thr()  const { return hist_thr_; }
    const std::vector<double>& hist_qhat() const { return hist_qhat_; }
    const std::vector<int>& hist_est_valid() const { return hist_est_valid_; }
    const std::vector<double>& hist_est_err_deg() const { return hist_est_err_deg_; }
    const std::vector<double>& hist_tau_cmd() const { return hist_tau_cmd_; }
    const std::vector<double>& hist_bias_hat() const { return hist_bias_hat_; }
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
    // Append one fused QRAUKF update to the on-line tuner buffer.  Must be
    // called immediately after qraukf_step(), while qraukfi_/qraukfo_ still
    // hold that update.  ``dt_filter`` is the filter step (plant rate in the
    // non-LQG path, control rate in the LQG path).
    void record_tuner_row(double dt_filter);
    void finish_summary();
    void latch_fault();
    void validate(const ScenarioSpec& s) const;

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
    IMUState          imu_;
    SafranIMUState    safran_imu_;
    AttUkfState       ukf_;
    QraUkfState       qraukf_;
    QuatPDState       pd_;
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
    Vec4         prev_q_ = Vec4(0,0,0,1);   // for ctrl_delay diagnostic
    bool         est_initialized_ = false;
    double est_err_last_deg_ = std::nan("1");
    std::vector<double> hist_t_;
    std::vector<double> hist_r_;   // 3 per step
    std::vector<double> hist_v_;
    std::vector<double> hist_q_;   // 4 per step
    std::vector<double> hist_w_;   // 3 per step
    std::vector<double> hist_thr_; // n_thr per step
    std::vector<double> hist_qhat_; // 4 per step (QRAUKF estimate)
    std::vector<int> hist_est_valid_; // 1 per step: filter initialized
    std::vector<double> hist_est_err_deg_; // 1 per step: estimate error at filter time
    std::vector<double> hist_tau_cmd_;      // 1 per step: commanded torque (3 per step)
    std::vector<double> hist_bias_hat_;     // 1 per step: estimated rate error (3 per step)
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
