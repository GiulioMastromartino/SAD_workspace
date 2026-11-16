#include "sad_single_run.h"

#include "sad_timing.h"
#include "sad_disturbance_config.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace sad {
namespace {

constexpr double kPi = 3.14159265358979323846;

inline int phase_index(MissionPhase p) {
    switch (p) {
        case MissionPhase::Detumble: return 0;
        case MissionPhase::Slew:     return 1;
        default:                     return 2;
    }
}

inline double deg(double rad) { return rad * 180.0 / kPi; }

inline bool all_finite(const Vec3& v) { return v.allFinite(); }
inline bool all_finite(const Vec4& v) { return v.allFinite(); }

// ---------------------------------------------------------------------------
// Configuration identity.  Not a security hash: it exists so that a SimState
// blob is never restored into a differently configured block.
// ---------------------------------------------------------------------------
inline void hash_bytes(std::uint64_t& h, const void* data, std::size_t n) {
    const auto* p = static_cast<const unsigned char*>(data);
    for (std::size_t i = 0; i < n; ++i) {
        h ^= static_cast<std::uint64_t>(p[i]);
        h *= 1099511628211ull;
    }
}

template <typename T>
inline void hash_value(std::uint64_t& h, const T& v) {
    static_assert(std::is_trivially_copyable<T>::value, "hash_value needs POD");
    hash_bytes(h, &v, sizeof(T));
}

inline void hash_vec(std::uint64_t& h, const Vec3& v) { hash_bytes(h, v.data(), sizeof(double) * 3); }
inline void hash_vec(std::uint64_t& h, const Vec4& v) { hash_bytes(h, v.data(), sizeof(double) * 4); }
inline void hash_mat(std::uint64_t& h, const Mat3& m) { hash_bytes(h, m.data(), sizeof(double) * 9); }

template <typename T>
inline void hash_std_vector(std::uint64_t& h, const std::vector<T>& v) {
    static_assert(std::is_trivially_copyable<T>::value, "hash needs POD elements");
    if (!v.empty()) hash_bytes(h, v.data(), sizeof(T) * v.size());
}

} // namespace

// ---------------------------------------------------------------------------
// Validated 6U preset
// ---------------------------------------------------------------------------
ThrusterParams default_thruster_params() {
    // 4 jets on +/-X, 4 on +/-Z, 4 on +/-Y, at the face edges.
    // Rank 6 with full +/- authority.  Same layout as core/config.py.
    static const double POS[12][3] = {
        { 0.05,  0.10, 0.0}, { 0.05, -0.10, 0.0},
        {-0.05,  0.10, 0.0}, {-0.05, -0.10, 0.0},
        { 0.05, 0.0,  0.15}, {-0.05, 0.0,  0.15},
        { 0.05, 0.0, -0.15}, {-0.05, 0.0, -0.15},
        {0.0,  0.10,  0.15}, {0.0,  0.10, -0.15},
        {0.0, -0.10,  0.15}, {0.0, -0.10, -0.15},
    };
    static const double DIR[12][3] = {
        {-1,0,0},{-1,0,0},
        { 1,0,0},{ 1,0,0},
        {0,0,-1},{0,0,-1},
        {0,0, 1},{0,0, 1},
        {0,-1,0},{0,-1,0},
        {0, 1,0},{0, 1,0},
    };

    ThrusterParams tp;
    tp.n = 12;
    tp.pos.resize(12);
    tp.dir.resize(12);
    tp.tmax.assign(12, 0.5);
    for (int i = 0; i < 12; ++i) {
        tp.pos[i] = Vec3(POS[i][0], POS[i][1], POS[i][2]);
        tp.dir[i] = Vec3(DIR[i][0], DIR[i][1], DIR[i][2]);
    }
    tp.isp = 220.0;
    tp.g0  = 9.80665;
    return tp;
}

ScenarioSpec default_scenario() {
    ScenarioSpec s;

    const double mass = 8.0;
    const double LX = 0.10, LY = 0.20, LZ = 0.30;
    const double IX = mass / 12.0 * (LY * LY + LZ * LZ);
    const double IY = mass / 12.0 * (LX * LX + LZ * LZ);
    const double IZ = mass / 12.0 * (LX * LX + LY * LY);

    s.mass    = mass;
    s.inertia = Mat3::Zero();
    s.inertia(0, 0) = IX;
    s.inertia(1, 1) = IY;
    s.inertia(2, 2) = IZ;

    s.q0 = Vec4(0, 0, 0, 1);
    s.w0 = Vec3(0.017453292519943295, 0.008726646259971648, -0.008726646259971648);

    // Validated ACS gains (core/config.py: ACS_*).
    s.pd.detumble_K  = 2.1217161824093567;
    s.pd.detumble_P  = 0.5141029108252019;
    s.pd.detumble_Ki = 0.0073269124935009654;
    s.pd.slew_K      = 2.8043225295862086;
    s.pd.slew_P      = 0.833109326666984;
    s.pd.slew_Ki     = 0.05673288244630313;
    s.pd.track_K     = 5.307858357166902;
    s.pd.track_P     = 46.84842683990454;
    s.pd.track_Ki    = 1.3419646575931495e-06;
    s.pd.inertia     = Vec3(IX, IY, IZ);
    s.pd.implicit_dt = true;
    // The step-aware scaling is applied in every phase: with the L1 allocator
    // the plant has full authority and the raw explicit PD limit-cycles in the
    // detumble phase (the mission never leaves it).
    s.pd.implicit_track_only = false;

    s.tau_max = 0.1;

    s.thrusters = default_thruster_params();
    s.thruster_mode = 3;   // L1 block allocator (production)
    s.cached_alloc  = true;

    s.star.sigma = 1e-4;
    s.star.rate_cap = 0.1;
    s.star.dropout_prob = 0.05;
    s.seed = 12345;

    s.sun.distance = 1.496e11;
    s.sun.year     = 365.25 * 86400.0;
    s.sun.phase0   = 0.5 * 3.141592653589793;
    s.sun.roll_ref = Vec3(1, 0, 0);

    s.mission.detumble_rate_tol = 0.05;
    s.mission.detumble_time_min = 2.0;
    s.mission.slew_angle_tol    = 0.1;
    s.mission.slew_rate_tol     = 0.05;

    // One sample time everywhere: the block does not switch dt by phase.
    s.dt_settle = 0.1;
    s.dt_track  = 0.1;

    // ---- in-flight orbit radius hold (REQ-001 option b) -----------------
    // The "residual keeper" setting: the energy servo only fires when the
    // semi-major-axis error is already worse than the deadband, so the
    // nominal case is nearly free and a launcher that misses the dispersion
    // spec is corrected instead of lost.
    s.orbit_hold.enabled    = true;
    s.orbit_hold.r_ref      = s.R_orbit;  // hold the nominal circular radius
    s.orbit_hold.deadband   = 0.0;      // the radial servo is off
    s.orbit_hold.a_deadband = 1000.0;   // [m]
    s.orbit_hold.k_a        = 1e-4;     // [1/s^2]
    s.orbit_hold.k_x        = 0.0;
    s.orbit_hold.k_xd       = 0.0;
    s.orbit_hold.max_accel  = 0.125;    // [m/s^2] = 1 N on 8 kg

    // ---- star-tracker + IMU attitude estimator (EST-001) ----------------
    // The CMA-ES optimum of optimization/est_optimizer.py, tuned against the
    // *whole mission* (the track phase and the settle phase): the score has
    // to see the regime where the star tracker goes blind, or the filter is
    // tuned for the quiet regime only (EST-001 section 8.1).
    s.att_ukf.enabled         = true;
    s.est_track_only          = false;
    s.att_ukf.alpha           = 0.041754865296506245;
    s.att_ukf.beta            = 2.0;
    s.att_ukf.kappa           = 0.0;
    s.att_ukf.gamma           = 7.890065287076296;
    s.att_ukf.q_obs           = 9.999999936387264e-07;
    s.att_ukf.q_gyro          = 1.3484409821475885e-09;
    s.att_ukf.q_bias          = 1.9369063625900956e-09;
    s.att_ukf.p0_att          = 1e-8;
    s.att_ukf.p0_bias         = 1e-8;
    s.att_ukf.gate_sigma      = 5.0;
    s.att_ukf.gate_bias_sigma = 3.0;
    // The validated rate source: the IMU measures the rate.
    s.att_ukf.rate_source     = sad::AttUkfParams::RateSource::Imu;
    // The actuator variant (the star tracker is the only sensor): the filter
    // propagates its own nominal rate from the commanded torque, so it needs
    // the nominal inertia.
    s.att_ukf.inertia         = Vec3(IX, IY, IZ);
    s.att_ukf.p0_rate         = 2.5e-3;   // the tip-off scale [rad/s]^2
    s.att_ukf.q_rate          = 1e-6;
    s.att_ukf.q_att           = 1e-8;

    // ---- QRAUKF (QRAUKF-001) -------------------------------------------
    // A separate estimator, disabled by default so the production AttUkf
    // trajectory and the golden traces are untouched.  Q defaults follow the
    // Farrenkopf form from the Safran STIM277H gyro spec
    // (q_gyro = ARW^2, q_bias = bias_walk^2); R (q_obs) is initialised from
    // the Terma T1 datasheet static error and adapted on line with tight
    // clamps around the datasheet value.  Q is fixed from spec and is *not*
    // adapted on line (q_factor adaptation removed).  The AttUkf above stays
    // the production filter, so this preset is opt-in.
    s.qraukf.enabled          = false;
    s.qraukf.alpha            = 0.005654771079971104;
    s.qraukf.beta             = 2.0;
    s.qraukf.kappa            = 0.0;
    s.qraukf.gamma            = 37.28870631160345;
    s.qraukf.q_obs            = 1.225e-11;   // Terma T1 static: (3.5e-6)^2 rad^2
    s.qraukf.q_gyro           = 1.90096e-09; // STIM277H ARW^2 = (4.36e-5)^2
    s.qraukf.q_bias           = 1.6e-11;     // STIM277H bias_walk^2 = (4.0e-6)^2
    s.qraukf.p0_att           = 1e-8;
    s.qraukf.p0_bias          = 1e-8;
    s.qraukf.gate_sigma       = 5.0;
    s.qraukf.gate_bias_sigma  = 3.0;
    s.qraukf.huber_delta      = 1.0006600069038458;
    s.qraukf.rho              = 0.1684777281285375;
    s.qraukf.adapt            = true;
    s.qraukf.rate_source      = sad::QraUkfParams::RateSource::Imu;
    // The torque model uses the same unit-inertia reference as the AttUkf:
    // the commanded torque is not the applied torque, and the nominal inertia
    // makes that model error worse, not better (the hybrid's rate-error state
    // absorbs it).  The CMA-ES tuning in results_opt/qraukf_result_*.json was
    // done on this reference.
    s.qraukf.inertia          = Vec3(1.0, 1.0, 1.0);
    s.qraukf.p0_rate          = 2.5e-3;
    s.qraukf.q_rate           = 1e-6;
    s.qraukf.q_att            = 1e-8;

    return s;
}

// ---------------------------------------------------------------------------
// PREFIRE-like 6U disturbance preset.  All orbit, spacecraft and disturbance
// numbers live in sad_disturbance_config.h; this function only maps them onto
// ScenarioSpec.  Controller gains and thruster layout stay at the default 6U
// values, so this preset is for disturbance studies, not a retuned mission.
// ---------------------------------------------------------------------------
ScenarioSpec prefire_scenario() {
    ScenarioSpec s = default_scenario();

    s.R_orbit = prefire::R_ORBIT_M;
    s.mu      = prefire::MU_EARTH_M3_S2;
    s.mass    = prefire::MASS_KG;
    s.inertia = Mat3::Zero();
    s.inertia(0, 0) = prefire::IXX_KGM2;
    s.inertia(1, 1) = prefire::IYY_KGM2;
    s.inertia(2, 2) = prefire::IZZ_KGM2;

    // Circular orbit at the reference inclination.
    constexpr double kPi = 3.14159265358979323846;
    const double inc = prefire::INCLINATION_DEG * kPi / 180.0;
    const double v_circ = std::sqrt(s.mu / s.R_orbit);
    s.r0 = Vec3(s.R_orbit, 0.0, 0.0);
    s.v0 = Vec3(0.0, v_circ * std::cos(inc), v_circ * std::sin(inc));

    s.pd.inertia     = Vec3(prefire::IXX_KGM2, prefire::IYY_KGM2, prefire::IZZ_KGM2);
    s.att_ukf.inertia = s.pd.inertia;
    s.orbit_hold.r_ref = s.R_orbit;
    s.disturbance = prefire::disturbance_params();

    s.thrusters.truth.enabled            = true;
    s.thrusters.truth.sigma_thrust       = prefire::THRUST_SIGMA_REL;
    s.thrusters.truth.sigma_thrust_bias  = prefire::THRUST_SCALE_SIGMA_REL;
    s.thrusters.truth.sigma_misalign_deg = prefire::THRUST_MISALIGN_SIGMA_DEG;
    s.thrusters.truth.seed               = 0u;   // use ScenarioSpec::seed

    return s;
}

// ---------------------------------------------------------------------------
// Public
// ---------------------------------------------------------------------------

double SingleRun::orbital_period() const {
    return 2.0 * kPi * std::sqrt((spec_.R_orbit * spec_.R_orbit * spec_.R_orbit) / spec_.mu);
}

void SingleRun::set_integrator(PlantIntegrator* integ) {
    integ_ = integ ? integ : static_cast<PlantIntegrator*>(&rk4_);
    if (stepped_ || t_ > 0.0) integ_->reset(dyn_);
}

void SingleRun::validate(const ScenarioSpec& s) const {
    auto bad = [](const std::string& msg) { throw std::invalid_argument(msg); };

    if (!(s.mass > 0.0))                     bad("mass must be > 0");
    if (!(s.mu > 0.0))                       bad("mu must be > 0");
    if (!(s.R_orbit > 6.371e6))              bad("R_orbit must be above the Earth's surface");
    if (!(s.tau_max > 0.0))                  bad("tau_max must be > 0");
    if (!(s.dt_settle > 0.0 && s.dt_settle <= 10.0)) bad("dt_settle must be in (0, 10]");
    if (!(s.dt_track  > 0.0 && s.dt_track  <= 10.0)) bad("dt_track must be in (0, 10]");
    if (!(s.t_settle_budget > 0.0))          bad("t_settle_budget must be > 0");
    if (!(s.t_track >= 0.0))                 bad("t_track must be >= 0");
    if (!(s.t_timeout_extra >= 0.0))         bad("t_timeout_extra must be >= 0");
    if (!(s.thrusters.isp > 0.0))            bad("isp must be > 0");
    if (!(s.thrusters.g0 > 0.0))             bad("g0 must be > 0");
    if (!s.q0.allFinite())                   bad("q0 must be finite");
    if (!s.w0.allFinite())                   bad("w0 must be finite");
    if (s.q0.norm() < 0.5)                   bad("q0 must be a usable quaternion");

    // inertia: finite, symmetric, positive definite
    if (!s.inertia.allFinite())              bad("inertia must be finite");
    if ((s.inertia - s.inertia.transpose()).norm() > 1e-9 * s.inertia.norm())
        bad("inertia must be symmetric");
    Eigen::LLT<Mat3> llt(s.inertia);
    if (llt.info() != Eigen::Success || s.inertia.diagonal().minCoeff() <= 0.0)
        bad("inertia must be positive definite");

    // actuators
    const int n = s.thrusters.n;
    if (n < 1 || n > kMaxThrusters) bad("n_thr must be in 1..12");
    if (static_cast<int>(s.thrusters.pos.size())  < n ||
        static_cast<int>(s.thrusters.dir.size())  < n ||
        static_cast<int>(s.thrusters.tmax.size()) < n)
        bad("thruster pos/dir/tmax must have at least n_thr entries");
    for (int i = 0; i < n; ++i) {
        if (!(s.thrusters.tmax[i] >= 0.0)) bad("thr_tmax must be >= 0");
        if (s.thrusters.dir[i].norm() < 0.5) bad("thr_dir must be a unit vector");
    }
    if (s.thruster_mode < 0 || s.thruster_mode > 3) bad("thruster_mode must be 0, 1, 2 or 3");
    if (s.thruster_mode == 2 && n != kMaxThrusters)
        bad("thruster_mode 2 requires the 12-jet geometry");

    // control
    const QuatPDParams& p = s.pd;
    const double gains[9] = {p.detumble_K, p.detumble_P, p.detumble_Ki,
                             p.slew_K,     p.slew_P,     p.slew_Ki,
                             p.track_K,    p.track_P,    p.track_Ki};
    for (double g : gains) if (!(g >= 0.0)) bad("control gains must be >= 0");

    // sensors
    if (!(s.star.sigma >= 0.0))    bad("st_sigma must be >= 0");
    if (!(s.star.dropout_prob >= 0.0 && s.star.dropout_prob <= 1.0))
        bad("st_dropout must be in [0,1]");

    // environment
    if (!(s.sun.distance > 0.0)) bad("sun_distance must be > 0");
    if (!(s.sun.year > 0.0))     bad("sun_year must be > 0");
}

void SingleRun::init(const ScenarioSpec& s) {
    validate(s);
    spec_ = s;
    record_history_ = s.record_history;
    est_initialized_ = false;
    prev_q_ = spec_.q0;
    est_err_last_deg_ = std::nan("1");
    tune_rows_.clear();
    tune_nis_streak_ = 0;

    // --- configuration identity -------------------------------------------
    std::uint64_t h = 1469598103934665603ull;
    hash_value(h, spec_.R_orbit);
    hash_value(h, spec_.mu);
    hash_value(h, spec_.mass);
    hash_mat(h, spec_.inertia);
    hash_vec(h, spec_.q0);
    hash_vec(h, spec_.w0);
    hash_vec(h, spec_.r0);
    hash_vec(h, spec_.v0);
    hash_value(h, spec_.gravity_gradient);
    // Disturbance budget: every field that can change the propagation.
    hash_value(h, spec_.disturbance.gravity_gradient.enabled);
    hash_value(h, spec_.disturbance.drag.enabled);
    hash_value(h, spec_.disturbance.drag.area);
    hash_value(h, spec_.disturbance.drag.cd);
    hash_vec(h, spec_.disturbance.drag.cp_offset_b);
    hash_value(h, spec_.disturbance.drag.rho_ref);
    hash_value(h, spec_.disturbance.drag.h_ref);
    hash_value(h, spec_.disturbance.drag.scale_height);
    hash_value(h, spec_.disturbance.magnetic.enabled);
    hash_vec(h, spec_.disturbance.magnetic.dipole_b);
    hash_value(h, spec_.disturbance.magnetic.b0);
    hash_value(h, spec_.disturbance.magnetic.pole_lat_deg);
    hash_value(h, spec_.disturbance.magnetic.pole_lon_deg);
    hash_value(h, spec_.disturbance.magnetic.gmst0);
    hash_value(h, spec_.disturbance.third_body.enabled);
    hash_value(h, spec_.disturbance.third_body.sun);
    hash_value(h, spec_.disturbance.third_body.moon);
    hash_value(h, spec_.disturbance.solar_radiation.enabled);
    hash_value(h, spec_.disturbance.solar_radiation.area);
    hash_value(h, spec_.disturbance.solar_radiation.cr);
    hash_vec(h, spec_.disturbance.solar_radiation.cp_offset_b);
    hash_value(h, spec_.disturbance.solar_radiation.solar_flux);
    hash_value(h, spec_.disturbance.solar_radiation.c_light);
    hash_value(h, spec_.disturbance.solar_radiation.shadow_earth);
    hash_value(h, spec_.disturbance.solar_radiation.shadow_moon);
    hash_value(h, spec_.pd.detumble_K); hash_value(h, spec_.pd.detumble_P); hash_value(h, spec_.pd.detumble_Ki);
    hash_value(h, spec_.pd.slew_K);     hash_value(h, spec_.pd.slew_P);     hash_value(h, spec_.pd.slew_Ki);
    hash_value(h, spec_.pd.track_K);    hash_value(h, spec_.pd.track_P);    hash_value(h, spec_.pd.track_Ki);
    hash_vec(h, spec_.pd.inertia);
    hash_value(h, spec_.pd.implicit_dt);
    hash_value(h, spec_.pd.implicit_track_only);
    hash_value(h, spec_.tau_max);
    hash_value(h, spec_.thrusters.n);
    hash_value(h, spec_.thrusters.isp);
    hash_value(h, spec_.thrusters.g0);
    hash_value(h, spec_.thrusters.truth.enabled);
    hash_value(h, spec_.thrusters.truth.sigma_thrust);
    hash_value(h, spec_.thrusters.truth.sigma_thrust_bias);
    hash_value(h, spec_.thrusters.truth.sigma_misalign_deg);
    hash_value(h, spec_.thrusters.truth.seed);
    hash_std_vector(h, spec_.thrusters.tmax);
    for (int i = 0; i < spec_.thrusters.n; ++i) {
        hash_vec(h, spec_.thrusters.pos[i]);
        hash_vec(h, spec_.thrusters.dir[i]);
    }
    hash_value(h, spec_.thruster_mode);
    hash_value(h, spec_.orbit_hold.enabled);
    hash_value(h, spec_.orbit_hold.r_ref);
    hash_value(h, spec_.orbit_hold.a_deadband);
    hash_value(h, spec_.orbit_hold.deadband);
    hash_value(h, spec_.orbit_hold.k_a);
    hash_value(h, spec_.orbit_hold.k_x);
    hash_value(h, spec_.orbit_hold.k_xd);
    hash_value(h, spec_.orbit_hold.max_accel);
    hash_value(h, spec_.cached_alloc);
    hash_value(h, spec_.star.sigma);
    hash_value(h, spec_.star.rate_cap);
    hash_value(h, spec_.star.dropout_prob);
    hash_value(h, spec_.imu.gyro_arw[0]);
    hash_value(h, spec_.imu.gyro_bias_walk[0]);
    hash_value(h, spec_.imu.bias_tau);
    hash_value(h, spec_.imu.seed);
    hash_value(h, spec_.att_ukf.enabled);
    hash_value(h, spec_.att_ukf.alpha);
    hash_value(h, spec_.att_ukf.beta);
    hash_value(h, spec_.att_ukf.kappa);
    hash_value(h, spec_.att_ukf.gamma);
    hash_value(h, spec_.att_ukf.q_obs);
    hash_value(h, spec_.att_ukf.q_gyro);
    hash_value(h, spec_.att_ukf.q_bias);
    hash_value(h, spec_.att_ukf.p0_att);
    hash_value(h, spec_.att_ukf.p0_bias);
    hash_value(h, spec_.att_ukf.p0_rate);
    hash_value(h, spec_.att_ukf.q_rate);
    hash_value(h, spec_.att_ukf.q_att);
    hash_vec(h, spec_.att_ukf.inertia);
    hash_value(h, static_cast<int>(spec_.att_ukf.rate_source));
    hash_value(h, spec_.att_ukf.gate_sigma);
    hash_value(h, spec_.qraukf.enabled);
    if (spec_.qraukf.enabled) {
        hash_value(h, spec_.qraukf.alpha);
        hash_value(h, spec_.qraukf.beta);
        hash_value(h, spec_.qraukf.kappa);
        hash_value(h, spec_.qraukf.gamma);
        hash_value(h, spec_.qraukf.q_obs);
        hash_value(h, spec_.qraukf.q_gyro);
        hash_value(h, spec_.qraukf.q_bias);
        hash_value(h, spec_.qraukf.q_rate);
        hash_value(h, spec_.qraukf.q_att);
        hash_value(h, spec_.qraukf.p0_att);
        hash_value(h, spec_.qraukf.p0_bias);
        hash_value(h, spec_.qraukf.p0_rate);
        hash_vec(h, spec_.qraukf.inertia);
        hash_value(h, static_cast<int>(spec_.qraukf.rate_source));
        hash_value(h, spec_.qraukf.gate_sigma);
        hash_value(h, spec_.qraukf.gate_bias_sigma);
        hash_value(h, spec_.qraukf.huber_delta);
        hash_value(h, spec_.qraukf.rho);
        hash_value(h, spec_.qraukf.adapt);
        hash_value(h, spec_.qraukf.r_rate);
        hash_value(h, spec_.qraukf.gate_rate_sigma);
        hash_value(h, spec_.qraukf.r_min);
        hash_value(h, spec_.qraukf.r_max);
        hash_value(h, spec_.qraukf.q_factor_min);
        hash_value(h, spec_.qraukf.q_factor_max);
        hash_value(h, spec_.qraukf.coast_inflate);
        hash_value(h, spec_.qraukf.coast_cap);
        hash_value(h, spec_.qraukf.ca_model);
    }
    hash_value(h, spec_.est_track_only);
    hash_value(h, spec_.seed);
    hash_value(h, spec_.sun.distance);
    hash_value(h, spec_.sun.year);
    hash_value(h, spec_.sun.phase0);
    hash_vec(h, spec_.sun.roll_ref);
    hash_value(h, spec_.mission.detumble_rate_tol);
    hash_value(h, spec_.mission.detumble_time_min);
    hash_value(h, spec_.mission.slew_angle_tol);
    hash_value(h, spec_.mission.slew_rate_tol);
    hash_vec(h, spec_.q_slew);
    hash_value(h, spec_.dt_settle);
    hash_value(h, spec_.dt_track);
    hash_value(h, spec_.track_entry_gate_deg);
    hash_value(h, spec_.track_entry_hold_s);
    hash_value(h, spec_.track_entry_rate_tol);
    hash_value(h, spec_.t_settle_budget);
    hash_value(h, spec_.t_track);
    hash_value(h, spec_.t_timeout_extra);
    hash_value(h, spec_.max_steps);
    hash_value(h, spec_.stop_at_track_start);
    cfg_hash_ = h;

    track_dur_ = (spec_.t_track > 0.0) ? spec_.t_track : 2.0 * orbital_period();

    // --- sensors and estimator ---------------------------------------------
    if (spec_.imu_model == 1) {
        SafranIMUParams sip;
        sip.seed = spec_.seed;
        safran_imu_init(safran_imu_, sip);
    } else {
        imu_init(imu_, spec_.imu);
    }
    att_ukf_init(ukf_, spec_.att_ukf);
    qraukf_init(qraukf_, spec_.qraukf);
    est_att_sq_ = 0.0; est_att_max_ = 0.0; est_bias_sq_ = 0.0;
    est_att_max_track_ = 0.0; est_att_max_detumble_ = 0.0; est_att_max_slew_ = 0.0;
    est_n_ = 0; est_bias_n_ = 0;
    est_att_sq_track_ = 0.0; est_att_max_track_ = 0.0; est_n_track_ = 0;
    est_att_sq_settle_ = 0.0; est_n_settle_ = 0;
    est_att_sq_detumble_ = 0.0; est_n_detumble_ = 0;
    est_att_sq_slew_ = 0.0; est_n_slew_ = 0;
    est_nis_last_ = std::nan("1");
    est_nees_last_ = std::nan("1");
    est_nees_att_last_ = std::nan("1");
    est_nis_sum_ = est_nis_track_sum_ = 0.0;
    est_nis_n_ = est_nis_track_n_ = est_nis_cover95_ = 0;
    est_nees_sum_ = est_nees_track_sum_ = 0.0;
    est_nees_n_ = est_nees_track_n_ = est_nees_cover95_ = 0;
    est_nees_att_sum_ = est_nees_att_track_sum_ = 0.0;
    est_nees_att_n_ = est_nees_att_track_n_ = est_nees_att_cover95_ = 0;

    // --- disturbance budget -------------------------------------------------
    // The module owns drag, magnetic, third body and SRP.  Gravity gradient is
    // integrated by the plant itself: it is the only source that must follow
    // the RK4 stages, because dynamics_step() evaluates it from each stage's
    // attitude.  Held constant over the step (as the aggregator must, since it
    // samples once per control interval) it no longer matches the Tier B PLANT
    // block and the component loop stops being a decomposition of this kernel
    // (tests/test_loop.m, 1e-10 rad/s per step).  The legacy `gravity_gradient`
    // flag stays the master switch, and the struct switch can still veto it.
    const bool gg_on = spec_.gravity_gradient &&
                       spec_.disturbance.gravity_gradient.enabled;
    DisturbanceParams dist_params = spec_.disturbance;
    dist_params.gravity_gradient.enabled = false;
    disturbance_init(dist_, dist_params);
    // Magnetic-only params for the feedforward path.
    DisturbanceParams mag_params = spec_.disturbance;
    mag_params.gravity_gradient.enabled = false;
    mag_params.drag.enabled = false;
    mag_params.third_body.enabled = false;
    mag_params.solar_radiation.enabled = false;
    disturbance_init(mag_dist_, mag_params);
    dist_in_ = DisturbanceInput();
    dist_out_.setZero();
    mag_dist_out_.setZero();

    // --- plant -------------------------------------------------------------
    DynamicsParams dp;
    dp.mass = spec_.mass;
    dp.mu = spec_.mu;
    dp.gravity_gradient = gg_on;   // integrated here, stage by stage
    dp.inertia = spec_.inertia;
    dp.inv_inertia = spec_.inertia.inverse();
    dp.r0 = spec_.r0.isZero() ? Vec3(spec_.R_orbit, 0.0, 0.0) : spec_.r0;
    dp.v0 = spec_.v0.isZero() ? Vec3(0.0, std::sqrt(spec_.mu / spec_.R_orbit), 0.0)
                              : spec_.v0;
    dp.q0 = spec_.q0;
    dp.w0 = spec_.w0;
    dynamics_init(dyn_, dp);

    // --- actuators ---------------------------------------------------------
    // The allocator always uses the nominal geometry; the actuator state gets
    // the once-per-run truth perturbation (direction and optional unit scale).
    ThrusterParams thr_params = spec_.thrusters;
    if (thr_params.truth.enabled && thr_params.truth.seed == 0u) {
        thr_params.truth.seed = spec_.seed;
    }
    thruster_init(thr_, thr_params);
    if (spec_.cached_alloc) thruster_allocator_init(alloc_, spec_.thrusters);

    // --- environment, controller, mission, sensors -------------------------
    sun_init(sun_, spec_.sun);
    quatpd_init(pd_, spec_.pd);
    mission_init(ms_, spec_.mission);
    ms_.q_slew = spec_.q_slew;

    if (spec_.star_tracker_model == 1) {
        TermaStarTrackerParams tsp;
        tsp.sigma_static = spec_.star.sigma;
        tsp.rate_reduced = (spec_.star.rate_cap > 0.0) ? spec_.star.rate_cap : 0.0523599;
        tsp.dropout_prob = spec_.star.dropout_prob;
        tsp.seed = spec_.seed;
        terma_startracker_init(terma_star_, tsp);
    } else {
        StarTrackerParams stp = spec_.star;
        stp.seed = spec_.seed;
        startracker_init(star_, stp);
    }

    // --- scratch (allocated once per init, never per step) -----------------
    ti_.u.assign(static_cast<std::size_t>(spec_.thrusters.n), 0.0);
    ti_.is_on_time = false;
    ti_.dt = spec_.dt_settle;
    thr_buf_.fill(0.0);

    // --- runtime inputs ----------------------------------------------------
    // A reset re-derives everything from the configuration, so no disturbance
    // from the previous run may survive it.
    ext_ = ExternalInput();

    // --- counters ----------------------------------------------------------
    t_ = 0.0;
    last_dt_ = 0.0;
    track_start_ = -1.0;
    track_count_ = 0;
    track_ang_sum_ = 0.0;
    track_ang_max_ = 0.0;
    track_gate_open_ = false;
    track_gate_timer_ = 0.0;
    track_gate_count_ = 0;
    track_gate_ang_sum_ = 0.0;
    track_gate_ang_max_ = 0.0;
    rw_momentum_.setZero();
    orbit_sum_ = 0.0;
    orbit_n_ = 0;
    stepped_ = false;
    failed_ = false;
    finished_ = false;

    tel_ = RunTelemetry();
    sum_ = RunSummary();

    integ_->reset(dyn_);

    // Outputs are valid before the first step (t = 0 state), so that a
    // discrete Simulink block can be queried at t = 0 without stepping.
    preview_telemetry();
}

void SingleRun::reset() {
    if (!configured()) return;   // nothing to reset: the C ABI reports SAD_SL_ERR_STATE
    init(spec_);
}

void SingleRun::set_external(const ExternalInput& ext) {
    ext_ = ext;
    ext_.q_cmd = quat_normalize(ext_.q_cmd);
    if (!ext_.q_cmd.allFinite() || ext_.q_cmd.norm() < 0.5) {
        ext_.q_cmd = Vec4(0, 0, 0, 1);
        ext_.q_cmd_enable = false;
    }
}

void SingleRun::preview_telemetry() {
    // Pure function of the current state: uses a copy of the sun state so that
    // no state (and in particular no RNG stream) is advanced.
    SunState sun_copy = sun_;
    SunInput  si; si.t = t_;
    SunOutput so;
    sun_copy.params.roll_ref = quat_to_dcm(dyn_.q).transpose() * Vec3(0.0, 1.0, 0.0);
    sun_step(si, sun_copy, so, 0.0);

    MissionOutput mo;
    switch (ms_.phase) {
        case MissionPhase::Detumble: mo.q_desired = Vec4(0, 0, 0, 1); break;
        case MissionPhase::Slew:     mo.q_desired = ms_.q_slew;       break;
        default:                     mo.q_desired = so.q_sun_pointing; break;
    }
    so_ = so;
    mo_ = mo;
    last_tau_.setZero();
    fill_telemetry();
}

void SingleRun::fill_telemetry() {
    tel_.t = t_;
    tel_.r = dyn_.r;
    tel_.v = dyn_.v;
    tel_.q = dyn_.q;
    tel_.w = dyn_.w;
    tel_.fuel_kg = thr_.fuel_used;
    tel_.phase = failed_ ? -1 : static_cast<int>(ms_.phase);

    const Vec3 sb = quat_to_dcm(dyn_.q) * so_.sun_n;
    double c = sb[0];
    if (c > 1.0) c = 1.0;
    if (c < -1.0) c = -1.0;
    tel_.sun_ang_deg = deg(std::acos(c));

    Vec4 qe = quat_mul(mo_.q_desired, quat_conj(dyn_.q));
    if (qe[3] < 0.0) qe = -qe;
    const double vn = std::sqrt(qe[0] * qe[0] + qe[1] * qe[1] + qe[2] * qe[2]);
    tel_.att_err_deg = deg(2.0 * std::atan2(vn, std::fabs(qe[3])));

    tel_.tau_cmd_b = last_tau_;
    tel_.tau_mag = last_tau_.norm();
    const bool use_qraukf = spec_.qraukf.enabled;
    const Vec4 est_q = use_qraukf ? qraukf_.q : ukf_.q;
    const bool est_init = use_qraukf ? qraukf_.initialized : ukf_.initialized;
    tel_.est_q_hat = est_q;
    tel_.est_valid = est_init;
    tel_.est_att_err_deg = est_init
        ? quat_to_rotvec(quat_mul(dyn_.q, quat_conj(est_q))).norm() * 180.0 / kPi
        : 0.0;
    tel_.thr.fill(0.0);
    for (int i = 0; i < spec_.thrusters.n && i < kMaxThrusters; ++i) {
        tel_.thr[static_cast<std::size_t>(i)] = ti_.u[static_cast<std::size_t>(i)];
    }
}

void SingleRun::record_tuner_row(double dt_filter) {
    if (!tune_cfg_.enabled) return;
    if (!qraukfo_.innov_valid) {
        tune_nis_streak_ = 0;
        return;
    }
    for (int kk = 0; kk < 4; ++kk) tune_rows_.push_back(qraukfi_.q_meas[kk]);
    for (int kk = 0; kk < 3; ++kk) tune_rows_.push_back(qraukfi_.omega_meas[kk]);
    for (int kk = 0; kk < 3; ++kk) tune_rows_.push_back(qraukfi_.torque_cmd[kk]);
    tune_rows_.push_back(qraukfi_.q_valid ? 1.0 : 0.0);
    tune_rows_.push_back(dt_filter);
    tune_rows_.push_back(qraukfi_.meas_sigma);
    if (qraukfo_.nis > tune_cfg_.nis_gate) ++tune_nis_streak_;
    else tune_nis_streak_ = 0;
}

void SingleRun::accumulate_est_diagnostics(bool bias_is_gyro) {
    const bool use_qraukf = spec_.qraukf.enabled;
    const Vec4   q_hat    = use_qraukf ? qraukfo_.q_hat    : ukfo_.q_hat;
    const Vec3   bias_hat = use_qraukf ? qraukfo_.bias_hat : ukfo_.bias_hat;
    const bool   initialized = use_qraukf ? qraukf_.initialized
                                          : ukf_.initialized;

    // ---- consistency diagnostics (NIS/NEES) ------------------------------
    double nis = std::nan("1");
    double nees = std::nan("1");
    double nees_att = std::nan("1");
    if (initialized) {
        const bool nis_ok = use_qraukf ? qraukf_.last_nis_valid
                                       : ukf_.last_nis_valid;
        if (nis_ok) nis = use_qraukf ? qraukf_.last_nis : ukf_.last_nis;
        const bool imu_source = use_qraukf
            ? (spec_.qraukf.rate_source == sad::QraUkfParams::RateSource::Imu)
            : (spec_.att_ukf.rate_source == sad::AttUkfParams::RateSource::Imu);
        Vec3 slow_true;
        if (imu_source) {
            slow_true = (spec_.imu_model == 1) ? safran_imu_.bias : imu_.bias;
        } else {
            const Vec3 wnom = use_qraukf ? qraukf_.nees_omega_nom
                                         : ukf_.nees_omega_nom;
            slow_true = dyn_.w - wnom;
        }
        if (use_qraukf) {
            nees = qraukf_nees(qraukf_, dyn_.q, slow_true);
            nees_att = qraukf_nees_att(qraukf_, dyn_.q);
        } else {
            nees = att_ukf_nees(ukf_, dyn_.q, slow_true);
            nees_att = att_ukf_nees_att(ukf_, dyn_.q);
        }
    }
    est_nis_last_ = nis;
    est_nees_last_ = nees;
    est_nees_att_last_ = nees_att;
    constexpr double kChi2_3_95 = 7.814727903251179;
    constexpr double kChi2_6_95 = 12.591587243743977;
    if (std::isfinite(nis)) {
        est_nis_sum_ += nis;
        est_nis_n_++;
        if (nis <= kChi2_3_95) est_nis_cover95_++;
        if (ms_.phase == MissionPhase::Track) {
            est_nis_track_sum_ += nis;
            est_nis_track_n_++;
        }
    }
    if (std::isfinite(nees)) {
        est_nees_sum_ += nees;
        est_nees_n_++;
        if (nees <= kChi2_6_95) est_nees_cover95_++;
        if (ms_.phase == MissionPhase::Track) {
            est_nees_track_sum_ += nees;
            est_nees_track_n_++;
        }
    }
    if (std::isfinite(nees_att)) {
        est_nees_att_sum_ += nees_att;
        est_nees_att_n_++;
        if (nees_att <= kChi2_3_95) est_nees_att_cover95_++;
        if (ms_.phase == MissionPhase::Track) {
            est_nees_att_track_sum_ += nees_att;
            est_nees_att_track_n_++;
        }
    }

    // ---- truth-vs-estimate attitude / bias error -------------------------
    const double e =
        quat_to_rotvec(quat_mul(dyn_.q, quat_conj(q_hat))).norm() *
        180.0 / kPi;
    est_err_last_deg_ = std::nan("1");
    if (initialized) {
        est_err_last_deg_ = e;
        est_att_sq_ += e * e;
        if (e > est_att_max_) est_att_max_ = e;
        est_n_++;
        if (ms_.phase == MissionPhase::Track) {
            est_att_sq_track_ += e * e;
            if (e > est_att_max_track_) est_att_max_track_ = e;
            est_n_track_++;
        } else if (ms_.phase == MissionPhase::Detumble) {
            if (e > est_att_max_detumble_) est_att_max_detumble_ = e;
            est_att_sq_settle_ += e * e;
            est_att_sq_detumble_ += e * e;
            est_n_settle_++;
            est_n_detumble_++;
        } else {
            if (e > est_att_max_slew_) est_att_max_slew_ = e;
            est_att_sq_settle_ += e * e;
            est_att_sq_slew_ += e * e;
            est_n_settle_++;
            est_n_slew_++;
        }
        if (bias_is_gyro) {
            const Vec3 bias_true =
                (spec_.imu_model == 1) ? safran_imu_.bias : imu_.bias;
            const Vec3 be = bias_true - bias_hat;
            est_bias_sq_ += be.squaredNorm();
            est_bias_n_++;
        }
    }
}

void SingleRun::fill_environment_() {
    dist_in_.t        = t_;
    dist_in_.r_i      = dyn_.r;
    dist_in_.v_i      = dyn_.v;
    dist_in_.q_bi     = dyn_.q;
    dist_in_.w_b      = dyn_.w;
    dist_in_.inertia  = dyn_.params.inertia;
    dist_in_.mass     = dyn_.params.mass;
    dist_in_.mu       = dyn_.params.mu;
    dist_in_.sun_dir_i = so_.sun_n;
    dist_in_.v_rel_i  = Vec3::Zero();   // module subtracts the Earth co-rotation
    dist_in_.r_sun_i  = so_.sun_n * spec_.sun.distance;
    dist_in_.r_moon_i = prefire::moon_position_i(t_);
    prefire::apply_environment(dist_in_);

    // The injectable fields start at their fallback values every interval, so
    // a provider that only sets the density cannot inherit a stale field, and
    // a provider that sets nothing at all reproduces the built-in models.
    dist_in_.rho        = 0.0;
    dist_in_.b_field_i  = Vec3::Zero();
    dist_in_.solar_flux = 0.0;
    dist_in_.eclipse    = false;

    // Live overrides last: the provider sees the fully populated sample and
    // may overwrite any field (rho, b_field_i, solar_flux, eclipse, ...).
    if (env_provider_) env_provider_(dist_in_);
}

void SingleRun::step() {
    if (done()) return;

    // ---- top-of-loop guards (identical order to the batch kernel) --------
    if (t_ >= spec_.t_settle_budget + track_dur_ + spec_.t_timeout_extra) {
        latch_fault();
        return;
    }

    // Offline hand-off point: stop exactly where the embedded propagator starts.
    if (spec_.stop_at_track_start && ms_.phase == MissionPhase::Track) {
        finished_ = true;
        finish_summary();
        return;
    }

    const bool settle_phase = (ms_.phase == MissionPhase::Detumble ||
                               ms_.phase == MissionPhase::Slew);
    // The control interval and the plant/sensor step are decoupled in the
    // settle phase: the plant (and the star tracker / IMU / attitude
    // filter) run at dt_settle / settle_substeps, the controller at
    // dt_settle / settle_ctrl_decim.
    const double dt_ctrl = settle_phase ? spec_.dt_settle : spec_.dt_track;
    const int n_sub = settle_phase ? std::max(1, spec_.settle_substeps) : 1;
    const int ctrl_decim = settle_phase ? std::max(1, spec_.settle_ctrl_decim) : 1;
    const int n_ctrl = std::max(1, n_sub / ctrl_decim);
    const double dt_plant = dt_ctrl / static_cast<double>(n_sub);

    if (ms_.phase == MissionPhase::Track) {
        if (track_start_ < 0.0) track_start_ = t_;
        if ((t_ - track_start_) >= track_dur_) {
            finished_ = true;
            finish_summary();
            return;
        }
    }
    if (ms_.phase != MissionPhase::Track && t_ > spec_.t_settle_budget) {
        latch_fault();
        return;
    }
    if (spec_.max_steps > 0 && sum_.steps >= static_cast<long long>(spec_.max_steps)) {
        latch_fault();
        return;
    }

    // ---- bookkeeping ------------------------------------------------------
    const int ph = phase_index(ms_.phase);
#if !defined(SAD_TIMING_DISABLE)
    g_timing.phase = ph;
    g_timing.steps++;
    g_timing.phase_steps[ph]++;
#endif
    sum_.phase_steps[static_cast<std::size_t>(ph)]++;
    sum_.steps++;

    // ---- the control-rate loop ---------------------------------------------
    // (the plant sub-steps and the sensor chain live inside it)
    Vec3 tau = Vec3::Zero();
    Vec4 q_start = dyn_.q;   // save for prev_q_ update at end of step
    for (int c = 0; c < n_ctrl; ++c) {
    const double dt = dt_ctrl / static_cast<double>(n_ctrl);

    // ---- sun --------------------------------------------------------------
    sun_.params.roll_ref = quat_to_dcm(dyn_.q).transpose() * Vec3(0.0, 1.0, 0.0);
    si_.t = t_;
    sun_step(si_, sun_, so_, dt);
    // Earth-pointing override (point_mode == 1).
    if (spec_.point_mode == 1) {
        Vec3 target;
        if (spec_.earth_target_lon_deg == 0.0 && spec_.earth_target_lat_deg == 0.0) {
            target = (-dyn_.r).normalized(); // nadir
        } else {
            const double omega_e = 7.2921159e-5;
            const double theta = omega_e * t_;
            const double lon = spec_.earth_target_lon_deg * M_PI / 180.0;
            const double lat = spec_.earth_target_lat_deg * M_PI / 180.0;
            const double r_e = 6378137.0;
            Vec3 p_ecef(r_e*cos(lat)*cos(lon), r_e*cos(lat)*sin(lon), r_e*sin(lat));
            Mat3 Rz; Rz << cos(theta), -sin(theta), 0, sin(theta), cos(theta), 0, 0,0,1;
            Vec3 p_eci = Rz * p_ecef;
            target = (p_eci - dyn_.r).normalized();
        }
        if (spec_.earth_pointing_zenith) target = -target;
        so_.q_sun_pointing = sun_pointing_quaternion(target, sun_.params.roll_ref);
    }
    // ---- mission sequencer ------------------------------------------------
    mi_.q = dyn_.q;
    mi_.omega = dyn_.w;
    mi_.q_sun = so_.q_sun_pointing;
    mi_.t = t_;
    const MissionPhase phase_before = ms_.phase;
    mission_step(mi_, ms_, mo_, dt);
    if (phase_before == MissionPhase::Detumble && ms_.phase == MissionPhase::Slew)
        sum_.detumble_settle = t_ + dt;
    if (phase_before == MissionPhase::Slew && ms_.phase == MissionPhase::Track)
        sum_.slew_settle = t_ + dt;
    if (ext_.q_cmd_enable) mo_.q_desired = ext_.q_cmd;   // override only the reference

    // ---- LQG ordering: run filter predict+measure before controller --------
    // (proper LQG: update → control → predict, instead of control → update)
    // NB: this must run from the very first step.  Gating on
    // ``est_initialized_`` deadlocks the filter: that flag is only set inside
    // this block, so it can never become true.
    if (spec_.lqg_ordering) {
        // Star tracker (previous plant state)
        if (spec_.star_tracker_model == 1) {
            termai_.q_true = dyn_.q;
            termai_.omega_body = dyn_.w;
            termai_.sun_dir_b = Vec3::Zero();
            terma_startracker_step(termai_, terma_star_, termao_, dt);
            sto_.valid = termao_.valid;
            sto_.q_meas = termao_.q_meas;
            sto_.sigma = termao_.sigma;
        } else {
            sti_.q_true = dyn_.q;
            sti_.omega_body = dyn_.w;
            sti_.sun_dir_b = Vec3::Zero();
            startracker_step(sti_, star_, sto_, dt);
        }
        // IMU
        Vec3 omega_meas = Vec3::Zero();
        bool no_imu = false;
        const bool use_qraukf = spec_.qraukf.enabled;
        const bool filter_on = use_qraukf ? spec_.qraukf.enabled : spec_.att_ukf.enabled;
        const bool est_active = filter_on && (!spec_.est_track_only || ms_.phase == MissionPhase::Track);
        if (est_active) {
            no_imu = use_qraukf
                ? (spec_.qraukf.rate_source == sad::QraUkfParams::RateSource::Actuator)
                : (spec_.att_ukf.rate_source == sad::AttUkfParams::RateSource::Actuator);
            if (!no_imu) {
                if (spec_.imu_model == 1) {
                    safrani_.omega_true = dyn_.w;
                    safran_imu_step(safrani_, safran_imu_, safrano_, dt);
                    omega_meas = safrano_.omega_meas;
                } else {
                    imui_.omega_true = dyn_.w;
                    imu_step(imui_, imu_, imuo_, dt);
                    omega_meas = imuo_.omega_meas;
                }
            }
            // Filter (predict + measure)
            if (use_qraukf) {
                qraukfi_.omega_meas = omega_meas;
                qraukfi_.q_meas = sto_.q_meas;
                qraukfi_.q_valid = sto_.valid;
                qraukfi_.torque_cmd = last_tau_;
                qraukfi_.dt = dt;
                qraukfi_.st_rate = dyn_.w.norm();
                qraukfi_.meas_sigma = sto_.sigma;
                qraukfi_.sun_dir_b = sti_.sun_dir_b;
                // Same optional disturbance feedforward inputs as the
                // non-LQG path, so the filter behaves identically in both
                // orderings when the option is enabled.
                qraukfi_.r_orbit_i = dyn_.r;
                qraukfi_.disturbance_enabled =
                    spec_.qraukf.disturbance_feedforward;
                qraukf_step(qraukfi_, qraukf_, qraukfo_, dt);
                // On-line tuner recorder: the LQG path previously had no
                // recorder, so tuner_due() never fired with ctrl_use_est=True.
                record_tuner_row(dt);
            } else if (spec_.att_ukf.enabled) {
                ukfi_.omega_meas = omega_meas;
                ukfi_.q_meas = sto_.q_meas;
                ukfi_.q_valid = sto_.valid;
                ukfi_.torque_cmd = last_tau_;
                ukfi_.dt = dt;
                att_ukf_step(ukfi_, ukf_, ukfo_, dt);
            }
            est_initialized_ = use_qraukf ? qraukf_.initialized : ukf_.initialized;
            // Diagnostics must run here, at filter time: dyn_ still holds the
            // truth state the measurement was taken from.  Running them after
            // the plant advance mixes q_hat(t) with truth(t+dt).
            const bool bias_is_gyro = use_qraukf
                ? (spec_.qraukf.rate_source == sad::QraUkfParams::RateSource::Imu)
                : (spec_.att_ukf.rate_source == sad::AttUkfParams::RateSource::Imu);
            accumulate_est_diagnostics(bias_is_gyro);
        }
    }

    // ---- environment sample (once per control interval) -------------------
    // Populates dist_in_ from the state at the top of the interval and lets
    // the live provider inject rho / b_field_i / solar_flux / eclipse.  The
    // magnetic feedforward below and the disturbance aggregator after the
    // plant both consume this one sample.
    fill_environment_();

    // ---- magnetic feedforward (behind a flag) -----------------------------
    Vec3 mag_ff = Vec3::Zero();
    if (spec_.feedforward_mag) {
        disturbance_step(dist_in_, mag_dist_, mag_dist_out_, dt);
        mag_ff = mag_dist_out_.torque_b;
    }

    // ---- controller -------------------------------------------------------
    if (spec_.ctrl_use_est && est_initialized_ && spec_.ctrl_predict) {
        // Predict q_hat forward by one step to eliminate 1-step delay
        const Vec4 q_est = spec_.qraukf.enabled ? qraukfo_.q_hat : ukfo_.q_hat;
        const Vec3 w_est = spec_.qraukf.enabled ? qraukfo_.omega_hat : ukfo_.omega_hat;
        const double dt_ctrl = settle_phase ? spec_.dt_settle : spec_.dt_track;
        const double a = w_est.norm();
        Vec4 dq(0, 0, 0, 1);
        if (a > 1e-14) {
            const double s = std::sin(0.5 * a * dt_ctrl) / a;
            dq = Vec4(w_est[0] * s, w_est[1] * s, w_est[2] * s, std::cos(0.5 * a * dt_ctrl));
        }
        Vec4 q_pred = quat_normalize(quat_mul(q_est, dq));
        qi_.q_current = q_pred;
    } else if (spec_.ctrl_use_est && est_initialized_) {
        const Vec4 q_est = spec_.qraukf.enabled ? qraukfo_.q_hat : ukfo_.q_hat;
        qi_.q_current = q_est;
    } else if (spec_.ctrl_delay) {
        qi_.q_current = prev_q_;
    } else {
        qi_.q_current = dyn_.q;
    }
    qi_.omega = dyn_.w;
    if (spec_.ctrl_use_est_rate && est_initialized_) {
        const Vec3 w_est = spec_.qraukf.enabled ? qraukfo_.omega_hat : ukfo_.omega_hat;
        qi_.omega = w_est;
    }
    qi_.q_desired = mo_.q_desired;
    qi_.mode = mo_.ctrl_mode;
    quatpd_step(qi_, pd_, qo_, dt);

    tau = qo_.torque_b;
    for (int i = 0; i < 3; ++i) {
        if (tau[i] > spec_.tau_max) tau[i] = spec_.tau_max;
        if (tau[i] < -spec_.tau_max) tau[i] = -spec_.tau_max;
    }
    if (spec_.feedforward_mag) {
        for (int i = 0; i < 3; ++i) tau[i] -= mag_ff[i];
    }

    // ---- reaction wheel (behind a flag) -----------------------------------
    if (spec_.use_rw) {
        ui_.force_b.setZero();
        Vec3 tau_rw = tau;
        for (int i = 0; i < 3; ++i) {
            if (tau_rw[i] > spec_.rw_tau_max) tau_rw[i] = spec_.rw_tau_max;
            if (tau_rw[i] < -spec_.rw_tau_max) tau_rw[i] = -spec_.rw_tau_max;
            // saturation: cannot spin the wheel further in the same direction
            if (std::fabs(rw_momentum_[i]) >= spec_.rw_momentum_max &&
                tau_rw[i] * rw_momentum_[i] > 0.0) {
                tau_rw[i] = 0.0;
            }
            rw_momentum_[i] += tau_rw[i] * dt;
        }
        ui_.torque_b = tau_rw;
        // skip thruster allocation
        // (fall through to external inputs / disturbances below)
    } else {
    // ---- actuators --------------------------------------------------------
    ui_.force_b.setZero();
    // Orbit hold (REQ-001 option b): the commanded inertial acceleration is
    // turned into a body-frame force, which the allocator splits between the
    // jets.  This is the only path in the model that puts force on the
    // spacecraft, so it is the only way the radius requirement can be met.
    Vec3 force_cmd_b = Vec3::Zero();
    if (spec_.orbit_hold.enabled) {
        OrbitHoldInput ohi;
        ohi.r = dyn_.r;
        ohi.v = dyn_.v;
        ohi.mu = spec_.mu;
        OrbitHoldOutput oho;
        orbit_hold_step(spec_.orbit_hold, ohi, oho);
        // F_inertial = m * a ;  F_body = R_bi * F_inertial
        force_cmd_b = spec_.mass * (quat_to_dcm(dyn_.q) * oho.accel);
    }
    if (spec_.thruster_mode == 1) {
        ui_.torque_b = tau;   // direct torque: no jets, no fuel
    } else {
        const int n = spec_.thrusters.n;
        if (spec_.thruster_mode == 2) {
            // Legacy pair allocator: torque only, kept for A/B validation.
            // It ignores the orbit-hold force command by construction.
            const double eps = 1e-6;
            thr_buf_.fill(0.0);
            const double* t = tau.data();
            // Z torque: positive pair (0,3), negative pair (1,2), arm 0.10 each
            {
                double s = std::sqrt(t[2] * t[2] + eps * eps);
                double fpos = (s + t[2]) / (2.0 * 0.20);
                double fneg = (s - t[2]) / (2.0 * 0.20);
                thr_buf_[0] = fpos; thr_buf_[3] = fpos;
                thr_buf_[1] = fneg; thr_buf_[2] = fneg;
            }
            // Y torque: positive pair (4,7), negative pair (5,6), arm 0.05 each
            {
                double s = std::sqrt(t[1] * t[1] + eps * eps);
                double fpos = (s + t[1]) / (2.0 * 0.10);
                double fneg = (s - t[1]) / (2.0 * 0.10);
                thr_buf_[4] = fpos; thr_buf_[7] = fpos;
                thr_buf_[5] = fneg; thr_buf_[6] = fneg;
            }
            // X torque: positive pair (8,11), negative pair (9,10), arm 0.15 each
            {
                double s = std::sqrt(t[0] * t[0] + eps * eps);
                double fpos = (s + t[0]) / (2.0 * 0.30);
                double fneg = (s - t[0]) / (2.0 * 0.30);
                thr_buf_[8] = fpos;  thr_buf_[11] = fpos;
                thr_buf_[9] = fneg;  thr_buf_[10] = fneg;
            }
        } else if (spec_.thruster_mode == 3) {
            // Production path: L1 (propellant-optimal) block allocation.
            thruster_allocate_l1_into(alloc_, spec_.thrusters, force_cmd_b, tau,
                                      thr_buf_.data());
        } else if (spec_.cached_alloc) {
            thruster_allocate_cached_into(alloc_, spec_.thrusters, force_cmd_b, tau,
                                          thr_buf_.data());
        } else {
            const std::vector<double> thr =
                thruster_allocate(spec_.thrusters, force_cmd_b, tau);
            for (int i = 0; i < n; ++i) thr_buf_[static_cast<std::size_t>(i)] = thr[static_cast<std::size_t>(i)];
        }

        for (int i = 0; i < n; ++i) {
            const double tmax = spec_.thrusters.tmax[static_cast<std::size_t>(i)];
            double th = (tmax > 0.0) ? thr_buf_[static_cast<std::size_t>(i)] / tmax : 0.0;
            if (th < 0.0) th = 0.0;
            if (th > 1.0) th = 1.0;
            ti_.u[static_cast<std::size_t>(i)] = th;
        }
        ti_.dt = dt;
        thruster_step(ti_, thr_, to_, dt);
        ui_.force_b = to_.force_b;
        ui_.torque_b = to_.torque_b;
    }

    }  // end use_rw else (thruster allocation)

    // ---- external inputs (zero by default: adding nothing must not perturb) --
    if (!ext_.force_b.isZero())  ui_.force_b  += ext_.force_b;
    if (!ext_.torque_b.isZero()) ui_.torque_b += ext_.torque_b;

    // ---- environmental disturbances ---------------------------------------
    // dist_in_ was populated once for this control interval by
    // fill_environment_(), including any live NRLMSISE-00/JB2008 density or
    // IGRF-13 field the provider injected.  With only gravity gradient
    // enabled this reproduces the term the plant used to integrate itself.
    disturbance_step(dist_in_, dist_, dist_out_, dt);
    ui_.force_b  += dist_out_.force_b;
    ui_.torque_b += dist_out_.torque_b;

    // ---- plant sub-steps (the sensor chain runs at the plant rate) --------
    for (int k = 0; k < ctrl_decim; ++k) {
        // Decimation: when enabled, run the star tracker + IMU + UKF only
        // on the last plant sub-step of each control interval (control rate).
        // The controller is unaffected (it runs outside this loop).
        const bool run_estimator = !spec_.est_decimate || (k == ctrl_decim - 1);

        if (!spec_.lqg_ordering && run_estimator) {
            // Non-LQG ordering: filter runs inside plant sub-steps
            // ---- star tracker (telemetry only; CONVENTIONS §7) ---------------
            if (spec_.star_tracker_model == 1) {
                termai_.q_true = dyn_.q;
                termai_.omega_body = dyn_.w;
                termai_.sun_dir_b = Vec3::Zero();
                terma_startracker_step(termai_, terma_star_, termao_, dt_plant);
                sto_.valid = termao_.valid;
                sto_.q_meas = termao_.q_meas;
                sto_.sigma = termao_.sigma;
            } else {
                sti_.q_true = dyn_.q;
                sti_.omega_body = dyn_.w;
                sti_.sun_dir_b = Vec3::Zero();
                startracker_step(sti_, star_, sto_, dt_plant);
            }

            // ---- IMU + attitude estimator (sensor chain, not part of the loop) -
            const bool use_qraukf  = spec_.qraukf.enabled;
            const bool filter_on   = use_qraukf ? spec_.qraukf.enabled
                                                : spec_.att_ukf.enabled;
            const bool est_active  = filter_on &&
                                     (!spec_.est_track_only ||
                                      ms_.phase == MissionPhase::Track);
            if (est_active) {
                const bool no_imu = use_qraukf
                    ? (spec_.qraukf.rate_source == sad::QraUkfParams::RateSource::Actuator)
                    : (spec_.att_ukf.rate_source == sad::AttUkfParams::RateSource::Actuator);
                Vec3 omega_meas = Vec3::Zero();
                if (!no_imu) {
                    // The IMU is in the loop: the filter measures the rate.
                    if (spec_.imu_model == 1) {
                        safrani_.omega_true = dyn_.w;
                        safran_imu_step(safrani_, safran_imu_, safrano_, dt_plant);
                        omega_meas = safrano_.omega_meas;
                    } else {
                        imui_.omega_true = dyn_.w;
                        imu_step(imui_, imu_, imuo_, dt_plant);
                        omega_meas = imuo_.omega_meas;
                    }
                }
                // No IMU: the star tracker is the only sensor, and the rate comes
                // from the *control output* -- the commanded torque.  The applied
                // torque is not the commanded one (allocator saturation, the
                // gravity gradient), and that difference is what the filter's
                // rate-error state has to absorb.

                Vec4 q_hat = Vec4(0, 0, 0, 1);
                Vec3 bias_hat = Vec3::Zero();
                bool initialized = false;
                bool bias_is_gyro = false;
                if (use_qraukf) {
                    qraukfi_.omega_meas = omega_meas;
                    qraukfi_.q_meas     = sto_.q_meas;
                    qraukfi_.q_valid    = sto_.valid;
                    qraukfi_.torque_cmd = tau;
                    qraukfi_.dt         = spec_.est_decimate ? dt_ctrl : dt_plant;
                    qraukfi_.st_rate    = dyn_.w.norm();
                    qraukfi_.meas_sigma = sto_.sigma;
                    qraukfi_.sun_dir_b  = sti_.sun_dir_b;
                    // ---- disturbance-torque feedforward inputs --------------
                    // Orbit position from the plant's orbit propagator.  The
                    // filter never sees true attitude -- only its own q_hat
                    // through s.q in the predict step.  The feedforward switch
                    // comes from QRAUKF params (disturbance_feedforward).
                    qraukfi_.r_orbit_i         = dyn_.r;
                    qraukfi_.disturbance_enabled =
                        spec_.qraukf.disturbance_feedforward;
                    qraukf_step(qraukfi_, qraukf_, qraukfo_, dt_plant);
                    // Whole mission: detumble, slew and track all feed the
                    // on-line objective.  Rows are recorded at filter rate in
                    // every phase where the filter is active.
                    record_tuner_row(dt_plant);
                    q_hat       = qraukfo_.q_hat;
                    bias_hat    = qraukfo_.bias_hat;
                    initialized = qraukf_.initialized;
                    if (qraukfo_.jae_fault) sum_.jae_faults++;
                    bias_is_gyro = (spec_.qraukf.rate_source ==
                                    sad::QraUkfParams::RateSource::Imu);
                } else {
                    ukfi_.omega_meas = omega_meas;
                    ukfi_.q_meas     = sto_.q_meas;
                    ukfi_.q_valid    = sto_.valid;
                    ukfi_.torque_cmd = tau;
                    ukfi_.dt         = spec_.est_decimate ? dt_ctrl : dt_plant;
                    att_ukf_step(ukfi_, ukf_, ukfo_, dt_plant);
                    q_hat       = ukfo_.q_hat;
                    bias_hat    = ukfo_.bias_hat;
                    initialized = ukf_.initialized;
                    bias_is_gyro = (spec_.att_ukf.rate_source ==
                                    sad::AttUkfParams::RateSource::Imu);
                }
                est_initialized_ = initialized;
                accumulate_est_diagnostics(bias_is_gyro);
            } // end if (run_estimator)
        } // end if (!spec_.lqg_ordering)

        // ---- plant advance ------------------------------------------------
        integ_->step(ui_, dyn_, uo_, dt_plant);
        t_ += dt_plant;

        // ---- fault detection ----------------------------------------------
        if (!all_finite(dyn_.r) || !all_finite(dyn_.w) || !all_finite(dyn_.q) ||
            !std::isfinite(t_)) {
            failed_ = true;
        }
    }

    // ---- track-phase KPIs -------------------------------------------------
    if (ms_.phase == MissionPhase::Track) {
        const Vec3 sb = quat_to_dcm(dyn_.q) * so_.sun_n;
        double c = sb[0];
        if (c > 1.0) c = 1.0;
        if (c < -1.0) c = -1.0;
        const double ang = deg(std::acos(c));
        track_count_++;
        track_ang_sum_ += ang;
        if (ang > track_ang_max_) track_ang_max_ = ang;

        // Track-KPI entry gate: wait until the pointing error has stayed
        // inside the gate cone for the hold time, then start accumulating the
        // settled pointing KPI.  Once open it stays open for the rest of the
        // track phase.  A run that never enters the gate is reported as a
        // 180 deg cone failure at finalisation.
        const bool gate_enabled = spec_.track_entry_gate_deg > 0.0;
        if (gate_enabled && !track_gate_open_) {
            const bool rate_ok = (spec_.track_entry_rate_tol <= 0.0)
                                     ? true
                                     : (dyn_.w.norm() <= spec_.track_entry_rate_tol);
            if (ang <= spec_.track_entry_gate_deg && rate_ok) {
                track_gate_timer_ += dt;
                if (track_gate_timer_ >= spec_.track_entry_hold_s) {
                    track_gate_open_ = true;
                }
            } else {
                track_gate_timer_ = 0.0;
            }
        }
        if (gate_enabled && track_gate_open_) {
            track_gate_count_++;
            track_gate_ang_sum_ += ang;
            if (ang > track_gate_ang_max_) track_gate_ang_max_ = ang;
        }

        const double orbit_err = std::fabs(dyn_.r.norm() - spec_.R_orbit) / 1000.0;
        orbit_sum_ += orbit_err;
        orbit_n_++;
        if (orbit_err > sum_.orbit_box_max) sum_.orbit_box_max = orbit_err;
    }

    last_dt_ = dt;
    }

    stepped_ = true;

    // ---- history recording (for Vizard playback) -----------------------
    if (record_history_) {
        hist_t_.push_back(t_);
        hist_r_.push_back(dyn_.r[0]); hist_r_.push_back(dyn_.r[1]); hist_r_.push_back(dyn_.r[2]);
        hist_v_.push_back(dyn_.v[0]); hist_v_.push_back(dyn_.v[1]); hist_v_.push_back(dyn_.v[2]);
        hist_q_.push_back(dyn_.q[0]); hist_q_.push_back(dyn_.q[1]); hist_q_.push_back(dyn_.q[2]); hist_q_.push_back(dyn_.q[3]);
        hist_w_.push_back(dyn_.w[0]); hist_w_.push_back(dyn_.w[1]); hist_w_.push_back(dyn_.w[2]);
        // whichever filter is active (QRAUKF or production UKF)
        const Vec4 qh = spec_.qraukf.enabled ? qraukfo_.q_hat : ukfo_.q_hat;
        hist_qhat_.push_back(qh[0]); hist_qhat_.push_back(qh[1]);
        hist_qhat_.push_back(qh[2]); hist_qhat_.push_back(qh[3]);
        hist_est_valid_.push_back(est_initialized_ ? 1 : 0);
        hist_est_err_deg_.push_back(est_err_last_deg_);
        // commanded torque and estimated rate error (for Δτ analysis)
        hist_tau_cmd_.push_back(tau[0]); hist_tau_cmd_.push_back(tau[1]); hist_tau_cmd_.push_back(tau[2]);
        const Vec3 bh = spec_.qraukf.enabled ? qraukfo_.bias_hat : ukfo_.bias_hat;
        hist_bias_hat_.push_back(bh[0]); hist_bias_hat_.push_back(bh[1]); hist_bias_hat_.push_back(bh[2]);
        const auto &thr = ti_.u;
        hist_n_thr_ = static_cast<int>(thr.size());
        hist_thr_.insert(hist_thr_.end(), thr.begin(), thr.end());
    }

    last_tau_ = tau;
    prev_q_ = q_start;
    fill_telemetry();
    finish_summary();
}

void SingleRun::latch_fault() {
    failed_ = true;
    fill_telemetry();
    finish_summary();
}

void SingleRun::finish_summary() {
    const bool ended = failed_ || finished_;
    sum_.final_rate = failed_ ? std::nan("1") : dyn_.w.norm();
    sum_.fuel_used = thr_.fuel_used;
    sum_.est_att_rms_deg = (est_n_ > 0) ? std::sqrt(est_att_sq_ / (double)est_n_) : 0.0;
    sum_.est_att_max_deg = est_att_max_;
    sum_.est_bias_rms = (est_bias_n_ > 0) ? std::sqrt(est_bias_sq_ / (3.0 * (double)est_bias_n_)) : 0.0;
    sum_.est_att_rms_track_deg = (est_n_track_ > 0) ? std::sqrt(est_att_sq_track_ / (double)est_n_track_) : 0.0;
    sum_.est_att_max_track_deg = est_att_max_track_;
    sum_.est_att_rms_settle_deg = (est_n_settle_ > 0) ? std::sqrt(est_att_sq_settle_ / (double)est_n_settle_) : 0.0;
    sum_.est_att_rms_detumble_deg = (est_n_detumble_ > 0) ? std::sqrt(est_att_sq_detumble_ / (double)est_n_detumble_) : 0.0;
    sum_.est_att_rms_slew_deg = (est_n_slew_ > 0) ? std::sqrt(est_att_sq_slew_ / (double)est_n_slew_) : 0.0;
    sum_.est_att_max_detumble_deg = est_att_max_detumble_;
    sum_.est_att_max_slew_deg = est_att_max_slew_;
    auto mean_or_nan = [](double sum, long long n) {
        return (n > 0) ? sum / static_cast<double>(n) : std::nan("1");
    };
    sum_.est_nis_mean = mean_or_nan(est_nis_sum_, est_nis_n_);
    sum_.est_nis_track_mean = mean_or_nan(est_nis_track_sum_, est_nis_track_n_);
    sum_.est_nis_cover95 = (est_nis_n_ > 0)
        ? static_cast<double>(est_nis_cover95_) / static_cast<double>(est_nis_n_)
        : std::nan("1");
    sum_.est_nees_mean = mean_or_nan(est_nees_sum_, est_nees_n_);
    sum_.est_nees_track_mean = mean_or_nan(est_nees_track_sum_, est_nees_track_n_);
    sum_.est_nees_cover95 = (est_nees_n_ > 0)
        ? static_cast<double>(est_nees_cover95_) / static_cast<double>(est_nees_n_)
        : std::nan("1");
    sum_.est_nees_att_mean = mean_or_nan(est_nees_att_sum_, est_nees_att_n_);
    sum_.est_nees_att_track_mean = mean_or_nan(est_nees_att_track_sum_, est_nees_att_track_n_);
    sum_.est_nees_att_cover95 = (est_nees_att_n_ > 0)
        ? static_cast<double>(est_nees_att_cover95_) / static_cast<double>(est_nees_att_n_)
        : std::nan("1");
    sum_.detumble_settle = (sum_.detumble_settle > 0.0)
                               ? sum_.detumble_settle
                               : (ended ? t_ : 0.0);
    sum_.reached_track = (track_count_ > 0) ? 1 : 0;
    sum_.slew_settle = sum_.reached_track ? sum_.slew_settle : (ended ? t_ : 0.0);
    const bool gate_enabled = spec_.track_entry_gate_deg > 0.0;
    if (gate_enabled && track_gate_open_) {
        sum_.track_ang_mean = (track_gate_count_ > 0)
                                  ? (track_gate_ang_sum_ /
                                     static_cast<double>(track_gate_count_))
                                  : 180.0;
        sum_.track_ang_max = track_gate_ang_max_;
    } else if (gate_enabled) {
        // Gate never opened: fall back to the ungated KPI so the metric stays
        // continuous (and the optimizer gets a gradient) instead of a flat
        // 180 deg failure.
        sum_.track_ang_mean = (track_count_ > 0)
                                  ? (track_ang_sum_ /
                                     static_cast<double>(track_count_))
                                  : 0.0;
        sum_.track_ang_max = track_ang_max_;
    } else {
        sum_.track_ang_mean = (track_count_ > 0)
                                  ? (track_ang_sum_ /
                                     static_cast<double>(track_count_))
                                  : 0.0;
        sum_.track_ang_max = track_ang_max_;
    }
    sum_.orbit_err_mean = (orbit_n_ > 0)
                              ? (orbit_sum_ / static_cast<double>(orbit_n_))
                              : 0.0;
    sum_.failed = failed_ ? 1 : 0;
}

// ---------------------------------------------------------------------------
// State serialisation
// ---------------------------------------------------------------------------
std::string SingleRun::save() const {
    std::ostringstream os;
    os << std::setprecision(17);
    os << "sad_single_run 2\n";
    os << "cfg " << cfg_hash_ << "\n";

    os << "clock " << t_ << ' ' << last_dt_ << ' ' << track_start_ << ' '
       << track_count_ << ' ' << track_ang_sum_ << ' ' << orbit_sum_ << ' '
       << orbit_n_ << ' ' << stepped_ << ' ' << failed_ << ' ' << finished_ << "\n";

    os << "sum " << sum_.final_rate << ' ' << sum_.fuel_used << ' '
       << sum_.detumble_settle << ' ' << sum_.slew_settle << ' '
       << sum_.track_ang_mean << ' ' << sum_.track_ang_max << ' '
       << sum_.orbit_err_mean << ' ' << sum_.orbit_box_max << ' '
       << sum_.reached_track << ' ' << sum_.failed << ' ' << sum_.steps << ' '
       << sum_.phase_steps[0] << ' ' << sum_.phase_steps[1] << ' ' << sum_.phase_steps[2] << "\n";

    os << "dyn";
    for (int i = 0; i < 3; ++i) os << ' ' << dyn_.r[i];
    for (int i = 0; i < 3; ++i) os << ' ' << dyn_.v[i];
    for (int i = 0; i < 4; ++i) os << ' ' << dyn_.q[i];
    for (int i = 0; i < 3; ++i) os << ' ' << dyn_.w[i];
    os << ' ' << dyn_.t << "\n";

    os << "thr " << thr_.fuel_used;
    for (double v : thr_.on_time_accum) os << ' ' << v;
    os << "\n";

    os << "sun " << sun_.t << "\n";
    os << "pd " << static_cast<int>(pd_.mode);
    for (int i = 0; i < 3; ++i) os << ' ' << pd_.integral[i];
    os << "\n";

    os << "mission " << static_cast<int>(ms_.phase) << ' ' << ms_.phase_time;
    for (int i = 0; i < 4; ++i) os << ' ' << ms_.q_target[i];
    for (int i = 0; i < 4; ++i) os << ' ' << ms_.q_slew[i];
    os << "\n";

    os << "sunout";
    for (int i = 0; i < 3; ++i) os << ' ' << so_.sun_n[i];
    for (int i = 0; i < 4; ++i) os << ' ' << so_.q_sun_pointing[i];
    os << "\n";

    os << "ref";
    for (int i = 0; i < 4; ++i) os << ' ' << mo_.q_desired[i];
    os << ' ' << static_cast<int>(mo_.ctrl_mode) << "\n";

    os << "ext";
    for (int i = 0; i < 3; ++i) os << ' ' << ext_.force_b[i];
    for (int i = 0; i < 3; ++i) os << ' ' << ext_.torque_b[i];
    for (int i = 0; i < 4; ++i) os << ' ' << ext_.q_cmd[i];
    os << ' ' << ext_.q_cmd_enable << "\n";

    os << "hold";
    for (int i = 0; i < 3; ++i) os << ' ' << last_tau_[i];
    for (int i = 0; i < spec_.thrusters.n; ++i) os << ' ' << ti_.u[static_cast<std::size_t>(i)];
    os << "\n";

    // ---- IMU (bias + its RNG stream) ------------------------------------
    os << "imu";
    for (int i = 0; i < 3; ++i) os << ' ' << imu_.bias[i];
    os << ' ' << imu_.rng << "\n";

    // ---- attitude estimator (EST-001) ----------------------------------
    os << "ukf";
    for (int i = 0; i < 4; ++i) os << ' ' << ukf_.q[i];
    for (int i = 0; i < 3; ++i) os << ' ' << ukf_.bias[i];
    for (int r = 0; r < 6; ++r)
        for (int c = 0; c < 6; ++c) os << ' ' << ukf_.P(r, c);
    os << ' ' << (ukf_.initialized ? 1 : 0)
       << ' ' << ukf_.measurements_used
       << ' ' << ukf_.measurements_rejected
       << ' ' << ukf_.reject_streak;
    for (int i = 0; i < 3; ++i) os << ' ' << ukf_.omega_prev[i];
    os << ' ' << (ukf_.have_prev ? 1 : 0) << "\n";

    // ---- QRAUKF (QRAUKF-001), only when it is the active filter ----------
    // Kept optional so a default (AttUkf) snapshot is byte-identical to the
    // pre-QRAUKF format; restore() accepts both.
    if (spec_.qraukf.enabled) {
        os << "qraukf";
        for (int i = 0; i < 4; ++i) os << ' ' << qraukf_.q[i];
        for (int i = 0; i < 3; ++i) os << ' ' << qraukf_.bias[i];
        for (int r = 0; r < 6; ++r)
            for (int c = 0; c < 6; ++c) os << ' ' << qraukf_.P(r, c);
        os << ' ' << (qraukf_.initialized ? 1 : 0)
           << ' ' << qraukf_.measurements_used
           << ' ' << qraukf_.measurements_rejected
           << ' ' << qraukf_.reject_streak
           << ' ' << qraukf_.coast_steps
           << ' ' << qraukf_.q_factor;
        for (int i = 0; i < 3; ++i) os << ' ' << qraukf_.r_diag[i];
        for (int i = 0; i < 3; ++i) os << ' ' << qraukf_.omega_prev[i];
        for (int i = 0; i < 3; ++i) os << ' ' << qraukf_.omega_nom[i];
        os << ' ' << (qraukf_.have_prev ? 1 : 0) << "\n";
    }

    // mt19937 streams to text with embedded whitespace: keep it last.
    os << "rng " << star_.rng << ' ' << star_.valid << "\n";
    return os.str();
}

bool SingleRun::restore(const std::string& blob, std::string* err) {
    auto fail = [&](const std::string& msg) {
        if (err) *err = msg;
        return false;
    };

    std::istringstream is(blob);
    is.precision(17);

    std::string tag;
    int version = 0;
    if (!(is >> tag >> version) || tag != "sad_single_run")
        return fail("not a sad_single_run snapshot");
    if (version != 2)
        return fail("unsupported snapshot version");

    std::uint64_t hash = 0;
    if (!(is >> tag >> hash) || tag != "cfg")
        return fail("malformed snapshot (cfg)");
    if (hash != cfg_hash_)
        return fail("snapshot was produced by a different configuration");

    if (!(is >> tag) || tag != "clock") return fail("malformed snapshot (clock)");
    is >> t_ >> last_dt_ >> track_start_ >> track_count_ >> track_ang_sum_
       >> orbit_sum_ >> orbit_n_ >> stepped_ >> failed_ >> finished_;

    if (!(is >> tag) || tag != "sum") return fail("malformed snapshot (sum)");
    is >> sum_.final_rate >> sum_.fuel_used >> sum_.detumble_settle
       >> sum_.slew_settle >> sum_.track_ang_mean >> sum_.track_ang_max
       >> sum_.orbit_err_mean >> sum_.orbit_box_max >> sum_.reached_track
       >> sum_.failed >> sum_.steps >> sum_.phase_steps[0]
       >> sum_.phase_steps[1] >> sum_.phase_steps[2];

    if (!(is >> tag) || tag != "dyn") return fail("malformed snapshot (dyn)");
    for (int i = 0; i < 3; ++i) is >> dyn_.r[i];
    for (int i = 0; i < 3; ++i) is >> dyn_.v[i];
    for (int i = 0; i < 4; ++i) is >> dyn_.q[i];
    for (int i = 0; i < 3; ++i) is >> dyn_.w[i];
    is >> dyn_.t;

    if (!(is >> tag) || tag != "thr") return fail("malformed snapshot (thr)");
    is >> thr_.fuel_used;
    for (double& v : thr_.on_time_accum) is >> v;

    if (!(is >> tag) || tag != "sun") return fail("malformed snapshot (sun)");
    is >> sun_.t;

    if (!(is >> tag) || tag != "pd") return fail("malformed snapshot (pd)");
    int mode = 0;
    is >> mode;
    pd_.mode = static_cast<CtrlMode>(mode);
    for (int i = 0; i < 3; ++i) is >> pd_.integral[i];

    if (!(is >> tag) || tag != "mission") return fail("malformed snapshot (mission)");
    int phase = 0;
    is >> phase >> ms_.phase_time;
    ms_.phase = static_cast<MissionPhase>(phase);
    for (int i = 0; i < 4; ++i) is >> ms_.q_target[i];
    for (int i = 0; i < 4; ++i) is >> ms_.q_slew[i];

    if (!(is >> tag) || tag != "sunout") return fail("malformed snapshot (sunout)");
    for (int i = 0; i < 3; ++i) is >> so_.sun_n[i];
    for (int i = 0; i < 4; ++i) is >> so_.q_sun_pointing[i];

    if (!(is >> tag) || tag != "ref") return fail("malformed snapshot (ref)");
    for (int i = 0; i < 4; ++i) is >> mo_.q_desired[i];
    int ctrl = 0;
    is >> ctrl;
    mo_.ctrl_mode = static_cast<CtrlMode>(ctrl);

    if (!(is >> tag) || tag != "ext") return fail("malformed snapshot (ext)");
    for (int i = 0; i < 3; ++i) is >> ext_.force_b[i];
    for (int i = 0; i < 3; ++i) is >> ext_.torque_b[i];
    for (int i = 0; i < 4; ++i) is >> ext_.q_cmd[i];
    is >> ext_.q_cmd_enable;

    if (!(is >> tag) || tag != "hold") return fail("malformed snapshot (hold)");
    for (int i = 0; i < 3; ++i) is >> last_tau_[i];
    for (int i = 0; i < spec_.thrusters.n; ++i) is >> ti_.u[static_cast<std::size_t>(i)];

    if (!(is >> tag) || tag != "imu") return fail("malformed snapshot (imu)");
    for (int i = 0; i < 3; ++i) is >> imu_.bias[i];
    is >> imu_.rng;

    if (!(is >> tag) || tag != "ukf") return fail("malformed snapshot (ukf)");
    for (int i = 0; i < 4; ++i) is >> ukf_.q[i];
    for (int i = 0; i < 3; ++i) is >> ukf_.bias[i];
    for (int r = 0; r < 6; ++r)
        for (int c = 0; c < 6; ++c) is >> ukf_.P(r, c);
    int ukf_init = 0;
    is >> ukf_init
       >> ukf_.measurements_used
       >> ukf_.measurements_rejected
       >> ukf_.reject_streak;
    ukf_.initialized = (ukf_init != 0);
    for (int i = 0; i < 3; ++i) is >> ukf_.omega_prev[i];
    int ukf_prev = 0;
    is >> ukf_prev;
    ukf_.have_prev = (ukf_prev != 0);

    // Optional QRAUKF block (present only when that filter is enabled).
    if (!(is >> tag)) return fail("snapshot truncated at ukf/rng");
    if (tag == "qraukf") {
        for (int i = 0; i < 4; ++i) is >> qraukf_.q[i];
        for (int i = 0; i < 3; ++i) is >> qraukf_.bias[i];
        for (int r = 0; r < 6; ++r)
            for (int c = 0; c < 6; ++c) is >> qraukf_.P(r, c);
        int q_init = 0;
        is >> q_init
           >> qraukf_.measurements_used
           >> qraukf_.measurements_rejected
           >> qraukf_.reject_streak
           >> qraukf_.coast_steps
           >> qraukf_.q_factor;
        qraukf_.initialized = (q_init != 0);
        for (int i = 0; i < 3; ++i) is >> qraukf_.r_diag[i];
        for (int i = 0; i < 3; ++i) is >> qraukf_.omega_prev[i];
        for (int i = 0; i < 3; ++i) is >> qraukf_.omega_nom[i];
        int q_prev = 0;
        is >> q_prev;
        qraukf_.have_prev = (q_prev != 0);
        if (!(is >> tag)) return fail("malformed snapshot (rng)");
    }
    if (tag != "rng") return fail("malformed snapshot (rng)");
    is >> star_.rng >> star_.valid;

    if (is.fail()) return fail("snapshot truncated or corrupt");

    // Re-derive what is cheap and derived: the integrator restarts from the
    // restored plant state, and the telemetry reflects it.
    integ_->reset(dyn_);
    fill_telemetry();
    return true;
}

// ---- online QRAUKF tuning (QRAUKF-002) --------------------------------

bool SingleRun::tuner_due() const {
    if (!tune_cfg_.enabled) return false;
    const int n = tuner_updates();
    if (n >= tune_cfg_.horizon) return true;
    return tune_cfg_.nis_window > 0 &&
           tune_nis_streak_ >= tune_cfg_.nis_window &&
           n >= tune_cfg_.min_updates;
}

void SingleRun::clear_tuner_rows() {
    tune_rows_.clear();
    tune_nis_streak_ = 0;
}

void SingleRun::apply_qraukf_params(const QraUkfParams& p) {
    spec_.qraukf = p;
    // Only the tuning changes.  The filter state (q, P, bias, r_diag,
    // q_factor, coast_steps and the innovation diagnostics) carries over,
    // which is the segmented-boundary semantics validated off-line.
    qraukf_.params = p;
}

} // namespace sad
