#include <cstdlib>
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
// WGS84 ground geometry, shared by the online distance KPI and the
// distance-conditioned pointing law.
// ---------------------------------------------------------------------------
constexpr double kWgsA = 6378137.0;
constexpr double kWgsF = 1.0 / 298.257223563;
constexpr double kWgsB = kWgsA * (1.0 - kWgsF);

inline Mat3 earth_rot(double theta) {
    Mat3 R;
    R << std::cos(theta), -std::sin(theta), 0.0,
         std::sin(theta),  std::cos(theta), 0.0,
         0.0, 0.0, 1.0;
    return R;
}

inline Vec3 wgs84_target_ecef(double lon_rad, double lat_rad) {
    const double e2 = kWgsF * (2.0 - kWgsF);
    const double n = kWgsA / std::sqrt(1.0 - e2 * std::sin(lat_rad) * std::sin(lat_rad));
    return Vec3(n * std::cos(lat_rad) * std::cos(lon_rad),
                n * std::cos(lat_rad) * std::sin(lon_rad),
                n * (1.0 - e2) * std::sin(lat_rad));
}

inline bool ray_ellipsoid_ecef(const Vec3& r, const Vec3& d, Vec3& hit) {
    const Vec3 q(r[0] / kWgsA, r[1] / kWgsA, r[2] / kWgsB);
    const Vec3 w(d[0] / kWgsA, d[1] / kWgsA, d[2] / kWgsB);
    const double A = w.dot(w);
    const double B = 2.0 * q.dot(w);
    const double C = q.dot(q) - 1.0;
    const double disc = B * B - 4.0 * A * C;
    if (A <= 0.0 || disc <= 0.0) return false;
    const double t = (-B - std::sqrt(disc)) / (2.0 * A);
    if (!(t > 0.0)) return false;
    hit = r + t * d;
    return true;
}

inline void geodetic_ecef(const Vec3& p, double& lat_rad, double& lon_rad) {
    const double e2 = kWgsF * (2.0 - kWgsF);
    const double ep2 = (kWgsA * kWgsA - kWgsB * kWgsB) / (kWgsB * kWgsB);
    lon_rad = std::atan2(p[1], p[0]);
    const double pxy = std::hypot(p[0], p[1]);
    const double th = std::atan2(p[2] * kWgsA, pxy * kWgsB);
    lat_rad = std::atan2(p[2] + ep2 * kWgsB * std::pow(std::sin(th), 3),
                         pxy - e2 * kWgsA * std::pow(std::cos(th), 3));
}

inline Vec3 ellipsoid_normal_ecef(const Vec3& p) {
    Vec3 n(p[0] / (kWgsA * kWgsA), p[1] / (kWgsA * kWgsA),
           p[2] / (kWgsB * kWgsB));
    const double nn = n.norm();
    return nn > 1e-15 ? n / nn : Vec3(0.0, 0.0, 1.0);
}

inline double enu_distance_m(double lat0, double lon0,
                             double lat, double lon) {
    const double e2 = kWgsF * (2.0 - kWgsF);
    const double sl = std::sin(lat0), cl = std::cos(lat0);
    const double W = std::sqrt(1.0 - e2 * sl * sl);
    const double M = kWgsA * (1.0 - e2) / (W * W * W);
    const double N = kWgsA / W;
    const double north = (lat - lat0) * M;
    double dlon = lon - lon0;
    while (dlon > M_PI) dlon -= 2.0 * M_PI;
    while (dlon < -M_PI) dlon += 2.0 * M_PI;
    const double east = dlon * N * cl;
    return std::hypot(east, north);
}

// Ground offset of a body direction (inertial) from the WGS84 target, and the
// corresponding boresight angle to the target LOS.  Returns distance [m] and
// angle [rad]; !finite when the ray misses the Earth.
struct GroundOffset {
    double distance_m = std::nan("1");
    double angle_rad = std::nan("1");
    double elevation_rad = std::nan("1");
    Vec3 hit_ecef = Vec3::Zero();
};
inline GroundOffset ground_offset(double t, const Vec3& r_eci,
                                  const Vec3& dir_eci, double lon_deg,
                                  double lat_deg) {
    GroundOffset out;
    const double lon = lon_deg * M_PI / 180.0;
    const double lat = lat_deg * M_PI / 180.0;
    const double th = 7.2921159e-5 * t;
    const Mat3 R = earth_rot(th);
    const Mat3 Rt = R.transpose();
    const Vec3 target_ecef = wgs84_target_ecef(lon, lat);
    const Vec3 target_eci = R * target_ecef;
    const Vec3 los = target_eci - r_eci;
    if (los.norm() <= 1e-9) return out;
    const Vec3 d_ecef = Rt * dir_eci;
    Vec3 hit;
    if (!ray_ellipsoid_ecef(Rt * r_eci, d_ecef, hit)) return out;
    double la, lo;
    geodetic_ecef(hit, la, lo);
    out.distance_m = enu_distance_m(lat, lon, la, lo);
    const double c = std::min(std::max(dir_eci.dot(los.normalized()), -1.0), 1.0);
    out.angle_rad = std::acos(c);
    // Spacecraft elevation above the target's local horizon.  At el<=0 the
    // target is below the spacecraft horizon; the first ellipsoid hit is the
    // near-side Earth, not the target, and the ground KPI is invalid.
    const Vec3 up_t = (R * target_ecef.normalized());
    const Vec3 ds = r_eci - target_eci;
    out.elevation_rad = std::asin(std::min(std::max(
        ds.dot(up_t) / std::max(ds.norm(), 1e-9), -1.0), 1.0));
    out.hit_ecef = hit;
    return out;
}

} // namespace

GroundPointing ground_pointing_eci(double t, const Vec3& r_eci,
                                   const Vec3& dir_eci, double lon_deg,
                                   double lat_deg, double floor_deg) {
    GroundPointing gp;
    const double lon = lon_deg * M_PI / 180.0;
    const double lat = lat_deg * M_PI / 180.0;
    const double th = 7.2921159e-5 * t;
    const Mat3 R = earth_rot(th);
    const Mat3 Rt = R.transpose();
    const Vec3 target_ecef = wgs84_target_ecef(lon, lat);
    const Vec3 target_eci = R * target_ecef;
    const Vec3 u = dir_eci.normalized();
    const Vec3 los = target_eci - r_eci;
    const double slant = los.norm();
    if (slant <= 1e-9) return gp;
    const Vec3 u_los = los / slant;
    Vec3 hit;
    if (!ray_ellipsoid_ecef(Rt * r_eci, Rt * u, hit)) return gp;
    const Vec3 n_hit_ecef = ellipsoid_normal_ecef(hit);
    const Vec3 n_hit = R * n_hit_ecef;
    const Vec3 n_tgt = R * ellipsoid_normal_ecef(target_ecef);

    // Target tangent frame: in-plane is the LOS projection on the tangent
    // plane; cross is normal x in-plane.
    Vec3 e_in = u_los - n_tgt * n_tgt.dot(u_los);
    if (e_in.norm() < 1e-9) {
        Vec3 seed(0.0, 0.0, 1.0);
        if (std::fabs(n_tgt.dot(seed)) > 0.9) seed = Vec3(1.0, 0.0, 0.0);
        e_in = seed - n_tgt * n_tgt.dot(seed);
    }
    e_in.normalize();
    Vec3 e_cross = n_tgt.cross(e_in);
    if (e_cross.norm() < 1e-9) return gp;
    e_cross.normalize();

    const Vec3 dvec = R * hit - target_eci;
    gp.hit_ecef = hit;
    gp.normal_ecef = n_hit_ecef;
    gp.cross_axis_eci = e_cross;
    gp.inplane_axis_eci = e_in;
    gp.range_m = (R * hit - r_eci).norm();
    gp.angle_rad = std::acos(std::min(std::max(u.dot(u_los), -1.0), 1.0));
    gp.ground_cross_m = dvec.dot(e_cross);
    gp.ground_inplane_m = dvec.dot(e_in);
    gp.ground_distance_m = std::hypot(gp.ground_cross_m, gp.ground_inplane_m);

    double den = n_hit.dot(u);
    if (floor_deg > 0.0) {
        const double fl = std::sin(floor_deg * M_PI / 180.0);
        if (std::fabs(den) < fl) den = (den >= 0.0 ? fl : -fl);
    }
    if (std::fabs(den) < 1e-12) return gp;
    for (int j = 0; j < 3; ++j) {
        Vec3 e_j = Vec3::Zero();
        e_j[j] = 1.0;
        const Vec3 du = e_j.cross(u);
        const Vec3 dp = gp.range_m *
            (du - u * (n_hit.dot(du) / den));
        gp.J[0][j] = dp.dot(e_cross);
        gp.J[1][j] = dp.dot(e_in);
    }
    gp.valid = true;
    return gp;
}

Vec3 task_ground_rotation(const double J[2][3], double e_cross_m,
                          double e_inplane_m, double lambda_rel,
                          double k_cross, double k_inplane) {
    const double a = J[0][0] * J[0][0] + J[0][1] * J[0][1] + J[0][2] * J[0][2];
    const double b = J[0][0] * J[1][0] + J[0][1] * J[1][1] + J[0][2] * J[1][2];
    const double d = J[1][0] * J[1][0] + J[1][1] * J[1][1] + J[1][2] * J[1][2];
    const double reg = std::max(0.5 * lambda_rel * (a + d), 1e-12);
    const double A = a + reg, D = d + reg;
    const double det = A * D - b * b;
    if (!(std::fabs(det) > 1e-30)) return Vec3::Zero();
    const double r0 = k_cross * e_cross_m;
    const double r1 = k_inplane * e_inplane_m;
    const double x = (D * r0 - b * r1) / det;
    const double y = (-b * r0 + A * r1) / det;
    Vec3 out = Vec3::Zero();
    for (int j = 0; j < 3; ++j) out[j] = J[0][j] * x + J[1][j] * y;
    return out;
}

namespace {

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
ThrusterParams default_thruster_params(int preset) {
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

    // impulse bit per jet at three authority levels.  The geometry is unchanged
    // -- it is validated (rank 6, three 2-command blocks, full +/- authority) --
    // so a preset only rescales the thrust and the torque it buys:
    //   0.500 N -> Tx 0.150  Ty 0.050  Tz 0.100 N m   (detumble-sized)
    //   0.050 N ->        0.015       0.005       0.010
    //   0.020 N ->        0.006       0.002       0.004
    const double t_max = (preset == 1) ? 0.050 : (preset == 2) ? 0.020 : 0.500;
    ThrusterParams tp;
    tp.n = 12;
    tp.pos.resize(12);
    tp.dir.resize(12);
    tp.tmax.assign(12, t_max);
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
    if (!(s.track_ref_rate_max >= 0.0))              bad("track_ref_rate_max must be >= 0");
    if (!(s.track_fine_rate >= 0.0))                 bad("track_fine_rate must be >= 0");
    if (!(s.point_blend_rate >= 0.0))                bad("point_blend_rate must be >= 0");
    if (!(s.point_lead_s >= 0.0))                    bad("point_lead_s must be >= 0");
    if (!(s.point_lead2_s >= -1.0))                  bad("point_lead2_s must be >= -1 (-1 = same as point_lead_s)");
    if (!(s.point_blend_settle_s >= 0.0))            bad("point_blend_settle_s must be >= 0");
    if (!(s.point_roll_max_deg >= 0.0))              bad("point_roll_max_deg must be >= 0");
    if (!(s.point_roll_rate_deg_s >= 0.0))           bad("point_roll_rate_deg_s must be >= 0");
    if (!(s.point_roll_n >= 0))                      bad("point_roll_n must be >= 0");
    if (!(s.point_roll_dwell_s >= 0.0))              bad("point_roll_dwell_s must be >= 0");
    if (s.maneuver_t0_s > 0.0 || s.maneuver_t2_s > 0.0 || !s.maneuver_starts_s.empty()) {
        if (!(s.maneuver_t0_s >= 0.0))       bad("maneuver_t0_s must be >= 0");
        if (!(s.maneuver_t2_s >= 0.0))       bad("maneuver_t2_s must be >= 0");
        if (!(s.maneuver_hold_s >= 0.0))     bad("maneuver_hold_s must be >= 0");
        if (!(s.maneuver_slew_s > 0.0))      bad("maneuver_slew_s must be > 0");
        if (!(s.maneuver_angle_deg > 0.0))   bad("maneuver_angle_deg must be > 0");
        unsigned axes = 0;
        for (const int axis : s.maneuver_axes) {
            if (axis < -3 || axis > 3 || axis == 0) bad("invalid calibration axis");
            axes |= 1u << (std::abs(axis) - 1);
        }
        if (axes != 7u) bad("calibration must use three distinct body axes");
        const double total = 6.0 * (s.maneuver_slew_s + s.maneuver_hold_s) +
                             s.maneuver_hold_s;
        if (!s.maneuver_starts_s.empty() && (s.maneuver_t0_s > 0.0 || s.maneuver_t2_s > 0.0))
            bad("use either the maneuver schedule or the two legacy start times");
        double previous_end = 0.0;
        for (const double start : s.maneuver_starts_s) {
            if (!std::isfinite(start) || start <= 0.0 || start < previous_end)
                bad("invalid or overlapping calibration schedule");
            previous_end = start + total;
        }
        if (s.maneuver_t0_s > 0.0 && s.maneuver_t2_s > 0.0) {
            if (s.maneuver_t2_s < s.maneuver_t0_s)
                bad("maneuver_t2_s must not precede maneuver_t0_s");
            if (s.maneuver_t2_s < s.maneuver_t0_s + total)
                bad("calibration blocks must not overlap");
        }
    }
    if (!(s.st_secondary >= 0 && s.st_secondary <= 2))
        bad("st_secondary must be 0 (off), 1 (selection) or 2 (fusion)");
    if (!(s.t_settle_budget > 0.0))          bad("t_settle_budget must be > 0");
    if ((s.point_error_mode >= 3 && s.point_error_mode <= 7) &&
        !(std::isfinite(s.ground_outer_gain) && s.ground_outer_gain >= 0.0))
        bad("ground_outer_gain must be finite and >= 0");
    if ((s.point_error_mode == 6 || s.point_error_mode == 7) && (!(s.dt_track > 0.0) ||
        s.ground_prediction_s > 128.0 * s.dt_track ||
        !s.pd.inertia.allFinite() || s.pd.inertia.minCoeff() <= 0.0))
        bad("PID rollout requires positive inertia and at most 128 track steps");
    if ((s.point_error_mode >= 5 && s.point_error_mode <= 7) &&
        !(std::isfinite(s.ground_prediction_s) && s.ground_prediction_s >= 0.0))
        bad("ground_prediction_s must be finite and >= 0");
    if (s.point_error_mode == 7 &&
        !(s.ground_pass2_weight >= 0.0 && s.ground_pass2_weight <= 1.0))
        bad("ground_pass2_weight must be in [0, 1]");
    if (!(std::isfinite(s.intercept_horizon_s) && s.intercept_horizon_s > 0.0 &&
          std::isfinite(s.intercept_low_horizon_s) && s.intercept_low_horizon_s > 0.0 &&
          std::isfinite(s.intercept_capture_m) && s.intercept_capture_m >= 0.0 &&
          std::isfinite(s.intercept_low_capture_m) && s.intercept_low_capture_m >= 0.0 &&
          s.intercept_torque_fraction >= 0.0 && s.intercept_torque_fraction <= 1.0))
        bad("invalid intercept horizon, capture radius or torque fraction");
    if (!s.est_command_torque_gain.allFinite() ||
        s.est_command_torque_gain.minCoeff() <= 0.0 ||
        !std::isfinite(s.est_command_torque_gain_epoch_s) ||
        s.est_command_torque_gain_epoch_s < 0.0)
        bad("invalid estimator command torque gain or epoch");
    double prior_coast_end = 0.0;
    for (double start : s.inertia_coast_start_s) {
        if (!std::isfinite(start) || start < prior_coast_end)
            bad("inertia coast experiments must be finite and separated by at least 12 s");
        prior_coast_end = start + 12.0;
    }
    if (!std::isfinite(s.est_disturbance_observer_tau_s) ||
        s.est_disturbance_observer_tau_s < 0.0 ||
        !std::isfinite(s.est_disturbance_observer_epoch_s) ||
        s.est_disturbance_observer_epoch_s < 0.0 ||
        (s.est_disturbance_observer_tau_s > 0.0 &&
         (!s.est_command_midpoint || s.lqg_ordering || s.qraukf.disturbance_feedforward)))
        bad("disturbance observer requires commanded midpoint without other torque feedforward");
    if (!std::isfinite(s.ctrl_disturbance_rejection_gain) ||
        s.ctrl_disturbance_rejection_gain < 0.0 || s.ctrl_disturbance_rejection_gain > 1.0)
        bad("disturbance rejection gain must be in [0, 1]");
    if (!std::isfinite(s.ctrl_attitude_weight_tau_s) || s.ctrl_attitude_weight_tau_s < 0.)
        bad("attitude sample weight time constant must be finite and nonnegative");
    if (!std::isfinite(s.ctrl_transport_rate_tau_s) || s.ctrl_transport_rate_tau_s < 0.)
        bad("transport rate time constant must be finite and nonnegative");
    if (!std::isfinite(s.tracker_fit_pair_sigma_arcsec) || s.tracker_fit_pair_sigma_arcsec <= 0. ||
        !std::isfinite(s.tracker_fit_drift_sigma_arcsec_s) || s.tracker_fit_drift_sigma_arcsec_s < 0.)
        bad("tracker fitting uncertainties must be finite and physically valid");
    if (!std::isfinite(s.ctrl_attitude_window_s) || s.ctrl_attitude_window_s < 0.0 ||
        (s.ctrl_attitude_window_s > 0.0 && (!s.ctrl_use_est || !s.qraukf.enabled ||
                                           s.lqg_ordering || !s.ctrl_use_est_rate)))
        bad("attitude window requires estimated QRAUKF feedback and time-aligned rate");
    if (!s.ctrl_st_common_bias.allFinite() ||
        !std::isfinite(s.ctrl_st_common_bias_epoch_s) || s.ctrl_st_common_bias_epoch_s < 0.0)
        bad("invalid tracker common bias calibration");
    if (!std::isfinite(s.est_primary_sigma_scale) || s.est_primary_sigma_scale <= 0.0)
        bad("est_primary_sigma_scale must be finite and positive");
    if (!s.ctrl_st_common_bias_second.allFinite() ||
        !std::isfinite(s.ctrl_st_common_bias_second_epoch_s) ||
        s.ctrl_st_common_bias_second_epoch_s < 0.0 ||
        (s.ctrl_st_common_bias_second_epoch_s > 0.0 &&
         s.ctrl_st_common_bias_second_epoch_s <= s.ctrl_st_common_bias_epoch_s))
        bad("invalid second tracker common bias calibration epoch");
    if (s.common_bias_update_epochs_s.size() != s.common_bias_updates.size())
        bad("each common bias update needs an epoch and a vector");
    double prior_bias_epoch = 0.0;
    for (std::size_t k = 0; k < s.common_bias_updates.size(); ++k) {
        const double epoch = s.common_bias_update_epochs_s[k];
        if (!std::isfinite(epoch) || epoch <= prior_bias_epoch || !s.common_bias_updates[k].allFinite())
            bad("invalid common bias update schedule");
        prior_bias_epoch = epoch;
    }
    if (!std::isfinite(s.phase_semimajor_offset_m) ||
        (s.phase_semimajor_offset_m != 0.0 &&
         (!s.orbit_hold.enabled || s.use_rw || s.thruster_mode == 1 || s.thruster_mode == 2 ||
          !std::isfinite(s.phase_start_s) || !std::isfinite(s.phase_end_s) ||
          s.phase_start_s < 0.0 || s.phase_end_s <= s.phase_start_s ||
          s.R_orbit + s.phase_semimajor_offset_m <= 0.0)))
        bad("orbit phasing requires the force allocator, orbit hold, and a valid time window");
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
    if (s.thruster_preset < 0 || s.thruster_preset > 2) bad("thruster_preset must be 0, 1 or 2");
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
    if (!(s.st_acq_rate >= 0.0))    bad("st_acq_rate must be >= 0");
    if (!(s.st_acq_rate_sigma >= 0.0))  bad("st_acq_rate_sigma must be >= 0");
    if (!(s.st_failure_rate >= 0.0))    bad("st_failure_rate must be >= 0");
    if (!(s.st_reacq_time >= 0.0))      bad("st_reacq_time must be >= 0");
    if (!(s.st_reacq_time_sigma >= 0.0)) bad("st_reacq_time_sigma must be >= 0");

    // environment
    if (!(s.sun.distance > 0.0)) bad("sun_distance must be > 0");
    if (!(s.sun.year > 0.0))     bad("sun_year must be > 0");
}

void SingleRun::init(const ScenarioSpec& s) {
    validate(s);
    spec_ = s;
    record_history_ = s.record_history;
    record_filter_diag_ = s.record_filter_diag && s.record_history;
    ctrl_noise_rng_.seed(s.seed ^ 0x5bd1e995u);
    ctrl_rate_noise_rng_.seed(s.seed ^ 0x27d4eb2fu);
    est_initialized_ = false;
    ctrl_attitude_history_.clear();
    ctrl_attitude_gyro_ = Vec4(0., 0., 0., 1.);
    tracker_fit_calibrated_ = false;
    tracker_fit_history_.clear();
    ctrl_attitude_bias_.setZero();
    ctrl_attitude_member_ = -1;
    ctrl_transport_rate_valid_ = false;
    ctrl_attitude_mean_t_ = -1.;
    ctrl_attitude_rate_delta_.setZero();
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
    if (spec_.phase_semimajor_offset_m != 0.0) {
        hash_value(h, spec_.phase_semimajor_offset_m);
        hash_value(h, spec_.phase_start_s);
        hash_value(h, spec_.phase_end_s);
    }
    hash_value(h, spec_.orbit_hold.enabled);
    hash_value(h, spec_.orbit_hold.r_ref);
    hash_value(h, spec_.orbit_hold.a_deadband);
    hash_value(h, spec_.orbit_hold.deadband);
    hash_value(h, spec_.orbit_hold.k_a);
    hash_value(h, spec_.orbit_hold.k_x);
    hash_value(h, spec_.orbit_hold.k_xd);
    hash_value(h, spec_.orbit_hold.max_accel);
    hash_value(h, spec_.cached_alloc);
    if (spec_.bank.n_total > 1) {
        hash_value(h, spec_.bank.n_total);
        hash_value(h, spec_.bank.w_lo);
        hash_value(h, spec_.bank.w_hi);
        hash_value(h, spec_.bank.coast_enter);
        hash_value(h, spec_.bank.coast_exit);
        hash_value(h, spec_.bank.idx_low);
        hash_value(h, spec_.bank.idx_mid);
        hash_value(h, spec_.bank.idx_high);
        hash_value(h, spec_.bank.idx_coast);
        hash_value(h, spec_.bank.handover_copy ? 1 : 0);
        for (int k = 0; k < spec_.bank.n_total - 1 && k < kMaxBankExtras; ++k) {
            const BankMemberParams& m = spec_.bank.extra[k];
            hash_value(h, static_cast<int>(m.kind));
            hash_value(h, m.qra.gamma);
            hash_value(h, m.qra.alpha);
            hash_value(h, m.qra.q_obs);
            hash_value(h, m.qra.q_gyro);
            hash_value(h, m.qra.q_bias);
            hash_value(h, m.qra.rho);
            hash_value(h, m.qra.huber_delta);
            hash_value(h, m.qra.gate_sigma);
            hash_value(h, static_cast<int>(m.qra.rate_source));
        }
    }
    hash_value(h, spec_.star.sigma);
    hash_value(h, spec_.star.rate_cap);
    hash_value(h, spec_.star.dropout_prob);
    if (spec_.star_tracker_model >= 2) {
        // the catalogue/geometry knobs of the pseudo-realistic sensor
        const CatalogueStarTrackerParams& c = spec_.catalogue_star;
        hash_value(h, c.n_cat);
        hash_value(h, c.n_max);
        hash_value(h, c.n_min);
        hash_value(h, c.fov_half);
        hash_value(h, c.r_earth);
        hash_value(h, c.sun_excl_deg);
        hash_value(h, c.earth_excl_deg);
        hash_value(h, c.t_acq);
        hash_value(h, c.sensor_ts);
        hash_value(h, c.bias_max);
        hash_value(h, c.sigma_static);
        hash_value(h, c.mount_cant_deg);
        hash_value(h, c.mount_azim_deg);
        if (c.streak) {
            // only mixed in when on, so the default (off) config hash is
            // unchanged and the goldens stay valid
            hash_value(h, 1);
            hash_value(h, c.streak_t_exp);
            hash_value(h, c.streak_ifov);
            hash_value(h, c.streak_psf_sigma_px);
            hash_value(h, c.streak_max_px);
        }
    }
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
        hash_value(h, spec_.qraukf.q_st);
        hash_value(h, spec_.qraukf.q_rate);
        hash_value(h, spec_.qraukf.q_att);
        hash_value(h, spec_.qraukf.p0_att);
        hash_value(h, spec_.qraukf.p0_bias);
        hash_value(h, spec_.qraukf.p0_st);
        hash_value(h, spec_.qraukf.p0_rate);
        hash_vec(h, spec_.qraukf.inertia);
        hash_value(h, static_cast<int>(spec_.qraukf.rate_source));
        hash_value(h, spec_.qraukf.gate_sigma);
        hash_value(h, spec_.qraukf.gate_bias_sigma);
        hash_value(h, spec_.qraukf.huber_delta);
        hash_value(h, spec_.qraukf.rho);
        hash_value(h, spec_.qraukf.adapt);
        hash_value(h, spec_.qraukf.disable_gauge);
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
    hash_value(h, spec_.qraukf_seed_truth_t_s);
    hash_value(h, spec_.qraukf_seed_truth_t2_s);
    if (spec_.maneuver_t0_s > 0.0 || spec_.maneuver_t2_s > 0.0 || !spec_.maneuver_starts_s.empty()) {
        // Only hash the blocks when armed: a production run keeps the
        // pre-maneuver config identity (and restores old snapshots).
        hash_value(h, spec_.maneuver_t0_s);
        hash_value(h, spec_.maneuver_t2_s);
        if (!spec_.maneuver_starts_s.empty()) {
            hash_value(h, spec_.maneuver_starts_s.size());
            for (const double start : spec_.maneuver_starts_s) hash_value(h, start);
        }
        hash_value(h, spec_.maneuver_hold_s);
        hash_value(h, spec_.maneuver_slew_s);
        hash_value(h, spec_.maneuver_angle_deg);
        if (spec_.maneuver_axes != std::array<int, 3>{{1, -2, 3}})
            for (const int axis : spec_.maneuver_axes) hash_value(h, axis);
    }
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
    hash_value(h, spec_.track_ref_rate_max);
    hash_value(h, spec_.track_fine_rate);
    hash_value(h, spec_.point_blend_rate);
    hash_value(h, spec_.point_lead_s);
    hash_value(h, spec_.point_lead2_s);
    hash_value(h, spec_.point_blend_settle_s);
    hash_value(h, spec_.point_roll_avoid);
    hash_value(h, spec_.point_roll_max_deg);
    hash_value(h, spec_.point_roll_rate_deg_s);
    hash_value(h, spec_.point_roll_n);
    hash_value(h, spec_.point_roll_dwell_s);
    hash_value(h, spec_.point_roll_margin_deg);
    hash_value(h, spec_.thruster_preset);
    hash_value(h, spec_.ctrl_predict_truth);
    hash_value(h, spec_.point_hold_los);
    hash_value(h, spec_.est_update_then_predict);
    hash_value(h, spec_.st_secondary);
    hash_value(h, spec_.st2_mount_cant_deg);
    hash_value(h, spec_.st2_mount_azim_deg);
    hash_value(h, spec_.t_settle_budget);
    hash_value(h, spec_.t_track);
    hash_value(h, spec_.t_timeout_extra);
    hash_value(h, spec_.max_steps);
    hash_value(h, spec_.stop_at_track_start);
    if (!spec_.ctrl_st_common_bias.isZero()) {
        hash_vec(h, spec_.ctrl_st_common_bias);
        hash_value(h, spec_.ctrl_st_common_bias_epoch_s);
    }
    if (spec_.ctrl_st_common_bias_second_epoch_s > 0.0) {
        hash_vec(h, spec_.ctrl_st_common_bias_second);
        hash_value(h, spec_.ctrl_st_common_bias_second_epoch_s);
    }
    if (!spec_.common_bias_updates.empty()) {
        hash_value(h, spec_.common_bias_updates.size());
        for (std::size_t k = 0; k < spec_.common_bias_updates.size(); ++k) {
            hash_value(h, spec_.common_bias_update_epochs_s[k]);
            hash_vec(h, spec_.common_bias_updates[k]);
        }
    }
    if (spec_.est_primary_sigma_scale != 1.0) hash_value(h, spec_.est_primary_sigma_scale);
    if (!spec_.inertia_coast_start_s.empty()) {
        hash_value(h, spec_.inertia_coast_start_s.size());
        for (double start : spec_.inertia_coast_start_s) hash_value(h, start);
    }
    if (spec_.est_command_midpoint) hash_value(h, spec_.est_command_midpoint);
    if (spec_.est_disturbance_observer_tau_s > 0.) {
        hash_value(h, spec_.est_disturbance_observer_tau_s);
        hash_value(h, spec_.est_disturbance_observer_epoch_s);
        hash_value(h, spec_.est_disturbance_observer_rate);
        hash_value(h, spec_.est_disturbance_observer_attitude);
    }
    if (spec_.est_rigid_body_midpoint) hash_value(h, spec_.est_rigid_body_midpoint);
    if (spec_.ctrl_attitude_window_s > 0.) hash_value(h, spec_.ctrl_attitude_window_s);
    if (spec_.ctrl_attitude_tracker_fit) {
        hash_value(h, spec_.ctrl_attitude_tracker_fit);
        hash_value(h, spec_.tracker_fit_pair_sigma_arcsec);
        hash_value(h, spec_.tracker_fit_drift_sigma_arcsec_s);
    }
    if (spec_.ctrl_attitude_window_rate) hash_value(h, spec_.ctrl_attitude_window_rate);
    if (spec_.ctrl_attitude_window_linear) hash_value(h, spec_.ctrl_attitude_window_linear);
    if (spec_.ctrl_transport_rate_tau_s > 0.) hash_value(h, spec_.ctrl_transport_rate_tau_s);
    if (spec_.ctrl_attitude_weight_tau_s > 0.) hash_value(h, spec_.ctrl_attitude_weight_tau_s);
    if (spec_.diagnostic_truth_net_torque) hash_value(h, spec_.diagnostic_truth_net_torque);
    if (spec_.ctrl_disturbance_rejection) hash_value(h, spec_.ctrl_disturbance_rejection);
    if (spec_.ctrl_disturbance_rejection && spec_.ctrl_disturbance_rejection_gain != 1.0)
        hash_value(h, spec_.ctrl_disturbance_rejection_gain);
    if ((spec_.est_command_torque_gain.array() != 1.0).any()) {
        hash_vec(h, spec_.est_command_torque_gain);
        hash_value(h, spec_.est_command_torque_gain_epoch_s);
    }
    if (spec_.point_controller >= 2 && spec_.point_controller <= 3) hash_value(h, spec_.point_controller);
    if (spec_.intercept_horizon_s != 1.0 || spec_.intercept_capture_m != 25.0 ||
        spec_.intercept_low_horizon_s != 0.5 || spec_.intercept_low_capture_m != 10.0 ||
        spec_.intercept_torque_fraction != 0.25) {
        hash_value(h, spec_.intercept_horizon_s);
        hash_value(h, spec_.intercept_capture_m);
        hash_value(h, spec_.intercept_low_horizon_s);
        hash_value(h, spec_.intercept_low_capture_m);
        hash_value(h, spec_.intercept_torque_fraction);
    }
    if ((spec_.point_error_mode >= 3 && spec_.point_error_mode <= 7)) {
        hash_value(h, spec_.point_error_mode);
        hash_value(h, spec_.ground_outer_gain);
        if (spec_.point_error_mode >= 5) hash_value(h, spec_.ground_prediction_s);
        if (spec_.point_error_mode == 7 && spec_.ground_pass2_weight != 1.0)
            hash_value(h, spec_.ground_pass2_weight);
    }
    if (spec_.lab10_detumble || spec_.lab10_pointing) {
        hash_value(h, spec_.lab10_detumble);
        hash_value(h, spec_.lab10_pointing);
    }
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
    filter_bank_init(bank_, spec_.bank);
    est_pub_q_    = spec_.qraukf.enabled ? qraukf_.q : ukf_.q;
    est_pub_bias_ = spec_.qraukf.enabled ? qraukf_.bias : ukf_.bias;
    est_pub_init_ = false;
    truth_seeded_ = false;
    truth_seeded2_ = false;
    maneuver_started_ = false;
    maneuver_q_start_ = Vec4(0, 0, 0, 1);
    maneuver_started2_ = false;
    maneuver_q_start2_ = Vec4(0, 0, 0, 1);
    q_ref_lim_init_ = false;
    q_ref_lim_ = Vec4(0, 0, 0, 1);
    point_blend_init_ = false;
    point_blend_dir_ = Vec3(1, 0, 0);
    task_integral_cross_ = 0.0;
    task_integral_inplane_ = 0.0;
    point_roll_bias_ = 0.0;
    point_roll_count_ = 0;
    point_roll_last_t_ = -1.0e9;
    point_roll_target_ = 0.0;
    est_pub_member_ = 0;
    est_att_sq_ = 0.0; est_att_max_ = 0.0; est_bias_sq_ = 0.0;
    est_st_bias_sq_ = 0.0; est_st_bias2_sq_ = 0.0;
    est_st_bias_n_ = 0; est_st_bias2_n_ = 0;
    est_att_max_track_ = 0.0; est_att_max_detumble_ = 0.0; est_att_max_slew_ = 0.0;
    est_n_ = 0; est_bias_n_ = 0;
    est_att_sq_track_ = 0.0; est_att_max_track_ = 0.0; est_n_track_ = 0;
    est_att_sq_obs_ = 0.0; est_att_sq_coast_ = 0.0;
    est_att_sq_quiet_ = 0.0; est_n_quiet_ = 0;
    est_n_obs_ = 0; est_n_coast_ = 0;
    est_t_first_fix_ = -1.0; est_t_max_ = std::nan("1");
    st_meas_sq_ = 0.0; st_meas_max_ = 0.0; st_meas_n_ = 0;
    st_meas_last_deg_ = std::nan("1");
    st_meas_band_sq_ = 0.0; st_meas_band_max_ = 0.0; st_meas_band_n_ = 0;
    for (int k = 0; k < 2; ++k) {
        ctrl_accel_sq_[k] = 0.0; ctrl_accel_max_sq_[k] = 0.0;
        ctrl_jerk_sq_[k] = 0.0;
        ctrl_rate_max_[k] = 0.0; ctrl_t_[k] = 0.0;
        ctrl_n_[k] = 0; thr_fire_steps_[k] = 0; thr_switch_[k] = 0;
    }
    prev_tau_cmd_.setZero(); prev_n_thr_ = 0;
    ctrl_blind_steps_ = 0; prev_w_start_.setZero();
    st_bad_time_ = 0.0; st_max_outage_time_ = 0.0;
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
    const Vec3 lab_inertia = lab10_nominal_inertia();
    lab_detumble_init(lab_detumble_, {Vec3::Constant(lab_inertia.maxCoeff() / 60.0)});
    lab_pointing_init(lab_pointing_, lab10_pointing_params());
    ground_outer_i_.setZero();
    ground_pass_boundary_s_ = orbital_period();
    ground_pass_in_requirement_.fill(0);
    for (auto& samples : ground_pass_samples_) samples.clear();
    lab_ref_t_ = -1.0;
    lab_ref_rate_valid_ = false;
    lab_ref_q_ = Vec4(0, 0, 0, 1);
    lab_ref_rate_i_.setZero();
    lab_ref_mode_ = CtrlMode::Detumble;
    mission_init(ms_, spec_.mission);
    ms_.q_slew = spec_.q_slew;

    if (spec_.star_tracker_model >= 2) {
        // Pseudo-realistic catalogue sensor: the lab defaults for the
        // catalogue/geometry, the spec for everything the ABI also exposes.
        CatalogueStarTrackerParams csp = spec_.catalogue_star;
        csp.performance = (spec_.star_tracker_model == 3);
        // model 4 is the catalogue sensor with the exposure-streak layer; the
        // flag also turns it on for model 2/3 without changing the model number.
        csp.streak = spec_.catalogue_star.streak ||
                     (spec_.star_tracker_model == 4);
        csp.perf_seed = spec_.seed;
        // Only fall back to the legacy tracker's sigma when the catalogue's own
        // floor is unset: the catalogue carries a datasheet band table
        // (1.7/5/18" 3-sigma) and overwriting its floor with the legacy 1e-4 rad
        // (20.6") hid it.
        if (!(csp.sigma_static > 0.0)) csp.sigma_static = spec_.star.sigma;
        csp.w_max           = (spec_.star.rate_cap > 0.0) ? spec_.star.rate_cap : csp.w_max;
        csp.dropout_prob    = spec_.star.dropout_prob;
        csp.acq_rate        = spec_.st_acq_rate;
        csp.acq_rate_sigma  = spec_.st_acq_rate_sigma;
        csp.failure_rate    = spec_.st_failure_rate;
        csp.reacq_time      = spec_.st_reacq_time;
        csp.reacq_time_sigma = spec_.st_reacq_time_sigma;
        csp.seed            = spec_.seed;
        catalogue_startracker_init(catalogue_star_, csp);
        if (spec_.st_secondary) {
            CatalogueStarTrackerParams c2 = csp;
            c2.mount_cant_deg = spec_.st2_mount_cant_deg;
            c2.mount_azim_deg = spec_.st2_mount_azim_deg;
            c2.seed = spec_.seed + 7919u;      // independent noise stream
            c2.perf_seed = spec_.seed;
            c2.perf_bias = csp.perf_bias2;
            c2.perf_sigma = csp.perf_sigma2;
            c2.perf_white = csp.perf_white2;
            catalogue_startracker_init(catalogue_star2_, c2);
        }
    } else if (spec_.star_tracker_model == 1) {
        TermaStarTrackerParams tsp;
        tsp.sigma_static = spec_.star.sigma;
        tsp.rate_reduced = (spec_.star.rate_cap > 0.0) ? spec_.star.rate_cap : 0.0523599;
        tsp.dropout_prob = spec_.star.dropout_prob;
        tsp.seed = spec_.seed;
        tsp.acquisition_rate = spec_.st_acq_rate;
        tsp.acquisition_rate_sigma = spec_.st_acq_rate_sigma;
        tsp.failure_rate = spec_.st_failure_rate;
        tsp.reacquisition_time = spec_.st_reacq_time;
        tsp.reacquisition_time_sigma = spec_.st_reacq_time_sigma;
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
    point_dir_i_ = Vec3(1, 0, 0);
    point_vis_ = true;
    point_vis_n_ = 0;
    point_ang_sum_ = 0.0;
    point_ang_sq_ = 0.0;
    point_ang_max_ = 0.0;
    point_cone_n_ = 0;
    point_cone_sq_ = 0.0;
    point_cone_max_ = 0.0;
    track_gate_open_ = false;
    track_gate_timer_ = 0.0;
    track_gate_count_ = 0;
    track_gate_ang_sum_ = 0.0;
    track_gate_ang_max_ = 0.0;
    rw_momentum_.setZero();
    cascade_prev_theta_ = 0.0;
    cascade_prev_theta_valid_ = false;
    cascade_theta_integral_ = 0.0;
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
    // The track-target direction is refined in step(); before the first step
    // the telemetry reports the Sun direction, which is exact in point_mode 0.
    point_dir_i_ = so.sun_n;
    point_vis_ = true;
    last_tau_.setZero();
    command_model_dynamic_ = false;
    disturbance_observer_prev_t_ = -1.;
    disturbance_observer_torque_.setZero();
    diagnostic_net_torque_.setZero();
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

    // Boresight (+X) against the commanded track target.
    const Vec3 tb = quat_to_dcm(dyn_.q) * point_dir_i_;
    double ct = tb[0];
    if (ct > 1.0) ct = 1.0;
    if (ct < -1.0) ct = -1.0;
    tel_.point_ang_deg = deg(std::acos(ct));
    tel_.point_target_vis = point_vis_;

    Vec4 qe = quat_mul(mo_.q_desired, quat_conj(dyn_.q));
    if (qe[3] < 0.0) qe = -qe;
    const double vn = std::sqrt(qe[0] * qe[0] + qe[1] * qe[1] + qe[2] * qe[2]);
    tel_.att_err_deg = deg(2.0 * std::atan2(vn, std::fabs(qe[3])));

    tel_.tau_cmd_b = last_tau_;
    tel_.tau_mag = last_tau_.norm();
    const bool use_qraukf = spec_.qraukf.enabled;
    const Vec4 est_q = est_pub_init_ ? est_pub_q_ : (use_qraukf ? qraukf_.q : ukf_.q);
    const bool est_init = est_pub_init_ || (use_qraukf ? qraukf_.initialized : ukf_.initialized);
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

void SingleRun::advance_command_model_(const Vec3& command, double dt) {
    if (!command_model_dynamic_ || !spec_.est_command_midpoint) return;
    for (int axis = 0; axis < 3; ++axis) {
        const double magnitude = std::max(0.0, std::abs(command[axis]) -
                                                command_model_deadband_[axis]);
        const double target = spec_.est_command_torque_gain[axis] *
                              std::copysign(magnitude, command[axis]);
        const double lag = command_model_lag_[axis];
        if (lag > 0.0 && dt > 0.0) {
            const double fraction = -std::expm1(-dt / lag);
            command_model_mean_[axis] = target + (command_model_end_[axis] - target) *
                                                         (lag / dt) * fraction;
            command_model_end_[axis] += fraction * (target - command_model_end_[axis]);
        } else {
            command_model_mean_[axis] = target;
            command_model_end_[axis] = target;
        }
    }
}

void SingleRun::update_disturbance_observer_(const Vec3& gyro, const Vec3& command, double dt) {
    if (t_ < spec_.est_disturbance_observer_epoch_s) return;
    if (disturbance_observer_prev_t_ >= 0. &&
        std::abs(t_ - disturbance_observer_prev_t_ - dt) < 1.e-6) {
        const double alpha = -std::expm1(-dt / spec_.est_disturbance_observer_tau_s);
        // Gyro at t observes the interval driven by the previous command.
        // Ignore large commands where allocation saturation can dominate.
        if (disturbance_observer_prev_command_.norm() <= 5.e-4) {
            const Vec3 J = qraukf_.params.inertia;
            const Vec3 rate = 0.5 * (gyro + disturbance_observer_prev_gyro_) - qraukf_.bias;
            const Vec3 estimate = J.cwiseProduct((gyro - disturbance_observer_prev_gyro_) / dt) +
                                  rate.cross(J.cwiseProduct(rate)) -
                                  disturbance_observer_prev_command_;
            disturbance_observer_torque_ += alpha * (estimate - disturbance_observer_torque_);
            constexpr double limit = 3.e-6;
            disturbance_observer_torque_ =
                disturbance_observer_torque_.cwiseMax(-limit).cwiseMin(limit);
        } else {
            disturbance_observer_torque_ *= (1.0 - alpha);
        }
    }
    disturbance_observer_prev_t_ = t_;
    disturbance_observer_prev_gyro_ = gyro;
    disturbance_observer_prev_command_ = modeled_command_torque(command);
}

void SingleRun::step_filter_bank_(const Vec3& omega_meas, const Vec3& tau, double dt,
                                  bool use_qraukf, const Vec4& prim_qv,
                                  const Vec3& prim_b, bool prim_i) {
    (void)prim_qv; (void)prim_b; (void)prim_i;

    sad::BankInput in;
    in.q_meas               = sto_.q_meas;
    in.q_valid              = sto_.valid && sto_.fresh;
    in.omega_meas           = omega_meas;
    in.tau                  = estimator_command_torque(tau);
    in.dt                   = dt;
    // The bank members are defined by their own q_obs: no per-sample sigma,
    // so the kernel and the Simulink block (which has no sigma port) feed the
    // members exactly the same numbers.  The *primary* keeps its own path.
    in.st_rate              = 0.0;
    // The bank's members normally use their own tuned q_obs.  The fused-pair
    // configuration is the exception: with per-head bias states R has to be
    // the sensor's own sigma for BOTH heads, otherwise R = 0 lets the bias
    // state absorb the frame noise (sad_filter_bank.cpp explains why).
    in.meas_sigma           = (spec_.qraukf.n_st_heads >= 2) ? sto_.sigma : 0.0;
    in.sun_dir_b            = sti_.sun_dir_b;
    in.r_orbit_i            = dyn_.r;
    in.disturbance_enabled  = spec_.qraukf.disturbance_feedforward;
    in.rigid_body_midpoint  = spec_.est_rigid_body_midpoint;
    in.torque_midpoint      = manoeuvre_interval_() ||
                              (spec_.est_command_midpoint && !spec_.lqg_ordering);
    in.q_meas2              = catalogue_out2_.q_meas;
    in.q_valid2             = (spec_.st_secondary == 2) && catalogue_out2_.valid &&
                              catalogue_out2_.fresh;
    in.meas_sigma2          = catalogue_out2_.sigma;

    sad::FilterBankPrimary prim;
    prim.kind    = use_qraukf ? 2 : 1;
    prim.qra     = use_qraukf ? &qraukf_ : nullptr;
    prim.qra_out = use_qraukf ? &qraukfo_ : nullptr;
    prim.att     = use_qraukf ? nullptr : &ukf_;
    prim.att_out = use_qraukf ? nullptr : &ukfo_;

    sad::filter_bank_run(in, bank_, prim, &est_pub_q_, &est_pub_bias_,
                         &est_pub_omega_, &est_pub_init_);
    est_pub_member_ = bank_.published;

    // per-member error, against the truth this measurement was taken from
    for (int k = 0; k <= bank_.n_extra; ++k) {
        if (!sad::filter_bank_member_initialized(bank_, k, prim_i)) continue;
        sad::filter_bank_track_error(bank_, k,
            sad::filter_bank_member_q(bank_, k, prim_qv), dyn_.q);
    }
}

void SingleRun::accumulate_est_diagnostics(bool bias_is_gyro) {
    const bool use_qraukf = spec_.qraukf.enabled;
    // The error metrics describe the estimate the mission would fly, i.e. the
    // member the bank published (with one member this is the primary, exactly
    // as before).  NIS/NEES stay the primary filter's: they are properties of
    // a specific filter's recursion, not of the bank.
    const Vec4   q_hat    = est_pub_init_ ? est_pub_q_    : (use_qraukf ? qraukfo_.q_hat    : ukfo_.q_hat);
    const Vec3   bias_hat = est_pub_init_ ? est_pub_bias_ : (use_qraukf ? qraukfo_.bias_hat : ukfo_.bias_hat);
    const bool   initialized = est_pub_init_ || (use_qraukf ? qraukf_.initialized
                                                           : ukf_.initialized);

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
            slow_true = (spec_.imu_model == 1) ? safran_imu_true_bias(safran_imu_)
                                                : imu_.bias;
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
    // ---- R-adaptation diagnostic (record_filter_diag) --------------------
    // The filter keeps the innovation z, the R it used and S = P_zz + R from
    // the last sample that reached the update; last_nis_valid is false when
    // none did.  Recorded per estimator step, NaN when there is no sample.
    if (record_filter_diag_) {
        hist_filt_t_.push_back(t_);
        if (use_qraukf && qraukf_.last_nis_valid) {
            for (int i = 0; i < 3; ++i) hist_filt_innov_.push_back(qraukf_.last_innov[i]);
            for (int i = 0; i < 3; ++i) hist_filt_innov2_.push_back(qraukf_.last_innov2[i]);
            for (int i = 0; i < 3; ++i) hist_filt_r_.push_back(qraukf_.last_r_diag[i]);
            for (int r = 0; r < 3; ++r)
                for (int c = 0; c < 3; ++c)
                    hist_filt_S_.push_back(qraukf_.last_S(r, c));
            for (int r = 0; r < 6; ++r)
                for (int c = 0; c < 6; ++c)
                    hist_filt_S_full_.push_back(qraukf_.last_S_full(r, c));
            hist_filt_nz_.push_back(qraukf_.last_nz);
            hist_filt_heads_.push_back(qraukf_.last_heads);
            for (int j = 0; j < 2; ++j)
                for (int i = 0; i < 3; ++i)
                    hist_filt_st_bias_.push_back(
                        qraukf_.last_st_bias_prior[j][i]);
            for (int i = 0; i < 4; ++i)
                hist_filt_qpred_.push_back(qraukf_.last_q_pred[i]);
        } else {
            for (int i = 0; i < 3; ++i) hist_filt_innov_.push_back(std::nan("1"));
            for (int i = 0; i < 3; ++i) hist_filt_innov2_.push_back(std::nan("1"));
            for (int i = 0; i < 3; ++i) hist_filt_r_.push_back(std::nan("1"));
            for (int i = 0; i < 9; ++i) hist_filt_S_.push_back(std::nan("1"));
            for (int i = 0; i < 36; ++i) hist_filt_S_full_.push_back(std::nan("1"));
            hist_filt_nz_.push_back(0);
            hist_filt_heads_.push_back(0);
            for (int i = 0; i < 6; ++i) hist_filt_st_bias_.push_back(std::nan("1"));
            for (int i = 0; i < 4; ++i) hist_filt_qpred_.push_back(std::nan("1"));
        }
    }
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
    if (use_qraukf && qraukf_.last_modes_valid &&
        ms_.phase == MissionPhase::Track) {
        est_nis_diff_sum_ += qraukf_.last_nis_diff;
        est_nis_common_sum_ += qraukf_.last_nis_common;
        est_nis_modes_n_++;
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
    // The published estimate is the posterior at this frame epoch propagated
    // to the NEXT control epoch: the controller reads it one step later.  It
    // is therefore scored against the truth of that epoch, i.e. the previous
    // call's estimate against this call's truth.  Scoring the fresh estimate
    // against the older truth would charge one propagation step (w*dt, ~45"
    // in track) to the filter -- a KPI artefact, not an estimation error.
    // After a gap (estimator off, phase change) the fresh estimate is used,
    // which affects a single sample.
    const bool use_prev = est_prev_valid_ && (t_ - est_prev_t_) < 1.0;
    const Vec4 q_score = use_prev ? est_prev_q_ : q_hat;
    const double e =
        quat_to_rotvec(quat_mul(dyn_.q, quat_conj(q_score))).norm() *
        180.0 / kPi;
    est_prev_q_ = q_hat;
    est_prev_valid_ = initialized;
    est_prev_t_ = t_;
    est_err_last_deg_ = std::nan("1");
    if (initialized) {
        est_err_last_deg_ = e;
        est_att_sq_ += e * e;
        if (e > est_att_max_) { est_att_max_ = e; est_t_max_ = t_; }
        est_n_++;
        if (est_t_first_fix_ < 0.0) est_t_first_fix_ = t_;
        // sensor side: the frame the filter is about to fuse, against the
        // truth at this instant (valid frames only)
        if (sto_.valid) {
            const Vec4& q_ref = dyn_.q;
            const double em =
                quat_to_rotvec(quat_mul(q_ref, quat_conj(sto_.q_meas))).norm() *
                180.0 / kPi;
            {
                const Vec3 rv = quat_to_rotvec(quat_mul(dyn_.q, quat_conj(sto_.q_meas)));
                last_st_err_vec_ = rv * (180.0 / kPi);       // deg, body frame
            }
            st_meas_sq_ += em * em;
            if (em > st_meas_max_) st_meas_max_ = em;
            st_meas_last_deg_ = em;
            st_meas_n_++;
            // Frame-epoch common/differential split: both raw heads against the
            // truth at the same instant.  The common part is unobservable from
            // the head-to-head difference; the differential part is what the
            // per-head bias states can remove.
            if (spec_.star_tracker_model >= 2 && spec_.st_secondary == 2 &&
                catalogue_out_.valid && catalogue_out2_.valid &&
                catalogue_out_.fresh && catalogue_out2_.fresh) {
                Vec4 q1 = quat_normalize(catalogue_out_.q_meas);
                Vec4 q2 = quat_normalize(catalogue_out2_.q_meas);
                if (q1.dot(q2) < 0.0) q2 = -q2;
                const Vec4 qa = quat_normalize(q1 + q2);
                st_avg_err_last_deg_ =
                    quat_to_rotvec(quat_mul(dyn_.q, quat_conj(qa))).norm() *
                    180.0 / kPi;
                st_diff_err_last_deg_ =
                    quat_to_rotvec(quat_mul(quat_conj(q1), q2)).norm() *
                    180.0 / kPi;
                st_err1_last_deg_ =
                    quat_to_rotvec(quat_mul(dyn_.q, quat_conj(q1))).norm() *
                    180.0 / kPi;
                st_err2_last_deg_ =
                    quat_to_rotvec(quat_mul(dyn_.q, quat_conj(q2))).norm() *
                    180.0 / kPi;
                last_q1_ = q1;
                last_q2_ = q2;
                last_q_frame_ = dyn_.q;
                last_qhat_frame_ = est_pub_init_ ? est_pub_q_ : qraukfo_.q_hat;
                last_q12_valid_ = true;
            }
            const double w_lim = (spec_.star_tracker_model >= 2)
                ? spec_.catalogue_star.w_max : 1e30;
            if (dyn_.w.norm() <= w_lim) {
                st_meas_band_sq_ += em * em;
                if (em > st_meas_band_max_) st_meas_band_max_ = em;
                st_meas_band_n_++;
            }
        }
        st_valid_last_ = meas_valid_();
        if (meas_valid_()) { est_att_sq_obs_ += e * e; est_n_obs_++; }
        else               { est_att_sq_coast_ += e * e; est_n_coast_++; }
        {
            // w_lo is a *deg/s* threshold; dyn_.w is rad/s (the missing
            // conversion made this admit everything up to 9 deg/s).
            const double thr = (spec_.bank.n_total > 1 && spec_.bank.w_lo > 0.0)
                ? spec_.bank.w_lo * 0.017453292519943295
                : 0.008726646259971648;                     // 0.5 deg/s
            if (dyn_.w.norm() < thr) { est_att_sq_quiet_ += e * e; est_n_quiet_++; }
        }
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
                (spec_.imu_model == 1) ? safran_imu_true_bias(safran_imu_) : imu_.bias;
            const Vec3 be = bias_true - bias_hat;
            est_bias_sq_ += be.squaredNorm();
            est_bias_n_++;
        }
        // ---- 9-state QRAUKF: tracker-bias estimate against the drawn bias ---
        // The estimate is the filter's own state, so this is the only place
        // the mission can check it without a separate observer.  Track phase
        // only: during detumble/slew the tracker is blind and the filter is
        // off (est_track_only) or model-limited, so including those samples
        // would measure the transient, not the bias estimator.
        if (use_qraukf && ms_.phase == MissionPhase::Track) {
            const Vec3 e1 = qraukf_.st_bias[0] - catalogue_star_.bias_body;
            est_st_bias_sq_ += e1.squaredNorm();
            est_st_bias_n_++;
            if (spec_.star_tracker_model >= 2 && spec_.st_secondary == 2) {
                // With per-head states the second head has its own block; with
                // the 9-state filter the single block is compared with both
                // drawn biases, which is what the old KPI measured.
                const Vec3 b2 = (spec_.qraukf.n_st_heads >= 2)
                                    ? qraukf_.st_bias[1] : qraukf_.st_bias[0];
                const Vec3 e2 = b2 - catalogue_star2_.bias_body;
                est_st_bias2_sq_ += e2.squaredNorm();
                est_st_bias2_n_++;
                // The observable quantity with two heads: the bias difference.
                // Their common mode is a gauge (ST_BIAS_STATE_FIX_PLAN 3).
                if (spec_.qraukf.n_st_heads >= 2) {
                    const Vec3 d_hat = qraukf_.st_bias[1] - qraukf_.st_bias[0];
                    const Vec3 d_true = catalogue_star2_.bias_body -
                                        catalogue_star_.bias_body;
                    est_st_bias_diff_sq_ += (d_hat - d_true).squaredNorm();
                    est_st_bias_diff_n_++;
                }
            }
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

// Testing-only second head (ScenarioSpec::st_secondary).
//   1 = selection: the valid frame with the smaller sigma replaces the primary;
//   2 = fusion   : the second frame is handed to the filter as an extra
//                  sequential update (the primary is left untouched), so both
//                  measurements lower the covariance.
void SingleRun::select_measurement_(double dt) {
    if (!spec_.st_secondary) return;
    catalogue_in2_ = catalogue_in_;            // same truth, own mounting/noise
    catalogue_startracker_step(catalogue_in2_, catalogue_star2_, catalogue_out2_, dt);
    if (spec_.st_secondary == 2) return;       // fusion: the caller reads sto2_
    const bool v2 = catalogue_out2_.valid;
    if (v2 && (!sto_.valid || catalogue_out2_.sigma < sto_.sigma)) {
        sto_.valid = true;
        sto_.q_meas = catalogue_out2_.q_meas;
        sto_.sigma = catalogue_out2_.sigma;
        sto_.n_st = catalogue_out2_.n_st;
    }
}

static inline Vec4 quat_from_rotvec_diag(const Vec3& r) {
    const double a2 = r.squaredNorm();
    if (a2 < 2.5e-3) {
        const double s = 0.5 - a2 / 48.0 + a2 * a2 / 3840.0;
        const double c = 1.0 - a2 / 8.0 + a2 * a2 / 384.0;
        return Vec4(r[0] * s, r[1] * s, r[2] * s, c);
    }
    const double a = std::sqrt(a2);
    const double s = std::sin(0.5 * a) / a;
    return Vec4(r[0] * s, r[1] * s, r[2] * s, std::cos(0.5 * a));
}

double SingleRun::maneuver_duration_() const {
    // one leading hold, six (slew + hold) pairs; the last hold is the tail
    return 6.0 * (spec_.maneuver_slew_s + spec_.maneuver_hold_s) +
           spec_.maneuver_hold_s;
}

Vec4 SingleRun::maneuver_rotation_(double tau) const {
    // Execute the signed axes, then undo the turns in reverse order.
    // Right-multiplication keeps each turn in the current body frame.
    const double hold = spec_.maneuver_hold_s;
    const double slew = spec_.maneuver_slew_s;
    const double ang = spec_.maneuver_angle_deg * M_PI / 180.0;
    Vec4 q(0, 0, 0, 1);
    for (int k = 0; k < 6; ++k) {
        const double t_start = hold + static_cast<double>(k) * (slew + hold);
        if (tau <= t_start) break;
        double u = (tau - t_start) / slew;
        if (u > 1.0) u = 1.0;
        // smoothstep position: rate = 6 u (1-u) angle / slew, peak 1.5 angle/slew
        const double frac = u * u * (3.0 - 2.0 * u);
        Vec3 r = Vec3::Zero();
        const int axis = k < 3 ? spec_.maneuver_axes[k] : -spec_.maneuver_axes[5-k];
        r[std::abs(axis) - 1] = (axis > 0 ? 1.0 : -1.0) * ang * frac;
        q = quat_mul(q, quat_from_rotvec_diag(r));
    }
    return q;
}

void SingleRun::collect_tracker_fit_sample_() {
    if (!tracker_fit_calibrated_ || !last_q12_valid_) return;
    const Vec4 q1 = quat_mul(last_q1_, quat_from_rotvec_diag(tracker_mount_corrections_[0]));
    Vec4 q2 = quat_mul(last_q2_, quat_from_rotvec_diag(tracker_mount_corrections_[1]));
    if (q1.dot(q2) < 0.) q2 = -q2;
    const Vec4 aligned = quat_mul(quat_normalize(q1 + q2), quat_conj(ctrl_attitude_gyro_));
    tracker_fit_history_.push_back({t_, aligned});
}

Vec4 SingleRun::tracker_fit_mean_(const Vec4& fallback) {
    while (!tracker_fit_history_.empty() &&
           t_ - tracker_fit_history_.front().time > spec_.ctrl_attitude_window_s + 1.e-9)
        tracker_fit_history_.pop_front();
    if (tracker_fit_history_.size() < 3) return fallback;
    // Small-angle random-walk least squares in the gyro-aligned frame.
    // Scalar recursion gives the endpoint fit without treating the shared
    // integrated gyro noise as independent between tracker observations.
    const double sigma = spec_.tracker_fit_pair_sigma_arcsec;
    const double pair_variance = sigma*sigma;
    constexpr double gyro_variance = 1.2 * 1.2;   // arcsec squared per second
    constexpr double arcsec = kPi / (180. * 3600.);
    const Vec4 reference = tracker_fit_history_.front().gyro_aligned;
    Vec3 attitude = Vec3::Zero(), drift = Vec3::Zero();
    double previous_t = tracker_fit_history_.front().time;
    double p00 = pair_variance, p01 = 0.;
    const double drift_sigma = spec_.tracker_fit_drift_sigma_arcsec_s;
    double p11 = drift_sigma*drift_sigma;
    for (auto it = std::next(tracker_fit_history_.begin()); it != tracker_fit_history_.end(); ++it) {
        const double dt = it->time - previous_t;
        attitude += dt*drift;
        p00 += 2.*dt*p01 + dt*dt*p11 + gyro_variance*dt;
        p01 += dt*p11;
        Vec4 delta = quat_mul(quat_conj(reference), it->gyro_aligned);
        if (delta[3] < 0.) delta = -delta;
        const Vec3 innovation = quat_to_rotvec(delta)/arcsec - attitude;
        const double innovation_variance = p00 + pair_variance;
        const double k0 = p00/innovation_variance, k1 = p01/innovation_variance;
        attitude += k0*innovation;
        drift += k1*innovation;
        p11 -= k1*p01;
        p01 *= 1.-k0;
        p00 *= 1.-k0;
        previous_t = it->time;
    }
    attitude += (t_-previous_t)*drift;
    return quat_normalize(quat_mul(reference, quat_from_rotvec_diag(arcsec*attitude)));
}

Vec4 SingleRun::smooth_controller_attitude_(const Vec4& q, const Vec3& mount_bias) {
    if (ctrl_attitude_member_ != est_pub_member_ ||
        (ctrl_attitude_bias_.array() != mount_bias.array()).any()) {
        ctrl_attitude_history_.clear();
        ctrl_attitude_member_ = est_pub_member_;
        ctrl_attitude_bias_ = mount_bias;
        ctrl_attitude_mean_t_ = -1.;
    }
    while (!ctrl_attitude_history_.empty() &&
           t_ - ctrl_attitude_history_.front().time > spec_.ctrl_attitude_window_s + 1.e-9)
        ctrl_attitude_history_.pop_front();

    // q_i(t) = q_i * inverse(G_i) * G(t). Remove the accumulated
    // gyro rotation once per sample; apply the common G(t) after averaging.
    const Vec4 reference = quat_mul(q, quat_conj(ctrl_attitude_gyro_));
    ctrl_attitude_history_.push_back({t_, reference});
    double age_sum = 0., age_sq_sum = 0.;
    const bool linear = spec_.ctrl_attitude_window_linear && ctrl_attitude_history_.size() >= 4;
    if (linear) {
        for (const auto& entry : ctrl_attitude_history_) {
            const double age = t_ - entry.time;
            age_sum += age;
            age_sq_sum += age*age;
        }
    }
    Vec4 sum = Vec4::Zero();
    for (const auto& entry : ctrl_attitude_history_) {
        // Least-squares intercept weights, up to common normalization.
        // Quaternions are already clustered in the gyro-transport frame.
        const double age = t_ - entry.time;
        const double weight = linear ? age_sq_sum - age*age_sum :
            (spec_.ctrl_attitude_weight_tau_s > 0. ?
                 std::exp(-age/spec_.ctrl_attitude_weight_tau_s) : 1.);
        const double sign = reference.dot(entry.gyro_aligned) < 0. ? -1. : 1.;
        sum += (weight*sign)*entry.gyro_aligned;
    }
    const Vec4 mean = spec_.ctrl_attitude_tracker_fit
        ? tracker_fit_mean_(quat_normalize(sum)) : quat_normalize(sum);
    ctrl_attitude_rate_delta_.setZero();
    if (spec_.ctrl_attitude_window_rate && ctrl_attitude_mean_t_ >= 0. &&
        t_ > ctrl_attitude_mean_t_) {
        // q(t) = C(t) G(t). The body rate is the gyro rate plus the
        // change of the slowly varying correction C, expressed through G.
        Vec4 delta = quat_mul(quat_conj(ctrl_attitude_mean_), mean);
        if (delta[3] < 0.) delta = -delta;
        const Vec3 v = delta.head<3>();
        const double n = v.norm();
        const double scale = n > 1.e-12 ? 2.*std::atan2(n,delta[3])/n : 2.;
        ctrl_attitude_rate_delta_ = quat_to_dcm(ctrl_attitude_gyro_) *
                                    (scale/(t_-ctrl_attitude_mean_t_)*v);
    }
    ctrl_attitude_mean_ = mean;
    ctrl_attitude_mean_t_ = t_;
    return quat_normalize(quat_mul(mean, ctrl_attitude_gyro_));
}

void SingleRun::step() {
    if (done()) return;

    // ---- diagnostic: cold re-initialisation of the estimator --------------
    // A filter reset to `initialized = false` re-acquires from the next valid
    // frame, which is exactly a cold spacecraft at this point in the mission.
    if (spec_.est_reset_t_s > 0.0 && !est_reset_done_ &&
        t_ >= spec_.est_reset_t_s) {
        est_reset_done_ = true;
        if (spec_.qraukf.enabled) {
            qraukf_reset(qraukf_);
            qraukf_.params = spec_.qraukf;      // keep the configured tuning
        }
    }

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
    int n_sub = settle_phase ? std::max(1, spec_.settle_substeps) : 1;
    int ctrl_decim = settle_phase ? std::max(1, spec_.settle_ctrl_decim) : 1;
    const int n_ctrl = std::max(1, n_sub / ctrl_decim);
    double dt_plant = dt_ctrl / static_cast<double>(n_sub);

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
    Vec3 actuator_tau = Vec3::Zero(), net_tau = Vec3::Zero();
    last_q12_valid_ = false;  // publish only paired measurements acquired in this step
    Vec4 q_start = dyn_.q;   // save for prev_q_ update at end of step
    const Vec3 w_start = dyn_.w;   // rate at the start of the control interval
    for (int c = 0; c < n_ctrl; ++c) {
    const double dt = dt_ctrl / static_cast<double>(n_ctrl);

    // ---- sun --------------------------------------------------------------
    sun_.params.roll_ref = quat_to_dcm(dyn_.q).transpose() * Vec3(0.0, 1.0, 0.0);
    si_.t = t_;
    sun_step(si_, sun_, so_, dt);
    // Active track target: the Sun by default, the Earth ground point (or
    // nadir) in point_mode == 1.  point_dir_i_ is what the pointing-error KPI
    // is measured against.
    point_dir_i_ = so_.sun_n;
    point_vis_ = true;
    // Earth-pointing override (point_mode == 1).
    if (spec_.point_mode == 1) {
        SAD_TIME(TGuidance);
        const Vec3 nadir = (-dyn_.r).normalized();
        Vec3 target = nadir;
        if (spec_.earth_target_lon_deg != 0.0 || spec_.earth_target_lat_deg != 0.0) {
            const double omega_e = 7.2921159e-5;
            const double theta = omega_e * t_;
            const double lon = spec_.earth_target_lon_deg * M_PI / 180.0;
            const double lat = spec_.earth_target_lat_deg * M_PI / 180.0;
            // WGS84 geodetic surface point.  The old form placed the target on a
            // sphere with the latitude read as *geocentric*, which sits 21 km /
            // 645" away from the place the coordinate names (see the report's
            // addendum): the payload was aiming at a stand-in, not the target.
            const double wgs_a = 6378137.0;
            const double wgs_f = 1.0 / 298.257223563;
            const double wgs_e2 = wgs_f * (2.0 - wgs_f);
            const double n_rad = wgs_a / std::sqrt(1.0 - wgs_e2 * std::sin(lat) * std::sin(lat));
            Vec3 p_ecef(n_rad * cos(lat) * cos(lon),
                        n_rad * cos(lat) * sin(lon),
                        n_rad * (1.0 - wgs_e2) * sin(lat));
            Mat3 Rz; Rz << cos(theta), -sin(theta), 0, sin(theta), cos(theta), 0, 0,0,1;
            Vec3 p_eci = Rz * p_ecef;
            const Vec3 los = p_eci - dyn_.r;
            const double d = los.norm();
            const Vec3 los_n = los / d;
            // Occlusion test: closest approach of the spacecraft -> target
            // segment to the Earth centre.  Inside the Earth radius means the
            // line of sight is blocked.  (A pure "off-nadir < horizon angle"
            // test also accepts the target on the far side, where the LOS
            // passes straight through the planet.)
            const auto visible_from = [&](const Vec3& r_sc) -> bool {
                const Vec3 l = p_eci - r_sc;
                const double dl = l.norm();
                const Vec3 nl = l / dl;
                double sl = -r_sc.dot(nl) / dl;
                if (sl < 0.0) sl = 0.0;
                if (sl > 1.0) sl = 1.0;
                // Occultation test against the target's OWN radius.  Comparing
                // with the equatorial radius rejects every frame once the target
                // sits on WGS84 (its local radius is 6367-6371 km, i.e. *below*
                // the equatorial 6378), which is exactly what happened when the
                // target moved off the sphere.
                return (r_sc + sl * l).norm() >= p_ecef.norm() * (1.0 - 1e-9);
            };
            point_vis_ = visible_from(dyn_.r);
            if (point_vis_) {
                point_last_los_ = los_n;
                point_last_los_valid_ = true;
            }
            // Predictive hand-over: if the target will be visible at the end of
            // the lead window, command it now so the slew is finished when it
            // rises.  Straight-line propagation over the lead is ample (the
            // orbital rate is 1.2 mrad/s and the lead is tens of seconds).
            // Second half of the track = pass 2; -1 keeps point_lead_s.
            const double point_lead =
                (spec_.point_lead2_s >= 0.0 && track_start_ >= 0.0 &&
                 t_ >= track_start_ + 0.5 * track_dur_)
                    ? spec_.point_lead2_s
                    : spec_.point_lead_s;
            const bool lead_vis = (!point_vis_ && point_lead > 0.0)
                ? visible_from(dyn_.r + dyn_.v * point_lead)
                : false;
            if (point_vis_ || lead_vis || !spec_.point_hold_nadir) {
                target = los_n;
            } else if (spec_.point_hold_los && point_last_los_valid_) {
                // Hold the last valid ground LOS through the occultation.
                target = point_last_los_;
            } else {
                target = nadir;
            }
        }
        if (spec_.earth_pointing_zenith) target = -target;
        // Guidance blend: move the *commanded* direction towards the raw target
        // at a bounded rate, so a visibility toggle (ground point <-> nadir)
        // becomes a 2-3 s sweep instead of an instant step.  Everything
        // downstream -- the reference attitude, the pointing KPI, the control
        // feedforward -- then sees a continuous trajectory.
        point_raw_i_ = target;
        if (spec_.point_blend_rate > 0.0) {
            if (!point_blend_init_) {
                point_blend_dir_ = target;
                point_blend_init_ = true;
            } else {
                const double c = std::min(std::max(point_blend_dir_.dot(target), -1.0), 1.0);
                const double ang = std::acos(c);
                double rate = spec_.point_blend_rate;
                if (spec_.point_blend_settle_s > 0.0) {
                    // Large steps: finish the hand-over within the settle time
                    // instead of at the nominal blend rate.
                    rate = std::max(rate, ang / spec_.point_blend_settle_s);
                }
                const double step = rate * std::max(dt, 1e-9);
                if (ang > step && ang > 1e-12) {
                    Vec3 axis = target - point_blend_dir_ * c;
                    if (axis.norm() > 1e-12) {
                        axis.normalize();
                        point_blend_dir_ = (point_blend_dir_ * std::cos(step) +
                                            axis * std::sin(step)).normalized();
                    } else {
                        point_blend_dir_ = target;
                    }
                } else {
                    point_blend_dir_ = target;
                }
            }
            target = point_blend_dir_;
        }
        point_dir_i_ = target;
        // Roll reference: the inertial velocity (body +Y along-track).  The
        // legacy Sun path pins the roll to the *current* body +Y, which makes
        // the target quaternion a function of the attitude; during a large
        // Earth-acquisition slew that feedback is unstable.  A fixed inertial
        // reference keeps the target a pure function of the state.
        Vec3 roll_ref = dyn_.v.normalized();
        // ---- roll bias to keep the star tracker off the Earth's limb -------
        // The payload constrains only the +X direction.  Rolling about it moves
        // the (canted) tracker boresight on a cone of half-angle `mount_cant`,
        // so the roll is chosen to hold the boresight outside the limb keep-out:
        // the smallest |bias| that clears it, unwound to zero when not needed,
        // rate limited.  See the pass-2 outage: 412 s inside a 30 deg keep-out
        // with the bias at zero.
        if (spec_.point_roll_avoid && spec_.star_tracker_model >= 2) {
            const CatalogueStarTrackerParams& tp = spec_.catalogue_star;
            const double rn = dyn_.r.norm();
            if (tp.earth_excl_deg > 0.0 && rn > tp.r_earth) {
                const Vec3 xh = target.normalized();
                Vec3 r0 = roll_ref - xh * roll_ref.dot(xh);
                if (r0.norm() > 1e-9) {
                    r0.normalize();
                    const Mat3 A_SB = catalogue_ASB_from_angles(tp.mount_cant_deg,
                                                                tp.mount_azim_deg);
                    const Vec3 b_body = A_SB.row(2).transpose();
                    const double limb = std::asin(std::min(1.0, tp.r_earth / rn));
                    const Vec3 rhat = dyn_.r / rn;
                    auto clearance = [&](double phi) {
                        const Vec3 rphi = r0 * std::cos(phi) +
                                          xh.cross(r0) * std::sin(phi);
                        Vec3 z = xh.cross(rphi); z.normalize();
                        Vec3 y = z.cross(xh); y.normalize();
                        const Vec3 b = xh * b_body[0] + y * b_body[1] + z * b_body[2];
                        const double c = std::min(std::max(-b.dot(rhat), -1.0), 1.0);
                        return std::acos(c) - limb;          // above the limb [rad]
                    };
                    const double goal = (tp.earth_excl_deg +
                                         spec_.point_roll_margin_deg) * M_PI / 180.0;
                    const double step = 1.0 * M_PI / 180.0;
                    const int    nmax = std::max(1, static_cast<int>(
                        spec_.point_roll_max_deg));
                    const double dm = spec_.point_roll_rate_deg_s * M_PI / 180.0 *
                                      std::max(dt, 1e-9);
                    const double bmax = spec_.point_roll_max_deg * M_PI / 180.0;
                    // Search only the reachable window and take the bias with
                    // the most clearance.  Picking the *smallest* bias that
                    // meets the goal instead made the law chatter between +phi
                    // and -phi across the pass, and the rate limit then could
                    // not keep up (259 s of outage against 154 s here).
                    const double lo = std::max(-bmax, point_roll_bias_ - dm);
                    const double hi = std::min(bmax, point_roll_bias_ + dm);
                    (void)dm;
                    double chosen = std::min(std::max(0.0, lo), hi);
                    // Hold the current bias whenever it is already good enough:
                    // re-optimising every step kept the body rolling through the
                    // whole pass (up to 2 deg/s), and a 1 s estimator lag on a
                    // rolling body is 0.3-0.5 deg -- larger than the fused pair's
                    // entire floor.
                    const bool need_move =
                        clearance(point_roll_bias_) < goal &&
                        clearance(0.0) < goal;
                    const bool dwell_ok =
                        spec_.point_roll_dwell_s <= 0.0 ||
                        t_ - point_roll_last_t_ >= spec_.point_roll_dwell_s;
                    const bool budget_ok =
                        spec_.point_roll_n <= 0 ||
                        point_roll_count_ < spec_.point_roll_n;
                    if (need_move) {
                        if (dwell_ok && budget_ok) {
                            double best_c = -1e9, best_phi = point_roll_target_;
                            for (int k = 0; k <= nmax; ++k) {
                                const double phi = lo + (hi - lo) *
                                    (nmax > 0 ? static_cast<double>(k) / nmax : 0.0);
                                const double c = clearance(phi);
                                if (c > best_c) { best_c = c; best_phi = phi; }
                            }
                            // Count an *engagement* only when the commanded
                            // target moves, not every rate-limited step towards
                            // it; the dwell is measured from that engagement.
                            if (std::fabs(best_phi - point_roll_target_) > 1e-6) {
                                point_roll_target_ = best_phi;
                                ++point_roll_count_;
                                point_roll_last_t_ = t_;
                            }
                        }
                        chosen = point_roll_target_;   // hold when dwelling/spent
                    } else {
                        point_roll_target_ = 0.0;      // release, not counted
                        chosen = 0.0;
                    }
                    // asymmetric slew limit: fast towards the target, gentle
                    // when unwinding towards zero
                    const double rate_deg_s =
                        (std::fabs(chosen) > std::fabs(point_roll_bias_) ||
                         spec_.point_roll_release_deg_s <= 0.0)
                            ? spec_.point_roll_rate_deg_s
                            : spec_.point_roll_release_deg_s;
                    const double dm2 = rate_deg_s * M_PI / 180.0 *
                                       std::max(dt, 1e-9);
                    const double delta = chosen - point_roll_bias_;
                    point_roll_bias_ += std::min(std::max(delta, -dm2), dm2);
                    roll_ref = r0 * std::cos(point_roll_bias_) +
                               xh.cross(r0) * std::sin(point_roll_bias_);
                }
            }
        }
        so_.q_sun_pointing = sun_pointing_quaternion(target, roll_ref);
        // Rate-limit the reference: a step in the commanded target becomes a
        // bounded slew instead of a one-interval snap.
        if (spec_.track_ref_rate_max > 0.0) {
            const Vec4 raw = quat_normalize(so_.q_sun_pointing);
            if (!q_ref_lim_init_) {
                q_ref_lim_ = raw;
                q_ref_lim_init_ = true;
            } else {
                Vec4 qs = quat_mul(quat_conj(q_ref_lim_), raw);
                if (qs[3] < 0.0) qs = -qs;          // shortest path
                const Vec3 v(qs[0], qs[1], qs[2]);
                const double vn = v.norm();
                const double ang = 2.0 * std::atan2(vn, qs[3]);
                const double step = spec_.track_ref_rate_max * std::max(dt, 1e-9);
                if (ang > step && vn > 1e-15) {
                    const Vec3 axis = v / vn;
                    const double ha = 0.5 * step;
                    const Vec4 dq(axis[0] * std::sin(ha), axis[1] * std::sin(ha),
                                  axis[2] * std::sin(ha), std::cos(ha));
                    q_ref_lim_ = quat_normalize(quat_mul(q_ref_lim_, dq));
                } else {
                    q_ref_lim_ = raw;
                }
            }
            so_.q_sun_pointing = q_ref_lim_;
        }
        // A ground-target mission acquires the track reference at the end of
        // the slew, not the legacy 90 deg-about-Z attitude.  Otherwise track
        // entry would start with a large, uncounted slew.
        // (Disabled: the 180 deg Earth-acquisition from the identity attitude
        // is singular for the slew controller; keep the legacy fixed slew and
        // acquire the target in Track instead.)
        // if (ms_.phase == MissionPhase::Slew) ms_.q_slew = so_.q_sun_pointing;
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
    const Vec4 q_guidance = mo_.q_desired;
    if (ext_.q_cmd_enable) mo_.q_desired = ext_.q_cmd;   // override only the reference
    // ---- truth-free calibration maneuver --------------------------------
    // The command is the nadir/track reference captured once at t0, rotated
    // by the closed three-axis block.  The estimator is untouched: it still
    // sees only the star tracker and the IMU.  Capture at the first step of
    // the block only (a t0 that does not fall on a track step is ignored
    // rather than started mid-sequence).
    if (!spec_.maneuver_starts_s.empty() && ms_.phase == MissionPhase::Track) {
        const auto& starts = spec_.maneuver_starts_s;
        const auto latest = std::upper_bound(starts.begin(), starts.end(), t_);
        const double tau = latest == starts.begin() ? -1.0 : t_ - *std::prev(latest);
        if (tau >= 0.0 && tau < maneuver_duration_() - 1e-9) {
            if (!maneuver_started_ && tau <= dt_ctrl + 1e-9) {
                maneuver_q_start_ = quat_normalize(q_guidance);
                maneuver_started_ = true;
            }
            if (maneuver_started_)
                mo_.q_desired = quat_normalize(quat_mul(maneuver_q_start_, maneuver_rotation_(tau)));
        } else {
            maneuver_started_ = false;
        }
    } else if ((spec_.maneuver_t0_s > 0.0 || spec_.maneuver_t2_s > 0.0) &&
        ms_.phase == MissionPhase::Track) {
        const double starts[2] = {spec_.maneuver_t0_s, spec_.maneuver_t2_s};
        bool*  started[2] = {&maneuver_started_, &maneuver_started2_};
        Vec4*  q_start[2] = {&maneuver_q_start_, &maneuver_q_start2_};
        const double total = maneuver_duration_();
        for (int b = 0; b < 2; ++b) {
            if (!(starts[b] > 0.0)) continue;
            const double tau = t_ - starts[b];
            if (tau < 0.0 || tau >= total - 1e-9) continue;
            if (!*started[b] && tau <= dt_ctrl + 1e-9) {
                *q_start[b] = quat_normalize(q_guidance);
                *started[b] = true;
            }
            if (*started[b]) {
                const Vec4 q_rel = maneuver_rotation_(tau);
                mo_.q_desired =
                    quat_normalize(quat_mul(*q_start[b], q_rel));
            }
            break;   // at most one block is active (validated non-overlap)
        }
    }

    // ---- LQG ordering: run filter predict+measure before controller --------
    // (proper LQG: update → control → predict, instead of control → update)
    // NB: this must run from the very first step.  Gating on
    // ``est_initialized_`` deadlocks the filter: that flag is only set inside
    // this block, so it can never become true.
    if (spec_.lqg_ordering) {
        // Star tracker (previous plant state)
        if (spec_.star_tracker_model >= 2) {
            // pseudo-realistic catalogue sensor: needs the orbit position and the
            // Sun in the inertial frame (Earth-limb and Sun exclusions)
            catalogue_in_.q_true = dyn_.q;
            catalogue_in_.omega_body = dyn_.w;
            catalogue_in_.r_i = dyn_.r;
            catalogue_in_.sun_dir_i = so_.sun_n;
            catalogue_startracker_step(catalogue_in_, catalogue_star_, catalogue_out_, dt);
            sto_.valid = catalogue_out_.valid;
            last_st_frame_err_deg_ = catalogue_out_.err_vs_input_deg;
            sto_.q_meas = catalogue_out_.q_meas;
            sto_.sigma = catalogue_out_.sigma;
            sto_.n_st = catalogue_out_.n_st;
            sto_.fresh = catalogue_out_.fresh;
            select_measurement_(dt);            // testing: second head, if enabled
        } else if (spec_.star_tracker_model == 1) {
            termai_.q_true = dyn_.q;
            termai_.omega_body = dyn_.w;
            termai_.sun_dir_b = Vec3::Zero();
            terma_startracker_step(termai_, terma_star_, termao_, dt);
            sto_.valid = termao_.valid;
            sto_.q_meas = termao_.q_meas;
            sto_.sigma = termao_.sigma;
            sto_.n_st = 0;
        } else {
            sti_.q_true = dyn_.q;
            sti_.omega_body = dyn_.w;
            sti_.sun_dir_b = Vec3::Zero();
            startracker_step(sti_, star_, sto_, dt);
            sto_.n_st = 0;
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
                    last_omega_meas_ = omega_meas;
                    last_omega_valid_ = true;
                } else {
                    imui_.omega_true = dyn_.w;
                    imu_step(imui_, imu_, imuo_, dt);
                    omega_meas = imuo_.omega_meas;
                    last_omega_meas_ = omega_meas;
                    last_omega_valid_ = true;
                }
            }
            // Filter (predict + measure)
            if (use_qraukf) {
                qraukfi_.omega_meas = spec_.est_ideal_rate ? dyn_.w : omega_meas;
                qraukfi_.q_meas = sto_.q_meas;
                // The tracker bias is a state of the 9-state filter and its
                // correction happens inside the sigma-point measurement model
                // (sad_qraukf.cpp).  Correcting here as well would apply the
                // same rotation twice.
                qraukfi_.q_valid = sto_.valid && sto_.fresh;
                qraukfi_.torque_cmd = estimator_command_torque(last_tau_);
                qraukfi_.dt = dt;
                qraukfi_.st_rate = dyn_.w.norm();
                qraukfi_.meas_sigma = sto_.sigma * spec_.est_primary_sigma_scale;
                qraukfi_.sun_dir_b = sti_.sun_dir_b;
                qraukfi_.torque_midpoint = manoeuvre_interval_();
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
                ukfi_.q_valid = sto_.valid && sto_.fresh;
                ukfi_.torque_cmd = estimator_command_torque(last_tau_);
                ukfi_.dt = dt;
                att_ukf_step(ukfi_, ukf_, ukfo_, dt);
            }
            {
                const Vec4 pq = use_qraukf ? qraukfo_.q_hat    : ukfo_.q_hat;
                const Vec3 pb = use_qraukf ? qraukfo_.bias_hat : ukfo_.bias_hat;
                const bool pi = use_qraukf ? qraukf_.initialized : ukf_.initialized;
                step_filter_bank_(omega_meas, last_tau_, dt, use_qraukf, pq, pb, pi);
            }
            est_initialized_ = est_pub_init_;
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
    { SAD_TIME(TEnvironment); fill_environment_(); }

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
        const Vec3 w_est = spec_.ctrl_predict_true_rate
            ? dyn_.w
            : (spec_.qraukf.enabled ? qraukfo_.omega_hat : ukfo_.omega_hat);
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
        // the estimate the mission would fly: the bank's published member
        Vec4 q_est = est_pub_init_
            ? est_pub_q_
            : (spec_.qraukf.enabled ? qraukfo_.q_hat : ukfo_.q_hat);
        if (spec_.ctrl_est_shift_steps != 0) {
            const double n = static_cast<double>(spec_.ctrl_est_shift_steps);
            const double dt_es = settle_phase ? spec_.dt_settle : spec_.dt_track;
            const Vec3 rv = dyn_.w * (n * dt_es);
            q_est = quat_normalize(quat_mul(q_est, quat_from_rotvec_diag(rv)));
        }
        qi_.q_current = q_est;
    } else if (spec_.ctrl_predict_truth) {
        // same one-step prediction the estimate path uses, applied to the truth
        const double dt_ctrl = settle_phase ? spec_.dt_settle : spec_.dt_track;
        const double a_w = dyn_.w.norm();
        Vec4 dq(0, 0, 0, 1);
        if (a_w > 1e-14) {
            const double s_ = std::sin(0.5 * a_w * dt_ctrl) / a_w;
            dq = Vec4(dyn_.w[0] * s_, dyn_.w[1] * s_, dyn_.w[2] * s_,
                      std::cos(0.5 * a_w * dt_ctrl));
        }
        qi_.q_current = quat_normalize(quat_mul(dyn_.q, dq));
    } else if (spec_.ctrl_delay) {
        qi_.q_current = prev_q_;
    } else {
        qi_.q_current = dyn_.q;
    }
    // A ground or onboard calibration can supply the common body-frame
    // tracker bias independently of the filter's differential bias states.
    Vec3 active_mount_bias = Vec3::Zero();
    if (spec_.ctrl_use_est && est_initialized_ && t_ >= spec_.ctrl_st_common_bias_epoch_s) {
        const bool second = spec_.ctrl_st_common_bias_second_epoch_s > 0.0 &&
                            t_ >= spec_.ctrl_st_common_bias_second_epoch_s;
        const Vec3* bias = second ? &spec_.ctrl_st_common_bias_second : &spec_.ctrl_st_common_bias;
        const auto& epochs = spec_.common_bias_update_epochs_s;
        const auto latest = std::upper_bound(epochs.begin(), epochs.end(), t_);
        if (latest != epochs.begin())
            bias = &spec_.common_bias_updates[static_cast<std::size_t>(latest - epochs.begin() - 1)];
        active_mount_bias = *bias;
        if (!bias->isZero())
            qi_.q_current = quat_normalize(quat_mul(qi_.q_current, quat_from_rotvec_diag(*bias)));
    }
    if (spec_.ctrl_attitude_window_s > 0.) {
        window_raw_q_ = qi_.q_current;
        window_gyro_q_ = ctrl_attitude_gyro_;
        if (!settle_phase && point_vis_ && est_initialized_ && est_pub_init_)
            qi_.q_current = smooth_controller_attitude_(qi_.q_current, active_mount_bias);
        else {
            ctrl_attitude_history_.clear();
            tracker_fit_history_.clear();
            ctrl_attitude_mean_t_ = -1.;
            ctrl_attitude_rate_delta_.setZero();
            ctrl_transport_rate_valid_ = false;
        }
    }
    qi_.omega = dyn_.w;
    if (spec_.ctrl_use_est_rate && est_initialized_) {
        const Vec3 w_est = est_pub_init_
            ? est_pub_omega_
            : (spec_.qraukf.enabled ? qraukfo_.omega_hat : ukfo_.omega_hat);
        qi_.omega = w_est + ctrl_attitude_rate_delta_;
    } else if (spec_.ctrl_use_imu_rate && last_omega_valid_) {
        qi_.omega = last_omega_meas_;
    }
    if (spec_.ctrl_rate_noise_sigma_deg_s > 0.0) {
        const double sgr = spec_.ctrl_rate_noise_sigma_deg_s * M_PI / 180.0;
        qi_.omega += Vec3(sgr * ctrl_rate_noise_nd_(ctrl_rate_noise_rng_),
                          sgr * ctrl_rate_noise_nd_(ctrl_rate_noise_rng_),
                          sgr * ctrl_rate_noise_nd_(ctrl_rate_noise_rng_));
    }
    {
        const Vec3 raw_rate = qi_.omega;
        if (prev_ctrl_rate_valid_ && spec_.ctrl_rate_delay_steps > 0.0) {
            const double d = std::min(spec_.ctrl_rate_delay_steps, 1.0);
            qi_.omega = (1.0 - d) * raw_rate + d * prev_ctrl_rate_;
        }
        if (prev_ctrl_rate_valid_ && spec_.ctrl_rate_extrap_steps != 0.0) {
            const double e = spec_.ctrl_rate_extrap_steps;
            qi_.omega = (1.0 + e) * raw_rate - e * prev_ctrl_rate_;
        }
        prev_ctrl_rate_ = raw_rate;
        prev_ctrl_rate_valid_ = true;
    }
    qi_.q_desired = mo_.q_desired;
    qi_.mode = mo_.ctrl_mode;
    qi_.error_scale = 1.0;
    const double pass2_weight = spec_.point_error_mode == 7 && t_ >= ground_pass_boundary_s_ ? spec_.ground_pass2_weight : 1.0;
    const auto distance_scale = [&](double t, const Vec3& r, const Vec4& q) {
        const Vec3 bore = quat_to_dcm(q).row(0).transpose();
        const GroundOffset offset = ground_offset(t, r, bore,
            spec_.earth_target_lon_deg, spec_.earth_target_lat_deg);
        if (!std::isfinite(offset.distance_m) || offset.angle_rad <= 1e-6) return 1.0;
        const double lon = spec_.earth_target_lon_deg * M_PI / 180.0;
        const double lat = spec_.earth_target_lat_deg * M_PI / 180.0;
        const Mat3 rotation = earth_rot(7.2921159e-5 * t);
        const Vec3 target = wgs84_target_ecef(lon, lat);
        const Vec3 los = rotation * target - r;
        const double range = los.norm();
        const Vec3 normal = rotation * target.normalized();
        const double incidence = std::max(normal.dot(los / std::max(range, 1e-9)), 0.2);
        const double scale = std::clamp(
            (offset.distance_m / offset.angle_rad) / (range / incidence), 0.2, 5.0);
        return pass2_weight == 1.0 ? scale : 1.0 + pass2_weight * (scale - 1.0);
    };
    if ((spec_.point_error_mode == 1 || spec_.point_error_mode == 7) &&
        spec_.point_mode == 1 && ms_.phase == MissionPhase::Track && point_vis_ &&
        (spec_.earth_target_lon_deg != 0.0 || spec_.earth_target_lat_deg != 0.0)) {
        qi_.error_scale = distance_scale(t_, dyn_.r, qi_.q_current);
    }

    // ---- cascade mode 2: outer angle PID -> distance setpoint, inner
    // distance loop -> quat-PD torque.  The angle PID is deliberately on the
    // outer loop; the inner loop maps the distance residual to an equivalent
    // attitude error, and the existing track PD supplies the torque.
    if (spec_.point_error_mode == 2 && spec_.point_mode == 1 &&
        ms_.phase == MissionPhase::Track && point_vis_ &&
        (spec_.earth_target_lon_deg != 0.0 || spec_.earth_target_lat_deg != 0.0)) {
        const Mat3 Rbi = quat_to_dcm(qi_.q_current);
        const Vec3 b_i = Rbi.transpose() * Vec3(1.0, 0.0, 0.0);
        const GroundPointing gp = ground_pointing_eci(
            t_, dyn_.r, b_i, spec_.earth_target_lon_deg,
            spec_.earth_target_lat_deg, spec_.point_task_floor_deg);
        if (gp.valid && gp.angle_rad > 1e-9) {
            const double dt_c = std::max(dt, 1e-9);
            const double theta = gp.angle_rad;
            const double theta_dot = cascade_prev_theta_valid_
                ? (theta - cascade_prev_theta_) / dt_c : 0.0;
            cascade_theta_integral_ += theta * dt_c;
            cascade_theta_integral_ = std::min(std::max(cascade_theta_integral_, -2.0), 2.0);
            const double J = gp.ground_distance_m / std::max(theta, 1e-9); // m/rad
            const double d_ref = -J * (spec_.cascade_outer_K * theta
                                       + spec_.cascade_outer_P * theta_dot
                                       + spec_.cascade_outer_Ki * cascade_theta_integral_);
            const double ed = gp.ground_distance_m - d_ref;
            // Inner distance loop: convert the distance residual back to an
            // equivalent attitude error and hand it to the quat-PD torque
            // stage.  The inner quat-PD gains are the existing track gains.
            const double inner_theta = ed / std::max(J, 1e-9);
            const double scale = inner_theta / std::max(theta, 1e-9);
            qi_.error_scale = std::min(std::max(scale, 0.2), 5.0);
            cascade_prev_theta_ = theta;
            cascade_prev_theta_valid_ = true;
        }
    }

    // ---- rate feedforward: omega_ref from analytic target LOS rate ---------
    // omega_ref_b = Rbi * (n_i x n_dot_i), so the PD rate term uses
    // (omega - omega_ref) instead of just omega.  Only active in track phase.
    Vec3 omega_ref_b(0, 0, 0);
    if (spec_.feedforward_analytic && point_vis_) {
        const Mat3 Rbi = quat_to_dcm(dyn_.q);
        const Vec3 n_i = point_dir_i_.normalized();
        if (feedforward_analytic_initialized_ && last_dt_ > 0.0) {
            const Vec3 n_dot_i = (n_i - prev_point_dir_i_) / last_dt_;
            const Vec3 omega_ref_i = n_i.cross(n_dot_i);
            omega_ref_b = Rbi * omega_ref_i;
        }
        prev_point_dir_i_ = n_i;
        prev_omega_ref_ = omega_ref_b;
        feedforward_analytic_initialized_ = true;
    } else {
        prev_point_dir_i_ = Vec3::Zero();
        prev_omega_ref_ = Vec3::Zero();
        feedforward_analytic_initialized_ = false;
    }
    qi_.omega_ref = omega_ref_b;

    qi_.use_los_gain = false;
    if (spec_.point_controller_v2 == 1 && spec_.point_mode == 1 &&
        ms_.phase == MissionPhase::Track && point_vis_ &&
        (spec_.earth_target_lon_deg != 0.0 || spec_.earth_target_lat_deg != 0.0)) {
        const Mat3 Rbi = quat_to_dcm(qi_.q_current);
        const Vec3 b_i = Rbi.transpose() * Vec3(1.0, 0.0, 0.0);
        const GroundPointing gp = ground_pointing_eci(
            t_, dyn_.r, b_i, spec_.earth_target_lon_deg,
            spec_.earth_target_lat_deg, spec_.point_task_floor_deg);
        if (gp.valid) {
            qi_.los_axis_cross = Rbi * gp.cross_axis_eci;
            qi_.los_axis_inplane = Rbi * gp.inplane_axis_eci;
            qi_.los_gain_cross = spec_.point_los_gain_cross;
            qi_.los_gain_inplane = spec_.point_los_gain_inplane;
            qi_.use_los_gain = (spec_.point_los_gain_cross != 1.0 ||
                                spec_.point_los_gain_inplane != 1.0);
        }
    }

    if (spec_.ctrl_lead_ref_steps != 0) {
        const double n = static_cast<double>(spec_.ctrl_lead_ref_steps);
        const double dt_lead = settle_phase ? spec_.dt_settle : spec_.dt_track;
        const Vec3 rv = omega_ref_b * (n * dt_lead);
        qi_.q_desired = quat_normalize(
            quat_mul(qi_.q_desired, quat_from_rotvec_diag(rv)));
    }

    if (spec_.ctrl_noise_sigma_deg > 0.0) {
        // white attitude noise on the control input, no filter involved
        const double sg = spec_.ctrl_noise_sigma_deg * M_PI / 180.0;
        const Vec3 r(sg * ctrl_noise_nd_(ctrl_noise_rng_),
                     sg * ctrl_noise_nd_(ctrl_noise_rng_),
                     sg * ctrl_noise_nd_(ctrl_noise_rng_));
        qi_.q_current = quat_normalize(
            quat_mul(qi_.q_current, quat_from_rotvec_diag(r)));
    }

    if ((spec_.point_error_mode >= 3 && spec_.point_error_mode <= 7) && qi_.mode == CtrlMode::Track) {
        constexpr double arcsec = M_PI / (180.0 * 3600.0);
        constexpr double max_offset = 60.0 * arcsec;
        constexpr double slew_rate = 20.0 * arcsec;
        constexpr double acquisition_angle = 0.25 * M_PI / 180.0;
        Vec3 correction = Vec3::Zero();
        Vec3 spin_rate_i = Vec3::Zero();
        if (spec_.point_mode == 1 && point_vis_ && !ext_.q_cmd_enable &&
            !spec_.earth_pointing_zenith && (!spec_.ctrl_use_est || est_initialized_) &&
            (spec_.earth_target_lon_deg != 0.0 || spec_.earth_target_lat_deg != 0.0) &&
            (quat_to_dcm(qi_.q_desired) * point_raw_i_)[0] > std::cos(acquisition_angle)) {
            const Vec3 bore_i = quat_to_dcm(qi_.q_current).row(0).transpose();
            const auto gp = ground_pointing_eci(t_, dyn_.r, bore_i,
                spec_.earth_target_lon_deg, spec_.earth_target_lat_deg, 0.0);
            if (gp.valid && gp.angle_rad < acquisition_angle) {
                const Vec3 normal_i = earth_rot(7.2921159e-5 * t_) * gp.normal_ecef;
                const double incidence = -bore_i.dot(normal_i);
                const double fade = std::clamp(
                    (incidence - std::sin(5.0 * M_PI / 180.0)) /
                    (std::sin(15.0 * M_PI / 180.0) - std::sin(5.0 * M_PI / 180.0)),
                    0.0, 1.0);
                // Map the signed miss to an inertial rotation towards the
                // target. A relative damping term attenuates the weak axis.
                if (spec_.point_error_mode >= 4) {
                    const double lon = spec_.earth_target_lon_deg * M_PI / 180.0;
                    const double lat = spec_.earth_target_lat_deg * M_PI / 180.0;
                    const Vec3 target_ecef = wgs84_target_ecef(lon, lat);
                    Vec3 error = point_raw_i_.cross(bore_i);
                    const auto project = [&](double t, const Vec3& r) -> Vec3 {
                        const Vec3 los = earth_rot(7.2921159e-5 * t) * target_ecef - r;
                        const auto target = ground_pointing_eci(t, r, los,
                            spec_.earth_target_lon_deg, spec_.earth_target_lat_deg, 0.0);
                        if (!target.valid) return Vec3::Zero();
                        const Vec3 j0(target.J[0][0], target.J[0][1], target.J[0][2]);
                        const Vec3 j1(target.J[1][0], target.J[1][1], target.J[1][2]);
                        const double a = j0.squaredNorm(), d = j1.squaredNorm();
                        const double b = j0.dot(j1);
                        const double gap = std::hypot(a - d, 2.0 * b);
                        const double major = 0.5 * (a + d + gap);
                        if (!(major > 0.0)) return Vec3::Zero();
                        const double phi = 0.5 * std::atan2(2.0 * b, a - d);
                        const Vec3 normal = (std::cos(phi) * j0 + std::sin(phi) * j1) /
                                            std::sqrt(major);
                        Vec3 offset = -fade * spec_.ground_outer_gain * (gap / major) *
                                      normal.dot(error) * normal;
                        const double norm = offset.norm();
                        if (norm > max_offset) offset *= max_offset / norm;
                        return offset;
                    };
                    const double lead = spec_.point_error_mode >= 5 ? spec_.ground_prediction_s : 0.0;
                    const auto position = [&](double h) -> Vec3 {
                        Vec3 r = dyn_.r + h * dyn_.v;
                        if (lead > 0.0) {
                            const double rn = dyn_.r.norm();
                            r -= (0.5 * h * h * spec_.mu / (rn * rn * rn)) * dyn_.r;
                        }
                        return r;
                    };
                    if (spec_.point_error_mode >= 6 && lead > 0.0 && dt > 0.0) {
                        // Free response of the nominal inner loop. Copies keep
                        // the live integral and command untouched. Transport
                        // the desired frame with the LOS, holding roll fixed.
                        auto input = qi_;
                        auto state = pd_;
                        auto output = qo_;
                        const Vec3 inertia = state.params.inertia;
                        const double limit = spec_.use_rw ?
                            std::min(spec_.tau_max, spec_.rw_tau_max) : spec_.tau_max;
                        Vec3 los = point_raw_i_;
                        const int steps = static_cast<int>(std::clamp(
                            std::ceil(lead / dt), 1.0, 128.0));
                        for (int k = 0; k < steps; ++k) {
                            const double h = std::min(dt, lead - k * dt);
                            if (h <= 0.0) break;
                            if (spec_.point_error_mode == 7 && k > 0) {
                                const double elapsed = k * dt;
                                input.error_scale = distance_scale(
                                    t_ + elapsed, position(elapsed), input.q_current);
                            }
                            quatpd_step(input, state, output, h);
                            const Vec3 torque = output.torque_b.cwiseMax(-limit).cwiseMin(limit);
                            const Vec3 dw = h * (torque - input.omega.cross(
                                inertia.cwiseProduct(input.omega))).cwiseQuotient(inertia);
                            input.q_current = quat_normalize(quat_mul(input.q_current,
                                quat_from_rotvec_diag(h * (input.omega + 0.5 * dw))));
                            input.omega += dw;
                            const double t1 = k * dt + h;
                            const Vec3 next = (earth_rot(7.2921159e-5 * (t_ + t1)) *
                                target_ecef - position(t1)).normalized();
                            const Vec3 turn = los.cross(next);
                            input.q_desired = quat_normalize(quat_mul(
                                quat_from_rotvec_diag(turn), input.q_desired));
                            if (spec_.feedforward_analytic)
                                input.omega_ref = quat_to_dcm(input.q_current) * (turn / h);
                            los = next;
                        }
                        error = los.cross(quat_to_dcm(input.q_current).row(0).transpose());
                    }
                    // Hold the forecast error fixed for the geometry-only spin derivative.
                    const auto predict = [&](double h) -> Vec3 {
                        return project(t_ + h, position(h));
                    };
                    correction = predict(lead);
                    if (dt > 0.0)
                        spin_rate_i = (predict(lead + dt) - correction) / dt;
                } else {
                    correction = fade * spec_.ground_outer_gain * task_ground_rotation(
                        gp.J, -gp.ground_cross_m, -gp.ground_inplane_m, 0.02, 1.0, 1.0);
                }
                const double norm = correction.norm();
                if (norm > max_offset) correction *= max_offset / norm;
            }
        }
        Vec3 delta = correction - ground_outer_i_;
        const double norm = delta.norm();
        if (norm > slew_rate * dt) delta *= slew_rate * dt / norm;
        ground_outer_i_ += delta;
        const double spin_rate = spin_rate_i.norm();
        if (spin_rate > slew_rate) spin_rate_i *= slew_rate / spin_rate;
        if (spin_rate > 0.0) qi_.omega_ref += quat_to_dcm(qi_.q_current) * spin_rate_i;
        if (!ext_.q_cmd_enable && ground_outer_i_.squaredNorm() > 0.0) {
            qi_.q_desired = quat_normalize(
                quat_mul(quat_from_rotvec_diag(ground_outer_i_), qi_.q_desired));
        }
    }

    bool task_applied = false;
    Vec3 task_tau = Vec3::Zero();
    if (spec_.point_controller == 1 && spec_.point_mode == 1 &&
        ms_.phase == MissionPhase::Track && point_vis_ &&
        (spec_.earth_target_lon_deg != 0.0 || spec_.earth_target_lat_deg != 0.0)) {
        const Mat3 Rbi = quat_to_dcm(qi_.q_current);
        const Vec3 b_i = Rbi.transpose() * Vec3(1.0, 0.0, 0.0);
        const GroundPointing gp = ground_pointing_eci(
            t_, dyn_.r, b_i, spec_.earth_target_lon_deg,
            spec_.earth_target_lat_deg, spec_.point_task_floor_deg);
        if (gp.valid) {
            const Vec3 u_i = task_ground_rotation(
                gp.J, -gp.ground_cross_m, -gp.ground_inplane_m,
                spec_.point_task_lambda, 1.0, 1.0);
            const Vec3 u_b = Rbi * u_i;
            const Vec3 ec = Rbi * gp.cross_axis_eci;
            const Vec3 ei = Rbi * gp.inplane_axis_eci;
            const double uc = u_b.dot(ec);
            const double ui = u_b.dot(ei);
            const Vec3 wr = qi_.omega - qi_.omega_ref;
            const double wc = wr.dot(ec);
            const double wi = wr.dot(ei);
            task_integral_cross_ += uc * dt;
            task_integral_inplane_ += ui * dt;
            task_integral_cross_ = std::min(std::max(task_integral_cross_, -0.5), 0.5);
            task_integral_inplane_ = std::min(std::max(task_integral_inplane_, -0.5), 0.5);
            const double tc = -spec_.point_task_kp_cross * uc
                              - spec_.point_task_kd_cross * wc
                              - spec_.point_task_ki_cross * task_integral_cross_;
            const double ti = -spec_.point_task_kp_inplane * ui
                              - spec_.point_task_kd_inplane * wi
                              - spec_.point_task_ki_inplane * task_integral_inplane_;
            task_tau = ec * tc + ei * ti;
            task_applied = true;
        }
    }
    if (spec_.lab10_detumble && qi_.mode == CtrlMode::Detumble) {
        LabDetumbleOutput out;
        lab_detumble_step({qi_.omega, Vec3::Zero()}, lab_detumble_, out, dt);
        qo_.torque_b = out.torque_b;
    } else if (spec_.lab10_pointing && qi_.mode != CtrlMode::Detumble) {
        LabPointingInput in;
        in.q = qi_.q_current;
        in.omega = qi_.omega;
        in.q_d = qi_.q_desired;
        // The mission kernel provides a valid attitude in either handoff
        // state: its truth fallback or the initialized estimate.
        in.pointing = true;
        const Mat3 ref_from_i = quat_to_dcm(in.q_d);
        const double ref_dt = t_ - lab_ref_t_;
        const bool same_phase = lab_ref_t_ >= 0.0 && lab_ref_mode_ == qi_.mode;
        if (same_phase && ref_dt > 0.0) {
            // The left quaternion increment is in inertial axes. Difference
            // the rates in those axes before rotating into the reference frame.
            Vec4 delta = quat_mul(in.q_d, quat_conj(lab_ref_q_));
            if (delta[3] < 0.0) delta = -delta;
            const Vec3 v = delta.head<3>();
            const double n = v.norm();
            const Vec3 rate_i = (n > 1e-12 ? 2.0 * std::atan2(n, delta[3]) / n : 2.0)
                                * v / ref_dt;
            in.omega_d = ref_from_i * rate_i;
            if (lab_ref_rate_valid_)
                in.omega_d_dot = ref_from_i * ((rate_i - lab_ref_rate_i_) / ref_dt);
            lab_ref_rate_i_ = rate_i;
        }
        lab_ref_rate_valid_ = same_phase && ref_dt > 0.0;
        lab_ref_q_ = in.q_d;
        lab_ref_t_ = t_;
        lab_ref_mode_ = qi_.mode;
        LabPointingOutput out;
        lab_pointing_step(in, lab_pointing_, out, dt);
        qo_.torque_b = out.torque_b;
    } else {
        quatpd_step(qi_, pd_, qo_, dt);
        if (task_applied) qo_.torque_b = task_tau;
    }

    if ((spec_.point_controller == 2 || spec_.point_controller == 3) && qi_.mode == CtrlMode::Track &&
        spec_.point_mode == 1 && point_vis_ && !ext_.q_cmd_enable &&
        !spec_.earth_pointing_zenith && (!spec_.ctrl_use_est || est_initialized_) &&
        (spec_.earth_target_lon_deg != 0.0 || spec_.earth_target_lat_deg != 0.0) &&
        (quat_to_dcm(qi_.q_desired) * point_raw_i_)[0] > std::cos(kPi / 720.0)) {
        const Mat3 body_from_i = quat_to_dcm(qi_.q_current);
        const Vec3 bore_i = body_from_i.row(0).transpose();
        const auto intercept = [&](double t, const Vec3& r, const Vec3& bore) {
            return ground_pointing_eci(t, r, bore,
                spec_.earth_target_lon_deg, spec_.earth_target_lat_deg, 0.0);
        };
        const auto current = intercept(t_, dyn_.r, bore_i);
        if (current.valid && current.angle_rad < kPi / 720.0) {
            const Vec3 normal_i = earth_rot(7.2921159e-5 * t_) * current.normal_ecef;
            const double elevation = std::asin(std::clamp(-bore_i.dot(normal_i), 0.0, 1.0));
            const double blend = std::clamp((elevation - 5.0 * kPi / 180.0) /
                                            (10.0 * kPi / 180.0), 0.0, 1.0);
            if (blend > 0.0) {
                const double horizon = spec_.intercept_horizon_s;
                const double capture_radius_m = spec_.intercept_capture_m;
                const double rnorm = dyn_.r.norm();
                const Vec3 r_next = dyn_.r + horizon * dyn_.v -
                    (0.5 * horizon * horizon * spec_.mu / (rnorm * rnorm * rnorm)) * dyn_.r;
                const Vec4 q_next = quat_mul(qi_.q_current,
                    quat_from_rotvec_diag(horizon * qi_.omega));
                const auto forecast = intercept(t_ + horizon, r_next,
                    quat_to_dcm(q_next).row(0).transpose());
                if (forecast.valid) {
                    // Correct only the terminal miss outside the capture disk.
                    // The Jacobian maps the radial correction into a small
                    // rotation, then constant acceleration gives the torque.
                    const double excess = forecast.ground_distance_m > capture_radius_m
                        ? 1.0 - capture_radius_m / forecast.ground_distance_m : 0.0;
                    const Vec3 rotation = task_ground_rotation(forecast.J,
                        -excess * forecast.ground_cross_m,
                        -excess * forecast.ground_inplane_m, 0.002, 1.0, 1.0);
                    const Vec3 acceleration = (2.0 / (horizon * horizon)) *
                        (body_from_i * rotation);
                    Vec3 direct = spec_.pd.inertia.cwiseProduct(acceleration);
                    direct += qi_.omega.cross(spec_.pd.inertia.cwiseProduct(qi_.omega));
                    // Keep the nominal roll torque. Gate and bound the
                    // transverse command before blending into the PID.
                    direct[0] = qo_.torque_b[0];
                    const double limit = spec_.intercept_torque_fraction * spec_.tau_max;
                    direct[1] = std::clamp(direct[1], -limit, limit);
                    direct[2] = std::clamp(direct[2], -limit, limit);
                    qo_.torque_b += blend * (direct - qo_.torque_b);
                }
            }
        }
    }

    if (spec_.point_controller == 3 && qi_.mode == CtrlMode::Track &&
        spec_.point_mode == 1 && !ext_.q_cmd_enable && !spec_.earth_pointing_zenith &&
        (!spec_.ctrl_use_est || est_initialized_) &&
        (spec_.earth_target_lon_deg != 0.0 || spec_.earth_target_lat_deg != 0.0)) {
        const double lon = spec_.earth_target_lon_deg * kPi / 180.0;
        const double lat = spec_.earth_target_lat_deg * kPi / 180.0;
        const Vec3 target_ecef = wgs84_target_ecef(lon, lat);
        const Vec3 target_i = earth_rot(7.2921159e-5 * t_) * target_ecef;
        const Vec3 los = (target_i - dyn_.r).normalized();
        const Mat3 body_from_i = quat_to_dcm(qi_.q_current);
        const Vec3 bore = body_from_i.row(0).transpose();
        const double acquired = std::cos(kPi / 720.0);
        const Vec3 normal_i = earth_rot(7.2921159e-5 * t_) * ellipsoid_normal_ecef(target_ecef);
        const double elevation = std::asin(std::clamp(-los.dot(normal_i), -1.0, 1.0));
        const double blend = std::clamp((10.0 - elevation * 180.0 / kPi) / 5.0, 0.0, 1.0);
        if (blend > 0.0 && bore.dot(los) > acquired &&
            (quat_to_dcm(qi_.q_desired) * los)[0] > acquired) {
            // Hold the moving LOS through rise and set. The model's angular
            // acceleration also supplies feedforward before the ray hits Earth.
            const double h = spec_.intercept_low_horizon_s;
            const double capture_m = spec_.intercept_low_capture_m;
            const double rn = dyn_.r.norm();
            const Vec3 orbit_accel = -(spec_.mu / (rn * rn * rn)) * dyn_.r;
            const auto future_position = [&](double offset) -> Vec3 {
                return dyn_.r + offset * dyn_.v + 0.5 * offset * offset * orbit_accel;
            };
            const auto future_los = [&](double offset) -> Vec3 {
                return (earth_rot(7.2921159e-5 * (t_ + offset)) * target_ecef -
                        future_position(offset)).normalized();
            };
            const Vec3 next = future_los(h);
            const Vec3 previous = future_los(-h);
            const Vec3 los_accel = los.cross(next - 2.0 * los + previous) / (h * h);
            const Vec3 rate_i = body_from_i.transpose() * qi_.omega;
            const Vec3 bore_next = bore + h * rate_i.cross(bore) +
                0.5 * h * h * (los_accel.cross(bore) + rate_i.cross(rate_i.cross(bore)));
            const Vec3 ray = bore_next.normalized();
            const auto forecast = ground_pointing_eci(t_ + h, future_position(h), ray,
                spec_.earth_target_lon_deg, spec_.earth_target_lat_deg, 0.0);
            // Grazing rays can miss the ellipsoid, and the linear inverse is
            // unreliable at tangency. Use the exact LOS rotation in that case.
            Vec3 correction = ray.cross(next);
            if (forecast.valid && -ray.dot(earth_rot(7.2921159e-5 * (t_ + h)) *
                    forecast.normal_ecef) > std::sin(kPi / 180.0)) {
                const double excess = forecast.ground_distance_m > capture_m
                    ? 1.0 - capture_m / forecast.ground_distance_m : 0.0;
                correction = task_ground_rotation(forecast.J,
                    -excess * forecast.ground_cross_m, -excess * forecast.ground_inplane_m,
                    1e-6, 1.0, 1.0);
            }
            const Vec3 angular_accel_b = body_from_i * (los_accel + (2.0 / (h * h)) * correction);
            Vec3 direct = spec_.pd.inertia.cwiseProduct(angular_accel_b) +
                qi_.omega.cross(spec_.pd.inertia.cwiseProduct(qi_.omega));
            direct[0] = qo_.torque_b[0];
            const double limit = spec_.intercept_torque_fraction * spec_.tau_max;
            direct[1] = std::clamp(direct[1], -limit, limit);
            direct[2] = std::clamp(direct[2], -limit, limit);
            qo_.torque_b += blend * (direct - qo_.torque_b);
        }
    }

    tau = qo_.torque_b;
    // Apply the causal residual as a feedforward command while tracking.
    // The filter still predicts with the net torque implied by that command.
    if (spec_.ctrl_disturbance_rejection && qi_.mode == CtrlMode::Track && point_vis_)
        tau -= spec_.ctrl_disturbance_rejection_gain * disturbance_observer_torque_;
    for (int i = 0; i < 3; ++i) {
        if (tau[i] > spec_.tau_max) tau[i] = spec_.tau_max;
        if (tau[i] < -spec_.tau_max) tau[i] = -spec_.tau_max;
    }
    if (spec_.feedforward_mag) {
        for (int i = 0; i < 3; ++i) tau[i] -= mag_ff[i];
    }

    // The calibration experiment excites all three axes before an
    // uncommanded coast. Environmental torques and actuator dynamics remain active.
    const auto& coast_starts = spec_.inertia_coast_start_s;
    const auto coast_next = std::upper_bound(coast_starts.begin(), coast_starts.end(), t_);
    if (ms_.phase == MissionPhase::Track && coast_next != coast_starts.begin()) {
        const double elapsed = t_ - *std::prev(coast_next);
        if (elapsed < 12.0) {
            const std::ptrdiff_t index = coast_next - coast_starts.begin() - 1;
            const double level = std::min(1.0e-3, spec_.tau_max);
            tau.setZero();
            if (elapsed < 2.0) {
                tau = level * Vec3(1.0, (index % 2 == 0) ? 1.0 : -1.0,
                                   (index % 3 == 0) ? -1.0 : 1.0);
            }
        }
    }

    // ---- analytic feedforward (behind a flag) -------------------------------
    // tau_ff = I*alpha_ref + omega_ref x (I*omega_ref), computed from the
    // analytically known target LOS trajectory.  Cancels the nominal tracking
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
        constexpr double phase_restore_s = 300.0;
        if (spec_.phase_semimajor_offset_m != 0.0 && qi_.mode == CtrlMode::Track &&
            t_ >= spec_.phase_start_s && t_ < spec_.phase_end_s + phase_restore_s) {
            OrbitHoldParams phasing = spec_.orbit_hold;
            if (t_ < spec_.phase_end_s)
                phasing.r_ref += spec_.phase_semimajor_offset_m;
            // A smaller energy deadband makes the temporary reference
            // distinguishable from the original orbit-hold tolerance.
            phasing.a_deadband = std::min(phasing.a_deadband,
                                         0.1 * std::abs(spec_.phase_semimajor_offset_m));
            orbit_hold_step(phasing, ohi, oho);
            force_cmd_b = spec_.mass * (quat_to_dcm(qi_.q_current) * oho.accel);
        } else {
            orbit_hold_step(spec_.orbit_hold, ohi, oho);
            force_cmd_b = spec_.mass * (quat_to_dcm(dyn_.q) * oho.accel);
        }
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

    actuator_tau = ui_.torque_b;

    // ---- external inputs (zero by default: adding nothing must not perturb) --
    if (!ext_.force_b.isZero())  ui_.force_b  += ext_.force_b;
    if (!ext_.torque_b.isZero()) ui_.torque_b += ext_.torque_b;

    // ---- environmental disturbances ---------------------------------------
    // dist_in_ was populated once for this control interval by
    // fill_environment_(), including any live NRLMSISE-00/JB2008 density or
    // IGRF-13 field the provider injected.  The flight budget now includes
    // gravity gradient and the magnetic dipole torque.
    disturbance_step(dist_in_, dist_, dist_out_, dt);
    ui_.force_b  += dist_out_.force_b;
    ui_.torque_b += dist_out_.torque_b;

    net_tau = ui_.torque_b;
    if ((spec_.record_torque_diag || spec_.diagnostic_truth_net_torque) && dyn_.params.gravity_gradient) {
        GravityGradientDisturbanceParams gravity_gradient;
        gravity_gradient.enabled = true;
        net_tau += gravity_gradient_torque_b_onboard(dist_in_, gravity_gradient);
    }
    if (spec_.diagnostic_truth_net_torque) diagnostic_net_torque_ = net_tau;
    advance_command_model_(tau, dt_ctrl);

    // ---- retarget look-ahead ---------------------------------------------
    // The controller has produced this interval's torque, so the rate change it
    // implies is known: if it will cross the tracker's rate gate, refine the
    // plant/sensors/filter for this interval only (the controller keeps the
    // control interval) and sample the gyro through the ramp.
    if (!settle_phase && spec_.track_fine_rate > 0.0 &&
        spec_.dt_track > 1.5 * spec_.dt_settle) {
        const Vec3 accel = spec_.inertia.ldlt().solve(tau);
        const double w_end = (dyn_.w + accel * dt_ctrl).norm();
        if (w_end > spec_.track_fine_rate) {
            n_sub = std::min(50, std::max(1, static_cast<int>(
                std::lround(spec_.dt_track / spec_.dt_settle))));
            ctrl_decim = n_sub;
            dt_plant = dt_ctrl / static_cast<double>(n_sub);
        }
    }

    // ---- plant sub-steps (the sensor chain runs at the plant rate) --------
    for (int k = 0; k < ctrl_decim; ++k) {
        // Decimation: when enabled, run the star tracker + IMU + UKF only
        // on the last plant sub-step of each control interval (control rate).
        // The controller is unaffected (it runs outside this loop).
        const bool run_estimator = !spec_.est_decimate || (k == ctrl_decim - 1);

        if (!spec_.lqg_ordering && run_estimator) {
            // Non-LQG ordering: filter runs inside plant sub-steps
            // ---- star tracker (telemetry only; CONVENTIONS §7) ---------------
            if (spec_.star_tracker_model >= 2) {
                // pseudo-realistic catalogue sensor: needs the orbit position and the
                // Sun in the inertial frame (Earth-limb and Sun exclusions)
                catalogue_in_.q_true = dyn_.q;
                catalogue_in_.omega_body = dyn_.w;
                catalogue_in_.r_i = dyn_.r;
                catalogue_in_.sun_dir_i = so_.sun_n;
                catalogue_startracker_step(catalogue_in_, catalogue_star_, catalogue_out_, dt_plant);
                sto_.valid = catalogue_out_.valid;
                last_st_frame_err_deg_ = catalogue_out_.err_vs_input_deg;
                last_st_n_st_ = catalogue_out_.n_st;
                sto_.q_meas = catalogue_out_.q_meas;
                sto_.sigma = catalogue_out_.sigma;
                sto_.n_st = catalogue_out_.n_st;
                sto_.fresh = catalogue_out_.fresh;
                select_measurement_(dt_plant);   // testing: second head, if enabled
            } else if (spec_.star_tracker_model == 1) {
                termai_.q_true = dyn_.q;
                termai_.omega_body = dyn_.w;
                termai_.sun_dir_b = Vec3::Zero();
                terma_startracker_step(termai_, terma_star_, termao_, dt_plant);
                sto_.valid = termao_.valid;
                sto_.q_meas = termao_.q_meas;
                sto_.sigma = termao_.sigma;
                sto_.n_st = 0;
            } else {
                sti_.q_true = dyn_.q;
                sti_.omega_body = dyn_.w;
                sti_.sun_dir_b = Vec3::Zero();
                startracker_step(sti_, star_, sto_, dt_plant);
                sto_.n_st = 0;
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
                        last_omega_meas_ = omega_meas;
                        last_omega_valid_ = true;
                    } else {
                        imui_.omega_true = dyn_.w;
                        imu_step(imui_, imu_, imuo_, dt_plant);
                        omega_meas = imuo_.omega_meas;
                        last_omega_meas_ = omega_meas;
                        last_omega_valid_ = true;
                    }
                }
                if (spec_.est_disturbance_observer_tau_s > 0. && use_qraukf && !no_imu &&
                    !settle_phase && n_sub == 1 && dt_ctrl > 0.) {
                    update_disturbance_observer_(omega_meas, tau, dt_ctrl);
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
                    qraukfi_.omega_meas = spec_.est_ideal_rate ? dyn_.w : omega_meas;
                    qraukfi_.q_meas     = sto_.q_meas;
                    qraukfi_.q_valid    = sto_.valid && sto_.fresh;
                    qraukfi_.torque_cmd = estimator_command_torque(tau);
                    qraukfi_.torque_midpoint = spec_.est_command_midpoint;
                    qraukfi_.rigid_body_midpoint = spec_.est_rigid_body_midpoint;
                    qraukfi_.dt         = spec_.est_decimate ? dt_ctrl : dt_plant;
                    qraukfi_.st_rate    = dyn_.w.norm();
                    qraukfi_.meas_sigma = sto_.sigma * spec_.est_primary_sigma_scale;
                    qraukfi_.sun_dir_b  = sti_.sun_dir_b;
                    // ---- disturbance-torque feedforward inputs --------------
                    // Orbit position from the plant's orbit propagator.  The
                    // filter never sees true attitude -- only its own q_hat
                    // through s.q in the predict step.  The feedforward switch
                    // comes from QRAUKF params (disturbance_feedforward).
                    qraukfi_.r_orbit_i         = dyn_.r;
                    qraukfi_.disturbance_enabled =
                        spec_.qraukf.disturbance_feedforward;
                    // ---- fused pair ---------------------------------------
                    // The PER-HEAD filter (n_st_heads >= 2) takes both frames
                    // in one joint 6-d update: that is the correct fusion and
                    // the only form in which both innovations share the prior
                    // (the differential R estimator needs it, section 8 of
                    // docs/R_ADAPT_PROPOSAL.md).
                    // The single-bias-state filter keeps the sequential pair:
                    // with the bank's tuned q_obs = 0 the joint innovation
                    // covariance is singular (both frames are the same
                    // function of the state), so the joint form is used only
                    // where R > 0 for both heads.
                    const bool joint_pair = (spec_.qraukf.n_st_heads >= 2);
                    qraukfi_.q_valid2 = joint_pair &&
                                        (spec_.st_secondary == 2 &&
                                         catalogue_out2_.valid &&
                                         catalogue_out2_.fresh);
                    if (qraukfi_.q_valid2) {
                        qraukfi_.q_meas2 = catalogue_out2_.q_meas;
                        qraukfi_.meas_sigma2 = catalogue_out2_.sigma * spec_.est_primary_sigma_scale;
                        qraukfi_.st_head2 = 1;
                    }
                    // DIAGNOSTIC truth seed: put the primary filter at the true attitude and
                    // the drawn per-head biases at the requested epoch.  Applied
                    // once, before the update, so the window's first innovation
                    // sees the truth state.
                    if (spec_.qraukf_seed_truth_t_s > 0.0 && !truth_seeded_ &&
                        qraukf_.initialized &&
                        t_ + 1e-9 >= spec_.qraukf_seed_truth_t_s) {
                        qraukf_.q = dyn_.q;
                        qraukf_.st_bias[0] = catalogue_star_.bias_body;
                        if (spec_.qraukf.n_st_heads >= 2)
                            qraukf_.st_bias[1] = catalogue_star2_.bias_body;
                        truth_seeded_ = true;
                    }
                    if (spec_.qraukf_seed_truth_t2_s > 0.0 && !truth_seeded2_ &&
                        qraukf_.initialized &&
                        t_ + 1e-9 >= spec_.qraukf_seed_truth_t2_s) {
                        qraukf_.q = dyn_.q;
                        qraukf_.st_bias[0] = catalogue_star_.bias_body;
                        if (spec_.qraukf.n_st_heads >= 2)
                            qraukf_.st_bias[1] = catalogue_star2_.bias_body;
                        truth_seeded2_ = true;
                    }
                    if (spec_.est_update_then_predict) {
                    // update at the frame epoch (dt = 0: no propagation), then
                    // propagate without a measurement
                    QraUkfInput i0 = qraukfi_;
                    i0.dt = 0.0;
                    qraukf_step(i0, qraukf_, qraukfo_, 0.0);
                    QraUkfInput ip = qraukfi_;
                    ip.q_valid = false;
                    qraukf_step(ip, qraukf_, qraukfo_, dt_plant);
                } else {
                    qraukf_step(qraukfi_, qraukf_, qraukfo_, dt_plant);
                }
                    if (!joint_pair && spec_.st_secondary == 2 &&
                        catalogue_out2_.valid) {
                        QraUkfInput i2 = qraukfi_;
                        i2.q_meas = catalogue_out2_.q_meas;
                        i2.q_valid = true;
                        i2.meas_sigma = catalogue_out2_.sigma;
                        i2.st_rate = 0.0;
                        i2.st_head = 1;
                        qraukf_step(i2, qraukf_, qraukfo_, 0.0);
                    }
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
                    ukfi_.q_valid    = sto_.valid && sto_.fresh;
                    ukfi_.torque_cmd = estimator_command_torque(tau);
                    ukfi_.dt         = spec_.est_decimate ? dt_ctrl : dt_plant;
                    att_ukf_step(ukfi_, ukf_, ukfo_, dt_plant);
                    q_hat       = ukfo_.q_hat;
                    bias_hat    = ukfo_.bias_hat;
                    initialized = ukf_.initialized;
                    bias_is_gyro = (spec_.att_ukf.rate_source ==
                                    sad::AttUkfParams::RateSource::Imu);
                }
                step_filter_bank_(omega_meas, tau, spec_.est_decimate ? dt_ctrl : dt_plant,
                                   use_qraukf, q_hat, bias_hat, initialized);
                q_hat       = est_pub_q_;
                bias_hat    = est_pub_bias_;
                initialized = est_pub_init_;
                est_initialized_ = initialized;
                accumulate_est_diagnostics(bias_is_gyro);
            } // end if (run_estimator)
        } // end if (!spec_.lqg_ordering)

        // The post-controller estimator samples at the start of this
        // substep. Bring the published feedback rate to the next control
        // epoch using the commanded torque and nominal inertia.
        if (!spec_.lqg_ordering && spec_.ctrl_use_est_rate && run_estimator &&
            est_initialized_ && k == ctrl_decim - 1) {
            const bool correct_rate = spec_.est_disturbance_observer_rate &&
                                      spec_.est_disturbance_observer_tau_s > 0. &&
                                      t_ >= spec_.est_disturbance_observer_epoch_s;
            const Vec3 inertia = correct_rate ? qraukf_.params.inertia : spec_.pd.inertia;
            Vec3 rate_torque = tau;
            if (spec_.diagnostic_truth_net_torque && t_ >= spec_.est_disturbance_observer_epoch_s)
                rate_torque = diagnostic_net_torque_;
            else if (correct_rate)
                rate_torque = modeled_command_torque(tau) + disturbance_observer_torque_;
            if (inertia.minCoeff() > 0.0) {
                const auto acceleration = [&](const Vec3& rate) -> Vec3 {
                    return (rate_torque - rate.cross(inertia.cwiseProduct(rate)))
                        .cwiseQuotient(inertia);
                };
                const Vec3 midpoint = est_pub_omega_ + 0.5 * dt_plant * acceleration(est_pub_omega_);
                if (spec_.ctrl_attitude_window_s > 0. && !settle_phase && point_vis_) {
                    if (spec_.ctrl_attitude_tracker_fit)
                        collect_tracker_fit_sample_();
                    Vec3 transport_midpoint = midpoint;
                    if (spec_.ctrl_transport_rate_tau_s > 0.) {
                        // Only the smoothing transport uses this fused rate.
                        // Predict driven motion, then blend in the gyro sample.
                        const double gain = -std::expm1(-dt_plant / spec_.ctrl_transport_rate_tau_s);
                        const Vec3 start = ctrl_transport_rate_valid_
                            ? Vec3(ctrl_transport_rate_ + gain*(est_pub_omega_ - ctrl_transport_rate_))
                            : est_pub_omega_;
                        transport_midpoint = start + 0.5*dt_plant*acceleration(start);
                        ctrl_transport_rate_ = start + dt_plant*acceleration(transport_midpoint);
                        ctrl_transport_rate_valid_ = true;
                    }
                    ctrl_attitude_gyro_ = quat_normalize(quat_mul(
                        ctrl_attitude_gyro_, quat_from_rotvec_diag(dt_plant * transport_midpoint)));
                }
                est_pub_omega_ += dt_plant * acceleration(midpoint);
            }
        }

        // ---- plant advance ------------------------------------------------
        integ_->step(ui_, dyn_, uo_, dt_plant);
        t_ += dt_plant;

        // ---- fault detection ----------------------------------------------
        if (!all_finite(dyn_.r) || !all_finite(dyn_.w) || !all_finite(dyn_.q) ||
            !std::isfinite(t_)) {
            failed_ = true;
        }
    }

    // Identity diagnostic: force the plant attitude to the guidance reference
    // before scoring.  This is not a flight path; it isolates the target/
    // q_desired/KPI epoch and frame consistency.
    if (spec_.identity_attitude && ms_.phase == MissionPhase::Track &&
        spec_.point_mode == 1 &&
        (spec_.earth_target_lon_deg != 0.0 || spec_.earth_target_lat_deg != 0.0)) {
        // Recompute q_desired at the KPI epoch, from the current position and
        // the same WGS84 target the KPI uses.  The stale top-of-step
        // mo_.q_desired is not the identity reference: the spacecraft moves
        // ~1.5 km in 0.2 s, so reusing it is an attitude epoch shift.
        const double lon = spec_.earth_target_lon_deg * M_PI / 180.0;
        const double lat = spec_.earth_target_lat_deg * M_PI / 180.0;
        const double th = 7.2921159e-5 * t_;
        const Mat3 R = earth_rot(th);
        const Vec3 p_ecef = wgs84_target_ecef(lon, lat);
        const Vec3 los = R * p_ecef - dyn_.r;
        if (los.norm() > 1e-9) {
            const Vec3 roll_ref = dyn_.v.norm() > 1e-9
                ? dyn_.v.normalized() : Vec3(0.0, 1.0, 0.0);
            dyn_.q = quat_normalize(
                sun_pointing_quaternion(los.normalized(), roll_ref));
            dyn_.w.setZero();
        }
    }

    // ---- track-phase KPIs -------------------------------------------------
    if (ms_.phase == MissionPhase::Track) {
        const Mat3 Rbi = quat_to_dcm(dyn_.q);
        const Vec3 sb = Rbi * so_.sun_n;
        double c = sb[0];
        if (c > 1.0) c = 1.0;
        if (c < -1.0) c = -1.0;
        const double ang = deg(std::acos(c));
        track_count_++;
        track_ang_sum_ += ang;
        if (ang > track_ang_max_) track_ang_max_ = ang;

        // Pointing error to the commanded track target (Sun or Earth ground point).
        double pang = 0.0;
        bool point_in_cone = false;
        const Vec3 tb = Rbi * point_dir_i_;
        double ct = tb[0];
        if (ct > 1.0) ct = 1.0;
        if (ct < -1.0) ct = -1.0;
        pang = deg(std::acos(ct));
        last_point_ang_deg_ = pang;
        // Direct ground-distance check: where does the body +X boresight hit
        // WGS84, and how far is that from the target in the target's ENU frame?
        // This is the same geometry the Python pointing maps draw, evaluated
        // online instead of from a history replay.
        last_point_ground_m_ = std::nan("1");
        last_point_axis_cross_m_ = std::nan("1");
        last_point_axis_inplane_m_ = std::nan("1");
        // Gate the ground KPI on the *raw* target, matching the Python map.
        // The commanded target is blended through a hand-over, so it can be
        // inside the cone while the physical boresight is tens of degrees away.
        const Vec3 rb_raw = Rbi * point_raw_i_;
        const double raw_ang = deg(std::acos(
            std::min(std::max(rb_raw[0], -1.0), 1.0)));
        if (spec_.point_mode == 1 && point_vis_ &&
            raw_ang <= spec_.point_ground_cone_deg &&
            (spec_.earth_target_lon_deg != 0.0 || spec_.earth_target_lat_deg != 0.0)) {
            const Vec3 b_i = Rbi.transpose() * Vec3(1.0, 0.0, 0.0);
            const GroundOffset go = ground_offset(
                t_, dyn_.r, b_i, spec_.earth_target_lon_deg,
                spec_.earth_target_lat_deg);
            if (std::isfinite(go.distance_m) && go.elevation_rad > 0.0) {
                last_point_ground_m_ = go.distance_m;
                point_ground_n_++;
                point_ground_sum_ += go.distance_m;
                point_ground_sq_ += go.distance_m * go.distance_m;
                if (go.distance_m > point_ground_max_)
                    point_ground_max_ = go.distance_m;
                point_ground_samples_.push_back(go.distance_m);
            }
            if (spec_.point_axis_kpi) {
                const GroundPointing gp = ground_pointing_eci(
                    t_, dyn_.r, b_i, spec_.earth_target_lon_deg,
                    spec_.earth_target_lat_deg, spec_.point_axis_floor_deg);
                if (gp.valid) {
                    last_point_axis_cross_m_ = std::fabs(gp.ground_cross_m);
                    last_point_axis_inplane_m_ = std::fabs(gp.ground_inplane_m);
                    point_axis_cross_samples_.push_back(last_point_axis_cross_m_);
                    point_axis_inplane_samples_.push_back(last_point_axis_inplane_m_);
                }
            }
        }
        if (spec_.ground_requirement_m > 0.0 && spec_.point_mode == 1 && point_vis_) {
            const std::size_t pass = t_ >= ground_pass_boundary_s_ ? 1 : 0;
            ++sum_.ground_pass_visible[pass];
            if (std::isfinite(last_point_ground_m_)) {
                ground_pass_samples_[pass].push_back(last_point_ground_m_);
                ground_pass_in_requirement_[pass] +=
                    last_point_ground_m_ <= spec_.ground_requirement_m;
            }
        }
        // Error to the raw target (before the guidance blend).  Recorded every
        // step so the pass hand-over cost is visible, not only the settled part.
        {
            // The *raw target* must be evaluated at the same instant as the
            // attitude it is compared with.  point_raw_i_ is built in the
            // guidance block at the top of the step, before the plant moves the
            // spacecraft; over one 1 s step the spacecraft travels ~7.5 km, which
            // at a 1500 km slant range shifts the apparent target by ~0.3 deg --
            // pure spacecraft translation reported as pointing error.  Recompute
            // the line of sight from the current state here.
            Vec3 raw_dir = point_raw_i_;
            if (spec_.point_mode == 1 &&
                (spec_.earth_target_lon_deg != 0.0 || spec_.earth_target_lat_deg != 0.0)) {
                const double omega_e = 7.2921159e-5;
                const double th_e = omega_e * t_;
                const double lon_e = spec_.earth_target_lon_deg * M_PI / 180.0;
                const double lat_e = spec_.earth_target_lat_deg * M_PI / 180.0;
                const double wgs_a = 6378137.0;
                const double wgs_f = 1.0 / 298.257223563;
                const double wgs_e2 = wgs_f * (2.0 - wgs_f);
                const double n_rad = wgs_a / std::sqrt(
                    1.0 - wgs_e2 * std::sin(lat_e) * std::sin(lat_e));
                const Vec3 p_ecef(n_rad * std::cos(lat_e) * std::cos(lon_e),
                                  n_rad * std::cos(lat_e) * std::sin(lon_e),
                                  n_rad * (1.0 - wgs_e2) * std::sin(lat_e));
                Mat3 Rz;
                Rz << std::cos(th_e), -std::sin(th_e), 0.0,
                      std::sin(th_e),  std::cos(th_e), 0.0,
                      0.0, 0.0, 1.0;
                Vec3 los = Rz * p_ecef - dyn_.r;
                if (los.norm() > 1e-9) raw_dir = los.normalized();
                if (spec_.earth_pointing_zenith) raw_dir = -raw_dir;
            }
            const Vec3 rb = Rbi * raw_dir;
            const double cr = std::min(std::max(rb[0], -1.0), 1.0);
            last_point_raw_ang_deg_ = deg(std::acos(cr));
            // INSTRUMENT: the same angle with the DCM transposed.  If the two
            // agree the orientation convention is irrelevant (the target is
            // nearly on +X either way); if one is ~139 deg the DCM handedness is
            // the problem.  Logged next to the history so the two can be
            // compared with an independent geometric computation.
            const Vec3 rt = Rbi.transpose() * raw_dir;
            const double ct2 = std::min(std::max(rt[0], -1.0), 1.0);
            last_point_alt_ang_deg_ = deg(std::acos(ct2));
        }
        // NOTE: this accumulation is conditioned on being inside the cone, which
        // is the *opposite* of what the raw-target KPI is for -- the hand-over
        // into a pass happens entirely outside the cone, so it never enters this
        // number (a 68 s off-target crawl measured as 5.8 deg rms).  Use
        // hist_point_raw_ang_deg() with hist_point_vis() for the honest number;
        // the report's guidance audit does exactly that.  Kept as-is because
        // the optimiser's published scores were produced with this definition.
        if (spec_.point_raw_kpi && pang <= spec_.point_cone_deg) {
            const Vec3 rb = Rbi * point_raw_i_;
            const double cr = std::min(std::max(rb[0], -1.0), 1.0);
            const double pr = deg(std::acos(cr));
            point_raw_sq_ += pr * pr;
            if (pr > point_raw_max_) point_raw_max_ = pr;
            point_raw_n_++;
        }
        point_in_cone = (pang <= spec_.point_cone_deg);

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
            if (pang <= spec_.track_entry_gate_deg && rate_ok) {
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
            track_gate_ang_sum_ += pang;
            if (pang > track_gate_ang_max_) track_gate_ang_max_ = pang;
        }

        // Pointing error is accumulated only after the entry gate has opened
        // (settled tracking) and only while the body +X axis is inside the
        // 15 deg half-cone centred on the commanded track target.
        if (point_vis_ && (!gate_enabled || track_gate_open_)) {
            if (pang <= spec_.point_cone_deg) {
                point_vis_n_++;
                point_ang_sum_ += pang;
                point_ang_sq_ += pang * pang;
                if (pang > point_ang_max_) point_ang_max_ = pang;
                point_cone_n_++;
                point_cone_sq_ += pang * pang;
                if (pang > point_cone_max_) point_cone_max_ = pang;
            }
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
        hist_omega_imu_.push_back(last_omega_meas_[0]);
        hist_omega_imu_.push_back(last_omega_meas_[1]);
        hist_omega_imu_.push_back(last_omega_meas_[2]);
        // whichever filter is active (QRAUKF or production UKF)
        const Vec4 qh = spec_.qraukf.enabled ? qraukfo_.q_hat : ukfo_.q_hat;
        hist_qhat_.push_back(qh[0]); hist_qhat_.push_back(qh[1]);
        hist_qhat_.push_back(qh[2]); hist_qhat_.push_back(qh[3]);
        hist_est_valid_.push_back(est_initialized_ ? 1 : 0);
        hist_est_err_deg_.push_back(est_err_last_deg_);
        hist_st_err_deg_.push_back(st_meas_last_deg_);
        {
            // Raw two-head average: no filter, no bias estimation -- the
            // reference the estimate has to beat.
            hist_st_avg_err_deg_.push_back(st_avg_err_last_deg_);
            hist_st_diff_err_deg_.push_back(st_diff_err_last_deg_);
            hist_st_err1_deg_.push_back(st_err1_last_deg_);
            hist_st_err2_deg_.push_back(st_err2_last_deg_);
            for (int i = 0; i < 4; ++i) {
                hist_q1_.push_back(last_q12_valid_ ? last_q1_[i] : std::nan("1"));
                hist_q2_.push_back(last_q12_valid_ ? last_q2_[i] : std::nan("1"));
                hist_q_frame_.push_back(last_q12_valid_ ? last_q_frame_[i] : std::nan("1"));
                hist_qhat_frame_.push_back(last_q12_valid_ ? last_qhat_frame_[i] : std::nan("1"));
            }
        }
        hist_st_valid_.push_back(st_valid_last_ ? 1.0 : 0.0);
        hist_st_err_vec_.push_back(last_st_err_vec_[0]);
        hist_st_err_vec_.push_back(last_st_err_vec_[1]);
        hist_st_err_vec_.push_back(last_st_err_vec_[2]);
        hist_st_frame_err_.push_back(last_st_frame_err_deg_);
        hist_st_n_st_.push_back(last_st_n_st_);
        hist_point_ang_deg_.push_back(last_point_ang_deg_);
        hist_point_vis_.push_back(point_vis_ ? 1.0 : 0.0);
        hist_point_roll_deg_.push_back(point_roll_bias_ * 180.0 / M_PI);
        hist_point_raw_ang_deg_.push_back(last_point_raw_ang_deg_);
        hist_point_ground_m_.push_back(last_point_ground_m_);
        hist_point_axis_cross_m_.push_back(last_point_axis_cross_m_);
        hist_point_axis_inplane_m_.push_back(last_point_axis_inplane_m_);
        hist_nis_.push_back(est_nis_last_);
        hist_nees_.push_back(est_nees_last_);
        hist_nees_att_.push_back(est_nees_att_last_);
        hist_point_alt_ang_deg_.push_back(last_point_alt_ang_deg_);
        hist_point_raw_dir_.push_back(point_raw_i_[0]);
        hist_point_raw_dir_.push_back(point_raw_i_[1]);
        hist_point_raw_dir_.push_back(point_raw_i_[2]);
        hist_kpi_q_.push_back(dyn_.q[0]); hist_kpi_q_.push_back(dyn_.q[1]);
        hist_kpi_q_.push_back(dyn_.q[2]); hist_kpi_q_.push_back(dyn_.q[3]);
        // commanded torque and estimated rate error (for Δτ analysis)
        hist_tau_cmd_.push_back(tau[0]); hist_tau_cmd_.push_back(tau[1]); hist_tau_cmd_.push_back(tau[2]);
        if (spec_.record_torque_diag) {
            const Vec3 model_tau = estimator_command_torque(tau);
            for (int i = 0; i < 4; ++i) hist_feedback_q_.push_back(qi_.q_current[i]);
            if (spec_.ctrl_attitude_window_s > 0.) {
                for (int i = 0; i < 4; ++i) hist_window_raw_q_.push_back(window_raw_q_[i]);
                hist_window_samples_.push_back(static_cast<double>(ctrl_attitude_history_.size()));
                for (int i = 0; i < 4; ++i) hist_window_gyro_q_.push_back(window_gyro_q_[i]);
            }
            for (int axis = 0; axis < 3; ++axis) {
                hist_actuator_tau_.push_back(actuator_tau[axis]);
                hist_model_tau_.push_back(model_tau[axis]);
                hist_net_tau_.push_back(net_tau[axis]);
                hist_feedback_rate_.push_back(est_pub_init_ ? est_pub_omega_[axis] : NAN);
            }
        }
        const Vec3 bh = spec_.qraukf.enabled ? qraukfo_.bias_hat : ukfo_.bias_hat;
        hist_bias_hat_.push_back(bh[0]); hist_bias_hat_.push_back(bh[1]); hist_bias_hat_.push_back(bh[2]);
        const Vec3 sbh = spec_.qraukf.enabled ? qraukfo_.st_bias_hat[0] : Vec3::Zero();
        hist_st_bias_hat_.push_back(sbh[0]);
        hist_st_bias_hat_.push_back(sbh[1]);
        hist_st_bias_hat_.push_back(sbh[2]);
        const auto &thr = ti_.u;
        hist_n_thr_ = static_cast<int>(thr.size());
        hist_thr_.insert(hist_thr_.end(), thr.begin(), thr.end());
    }

    // ---- control smoothness (always accumulated, per phase) --------------
    {
        const int k = (ms_.phase == MissionPhase::Track) ? 1 : 0;
        const Vec3 accel = (dyn_.w - w_start) / std::max(dt_ctrl, 1e-9);
        const double a2 = accel.squaredNorm();
        ctrl_accel_sq_[k] += a2;
        if (a2 > ctrl_accel_max_sq_[k]) ctrl_accel_max_sq_[k] = a2;
        const double wn = dyn_.w.norm();
        if (wn > ctrl_rate_max_[k]) ctrl_rate_max_[k] = wn;
        const Vec3 jerk = (dyn_.w - 2.0 * w_start + prev_w_start_) /
                          std::max(dt_ctrl * dt_ctrl, 1e-12);
        ctrl_jerk_sq_[k] += jerk.squaredNorm();
        if (k == 0) {
            const double rate_cap = (spec_.star.rate_cap > 0.0)
                ? spec_.star.rate_cap : 0.05235987755982989;   // 3 deg/s
            if (dyn_.w.norm() > rate_cap) ctrl_blind_steps_++;
        }
        // longest contiguous tracker outage (all phases, in control steps)
        if (meas_valid_()) {
            if (st_bad_time_ > st_max_outage_time_) st_max_outage_time_ = st_bad_time_;
            st_bad_time_ = 0.0;
        } else {
            st_bad_time_ += dt_ctrl;
        }
        const int n_fired = static_cast<int>(ti_.u.size());
        if (n_fired > 0) thr_fire_steps_[k]++;
        if (n_fired != prev_n_thr_) thr_switch_[k]++;
        ctrl_t_[k] += dt_ctrl;
        ctrl_n_[k]++;
        prev_tau_cmd_ = tau;
        prev_n_thr_ = n_fired;
        prev_w_start_ = w_start;
    }

    last_tau_ = tau;
    prev_q_ = q_start;
    { SAD_TIME(TTelemetry); fill_telemetry(); }
    // The summary is a final-of-run aggregate: recomputing every one of the
    // 57k steps cost ~2.3 s/run in the timing registry.  Keep the live
    // telemetry every step; finalise the summary only at the terminal step.
    if (done() || failed_) { SAD_TIME(TSummary); finish_summary(); }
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
    // ---- 9-state QRAUKF tracker-bias KPI ---------------------------------
    const bool use_qraukf = spec_.qraukf.enabled;
    sum_.est_st_bias_hat      = use_qraukf ? qraukf_.st_bias[0] : Vec3::Zero();
    sum_.est_st_bias2_hat     = use_qraukf ? qraukf_.st_bias[1] : Vec3::Zero();
    sum_.est_st_bias_drawn    = catalogue_star_.bias_body;
    sum_.est_st_bias2_drawn   = catalogue_star2_.bias_body;
    sum_.est_st_bias_err_rms  = (use_qraukf && est_st_bias_n_ > 0)
        ? std::sqrt(est_st_bias_sq_ / (3.0 * (double)est_st_bias_n_))
        : std::nan("1");
    sum_.est_st_bias2_err_rms = (use_qraukf && est_st_bias2_n_ > 0)
        ? std::sqrt(est_st_bias2_sq_ / (3.0 * (double)est_st_bias2_n_))
        : std::nan("1");
    sum_.est_nis_diff_per_dof = (est_nis_modes_n_ > 0)
        ? est_nis_diff_sum_ / (3.0 * static_cast<double>(est_nis_modes_n_))
        : std::nan("1");
    sum_.est_nis_common_per_dof = (est_nis_modes_n_ > 0)
        ? est_nis_common_sum_ / (3.0 * static_cast<double>(est_nis_modes_n_))
        : std::nan("1");
    sum_.est_st_bias_diff_err_rms =
        (use_qraukf && est_st_bias_diff_n_ > 0)
        ? std::sqrt(est_st_bias_diff_sq_ / (3.0 * (double)est_st_bias_diff_n_))
        : std::nan("1");
    // geometric duty cycle of the catalogue star tracker (star_tracker_model 2)
    // ---- filter bank -----------------------------------------------------
    sum_.bank_n = bank_.n_extra + 1;
    {
        const long long pub_total = bank_.t_steps;
        for (int k = 0; k <= bank_.n_extra && k < 4; ++k) {
            const long long n = bank_.steps[k];
            sum_.bank_rms_deg[k] = (n > 0)
                ? std::sqrt(bank_.err_sq[k] / static_cast<double>(n)) * 180.0 / kPi : 0.0;
            sum_.bank_max_deg[k] = bank_.err_max[k] * 180.0 / kPi;
            sum_.bank_pub_frac[k] = (pub_total > 0)
                ? static_cast<double>(bank_.pub_steps[k]) / static_cast<double>(pub_total) : 0.0;
        }
    }
    sum_.st_geom_frac = (spec_.star_tracker_model >= 2 && catalogue_star_.n_frames > 0)
        ? static_cast<double>(catalogue_star_.n_geom_ok) /
          static_cast<double>(catalogue_star_.n_frames)
        : std::nan("1");
    {
        const bool has_geom =
            spec_.star_tracker_model >= 2 && catalogue_star_.n_frames > 0;
        const double nf = static_cast<double>(catalogue_star_.n_frames);
        sum_.st_streak_px = has_geom ? catalogue_star_.sum_streak_px / nf
                                     : std::nan("1");
        sum_.st_sig_geom = has_geom ? catalogue_star_.sum_sig_geom / nf
                                    : std::nan("1");
        sum_.st_n_st = has_geom
            ? static_cast<double>(catalogue_star_.sum_n_st) / nf
            : std::nan("1");
    }
    sum_.est_att_rms_track_deg = (est_n_track_ > 0) ? std::sqrt(est_att_sq_track_ / (double)est_n_track_) : 0.0;
    sum_.est_att_max_track_deg = est_att_max_track_;
    sum_.est_att_rms_settle_deg = (est_n_settle_ > 0) ? std::sqrt(est_att_sq_settle_ / (double)est_n_settle_) : 0.0;
    sum_.est_att_rms_detumble_deg = (est_n_detumble_ > 0) ? std::sqrt(est_att_sq_detumble_ / (double)est_n_detumble_) : 0.0;
    sum_.est_att_rms_slew_deg = (est_n_slew_ > 0) ? std::sqrt(est_att_sq_slew_ / (double)est_n_slew_) : 0.0;
    sum_.est_att_rms_quiet_deg = (est_n_quiet_ > 0)
        ? std::sqrt(est_att_sq_quiet_ / (double)est_n_quiet_) : std::nan("1");
    sum_.est_att_rms_obs_deg = (est_n_obs_ > 0) ? std::sqrt(est_att_sq_obs_ / (double)est_n_obs_) : std::nan("1");
    sum_.est_att_rms_coast_deg = (est_n_coast_ > 0) ? std::sqrt(est_att_sq_coast_ / (double)est_n_coast_) : std::nan("1");
    sum_.est_n_obs = est_n_obs_;
    sum_.est_n_coast = est_n_coast_;
    sum_.est_t_first_fix_s = (est_t_first_fix_ >= 0.0) ? est_t_first_fix_ : std::nan("1");
    sum_.est_t_max_s = est_t_max_;
    sum_.st_meas_rms_deg = (st_meas_n_ > 0) ? std::sqrt(st_meas_sq_ / (double)st_meas_n_)
                                            : std::nan("1");
    sum_.st_meas_max_deg = (st_meas_n_ > 0) ? st_meas_max_ : std::nan("1");
    sum_.st_meas_last_deg = st_meas_last_deg_;
    sum_.st_meas_n = st_meas_n_;
    sum_.st_meas_rms_band_deg = (st_meas_band_n_ > 0)
        ? std::sqrt(st_meas_band_sq_ / (double)st_meas_band_n_) : std::nan("1");
    sum_.st_meas_max_band_deg = (st_meas_band_n_ > 0) ? st_meas_band_max_ : std::nan("1");
    sum_.st_meas_band_n = st_meas_band_n_;
    {
        auto rms_deg = [&](int k, const double* sq) {
            return (ctrl_n_[k] > 0) ? deg(std::sqrt(sq[k] / (double)ctrl_n_[k])) : 0.0;
        };
        sum_.ctrl_accel_rms_settle_deg_s2 = rms_deg(0, ctrl_accel_sq_);
        sum_.ctrl_accel_rms_track_deg_s2  = rms_deg(1, ctrl_accel_sq_);
        sum_.ctrl_accel_max_settle_deg_s2 = (ctrl_n_[0] > 0) ? deg(std::sqrt(ctrl_accel_max_sq_[0])) : 0.0;
        sum_.ctrl_accel_max_track_deg_s2  = (ctrl_n_[1] > 0) ? deg(std::sqrt(ctrl_accel_max_sq_[1])) : 0.0;
        sum_.ctrl_rate_max_settle_deg_s   = deg(ctrl_rate_max_[0]);
        sum_.ctrl_rate_max_track_deg_s    = deg(ctrl_rate_max_[1]);
        sum_.thr_fire_frac_settle = (ctrl_n_[0] > 0)
            ? (double)thr_fire_steps_[0] / (double)ctrl_n_[0] : 0.0;
        sum_.thr_fire_frac_track  = (ctrl_n_[1] > 0)
            ? (double)thr_fire_steps_[1] / (double)ctrl_n_[1] : 0.0;
        sum_.thr_switch_per_s_settle = (ctrl_t_[0] > 0.0)
            ? (double)thr_switch_[0] / ctrl_t_[0] : 0.0;
        sum_.thr_switch_per_s_track  = (ctrl_t_[1] > 0.0)
            ? (double)thr_switch_[1] / ctrl_t_[1] : 0.0;
        sum_.ctrl_jerk_rms_settle_deg_s3 = (ctrl_n_[0] > 0)
            ? deg(std::sqrt(ctrl_jerk_sq_[0] / (double)ctrl_n_[0])) : 0.0;
        sum_.ctrl_jerk_rms_track_deg_s3  = (ctrl_n_[1] > 0)
            ? deg(std::sqrt(ctrl_jerk_sq_[1] / (double)ctrl_n_[1])) : 0.0;
        sum_.settle_blind_frac = (ctrl_n_[0] > 0)
            ? (double)ctrl_blind_steps_ / (double)ctrl_n_[0] : 0.0;
        if (st_bad_time_ > st_max_outage_time_) st_max_outage_time_ = st_bad_time_;
        sum_.st_max_outage_s = st_max_outage_time_;
        sum_.st_frames_total = (double)catalogue_star_.n_frames;
        sum_.st_frames_valid = (double)catalogue_star_.n_valid;
        sum_.st_bad_rate  = (double)catalogue_star_.n_bad_rate;
        sum_.st_bad_stars = (double)catalogue_star_.n_bad_stars;
        sum_.st_bad_sun   = (double)catalogue_star_.n_bad_sun;
        sum_.st_bad_earth = (double)catalogue_star_.n_bad_earth;
        sum_.st_unacquired = (double)catalogue_star_.n_unacquired;
        sum_.st_dropout   = (double)catalogue_star_.n_dropout;
        sum_.st_failed    = (double)catalogue_star_.n_failed;
    }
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
    if (point_vis_n_ > 0) {
        sum_.point_ang_rms_deg = std::sqrt(point_ang_sq_ /
                                           static_cast<double>(point_vis_n_));
        sum_.point_ang_mean_deg = point_ang_sum_ /
                                  static_cast<double>(point_vis_n_);
        sum_.point_ang_max_deg = point_ang_max_;
        sum_.point_cone_frac = static_cast<double>(point_cone_n_) /
                               static_cast<double>(point_vis_n_);
        sum_.point_visible_frac = (track_count_ > 0)
            ? static_cast<double>(point_vis_n_) /
                  static_cast<double>(track_count_)
            : 1.0;
    }
    if (point_ground_n_ > 0) {
        sum_.point_ground_rms_m = std::sqrt(
            point_ground_sq_ / static_cast<double>(point_ground_n_));
        sum_.point_ground_mean_m = point_ground_sum_ /
            static_cast<double>(point_ground_n_);
        sum_.point_ground_max_m = point_ground_max_;
        if (!point_ground_samples_.empty()) {
            std::vector<double> g = point_ground_samples_;
            std::sort(g.begin(), g.end());
            auto pct = [&](double q) {
                const double x = q * static_cast<double>(g.size() - 1);
                const size_t i = static_cast<size_t>(std::floor(x));
                const size_t j = std::min(i + 1, g.size() - 1);
                const double f = x - static_cast<double>(i);
                return g[i] * (1.0 - f) + g[j] * f;
            };
            sum_.point_ground_p50_m = pct(0.50);
            sum_.point_ground_p68_m = pct(0.683);
            sum_.point_ground_p95_m = pct(0.955);
        }
        if (!point_axis_cross_samples_.empty()) {
            auto pctv = [](std::vector<double> v, double q) {
                std::sort(v.begin(), v.end());
                const double x = q * static_cast<double>(v.size() - 1);
                const size_t i = static_cast<size_t>(std::floor(x));
                const size_t j = std::min(i + 1, v.size() - 1);
                const double f = x - static_cast<double>(i);
                return v[i] * (1.0 - f) + v[j] * f;
            };
            sum_.point_axis_cross_p50_m = pctv(point_axis_cross_samples_, 0.50);
            sum_.point_axis_cross_p95_m = pctv(point_axis_cross_samples_, 0.955);
            sum_.point_axis_inplane_p50_m = pctv(point_axis_inplane_samples_, 0.50);
            sum_.point_axis_inplane_p95_m = pctv(point_axis_inplane_samples_, 0.955);
        }
    }
    if (point_raw_n_ > 0) {
        sum_.point_raw_rms_deg = std::sqrt(point_raw_sq_ / (double)point_raw_n_);
        sum_.point_raw_max_deg = point_raw_max_;
    }
    sum_.track_gate_open = track_gate_open_ ? 1 : 0;
    sum_.track_gate_count = track_gate_count_;
    sum_.track_gate_ang_max = (track_gate_count_ > 0)
        ? track_gate_ang_max_
        : std::nan("1");
    if (point_cone_n_ > 0) {
        sum_.point_cone_rms_deg = std::sqrt(point_cone_sq_ /
                                            static_cast<double>(point_cone_n_));
        sum_.point_cone_max_deg = point_cone_max_;
    }
    for (std::size_t pass = 0; pass < 2; ++pass) {
        const auto count = sum_.ground_pass_visible[pass];
        if (count > 0 && !failed_)
            sum_.ground_pass_coverage[pass] =
                static_cast<double>(ground_pass_in_requirement_[pass]) / count;
        auto& samples = ground_pass_samples_[pass];
        if (!samples.empty()) {
            const std::size_t rank = static_cast<std::size_t>(
                std::ceil(0.95 * samples.size())) - 1;
            std::nth_element(samples.begin(), samples.begin() + rank, samples.end());
            sum_.ground_pass_r95_m[pass] = samples[rank];
        }
    }
    sum_.failed = failed_ ? 1 : 0;
}

// ---------------------------------------------------------------------------
// State serialisation
// ---------------------------------------------------------------------------
std::string SingleRun::save() const {
    std::ostringstream os;
    os << std::setprecision(17);
    os << "sad_single_run 5\n";
    os << "cfg " << cfg_hash_ << "\n";

    os << "clock " << t_ << ' ' << last_dt_ << ' ' << track_start_ << ' '
       << track_count_ << ' ' << track_ang_sum_ << ' ' << orbit_sum_ << ' '
       << orbit_n_ << ' ' << stepped_ << ' ' << failed_ << ' ' << finished_
       << ' ' << point_vis_n_ << ' ' << point_ang_sum_ << ' '
       << point_ang_sq_ << ' ' << point_ang_max_ << ' '
       << point_cone_n_ << ' ' << point_cone_sq_ << ' '
       << point_cone_max_ << ' ' << point_dir_i_[0] << ' '
       << point_dir_i_[1] << ' ' << point_dir_i_[2] << ' '
       << point_vis_ << "\n";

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

    os << "reflim " << (q_ref_lim_init_ ? 1 : 0);
    for (int i = 0; i < 4; ++i) os << ' ' << q_ref_lim_[i];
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
        for (int i = 0; i < 3; ++i) os << ' ' << qraukf_.st_bias[0][i];
        for (int i = 0; i < 3; ++i) os << ' ' << qraukf_.st_bias[1][i];
        for (int r = 0; r < kQraUkfN; ++r)
            for (int c = 0; c < kQraUkfN; ++c) os << ' ' << qraukf_.P(r, c);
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

    // Optional trailing block: absent in snapshots written before the
    // calibration maneuver existed, so the restore path treats it as optional.
    os << "maneuver " << (maneuver_started_ ? 1 : 0);
    for (int i = 0; i < 4; ++i) os << ' ' << maneuver_q_start_[i];
    os << ' ' << (maneuver_started2_ ? 1 : 0);
    for (int i = 0; i < 4; ++i) os << ' ' << maneuver_q_start2_[i];
    os << "\n";
    if (spec_.lab10_pointing) {
        os << "lab_ref " << lab_ref_t_ << ' ' << static_cast<int>(lab_ref_mode_)
           << ' ' << lab_ref_rate_valid_;
        for (int i = 0; i < 4; ++i) os << ' ' << lab_ref_q_[i];
        for (int i = 0; i < 3; ++i) os << ' ' << lab_ref_rate_i_[i];
        os << "\n";
    }
    if ((spec_.point_error_mode >= 3 && spec_.point_error_mode <= 7))
        os << "ground_outer " << ground_outer_i_.transpose() << "\n";
    if (spec_.ctrl_attitude_window_s > 0.) {
        os << "ctrl_attitude_window " << ctrl_attitude_member_
           << ' ' << ctrl_attitude_gyro_.transpose() << ' ' << ctrl_attitude_bias_.transpose()
           << ' ' << ctrl_attitude_history_.size() << "\n";
        if (spec_.ctrl_attitude_window_rate)
            os << ctrl_attitude_mean_t_ << ' ' << ctrl_attitude_mean_.transpose() << "\n";
        if (spec_.ctrl_transport_rate_tau_s > 0.)
            os << ctrl_transport_rate_valid_ << ' ' << ctrl_transport_rate_.transpose() << "\n";
        for (const auto& entry : ctrl_attitude_history_)
            os << entry.time << ' ' << entry.gyro_aligned.transpose() << "\n";
    }
    return os.str();
}

bool SingleRun::restore(const std::string& blob, std::string* err) {
    if (spec_.ctrl_attitude_tracker_fit) {
        if (err) *err = "tracker sliding-fit snapshots are not supported";
        return false;
    }
    if (spec_.bank.n_total > 1) {
        if (err) *err = "filter-bank snapshots are not supported yet: "
                        "restore with est_bank_n = 1";
        return false;
    }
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
    if (version != 5)
        return fail("unsupported snapshot version");

    std::uint64_t hash = 0;
    if (!(is >> tag >> hash) || tag != "cfg")
        return fail("malformed snapshot (cfg)");
    if (hash != cfg_hash_)
        return fail("snapshot was produced by a different configuration");

    if (!(is >> tag) || tag != "clock") return fail("malformed snapshot (clock)");
    is >> t_ >> last_dt_ >> track_start_ >> track_count_ >> track_ang_sum_
       >> orbit_sum_ >> orbit_n_ >> stepped_ >> failed_ >> finished_
       >> point_vis_n_ >> point_ang_sum_ >> point_ang_sq_ >> point_ang_max_
       >> point_cone_n_ >> point_cone_sq_ >> point_cone_max_
       >> point_dir_i_[0] >> point_dir_i_[1] >> point_dir_i_[2] >> point_vis_;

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
    if (!(is >> tag) || tag != "reflim") return fail("snapshot: missing reflim");
    {
        int init = 0;
        if (!(is >> init)) return fail("snapshot: truncated reflim");
        q_ref_lim_init_ = (init != 0);
        for (int i = 0; i < 4; ++i) {
            if (!(is >> q_ref_lim_[i])) return fail("snapshot: truncated reflim");
        }
    }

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
        for (int i = 0; i < 3; ++i) is >> qraukf_.st_bias[0][i];
        for (int i = 0; i < 3; ++i) is >> qraukf_.st_bias[1][i];
        for (int r = 0; r < kQraUkfN; ++r)
            for (int c = 0; c < kQraUkfN; ++c) is >> qraukf_.P(r, c);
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

    // Calibration-maneuver state: optional, so pre-maneuver snapshots load.
    std::string extra;
    if (is >> extra) {
        if (extra != "maneuver") return fail("unexpected trailing snapshot data");
        int started = 0;
        if (!(is >> started)) return fail("malformed snapshot (maneuver)");
        maneuver_started_ = (started != 0);
        for (int i = 0; i < 4; ++i) {
            if (!(is >> maneuver_q_start_[i]))
                return fail("malformed snapshot (maneuver)");
        }
        // Second block: optional, so one-block snapshots still load.
        int started2 = 0;
        if (is >> started2) {
            maneuver_started2_ = (started2 != 0);
            for (int i = 0; i < 4; ++i) {
                if (!(is >> maneuver_q_start2_[i]))
                    return fail("malformed snapshot (maneuver)");
            }
        } else {
            is.clear();
        }
    } else {
        is.clear();   // EOF right after rng is the pre-maneuver format
    }

    if (spec_.lab10_pointing) {
        int mode = 0;
        if (!(is >> tag >> lab_ref_t_ >> mode >> lab_ref_rate_valid_) || tag != "lab_ref")
            return fail("malformed snapshot (lab_ref)");
        lab_ref_mode_ = static_cast<CtrlMode>(mode);
        for (int i = 0; i < 4; ++i) is >> lab_ref_q_[i];
        for (int i = 0; i < 3; ++i) is >> lab_ref_rate_i_[i];
    }
    if ((spec_.point_error_mode >= 3 && spec_.point_error_mode <= 7) &&
        (!(is >> tag >> ground_outer_i_[0] >> ground_outer_i_[1] >> ground_outer_i_[2]) ||
         tag != "ground_outer"))
        return fail("malformed snapshot (ground_outer)");
    if (spec_.ctrl_attitude_window_s > 0.) {
        std::size_t count = 0;
        if (!(is >> tag >> ctrl_attitude_member_) || tag != "ctrl_attitude_window")
            return fail("malformed snapshot (ctrl_attitude_window)");
        for (int i = 0; i < 4; ++i) is >> ctrl_attitude_gyro_[i];
        for (int i = 0; i < 3; ++i) is >> ctrl_attitude_bias_[i];
        if (!(is >> count) || count > blob.size())
            return fail("malformed snapshot (ctrl_attitude_window samples)");
        if (spec_.ctrl_attitude_window_rate) {
            is >> ctrl_attitude_mean_t_;
            for (int i = 0; i < 4; ++i) is >> ctrl_attitude_mean_[i];
        }
        if (spec_.ctrl_transport_rate_tau_s > 0.) {
            is >> ctrl_transport_rate_valid_;
            for (int i = 0; i < 3; ++i) is >> ctrl_transport_rate_[i];
        }
        ctrl_attitude_history_.clear();
        for (std::size_t i = 0; i < count; ++i) {
            TransportedAttitude sample;
            is >> sample.time;
            for (int j = 0; j < 4; ++j) is >> sample.gyro_aligned[j];
            if (!is) return fail("snapshot truncated (ctrl_attitude_window)");
            ctrl_attitude_history_.push_back(sample);
        }
    }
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
