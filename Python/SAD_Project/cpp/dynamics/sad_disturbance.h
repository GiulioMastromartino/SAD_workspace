#pragma once
// sad_disturbance -- the disturbance-torque aggregator.
//
// One module owns the whole environmental torque budget of the plant.  It
// exposes a fixed set of five contributors behind the same lifecycle as every
// other SAD module (init / step / reset), plus a per-source breakdown of the
// force and torque it produces.  Adding a sixth source means adding one enum
// value, one params struct and one entry in the contributor table; the plant,
// the scenario plumbing and the telemetry do not change.
//
// Current state:
//   * gravity gradient  -- implemented
//   * aerodynamic drag  -- cannonball, exponential-atmosphere fallback
//   * magnetic dipole   -- tilted-dipole fallback, external B accepted
//   * third body        -- tidal force only (PREFIRE: torque is none)
//   * solar radiation   -- cannonball, conical Earth/Moon shadow
//
// All five are implemented.  The generic defaults enable gravity gradient and
// the magnetic dipole; sad_disturbance_config.h supplies the PREFIRE-like
// preset with all five sources enabled.
//
// Scope: the closed-loop plant driven by SingleRun.  The optional embedded
// Heyoka track propagator is a separate algorithm (it carries its own
// gravity-gradient term) and does not consume this module yet; keep
// track_embedded off when exercising sources other than gravity gradient.
//
// Frames and units, consistent with the rest of the kernel:
//   * r_i, v_i, sun_dir_i, b_field_i, r_sun_i, r_moon_i are inertial
//   * q_bi maps inertial vectors into the body frame (same convention as
//     dynamics_step: rb = quat_to_dcm(q) * r_i)
//   * force_b [N], torque_b [N m], cp offsets [m], area [m^2]
//   * dipole_b [A m^2], b_field_i [T], rho [kg/m^3], solar_flux [W/m^2]

#include "sad_types.h"

#include <array>
#include <cstddef>
#include <functional>

namespace sad {

constexpr int kDisturbanceCount = 5;

enum class DisturbanceKind : int {
    GravityGradient  = 0,
    Drag             = 1,
    Magnetic         = 2,
    ThirdBody        = 3,
    SolarRadiation   = 4,
};

// Human-readable name, for logs and diagnostics.  Never null.
const char* disturbance_name(DisturbanceKind kind);

// ---------------------------------------------------------------------------
// Per-source parameters.  `enabled` is the only switch the plant needs; the
// rest are the physical constants of the model.  The generic defaults enable
// gravity gradient and the magnetic dipole (the flight budget); the
// PREFIRE-like reference case with all five sources is built in
// sad_disturbance_config.h.
// ---------------------------------------------------------------------------
struct GravityGradientDisturbanceParams {
    bool enabled = true;        // uses the inertia and mu of the plant state
};

struct DragDisturbanceParams {
    bool   enabled     = false;
    double area        = 0.06;             // max cross-section [m^2]
    double cd          = 2.2;              // drag coefficient [-]
    Vec3   cp_offset_b = Vec3::Zero();     // CoP - CoM in body axes [m]
    // Exponential-atmosphere fallback, used when the caller leaves
    // DisturbanceInput::rho at zero.  rho_ref is the density at h_ref; the
    // caller can override with an MSISE/JB2008 value through rho.
    double rho_ref       = 2.5e-13;        // [kg/m^3]
    double h_ref         = 520e3;          // [m]
    double scale_height  = 60e3;           // [m]
};

struct MagneticDisturbanceParams {
    // Flight budget: the magnetic dipole torque is on by default.
    bool enabled  = true;
    // Residual dipole: |m| = 0.028 A m^2 along the reference direction
    // (-0.459, -0.024, 0.069) A m^2 (scaled by 0.028 / |v|).
    Vec3 dipole_b = Vec3(-0.02765194895138375,
                         -0.001445853539941634,
                          0.004156828927332198);
    // Tilted-dipole fallback, used when DisturbanceInput::b_field_i is zero.
    double b0             = 2.94e-5;       // equatorial surface field [T]
    double pole_lat_deg   = 80.6;          // north magnetic pole
    double pole_lon_deg   = -72.8;         // east-positive
    double gmst0          = 0.0;           // Earth rotation angle at t = 0 [rad]
};

struct ThirdBodyDisturbanceParams {
    bool enabled = false;
    bool sun     = true;       // include the Sun
    bool moon    = true;       // include the Moon
    // PREFIRE note: the third-body effect is an orbit perturbation, not an
    // attitude torque.  The model therefore returns force only.
};

struct SolarRadiationDisturbanceParams {
    bool   enabled     = false;
    double area        = 0.06;             // illuminated area [m^2]
    double cr          = 1.5;              // reflectivity coefficient [-]
    Vec3   cp_offset_b = Vec3::Zero();     // CoP - CoM in body axes [m]
    double solar_flux  = 1361.0;           // [W/m^2]
    double c_light     = 299792458.0;      // [m/s]
    bool   shadow_earth = true;
    bool   shadow_moon  = true;
};

struct DisturbanceParams {
    GravityGradientDisturbanceParams   gravity_gradient;
    DragDisturbanceParams              drag;
    MagneticDisturbanceParams          magnetic;
    ThirdBodyDisturbanceParams         third_body;
    SolarRadiationDisturbanceParams    solar_radiation;
};

struct DisturbanceState {
    DisturbanceParams params;
    double t = 0.0;
};

// Everything a contributor may need, sampled once per control interval by the
// caller.  Zero environment fields are valid: the corresponding model falls
// back to its internal default (or returns zero when no model exists).
struct DisturbanceInput {
    double t = 0.0;

    // plant state
    Vec3   r_i     = Vec3::Zero();          // inertial position [m]
    Vec3   v_i     = Vec3::Zero();          // inertial velocity [m/s]
    Vec4   q_bi    = Vec4(0, 0, 0, 1);      // inertial -> body
    Vec3   w_b     = Vec3::Zero();          // body rate [rad/s]
    Mat3   inertia = Mat3::Identity();      // body inertia [kg m^2]
    double mass    = 8.0;                   // [kg]
    double mu      = 3.986004418e14;        // central gravity [m^3/s^2]

    // environment (filled by the caller; zero when the model is unavailable)
    Vec3   sun_dir_i   = Vec3(1, 0, 0);     // unit vector, inertial
    double solar_flux  = 0.0;               // [W/m^2]; 0 => use SRP params
    bool   eclipse     = false;             // fallback when no ephemeris is available
    double rho         = 0.0;               // atmospheric density [kg/m^3]; 0 => fallback model
    Vec3   v_rel_i     = Vec3::Zero();      // relative velocity; 0 => v_i - omega x r_i
    Vec3   b_field_i   = Vec3::Zero();      // geomagnetic field [T]; 0 => fallback dipole
    Vec3   r_sun_i     = Vec3::Zero();      // Sun position, inertial [m]
    Vec3   r_moon_i    = Vec3::Zero();      // Moon position, inertial [m]
    double mu_sun      = 1.32712440018e20;  // [m^3/s^2]
    double mu_moon     = 4.9028e12;         // [m^3/s^2]
    double earth_radius     = 6378.137e3;   // [m]
    double earth_rotation_rate = 7.2921150e-5; // [rad/s]
    double sun_radius       = 696.0e6;      // [m]
    double moon_radius      = 1.7374e6;     // [m]
};

// ---------------------------------------------------------------------------
// Live environment provider.
//
// The plant samples its environment once per control interval, immediately
// before the disturbance aggregator.  A provider receives a fully populated
// DisturbanceInput (time, inertial position/velocity, attitude, body rate,
// Sun/Moon ephemeris and the reference constants) and may overwrite any
// field.  The fields that matter for the environment models are
//
//   rho         atmospheric density from NRLMSISE-00 / JB2008  [kg/m^3]
//   b_field_i   geomagnetic field from IGRF-13                 [T]
//   solar_flux  irradiance for the current epoch               [W/m^2]
//   eclipse     Sun-shadow flag                                [-]
//   r_moon_i    lunar ephemeris, if a better one is available  [m]
//
// A field left zero (rho, b_field_i, solar_flux) or false (eclipse) keeps the
// built-in fallback model: exponential atmosphere, tilted dipole and the
// configured SRP flux.  A provider therefore only has to supply what it
// actually knows.  SingleRun::set_environment_provider() installs one; it is
// a runtime input, not configuration (not hashed, not serialised).
// ---------------------------------------------------------------------------
using EnvironmentProvider = std::function<void(DisturbanceInput& io)>;

// Per-source and total wrench.  The breakdown is what makes the budget
// observable: a caller can log one row per contributor without re-running the
// models, and a regression test can pin an individual source.
struct DisturbanceOutput {
    Vec3 force_b  = Vec3::Zero();
    Vec3 torque_b = Vec3::Zero();

    std::array<Vec3, kDisturbanceCount> force_b_by_source{};
    std::array<Vec3, kDisturbanceCount> torque_b_by_source{};
    std::array<bool, kDisturbanceCount> applied{{}};

    void setZero() {
        force_b.setZero();
        torque_b.setZero();
        for (int i = 0; i < kDisturbanceCount; ++i) {
            force_b_by_source[static_cast<std::size_t>(i)].setZero();
            torque_b_by_source[static_cast<std::size_t>(i)].setZero();
            applied[static_cast<std::size_t>(i)] = false;
        }
    }

    Vec3 force_of(DisturbanceKind k)  const { return force_b_by_source[static_cast<int>(k)]; }
    Vec3 torque_of(DisturbanceKind k) const { return torque_b_by_source[static_cast<int>(k)]; }
    bool active(DisturbanceKind k)    const { return applied[static_cast<int>(k)]; }
};

// ---------------------------------------------------------------------------
// Lifecycle.  No allocation, no globals: safe to call from the batch kernel
// and from the Simulink step.
// ---------------------------------------------------------------------------
void disturbance_init(DisturbanceState& s, const DisturbanceParams& p);
void disturbance_step(const DisturbanceInput& u, DisturbanceState& s,
                      DisturbanceOutput& y, double dt);
void disturbance_reset(DisturbanceState& s);

// ---------------------------------------------------------------------------
// Individual contributors.  Exposed so a unit test can pin each model without
// building a whole scenario.  Each returns the wrench it contributes; the
// aggregator above is only the sum.
//
// Every contributor exists in two versions:
//
//   * <name>_b(...):      complete / truth model.  Uses the true attitude
//     (u.q_bi), true orbit position (u.r_i) and true inertia (u.inertia).
//     These are what the plant integrates.
//   * <name>_b_onboard(...): simplified / onboard model.  Used by the QRAUKF
//     filter's process model.  Takes the filter's estimated attitude (passed
//     through u.q_bi == q_hat), an orbit-position input, and a deliberately
//     wrong nominal inertia (scale of the true inertia).  The environmental
//     models are also simplified (fixed nominal density/field, no shadow).
//
// The two versions must never share state: the filter must not see true
// attitude or true torque.
// ---------------------------------------------------------------------------
Vec3 gravity_gradient_torque_b(const DisturbanceInput& u,
                               const GravityGradientDisturbanceParams& p);
Vec3 gravity_gradient_torque_b_onboard(const DisturbanceInput& u,
                                       const GravityGradientDisturbanceParams& p);

void drag_wrench_b(const DisturbanceInput& u, const DragDisturbanceParams& p,
                   Vec3& force_b, Vec3& torque_b);
void drag_wrench_b_onboard(const DisturbanceInput& u,
                           const DragDisturbanceParams& p,
                           Vec3& force_b, Vec3& torque_b);

void magnetic_torque_b(const DisturbanceInput& u,
                       const MagneticDisturbanceParams& p,
                       Vec3& torque_b);
void magnetic_torque_b_onboard(const DisturbanceInput& u,
                               const MagneticDisturbanceParams& p,
                               Vec3& torque_b);

void third_body_wrench_b(const DisturbanceInput& u,
                         const ThirdBodyDisturbanceParams& p,
                         Vec3& force_b, Vec3& torque_b);
void third_body_wrench_b_onboard(const DisturbanceInput& u,
                                 const ThirdBodyDisturbanceParams& p,
                                 Vec3& force_b, Vec3& torque_b);

void solar_radiation_wrench_b(const DisturbanceInput& u,
                              const SolarRadiationDisturbanceParams& p,
                              Vec3& force_b, Vec3& torque_b);
void solar_radiation_wrench_b_onboard(const DisturbanceInput& u,
                                      const SolarRadiationDisturbanceParams& p,
                                      Vec3& force_b, Vec3& torque_b);

} // namespace sad
