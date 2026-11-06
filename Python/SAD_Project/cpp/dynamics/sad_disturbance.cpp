#include "sad_disturbance.h"

#include <algorithm>
#include <cmath>

namespace sad {

const char* disturbance_name(DisturbanceKind kind) {
    switch (kind) {
        case DisturbanceKind::GravityGradient: return "gravity_gradient";
        case DisturbanceKind::Drag:            return "drag";
        case DisturbanceKind::Magnetic:        return "magnetic";
        case DisturbanceKind::ThirdBody:       return "third_body";
        case DisturbanceKind::SolarRadiation:  return "solar_radiation";
    }
    return "unknown";
}

// ---------------------------------------------------------------------------
// Gravity gradient -- implemented.
//
// tau = 3 mu / |r|^5 * (r_b x I r_b)
//
// Identical to the expression that used to live in dynamics_step(), so moving
// the plant onto the aggregator does not change the physics.  The 1 km floor
// matches sad_dynamics.cpp and keeps the expression finite at the origin.
// ---------------------------------------------------------------------------
Vec3 gravity_gradient_torque_b(const DisturbanceInput& u,
                               const GravityGradientDisturbanceParams& p) {
    if (!p.enabled) return Vec3::Zero();

    double rn = u.r_i.norm();
    if (rn < 1e3) rn = 1e3;

    const Vec3 rb = quat_to_dcm(u.q_bi) * u.r_i;
    const double inv_r5 = 1.0 / (rn * rn * rn * rn * rn);
    const double k = 3.0 * u.mu * inv_r5;
    return k * rb.cross(u.inertia * rb);
}

// ---------------------------------------------------------------------------
// Gravity gradient -- simplified onboard model.
//
// Same structural formula as the truth model but evaluated with the filter's
// estimated attitude and a deliberately wrong nominal inertia (scale of the
// true inertia).  The caller must populate u.q_bi with q_hat, u.r_i with the
// onboard orbit-position input, and u.inertia with the wrong nominal inertia.
// No altitude lookup or environmental variation: the position comes from the
// onboard ephemeris/GPS input, not from the filter's own propagation.
// ---------------------------------------------------------------------------
Vec3 gravity_gradient_torque_b_onboard(const DisturbanceInput& u,
                                       const GravityGradientDisturbanceParams& p) {
    if (!p.enabled) return Vec3::Zero();

    double rn = u.r_i.norm();
    if (rn < 1e3) rn = 1e3;

    const Vec3 rb = quat_to_dcm(u.q_bi) * u.r_i;
    const double inv_r5 = 1.0 / (rn * rn * rn * rn * rn);
    const double k = 3.0 * u.mu * inv_r5;
    return k * rb.cross(u.inertia * rb);
}

// ---------------------------------------------------------------------------
// Aerodynamic drag -- cannonball, with an exponential-atmosphere fallback.
//
// The caller can supply a density from NRLMSISE-00 / JB2008 in
// DisturbanceInput::rho; when it is zero the model evaluates
//   rho(h) = rho_ref * exp(-(h - h_ref) / H)
// with the configured fallback (PREFIRE-like values live in
// sad_disturbance_config.h).
// ---------------------------------------------------------------------------
void drag_wrench_b(const DisturbanceInput& u, const DragDisturbanceParams& p,
                   Vec3& force_b, Vec3& torque_b) {
    force_b.setZero();
    torque_b.setZero();
    if (!p.enabled || p.area <= 0.0 || p.cd <= 0.0) return;

    double rho = u.rho;
    if (!(rho > 0.0)) {
        const double h = std::max(0.0, u.r_i.norm() - u.earth_radius);
        rho = p.rho_ref * std::exp(-(h - p.h_ref) / p.scale_height);
    }
    if (!(rho > 0.0)) return;

    Vec3 v_rel = u.v_rel_i;
    if (v_rel.squaredNorm() <= 0.0) {
        // Atmosphere co-rotates with the Earth.
        const Vec3 omega_cross_r(-u.earth_rotation_rate * u.r_i.y(),
                                  u.earth_rotation_rate * u.r_i.x(),
                                  0.0);
        v_rel = u.v_i - omega_cross_r;
    }
    const double v = v_rel.norm();
    if (!(v > 0.0)) return;

    const Vec3 force_i = -0.5 * rho * v * p.cd * p.area * v_rel;
    const Mat3 R_bi = quat_to_dcm(u.q_bi);
    force_b = R_bi * force_i;
    torque_b = p.cp_offset_b.cross(force_b);
}

// ---------------------------------------------------------------------------
// Aerodynamic drag -- simplified onboard model.
//
// Fixed nominal density (no altitude lookup, no exponential atmosphere), the
// filter's estimated attitude for the body-frame rotation, and nominal
// area / drag coefficient.  No centre-of-pressure offset torque (cp_offset_b
// is ignored): the onboard model only contributes a body force whose reaction
// torque about the CoM is neglected.  This is the deliberate simplification:
// the filter does not need the torque, only the force-driven angular
// acceleration through the (wrong) inertia.
// ---------------------------------------------------------------------------
void drag_wrench_b_onboard(const DisturbanceInput& u,
                           const DragDisturbanceParams& p,
                           Vec3& force_b, Vec3& torque_b) {
    force_b.setZero();
    torque_b.setZero();
    if (!p.enabled || p.area <= 0.0 || p.cd <= 0.0) return;

    // Fixed nominal density: no altitude dependence, no atmospheric model.
    const double rho = p.rho_ref;
    if (!(rho > 0.0)) return;

    // Nominal relative velocity: ignore co-rotation and v_rel_i input.
    const Vec3 v_rel = u.v_i;
    const double v = v_rel.norm();
    if (!(v > 0.0)) return;

    const Vec3 force_i = -0.5 * rho * v * p.cd * p.area * v_rel;
    const Mat3 R_bi = quat_to_dcm(u.q_bi);
    force_b = R_bi * force_i;
    // No CoP offset torque: the onboard model neglects the torque arm.
    torque_b.setZero();
}

// ---------------------------------------------------------------------------
// Residual magnetic dipole -- tilted-dipole fallback (IGRF-13 can be injected
// through DisturbanceInput::b_field_i).
//
//   B(r) = B0 (R_E/r)^3 [3 (m . r_hat) r_hat - m]
//   tau  = m_body x B_body
//
// m points along the geomagnetic *south* axis, i.e. opposite the north
// magnetic pole (80.6 N, -72.8 E in the PREFIRE configuration).  The field is
// evaluated in Earth-fixed axes and rotated by GMST into the inertial frame.
// ---------------------------------------------------------------------------
namespace {

double clamp01(double x) {
    return (x < 0.0) ? 0.0 : ((x > 1.0) ? 1.0 : x);
}

Vec3 dipole_field_i(const DisturbanceInput& u, const MagneticDisturbanceParams& p) {
    const double theta = p.gmst0 + u.earth_rotation_rate * u.t;
    const double c = std::cos(theta);
    const double s = std::sin(theta);

    // ECI -> ECEF (rotation by -theta about z).
    const Vec3 r_ecef(c * u.r_i.x() + s * u.r_i.y(),
                     -s * u.r_i.x() + c * u.r_i.y(),
                      u.r_i.z());

    double rn = r_ecef.norm();
    if (rn < u.earth_radius * 1.001) rn = u.earth_radius * 1.001;

    const double lat = p.pole_lat_deg * 3.14159265358979323846 / 180.0;
    const double lon = p.pole_lon_deg * 3.14159265358979323846 / 180.0;
    const Vec3 north(std::cos(lat) * std::cos(lon),
                     std::cos(lat) * std::sin(lon),
                     std::sin(lat));
    const Vec3 m = -north;   // geomagnetic moment points south
    const Vec3 rh = r_ecef / rn;

    const double scale = p.b0 * std::pow(u.earth_radius / rn, 3.0);
    const Vec3 b_ecef = scale * (3.0 * m.dot(rh) * rh - m);

    // ECEF -> ECI (rotation by +theta about z).
    return Vec3(c * b_ecef.x() - s * b_ecef.y(),
                s * b_ecef.x() + c * b_ecef.y(),
                b_ecef.z());
}

} // namespace

void magnetic_torque_b(const DisturbanceInput& u, const MagneticDisturbanceParams& p,
                       Vec3& torque_b) {
    torque_b.setZero();
    if (!p.enabled || p.dipole_b.squaredNorm() <= 0.0) return;

    const Vec3 b_i = (u.b_field_i.squaredNorm() > 0.0)
                         ? u.b_field_i
                         : dipole_field_i(u, p);
    const Vec3 b_b = quat_to_dcm(u.q_bi) * b_i;
    torque_b = p.dipole_b.cross(b_b);
}

// ---------------------------------------------------------------------------
// Residual magnetic dipole -- simplified onboard model.
//
// Uses a fixed nominal magnetic-field vector expressed in body axes
// (u.b_field_i, supplied by the onboard ephemeris or a constant), the
// filter's estimated attitude for the body-frame rotation, and the nominal
// residual dipole.  No tilted-dipole evaluation, no ECEF/ECI rotation:
// the field is taken as given.
// ---------------------------------------------------------------------------
void magnetic_torque_b_onboard(const DisturbanceInput& u,
                               const MagneticDisturbanceParams& p,
                               Vec3& torque_b) {
    torque_b.setZero();
    if (!p.enabled || p.dipole_b.squaredNorm() <= 0.0) return;

    const Vec3 b_b = (u.b_field_i.squaredNorm() > 0.0)
                         ? u.b_field_i
                         : Vec3(2.94e-5, 0.0, 0.0);  // nominal fallback field
    torque_b = p.dipole_b.cross(b_b);
}

// ---------------------------------------------------------------------------
// Third body (Sun/Moon) -- orbit perturbation only.
//
//   a_k = mu_k [ (r_k - r)/|r_k - r|^3 - r_k/|r_k|^3 ]
//   F_b = m * R_bi * sum_k a_k
//
// PREFIRE explicitly lists the torque as none, so this contributor returns a
// force and an exact-zero torque.
// ---------------------------------------------------------------------------
void third_body_wrench_b(const DisturbanceInput& u,
                         const ThirdBodyDisturbanceParams& p,
                         Vec3& force_b, Vec3& torque_b) {
    force_b.setZero();
    torque_b.setZero();
    if (!p.enabled || !(u.mass > 0.0)) return;

    const Mat3 R_bi = quat_to_dcm(u.q_bi);
    Vec3 accel_i = Vec3::Zero();

    auto add_body = [&](const Vec3& r_body, double mu, bool on) {
        if (!on || !(mu > 0.0)) return;
        const double rb = r_body.norm();
        const Vec3 d = r_body - u.r_i;
        const double dn = d.norm();
        if (rb <= 0.0 || dn <= 0.0) return;
        accel_i += mu * (d / (dn * dn * dn) - r_body / (rb * rb * rb));
    };
    add_body(u.r_sun_i, u.mu_sun, p.sun);
    add_body(u.r_moon_i, u.mu_moon, p.moon);

    force_b = u.mass * (R_bi * accel_i);
}

// ---------------------------------------------------------------------------
// Third body (Sun/Moon) -- simplified onboard model.
//
// Same as the complete model: force only, no attitude torque.  The filter's
// process model does not use third-body force (it produces no torque), so the
// onboard version is a no-op for torque.  Kept for interface symmetry.
// ---------------------------------------------------------------------------
void third_body_wrench_b_onboard(const DisturbanceInput& u,
                                 const ThirdBodyDisturbanceParams& p,
                                 Vec3& force_b, Vec3& torque_b) {
    force_b.setZero();
    torque_b.setZero();
    if (!p.enabled || !(u.mass > 0.0)) return;
    // Third body produces no attitude torque in either version; the onboard
    // model returns zero force and zero torque.
}

// ---------------------------------------------------------------------------
// Solar radiation pressure -- cannonball with conical Earth/Moon shadow.
//
//   P     = Phi / c
//   F_i   = P * Cr * A * illumination * s_hat
//   tau_b = cp_offset_b x F_b
//
// The conical shadow factor is 1 outside the penumbra, 0 in the umbra, and
// linear across the penumbra.  The caller can force a shadow through
// DisturbanceInput::eclipse when no Sun ephemeris is available.
// ---------------------------------------------------------------------------
namespace {

double shadow_factor(const Vec3& r_sc, const Vec3& r_body, double r_body_m,
                     const Vec3& r_sun, double r_sun_m) {
    const Vec3 to_sun = r_sun - r_sc;
    const Vec3 to_body = r_body - r_sc;
    const double ds = to_sun.norm();
    const double db = to_body.norm();
    if (!(ds > 0.0) || !(db > 0.0)) return 1.0;

    const double a_sun = std::asin(clamp01(r_sun_m / ds));
    const double a_body = std::asin(clamp01(r_body_m / db));
    const double c = to_sun.dot(to_body) / (ds * db);
    const double angle = std::acos((c < -1.0) ? -1.0 : ((c > 1.0) ? 1.0 : c));

    if (angle >= a_sun + a_body) return 1.0;          // no overlap
    if (a_body >= a_sun && angle <= a_body - a_sun) return 0.0;  // umbra
    if (a_sun > a_body && angle <= a_sun - a_body) {
        // Annular geometry: the occulting disk sits inside the solar disk.
        const double ratio = a_body / a_sun;
        return 1.0 - ratio * ratio;
    }
    const double inner = std::max(0.0, a_body - a_sun);
    const double outer = a_sun + a_body;
    return clamp01((angle - inner) / (outer - inner));
}

} // namespace

void solar_radiation_wrench_b(const DisturbanceInput& u,
                              const SolarRadiationDisturbanceParams& p,
                              Vec3& force_b, Vec3& torque_b) {
    force_b.setZero();
    torque_b.setZero();
    if (!p.enabled || p.area <= 0.0 || p.cr <= 0.0) return;

    Vec3 sun_i = u.r_sun_i - u.r_i;
    double illumination;
    if (u.r_sun_i.squaredNorm() > 0.0) {
        illumination = 1.0;
        if (p.shadow_earth) {
            illumination = std::min(
                illumination,
                shadow_factor(u.r_i, Vec3::Zero(), u.earth_radius,
                              u.r_sun_i, u.sun_radius));
        }
        if (p.shadow_moon && u.r_moon_i.squaredNorm() > 0.0) {
            illumination = std::min(
                illumination,
                shadow_factor(u.r_i, u.r_moon_i, u.moon_radius,
                              u.r_sun_i, u.sun_radius));
        }
    } else {
        sun_i = u.sun_dir_i;
        illumination = u.eclipse ? 0.0 : 1.0;
    }
    if (illumination <= 0.0 || sun_i.squaredNorm() <= 0.0) return;
    sun_i.normalize();

    constexpr double kDefaultSpeedOfLight = 299792458.0;  // [m/s]
    const double flux = (u.solar_flux > 0.0) ? u.solar_flux : p.solar_flux;
    const double c_light = (p.c_light > 0.0) ? p.c_light : kDefaultSpeedOfLight;
    const double pressure = flux / c_light;
    const Vec3 force_i = pressure * p.cr * p.area * illumination * sun_i;
    const Mat3 R_bi = quat_to_dcm(u.q_bi);
    force_b = R_bi * force_i;
    torque_b = p.cp_offset_b.cross(force_b);
}

// ---------------------------------------------------------------------------
// Solar radiation pressure -- simplified onboard model.
//
// Fixed sun direction (orbit-normal or a constant supplied through
// u.sun_dir_i), no Earth/Moon shadow model, the filter's estimated attitude
// for the body-frame rotation, and nominal area / reflectivity.  No
// conical-shadow evaluation: illumination is always 1 unless u.eclipse is set.
// ---------------------------------------------------------------------------
void solar_radiation_wrench_b_onboard(const DisturbanceInput& u,
                                      const SolarRadiationDisturbanceParams& p,
                                      Vec3& force_b, Vec3& torque_b) {
    force_b.setZero();
    torque_b.setZero();
    if (!p.enabled || p.area <= 0.0 || p.cr <= 0.0) return;

    Vec3 sun_i = (u.r_sun_i.squaredNorm() > 0.0)
                     ? (u.r_sun_i - u.r_i)
                     : u.sun_dir_i;
    const double illumination = u.eclipse ? 0.0 : 1.0;
    if (illumination <= 0.0 || sun_i.squaredNorm() <= 0.0) return;
    sun_i.normalize();

    constexpr double kDefaultSpeedOfLight = 299792458.0;  // [m/s]
    const double flux = (u.solar_flux > 0.0) ? u.solar_flux : p.solar_flux;
    const double c_light = (p.c_light > 0.0) ? p.c_light : kDefaultSpeedOfLight;
    const double pressure = flux / c_light;
    const Vec3 force_i = pressure * p.cr * p.area * illumination * sun_i;
    const Mat3 R_bi = quat_to_dcm(u.q_bi);
    force_b = R_bi * force_i;
    // No CoP offset torque: the onboard model neglects the torque arm.
    torque_b.setZero();
}

namespace {

// The contributor table.  Order is the enum order, so the per-source output
// arrays line up with DisturbanceKind without a second mapping.
using Contributor = void (*)(const DisturbanceInput&, const DisturbanceParams&,
                             Vec3&, Vec3&);

void apply_gravity_gradient(const DisturbanceInput& u, const DisturbanceParams& p,
                            Vec3& force_b, Vec3& torque_b) {
    force_b.setZero();
    torque_b = gravity_gradient_torque_b(u, p.gravity_gradient);
}

void apply_drag(const DisturbanceInput& u, const DisturbanceParams& p,
                Vec3& force_b, Vec3& torque_b) {
    if (!p.drag.enabled) {
        force_b.setZero();
        torque_b.setZero();
        return;
    }
    drag_wrench_b(u, p.drag, force_b, torque_b);
}

void apply_magnetic(const DisturbanceInput& u, const DisturbanceParams& p,
                    Vec3& force_b, Vec3& torque_b) {
    force_b.setZero();
    if (!p.magnetic.enabled) {
        torque_b.setZero();
        return;
    }
    magnetic_torque_b(u, p.magnetic, torque_b);
}

void apply_third_body(const DisturbanceInput& u, const DisturbanceParams& p,
                      Vec3& force_b, Vec3& torque_b) {
    if (!p.third_body.enabled) {
        force_b.setZero();
        torque_b.setZero();
        return;
    }
    third_body_wrench_b(u, p.third_body, force_b, torque_b);
}

void apply_solar_radiation(const DisturbanceInput& u, const DisturbanceParams& p,
                           Vec3& force_b, Vec3& torque_b) {
    if (!p.solar_radiation.enabled) {
        force_b.setZero();
        torque_b.setZero();
        return;
    }
    solar_radiation_wrench_b(u, p.solar_radiation, force_b, torque_b);
}

constexpr std::array<Contributor, kDisturbanceCount> kContributors{{
    apply_gravity_gradient,
    apply_drag,
    apply_magnetic,
    apply_third_body,
    apply_solar_radiation,
}};

} // namespace

void disturbance_init(DisturbanceState& s, const DisturbanceParams& p) {
    s.params = p;
    s.t = 0.0;
}

void disturbance_step(const DisturbanceInput& u, DisturbanceState& s,
                      DisturbanceOutput& y, double dt) {
    (void)dt;   // the models are rate-independent; kept for the module contract
    s.t = u.t;

    y.setZero();

    for (int i = 0; i < kDisturbanceCount; ++i) {
        const auto idx = static_cast<std::size_t>(i);
        kContributors[idx](u, s.params, y.force_b_by_source[idx],
                           y.torque_b_by_source[idx]);
        y.force_b  += y.force_b_by_source[idx];
        y.torque_b += y.torque_b_by_source[idx];
    }

    y.applied[static_cast<int>(DisturbanceKind::GravityGradient)] =
        s.params.gravity_gradient.enabled;
    y.applied[static_cast<int>(DisturbanceKind::Drag)] = s.params.drag.enabled;
    y.applied[static_cast<int>(DisturbanceKind::Magnetic)] = s.params.magnetic.enabled;
    y.applied[static_cast<int>(DisturbanceKind::ThirdBody)] = s.params.third_body.enabled;
    y.applied[static_cast<int>(DisturbanceKind::SolarRadiation)] =
        s.params.solar_radiation.enabled;
}

void disturbance_reset(DisturbanceState& s) {
    s.t = 0.0;   // parameters are configuration, not state
}

} // namespace sad
