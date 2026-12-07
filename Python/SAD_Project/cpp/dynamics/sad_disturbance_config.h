#pragma once
// PREFIRE-like 6U reference configuration for the five disturbance sources.
//
// This is the single source of truth for the disturbance case: orbit,
// spacecraft geometry, environment fallbacks and the five DisturbanceParams.
// Nothing in sad_disturbance.cpp hard-codes a PREFIRE number; changing this
// file changes the whole budget.
//
// Sources are the ones requested for the comparison:
//   gravity gradient, aerodynamic drag, magnetic dipole, third body, SRP.
//
// The models are deliberately first-order and self-contained:
//   * drag: cannonball, exponential atmosphere at 520 km (MSISE/JB2008 can
//     override through DisturbanceInput::rho, normally via the live
//     EnvironmentProvider in sad_disturbance.h)
//   * magnetic: tilted dipole (IGRF-13 can override through b_field_i)
//   * third body: analytic Sun/Moon positions, tidal force only
//   * SRP: cannonball, conical Earth/Moon shadow
//
// Reference values supplied with the case are kept in `reference` below and
// are used by the unit tests as order-of-magnitude checks.
//
// Caveat: the optional embedded Heyoka track propagator still carries its own
// gravity-gradient term and does not consume this budget.  Keep
// BatchParams::track_embedded = false when exercising the other four sources.

#include "sad_disturbance.h"

#include <cmath>

namespace sad {
namespace prefire {

// ---------------------------------------------------------------------------
// Orbit -- PREFIRE-like sun-synchronous reference
// ---------------------------------------------------------------------------
constexpr double MU_EARTH_M3_S2   = 3.986004418e14;
constexpr double R_EARTH_M        = 6378.137e3;
constexpr double ALTITUDE_M       = 520e3;
constexpr double R_ORBIT_M        = R_EARTH_M + ALTITUDE_M;
constexpr double INCLINATION_DEG  = 97.5;
constexpr double ECCENTRICITY     = 0.0013;
constexpr double PERIOD_S         = 95.0 * 60.0;
constexpr double SPEED_M_S        = 7602.0;

// Catalog TLE supplied with the case.  The analytic fallback does not parse it;
// it is kept here so the reference orbit has a single provenance.
constexpr const char* TLE_L1 =
    "1 59881U 24099A   26200.16478541  .00001769  00000+0  82096-4 0  9992";
constexpr const char* TLE_L2 =
    "2 59881  97.4053  55.8295 0013758  93.4945 266.7864 15.21261132118994";

// ---------------------------------------------------------------------------
// Spacecraft -- 6U envelope, z long axis
// ---------------------------------------------------------------------------
constexpr double MASS_KG = 14.0;
constexpr double BOX_X_M = 0.100;
constexpr double BOX_Y_M = 0.2263;
constexpr double BOX_Z_M = 0.366;
constexpr double IXX_KGM2 = 0.218;
constexpr double IYY_KGM2 = 0.166;
constexpr double IZZ_KGM2 = 0.082;

// Thruster truth model (the ideal 12-jet geometry remains the allocator's
// reference).  The misalignment is drawn once per run; the 2% thrust noise is
// drawn every command.
constexpr double THRUST_SIGMA_REL            = 0.02;
constexpr double THRUST_SCALE_SIGMA_REL      = 0.02;
constexpr double THRUST_MISALIGN_SIGMA_DEG   = 0.5;

// ---------------------------------------------------------------------------
// Atmosphere / drag
// ---------------------------------------------------------------------------
constexpr double DRAG_CD          = 2.2;
constexpr double DRAG_AREA_M2     = 0.050;
constexpr double DRAG_CP_OFFSET_M = 0.020;
constexpr double BALLISTIC_COEFF_KG_M2 =
    MASS_KG / (DRAG_CD * DRAG_AREA_M2);          // 14 / (Cd A) = 127.3
constexpr double RHO_SOLAR_MIN    = 6.0e-14;   // [kg/m^3]
constexpr double RHO_MODERATE     = 2.5e-13;   // [kg/m^3]  <-- selected
constexpr double RHO_SOLAR_MAX    = 1.2e-12;   // [kg/m^3]
constexpr double ATMOS_SCALE_HEIGHT_M = 60e3;  // exponential fallback

// ---------------------------------------------------------------------------
// Magnetic field / residual dipole
// ---------------------------------------------------------------------------
constexpr double B0_T              = 2.94e-5;   // equatorial surface field
constexpr double POLE_LAT_DEG      = 80.6;
constexpr double POLE_LON_DEG      = -72.8;
constexpr double OMEGA_EARTH_RAD_S = 7.2921150e-5;

// Residual dipole: target |m| = 0.028 A m^2, keeping the direction of the
// InnoCube 3U measured vector (-0.459, -0.024, 0.069) A m^2.
// The vector is scaled by 0.028 / |v| = 0.0602439; the 3U->6U 1.4 factor is
// kept for reference but is not applied.
constexpr double DIPOLE_TARGET_AM2 = 0.028;
constexpr double DIPOLE_B_X = -0.02765194895138375;
constexpr double DIPOLE_B_Y = -0.001445853539941634;
constexpr double DIPOLE_B_Z =  0.004156828927332198;
constexpr double DIPOLE_3U_TO_6U = 1.4;         // reference only, not applied

// ---------------------------------------------------------------------------
// Third body
// ---------------------------------------------------------------------------
constexpr double MU_SUN_M3_S2   = 1.32712440018e20;
constexpr double MU_MOON_M3_S2  = 4.9028e12;
constexpr double MOON_DISTANCE_M = 384400e3;
constexpr double MOON_PERIOD_S   = 27.321661 * 86400.0;
constexpr double MOON_INC_DEG    = 5.145;
constexpr double MOON_PHASE0_RAD = 0.0;
constexpr double SUN_TIDAL_ACCEL_M_S2  = 5.5e-7;  // reference maximum
constexpr double MOON_TIDAL_ACCEL_M_S2 = 1.2e-6;  // reference maximum

// ---------------------------------------------------------------------------
// Solar radiation
// ---------------------------------------------------------------------------
constexpr double SOLAR_FLUX_W_M2 = 1367.0;
constexpr double SRP_CR          = 1.6;
constexpr double SRP_AREA_M2     = 0.050;
constexpr double SRP_CP_OFFSET_M = 0.020;
constexpr double C_LIGHT_M_S     = 299792458.0;
constexpr double SRP_PRESSURE_PA = SOLAR_FLUX_W_M2 / C_LIGHT_M_S; // 4.56e-6
constexpr double SUN_RADIUS_M    = 696.0e6;
constexpr double MOON_RADIUS_M   = 1.7374e6;

// Gravity-gradient scale 3 mu / (2 R^3) at the reference orbit.
constexpr double GG_K_S2 =
    3.0 * MU_EARTH_M3_S2 / (2.0 * R_ORBIT_M * R_ORBIT_M * R_ORBIT_M);

// ---------------------------------------------------------------------------
// Reference magnitudes from the case definition (validation targets)
// ---------------------------------------------------------------------------
namespace reference {
constexpr double DRAG_TORQUE_NOMINAL_NM = 1.6e-8;
constexpr double DRAG_TORQUE_RANGE_LO_NM = 1.4e-9;
constexpr double DRAG_TORQUE_RANGE_HI_NM = 3.2e-7;
constexpr double MAG_TORQUE_AT_046_AM2_NM = 2.1e-5;
constexpr double MAG_TORQUE_AT_005_AM2_NM = 2.3e-6;
constexpr double SRP_TORQUE_NOMINAL_LO_NM = 5.0e-9;
constexpr double SRP_TORQUE_NOMINAL_HI_NM = 1.2e-8;
constexpr double SRP_TORQUE_RANGE_LO_NM = 2.7e-9;
constexpr double SRP_TORQUE_RANGE_HI_NM = 3.0e-8;
constexpr double GG_TORQUE_45DEG_NM = 2.5e-7;
} // namespace reference

// ---------------------------------------------------------------------------
// The five-source budget.
// ---------------------------------------------------------------------------
enum class SolarActivity {
    SolarMin = 0,
    Moderate = 1,
    SolarMax = 2,
};

inline double density_for(SolarActivity activity) {
    switch (activity) {
        case SolarActivity::SolarMin: return RHO_SOLAR_MIN;
        case SolarActivity::Moderate: return RHO_MODERATE;
        case SolarActivity::SolarMax: return RHO_SOLAR_MAX;
    }
    return RHO_MODERATE;
}

inline DisturbanceParams disturbance_params(
    SolarActivity activity = SolarActivity::Moderate) {
    DisturbanceParams p;

    p.gravity_gradient.enabled = true;

    p.drag.enabled       = true;
    p.drag.area          = DRAG_AREA_M2;
    p.drag.cd            = DRAG_CD;
    p.drag.cp_offset_b   = Vec3(DRAG_CP_OFFSET_M, 0.0, 0.0);
    p.drag.rho_ref       = density_for(activity);
    p.drag.h_ref         = ALTITUDE_M;
    p.drag.scale_height  = ATMOS_SCALE_HEIGHT_M;

    p.magnetic.enabled       = true;
    p.magnetic.dipole_b      = Vec3(DIPOLE_B_X, DIPOLE_B_Y, DIPOLE_B_Z);
    p.magnetic.b0            = B0_T;
    p.magnetic.pole_lat_deg  = POLE_LAT_DEG;
    p.magnetic.pole_lon_deg  = POLE_LON_DEG;
    p.magnetic.gmst0         = 0.0;

    p.third_body.enabled = true;
    p.third_body.sun     = true;
    p.third_body.moon    = true;

    p.solar_radiation.enabled      = true;
    p.solar_radiation.area         = SRP_AREA_M2;
    p.solar_radiation.cr           = SRP_CR;
    p.solar_radiation.cp_offset_b  = Vec3(SRP_CP_OFFSET_M, 0.0, 0.0);
    p.solar_radiation.solar_flux   = SOLAR_FLUX_W_M2;
    p.solar_radiation.c_light      = C_LIGHT_M_S;
    p.solar_radiation.shadow_earth = true;
    p.solar_radiation.shadow_moon  = true;

    return p;
}

// Low-precision geocentric Moon position for the third-body force and the
// lunar shadow.  It is a circular, inclined orbit, not DE430/DE440; an
// external ephemeris can be injected through DisturbanceInput::r_moon_i.
inline Vec3 moon_position_i(double t) {
    constexpr double pi = 3.14159265358979323846;
    const double inc = MOON_INC_DEG * pi / 180.0;
    const double ang = 2.0 * pi * t / MOON_PERIOD_S + MOON_PHASE0_RAD;
    return Vec3(MOON_DISTANCE_M * std::cos(ang),
                MOON_DISTANCE_M * std::sin(ang) * std::cos(inc),
                MOON_DISTANCE_M * std::sin(ang) * std::sin(inc));
}

// Put the shared environment constants into the module input.  Keeping this
// mapping here means the PREFIRE file is the only place these values live.
inline void apply_environment(DisturbanceInput& u) {
    u.earth_radius         = R_EARTH_M;
    u.earth_rotation_rate  = OMEGA_EARTH_RAD_S;
    u.mu_sun               = MU_SUN_M3_S2;
    u.mu_moon              = MU_MOON_M3_S2;
    u.sun_radius           = SUN_RADIUS_M;
    u.moon_radius          = MOON_RADIUS_M;
}

} // namespace prefire
} // namespace sad
