#pragma once
// sad_external_environment -- native NRLMSISE-00 + IGRF-13 environment.
//
// Two validated, third-party, open-source models are compiled into the kernel:
//
//   * NRLMSISE-00, the C reference implementation by Dominik Brodowski
//     (public domain), itself a port of the NRL / Picone-Hedin-Drob FORTRAN
//     model.  It returns the total mass density, including anomalous oxygen.
//   * IGRF-13, the IAGA V-MOD main-field model for epoch 2020.0 plus the
//     2020-2025 secular-variation model.  The spherical-harmonic synthesis is
//     a C++ port of the algorithm in ppigrf (MIT), fed with the official
//     IAGA coefficient table.
//
// The module exposes the two models as plain functions (unit-testable against
// the published reference values) and as a single EnvironmentProvider that the
// plant calls once per control interval:
//
//     ExternalEnvironmentParams p;
//     p.enabled = true;
//     ...
//     sim.set_environment_provider(make_nrlmsise_igrf_environment(p));
//
// Because it is a C++ provider, a 1000-case Monte Carlo keeps running inside
// the kernel: there is no per-step Python callback and no GIL round-trip.

#include "sad_types.h"
#include "sad_disturbance.h"

namespace sad {

// Configuration of the two models and of the epoch that maps the kernel clock
// (t = 0 at launch) onto UTC.
struct ExternalEnvironmentParams {
    bool enabled = false;

    // ---- mission epoch -----------------------------------------------------
    // t = 0 in the kernel is epoch_year / epoch_doy at epoch_sec UTC.  The
    // NRLMSISE-00 input needs the day of year and the seconds of day, and the
    // Earth rotation angle is advanced from gmst0.
    int    epoch_year = 2026;
    int    epoch_doy  = 1;        // 1..366
    double epoch_sec  = 0.0;      // seconds of day at t = 0 [s]
    double gmst0       = 0.0;     // Greenwich mean sidereal time at t = 0 [rad]

    // ---- NRLMSISE-00 drivers ----------------------------------------------
    bool   use_msis = true;
    double f107      = 150.0;     // daily F10.7 flux, previous day [sfu]
    double f107a     = 150.0;     // 81-day centred average of F10.7 [sfu]
    double ap        = 4.0;       // daily geomagnetic index [-]

    // ---- IGRF-13 ----------------------------------------------------------
    bool   use_igrf  = true;
    double igrf_year = 2026.0;    // decimal year for the secular variation

    // ---- geodetic conversion ---------------------------------------------
    double earth_flattening = 1.0 / 298.257223563;  // WGS84
};

// NRLMSISE-00 total mass density [kg/m^3], including anomalous oxygen.
//
//   alt_km     geodetic altitude [km]
//   g_lat_deg  geodetic latitude [deg], north positive
//   g_lon_deg  geodetic longitude [deg], east positive
//   lst_hours  local apparent solar time [h]
//   doy        day of year [1..366]
//   sec        seconds of day, UT [s]
//
// The model carries process-wide scratch state, so the call is serialised by
// an internal mutex; that is safe but not re-entrant-free, hence the legend.
double nrlmsise00_density(double alt_km, double g_lat_deg, double g_lon_deg,
                          double lst_hours, int doy, double sec,
                          double f107a, double f107, double ap);

// IGRF-13 magnetic field in Earth-fixed axes [T].
// r_ecef is the geocentric position [m]; year is a decimal year (the 2020.0
// main field is advanced with the 2020-2025 secular variation).
Vec3 igrf13_field_ecef(double year, const Vec3& r_ecef);

// IGRF-13 magnetic field rotated to the inertial frame [T].  gmst is the
// Greenwich mean sidereal time [rad] at the sampling time.
Vec3 igrf13_field_i(double year, double gmst, const Vec3& r_i);

// Build the provider installed on a SingleRun.  It reads u.t and u.r_i,
// converts to geodetic/ECEF coordinates and override u.rho and u.b_field_i.
EnvironmentProvider make_nrlmsise_igrf_environment(
    const ExternalEnvironmentParams& p);

} // namespace sad
