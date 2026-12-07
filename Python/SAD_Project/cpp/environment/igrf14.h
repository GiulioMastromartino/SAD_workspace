#pragma once
#include "sad_types.h"

namespace sad {

// ---------------------------------------------------------------------------
// IGRF-14 reference field (optional Fortran module, cpp/environment/IGRF14.f).
//
// igrf14_syn wraps the IAGA/BGS subroutine exactly as published:
//   isv   0 = main field, 1 = secular variation
//   year  decimal year (1900..2030)
//   itype 1 = geodetic (alt in km above the WGS84 spheroid)
//         2 = geocentric (alt = distance from the Earth centre in km)
//   colat geocentric colatitude [deg]
//   elong east longitude [deg]
// The returned components are NED in nT: north, east, down, total.
// ---------------------------------------------------------------------------
struct Igrf14Ned {
    double north_nt = 0.0;
    double east_nt = 0.0;
    double down_nt = 0.0;
    double total_nt = 0.0;
};

Igrf14Ned igrf14_syn(int isv, double year, int itype, double alt,
                     double colat_deg, double elong_deg);

// Same field as an Earth-fixed vector in tesla, evaluated geocentrically at
// r_ecef.  This is the form that compares directly with the disturbance
// module's dipole field and feeds the magnetic-torque model.
Vec3 igrf14_field_ecef(double year, const Vec3& r_ecef);

} // namespace sad