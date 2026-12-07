#include "igrf14.h"

#include <algorithm>
#include <cmath>

// The IAGA/BGS IGRF-14 synthesis routine (IGRF14.f) is fixed-form Fortran.
// gfortran name-mangles a lowercase subroutine with a trailing underscore.
extern "C" {
void igrf14syn_(const int* isv, const double* date, const int* itype,
                const double* alt, const double* colat, const double* elong,
                double* x, double* y, double* z, double* f);
}

namespace sad {
namespace {
constexpr double kPi = 3.14159265358979323846;
}

Igrf14Ned igrf14_syn(int isv, double year, int itype, double alt,
                     double colat_deg, double elong_deg) {
    Igrf14Ned o;
    int isv_i = isv;
    int itype_i = itype;
    double date = year;
    double alt_km = alt;
    double colat = colat_deg;
    double elong = elong_deg;
    igrf14syn_(&isv_i, &date, &itype_i, &alt_km, &colat, &elong,
               &o.north_nt, &o.east_nt, &o.down_nt, &o.total_nt);
    return o;
}

Vec3 igrf14_field_ecef(double year, const Vec3& r_ecef) {
    const double r_km = std::max(r_ecef.norm(), 1.0) / 1000.0;
    const double p = std::hypot(r_ecef.x(), r_ecef.y());
    const double theta = std::atan2(p, r_ecef.z());   // geocentric colatitude
    const double phi = std::atan2(r_ecef.y(), r_ecef.x());

    const Igrf14Ned n = igrf14_syn(0, year, 2, r_km,
                                   theta * 180.0 / kPi,
                                   phi * 180.0 / kPi);

    // Local geocentric basis.  thetahat points toward increasing colatitude
    // (south), so the IGRF north component is -thetahat; down is -rhat.
    const double st = std::sin(theta);
    const double ct = std::cos(theta);
    const double cp = std::cos(phi);
    const double sp = std::sin(phi);
    const Vec3 rhat(st * cp, st * sp, ct);
    const Vec3 thetahat(ct * cp, ct * sp, -st);
    const Vec3 phihat(-sp, cp, 0.0);

    const Vec3 b_ecef = n.north_nt * (-thetahat) +
                        n.east_nt * phihat +
                        n.down_nt * (-rhat);
    return b_ecef * 1.0e-9;   // nT -> T
}

} // namespace sad