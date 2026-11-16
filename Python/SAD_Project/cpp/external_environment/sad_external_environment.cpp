#include "sad_external_environment.h"

#include <algorithm>
#include <cmath>
#include <mutex>

// Brodowski's NRLMSISE-00 C reference implementation (public domain).
extern "C" {
#include "nrlmsise00/nrlmsise-00.h"
}

#include "igrf13/igrf13_coeffs.h"

namespace sad {
namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kDeg = kPi / 180.0;

// IGRF uses its own reference radius (6371.2 km), not the WGS84 semi-major
// axis.  Keeping them separate is what makes the synthesis match the official
// IAGA values.
constexpr double kIgrfReferenceRadius = 6371.2e3;

int days_in_year(int year) {
    const bool leap = (year % 4 == 0 && year % 100 != 0) || (year % 400 == 0);
    return leap ? 366 : 365;
}

// Advance (year, doy) by a whole number of days.
void advance_days(int& year, int& doy, int days) {
    while (days > 0) {
        const int len = days_in_year(year);
        const int remaining = len - doy;   // full days still available this year
        if (days <= remaining) { doy += days; return; }
        days -= remaining + 1;
        doy = 1;
        ++year;
    }
    while (days < 0) {
        if (doy + days >= 1) { doy += days; return; }
        days += doy;
        --year;
        doy = days_in_year(year);
    }
}

struct Geodetic {
    double lat_rad = 0.0;
    double lon_rad = 0.0;
    double alt_m   = 0.0;
};

// WGS84 ellipsoid: ECEF -> geodetic latitude / longitude / altitude.
Geodetic ecef_to_geodetic(const Vec3& r, double a, double f) {
    Geodetic g;
    const double e2 = f * (2.0 - f);
    const double x = r.x(), y = r.y(), z = r.z();
    const double p = std::hypot(x, y);
    g.lon_rad = std::atan2(y, x);

    double lat = std::atan2(z, p * (1.0 - e2));
    double alt = 0.0;
    for (int i = 0; i < 6; ++i) {
        const double sl = std::sin(lat);
        const double cl = std::cos(lat);
        const double N = a / std::sqrt(1.0 - e2 * sl * sl);
        if (std::fabs(cl) > 1e-9) {
            alt = p / cl - N;
            lat = std::atan2(z, p * (1.0 - e2 * N / (N + alt)));
        } else {
            alt = std::fabs(z) - N * (1.0 - e2);
            lat = (z >= 0.0) ? 0.5 * kPi : -0.5 * kPi;
        }
    }
    g.lat_rad = lat;
    g.alt_m   = alt;
    return g;
}

// Schmidt semi-normalised associated Legendre functions P_n^m(cos theta) and
// dP_n^m/dtheta, following the recursion in Wertz, "Spacecraft Attitude
// Determination and Control" (as used by ppigrf).
void schmidt_legendre(int nmax, double theta_rad,
                      double P[14][14], double dP[14][14]) {
    for (int n = 0; n <= nmax; ++n) {
        for (int m = 0; m <= nmax; ++m) {
            P[n][m] = 0.0;
            dP[n][m] = 0.0;
        }
    }

    double S[14][14] = {};
    S[0][0] = 1.0;
    P[0][0] = 1.0;

    const double sinth = std::sin(theta_rad);
    const double costh = std::cos(theta_rad);

    for (int n = 1; n <= nmax; ++n) {
        for (int m = 0; m <= n; ++m) {
            if (n == m) {
                P[n][n]  = sinth * P[n - 1][m - 1];
                dP[n][n] = sinth * dP[n - 1][m - 1] + costh * P[n - 1][n - 1];
            } else if (n == 1) {
                P[n][m]  = costh * P[n - 1][m];
                dP[n][m] = costh * dP[n - 1][m] - sinth * P[n - 1][m];
            } else {
                const double Knm = static_cast<double>((n - 1) * (n - 1) - m * m) /
                                   static_cast<double>((2 * n - 1) * (2 * n - 3));
                P[n][m]  = costh * P[n - 1][m] - Knm * P[n - 2][m];
                dP[n][m] = costh * dP[n - 1][m] - sinth * P[n - 1][m]
                           - Knm * dP[n - 2][m];
            }

            if (m == 0) {
                S[n][0] = S[n - 1][0] * (2.0 * n - 1.0) / static_cast<double>(n);
            } else {
                const double factor = (m == 1) ? 2.0 : 1.0;
                S[n][m] = S[n][m - 1] *
                          std::sqrt((n - m + 1.0) * factor / (n + m));
            }
        }
    }

    for (int n = 1; n <= nmax; ++n) {
        for (int m = 0; m <= n; ++m) {
            P[n][m]  *= S[n][m];
            dP[n][m] *= S[n][m];
        }
    }
}

} // namespace

// ---------------------------------------------------------------------------
// NRLMSISE-00
// ---------------------------------------------------------------------------
double nrlmsise00_density(double alt_km, double g_lat_deg, double g_lon_deg,
                          double lst_hours, int doy, double sec,
                          double f107a, double f107, double ap) {
    struct nrlmsise_input in {};
    in.year  = 0;              // ignored by the model
    in.doy   = doy;
    in.sec   = sec;
    in.alt   = alt_km;
    in.g_lat = g_lat_deg;
    in.g_long = g_lon_deg;
    in.lst   = lst_hours;
    in.f107A = f107a;
    in.f107  = f107;
    in.ap    = ap;
    in.ap_a  = nullptr;

    struct nrlmsise_flags flags {};
    flags.switches[0] = 1;     // metres / kilograms -> kg/m^3
    for (int i = 1; i < 24; ++i) flags.switches[i] = 1;

    struct nrlmsise_output out {};

    // The reference implementation keeps its profile in file-scope statics:
    // calls from two batch threads would otherwise race.
    static std::mutex mtx;
    {
        std::lock_guard<std::mutex> lock(mtx);
        gtd7d(&in, &flags, &out);
    }
    return out.d[5];
}

// ---------------------------------------------------------------------------
// IGRF-13
// ---------------------------------------------------------------------------
Vec3 igrf13_field_ecef(double year, const Vec3& r_ecef) {
    const double r = std::max(r_ecef.norm(), 1.0e3);
    const double p = std::hypot(r_ecef.x(), r_ecef.y());
    const double theta = std::atan2(p, r_ecef.z());   // colatitude [rad]
    const double phi   = std::atan2(r_ecef.y(), r_ecef.x()); // east longitude

    // IGRF-13 defines the main field at 2020.0 and the secular variation for
    // 2020-2025.  A mission later than 2025 extrapolates the SV (the point of
    // the model is not to disappear after its last epoch); the caller can set
    // igrf_year explicitly to pin a different epoch.
    double dt = std::clamp(year - 2020.0, 0.0, 10.0);

    double P[14][14], dP[14][14];
    schmidt_legendre(13, theta, P, dP);

    const double ratio = kIgrfReferenceRadius / r;
    const double sinth = std::sin(theta);
    const double inv_sinth = 1.0 / std::max(std::fabs(sinth), 1e-12);

    double Br = 0.0, Btheta = 0.0, Bphi = 0.0;
    for (int n = 1; n <= 13; ++n) {
        const double rn1 = std::pow(ratio, n + 1);
        const double rn2 = rn1 * ratio;
        for (int m = 0; m <= n; ++m) {
            const double g = igrf13::kG[n][m] + dt * igrf13::kSVg[n][m];
            const double h = igrf13::kH[n][m] + dt * igrf13::kSVh[n][m];
            const double mphi = m * phi;
            const double cm = std::cos(mphi);
            const double sm = std::sin(mphi);
            const double gc_hs = g * cm + h * sm;

            Br     += rn2 * (n + 1) * gc_hs * P[n][m];
            Btheta -= rn2 * gc_hs * dP[n][m];
            Bphi   += rn2 * m * (g * sm - h * cm) * P[n][m] * inv_sinth;
        }
    }

    const double ct = std::cos(theta);
    const double st = sinth;
    const double cp = std::cos(phi);
    const double sp = std::sin(phi);

    const Vec3 rhat(st * cp, st * sp, ct);
    const Vec3 thetahat(ct * cp, ct * sp, -st);   // increasing colatitude (south)
    const Vec3 phihat(-sp, cp, 0.0);              // increasing longitude (east)

    const Vec3 b_ecef = Br * rhat + Btheta * thetahat + Bphi * phihat;
    return b_ecef * 1.0e-9;   // nT -> T
}

Vec3 igrf13_field_i(double year, double gmst, const Vec3& r_i) {
    const double c = std::cos(gmst);
    const double s = std::sin(gmst);

    // ECI -> ECEF (rotation by -gmst about z).
    const Vec3 r_ecef(c * r_i.x() + s * r_i.y(),
                      -s * r_i.x() + c * r_i.y(),
                      r_i.z());
    const Vec3 b_ecef = igrf13_field_ecef(year, r_ecef);

    // ECEF -> ECI (rotation by +gmst about z).
    return Vec3(c * b_ecef.x() - s * b_ecef.y(),
                s * b_ecef.x() + c * b_ecef.y(),
                b_ecef.z());
}

// ---------------------------------------------------------------------------
// EnvironmentProvider
// ---------------------------------------------------------------------------
EnvironmentProvider make_nrlmsise_igrf_environment(
    const ExternalEnvironmentParams& p) {
    return [p](DisturbanceInput& u) {
        const double gmst = p.gmst0 + u.earth_rotation_rate * u.t;

        if (p.use_msis) {
            const double c = std::cos(gmst);
            const double s = std::sin(gmst);
            const Vec3 r_ecef(c * u.r_i.x() + s * u.r_i.y(),
                              -s * u.r_i.x() + c * u.r_i.y(),
                              u.r_i.z());

            const Geodetic geo = ecef_to_geodetic(r_ecef, u.earth_radius,
                                                  p.earth_flattening);

            // Kernel clock -> UTC day of year / seconds of day.
            int year = p.epoch_year;
            int doy  = p.epoch_doy;
            const double total = p.epoch_sec + u.t;
            const long long day_offset =
                static_cast<long long>(std::floor(total / 86400.0));
            const double sec = total - 86400.0 * static_cast<double>(day_offset);
            advance_days(year, doy, static_cast<int>(day_offset));

            double lon_deg = geo.lon_rad / kDeg;
            double lst = sec / 3600.0 + lon_deg / 15.0;
            lst = std::fmod(lst, 24.0);
            if (lst < 0.0) lst += 24.0;

            const double alt_km = geo.alt_m / 1.0e3;
            if (alt_km > 0.0 && alt_km < 1000.0) {
                u.rho = nrlmsise00_density(
                    alt_km, geo.lat_rad / kDeg, lon_deg, lst, doy, sec,
                    p.f107a, p.f107, p.ap);
            } else {
                u.rho = 0.0;   // outside the model's validity: fall back
            }
        }

        if (p.use_igrf) {
            u.b_field_i = igrf13_field_i(p.igrf_year, gmst, u.r_i);
        }
    };
}

} // namespace sad
