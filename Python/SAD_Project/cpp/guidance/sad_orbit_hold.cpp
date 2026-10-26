#include "sad_orbit_hold.h"

#include <cmath>

namespace sad {

void orbit_hold_step(const OrbitHoldParams& p, const OrbitHoldInput& in, OrbitHoldOutput& out) {
    out.accel = Vec3::Zero();
    out.active = false;
    out.radial_err = 0.0;
    out.radial_rate = 0.0;
    out.a_err = 0.0;
    if (!p.enabled) return;

    const double rn = in.r.norm();
    const double vn = in.v.norm();
    if (!(rn > 1.0) || !(vn > 1.0)) return;   // not a usable state

    const double r_ref = (p.r_ref > 0.0) ? p.r_ref : rn;

    // radial error and rate
    const double x = rn - r_ref;
    const double xd = in.r.dot(in.v) / rn;
    out.radial_err = x;
    out.radial_rate = xd;

    // osculating semi-major axis (vis-viva), and the energy error
    const double inv_a = 2.0 / rn - vn * vn / in.mu;
    double a = 0.0;
    if (inv_a > 0.0) a = 1.0 / inv_a;
    const double da = a - r_ref;
    out.a_err = da;

    // unit vectors
    const Vec3 rhat = in.r / rn;
    const Vec3 vhat = in.v / vn;

    // Energy servo: a positive energy error means the orbit is too large, so
    // the burn has to be retrograde.  It only runs outside the deadband.
    double a_along = 0.0;
    if (p.k_a > 0.0 && std::fabs(da) > p.a_deadband) {
        a_along = -p.k_a * da;
    }

    // Radial servo: damps the excursion, but only outside the deadband (a
    // continuous radial thrust would burn propellant for nothing).
    double a_rad = 0.0;
    if (p.k_x > 0.0 || p.k_xd > 0.0) {
        if (std::fabs(x) > p.deadband) {
            a_rad = -(p.k_x * x + p.k_xd * xd);
        }
    }

    Vec3 acc = a_along * vhat + a_rad * rhat;

    // saturation
    const double mag = acc.norm();
    if (mag > p.max_accel && mag > 0.0) {
        acc *= (p.max_accel / mag);
    }
    out.accel = acc;
    out.active = (acc.norm() > 0.0);
}

} // namespace sad
