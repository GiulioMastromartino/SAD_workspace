#include "sad_dispersion.h"

#include <cmath>
#include <random>

namespace sad {

namespace {

// splitmix64: the per-run stream.  Run `run` of seed `seed` gets its own
// stream, so the ensemble is white in the run index and every run is
// reproducible on its own.
inline std::uint64_t splitmix64(std::uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

// A draw from N(0, (E/3)^2) truncated at +/- E.  `E` is the declared 3-sigma
// envelope, so the support of the draw is exactly the declared envelope.
inline double truncated_gauss(std::mt19937_64& rng, double envelope) {
    if (envelope <= 0.0) return 0.0;
    const double sigma = envelope / 3.0;
    std::normal_distribution<double> nd(0.0, sigma);
    for (int i = 0; i < 64; ++i) {
        const double v = nd(rng);
        if (std::fabs(v) <= envelope) return v;
    }
    return 0.0;
}

// The baseline law: uniform on [-E, E].  More mass in the tails than the
// 3-sigma Gaussian, so it is the conservative bracket.
inline double flat_draw(std::mt19937_64& rng, double envelope) {
    if (envelope <= 0.0) return 0.0;
    std::uniform_real_distribution<double> ud(-envelope, envelope);
    return ud(rng);
}

inline double draw(std::mt19937_64& rng, double envelope, bool flat) {
    return flat ? flat_draw(rng, envelope) : truncated_gauss(rng, envelope);
}

} // namespace

void dispersion_draw(const DispersionParams& p, int run,
                     const double nominal_r0[3], const double nominal_v0[3],
                     const double nominal_q0[4], const double nominal_w0[3],
                     int n_thr, DispersionDraw& out) {
    std::mt19937_64 rng(splitmix64((std::uint64_t)p.seed * 0x9E3779B97F4A7C15ULL
                                   + (std::uint64_t)run));

    // The draw order is part of the contract: it is what makes the ensemble
    // reproducible.  Do not reorder these without regenerating the baselines.
    out.mass = 1.0 + draw(rng, p.mass_sigma, p.flat);
    for (int i = 0; i < 3; ++i)
        out.inertia[i] = 1.0 + draw(rng, p.inertia_sigma, p.flat);
    for (int i = 0; i < 3; ++i)
        out.tip[i] = draw(rng, p.tip_sigma, p.flat);
    for (int i = 0; i < 3; ++i)
        out.att_err[i] = draw(rng, p.att_sigma, p.flat);
    for (int i = 0; i < 3; ++i)
        out.r0[i] = nominal_r0[i] + draw(rng, p.disp_r_m, p.flat);
    for (int i = 0; i < 3; ++i)
        out.v0[i] = nominal_v0[i] + draw(rng, p.disp_v_mps, p.flat);
    // The thruster limits and the tracker noise are drawn last, in the same
    // stream.
    for (int i = 0; i < n_thr && i < 12; ++i)
        out.tmax[i] = 1.0 + draw(rng, p.tmax_sigma, p.flat);
    out.st_sigma_mult = 1.0 + draw(rng, p.st_sigma, p.flat);

    // Attitude error: a small rotation applied to the nominal attitude.
    const double a = std::sqrt(out.att_err[0]*out.att_err[0]
                             + out.att_err[1]*out.att_err[1]
                             + out.att_err[2]*out.att_err[2]);
    if (a > 1e-12) {
        const double s = std::sin(a * 0.5) / a;
        const Vec4 qerr(out.att_err[0]*s, out.att_err[1]*s, out.att_err[2]*s,
                        std::cos(a*0.5));
        out.q0[0] = qerr[0]; out.q0[1] = qerr[1];
        out.q0[2] = qerr[2]; out.q0[3] = qerr[3];
    } else {
        out.q0[0] = out.q0[1] = out.q0[2] = 0.0; out.q0[3] = 1.0;
    }
    // Compose with the nominal attitude: q = q_err (x) q_nominal.
    {
        const double n[4] = {nominal_q0[0], nominal_q0[1], nominal_q0[2], nominal_q0[3]};
        const Vec4 qe(out.q0[0], out.q0[1], out.q0[2], out.q0[3]);
        const Vec4 qn(n[0], n[1], n[2], n[3]);
        const Vec4 q = quat_mul(qe, qn);
        const double nrm = std::sqrt(q[0]*q[0] + q[1]*q[1] + q[2]*q[2] + q[3]*q[3]);
        if (nrm > 0.0) {
            out.q0[0] = q[0]/nrm; out.q0[1] = q[1]/nrm;
            out.q0[2] = q[2]/nrm; out.q0[3] = q[3]/nrm;
        }
    }
    for (int i = 0; i < 3; ++i)
        out.w0[i] = nominal_w0[i] + out.tip[i];
}

} // namespace sad
