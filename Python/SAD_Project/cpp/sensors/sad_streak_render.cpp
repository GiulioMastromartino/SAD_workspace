#include "sad_streak_render.h"
#include "sad_sensor_catalogue_startracker.h"
#include "sad_streak_model.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

namespace sad {
namespace {

constexpr double kSqrt2 = 1.41421356237309504880;
constexpr double kSqrt3 = 1.73205080756887729353;

inline std::uint64_t splitmix64(std::uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

inline double uniform01(std::uint64_t h) {
    return static_cast<double>(h >> 11) * (1.0 / 9007199254740992.0);
}

// Deterministic fixed-pattern sample in [-a, a] with std = sigma.
inline double fixed_pattern(std::uint64_t h, double sigma) {
    return (uniform01(h) - 0.5) * 2.0 * kSqrt3 * sigma;
}

// Integral of N(x; mu, sigma) over pixel centres lo..lo+n-1, each pixel
// covering [centre-0.5, centre+0.5].  Pixel integration adds 1/12 px^2 to the
// second moment; the analytic model uses the optical PSF only and the
// validator removes the box term.
void gauss_pix_1d(int lo, int n, double mu, double sigma, std::vector<double>& out) {
    out.resize(static_cast<std::size_t>(n));
    if (sigma <= 0.0) {
        std::fill(out.begin(), out.end(), 0.0);
        int k = static_cast<int>(std::llround(mu)) - lo;
        if (k >= 0 && k < n) out[static_cast<std::size_t>(k)] = 1.0;
        return;
    }
    const double c = 1.0 / (kSqrt2 * sigma);
    for (int i = 0; i < n; ++i) {
        const double x = static_cast<double>(lo + i);
        const double hi = 0.5 * (1.0 + std::erf((x + 0.5 - mu) * c));
        const double lo_v = 0.5 * (1.0 + std::erf((x - 0.5 - mu) * c));
        out[static_cast<std::size_t>(i)] = hi - lo_v;
    }
}

inline Vec3 uv_to_dir(double u, double v, double ifov, int n_pix) {
    const double tx = (u - 0.5 * n_pix) * ifov;
    const double ty = (v - 0.5 * n_pix) * ifov;
    Vec3 d(std::tan(tx), std::tan(ty), 1.0);
    return d.normalized();
}

struct PatchCentroid {
    bool valid = false;
    double u = 0.0, v = 0.0;
    double sig_along = 0.0, sig_cross = 0.0;
    double peak = 0.0;
};

} // namespace

Vec4 streak_solve_attitude(const std::vector<double>& cent_u,
                           const std::vector<double>& cent_v,
                           const std::vector<int>& cat_idx,
                           const std::vector<Vec3>& cat,
                           double ifov, int n_pix,
                           const std::vector<int>& mask,
                           int* n_used) {
    std::vector<Vec3> s, v;
    const std::size_t n = cent_u.size();
    s.reserve(n);
    v.reserve(n);
    for (std::size_t i = 0; i < n; ++i) {
        if (!std::isfinite(cent_u[i]) || !std::isfinite(cent_v[i])) continue;
        if (!mask.empty() && (i >= mask.size() || !mask[i])) continue;
        if (i >= cat_idx.size()) continue;
        const int ci = cat_idx[i];
        if (ci < 0 || static_cast<std::size_t>(ci) >= cat.size()) continue;
        s.push_back(uv_to_dir(cent_u[i], cent_v[i], ifov, n_pix));
        v.push_back(cat[static_cast<std::size_t>(ci)]);
    }
    if (n_used) *n_used = static_cast<int>(s.size());
    if (s.size() < 3) return Vec4(0, 0, 0, 1);
    return wahba_quat(s, v);
}

StreakRenderResult streak_render_frame(const StreakRenderParams& p,
                                       const Vec4& q_true,
                                       double omega_x, double omega_y,
                                       double cant_deg, double azim_deg) {
    StreakRenderResult out;
    const int n_pix = std::max(1, p.n_pix);
    const double fov_half = p.fov_half;
    const double ifov = p.ifov;
    const double psf = p.psf_sigma_px;
    const unsigned seed = p.cat_seed;

    const std::vector<Vec3> cat = catalogue_generate(p.n_cat, seed);
    const Mat3 A_BN = quat_to_dcm(quat_normalize(q_true));
    const Mat3 A_SB = catalogue_ASB_from_angles(cant_deg, azim_deg);
    const Mat3 A_SN = A_SB * A_BN;
    const Vec3 b_N = A_SN.row(2).transpose();
    const double cos_fov = std::cos(fov_half);

    std::vector<int> idx;
    idx.reserve(static_cast<std::size_t>(std::max(1, p.n_max)));
    for (std::size_t i = 0; i < cat.size(); ++i) {
        if (b_N.dot(cat[i]) > cos_fov) {
            idx.push_back(static_cast<int>(i));
            if (static_cast<int>(idx.size()) >= p.n_max) break;
        }
    }
    const int n_st = static_cast<int>(idx.size());
    out.n_st = n_st;
    out.cat_idx = idx;
    out.star_dir_s.resize(static_cast<std::size_t>(n_st));
    out.stars.resize(static_cast<std::size_t>(n_st));

    const double wmag = std::hypot(omega_x, omega_y);
    const double L = (ifov > 0.0 && p.t_exp > 0.0) ? wmag * p.t_exp / ifov : 0.0;
    out.L_px = L;
    double sdx = 1.0, sdy = 0.0;
    if (wmag > 0.0) { sdx = omega_x / wmag; sdy = omega_y / wmag; }

    const int n_sub = (L <= 1e-9)
        ? 1 : std::max(std::max(1, p.n_sub_min),
                       static_cast<int>(std::ceil(L / 0.5)));
    const double pad = std::max(6.0, 5.0 * psf + 2.0);
    const double flux = (p.noise) ? p.flux_e : 1.0;
    const double amp = flux / static_cast<double>(n_sub);

    if (p.full_image) {
        out.has_image = true;
        out.image_w = n_pix;
        out.image_h = n_pix;
        out.image.assign(static_cast<std::size_t>(n_pix) *
                             static_cast<std::size_t>(n_pix), 0.0);
    }

    // catalogue temporal noise per star (computed once: same rate for all)
    double cat_sigma_px = 0.0;
    if (p.catalogue_noise) {
        StreakModelParams bands;
        bands.rate_lo = 0.008726646259971648;
        bands.rate_mid = 0.026179938779914945;
        bands.sig3_low = 8.241839770070359e-06;
        bands.sig3_mid = 2.424164976923453e-05;
        bands.sig3_high = 8.726578269733577e-05;
        const double sig_geom = p.catalogue_streak_noise
            ? streak_sigma_geom_rad(L, psf, ifov) : 0.0;
        const double sig_rad = streak_catalogue_per_star_sigma(
            wmag, static_cast<double>(p.n_cat), fov_half,
            p.catalogue_sigma_static, sig_geom, bands);
        cat_sigma_px = (ifov > 0.0) ? sig_rad / ifov : 0.0;
    }

    std::mt19937_64 rng(p.noise_seed);
    std::normal_distribution<double> nd01(0.0, 1.0);

    std::vector<double> gx, gy;
    for (int k = 0; k < n_st; ++k) {
        const Vec3 v_s = A_SN * cat[static_cast<std::size_t>(idx[k])];
        const double cu0 = 0.5 * n_pix + std::atan2(v_s[0], v_s[2]) / ifov;
        const double cv0 = 0.5 * n_pix + std::atan2(v_s[1], v_s[2]) / ifov;
        out.star_dir_s[static_cast<std::size_t>(k)] = v_s.normalized();

        const double half = 0.5 * L + pad;
        const int u0 = static_cast<int>(std::floor(cu0 - half));
        const int v0 = static_cast<int>(std::floor(cv0 - half));
        const int nu = static_cast<int>(std::ceil(cu0 + half)) - u0 + 1;
        const int nv = static_cast<int>(std::ceil(cv0 + half)) - v0 + 1;
        std::vector<double> patch(static_cast<std::size_t>(nu) *
                                      static_cast<std::size_t>(nv), 0.0);

        for (int s = 0; s < n_sub; ++s) {
            const double off = (L <= 1e-9)
                ? 0.0
                : (static_cast<double>(s) + 0.5 - 0.5 * n_sub) * (L / n_sub);
            const double mu_u = cu0 + off * sdx;
            const double mu_v = cv0 + off * sdy;
            gauss_pix_1d(u0, nu, mu_u, psf, gx);
            gauss_pix_1d(v0, nv, mu_v, psf, gy);
            for (int iv = 0; iv < nv; ++iv) {
                const double ay = amp * gy[static_cast<std::size_t>(iv)];
                double* row = &patch[static_cast<std::size_t>(iv) * nu];
                for (int iu = 0; iu < nu; ++iu)
                    row[iu] += ay * gx[static_cast<std::size_t>(iu)];
            }
        }

        // ---- detector noise, after the streak --------------------------
        if (p.noise) {
            std::poisson_distribution<long long> poisson;
            for (int iv = 0; iv < nv; ++iv) {
                const int yy = v0 + iv;
                for (int iu = 0; iu < nu; ++iu) {
                    const int xx = u0 + iu;
                    double& val = patch[static_cast<std::size_t>(iv) * nu + iu];
                    const double lam = std::max(0.0, val + p.dark_e +
                                                       p.background_e);
                    val = static_cast<double>(poisson(rng,
                        std::poisson_distribution<long long>::param_type(
                            static_cast<double>(lam))));
                    val += nd01(rng) * p.read_e;
                    if (p.fixed_pattern_e > 0.0) {
                        const std::uint64_t h = splitmix64(
                            (static_cast<std::uint64_t>(static_cast<std::uint32_t>(xx))
                             * 0x9E3779B97F4A7C15ULL) ^
                            (static_cast<std::uint64_t>(static_cast<std::uint32_t>(yy))
                             * 0xC2B2AE3D27D4EB4FULL) ^
                            static_cast<std::uint64_t>(p.noise_seed));
                        val += fixed_pattern(h, p.fixed_pattern_e);
                    }
                }
            }
        }

        // ---- compose the full image ------------------------------------
        if (p.full_image) {
            for (int iv = 0; iv < nv; ++iv) {
                const int yy = v0 + iv;
                if (yy < 0 || yy >= n_pix) continue;
                for (int iu = 0; iu < nu; ++iu) {
                    const int xx = u0 + iu;
                    if (xx < 0 || xx >= n_pix) continue;
                    out.image[static_cast<std::size_t>(yy) * n_pix + xx] +=
                        patch[static_cast<std::size_t>(iv) * nu + iu];
                }
            }
        }

        // ---- centroid and second moments -------------------------------
        double sum = 0.0, su = 0.0, sv = 0.0, peak = 0.0;
        const double bias = p.dark_e + p.background_e;
        const double thr = p.noise ? 3.0 * p.read_e : 0.0;
        std::vector<double> src(static_cast<std::size_t>(nu) *
                                    static_cast<std::size_t>(nv), 0.0);
        for (int iv = 0; iv < nv; ++iv) {
            for (int iu = 0; iu < nu; ++iu) {
                double val = patch[static_cast<std::size_t>(iv) * nu + iu];
                if (p.noise) val -= bias;
                if (val <= thr) val = 0.0;
                src[static_cast<std::size_t>(iv) * nu + iu] = val;
                if (val > 0.0) {
                    sum += val;
                    su += val * static_cast<double>(u0 + iu);
                    sv += val * static_cast<double>(v0 + iv);
                }
                peak = std::max(peak, patch[static_cast<std::size_t>(iv) * nu + iu]);
            }
        }

        StreakStarOut& st = out.stars[static_cast<std::size_t>(k)];
        st.truth_u = cu0;
        st.truth_v = cv0;
        st.peak = peak;
        if (sum > 0.0) {
            const double cu = su / sum;
            const double cv = sv / sum;
            double va = 0.0, vc = 0.0;
            for (int iv = 0; iv < nv; ++iv) {
                for (int iu = 0; iu < nu; ++iu) {
                    const double val = src[static_cast<std::size_t>(iv) * nu + iu];
                    if (val <= 0.0) continue;
                    const double dx = static_cast<double>(u0 + iu) - cu;
                    const double dy = static_cast<double>(v0 + iv) - cv;
                    const double along = dx * sdx + dy * sdy;
                    const double cross = -dx * sdy + dy * sdx;
                    va += val * along * along;
                    vc += val * cross * cross;
                }
            }
            st.valid = true;
            st.cent_u = cu;
            st.cent_v = cv;
            st.sigma_along_px = std::sqrt(std::max(0.0, va / sum));
            st.sigma_cross_px = std::sqrt(std::max(0.0, vc / sum));
            if (cat_sigma_px > 0.0) {
                st.cent_u += nd01(rng) * cat_sigma_px;
                st.cent_v += nd01(rng) * cat_sigma_px;
            }
            if (p.extra_centroid_sigma_px > 0.0) {
                st.cent_u += nd01(rng) * p.extra_centroid_sigma_px;
                st.cent_v += nd01(rng) * p.extra_centroid_sigma_px;
            }
        }
    }

    // ---- attitude solve -----------------------------------------------
    std::vector<double> cent_u(static_cast<std::size_t>(n_st));
    std::vector<double> cent_v(static_cast<std::size_t>(n_st));
    for (int k = 0; k < n_st; ++k) {
        const StreakStarOut& st = out.stars[static_cast<std::size_t>(k)];
        cent_u[static_cast<std::size_t>(k)] = st.valid ? st.cent_u : std::nan("");
        cent_v[static_cast<std::size_t>(k)] = st.valid ? st.cent_v : std::nan("");
    }
    int n_used = 0;
    out.q_est = streak_solve_attitude(cent_u, cent_v, idx, cat, ifov, n_pix,
                                      {}, &n_used);
    out.n_used = n_used;
    if (n_used >= 3) {
        const Vec4 dq = quat_mul(quat_normalize(q_true), quat_conj(out.q_est));
        const double vn = std::sqrt(dq[0] * dq[0] + dq[1] * dq[1] +
                                    dq[2] * dq[2]);
        out.err_deg = 2.0 * std::atan2(vn, std::fabs(dq[3])) * 180.0 / M_PI;
    } else {
        out.err_deg = std::nan("");
    }
    return out;
}

} // namespace sad