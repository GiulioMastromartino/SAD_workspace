#include "sad_streak_model.h"

#include <algorithm>
#include <cmath>

namespace sad {

double streak_band_sigma(double w, double rate_lo, double rate_mid,
                         double sig3_low, double sig3_mid, double sig3_high,
                         double sigma_static) {
    double s;
    if (w <= rate_lo)      s = sig3_low / 3.0;
    else if (w <= rate_mid) s = sig3_mid / 3.0;
    else                    s = sig3_high / 3.0;
    return std::max(s, sigma_static);
}

double streak_length_px(double omega_norm, double t_exp, double ifov) {
    if (!(t_exp > 0.0) || !(ifov > 0.0)) return 0.0;
    return std::fabs(omega_norm) * t_exp / ifov;
}

double streak_sigma_geom_rad(double length_px, double psf_sigma_px,
                             double ifov) {
    const double l2 = length_px * length_px / 12.0;
    const double p2 = psf_sigma_px * psf_sigma_px;
    return std::sqrt(l2 + p2) * ifov;
}

double streak_stars_kept_fraction(double length_px, double streak_max_px) {
    if (streak_max_px <= 0.0 || length_px <= streak_max_px) return 1.0;
    return std::min(1.0, streak_max_px / length_px);
}

int streak_stars_kept(int n_st, double length_px, double streak_max_px) {
    if (n_st <= 0) return 0;
    const double f = streak_stars_kept_fraction(length_px, streak_max_px);
    return std::max(0, static_cast<int>(
        std::floor(static_cast<double>(n_st) * f)));
}

StreakModelOutput streak_model_eval(const StreakModelParams& p,
                                    double omega_norm, int n_st) {
    StreakModelOutput o;
    o.n_st = n_st;
    if (!p.enabled || !(p.t_exp > 0.0) || !(p.ifov > 0.0)) {
        o.band_sigma_rad = streak_band_sigma(
            omega_norm, p.rate_lo, p.rate_mid, p.sig3_low, p.sig3_mid,
            p.sig3_high, p.sigma_static);
        o.sigma_eff_rad = o.band_sigma_rad;
        return o;
    }
    o.length_px = streak_length_px(omega_norm, p.t_exp, p.ifov);
    o.sigma_geom_rad = streak_sigma_geom_rad(o.length_px, p.psf_sigma_px,
                                             p.ifov);
    o.band_sigma_rad = streak_band_sigma(
        omega_norm, p.rate_lo, p.rate_mid, p.sig3_low, p.sig3_mid, p.sig3_high,
        p.sigma_static);
    o.sigma_eff_rad = std::sqrt(o.band_sigma_rad * o.band_sigma_rad +
                                o.sigma_geom_rad * o.sigma_geom_rad);
    o.loss_fraction = streak_stars_kept_fraction(o.length_px, p.streak_max_px);
    o.n_st = streak_stars_kept(n_st, o.length_px, p.streak_max_px);
    return o;
}

double streak_catalogue_per_star_sigma(double omega_norm, double n_cat,
                                       double fov_half, double sigma_static,
                                       double streak_geom_rad,
                                       const StreakModelParams& bands) {
    double sig_att = streak_band_sigma(
        omega_norm, bands.rate_lo, bands.rate_mid, bands.sig3_low,
        bands.sig3_mid, bands.sig3_high, sigma_static);
    if (streak_geom_rad > 0.0)
        sig_att = std::sqrt(sig_att * sig_att + streak_geom_rad * streak_geom_rad);
    const double n_avg = std::max(1.0, n_cat * (1.0 - std::cos(fov_half)) / 2.0);
    return sig_att / std::sqrt(n_avg);
}

} // namespace sad