#pragma once
#include "sad_types.h"

namespace sad {

// ---------------------------------------------------------------------------
// Parametric exposure-streak model (Part A), as a standalone C++ module.
//
// A star moving at |omega| during t_exp is a streak on the detector:
//
//   L         = |omega| * t_exp / IFOV                         [px]
//   sigma_c   = sqrt((L/sqrt(12))^2 + psf_sigma_px^2) * IFOV    [rad]
//   sigma_eff = sqrt(band_sigma(|omega|)^2 + sigma_c^2)
//
// Stars are lost once L exceeds streak_max_px: n_st falls as
// streak_max_px / L, so a high rate can invalidate a frame through
// n_st < n_min independently of the hard rate gate.
//
// The catalogue sensor (star_tracker_model 2/4) uses this module; it is also
// exposed to Python so the pixel renderer and the diagnostics share exactly
// the same formulas.
// ---------------------------------------------------------------------------

// Datasheet rate-band table, 1-sigma [rad] (flat over |w|).
double streak_band_sigma(double w,
                         double rate_lo = 0.008726646259971648,
                         double rate_mid = 0.026179938779914945,
                         double sig3_low = 8.241839770070359e-06,
                         double sig3_mid = 2.424164976923453e-05,
                         double sig3_high = 8.726578269733577e-05,
                         double sigma_static = 0.0);

struct StreakModelParams {
    bool   enabled = false;
    double t_exp = 0.02;                  // exposure [s]
    double ifov = 1.7044230976507124e-4;  // instantaneous FOV [rad/px]
    double psf_sigma_px = 0.6;            // optical PSF sigma [px]
    double streak_max_px = 2.0;           // star-loss knee [px]
    double sigma_static = 0.0;            // floor on the band sigma [rad]
    // Datasheet band table (1-sigma values are sig3/3).
    double rate_lo = 0.008726646259971648;
    double rate_mid = 0.026179938779914945;
    double sig3_low = 8.241839770070359e-06;
    double sig3_mid = 2.424164976923453e-05;
    double sig3_high = 8.726578269733577e-05;
};

struct StreakModelOutput {
    double length_px = 0.0;          // L
    double sigma_geom_rad = 0.0;     // sigma_c
    double band_sigma_rad = 0.0;     // the band term used
    double sigma_eff_rad = 0.0;      // sqrt(band^2 + sigma_c^2)
    double loss_fraction = 1.0;      // fraction of stars kept
    int    n_st = 0;                 // post-loss star count
};

// Evaluate the model for a rate norm and a pre-loss star count.
StreakModelOutput streak_model_eval(const StreakModelParams& p,
                                    double omega_norm, int n_st);

double streak_length_px(double omega_norm, double t_exp, double ifov);
double streak_sigma_geom_rad(double length_px, double psf_sigma_px, double ifov);
double streak_stars_kept_fraction(double length_px, double streak_max_px);
int    streak_stars_kept(int n_st, double length_px, double streak_max_px);

// Per-star sigma the catalogue sensor draws: sigma_att / sqrt(N_avg), with
// sigma_att = max(band, sigma_static) and the optional geometric term added in
// quadrature.  Used by the renderer's catalogue_noise mode.
double streak_catalogue_per_star_sigma(double omega_norm, double n_cat,
                                       double fov_half, double sigma_static,
                                       double streak_geom_rad,
                                       const StreakModelParams& bands);

} // namespace sad