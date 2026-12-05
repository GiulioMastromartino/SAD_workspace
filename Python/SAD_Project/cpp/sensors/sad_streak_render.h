#pragma once
#include "sad_types.h"

#include <vector>

namespace sad {

// ---------------------------------------------------------------------------
// Pixel-level exposure-streak renderer (Part B), as a compiled C++ module.
//
// It mirrors the catalogue sensor's optical model (20 deg FOV, 1500 stars,
// n_max 20) and builds the exposure at pixel level:
//
//   * project the catalogue through the lens;
//   * integrate the exposure in N sub-steps, N large enough that a star moves
//     < 0.5 px per step;
//   * sum the pixel-integrated Gaussian PSF with flux/N per sub-step;
//   * add photon, dark, read, fixed-pattern and background noise after the
//     streak (global shutter, no row offsets);
//   * optionally inject the catalogue sensor's temporal band noise
//     (catalogue_noise), so the renderer reproduces "catalogue + noise";
//   * extract centroids and solve the attitude with the same Davenport/Wahba
//     K matrix as the catalogue sensor.
//
// The module does not decide availability or star loss: those are the
// parametric model's job (sad_streak_model).
// ---------------------------------------------------------------------------

struct StreakRenderParams {
    // catalogue / optics
    int    n_cat = 1500;
    int    n_max = 20;
    double fov_half = 0.17453292519943295;  // 10 deg [rad]
    int    n_pix = 2048;
    double psf_sigma_px = 0.6;
    double t_exp = 0.02;                    // [s]
    double ifov = 1.7044230976507124e-4;    // [rad/px]
    unsigned cat_seed = 2027u;
    int    n_sub_min = 64;                  // quadrature floor

    // detector noise (added after the streak)
    bool   noise = false;
    double flux_e = 2.0e5;                  // total star flux [e-]
    double dark_e = 0.5;                    // [e-/px]
    double read_e = 4.0;                    // [e- rms/px]
    double fixed_pattern_e = 0.5;           // [e- rms/px]
    double background_e = 30.0;             // [e-/px]

    // catalogue temporal noise (the datasheet band table)
    bool   catalogue_noise = false;
    bool   catalogue_streak_noise = false;  // add sigma_c in quadrature
    double catalogue_sigma_static = 0.0;    // [rad]
    double extra_centroid_sigma_px = 0.0;   // explicit diagnostic noise

    // output
    bool   full_image = false;
    unsigned noise_seed = 12345u;
};

struct StreakStarOut {
    double truth_u = 0.0, truth_v = 0.0;
    double cent_u = 0.0, cent_v = 0.0;
    double sigma_along_px = 0.0, sigma_cross_px = 0.0;
    double peak = 0.0;
    bool   valid = false;
};

struct StreakRenderResult {
    double L_px = 0.0;
    int    n_st = 0;
    std::vector<StreakStarOut> stars;
    std::vector<int> cat_idx;
    std::vector<Vec3> star_dir_s;   // sensor-frame unit vectors (mid-exposure)
    Vec4   q_est = Vec4(0, 0, 0, 1);
    int    n_used = 0;
    double err_deg = 0.0;
    bool   has_image = false;
    int    image_w = 0, image_h = 0;
    std::vector<double> image;      // row-major, image_h x image_w
};

// Render one exposure.  ``omega_x``/``omega_y`` are the focal-plane angular
// rate [rad/s]; the boresight is sensor +z.  ``cant_deg``/``azim_deg`` are the
// sensor mounting angles (0, 0 = sensor frame == body frame).
StreakRenderResult streak_render_frame(const StreakRenderParams& p,
                                       const Vec4& q_true,
                                       double omega_x, double omega_y,
                                       double cant_deg = 0.0,
                                       double azim_deg = 0.0);

// Wahba/q-method on a set of rendered centroids.  ``mask`` is empty or one
// 0/1 flag per star.  Returns the body-from-inertial quaternion and sets
// ``n_used``.
Vec4 streak_solve_attitude(const std::vector<double>& cent_u,
                           const std::vector<double>& cent_v,
                           const std::vector<int>& cat_idx,
                           const std::vector<Vec3>& cat,
                           double ifov, int n_pix,
                           const std::vector<int>& mask,
                           int* n_used);

} // namespace sad