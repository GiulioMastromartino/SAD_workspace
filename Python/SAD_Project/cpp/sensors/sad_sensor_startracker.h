#pragma once
#include "sad_types.h"
#include "sad_module.h"
#include <random>

namespace sad {
struct StarTrackerParams {
    double sigma = 1e-4; // rad (attitude noise)
    double rate_cap = 0.1; // rad/s max body rate for valid measurement
    double dropout_prob = 0.05;
    unsigned seed = 12345;
};
struct StarTrackerState {
    StarTrackerParams params;
    std::mt19937 rng;
    bool valid = true;
};
struct StarTrackerInput {
    Vec4 q_true = Vec4(0,0,0,1); // true q_BN
    Vec3 omega_body = Vec3::Zero();
    Vec3 sun_dir_b = Vec3::Zero();
    // Additional truth used by the catalogue model (star_tracker_model = 2):
    // the orbit position and the Sun direction in the inertial frame, which
    // give the Earth-limb clearance and the Sun exclusion.  Models 0 and 1
    // ignore them.
    Vec3 r_i = Vec3::Zero();      // [m], N frame
    Vec3 sun_dir_i = Vec3::Zero();// unit, N frame
};
struct StarTrackerOutput {
    bool valid = false;
    Vec4 q_meas = Vec4(0,0,0,1);
    double sigma = 1e-4; // effective 1-sigma measurement noise [rad]
    int    n_st = 0;     // stars used in the frame (catalogue model only)
    // True when this call produced a *new* frame; false when the previous frame
    // is being held.  The filter must only fuse new frames, while the validity
    // diagnostics describe the held state (a valid frame stays valid until the
    // next one replaces it).
    bool   fresh = true;
};

void startracker_init(StarTrackerState& s, const StarTrackerParams& p);
void startracker_step(const StarTrackerInput& u, StarTrackerState& s, StarTrackerOutput& y, double dt);
void startracker_reset(StarTrackerState& s);
} // namespace sad
