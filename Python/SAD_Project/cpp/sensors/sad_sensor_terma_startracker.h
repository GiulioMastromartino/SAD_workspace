#pragma once
#include "sad_types.h"
#include "sad_module.h"
#include <random>

namespace sad {
// Terma T1 star tracker model (see docs/star_tracker_datasheet.pdf).
// Mirrors the Basilisk-style startracker interface but with the T1 performance
// characteristics: sun-exclusion cone, slew-rate-dependent (full / reduced)
// performance bands, and acquisition behaviour.
struct TermaStarTrackerParams {
    // Cross-boresight spatial error, 1-sigma [rad] (~2.2 arcsec 3-sigma).
    double sigma_static = 3.5e-6;
    // Temporal noise, 1-sigma [rad], per slew-rate band (datasheet, +30 C).
    double sigma_low   = 2.8e-6;   // |w| <= 0.5 deg/s  (1.7 arcsec 3-sigma)
    double sigma_mid   = 8.1e-6;   // 0.5 < |w| <= 1.5 deg/s (5 arcsec 3-sigma)
    double sigma_high  = 2.9e-5;   // 1.5 < |w| <= 3.0 deg/s (18 arcsec 3-sigma)
    // Slew-rate thresholds [rad/s].
    double rate_full    = 0.00872665;  // 0.5 deg/s  (full performance)
    double rate_mid     = 0.0261799;   // 1.5 deg/s
    double rate_reduced = 0.0523599;   // 3.0 deg/s  (reduced performance limit)
    // Sun exclusion cone (deg); measurement invalid if Sun within this cone of boresight (+X).
    double sun_exclusion_deg = 26.0;
    // Random dropout probability (Terma is highly reliable).
    double dropout_prob = 0.0;
    // Acquisition time: seconds after init during which no valid measurement is produced.
    double acquisition_time = 0.0;
    // Nominal acquisition rate [Hz]; 0 = disabled (measurement valid after acquisition_time only).
    double acquisition_rate = 0.0;
    // White-Gaussian jitter on the inter-acquisition interval [s], given as 3-sigma value.
    double acquisition_rate_sigma = 0.0;
    // Failure hazard rate [1/s]; per-step failure prob 1-exp(-failure_rate*dt) while operational.
    double failure_rate = 0.0;
    // Recovery time after a failure [s]; fixed part.
    double reacquisition_time = 0.0;
    // White-Gaussian jitter on recovery time [s], given as 3-sigma value.
    double reacquisition_time_sigma = 0.0;
    unsigned seed = 12345;
};
struct TermaStarTrackerState {
    TermaStarTrackerParams params;
    std::mt19937 rng;
    bool valid = true;
    double t_since_init = 0.0;
    // Absolute deadline (on t_since_init) of the next scheduled acquisition.
    double t_next_acq = 0.0;
    // Failure flag; sensor is invalid while failed until t_recover.
    bool failed = false;
    // Absolute time (on t_since_init) at which recovery completes.
    double t_recover = 0.0;
};
struct TermaStarTrackerInput {
    Vec4 q_true = Vec4(0,0,0,1); // true q_BN
    Vec3 omega_body = Vec3::Zero();
    Vec3 sun_dir_b = Vec3::Zero();
};
struct TermaStarTrackerOutput {
    bool valid = false;
    Vec4 q_meas = Vec4(0,0,0,1);
    double sigma = 3.5e-6; // effective 1-sigma measurement noise [rad]
};
void terma_startracker_init(TermaStarTrackerState& s, const TermaStarTrackerParams& p);
void terma_startracker_step(const TermaStarTrackerInput& u, TermaStarTrackerState& s, TermaStarTrackerOutput& y, double dt);
void terma_startracker_reset(TermaStarTrackerState& s);
} // namespace sad