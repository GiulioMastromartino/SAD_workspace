#pragma once
#include "sad_types.h"
#include "sad_module.h"
#include <random>
#include <vector>

namespace sad {
// Pseudo-realistic Terma T1 star sensor, replicating the course Simulink model
// (Matlab/collegues_slx/codes/Sensors (Task_1)/G72_sensors.slx, subsystem
// "Star sensor"; star_sensor_T1.m, caller_G72_sensors.m).
//
// The lab model does not add a rotation error to the truth quaternion: it
// selects a synthetic star catalogue inside the field of view, perturbs every
// star vector, and lets the q-method fit an attitude.  That is what makes the
// error anisotropic (~7x worse about the boresight) and what this module
// reproduces:
//
//   catalogue    n_cat uniform unit vectors, fixed sky (cat_seed, not the run seed)
//   per frame    b_N = A_SN(3,:)'  with  A_SN = A_SB * A_BN
//                S_m = { v in catalogue : b_N . v > cos(fov_half) },  up to n_max
//                ok  = |w| < w_max  and  ang_sun > sun_excl  and
//                      ang_lim > earth_excl  and  n_st >= n_min
//                ang_lim = acos(-b_N . r/|r|) - asin(R_E/|r|)
//                acquisition: valid after t_acq seconds of consecutive "ok" frames
//   measurement  O_id = A_BN * S_m
//                O_M  = A_eps * O_id + sigma_star * Z,   Z ~ N(0,1) per star, per axis
//                A_eps = A_SB' (I - [theta x]) A_SB,     theta ~ U(+-bias_max)
//                sigma_star = max(sigma_band, sigma_static) * sqrt(N_avg)
//                N_avg = n_cat (1 - cos(fov_half)) / 2
//                sigma_band = sig3[band]/3 by |w| (the lab 1-D Lookup Table)
//   attitude     the sensor solves Wahba internally (same K matrix as the lab
//                q_method: B = sum s_i v_i', eigenvector of the largest
//                eigenvalue, scalar last, q4 >= 0) so the estimator keeps its
//                (q_meas, valid) interface.
//
// The Simulink sensor frames at its own rate (Ts = 0.2 s) and holds the
// measurement in between; this module does the same (params.sensor_ts).
//
// Extra features that the Simulink model does not have, kept from the Terma
// C++ model on request: random dropout, a periodic acquisition rate with
// jitter, the Terma failure/reacquisition hazard, and the static sigma floor.
//
// Numbers (caller_G72_sensors.m / datasheet, tab. 2):
//   FOV 20 deg, 5 Hz, n_cat 1500, n_max 20, n_min 3
//   sigma_t 3-sigma [1.7 5 18] arcsec at |w| <= 0.5 / 1.5 / > 1.5 deg/s
//   w_max 3 deg/s, sun/earth exclusion 30 deg, acquisition 10 s
//   bias 10 arcsec (max), A_SB with the boresight z_S = [1 0 1]/sqrt(2) (body)
struct CatalogueStarTrackerParams {
    // ---- catalogue and field of view -------------------------------------
    int    n_cat   = 1500;                 // catalogue size
    int    n_max   = 20;                   // max stars per frame
    int    n_min   = 3;                    // min stars for a valid frame
    double fov_half = 0.17453292519943295; // 10 deg  (20 deg full FOV) [rad]
    double r_earth  = 6378.137e3;          // [m]
    unsigned cat_seed = 2027u;             // fixed sky, independent of the run seed

    // Sensor mounting, as two angles in the body frame:
    //   mount_cant_deg  boresight (z_S) angle from body +Z
    //   mount_azim_deg  azimuth of the boresight about body +Z, from body +X
    // (45, 0) is the lab mounting, z_S = [1 0 1]/sqrt(2), so it reproduces the
    // course Simulink sensor exactly.  These two are the knobs the estimator
    // optimiser tunes: see optimization/st_mounting.py.
    double mount_cant_deg = 45.0;
    double mount_azim_deg = 0.0;

    // ---- temporal noise by slew-rate band (3-sigma, datasheet) -----------
    double rate_lo = 0.008726646259971648;  // 0.5 deg/s [rad/s]
    double rate_mid = 0.026179938779914945; // 1.5 deg/s [rad/s]
    double sig3_low = 8.241839770070359e-06;  // 1.7 arcsec  (3 sigma) [rad]
    double sig3_mid = 2.424164976923453e-05;   // 5 arcsec   (3 sigma) [rad]
    double sig3_high = 8.726578269733577e-05;  // 18 arcsec  (3 sigma) [rad]
    double w_max    = 0.05235987755982989;  // 3 deg/s, hard rate limit [rad/s]

    // ---- geometry that decides validity ----------------------------------
    double sun_excl_deg   = 30.0;          // boresight-Sun cone;  <= 0 disables
    double earth_excl_deg = 30.0;          // boresight-Earth limb; <= 0 disables
    double t_acq   = 10.0;                 // consecutive-good acquisition [s]
    double sensor_ts = 0.2;                // frame period [s]; <= 0 = every step

    // ---- sensor-frame bias ------------------------------------------------
    double bias_max = 4.84813681109536e-05; // 10 arcsec (max), uniform [rad]

    // ---- extra features (not in the Simulink model) ----------------------
    double dropout_prob = 0.05;            // extra Bernoulli dropout
    double acq_rate = 0.0;                 // periodic acquisition [Hz], 0 = off
    double acq_rate_sigma = 0.0;           // jitter, 3-sigma [s]
    double failure_rate = 0.0;             // hazard [1/s]
    double reacq_time = 0.0;               // recovery time, fixed part [s]
    double reacq_time_sigma = 0.0;         // recovery jitter, 3-sigma [s]
    double sigma_static = 0.0;             // floor on the attitude sigma [rad]
    // DIAGNOSTIC: multiplier on the sigma the filter is TOLD about, with
    // the generated noise unchanged.  Separates a wrong reported sigma
    // from a noisy sensor (a fixed-noise R sweep).
    double sigma_report_scale = 1.0;
    // DIAGNOSTIC: multiplier on the per-star noise.  0 makes the frame solve
    // noiseless, which separates a noise problem from a geometry problem.
    double noise_scale = 1.0;

    unsigned seed = 12345;

    // ---- performance replica (star_tracker_model = 3) --------------------
    // The measurement is the truth rotated by a per-run bias plus a per-axis
    // white noise; the star field and the Wahba solve are skipped.  The
    // geometry (rate gate, Sun/Earth, acquisition, dropout) is reused from
    // the catalogue model, so the availability still responds to the mount,
    // the cadence and the roll.
    bool performance = false;
    std::vector<Vec3> perf_bias;    // rad, body-bias samples (this head)
    std::vector<Vec3> perf_bias2;   // rad, secondary-head samples
    std::vector<Vec3> perf_white;   // rad, empirical residual white samples
    std::vector<Vec3> perf_white2;  // rad, secondary (scaled) white samples
    std::vector<unsigned> perf_seeds; // calibration seed order for the samples
    unsigned perf_seed = 0;           // this run's seed (the bias lookup)
    int perf_white_run_len = 0;       // samples per run (0 = pooled)
    Vec3 perf_sigma = Vec3::Constant(1e-4);   // rad, per-axis white noise
    Vec3 perf_sigma2 = Vec3::Constant(1e-4);
    double perf_bad_stars = 0.0;     // probability of a too-few-stars frame
    double perf_sigma_report = 1e-4; // reported 1-sigma [rad] (the filter's R)

    // ---- exposure streak (opt-in: star_tracker_model = 4, or the flag) ---
    // A star moving at |omega| during t_exp is a streak of
    //     L = |omega| * t_exp / IFOV                         [px]
    // on the detector.  The parametric model replaces the band noise with
    //     sigma_c   = sqrt((L/sqrt(12))^2 + psf^2) * IFOV      [rad]
    //     sigma_eff = sqrt(band_sigma^2 + sigma_c^2)
    // and reports sigma_eff.  Stars are lost once L exceeds the smear budget
    // `streak_max_px`: n_st falls as streak_max_px / L, so a high rate can
    // invalidate a frame through n_st < n_min, not only through w_max.
    // The flight default is off, and every code path is unchanged when off.
    bool   streak = false;
    double streak_t_exp = 0.0;        // exposure [s] (<=0 disables the term)
    double streak_ifov = 0.0;         // instantaneous FOV per pixel [rad/px]
    double streak_psf_sigma_px = 1.0; // optical PSF sigma [px]
    double streak_max_px = 2.0;       // star-loss knee (smear budget) [px]
};

struct CatalogueStarTrackerState {
    CatalogueStarTrackerParams params;
    std::mt19937 rng;                      // per-run stream (noise, dropouts)
    std::mt19937 cat_rng;                  // fixed catalogue stream
    std::vector<Vec3> cat;                 // unit vectors in N
    Mat3 A_SB = Mat3::Identity();          // sensor-from-body, from the angles
    Mat3 A_eps = Mat3::Identity();         // sensor bias, body axes
    // The rotation vector the bias matrix is built from (the lab's theta,
    // uniform in +-bias_max per axis).  A_eps = A_SB' (I - [theta x]) A_SB,
    // so the measurement is the true star field rotated by -theta: the QRAUKF
    // tracker-bias state estimates this vector.  Kept for the bias KPI.
    Vec3 bias_rotvec = Vec3::Zero();
    // The bias the filter's state actually sees: the sensor-frame draw
    // mapped into the body axes, with the sign of the applied rotation
    // (the star field is rotated by -theta, so the effective vector is
    // -A_SB' theta).  This is the truth for the per-head bias KPIs; the
    // raw `bias_rotvec` is the lab's sensor-frame draw.
    Vec3 bias_body = Vec3::Zero();
    // Performance replica: the drawn body-frame bias for this run/head.
    Vec3 perf_bias_body = Vec3::Zero();
    // held outputs (the ZOH between frames)
    Vec4 q_meas = Vec4(0, 0, 0, 1);
    bool valid = false;
    int  n_st = 0;
    double sigma = 0.0;
    // timers
    double t = 0.0;
    int    sub = 0;                        // sub-step inside a frame
    // duty cycle, counted per frame: n_geom_ok counts the frames where the
    // *geometry* allows a measurement (rate, Sun cone, Earth limb, n_min) --
    // the number the mounting optimiser is scored on.  n_frames is every frame.
    long long n_frames = 0;
    long long n_geom_ok = 0;
    // Why a frame was unusable.  A duty cycle says nothing about whether the
    // blind time comes in one long outage (which lets the estimate drift) or in
    // scattered frames, so the reasons and the longest gap are counted.
    long long n_bad_rate = 0, n_bad_stars = 0, n_bad_sun = 0, n_bad_earth = 0;
    long long n_unacquired = 0, n_dropout = 0, n_failed = 0, n_valid = 0;
    int    k_ok = 0;                       // consecutive good frames
    double t_next_acq = 0.0;               // absolute, on t [s]
    bool   failed = false;
    double t_recover = 0.0;
    // exposure-streak diagnostics, accumulated per produced frame
    double sum_streak_px = 0.0;            // sum of L over frames [px]
    double sum_sig_geom = 0.0;             // sum of sigma_c over frames [rad]
    long long sum_n_st = 0;                // sum of the (post-loss) n_st
};

struct CatalogueStarTrackerInput {
    Vec4 q_true = Vec4(0, 0, 0, 1);        // true body-from-inertial attitude
    Vec3 omega_body = Vec3::Zero();        // true body rate [rad/s]
    Vec3 r_i = Vec3::Zero();               // orbit position, N frame [m]
    Vec3 sun_dir_i = Vec3::Zero();         // Sun direction, N frame
};

struct CatalogueStarTrackerOutput {
    bool   valid = false;
    Vec4   q_meas = Vec4(0, 0, 0, 1);
    double sigma = 0.0;                    // effective 1-sigma attitude noise [rad]
    int    n_st = 0;                       // stars used in the frame
    // DIAGNOSTIC: angle between the solved frame and the truth it was solved
    // from, in the same call.  A large value here means the solve/noise is wrong;
    // a small value with a large KPI error means the KPI compares instants.
    double err_vs_input_deg = std::nan("1");
    double sig_star_rad = 0.0;
    // exposure-streak diagnostics for this produced frame
    double streak_px = 0.0;                // L = |omega| t_exp / IFOV [px]
    double sig_geom = 0.0;                 // sigma_c [rad]
    // True when this call produced a new frame; false when the previous one is
    // held.  Only new frames are fused by the filter.
    bool   fresh = true;
};

void catalogue_startracker_init(CatalogueStarTrackerState& s,
                                const CatalogueStarTrackerParams& p);
void catalogue_startracker_step(const CatalogueStarTrackerInput& u,
                                CatalogueStarTrackerState& s,
                                CatalogueStarTrackerOutput& y, double dt);
void catalogue_startracker_reset(CatalogueStarTrackerState& s);

// Sensor-from-body matrix of a boresight given as cant (from body +Z) and
// azimuth (about +Z, from +X).  (45, 0) gives the lab A_SB exactly.
Mat3 catalogue_ASB_from_angles(double cant_deg, double azim_deg);

// Wahba/q-method on a set of vector pairs (exposed for tests): returns the
// quaternion that maps the reference vectors v_i onto the measured s_i, as the
// eigenvector of Davenport's K for the largest eigenvalue (scalar last, q4>=0).
Vec4 wahba_quat(const std::vector<Vec3>& s, const std::vector<Vec3>& v);

// The fixed random sky the catalogue sensor uses (unit vectors).  Exposed so
// the pixel-level renderer can validate the streak layer on the *same* stars.
std::vector<Vec3> catalogue_generate(int n_cat, unsigned seed);
} // namespace sad