#pragma once
// sad::run_estimator_kernel -- estimator-only tuning kernel.
//
// This kernel exists so the attitude estimator can be tuned without running
// the closed-loop mission.  There is no controller, no thruster allocator and
// no orbital plant: the truth attitude follows a fixed, deterministic
// detumble -> slew -> track rate profile, and the only sources of randomness
// are the star tracker and the IMU.  The filter therefore sees exactly the
// same truth and sensor stream for every candidate, which removes the
// controller-induced coupling that the full-mission estimator optimiser has.
//
// The interface deliberately takes a BatchParams subset: the filter and sensor
// fields are the only ones the kernel reads.  This lets the existing CMA-ES
// parameter mapping (optimization/est_params.py and qraukf_params.py) be
// reused unchanged.  The kernel always runs the selected filter; the
// mission-only switches `att_ukf` and `est_track_only` are ignored.
//
// The output mirrors the estimation KPI names of run_mission_batch, so the
// existing diagnostics and analysis scripts can read it with minimal changes.
//
// Usage from C++:
//     EstimatorKernelOptions opt;
//     EstimatorKernelResult out;
//     run_estimator_kernel(N, seed, bp, opt, out);
//
// Usage from Python:
//     opt = sad_py.EstimatorKernelOptions()
//     out = sad_py.run_estimator_kernel(N, seed, bp, opt)

#include "sad_types.h"
#include "sad_mission_batch.h"

#include <vector>

namespace sad {

struct EstimatorKernelOptions {
    // Truth-profile timing.  t_detumble and t_slew are absolute times from
    // the start of the run, not durations.  A t_slew at or before t_detumble
    // would make the rate jump; the kernel gives that degenerate case a
    // 10 s slew instead.
    double dt = 0.1;             // sensor/filter step [s]
    double t_detumble = 30.0;    // end of the detumble segment [s]
    double t_slew = 75.0;        // end of the slew segment [s]
    double t_end = 600.0;        // end of the track segment [s]

    // Body-rate profile [rad/s].  The track segment adds a small sinusoidal
    // jitter so the filter does not settle into a perfectly constant-rate
    // special case.
    Vec3 w0 = Vec3(0.06, -0.04, 0.05);       // detumble start (~5 deg/s)
    Vec3 w_slew = Vec3(0.02, 0.01, -0.015);  // slew (~1.5 deg/s)
    Vec3 w_track = Vec3(3.0e-4, 2.0e-4, -2.0e-4); // track (~0.02 deg/s)
    double track_jitter = 1.0e-4; // [rad/s] per-axis sinusoidal jitter

    // Run-to-run rate-profile spread.  0 keeps every run on the same truth
    // profile; 0.1 means each component is drawn uniformly from +/- 10 %.
    // The draw is keyed by (seed, run), so paired candidates see the same
    // profile.
    double profile_dispersion = 0.1;

    // Commanded-torque model error for the actuator/hybrid rate source.
    // The filter is fed `scale * tau_true + bias`, while the truth follows
    // the nominal profile.  The IGNORED difference is exactly the model error
    // the actuator rate-error state has to absorb in the mission; without it
    // the estimator-only kernel would be much easier than the real problem.
    // The IMU rate source does not use this torque, so these values have no
    // effect on the `imu` variant.
    double torque_model_scale = 0.98;
    Vec3 torque_model_bias = Vec3(5.0e-8, -3.0e-8, 4.0e-8);

    // Optional single-run history (for diagnostics / plotting).
    bool record_history = false;
    int history_run = 0;

    // ---- emulated tracker degradation (QRAUKF-002 bench, WP5) --------------
    // `st_sigma_drift` ramps the star-tracker noise from the nominal 1e-4 rad
    // spec at t = 0 to `st_sigma_drift` x that spec at t_end.  The extra noise
    // is added to the sample *and* folded into the sigma handed to the filter,
    // so R has to follow a known degradation.  Values <= 1.0 (the default)
    // leave the sensor exactly as it was.
    double st_sigma_drift = 1.0;
    // Body-frame bias step of `anomaly_scale` * 1e-3 rad about `anomaly_axis`,
    // injected from t = `anomaly_at_t` for `anomaly_duration` seconds.  A
    // negative `anomaly_at_t` disables it; `anomaly_duration <= 0` makes the
    // step permanent (a star-tracker alignment fault, which no filter can
    // remove -- it shows up as a steady-state bias error, not as a recovery).
    double anomaly_at_t = -1.0;
    double anomaly_duration = 60.0;
    double anomaly_scale = 1.0;
    Vec3   anomaly_axis = Vec3(1.0, 1.0, 1.0);
};

// One slice of a segmented run.  `n_steps` is the number of filter steps this
// segment owns; the sample at the *next* segment's start belongs to the next
// segment.  A single-segment run with n_steps = floor(t_end/dt) therefore
// reproduces run_estimator_kernel() exactly.
//
// Only the filter-tuning fields of `bp` are re-applied at a boundary: the
// filter state (q, bias, P, r_diag, q_factor, coast_steps) carries over
// untouched.  The filter type, the estimator variant and the sensor models are
// taken from the first segment and must not change mid-run.
struct EstimatorKernelSegment {
    BatchParams bp;
    int n_steps = 0;
};

struct EstimatorKernelRun {
    // q_hat against the truth at the filter time, the same convention as
    // SingleRun::est_att_rms_* (so the numbers are comparable with the
    // full-mission estimator KPIs).
    double err_rms_deg = 0.0;
    double err_max_deg = 0.0;
    double err_track_deg = 0.0;
    double err_settle_deg = 0.0;
    double err_detumble_deg = 0.0;
    double err_slew_deg = 0.0;
    // Posterior estimate (the state stored at the last fused measurement)
    // against the truth at that measurement.  This removes the one-step
    // prediction lag from the headline error and is the honest measure of
    // how well the filter fuses a star-tracker sample.
    double post_rms_deg = 0.0;
    double post_max_deg = 0.0;
    double bias_rms = 0.0;       // IMU-source runs only

    long long n_att = 0;
    double nis_mean = 0.0;
    double nis_track_mean = 0.0;
    double nis_cover95 = 0.0;
    double nees_mean = 0.0;
    double nees_track_mean = 0.0;
    double nees_cover95 = 0.0;
    double nees_att_mean = 0.0;
    double nees_att_track_mean = 0.0;
    double nees_att_cover95 = 0.0;
    long long n_nis = 0;
    long long n_nees = 0;
    long long n_nees_att = 0;
};

struct EstimatorKernelResult {
    std::vector<EstimatorKernelRun> runs;

    bool has_history = false;
    std::vector<double> hist_t;
    std::vector<double> hist_q;       // 4 per sample
    std::vector<double> hist_w;       // 3 per sample
    std::vector<double> hist_q_meas;  // 4 per sample
    std::vector<double> hist_q_hat;   // 4 per sample
    std::vector<double> hist_omega;   // 3 per sample (IMU measurement)
    std::vector<double> hist_tau;     // 3 per sample (commanded torque)
    std::vector<double> hist_sigma;   // 1 per sample
    std::vector<int>    hist_st_valid;
    std::vector<int>    hist_phase;   // 0 detumble, 1 slew, 2 track
    std::vector<double> hist_err_deg; // q_hat vs truth at t
    std::vector<double> hist_post_err_deg;
    std::vector<double> hist_nis;
    std::vector<double> hist_nees;
    std::vector<double> hist_nees_att;
    // QRAUKF innovation diagnostics (QRAUKF-002).  3 values per sample for
    // hist_innov (z = q_meas (-) q_pred) and hist_r_diag (adapted R), and 9
    // row-major values per sample for hist_S (the innovation covariance
    // P_zz + R0 that normalised the innovation).  NaN when the sample did not
    // reach the update, or when the filter is AttUkf (which does not expose
    // its innovation).
    std::vector<double> hist_innov;
    std::vector<double> hist_r_diag;
    std::vector<double> hist_S;
};

void run_estimator_kernel(int N, unsigned seed, const BatchParams& bp,
                          const EstimatorKernelOptions& opt,
                          EstimatorKernelResult& out);

// Segmented variant: the truth profile and the sensor streams are continuous
// across boundaries, but the filter parameters are swapped at each boundary.
// This is how the on-line tuner (QRAUKF-002) replays a horizon: the same
// sensor realisation is re-scored under a different theta.
void run_estimator_kernel_segmented(
    int N, unsigned seed, const std::vector<EstimatorKernelSegment>& segments,
    const EstimatorKernelOptions& opt, EstimatorKernelResult& out);

} // namespace sad
