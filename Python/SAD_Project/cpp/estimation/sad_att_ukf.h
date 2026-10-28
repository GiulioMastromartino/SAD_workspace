#pragma once
// sad::AttUkf -- star-tracker + IMU attitude estimator (scaled unscented KF).
//
// The filter follows the *scaled* unscented Kalman filter (Julier) with the
// parameterisation Basilisk uses for its `sunlineUKF` module, so the tuning
// transfers one-for-one:
//
//     alpha, beta, kappa   the sigma-point parameters
//     lambda = alpha^2 (n + kappa) - n
//     gamma                the process-noise scale of the time update
//     q_obs                the measurement-noise variance
//
// Basilisk's `sunlineUKF` estimates the sun line from a coarse sun sensor; the
// state here is the attitude the star tracker observes, plus the gyro bias.
// The state dimension is 6, exactly like Basilisk's, so the sigma-point
// machinery (2n+1 = 13 points) and the weight recursion are identical.
//
// State (n = 6):  x = [ v (3), b (3) ]
//     v : the attitude in modified-Rodrigues (Gibbs) parameters,
//         v = q_vec / (1 + q_w).  A three-parameter attitude keeps the
//         covariance free of the rank deficiency a 4-parameter quaternion
//         would introduce.
//     b : the gyro bias [rad/s].
//
// Process model:  the attitude is propagated with the bias-corrected gyro
//     q <- q (x) exp(0.5 (omega_meas - b) dt);  the bias is constant.
//
// Measurement model:  the star tracker's attitude, as a rotation vector
//     r = log( q_meas (x) q(x)^-1 )  in the body frame.
//
// THE TWO RATE SOURCES
// --------------------
// The same filter, the same state dimension (n = 6, 13 sigma points) and the
// same measurement model can get its rate from two different places:
//
//   RateSource::Imu       the rate is *measured*: w = omega_meas - b, and the
//                          second state slot is the gyro bias.  This is the
//                          validated design.
//
//   RateSource::Actuator  there is no IMU in the loop at all: the rate comes
//                          from the *control output* -- the commanded body
//                          torque -- propagated through the rigid-body model
//                          by the filter itself:
//
//                              omega_nom <- omega_nom
//                                         + I^-1 (tau_cmd - omega_nom x I omega_nom) dt
//                              w = omega_nom + b
//
//                          The second state slot then carries the *rate
//                          error*: the difference between the truth and the
//                          model.  That is what the "the real output is
//                          different" case means: the filter is told the
//                          *commanded* torque, while the spacecraft feels the
//                          *applied* one (allocator saturation, the gravity
//                          gradient), so the two differ and the filter has to
//                          absorb the difference.
//
//   RateSource::ImuAndActuator
//                          both at once: the torque model gives the nominal
//                          rate and the IMU *measures* the rate error against
//                          it,
//
//                              z = omega_meas - omega_nom = b + noise
//
//                          which makes the slow state observable in one
//                          sample instead of only through the attitude
//                          sequence.  The attitude is propagated with
//                          w = omega_nom + b as in the actuator variant.
//
// THE NAIVE IMPLEMENTATION
// ------------------------
// The two variants above are the *naive* way to use the control output: the
// model's rate is propagated **open loop** and the whole difference between
// it and the truth is carried by the slow state.  It is kept as the baseline
// it is, because the measurements say exactly what is wrong with it:
//
//   * the model's drift has to be carried by the slow state, so its
//     covariance grows, and a large slow-state covariance weakens the
//     attitude correction (the innovation covariance inherits it);
//   * the slow state then has to explain the gyro bias *and* the model's
//     error at once -- the ambiguity that the bias gate (below) exists to
//     paper over.
//
// docs/EST-001_ATTITUDE_ESTIMATOR.md section 8 states the three proposals
// that fix those two things (and the third, the objective the filter is
// tuned against).  The fixes are not in this module yet: this one is the
// baseline they are measured against.
//
// The module is a pure function of its inputs (no globals, no wall clock), so
// it can be stepped by the mission kernel, by a test, or by the optimizer.

#include "sad_types.h"

#include <Eigen/Dense>

namespace sad {

struct AttUkfParams {
    // ---- scaled-UKF parameters (Basilisk sunlineUKF convention) ----
    double alpha = 0.02;     // Basilisk's recommended value
    double beta  = 2.0;      // Basilisk's recommended value
    double kappa = 0.0;      // Basilisk's recommended value
    double gamma = 100.0;    // process-noise scale of the time update
    double q_obs = 1e-8;     // measurement noise variance [rad^2]

    // ---- process noise (the physically consistent values for this project) ----
    // The IMU's angle random walk is 1e-4 rad/s/sqrt(Hz) and its bias walk is
    // 1e-5 rad/s/sqrt(Hz), so the corresponding density variances are 1e-8
    // and 1e-10.  Anything much smaller makes the filter over-trust the
    // gyro and the (weakly observable) bias absorbs every innovation.
    double q_gyro = 1e-8;    // attitude random walk [(rad/s)^2 * s]
    double q_bias = 1e-10;   // gyro bias random walk [(rad/s)^2 / s]

    // ---- initial covariance / state ----
    // The filter is initialised from the first star-tracker measurement, so
    // the initial attitude uncertainty is the *measurement* uncertainty, not
    // the launch dispersion.
    double p0_att  = 1e-8;   // attitude variance [rad^2]
    double p0_bias = 1e-8;   // bias variance [(rad/s)^2]
    // The initial *rate-error* variance, used only by the actuator rate
    // source: the filter starts with a nominal rate of zero, so the error it
    // has to learn is the whole tip-off (about 0.015 rad/s at 1 sigma).
    double p0_rate = 2.5e-3; // rate-error variance [(rad/s)^2]
    Vec4   q0 = Vec4(0, 0, 0, 1);

    // ---- the rate source -------------------------------------------------
    // Imu            : the body rate is measured by the IMU (the validated
    //                  design).
    // Actuator       : there is no IMU; the rate comes from the control
    //                  output (the commanded body torque) and the
    //                  rigid-body model.
    // ImuAndActuator : both -- the torque model gives the nominal rate and
    //                  the IMU measures the rate error against it.
    enum class RateSource { Imu = 0, Actuator = 1, ImuAndActuator = 2 };
    RateSource rate_source = RateSource::Imu;
    // The nominal inertia the filter's torque model uses [kg m^2].  The
    // spacecraft's real inertia is dispersed, so the model carries an error
    // of its own -- part of what the rate-error state has to absorb.
    Vec3 inertia = Vec3(1.0, 1.0, 1.0);
    // The process noise of the actuator mode: the rate error random walk
    // (the mismatch between the commanded and the applied torque) and the
    // attitude random walk it induces.
    double q_rate = 1e-6;    // rate-error random walk [(rad/s)^2 s]
    double q_att  = 1e-8;    // attitude random walk [rad^2 s]
    // The noise of the rate measurement (the IMU against the torque model),
    // used by the ImuAndActuator variant.  It covers the IMU's own noise
    // *and* the torque model's error, which is the dominant term.
    double r_rate = 1e-6;    // rate-measurement noise variance [(rad/s)^2]
    // The rate measurement has its own gate, and it is *off* by default: the
    // innovation z - b is dominated by the torque model's error, which is
    // signal (the thing the filter is after), not an outlier.  Gating it
    // against the assumed noise would reject exactly the samples that carry
    // the information.  The attitude gate remains the safety net: a
    // corrupted rate shows up as a large attitude innovation.
    double gate_rate_sigma = 0.0;  // <= 0 disables the gate

    // ---- robustness ----
    double gate_sigma = 5.0;  // innovation gate [sigma]; <= 0 disables it
    // Separate gate for the *bias* update.  During a high-gain manoeuvre the
    // rate-only process model is the dominant error, and a free bias update
    // would absorb it: the bias then runs away (4e-3 rad/s against a true
    // 6e-5) and the estimate never recovers.  The bias is therefore only
    // updated when the innovation is consistent with the model.
    double gate_bias_sigma = 3.0;  // <= 0 disables the gate
    // Constant-acceleration process model: the attitude increment uses the
    // mid-step rate, extrapolated from the two gyro samples.  Without it the
    // model error during the high-gain detumble manoeuvre is ~0.5*dw*dt
    // (3 mrad at dt=0.1), which is 20x the star tracker's own noise.
    bool   ca_model = false;
    bool   enabled = false;
};

struct AttUkfState {
    AttUkfParams params;
    Vec4   q = Vec4(0, 0, 0, 1);      // estimated attitude (body-from-inertial)
    // The second state slot.  With the IMU rate source it is the estimated
    // gyro bias; with the actuator rate source it is the estimated *rate
    // error* (the truth minus the torque model's nominal rate).
    Vec3   bias = Vec3::Zero();
    Eigen::Matrix<double, 6, 6> P = Eigen::Matrix<double, 6, 6>::Identity();
    bool   initialized = false;
    // previous gyro sample, for the constant-acceleration process model
    Vec3   omega_prev = Vec3::Zero();
    bool   have_prev = false;
    // The nominal rate the filter propagates from the control output (the
    // actuator rate source only).
    Vec3   omega_nom = Vec3::Zero();
    long long measurements_used = 0;
    long long measurements_rejected = 0;
    int    reject_streak = 0;    // consecutive gated measurements
    int    reset_after = 10;    // re-initialise after this many rejections

    // ---- consistency diagnostics (tuning / in-flight NIS) ----------------
    // NIS is the star-tracker innovation normalised by its predicted
    // covariance S = H P H' + R.  It needs no truth and can be evaluated in
    // flight.  It is the raw (pre-gate) value so the tail is visible.
    double last_nis = 0.0;
    bool   last_nis_valid = false;
    // NEES needs truth and is therefore an offline tuning metric.  These
    // fields hold the posterior attitude/slow-state estimate and covariance
    // at the last fused measurement, so the caller can form the state error.
    Vec4   nees_q = Vec4(0, 0, 0, 1);
    Vec3   nees_slow = Vec3::Zero();
    Vec3   nees_omega_nom = Vec3::Zero();
    Eigen::Matrix<double, 6, 6> nees_P = Eigen::Matrix<double, 6, 6>::Zero();
    bool   nees_valid = false;
};

struct AttUkfInput {
    Vec3 omega_meas = Vec3::Zero();  // gyro measurement [rad/s]
    Vec4 q_meas = Vec4(0, 0, 0, 1);// star tracker measurement
    bool q_valid = false;            // the measurement is usable
    // The *control output*: the commanded body torque [N m].  It is the
    // rate source when there is no IMU.  It is the commanded torque, not the
    // applied one: the two differ (allocator saturation, the gravity
    // gradient) and the filter has to cope with the difference.
    Vec3 torque_cmd = Vec3::Zero();
    double dt = 0.1;
};

struct AttUkfOutput {
    Vec4 q_hat = Vec4(0, 0, 0, 1);
    Vec3 bias_hat = Vec3::Zero();
    Vec3 omega_hat = Vec3::Zero();   // the bias-corrected rate
    bool updated = false;            // a measurement was fused this step
    bool rejected = false;           // the measurement failed the gate
};

// --- attitude <-> modified Rodrigues (Gibbs) parameters ---------------------
Vec4 gibbs_to_quat(const Vec3& v);
Vec3 quat_to_gibbs(const Vec4& q);
// Rotation vector (axis * angle) of a quaternion, shortest path.
Vec3 quat_to_rotvec(const Vec4& q);

void att_ukf_init(AttUkfState& s, const AttUkfParams& p);
void att_ukf_step(const AttUkfInput& u, AttUkfState& s, AttUkfOutput& y, double dt);
void att_ukf_reset(AttUkfState& s);

// Consistency metrics evaluated at the last posterior stored in `s`.
// `slow_true` is the true gyro bias (IMU rate source) or the true rate error
// (actuator / hybrid: omega_true - omega_nom).  Return NaN when no posterior
// is available.  Both use the 6x6 filter covariance; `_att` restricts the
// quadratic form to the 3x3 attitude block.
double att_ukf_nees(const AttUkfState& s, const Vec4& q_true,
                    const Vec3& slow_true);
double att_ukf_nees_att(const AttUkfState& s, const Vec4& q_true);

} // namespace sad
