#pragma once
#include "sad_types.h"
#include "sad_module.h"
#include <random>

namespace sad {
// Safran STIM277H gyro module, modelled exactly like the course Simulink gyro
// (Matlab/collegues_slx/codes/Sensors (Task_1)/G72_sensors.slx, subsystem
// "Gyro"; parameters in caller_G72_sensors.m, lecture 8 p. 3 and lecture 10
// p. 63).  The block chain there is
//
//   omega_M = Q_LSB( sat_+-FSR( GA * omega_true + b0 + n_ARW + b_RRW ) )
//
//   GA    = (I + diag(SF)) (I - [theta x])   scale factor + misalignment,
//                                            drawn once per run
//   b0    = turn-on bias, U(+-bias0_max),    drawn once per run
//   n_ARW = N(0, ARW^2 / dt)                 white noise on the rate
//   b_RRW = random walk, b += dt * N(0, RRW^2 / dt)
//   sat   = +-full_scale clamp, Q = round to the nearest multiple of lsb
//
// (the Simulink sources are "Random Number (ARW)" with variance ARW^2/Ts, a
// discrete-time integrator driven by "Random Number (RRW)" with variance
// RRW^2/Ts, a "Saturation" at FSR and a "Quantizer" at LSB).
//
// Drop-in compatible with sad::IMUParams/IMUState/IMUInput/IMUOutput so it can
// replace sad_sensor_imu without changing the estimator/mission plumbing.
//
// What this adds over the IMUParams model: the scale factor, the misalignment,
// the saturation and the quantizer, and a bias random walk with the datasheet
// slope.  The previous Safran model had none of the first four, a random walk
// 16x too large (4.0e-6 instead of 2.42e-7 rad/s/sqrt(s)) and an
// Ornstein-Uhlenbeck pull of the bias back to b0 (tau = 300 s) that the lab
// model does not contain.
//
// The "true bias" the estimator has to estimate is b0 + bias: use
// safran_imu_true_bias() for NEES / bias-error diagnostics.
struct SafranIMUParams {
    double arw = 4.3633e-5;        // 0.15 deg/sqrt(h)  angular random walk [rad/sqrt(s)]
    double rrw = 2.4241e-7;        // 0.3 deg/h/sqrt(h) bias random walk    [rad/s/sqrt(s)]
    double bias0_max = 4.8481e-5;  // 10 deg/h          turn-on bias, uniform +- [rad/s]
    double misalign_max = 1.0e-3;  // 1 mrad            misalignment, uniform +- [rad]
    double scale_max = 500.0e-6;   // 500 ppm           scale factor, uniform +- [-]
    double full_scale = 6.981317;  // 400 deg/s         input range +-       [rad/s]
    double lsb = 1.0665e-6;        // 0.22 deg/h        quantizer step        [rad/s]
    unsigned seed = 999;
};

struct SafranIMUState {
    SafranIMUParams params;
    std::mt19937 rng;
    Vec3 b0 = Vec3::Zero();        // turn-on bias, drawn once [rad/s]
    Mat3 GA = Mat3::Identity();    // gain matrix (I+SF)(I-[theta x])
    Vec3 bias = Vec3::Zero();      // random-walk part [rad/s]
};

struct SafranIMUInput {
    Vec3 omega_true = Vec3::Zero();
};

struct SafranIMUOutput {
    Vec3 omega_meas = Vec3::Zero();
};

// The bias the filter is up against: the constant turn-on part plus the walk.
inline Vec3 safran_imu_true_bias(const SafranIMUState& s) { return s.b0 + s.bias; }

void safran_imu_init(SafranIMUState& s, const SafranIMUParams& p);
void safran_imu_step(const SafranIMUInput& u, SafranIMUState& s, SafranIMUOutput& y, double dt);
void safran_imu_reset(SafranIMUState& s);
} // namespace sad