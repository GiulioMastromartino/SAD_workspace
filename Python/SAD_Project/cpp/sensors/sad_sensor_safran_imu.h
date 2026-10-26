#pragma once
#include "sad_types.h"
#include "sad_module.h"
#include <random>

namespace sad {
// Safran STIM277H multi-axis gyro module (datasheet
// Report/References/safran-sensing-technologies-ts1672r2-stim277h-datasheet.pdf).
// Drop-in compatible with sad::IMUParams/IMUState/IMUInput/IMUOutput so it can
// replace sad_sensor_imu without changing the estimator/mission plumbing.
struct SafranIMUParams {
    // Turn-on bias (bias run-run ~4 deg/h) [rad/s].
    double gyro_bias0[3] = {1.94e-5, -1.46e-5, 9.7e-6};
    // Angle random walk 0.15 deg/sqrt(hr) = 4.36e-5 rad/sqrt(s) [rad/sqrt(s)].
    double gyro_arw[3] = {4.36e-5, 4.36e-5, 4.36e-5};
    // Bias random walk derived from the 0.3 deg/h bias instability [rad/s/sqrt(s)].
    double gyro_bias_walk[3] = {4.0e-6, 4.0e-6, 4.0e-6};
    double bias_tau = 300.0;
    // Safran-specific extras (for reference / advanced use).
    double bias_instability = 1.45e-6;   // 0.3 deg/h [rad/s]
    double misalignment = 1.0e-3;        // 1 mrad
    double accel_sensitivity = 1.94e-5 / 9.81; // 7 deg/h/g [rad/s per m/s^2]
    double full_scale = 6.9813;           // 400 deg/s [rad/s]
    unsigned seed = 999;
};
struct SafranIMUState {
    SafranIMUParams params;
    std::mt19937 rng;
    Vec3 bias = Vec3::Zero();
};
struct SafranIMUInput {
    Vec3 omega_true = Vec3::Zero();
};
struct SafranIMUOutput {
    Vec3 omega_meas = Vec3::Zero();
};

void safran_imu_init(SafranIMUState& s, const SafranIMUParams& p);
void safran_imu_step(const SafranIMUInput& u, SafranIMUState& s, SafranIMUOutput& y, double dt);
void safran_imu_reset(SafranIMUState& s);
} // namespace sad