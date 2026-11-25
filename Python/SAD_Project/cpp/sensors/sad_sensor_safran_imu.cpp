#include "sad_sensor_safran_imu.h"
#include <cmath>

namespace sad {

namespace {

// The per-run systematic errors of the lab model: turn-on bias b0,
// misalignment angles theta and scale factors SF, all uniform and drawn once
// (caller_G72_sensors.m: b0 = (2*rand-1)*b0_max, same for theta and SF).
void draw_systematics(SafranIMUState& s) {
    const SafranIMUParams& p = s.params;
    std::uniform_real_distribution<double> ud(-1.0, 1.0);

    Vec3 b0, th, sf;
    for (int i = 0; i < 3; ++i) b0[i] = ud(s.rng) * p.bias0_max;
    for (int i = 0; i < 3; ++i) th[i] = ud(s.rng) * p.misalign_max;
    for (int i = 0; i < 3; ++i) sf[i] = ud(s.rng) * p.scale_max;

    // A_eps = I - [theta x]  (lab 8, p. 3)  and  G = I + diag(SF)
    // (lecture 10, p. 63); the lab applies GA = G * A_eps.
    Mat3 S;
    S <<      0.0, -th[2],  th[1],
           th[2],     0.0, -th[0],
          -th[1],   th[0],     0.0;
    Mat3 G = Mat3::Zero();
    for (int i = 0; i < 3; ++i) G(i, i) = 1.0 + sf[i];

    s.GA = G * (Mat3::Identity() - S);
    s.b0 = b0;
    s.bias.setZero();        // the walk starts at zero; b0 carries the offset
}

} // namespace

void safran_imu_init(SafranIMUState& s, const SafranIMUParams& p) {
    s.params = p;
    s.rng.seed(p.seed);
    draw_systematics(s);
}

void safran_imu_step(const SafranIMUInput& u, SafranIMUState& s, SafranIMUOutput& y, double dt) {
    const SafranIMUParams& p = s.params;
    const double h = (dt > 1e-9) ? dt : 1e-9;
    std::normal_distribution<double> nd(0.0, 1.0);

    // ARW: sigma_n = ARW/sqrt(dt), i.e. variance ARW^2/dt (the Simulink
    // "Random Number (ARW)" block with variance gyro.var_n = ARW^2/Ts).
    Vec3 n;
    for (int i = 0; i < 3; ++i) n[i] = nd(s.rng) * p.arw / std::sqrt(h);

    // RRW: the integrator the Simulink model drives with variance RRW^2/Ts,
    // i.e. b[k+1] = b[k] + dt * N(0, RRW^2/dt).
    for (int i = 0; i < 3; ++i) s.bias[i] += nd(s.rng) * p.rrw / std::sqrt(h) * h;

    Vec3 w = s.GA * u.omega_true + (s.b0 + s.bias) + n;

    // Saturate at the input range, then quantize (Simulink: Saturation then
    // Quantizer; std::round rounds half away from zero like the Quantizer).
    for (int i = 0; i < 3; ++i) {
        if (w[i] >  p.full_scale) w[i] =  p.full_scale;
        if (w[i] < -p.full_scale) w[i] = -p.full_scale;
        w[i] = std::round(w[i] / p.lsb) * p.lsb;
    }
    y.omega_meas = w;
}

void safran_imu_reset(SafranIMUState& s) {
    s.rng.seed(s.params.seed);
    draw_systematics(s);
}

} // namespace sad