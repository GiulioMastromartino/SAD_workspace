// make_qraukf_golden -- golden-trace generator for the QRAUKF Simulink port.
//
// Runs the *real* C++ kernel (cpp/estimation/sad_qraukf.cpp) over a set of
// deterministic, fully reproducible scenarios and dumps, for every step:
//
//   <name>_params.m   MATLAB function returning the QraUkfParams struct
//   <name>_in.csv     QraUkfInput, field for field (sad_qraukf.h:162-191)
//   <name>_truth.csv  truth quaternion + true slow state (for NEES)
//   <name>_out.csv    QraUkfOutput, field for field (sad_qraukf.h:193-211)
//   <name>_state.csv  QraUkfState after the step (sad_qraukf.h:114-160)
//
// The scenarios are chosen to touch every branch of qraukf_step:
// adapt on/off, all three rate sources, hard gate, Huber down-weight,
// bias gate, reject-streak reset, dropout coast, sun exclusion, the
// Terma T1 rate bands and meas_sigma override, the CA process model, the
// disturbance feedforward, JAE detection, and p.enabled = false.
//
// Everything is emitted with %.17g so the CSV round-trips a double exactly.

#include "estimation/sad_qraukf.h"
#include "dynamics/sad_disturbance.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr int kN = 9;
constexpr int kSP = 2 * kN + 1;

// ---- deterministic pseudo-noise (xorshift64*), so a run is reproducible ----
std::uint64_t g_rng = 0x9E3779B97F4A7C15ull;

void seed_rng(std::uint64_t s) { g_rng = s ? s : 1; }

double u01() {
    g_rng ^= g_rng >> 12;
    g_rng ^= g_rng << 25;
    g_rng ^= g_rng >> 27;
    const std::uint64_t x = g_rng * 2685821657736338717ull;
    return static_cast<double>(x >> 11) * (1.0 / 9007199254740992.0);
}

double noise(double sigma) { return sigma * (2.0 * u01() - 1.0); }

sad::Vec4 quat_from_rotvec(const sad::Vec3& r) {
    const double a = r.norm();
    if (a < 1e-14) return sad::Vec4(0, 0, 0, 1);
    const double s = std::sin(0.5 * a) / a;
    return sad::Vec4(r[0] * s, r[1] * s, r[2] * s, std::cos(0.5 * a));
}

bool in_window(int k, int lo, int hi) { return k >= lo && k < hi; }

// One torque-model integration step, mirroring cpp:504-528 (sub-stepped Euler
// plus the 10 rad/s rate bound).  Used to generate a *consistent* truth rate
// for the actuator / hybrid rate sources: without it the nominal rate model
// and the truth diverge immediately and every measurement is rejected.
sad::Vec3 torque_model_step(const sad::Vec3& omega, const sad::Vec3& torque,
                            const sad::Vec3& I, double dt) {
    sad::Vec3 w = omega;
    const int nsub = std::max(1, static_cast<int>(std::ceil(dt / 0.02)));
    const double h = dt / static_cast<double>(nsub);
    for (int k = 0; k < nsub; ++k) {
        const sad::Vec3 Iw(I[0] * w[0], I[1] * w[1], I[2] * w[2]);
        const sad::Vec3 tq = torque - w.cross(Iw);
        const sad::Vec3 wdot(tq[0] / I[0], tq[1] / I[1], tq[2] / I[2]);
        w += wdot * h;
        const double n = w.norm();
        if (!std::isfinite(n)) return sad::Vec3(0, 0, 0);
        if (n > 10.0) w *= 10.0 / n;
    }
    return w;
}

// --------------------------------------------------------------------------
// Scenario configuration: params + the sensor-fault knob schedule.
// --------------------------------------------------------------------------
struct Scenario {
    std::string name;
    sad::QraUkfParams p;
    int steps = 300;
    double dt = 0.1;

    // sensor schedule
    int dropout_lo = -1, dropout_hi = -1;   // q_valid = false in [lo, hi)
    int sun_lo = -1, sun_hi = -1;           // sun inside the exclusion cone
    int sigma_lo = -1, sigma_hi = -1;       // meas_sigma override active
    int outlier_lo = -1, outlier_hi = -1;   // gross outliers in [lo, hi)
    int storm_lo = -1, storm_hi = -1;       // every sample an outlier
    double outlier_rad = 1.7e-2;            // 1-sigma of the injected error [rad]
    bool vary_st_rate = true;               // sweep the Terma rate bands
    bool truth_motion = true;
};

struct Trace {
    std::vector<sad::QraUkfInput> u;
    std::vector<sad::Vec4> q_true;
    std::vector<sad::Vec3> slow_true;
};

Trace build_trace(const Scenario& sc) {
    Trace tr;
    tr.u.reserve(static_cast<std::size_t>(sc.steps));
    tr.q_true.reserve(static_cast<std::size_t>(sc.steps));
    tr.slow_true.reserve(static_cast<std::size_t>(sc.steps));

    const bool imu = (sc.p.rate_source == sad::QraUkfParams::RateSource::Imu);

    // True slow state: gyro bias (Imu) or rate error (Actuator / hybrid).
    const sad::Vec3 bias_true(2.3e-5, -1.7e-5, 3.1e-5);

    // The actuator / hybrid sources integrate a *model* rate, so the truth has
    // to be produced by the same torque model or the nominal rate and the
    // plant part company on the first step.  A 0.2 % inertia error keeps a
    // small, non-zero rate error in the state, exactly as in flight.
    const sad::Vec3 I_model = sc.p.inertia;
    const sad::Vec3 I_true =
        sc.p.inertia.cwiseProduct(sad::Vec3(1.002, 1.002, 1.002));
    sad::Vec3 omega_true_model = sad::Vec3(1.5e-3, -8.0e-4, 2.0e-3);

    sad::Vec4 q_true(0, 0, 0, 1);
    for (int k = 0; k < sc.steps; ++k) {
        const double t = k * sc.dt;

        const sad::Vec3 torque(0.012 * std::sin(0.05 * t),
                               0.008 * std::cos(0.031 * t), -0.004);

        // ---- truth propagation (only to make the estimates meaningful) ----
        sad::Vec3 w_true;
        if (imu) {
            w_true = sad::Vec3(0.0021 * std::sin(0.11 * t + 0.3) + 1.0e-3,
                               -0.0017 * std::cos(0.07 * t) - 5.0e-4,
                               0.0026 * std::sin(0.05 * t + 1.1));
        } else {
            // Same model the filter runs (cpp:504-528), evaluated at the
            // torque of this step and with the *true* inertia.
            (void)I_model;
            omega_true_model =
                torque_model_step(omega_true_model, torque, I_true, sc.dt);
            w_true = omega_true_model;
        }
        if (!sc.truth_motion) { w_true.setZero(); omega_true_model.setZero(); }
        q_true = sad::quat_normalize(
            sad::quat_mul(q_true, quat_from_rotvec(w_true * sc.dt)));

        const sad::Vec3 slow_true =
            imu ? bias_true : sad::Vec3(0.0, 0.0, 0.0);

        sad::QraUkfInput in;
        in.dt = sc.dt;

        // ---- gyro ----
        in.omega_meas = w_true + sad::Vec3(noise(4e-6), noise(4e-6),
                                           noise(4e-6));
        // IMU source: the gyro measures the biased body rate.  Actuator /
        // hybrid: the IMU measures the true rate and the filter compares it
        // with the torque-model rate (cpp:368-394).
        if (imu) in.omega_meas += slow_true;

        // ---- star tracker ----
        const sad::Vec3 st_noise(noise(8e-5), noise(8e-5), noise(8e-5));
        in.q_meas = sad::quat_normalize(
            sad::quat_mul(q_true, quat_from_rotvec(st_noise)));
        in.q_valid = true;
        if (in_window(k, sc.dropout_lo, sc.dropout_hi)) in.q_valid = false;

        // gross outlier: push the measurement off by `outlier_rad` per axis,
        // which at r_diag = 1e-8 is far beyond 5 sigma
        if (in_window(k, sc.outlier_lo, sc.outlier_hi) ||
            in_window(k, sc.storm_lo, sc.storm_hi)) {
            const double a = sc.outlier_rad;
            const sad::Vec3 big(a * std::sin(0.37 * k),
                                a * std::cos(0.23 * k), a);
            in.q_meas = sad::quat_normalize(
                sad::quat_mul(in.q_meas, quat_from_rotvec(big)));
        }

        // ---- Terma T1: sun exclusion cone ----
        if (in_window(k, sc.sun_lo, sc.sun_hi)) {
            // body-frame sun direction inside +-26 deg of the boresight (+X)
            const double ang = 8.0 * kPi / 180.0;
            in.sun_dir_b = sad::Vec3(std::cos(ang), std::sin(ang), 0.0);
        }
        in.sun_exclusion_deg = 26.0;

        // ---- Terma T1: rate-dependent measurement band ----
        if (sc.vary_st_rate) {
            if (k < sc.steps / 3) in.st_rate = 0.005;        // band 1
            else if (k < 2 * sc.steps / 3) in.st_rate = 0.015; // band 2
            else in.st_rate = 0.040;                          // band 3
        }

        // ---- Terma T1: explicit sigma override ----
        if (in_window(k, sc.sigma_lo, sc.sigma_hi)) in.meas_sigma = 6.0e-5;

        // ---- commanded torque (actuator sources only) ----
        in.torque_cmd = torque;

        // ---- disturbance feedforward inputs ----
        if (sc.p.disturbance_feedforward) {
            in.disturbance_enabled = true;
            const double r = 7000e3;
            const double th = 1.1e-3 * t;
            in.r_orbit_i = sad::Vec3(r * std::cos(th), r * std::sin(th), 0.0);
        }

        tr.u.push_back(in);
        tr.q_true.push_back(q_true);
        tr.slow_true.push_back(slow_true);
    }
    return tr;
}

// --------------------------------------------------------------------------
// CSV helpers
// --------------------------------------------------------------------------
void write_header(std::FILE* f, const std::vector<const char*>& names) {
    for (std::size_t i = 0; i < names.size(); ++i)
        std::fprintf(f, "%s%s", i ? "," : "", names[i]);
    std::fprintf(f, "\n");
}

void write_flag(std::FILE* f, bool v) { std::fprintf(f, "%d", v ? 1 : 0); }

void write_params_m(const Scenario& sc, const std::string& dir) {
    const std::string path = dir + "/" + sc.name + "_params.m";
    std::FILE* f = std::fopen(path.c_str(), "w");
    if (!f) { std::perror(path.c_str()); std::exit(1); }
    const sad::QraUkfParams& p = sc.p;
    std::fprintf(f, "function p = %s_params()\n", sc.name.c_str());
    std::fprintf(f, "%% Generated by make_qraukf_golden -- do not edit.\n");
    std::fprintf(f, "%% C++ QraUkfParams, sad_qraukf.h:46-112.\n");
    std::fprintf(f, "p.alpha = %.17g;\n", p.alpha);
    std::fprintf(f, "p.beta = %.17g;\n", p.beta);
    std::fprintf(f, "p.kappa = %.17g;\n", p.kappa);
    std::fprintf(f, "p.gamma = %.17g;\n", p.gamma);
    std::fprintf(f, "p.q_obs = %.17g;\n", p.q_obs);
    std::fprintf(f, "p.q_gyro = %.17g;\n", p.q_gyro);
    std::fprintf(f, "p.q_bias = %.17g;\n", p.q_bias);
    std::fprintf(f, "p.q_st = %.17g;\n", p.q_st);
    std::fprintf(f, "p.q_rate = %.17g;\n", p.q_rate);
    std::fprintf(f, "p.q_att = %.17g;\n", p.q_att);
    std::fprintf(f, "p.p0_att = %.17g;\n", p.p0_att);
    std::fprintf(f, "p.p0_bias = %.17g;\n", p.p0_bias);
    std::fprintf(f, "p.p0_st = %.17g;\n", p.p0_st);
    std::fprintf(f, "p.p0_rate = %.17g;\n", p.p0_rate);
    // Column vectors: the model's buses declare [4 1] / [3 1] to match Eigen's
    // column-major vectors, and a row literal here would silently transpose the
    // initial state out of agreement with the bus.
    std::fprintf(f, "p.q0 = [%.17g; %.17g; %.17g; %.17g];\n", p.q0[0],
                 p.q0[1], p.q0[2], p.q0[3]);
    std::fprintf(f, "p.rate_source = %d;   %% 0 Imu, 1 Actuator, 2 ImuAndActuator\n",
                 static_cast<int>(p.rate_source));
    std::fprintf(f, "p.inertia = [%.17g; %.17g; %.17g];\n", p.inertia[0],
                 p.inertia[1], p.inertia[2]);
    std::fprintf(f, "p.r_rate = %.17g;\n", p.r_rate);
    std::fprintf(f, "p.gate_rate_sigma = %.17g;\n", p.gate_rate_sigma);
    std::fprintf(f, "p.gate_sigma = %.17g;\n", p.gate_sigma);
    std::fprintf(f, "p.gate_bias_sigma = %.17g;\n", p.gate_bias_sigma);
    std::fprintf(f, "p.huber_delta = %.17g;\n", p.huber_delta);
    std::fprintf(f, "p.reset_consistent_after = %d;\n", p.reset_consistent_after);
    std::fprintf(f, "p.reset_consistent_tol = %.17g;\n", p.reset_consistent_tol);
    std::fprintf(f, "p.adapt = %s;\n", p.adapt ? "true" : "false");
    std::fprintf(f, "p.rho = %.17g;\n", p.rho);
    std::fprintf(f, "p.r_min = %.17g;\n", p.r_min);
    std::fprintf(f, "p.r_max = %.17g;\n", p.r_max);
    std::fprintf(f, "p.q_factor_min = %.17g;\n", p.q_factor_min);
    std::fprintf(f, "p.q_factor_max = %.17g;\n", p.q_factor_max);
    std::fprintf(f, "p.coast_inflate = %.17g;\n", p.coast_inflate);
    std::fprintf(f, "p.coast_cap = %d;\n", p.coast_cap);
    std::fprintf(f, "p.jae_fault_detect = %s;\n",
                 p.jae_fault_detect ? "true" : "false");
    std::fprintf(f, "p.jae_chi2_threshold = %.17g;\n", p.jae_chi2_threshold);
    std::fprintf(f, "p.ca_model = %s;\n", p.ca_model ? "true" : "false");
    std::fprintf(f, "p.enabled = %s;\n", p.enabled ? "true" : "false");
    std::fprintf(f, "p.disturbance_feedforward = %s;\n",
                 p.disturbance_feedforward ? "true" : "false");
    std::fprintf(f, "p.inertia_error_pct = %.17g;\n", p.inertia_error_pct);
    std::fprintf(f, "end\n");
    std::fclose(f);
}

void write_state_header(std::FILE* f) {
    std::fprintf(f, "q_1,q_2,q_3,q_4,bias_1,bias_2,bias_3");
    std::fprintf(f, ",st_bias_1,st_bias_2,st_bias_3");
    for (int r = 0; r < kN; ++r)
        for (int c = 0; c < kN; ++c) std::fprintf(f, ",P_%d%d", r + 1, c + 1);
    std::fprintf(f, ",r_diag_1,r_diag_2,r_diag_3,q_factor,coast_steps");
    std::fprintf(f, ",last_nis,last_downweighted,initialized");
    std::fprintf(f, ",measurements_used,measurements_rejected,reject_streak");
    std::fprintf(f, ",omega_nom_1,omega_nom_2,omega_nom_3");
    std::fprintf(f, ",nees_valid,nees,nees_att\n");
}

void write_state_row(std::FILE* f, const sad::QraUkfState& s, double nees,
                     double nees_att) {
    for (int i = 0; i < 4; ++i)
        std::fprintf(f, "%s%.17g", i ? "," : "", s.q[i]);
    for (int i = 0; i < 3; ++i) std::fprintf(f, ",%.17g", s.bias[i]);
    for (int i = 0; i < 3; ++i) std::fprintf(f, ",%.17g", s.st_bias[i]);
    for (int r = 0; r < kN; ++r)
        for (int c = 0; c < kN; ++c)
            std::fprintf(f, ",%.17g", s.P(r, c));
    for (int i = 0; i < 3; ++i) std::fprintf(f, ",%.17g", s.r_diag[i]);
    std::fprintf(f, ",%.17g,%d", s.q_factor, s.coast_steps);
    std::fprintf(f, ",%.17g", s.last_nis);
    std::fprintf(f, ","); write_flag(f, s.last_downweighted);
    std::fprintf(f, ","); write_flag(f, s.initialized);
    std::fprintf(f, ",%lld,%lld,%d", s.measurements_used,
                 s.measurements_rejected, s.reject_streak);
    for (int i = 0; i < 3; ++i)
        std::fprintf(f, ",%.17g", s.omega_nom[i]);
    std::fprintf(f, ","); write_flag(f, s.nees_valid);
    std::fprintf(f, ",%.17g,%.17g\n", nees, nees_att);
}

void write_step_csvs(const Scenario& sc, const Trace& tr,
                     const std::vector<sad::QraUkfOutput>& outs,
                     const std::vector<sad::QraUkfState>& states,
                     const std::vector<double>& nees,
                     const std::vector<double>& nees_att,
                     const std::string& dir) {
    // ---- inputs ----
    {
        const std::string path = dir + "/" + sc.name + "_in.csv";
        std::FILE* f = std::fopen(path.c_str(), "w");
        if (!f) { std::perror(path.c_str()); std::exit(1); }
        write_header(f, {"k", "omega_meas_1", "omega_meas_2", "omega_meas_3",
                         "q_meas_1", "q_meas_2", "q_meas_3", "q_meas_4",
                         "q_valid", "torque_1", "torque_2", "torque_3", "dt",
                         "st_rate", "sun_1", "sun_2", "sun_3",
                         "sun_exclusion_deg", "meas_sigma",
                         "r_orbit_1", "r_orbit_2", "r_orbit_3",
                         "disturbance_enabled"});
        for (std::size_t k = 0; k < tr.u.size(); ++k) {
            const sad::QraUkfInput& u = tr.u[k];
            std::fprintf(f, "%zu", k);
            for (int i = 0; i < 3; ++i) std::fprintf(f, ",%.17g", u.omega_meas[i]);
            for (int i = 0; i < 4; ++i) std::fprintf(f, ",%.17g", u.q_meas[i]);
            std::fprintf(f, ","); write_flag(f, u.q_valid);
            for (int i = 0; i < 3; ++i) std::fprintf(f, ",%.17g", u.torque_cmd[i]);
            std::fprintf(f, ",%.17g", u.dt);
            std::fprintf(f, ",%.17g", u.st_rate);
            for (int i = 0; i < 3; ++i) std::fprintf(f, ",%.17g", u.sun_dir_b[i]);
            std::fprintf(f, ",%.17g", u.sun_exclusion_deg);
            std::fprintf(f, ",%.17g", u.meas_sigma);
            for (int i = 0; i < 3; ++i) std::fprintf(f, ",%.17g", u.r_orbit_i[i]);
            std::fprintf(f, ","); write_flag(f, u.disturbance_enabled);
            std::fprintf(f, "\n");
        }
        std::fclose(f);
    }

    // ---- truth ----
    {
        const std::string path = dir + "/" + sc.name + "_truth.csv";
        std::FILE* f = std::fopen(path.c_str(), "w");
        if (!f) { std::perror(path.c_str()); std::exit(1); }
        write_header(f, {"q_true_1", "q_true_2", "q_true_3", "q_true_4",
                         "slow_true_1", "slow_true_2", "slow_true_3"});
        for (std::size_t k = 0; k < tr.q_true.size(); ++k) {
            for (int i = 0; i < 4; ++i)
                std::fprintf(f, "%s%.17g", i ? "," : "", tr.q_true[k][i]);
            for (int i = 0; i < 3; ++i)
                std::fprintf(f, ",%.17g", tr.slow_true[k][i]);
            std::fprintf(f, "\n");
        }
        std::fclose(f);
    }

    // ---- outputs ----
    {
        const std::string path = dir + "/" + sc.name + "_out.csv";
        std::FILE* f = std::fopen(path.c_str(), "w");
        if (!f) { std::perror(path.c_str()); std::exit(1); }
        write_header(f, {"q_hat_1", "q_hat_2", "q_hat_3", "q_hat_4",
                         "bias_1", "bias_2", "bias_3",
                         "st_bias_1", "st_bias_2", "st_bias_3",
                         "omega_1", "omega_2", "omega_3",
                         "updated", "rejected", "downweighted", "coasting",
                         "coast_steps", "jae_fault", "jae_beta",
                         "innov_valid", "innov_1", "innov_2", "innov_3",
                         "r_diag_1", "r_diag_2", "r_diag_3",
                         "S_11", "S_12", "S_13", "S_21", "S_22", "S_23",
                         "S_31", "S_32", "S_33", "nis"});
        for (const sad::QraUkfOutput& y : outs) {
            for (int i = 0; i < 4; ++i)
                std::fprintf(f, "%s%.17g", i ? "," : "", y.q_hat[i]);
            for (int i = 0; i < 3; ++i) std::fprintf(f, ",%.17g", y.bias_hat[i]);
            for (int i = 0; i < 3; ++i) std::fprintf(f, ",%.17g", y.st_bias_hat[i]);
            for (int i = 0; i < 3; ++i) std::fprintf(f, ",%.17g", y.omega_hat[i]);
            std::fprintf(f, ","); write_flag(f, y.updated);
            std::fprintf(f, ","); write_flag(f, y.rejected);
            std::fprintf(f, ","); write_flag(f, y.downweighted);
            std::fprintf(f, ","); write_flag(f, y.coasting);
            std::fprintf(f, ",%d", y.coast_steps);
            std::fprintf(f, ","); write_flag(f, y.jae_fault);
            std::fprintf(f, ",%.17g", y.jae_beta);
            std::fprintf(f, ","); write_flag(f, y.innov_valid);
            for (int i = 0; i < 3; ++i) std::fprintf(f, ",%.17g", y.innov[i]);
            for (int i = 0; i < 3; ++i) std::fprintf(f, ",%.17g", y.r_diag[i]);
            for (int r = 0; r < 3; ++r)
                for (int c = 0; c < 3; ++c)
                    std::fprintf(f, ",%.17g", y.S(r, c));
            std::fprintf(f, ",%.17g\n", y.nis);
        }
        std::fclose(f);
    }

    // ---- state after the step ----
    {
        const std::string path = dir + "/" + sc.name + "_state.csv";
        std::FILE* f = std::fopen(path.c_str(), "w");
        if (!f) { std::perror(path.c_str()); std::exit(1); }
        write_state_header(f);
        for (std::size_t k = 0; k < states.size(); ++k)
            write_state_row(f, states[k], nees[k], nees_att[k]);
        std::fclose(f);
    }
}

sad::QraUkfParams base_params() {
    sad::QraUkfParams p;      // header defaults (sad_qraukf.h:46-112)
    p.enabled = true;         // the header default is off
    p.inertia = sad::Vec3(0.12, 0.15, 0.18);
    return p;
}

std::vector<Scenario> scenarios() {
    std::vector<Scenario> v;
    seed_rng(0xC0FFEEull);

    {   // 1. IMU source, adaptive R, coast + sun exclusion + rate bands
        Scenario sc;
        sc.name = "imu_adapt";
        sc.p = base_params();
        sc.p.rate_source = sad::QraUkfParams::RateSource::Imu;
        sc.p.adapt = true;
        sc.steps = 320;
        sc.dropout_lo = 120; sc.dropout_hi = 165;   // coast window
        sc.sun_lo = 230;  sc.sun_hi = 255;          // sun-exclusion dropout
        sc.outlier_lo = 200; sc.outlier_hi = 202;   // one down-weighted sample
        v.push_back(sc);
    }
    {   // 2. actuator source, fixed R: torque model + sub-stepped Euler
        Scenario sc;
        sc.name = "actuator_fixed";
        sc.p = base_params();
        sc.p.rate_source = sad::QraUkfParams::RateSource::Actuator;
        sc.p.adapt = false;
        sc.steps = 300;
        v.push_back(sc);
    }
    {   // 3. hybrid source: the IMU-vs-model rate measurement + its gate
        Scenario sc;
        sc.name = "hybrid_gated";
        sc.p = base_params();
        sc.p.rate_source = sad::QraUkfParams::RateSource::ImuAndActuator;
        sc.p.adapt = true;
        sc.p.gate_rate_sigma = 3.0;
        sc.steps = 300;
        v.push_back(sc);
    }
    {   // 4. reject storm -> reject_streak > reset_after -> re-init branch
        Scenario sc;
        sc.name = "reject_storm";
        sc.p = base_params();
        sc.p.rate_source = sad::QraUkfParams::RateSource::Imu;
        sc.p.adapt = true;
        sc.steps = 200;
        sc.outlier_lo = 90; sc.storm_hi = 110; sc.outlier_hi = 110;
        v.push_back(sc);
    }
    {   // 5. disturbance feedforward + CA model (IMU)
        Scenario sc;
        sc.name = "disturbance_ff";
        sc.p = base_params();
        sc.p.rate_source = sad::QraUkfParams::RateSource::Imu;
        sc.p.adapt = true;
        sc.p.ca_model = true;
        sc.p.disturbance_feedforward = true;
        sc.p.inertia_error_pct = 0.07;
        sc.steps = 200;
        v.push_back(sc);
    }
    {   // 6. JAE chi-square detection, gates off (open-loop update)
        Scenario sc;
        sc.name = "jae_open";
        sc.p = base_params();
        sc.p.rate_source = sad::QraUkfParams::RateSource::Imu;
        sc.p.adapt = true;
        sc.p.jae_fault_detect = true;
        sc.p.jae_chi2_threshold = 11.34;
        sc.p.gate_sigma = 0.0;        // hard gate off
        sc.p.gate_bias_sigma = 0.0;   // bias gate off
        sc.p.huber_delta = 0.0;       // Huber off
        sc.steps = 220;
        sc.outlier_lo = 100; sc.outlier_hi = 140;
        v.push_back(sc);
    }
    {   // 7. p.enabled = false: the whole filter is bypassed
        Scenario sc;
        sc.name = "disabled";
        sc.p = base_params();
        sc.p.enabled = false;
        sc.steps = 40;
        v.push_back(sc);
    }
    {   // 8. tight gates, meas_sigma override, no truth motion
        Scenario sc;
        sc.name = "tight_gate";
        sc.p = base_params();
        sc.p.rate_source = sad::QraUkfParams::RateSource::Imu;
        sc.p.adapt = false;
        sc.p.gate_sigma = 1.5;
        sc.p.gate_bias_sigma = 1.0;
        sc.p.huber_delta = 1.0;
        sc.steps = 160;
        sc.sigma_lo = 40; sc.sigma_hi = 90;
        sc.outlier_lo = 100; sc.outlier_hi = 106;
        v.push_back(sc);
    }
    {   // 9. Huber band: 4-sigma samples are down-weighted, never rejected
        Scenario sc;
        sc.name = "huber_band";
        sc.p = base_params();
        sc.p.rate_source = sad::QraUkfParams::RateSource::Imu;
        sc.p.adapt = true;
        sc.p.huber_delta = 3.0;
        sc.p.gate_sigma = 10.0;   // wide gate: the Huber band, not the gate
        sc.p.gate_bias_sigma = 10.0;
        sc.steps = 180;
        v.push_back(sc);
        v.back().outlier_lo = 60;
        v.back().outlier_hi = 130;
        v.back().outlier_rad = 2.0e-3;   // ~6 sigma: Huber, never the gate
    }
    return v;
}

} // namespace

// ---------------------------------------------------------------------------
// Kernel benchmark: how long does one qraukf_step take in C++, with no I/O and
// no plant in the way?  Writes <dir>/kernel_bench.csv so the MATLAB side
// (matlab/qraukf_speed.m) can print the ratio without hard-coding a number.
int run_bench(const char* dir) {
    using clock = std::chrono::steady_clock;
    std::printf("QRAUKF kernel benchmark -- qraukf_step only, no I/O, no plant\n");

    const std::string path = std::string(dir) + "/kernel_bench.csv";
    std::FILE* f = std::fopen(path.c_str(), "w");
    if (!f) { std::perror(path.c_str()); return 1; }
    std::fprintf(f, "scenario,steps,samples,us_per_step\n");

    double all_us = 0.0;
    std::size_t all_steps = 0;
    volatile double sink = 0.0;   // keep the compiler from deleting the work

    for (const Scenario& sc : scenarios()) {
        const Trace tr = build_trace(sc);
        const std::size_t n = tr.u.size();
        const int reps = static_cast<int>(std::max<std::size_t>(1, 200000 / n));

        const auto t0 = clock::now();
        for (int r = 0; r < reps; ++r) {
            sad::QraUkfState s;
            sad::qraukf_init(s, sc.p);
            for (const sad::QraUkfInput& u : tr.u) {
                sad::QraUkfOutput y;
                sad::qraukf_step(u, s, y, u.dt);
                sink += y.nis + s.q[0];
            }
        }
        const auto t1 = clock::now();

        const double secs = std::chrono::duration<double>(t1 - t0).count();
        const double samples = static_cast<double>(n) * reps;
        const double us = secs * 1e6 / samples;
        all_us += secs * 1e6;
        all_steps += static_cast<std::size_t>(samples);

        std::printf("  %-16s %7zu steps x %4d  %7.3f us/step\n", sc.name.c_str(),
                    n, reps, us);
        std::fprintf(f, "%s,%zu,%d,%.6f\n", sc.name.c_str(), n, reps, us);
    }
    std::fclose(f);

    std::printf("  %-16s %20zu  %7.3f us/step  (sink %.6g)\n", "ALL", all_steps,
                all_us / static_cast<double>(all_steps), static_cast<double>(sink));
    std::printf("wrote %s\n", path.c_str());
    return 0;
}

int main(int argc, char** argv) {
    if (argc > 1 && std::strcmp(argv[1], "--bench") == 0)
        return run_bench((argc > 2) ? argv[2] : "golden/out");

    const std::string dir = (argc > 1) ? argv[1] : "golden/out";
    std::printf("QRAUKF golden trace -> %s\n", dir.c_str());

    for (const Scenario& sc : scenarios()) {
        const Trace tr = build_trace(sc);

        sad::QraUkfState s;
        sad::qraukf_init(s, sc.p);

        // exact gate for part 10 (qraukf_init)
        {
            const std::string path = dir + "/" + sc.name + "_init.csv";
            std::FILE* f = std::fopen(path.c_str(), "w");
            if (!f) { std::perror(path.c_str()); std::exit(1); }
            write_state_header(f);
            write_state_row(f, s, -1.0, -1.0);
            std::fclose(f);
        }

        std::vector<sad::QraUkfOutput> outs;
        std::vector<sad::QraUkfState> states;
        std::vector<double> nees;
        std::vector<double> nees_att;
        outs.reserve(tr.u.size());
        states.reserve(tr.u.size());
        nees.reserve(tr.u.size());
        nees_att.reserve(tr.u.size());

        for (std::size_t k = 0; k < tr.u.size(); ++k) {
            sad::QraUkfOutput y;
            sad::qraukf_step(tr.u[k], s, y, tr.u[k].dt);
            outs.push_back(y);

            // NEES is evaluated against the posterior the step stored, exactly
            // as an offline consistency run would (cpp:541-566).
            const double n_full =
                sad::qraukf_nees(s, tr.q_true[k], tr.slow_true[k]);
            const double n_att = sad::qraukf_nees_att(s, tr.q_true[k]);
            nees.push_back(std::isnan(n_full) ? -1.0 : n_full);
            nees_att.push_back(std::isnan(n_att) ? -1.0 : n_att);

            states.push_back(s);
        }

        write_params_m(sc, dir);
        write_step_csvs(sc, tr, outs, states, nees, nees_att, dir);

        // ---- console summary: exercise coverage, not just "it ran" ----
        int n_updated = 0, n_rejected = 0, n_down = 0, n_coast = 0, n_jae = 0;
        int n_innov = 0, n_nees = 0, max_coast = 0;
        for (std::size_t k = 0; k < outs.size(); ++k) {
            n_updated += outs[k].updated ? 1 : 0;
            n_rejected += outs[k].rejected ? 1 : 0;
            n_down += outs[k].downweighted ? 1 : 0;
            n_coast += outs[k].coasting ? 1 : 0;
            n_jae += outs[k].jae_fault ? 1 : 0;
            n_innov += outs[k].innov_valid ? 1 : 0;
            n_nees += states[k].nees_valid ? 1 : 0;
            if (outs[k].coast_steps > max_coast) max_coast = outs[k].coast_steps;
        }
        std::printf(
            "  %-16s steps=%4zu  updated=%4d  rejected=%4d  huber=%3d"
            "  coast=%3d(max %2d)  jae=%3d  innov=%4d  nees=%4d\n",
            sc.name.c_str(), outs.size(), n_updated, n_rejected, n_down,
            n_coast, max_coast, n_jae, n_innov, n_nees);
    }
    std::printf("done\n");
    return 0;
}
