#include "sad_est_kernel.h"

#include "sad_att_ukf.h"
#include "sad_qraukf.h"
#include "sad_sensor_imu.h"
#include "sad_sensor_safran_imu.h"
#include "sad_sensor_startracker.h"
#include "sad_sensor_terma_startracker.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <random>

namespace sad {
namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kChi2_3_95 = 7.814727903251179;
constexpr double kChi2_6_95 = 12.591587243743977;

inline double rad2deg(double rad) { return rad * 180.0 / kPi; }

// The same 6U inertia as the validated mission preset (core/config.py and
// default_scenario()).  The QRAUKF actuator rate source uses the physical
// inertia; the other combinations use the unit model that the batch kernel
// gives them.
inline Vec3 mission_inertia() {
    constexpr double mass = 8.0;
    constexpr double LX = 0.10, LY = 0.20, LZ = 0.30;
    return Vec3(mass / 12.0 * (LY * LY + LZ * LZ),
                mass / 12.0 * (LX * LX + LZ * LZ),
                mass / 12.0 * (LX * LX + LY * LY));
}

inline double smoothstep(double a, double b, double x) {
    if (b <= a) return (x >= b) ? 1.0 : 0.0;
    double u = (x - a) / (b - a);
    if (u <= 0.0) return 0.0;
    if (u >= 1.0) return 1.0;
    return u * u * (3.0 - 2.0 * u);
}

inline Vec4 quat_from_rotvec(const Vec3& v) {
    const double a = v.norm();
    if (a < 1e-14) return Vec4(0.0, 0.0, 0.0, 1.0);
    const double s = std::sin(0.5 * a) / a;
    return Vec4(v[0] * s, v[1] * s, v[2] * s, std::cos(0.5 * a));
}

inline double angle_deg(const Vec4& qa, const Vec4& qb) {
    return rad2deg(quat_to_rotvec(quat_mul(qa, quat_conj(qb))).norm());
}

inline int phase_of(double t, const EstimatorKernelOptions& o) {
    if (t < o.t_detumble) return 0;
    // The 10 s after t_slew blend the slew rate into the track rate.  They
    // belong to the settle score, not to the steady track score.
    if (t < o.t_slew + 10.0) return 1;
    return 2;
}

struct ErrorAcc {
    double sumsq = 0.0;
    double vmax = 0.0;
    long long n = 0;
    void add(double v) {
        if (!std::isfinite(v)) return;
        sumsq += v * v;
        vmax = std::max(vmax, v);
        ++n;
    }
    double rms() const { return n ? std::sqrt(sumsq / static_cast<double>(n)) : std::nan("1"); }
    double max() const { return n ? vmax : std::nan("1"); }
};

struct MetricAcc {
    double sum = 0.0;
    long long n = 0;
    long long cover = 0;
    void add(double v, double limit) {
        if (!std::isfinite(v)) return;
        sum += v;
        ++n;
        if (v <= limit) ++cover;
    }
    double mean() const { return n ? sum / static_cast<double>(n) : std::nan("1"); }
    double coverage() const {
        return n ? static_cast<double>(cover) / static_cast<double>(n) : std::nan("1");
    }
};

struct RateProfile {
    EstimatorKernelOptions opt;
    Vec3 w0 = Vec3::Zero();
    Vec3 w_slew = Vec3::Zero();
    Vec3 w_track = Vec3::Zero();

    Vec3 omega(double t) const {
        if (t < opt.t_detumble) {
            const double u = smoothstep(0.0, opt.t_detumble, t);
            return w0 * (1.0 - u);
        }
        if (t < opt.t_slew) {
            const double u = smoothstep(opt.t_detumble, opt.t_slew, t);
            return w_slew * u;
        }
        // Smoothly hand over from the slew rate to the track rate, then add
        // a small deterministic dither.  The dither is zero at t_slew, so
        // the rate stays continuous across the hand-over.
        const double u = smoothstep(opt.t_slew, opt.t_slew + 10.0, t);
        Vec3 w = w_track + (w_slew - w_track) * (1.0 - u);
        const double tj = t - opt.t_slew;
        w += Vec3(opt.track_jitter * std::sin(2.0 * kPi * tj / 13.0),
                  opt.track_jitter * std::sin(2.0 * kPi * tj / 17.0),
                  opt.track_jitter * std::sin(2.0 * kPi * tj / 19.0));
        return w;
    }

    Vec3 omega_dot(double t) const {
        const double h = 1e-4;
        const double a = std::max(0.0, t - h);
        const double b = t + h;
        return (omega(b) - omega(a)) / (b - a);
    }
};

AttUkfParams make_att_params(const BatchParams& bp) {
    AttUkfParams p;
    p.enabled = true;
    p.alpha = bp.ukf_alpha;
    p.beta = bp.ukf_beta;
    p.kappa = bp.ukf_kappa;
    p.gamma = bp.ukf_gamma;
    p.q_obs = bp.ukf_q_obs;
    p.q_gyro = bp.ukf_q_gyro;
    p.q_bias = bp.ukf_q_bias;
    p.p0_att = bp.ukf_p0_att;
    p.p0_bias = bp.ukf_p0_bias;
    p.p0_rate = bp.ukf_p0_rate;
    p.q_rate = bp.ukf_q_rate;
    p.q_att = bp.ukf_q_att;
    p.r_rate = bp.ukf_r_rate;
    p.gate_sigma = bp.ukf_gate_sigma;
    p.gate_bias_sigma = 3.0;
    p.gate_rate_sigma = 0.0;
    // The batch kernel leaves AttUkf's torque-model inertia at the unit
    // default; keep that behaviour here.
    p.inertia = Vec3(1.0, 1.0, 1.0);
    switch (bp.est_variant) {
        case 2: p.rate_source = AttUkfParams::RateSource::Actuator; break;
        case 3: p.rate_source = AttUkfParams::RateSource::ImuAndActuator; break;
        default: p.rate_source = AttUkfParams::RateSource::Imu; break;
    }
    return p;
}

QraUkfParams make_qra_params(const BatchParams& bp) {
    QraUkfParams p;
    p.enabled = true;
    p.alpha = bp.qraukf_alpha;
    p.beta = bp.qraukf_beta;
    p.kappa = bp.qraukf_kappa;
    p.gamma = bp.qraukf_gamma;
    p.q_obs = bp.qraukf_q_obs;
    p.q_gyro = bp.qraukf_q_gyro;
    p.q_bias = bp.qraukf_q_bias;
    p.q_st = bp.qraukf_q_st;
    p.p0_att = bp.qraukf_p0_att;
    p.p0_bias = bp.qraukf_p0_bias;
    p.p0_st = bp.qraukf_p0_st;
    p.p0_rate = bp.qraukf_p0_rate;
    p.q_rate = bp.qraukf_q_rate;
    p.q_att = bp.qraukf_q_att;
    p.r_rate = bp.qraukf_r_rate;
    p.gate_sigma = bp.qraukf_gate_sigma;
    p.gate_bias_sigma = bp.qraukf_gate_bias_sigma;
    p.huber_delta = bp.qraukf_huber_delta;
    p.rho = bp.qraukf_rho;
    p.adapt = bp.qraukf_adapt;
    p.jae_fault_detect = bp.qraukf_jae_fault_detect;
    p.jae_chi2_threshold = bp.qraukf_jae_chi2_threshold;
    // The QRAUKF actuator rate source is the only one that uses the physical
    // inertia; the hybrid/IMU variants use the unit reference, exactly as in
    // sad_mission_batch.cpp.
    p.inertia = (bp.est_variant == 2) ? mission_inertia() : Vec3(1.0, 1.0, 1.0);
    switch (bp.est_variant) {
        case 2: p.rate_source = QraUkfParams::RateSource::Actuator; break;
        case 3: p.rate_source = QraUkfParams::RateSource::ImuAndActuator; break;
        default: p.rate_source = QraUkfParams::RateSource::Imu; break;
    }
    return p;
}

EstimatorKernelRun finish_run(const ErrorAcc& e_all, const ErrorAcc& e_track,
                              const ErrorAcc& e_settle, const ErrorAcc& e_det,
                              const ErrorAcc& e_slew, const ErrorAcc& post,
                              const MetricAcc& nis, const MetricAcc& nis_track,
                              const MetricAcc& nees, const MetricAcc& nees_track,
                              const MetricAcc& nees_att, const MetricAcc& nees_att_track,
                              double bias_sumsq, long long bias_n) {
    EstimatorKernelRun r;
    r.n_att = e_all.n;
    r.err_rms_deg = e_all.n ? e_all.rms() : std::nan("1");
    r.err_max_deg = e_all.max();
    r.err_track_deg = e_track.n ? e_track.rms() : std::nan("1");
    r.err_settle_deg = e_settle.n ? e_settle.rms() : std::nan("1");
    r.err_detumble_deg = e_det.n ? e_det.rms() : std::nan("1");
    r.err_slew_deg = e_slew.n ? e_slew.rms() : std::nan("1");
    r.post_rms_deg = post.n ? post.rms() : std::nan("1");
    r.post_max_deg = post.max();
    r.bias_rms = bias_n ? std::sqrt(bias_sumsq / (3.0 * static_cast<double>(bias_n)))
                        : std::nan("1");
    r.nis_mean = nis.mean();
    r.nis_track_mean = nis_track.mean();
    r.nis_cover95 = nis.coverage();
    r.nees_mean = nees.mean();
    r.nees_track_mean = nees_track.mean();
    r.nees_cover95 = nees.coverage();
    r.nees_att_mean = nees_att.mean();
    r.nees_att_track_mean = nees_att_track.mean();
    r.nees_att_cover95 = nees_att.coverage();
    r.n_nis = nis.n;
    r.n_nees = nees.n;
    r.n_nees_att = nees_att.n;
    return r;
}

} // namespace

void run_estimator_kernel(int N, unsigned seed, const BatchParams& bp,
                          const EstimatorKernelOptions& opt,
                          EstimatorKernelResult& out) {
    const double dt = (opt.dt > 1e-9) ? opt.dt : 0.1;
    const int nsteps =
        std::max(0, static_cast<int>(std::floor(opt.t_end / dt + 1e-9)));
    std::vector<EstimatorKernelSegment> segments;
    segments.push_back(EstimatorKernelSegment{bp, nsteps});
    run_estimator_kernel_segmented(N, seed, segments, opt, out);
}

void run_estimator_kernel_segmented(
    int N, unsigned seed, const std::vector<EstimatorKernelSegment>& segments,
    const EstimatorKernelOptions& opt, EstimatorKernelResult& out) {
    out = EstimatorKernelResult{};
    if (N <= 0 || segments.empty()) return;

    const double dt = (opt.dt > 1e-9) ? opt.dt : 0.1;
    // A zero-length slew would make the rate jump at t_detumble.  Keep the
    // profile differentiable by giving the slew segment a minimum duration.
    EstimatorKernelOptions profile_opt = opt;
    if (profile_opt.t_slew <= profile_opt.t_detumble)
        profile_opt.t_slew = profile_opt.t_detumble + 10.0;

    int total_steps = 0;
    for (const auto& s : segments) total_steps += std::max(0, s.n_steps);

    // The world (filter type, variant, sensors) is fixed by the first
    // segment.  Only the tuning fields are swapped at a boundary.
    const BatchParams& bp0 = segments.front().bp;
    const int hist_run = std::max(0, std::min(opt.history_run, N - 1));
    const bool use_qra = bp0.est_qraukf;
    const bool use_terma = (bp0.star_tracker_model >= 1);   // 2 (catalogue) has no
                                                            // orbit in this bench:
                                                            // use the closest model
    const bool use_safran = (bp0.imu_model == 1);
    const bool has_imu = (bp0.est_variant != 2);
    const Vec3 I_model = (use_qra && bp0.est_variant == 2)
                             ? mission_inertia() : Vec3(1.0, 1.0, 1.0);
    const bool imu_source =
        use_qra ? (make_qra_params(bp0).rate_source == QraUkfParams::RateSource::Imu)
                : (make_att_params(bp0).rate_source == AttUkfParams::RateSource::Imu);

    out.runs.resize(static_cast<size_t>(N));
    out.has_history = false;

    for (int run = 0; run < N; ++run) {
        // ---- fixed truth profile (common random numbers across candidates) --
        RateProfile prof;
        prof.opt = profile_opt;
        std::mt19937_64 profile_rng(static_cast<std::uint64_t>(seed) * 0x9E3779B97F4A7C15ULL +
                                    static_cast<std::uint64_t>(run) + 0x123456789ULL);
        const double spread = std::max(0.0, std::min(0.99, opt.profile_dispersion));
        std::uniform_real_distribution<double> scale_dist(1.0 - spread, 1.0 + spread);
        const double s0 = (spread > 0.0) ? scale_dist(profile_rng) : 1.0;
        const double ss = (spread > 0.0) ? scale_dist(profile_rng) : 1.0;
        const double st = (spread > 0.0) ? scale_dist(profile_rng) : 1.0;
        prof.w0 = opt.w0 * s0;
        prof.w_slew = opt.w_slew * ss;
        prof.w_track = opt.w_track * st;

        // ---- sensors -------------------------------------------------------
        TermaStarTrackerState terma;
        StarTrackerState basil;
        if (use_terma) {
            TermaStarTrackerParams p;
            p.seed = seed + static_cast<unsigned>(run);
            terma_startracker_init(terma, p);
        } else {
            StarTrackerParams p;
            p.sigma = 1e-4;
            p.rate_cap = 0.1;
            p.dropout_prob = 0.05;
            p.seed = seed + static_cast<unsigned>(run);
            startracker_init(basil, p);
        }

        IMUState imu;
        SafranIMUState safran;
        if (has_imu) {
            if (use_safran) {
                SafranIMUParams p;
                p.seed = seed + static_cast<unsigned>(run) + 1000u;
                safran_imu_init(safran, p);
            } else {
                IMUParams p;
                p.seed = seed + static_cast<unsigned>(run) + 1000u;
                imu_init(imu, p);
            }
        }

        // ---- filter --------------------------------------------------------
        AttUkfState ukf;
        QraUkfState qra;
        if (use_qra) qraukf_init(qra, make_qra_params(bp0));
        else att_ukf_init(ukf, make_att_params(bp0));

        // ---- truth and accumulators ---------------------------------------
        Vec4 q = Vec4(0.0, 0.0, 0.0, 1.0);
        ErrorAcc e_all, e_track, e_settle, e_det, e_slew, post;
        MetricAcc nis, nis_track, nees, nees_track, nees_att, nees_att_track;
        double bias_sumsq = 0.0;
        long long bias_n = 0;

        const bool record = opt.record_history && (run == hist_run);
        if (record) out.has_history = true;

        // Independent RNG for the emulated tracker degradation, so the sensor
        // stream itself is unchanged when both WP5 knobs are at their
        // defaults.
        std::mt19937_64 aux_rng(static_cast<std::uint64_t>(seed) * 0xD1B54A32D192ED03ULL +
                                static_cast<std::uint64_t>(run) + 0x5DEECE66DULL);
        std::normal_distribution<double> nd(0.0, 1.0);

        int seg_idx = 0;
        int seg_start = 0;

        for (int k = 0; k <= total_steps; ++k) {
            // ---- segment boundary: swap the tuning parameters --------------
            // The sample at the boundary belongs to the *new* segment, so the
            // new theta is in force for it.  Zero-length segments are skipped.
            while (seg_idx + 1 < static_cast<int>(segments.size()) &&
                   k >= seg_start + segments[seg_idx].n_steps) {
                seg_start += segments[seg_idx].n_steps;
                ++seg_idx;
                if (use_qra)
                    qra.params = make_qra_params(segments[static_cast<size_t>(seg_idx)].bp);
                else
                    ukf.params = make_att_params(segments[static_cast<size_t>(seg_idx)].bp);
            }

            const double t = static_cast<double>(k) * dt;
            const Vec3 w = prof.omega(t);
            const int phase = phase_of(t, profile_opt);

            // ---- sensors at the current truth ------------------------------
            Vec4 q_meas = q;
            bool st_valid = false;
            double st_sigma = 0.0;
            if (use_terma) {
                TermaStarTrackerInput si;
                si.q_true = q;
                si.omega_body = w;
                si.sun_dir_b = Vec3(-1.0, 0.0, 0.0);
                TermaStarTrackerOutput so;
                terma_startracker_step(si, terma, so, dt);
                q_meas = so.q_meas;
                st_valid = so.valid;
                st_sigma = so.sigma;
            } else {
                StarTrackerInput si;
                si.q_true = q;
                si.omega_body = w;
                si.sun_dir_b = Vec3(-1.0, 0.0, 0.0);
                StarTrackerOutput so;
                startracker_step(si, basil, so, dt);
                q_meas = so.q_meas;
                st_valid = so.valid;
                st_sigma = so.sigma;
            }

            // ---- emulated tracker degradation (QRAUKF-002 bench) -----------
            // The tracker's own sigma is rate-dependent and can be as small
            // as ~1e-5 rad, so multiplying it alone would make the knob
            // almost inert.  The drift is therefore expressed against the
            // 1e-4 rad mission spec: at st_sigma_drift = 3 the sample carries
            // an extra 2e-4 rad of noise.  The inflated sigma is handed to
            // the filter as well, so R has to follow a *known* degradation;
            // that is the regime the on-line tuner is meant to improve on.
            constexpr double kStSigmaRef = 1e-4;
            double extra_sigma = 0.0;
            if (std::isfinite(opt.st_sigma_drift) && opt.st_sigma_drift > 1.0) {
                const double ramp =
                    (opt.t_end > 1e-9) ? std::min(1.0, t / opt.t_end) : 1.0;
                const double drift = 1.0 + (opt.st_sigma_drift - 1.0) * ramp;
                extra_sigma = kStSigmaRef * (drift - 1.0);
            }
            if (st_valid && extra_sigma > 0.0) {
                const Vec3 d(nd(aux_rng) * extra_sigma,
                             nd(aux_rng) * extra_sigma,
                             nd(aux_rng) * extra_sigma);
                q_meas = quat_normalize(quat_mul(q_meas, quat_from_rotvec(d)));
                st_sigma = std::sqrt(st_sigma * st_sigma
                                     + extra_sigma * extra_sigma);
            }
            const bool in_anomaly =
                opt.anomaly_at_t >= 0.0 && t >= opt.anomaly_at_t &&
                (opt.anomaly_duration <= 0.0 ||
                 t < opt.anomaly_at_t + opt.anomaly_duration);
            if (st_valid && in_anomaly) {
                Vec3 axis = opt.anomaly_axis;
                const double an = axis.norm();
                axis = (an < 1e-12) ? Vec3(1.0, 1.0, 1.0) : (axis / an);
                const Vec3 d = axis * (opt.anomaly_scale * 1e-3);
                q_meas = quat_normalize(quat_mul(q_meas, quat_from_rotvec(d)));
            }

            Vec3 omega_meas = Vec3::Zero();
            Vec3 true_bias = Vec3::Zero();
            if (has_imu) {
                if (use_safran) {
                    SafranIMUInput ui;
                    ui.omega_true = w;
                    SafranIMUOutput uo;
                    safran_imu_step(ui, safran, uo, dt);
                    omega_meas = uo.omega_meas;
                    true_bias = safran_imu_true_bias(safran);
                } else {
                    IMUInput ui;
                    ui.omega_true = w;
                    IMUOutput uo;
                    imu_step(ui, imu, uo, dt);
                    omega_meas = uo.omega_meas;
                    true_bias = imu.bias;
                }
            }

            // The torque is the one that makes the filter's own rigid-body
            // model reproduce the truth rate.  For the AttUkf actuator mode
            // and the hybrid/IMU modes the batch model uses the unit inertia;
            // QRAUKF's actuator mode uses the physical 6U inertia.
            const Vec3 wdot = prof.omega_dot(t);
            const Vec3 tau_true = Vec3(I_model[0] * wdot[0], I_model[1] * wdot[1],
                                       I_model[2] * wdot[2]) +
                                  w.cross(Vec3(I_model[0] * w[0], I_model[1] * w[1],
                                               I_model[2] * w[2]));
            // The filter receives the commanded torque.  The scale + bias
            // mismatch models the difference between the command and the
            // applied torque (allocator/saturation, gravity gradient, ...).
            const Vec3 torque = tau_true * opt.torque_model_scale +
                                opt.torque_model_bias;

            // ---- filter step -------------------------------------------------
            Vec4 q_hat = Vec4(0.0, 0.0, 0.0, 1.0);
            Vec3 bias_hat = Vec3::Zero();
            bool initialized = false;
            bool nees_valid = false;
            Vec4 q_post = Vec4(0.0, 0.0, 0.0, 1.0);
            double nis_v = std::nan("1");
            double nees_v = std::nan("1");
            double nees_att_v = std::nan("1");
            Vec3 innov_v = Vec3::Constant(std::nan("1"));
            Vec3 r_diag_v = Vec3::Constant(std::nan("1"));
            Eigen::Matrix3d S_v = Eigen::Matrix3d::Constant(std::nan("1"));
            bool innov_ok = false;

            if (use_qra) {
                QraUkfInput ui;
                ui.omega_meas = omega_meas;
                ui.q_meas = q_meas;
                ui.q_valid = st_valid;
                ui.torque_cmd = torque;
                ui.dt = dt;
                ui.st_rate = w.norm();
                ui.sun_dir_b = Vec3(-1.0, 0.0, 0.0);
                ui.sun_exclusion_deg = 26.0;
                ui.meas_sigma = st_sigma;
                QraUkfOutput uo;
                qraukf_step(ui, qra, uo, dt);
                q_hat = uo.q_hat;
                bias_hat = uo.bias_hat;
                initialized = qra.initialized;
                nees_valid = qra.nees_valid;
                q_post = qra.nees_q;
                if (initialized && qra.last_nis_valid) nis_v = qra.last_nis;
                if (uo.innov_valid) {
                    innov_v = uo.innov;
                    r_diag_v = uo.r_diag;
                    S_v = uo.S;
                    innov_ok = true;
                }
                if (initialized) {
                    Vec3 slow_true = imu_source
                        ? true_bias : (w - qra.nees_omega_nom);
                    nees_v = qraukf_nees(qra, q, slow_true);
                    nees_att_v = qraukf_nees_att(qra, q);
                }
            } else {
                AttUkfInput ui;
                ui.omega_meas = omega_meas;
                ui.q_meas = q_meas;
                ui.q_valid = st_valid;
                ui.torque_cmd = torque;
                ui.dt = dt;
                AttUkfOutput uo;
                att_ukf_step(ui, ukf, uo, dt);
                q_hat = uo.q_hat;
                bias_hat = uo.bias_hat;
                initialized = ukf.initialized;
                nees_valid = ukf.nees_valid;
                q_post = ukf.nees_q;
                if (initialized && ukf.last_nis_valid) nis_v = ukf.last_nis;
                if (initialized) {
                    Vec3 slow_true = imu_source
                        ? true_bias : (w - ukf.nees_omega_nom);
                    nees_v = att_ukf_nees(ukf, q, slow_true);
                    nees_att_v = att_ukf_nees_att(ukf, q);
                }
            }

            double err_deg = std::nan("1");
            double post_err_deg = std::nan("1");
            if (initialized) {
                err_deg = angle_deg(q, q_hat);
                e_all.add(err_deg);
                if (phase == 2) e_track.add(err_deg);
                else {
                    e_settle.add(err_deg);
                    if (phase == 0) e_det.add(err_deg);
                    else e_slew.add(err_deg);
                }
                if (nees_valid) {
                    post_err_deg = angle_deg(q, q_post);
                    post.add(post_err_deg);
                }
                if (imu_source) {
                    bias_sumsq += (true_bias - bias_hat).squaredNorm();
                    ++bias_n;
                }
            }

            if (std::isfinite(nis_v)) {
                nis.add(nis_v, kChi2_3_95);
                if (phase == 2) nis_track.add(nis_v, kChi2_3_95);
            }
            if (std::isfinite(nees_v)) {
                nees.add(nees_v, kChi2_6_95);
                if (phase == 2) nees_track.add(nees_v, kChi2_6_95);
            }
            if (std::isfinite(nees_att_v)) {
                nees_att.add(nees_att_v, kChi2_3_95);
                if (phase == 2) nees_att_track.add(nees_att_v, kChi2_3_95);
            }

            if (record) {
                out.hist_t.push_back(t);
                out.hist_q.push_back(q[0]); out.hist_q.push_back(q[1]);
                out.hist_q.push_back(q[2]); out.hist_q.push_back(q[3]);
                out.hist_w.push_back(w[0]); out.hist_w.push_back(w[1]);
                out.hist_w.push_back(w[2]);
                out.hist_q_meas.push_back(q_meas[0]); out.hist_q_meas.push_back(q_meas[1]);
                out.hist_q_meas.push_back(q_meas[2]); out.hist_q_meas.push_back(q_meas[3]);
                out.hist_q_hat.push_back(q_hat[0]); out.hist_q_hat.push_back(q_hat[1]);
                out.hist_q_hat.push_back(q_hat[2]); out.hist_q_hat.push_back(q_hat[3]);
                out.hist_omega.push_back(omega_meas[0]);
                out.hist_omega.push_back(omega_meas[1]);
                out.hist_omega.push_back(omega_meas[2]);
                out.hist_tau.push_back(torque[0]);
                out.hist_tau.push_back(torque[1]);
                out.hist_tau.push_back(torque[2]);
                out.hist_sigma.push_back(st_sigma);
                out.hist_st_valid.push_back(st_valid ? 1 : 0);
                out.hist_phase.push_back(phase);
                out.hist_err_deg.push_back(err_deg);
                out.hist_post_err_deg.push_back(post_err_deg);
                out.hist_nis.push_back(nis_v);
                out.hist_nees.push_back(nees_v);
                out.hist_nees_att.push_back(nees_att_v);
                if (innov_ok) {
                    for (int i = 0; i < 3; ++i) out.hist_innov.push_back(innov_v[i]);
                    for (int i = 0; i < 3; ++i) out.hist_r_diag.push_back(r_diag_v[i]);
                    for (int i = 0; i < 3; ++i)
                        for (int j = 0; j < 3; ++j) out.hist_S.push_back(S_v(i, j));
                } else {
                    for (int i = 0; i < 3; ++i) out.hist_innov.push_back(std::nan("1"));
                    for (int i = 0; i < 3; ++i) out.hist_r_diag.push_back(std::nan("1"));
                    for (int i = 0; i < 9; ++i) out.hist_S.push_back(std::nan("1"));
                }
            }

            // ---- truth advance ------------------------------------------------
            if (k < total_steps) {
                const Vec3 w_mid = prof.omega(t + 0.5 * dt);
                q = quat_normalize(quat_mul(q, quat_from_rotvec(w_mid * dt)));
            }
        }

        out.runs[static_cast<size_t>(run)] =
            finish_run(e_all, e_track, e_settle, e_det, e_slew, post,
                       nis, nis_track, nees, nees_track, nees_att,
                       nees_att_track, bias_sumsq, bias_n);
    }
}

} // namespace sad
