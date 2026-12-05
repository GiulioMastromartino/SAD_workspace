#include "sad_sensor_catalogue_startracker.h"
#include "sad_timing.h"

#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <cstdint>

namespace sad {

namespace {
constexpr double kPi = 3.14159265358979323846;

inline double clampd(double x, double lo, double hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}

// 1-sigma attitude noise of one frame, from the lab's 1-D Lookup Table
// (flat interpolation over |w|, table sig_t3/3).
inline double band_sigma(const CatalogueStarTrackerParams& p, double w) {
    if (w <= p.rate_lo)  return p.sig3_low  / 3.0;
    if (w <= p.rate_mid) return p.sig3_mid  / 3.0;
    return p.sig3_high / 3.0;
}

// A_eps = A_SB' (I - [theta x]) A_SB : the sensor-frame bias expressed in the
// body axes, exactly the lab's st.A_eps, drawn once per run.
void draw_bias(CatalogueStarTrackerState& s) {
    const CatalogueStarTrackerParams& p = s.params;
    std::uniform_real_distribution<double> ud(-1.0, 1.0);
    const Vec3 th(ud(s.rng) * p.bias_max, ud(s.rng) * p.bias_max, ud(s.rng) * p.bias_max);
    s.bias_rotvec = th;
    Eigen::Matrix3d S;
    S <<      0.0, -th[2],  th[1],
          th[2],     0.0, -th[0],
         -th[1],   th[0],     0.0;
    s.A_eps = s.A_SB.transpose() * (Eigen::Matrix3d::Identity() - S) * s.A_SB;
    // Effective body-frame bias of the applied rotation (the measurement
    // is rotated by -theta about the body axis, so the filter's state
    // estimates -A_SB' theta).
    s.bias_body = -s.A_SB.transpose() * th;
}

// Keyed white noise: the same (run seed, frame index) gives the same draw in
// every configuration, so the one-head and two-head runs share the primary
// head's noise (CRN) without sharing the closed-loop state.
static inline std::uint64_t splitmix64(std::uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

// Run index that pairs the per-run bias with its own per-run white residual.
// Seeds recorded at calibration map to their own sample (CRN).  A seed outside
// the list picks a calibrated run block deterministically, so the bias and the
// residual still come from the *same* run.  This matters: the stored residual
// is the remainder of that run's frame error after its own bias, not a
// zero-mean white term.  Pooling residuals across runs (the previous fallback)
// inflated the frame median by ~3.9" and put the replica several MC sigmas
// outside the catalogue on fresh seeds.
static int perf_run_index(const CatalogueStarTrackerParams& p) {
    const std::size_t nr = p.perf_bias.size();
    if (nr == 0) return -1;
    if (!p.perf_seeds.empty()) {
        const auto it = std::find(p.perf_seeds.begin(), p.perf_seeds.end(),
                                  p.perf_seed);
        if (it != p.perf_seeds.end())
            return static_cast<int>(it - p.perf_seeds.begin());
    }
    const std::uint64_t h = splitmix64(
        static_cast<std::uint64_t>(p.perf_seed) * 0x9E3779B97F4A7C15ULL);
    return static_cast<int>(h % nr);
}

// Performance replica: draw the body bias from the calibrated samples.  The
// same (seed, sample list) reproduces the same bias, which is the per-run
// CRN the calibration was taken with.
static void draw_perf_bias(CatalogueStarTrackerState& s) {
    s.perf_bias_body.setZero();
    const auto& v = s.params.perf_bias;
    const int idx = perf_run_index(s.params);
    if (!v.empty() && idx >= 0 && static_cast<std::size_t>(idx) < v.size())
        s.perf_bias_body = v[static_cast<std::size_t>(idx)];
    s.bias_body = s.perf_bias_body;   // the KPI truth
    s.bias_rotvec.setZero();
    s.A_eps.setIdentity();
}

static Vec3 keyed_pick(unsigned seed, std::uint64_t frame,
                       const std::vector<Vec3>& v, int run, int run_len) {
    if (v.empty()) return Vec3::Zero();
    std::size_t lo = 0, n = v.size();
    if (run_len > 0) {
        const std::size_t blocks =
            v.size() / static_cast<std::size_t>(run_len);
        if (blocks > 0) {
            std::size_t b;
            if (run >= 0) {
                b = static_cast<std::size_t>(run) % blocks;
            } else {
                b = static_cast<std::size_t>(
                    splitmix64(static_cast<std::uint64_t>(seed) *
                               0x9E3779B97F4A7C15ULL) % blocks);
            }
            lo = b * static_cast<std::size_t>(run_len);
            n = static_cast<std::size_t>(run_len);
        }
    }
    const std::uint64_t h = splitmix64(
        (static_cast<std::uint64_t>(seed) << 32) ^
        (frame * 0x9E3779B97F4A7C15ULL));
    return v[lo + static_cast<std::size_t>(h % n)];
}

static Vec3 keyed_normal(unsigned seed, std::uint64_t frame, const Vec3& sigma) {
    std::mt19937_64 rng(splitmix64((static_cast<std::uint64_t>(seed) << 32) ^
                                   (frame * 0x9E3779B97F4A7C15ULL)));
    std::normal_distribution<double> nd(0.0, 1.0);
    return Vec3(nd(rng) * sigma[0], nd(rng) * sigma[1], nd(rng) * sigma[2]);
}

static Vec4 quat_from_rotvec(const Vec3& r) {
    const double a = r.norm();
    if (a < 1e-12) return Vec4(0, 0, 0, 1);
    const double s = std::sin(0.5 * a) / a;
    return Vec4(r[0] * s, r[1] * s, r[2] * s, std::cos(0.5 * a));
}

// sensor-from-body for a boresight given as (cant from +Z, azimuth from +X).
// The roll about the boresight is fixed by x_S = z_body x b / |...|, which is
// the lab's convention (x_S = body +Y at the lab mounting).
void build_ASB(CatalogueStarTrackerState& s) {
    s.A_SB = catalogue_ASB_from_angles(s.params.mount_cant_deg,
                                      s.params.mount_azim_deg);
}

void build_catalogue(CatalogueStarTrackerState& s) {
    const CatalogueStarTrackerParams& p = s.params;
    s.cat = catalogue_generate(p.n_cat, p.cat_seed);
}

int frames_per_step(const CatalogueStarTrackerParams& p, double dt) {
    if (!(p.sensor_ts > 0.0) || !(dt > 0.0)) return 1;
    const double n = std::round(p.sensor_ts / dt);
    return (n < 1.0) ? 1 : static_cast<int>(n);
}

} // namespace

std::vector<Vec3> catalogue_generate(int n_cat, unsigned seed) {
    const int n = std::max(1, n_cat);
    std::vector<Vec3> out(static_cast<std::size_t>(n));
    std::mt19937 rng(seed);
    std::normal_distribution<double> nd(0.0, 1.0);
    for (int i = 0; i < n; ++i) {
        Vec3 v(nd(rng), nd(rng), nd(rng));
        const double nv = v.norm();
        out[static_cast<std::size_t>(i)] =
            (nv > 1e-12) ? Vec3(v / nv) : Vec3(0, 0, 1);
    }
    return out;
}

Mat3 catalogue_ASB_from_angles(double cant_deg, double azim_deg) {
    const double c = cant_deg * kPi / 180.0;
    const double a = azim_deg * kPi / 180.0;
    const Vec3 b(std::sin(c) * std::cos(a), std::sin(c) * std::sin(a), std::cos(c));
    Vec3 x = Vec3(0.0, 0.0, 1.0).cross(b);          // z_body x boresight
    if (x.norm() < 1e-9) x = Vec3(1.0, 0.0, 0.0);   // boresight along +-z
    x.normalize();
    const Vec3 y = b.cross(x);
    Mat3 m;
    m.row(0) = x.transpose();
    m.row(1) = y.transpose();
    m.row(2) = b.transpose();
    return m;
}

Vec4 wahba_quat(const std::vector<Vec3>& s, const std::vector<Vec3>& v) {
    if (s.empty() || s.size() != v.size()) return Vec4(0, 0, 0, 1);
    Mat3 B = Mat3::Zero();
    for (std::size_t i = 0; i < s.size(); ++i) B += s[i] * v[i].transpose();

    const Mat3 S = B + B.transpose();
    const double sig = B.trace();
    const Vec3 Z(B(1, 2) - B(2, 1), B(2, 0) - B(0, 2), B(0, 1) - B(1, 0));

    Eigen::Matrix4d K;
    K << S(0, 0) - sig, S(0, 1),        S(0, 2),        Z[0],
         S(1, 0),        S(1, 1) - sig, S(1, 2),        Z[1],
         S(2, 0),        S(2, 1),       S(2, 2) - sig,  Z[2],
         Z[0],           Z[1],          Z[2],           sig;

    Eigen::SelfAdjointEigenSolver<Eigen::Matrix4d> es(K);
    if (es.info() != Eigen::Success) return Vec4(0, 0, 0, 1);
    Eigen::Vector4d q = es.eigenvectors().col(3);   // eigenvalues are ascending
    q.normalize();
    if (q[3] < 0.0) q = -q;
    return Vec4(q[0], q[1], q[2], q[3]);
}

void catalogue_startracker_init(CatalogueStarTrackerState& s,
                                const CatalogueStarTrackerParams& p) {
    s.params = p;
    s.rng.seed(p.seed);
    build_ASB(s);
    if (p.performance) {
        draw_perf_bias(s);
    } else {
        build_catalogue(s);
        draw_bias(s);
    }
    s.q_meas = Vec4(0, 0, 0, 1);
    s.valid = false;
    s.n_st = 0;
    s.sigma = 0.0;
    s.t = 0.0;
    s.sub = 0;
    s.k_ok = 0;
    s.t_next_acq = 0.0;
    s.failed = false;
    s.t_recover = 0.0;
    s.n_frames = 0;
    s.n_geom_ok = 0;
    s.sum_streak_px = 0.0;
    s.sum_sig_geom = 0.0;
    s.sum_n_st = 0;
}

void catalogue_startracker_reset(CatalogueStarTrackerState& s) {
    s.rng.seed(s.params.seed);
    build_ASB(s);
    if (s.params.performance) {
        draw_perf_bias(s);
    } else {
        draw_bias(s);
    }
    s.q_meas = Vec4(0, 0, 0, 1);
    s.valid = false;
    s.n_st = 0;
    s.sigma = 0.0;
    s.t = 0.0;
    s.sub = 0;
    s.k_ok = 0;
    s.t_next_acq = 0.0;
    s.failed = false;
    s.t_recover = 0.0;
    s.n_frames = 0;
    s.n_geom_ok = 0;
    s.sum_streak_px = 0.0;
    s.sum_sig_geom = 0.0;
    s.sum_n_st = 0;
}

// One sensor frame.  The caller decides how many frames fit in its step: the
// sensor frames at Ts = 0.2 s (5 Hz) whatever the kernel step is.  Folding this
// the other way round -- one frame per kernel call -- made the track phase
// frame at 1 Hz, so every measurement was up to a second old (0.06 deg of lag
// at the 0.06 deg/s track rate) and an Earth-limb transit looked like a
// single long outage instead of a run of dead frames.
static void frame_step(const CatalogueStarTrackerInput& u,
                       CatalogueStarTrackerState& s,
                       CatalogueStarTrackerOutput& y, double ts_frame) {
    const CatalogueStarTrackerParams& p = s.params;

    s.t += ts_frame;

    {
        const Mat3 A_BN = quat_to_dcm(quat_normalize(u.q_true));
        const Mat3 A_SN = s.A_SB * A_BN;                 // sensor-from-inertial
        const Vec3 b_N = A_SN.row(2).transpose();        // boresight z_S in N

        // ---- 1. stars, or the calibrated star-availability ----------------
        // The catalogue model selects real field stars here; the performance
        // replica replaces that (the expensive part) with the measured
        // too-few-stars probability.  The geometry below is shared.
        std::vector<Vec3> sel;
        int n_st = 0;
        if (!p.performance) {
            sel.reserve(static_cast<std::size_t>(p.n_max));
            const double cos_fov = std::cos(p.fov_half);
            for (const Vec3& v : s.cat) {
                if (static_cast<int>(sel.size()) >= p.n_max) break;
                if (b_N.dot(v) > cos_fov) sel.push_back(v);
            }
            n_st = static_cast<int>(sel.size());
        } else {
            std::uniform_real_distribution<double> ud(0.0, 1.0);
            n_st = (ud(s.rng) < 1.0 - clampd(p.perf_bad_stars, 0.0, 1.0))
                       ? p.n_max : 0;
        }

        // ---- 2. the geometry that decides whether the sensor can work ----
        const double w = u.omega_body.norm();

        // ---- exposure streak (opt-in) ------------------------------------
        // L = |omega| t_exp / IFOV; sigma_c = sqrt((L/sqrt12)^2+psf^2) IFOV.
        // L > streak_max_px loses stars (peak falls as 1/L), so n_st can fall
        // below n_min at high rate independently of the hard w_max gate.
        double streak_px = 0.0;
        double sig_geom  = 0.0;
        if (p.streak && p.streak_t_exp > 0.0 && p.streak_ifov > 0.0) {
            streak_px = w * p.streak_t_exp / p.streak_ifov;
            sig_geom = std::sqrt(streak_px * streak_px / 12.0 +
                                 p.streak_psf_sigma_px * p.streak_psf_sigma_px) *
                       p.streak_ifov;
            if (p.streak_max_px > 0.0 && streak_px > p.streak_max_px) {
                const double frac = p.streak_max_px / streak_px;
                const int kept = static_cast<int>(
                    std::floor(static_cast<double>(n_st) * frac));
                n_st = std::max(0, kept);
                if (!p.performance && static_cast<int>(sel.size()) > n_st)
                    sel.resize(static_cast<std::size_t>(n_st));
            }
        }

        double ang_sun = kPi;
        if (p.sun_excl_deg > 0.0 && u.sun_dir_i.norm() > 1e-9) {
            ang_sun = std::acos(clampd(b_N.dot(u.sun_dir_i.normalized()), -1.0, 1.0));
        }
        double ang_lim = kPi;
        const double rn = u.r_i.norm();
        if (p.earth_excl_deg > 0.0 && rn > 1e-9) {
            // boresight to the Earth limb: acos(-b.r/|r|) - asin(R_E/|r|)
            ang_lim = std::acos(clampd(-b_N.dot(u.r_i) / rn, -1.0, 1.0)) -
                      std::asin(clampd(p.r_earth / rn, -1.0, 1.0));
        }
        const double sun_lim   = p.sun_excl_deg   * kPi / 180.0;
        const double earth_lim = p.earth_excl_deg * kPi / 180.0;

        const bool ok_geom = (w < p.w_max) && (n_st >= p.n_min) &&
                             (p.sun_excl_deg   <= 0.0 || ang_sun > sun_lim) &&
                             (p.earth_excl_deg <= 0.0 || ang_lim > earth_lim);

        // lab model: the acquisition counter counts consecutive good frames
        s.n_frames += 1;
        if (ok_geom) {
            s.n_geom_ok += 1;
        } else {
            if (w >= p.w_max) s.n_bad_rate += 1;
            if (n_st < p.n_min) s.n_bad_stars += 1;
            if (p.sun_excl_deg > 0.0 && ang_sun <= sun_lim) s.n_bad_sun += 1;
            if (p.earth_excl_deg > 0.0 && ang_lim <= earth_lim) s.n_bad_earth += 1;
        }
        s.k_ok = ok_geom ? (s.k_ok + 1) : 0;
        const int k_acq = (ts_frame > 0.0)
            ? std::max(1, static_cast<int>(std::llround(p.t_acq / ts_frame)))
            : 1;
        const bool acquired = (s.k_ok >= k_acq);

        // ---- 3. the extra failure / acquisition / dropout modes -----------
        bool valid = acquired;

        if (s.failed) {
            if (s.t >= s.t_recover) {
                s.failed = false;
                s.k_ok = 0;                              // lost in space again
                s.t_next_acq = s.t + p.reacq_time;
            } else {
                valid = false;
                s.n_failed += 1;
            }
        }
        if (!s.failed && p.failure_rate > 0.0) {
            const double p_fail = 1.0 - std::exp(-p.failure_rate * ts_frame);
            std::uniform_real_distribution<double> ud(0.0, 1.0);
            if (ud(s.rng) < p_fail) {
                s.failed = true;
                double rec = p.reacq_time;
                if (p.reacq_time_sigma > 0.0) {
                    std::normal_distribution<double> nd(0.0, p.reacq_time_sigma / 3.0);
                    rec += nd(s.rng);
                }
                s.t_recover = s.t + std::max(rec, 0.0);
                valid = false;
            }
        }
        if (!s.failed && p.acq_rate > 0.0) {
            if (s.t < s.t_next_acq) {
                valid = false;
            } else {
                double interval = 1.0 / p.acq_rate;
                if (p.acq_rate_sigma > 0.0) {
                    std::normal_distribution<double> nd(0.0, p.acq_rate_sigma / 3.0);
                    interval += nd(s.rng);
                }
                s.t_next_acq = s.t + std::max(interval, 0.0);
            }
        }
        if (p.dropout_prob > 0.0) {
            std::uniform_real_distribution<double> ud(0.0, 1.0);
            if (ud(s.rng) < p.dropout_prob) {
                valid = false;
                s.n_dropout += 1;
            }
        }
        if (valid) {
            s.n_valid += 1;
        } else if (ok_geom && !acquired) {
            s.n_unacquired += 1;
        }

        // ---- 4. the measurement ------------------------------------------
        if (p.performance) {
            // The replica: truth rotated by the calibrated per-run bias
            // plus the per-axis white noise.  The keyed stream is per
            // (seed, frame), so the primary head's noise is identical in
            // the one-head and two-head runs; the secondary has its own
            // seed.  The filter's bias state sees the body-frame sample.
            if (valid) {
                const Vec3 noise = !p.perf_white.empty()
                    ? keyed_pick(p.seed, static_cast<std::uint64_t>(s.n_frames),
                                 p.perf_white, perf_run_index(p),
                                 p.perf_white_run_len)
                    : keyed_normal(p.seed,
                                   static_cast<std::uint64_t>(s.n_frames),
                                   p.perf_sigma);
                Vec3 err = -(s.perf_bias_body + noise);
                if (p.streak && sig_geom > 0.0) {
                    // the geometric streak term is a per-frame isotropic draw
                    err += keyed_normal(p.seed,
                                        static_cast<std::uint64_t>(s.n_frames) ^
                                            0x5DEECE66DULL,
                                        Vec3::Constant(sig_geom));
                }
                s.q_meas = quat_mul(quat_normalize(u.q_true),
                                    quat_from_rotvec(err));
                y.err_vs_input_deg = err.norm() * 180.0 / M_PI;
                y.sig_star_rad = p.perf_sigma.norm() / std::sqrt(3.0);
            } else {
                s.q_meas = quat_normalize(u.q_true);
            }
            s.valid = valid;
            s.n_st = n_st;
            s.sigma = (p.streak && sig_geom > 0.0)
                ? std::sqrt(p.perf_sigma_report * p.perf_sigma_report +
                            sig_geom * sig_geom)
                : p.perf_sigma_report;
        } else {
        double sig_att = std::max(band_sigma(p, w), p.sigma_static);
        if (p.streak && sig_geom > 0.0) {
            sig_att = std::sqrt(sig_att * sig_att + sig_geom * sig_geom);
        }
        const double n_avg = static_cast<double>(p.n_cat) *
                             (1.0 - std::cos(p.fov_half)) / 2.0;
        const double k_n = std::sqrt(std::max(1.0, n_avg));   // the lab's k_N
        // The lab's k_N belongs on the *output*: the per-star observation noise
        // has to be sigma_att / sqrt(N_avg) for the field average to deliver
        // sigma_att.  Multiplying by k_N instead inflated the frame error by N_avg
        // (measured 131" for a 20.6" spec at 12 stars/frame).
        const double sig_star = sig_att / k_n * p.noise_scale;

        if (valid && n_st >= std::max(1, p.n_min)) {
            std::normal_distribution<double> nd(0.0, 1.0);
            std::vector<Vec3> o_m(sel.size());
            for (std::size_t i = 0; i < sel.size(); ++i) {
                const Vec3 o_id = A_BN * sel[i];
                // Normalise the observed star direction.  The noise is drawn on
                // all three components, so without this the *radial* component
                // (parallel to the star) enters the Wahba as a length error and
                // the 1/sqrt(N) averaging over the field is lost -- measured as a
                // factor ~6 in the frame error.
                o_m[i] = (s.A_eps * o_id +
                          sig_star * Vec3(nd(s.rng), nd(s.rng), nd(s.rng))).normalized();
            }
            s.q_meas = wahba_quat(o_m, sel);
            {
                const Vec4 dq = quat_mul(quat_normalize(u.q_true), quat_conj(s.q_meas));
                const double vn = std::sqrt(dq[0]*dq[0] + dq[1]*dq[1] + dq[2]*dq[2]);
                y.err_vs_input_deg = 2.0 * std::atan2(vn, std::fabs(dq[3])) * 180.0 / M_PI;
                y.sig_star_rad = sig_star;
            }
        } else {
            // Held measurement for the frames the filter must ignore; models
            // 0 and 1 report the truth here, and the filter never uses it.
            s.q_meas = quat_normalize(u.q_true);
        }
        s.valid = valid;
        s.n_st = n_st;
        s.sigma = sig_att * p.sigma_report_scale;
        }

        s.sum_streak_px += streak_px;
        s.sum_sig_geom += sig_geom;
        s.sum_n_st += n_st;
        y.streak_px = streak_px;
        y.sig_geom = sig_geom;
    }

    y.valid = s.valid;
    y.q_meas = s.q_meas;
    y.sigma = s.sigma;
    y.n_st = s.n_st;
    y.fresh = true;
}

void catalogue_startracker_step(const CatalogueStarTrackerInput& u,
                                CatalogueStarTrackerState& s,
                                CatalogueStarTrackerOutput& y, double dt) {
    SAD_TIME(TStarTracker);
    const CatalogueStarTrackerParams& p = s.params;
    const double ts = (p.sensor_ts > 0.0) ? p.sensor_ts : dt;
    if (dt >= 1.5 * ts) {
        // Several frames fit inside the call: produce them all, return the last.
        // (The truth input is held over the kernel step, so they differ only in
        // their noise and in the frame time -- exactly the sampling the flight
        // software sees, and it keeps the last frame fresh.)
        int n = static_cast<int>(std::lround(dt / ts));
        if (n < 1) n = 1;
        if (n > 50) n = 50;
        const double dt_frame = dt / static_cast<double>(n);
        for (int i = 0; i < n; ++i) frame_step(u, s, y, dt_frame);
        return;
    }
    // The call is faster than the frame period: hold the frame and produce a
    // new one every nf-th call, so the sensor stays at Ts = 0.2 s (5 Hz) no
    // matter how finely the kernel is stepped.
    const int nf = (dt < 0.5 * ts) ? std::max(1, static_cast<int>(std::lround(ts / dt))) : 1;
    const bool fire = (s.sub == 0);
    s.sub = (s.sub + 1) % nf;
    if (fire) {
        frame_step(u, s, y, dt * static_cast<double>(nf));
    } else {
        y.valid = s.valid;
        y.q_meas = s.q_meas;
        y.sigma = s.sigma;
        y.n_st = s.n_st;
        y.fresh = false;
    }
}

} // namespace sad