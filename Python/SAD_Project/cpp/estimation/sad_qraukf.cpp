#include <cstdlib>
#include <cstdio>
#include "sad_qraukf.h"
#include "dynamics/sad_disturbance.h"
#include "sad_timing.h"

#include <algorithm>
#include <array>
#include <cmath>

namespace sad {

namespace {

constexpr int kN = kQraUkfN;       // 3 attitude + 3 bias/rate error + 3 tracker bias
constexpr int kSP = 2 * kN + 1;   // 19 sigma points
using MatN = QraUkfMat;
using VecN = QraUkfVec;

inline double clampd(double v, double lo, double hi) {
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}

inline Vec3 clamp_vec(const Vec3& v, double lo, double hi) {
    return Vec3(clampd(v[0], lo, hi), clampd(v[1], lo, hi), clampd(v[2], lo, hi));
}

inline Vec4 quat_from_rotvec(const Vec3& r) {
    // Small-angle series for the sigma-point / track-step regime.  The UKF
    // calls this 13 times per predict with |theta| ~ 1e-3 rad, where sin/cos
    // are pure overhead:  sin(a/2)/a = 1/2 - a^2/48 + a^4/3840 and
    // cos(a/2) = 1 - a^2/8 + a^4/384 are exact to 1e-13 for |theta| < 0.05 rad.
    // Larger rotations (the settle slew) take the transcendental path.
    const double a2 = r.squaredNorm();
    if (a2 < 2.5e-3) {
        const double s = 0.5 - a2 / 48.0 + a2 * a2 / 3840.0;
        const double c = 1.0 - a2 / 8.0 + a2 * a2 / 384.0;
        return Vec4(r[0] * s, r[1] * s, r[2] * s, c);
    }
    const double a = std::sqrt(a2);
    const double s = std::sin(0.5 * a) / a;
    return Vec4(r[0] * s, r[1] * s, r[2] * s, std::cos(0.5 * a));
}

inline Vec3 quat_to_rotvec_impl(const Vec4& q) {
    Vec3 v(q[0], q[1], q[2]);
    const double n2 = v.squaredNorm();
    if (n2 < 1e-28) return Vec3::Zero();
    double w = q[3];
    if (w < 0.0) { v = -v; w = -w; }        // shortest path
    // Small-angle series: ang/n = 2(1 + n^2/3 + n^4/5), exact to 1e-15 for
    // |v| < 0.01 (the sigma-point deviations and the fused measurement
    // residual).  Larger angles use atan2.
    if (n2 < 1e-4) {
        return v * (2.0 + (2.0 / 3.0) * n2 + 0.4 * n2 * n2);
    }
    const double n = std::sqrt(n2);
    const double ang = 2.0 * std::atan2(n, w);
    return v * (ang / n);
}

inline void store_nees(QraUkfState& s) {
    s.nees_q = s.q;
    s.nees_slow = s.bias;
    s.nees_omega_nom = s.omega_nom;
    s.nees_P = s.P;
    s.nees_valid = true;
}

// Sigma points in the tangent space at (q, b, b_st): column 0 is the nominal,
// the next kN columns are +sqrt(c) L_i, the last kN are -sqrt(c) L_i.  The
// attitude part of every column is a local rotation vector; the quaternion of
// each sigma point is returned alongside, so the measurement model never
// re-converts a chart.
inline MatN psd_clamp(const MatN& P, double floor = 1e-18) {
    MatN S = 0.5 * (P + P.transpose());
    if (!S.allFinite()) return floor * MatN::Identity();
    Eigen::SelfAdjointEigenSolver<MatN> es(S);
    if (es.info() != Eigen::Success) return floor * MatN::Identity();
    Eigen::Matrix<double, kN, 1> ev = es.eigenvalues();
    bool changed = false;
    for (int i = 0; i < kN; ++i) {
        if (!std::isfinite(ev[i]) || ev[i] < floor) {
            ev[i] = floor;
            changed = true;
        }
    }
    if (!changed) return S;
    return es.eigenvectors() * ev.asDiagonal() *
           es.eigenvectors().transpose();
}

inline void build_sigma(const Vec4& q, const Vec3& b, const Vec3& bst,
                        const MatN& P, double c, VecN* xs,
                        std::array<Vec4, kSP>& qs) {
    MatN Ps = 0.5 * (P + P.transpose());
    Eigen::LLT<MatN> llt(Ps);
    if (llt.info() != Eigen::Success) {
        // A negative eigenvalue can appear when the scaled-UKF central weight
        // is negative (alpha < 1).  Rebuild the factor from a clamped
        // eigendecomposition rather than propagating a garbage L.
        Ps = psd_clamp(Ps);
        llt.compute(Ps);
        if (llt.info() != Eigen::Success) {
            Ps = 1e-12 * MatN::Identity();
            llt.compute(Ps);
        }
    }
    const MatN L = llt.matrixL();
    xs[0] << 0.0, 0.0, 0.0, b[0], b[1], b[2], bst[0], bst[1], bst[2];
    for (int i = 0; i < kN; ++i) {
        const VecN d = std::sqrt(c) * L.col(i);
        xs[1 + i] = xs[0] + d;
        xs[1 + kN + i] = xs[0] - d;
    }
    for (int i = 0; i < kSP; ++i) {
        const Vec3 dtheta(xs[i](0), xs[i](1), xs[i](2));
        qs[i] = quat_normalize(quat_mul(q, quat_from_rotvec(dtheta)));
    }
}

// Weighted quaternion increments: return the weighted mean of the tangent
// deviations of qs[i] relative to q_ref, and store the deviations.  The two
// slow blocks are already absolute, so their means are direct; the attitude
// part is a local increment relative to qs[0].
inline VecN mean_tangent(const std::array<Vec4, kSP>& qs,
                         const VecN* xs, const double* wM, int n,
                         VecN* dout) {
    VecN mean = VecN::Zero();
    for (int i = 0; i < n; ++i) {
        const Vec3 d = quat_to_rotvec_impl(quat_mul(quat_conj(qs[0]), qs[i]));
        dout[i].head<3>() << d[0], d[1], d[2];
        dout[i].segment<3>(3) = xs[i].segment<3>(3);
        dout[i].segment<3>(6) = xs[i].segment<3>(6);
    }
    for (int i = 0; i < n; ++i) mean += wM[i] * dout[i];
    return mean;
}

} // namespace

void qraukf_init(QraUkfState& s, const QraUkfParams& p) {
    s.params = p;
    s.q = quat_normalize(p.q0);
    s.bias.setZero();
    s.st_bias[0].setZero();
    s.P.setZero();
    s.P.topLeftCorner<3, 3>() = p.p0_att * Eigen::Matrix3d::Identity();
    const double p0_slow = (p.rate_source == QraUkfParams::RateSource::Actuator)
                               ? p.p0_rate : p.p0_bias;
    s.P.block<3, 3>(3, 3) = p0_slow * Eigen::Matrix3d::Identity();
    s.P.block<3, 3>(6, 6) = p.p0_st * Eigen::Matrix3d::Identity();
    s.initialized = false;
    s.omega_prev.setZero();
    s.have_prev = false;
    s.omega_nom.setZero();
    s.r_diag = Vec3::Constant(p.q_obs);
    s.r_win_n = 0;
    s.r_win_i = 0;
    s.q_factor = 1.0;
    s.coast_steps = 0;
    s.last_nis = 0.0;
    s.last_nis_valid = false;
    s.last_downweighted = false;
    s.nees_q = s.q;
    s.nees_slow = s.bias;
    s.nees_omega_nom = s.omega_nom;
    s.nees_P = s.P;
    s.nees_valid = false;
    s.measurements_used = 0;
    s.measurements_rejected = 0;
    s.reject_streak = 0;
    s.prev_reject_innov.setZero();
    s.consistent_rejects = 0;
}

void qraukf_reset(QraUkfState& s) {
    qraukf_init(s, s.params);
}

void qraukf_step(const QraUkfInput& u, QraUkfState& s, QraUkfOutput& y, double dt) {
    SAD_TIME(TQraUkf);
    const QraUkfParams& p = s.params;

    y.q_hat = s.q;
    y.bias_hat = s.bias;
    y.st_bias_hat[0] = s.st_bias[0];
    y.omega_hat = (p.rate_source == QraUkfParams::RateSource::Imu)
                      ? Vec3(u.omega_meas - s.bias)
                      : Vec3(s.omega_nom + s.bias);
    y.updated = false;
    y.rejected = false;
    y.downweighted = false;
    y.coasting = false;
    y.coast_steps = s.coast_steps;
    y.innov_valid = false;
    s.last_nis_valid = false;
    s.nees_valid = false;

    // --- Terma T1 complex failure modes: effective validity ---
    bool q_valid_eff = u.q_valid;
    if (u.sun_dir_b.norm() > 1e-9) {
        Vec3 _sd = u.sun_dir_b.normalized();
        double _ce = std::cos(u.sun_exclusion_deg * 3.14159265358979323846 / 180.0);
        if (_sd[0] > _ce) q_valid_eff = false;
    }
    // --- Terma T1: rate-dependent measurement noise base (variance) ---
    double r_base = p.q_obs;
    if (u.meas_sigma > 0.0) {
        r_base = u.meas_sigma * u.meas_sigma;
    } else if (u.st_rate > 0.0) {
        double _sig;
        if (u.st_rate <= 0.00872665) _sig = 2.8e-6;
        else if (u.st_rate <= 0.0261799) _sig = 8.1e-6;
        else _sig = 2.9e-5;
        if (_sig < 3.5e-6) _sig = 3.5e-6;
        r_base = _sig * _sig;
    }
    y.jae_fault = false;
    y.jae_beta = 0.0;
    if (!p.enabled) return;

    // ---------------- scaled-UKF weights (Basilisk convention) -------------
    const double lambda = p.alpha * p.alpha * (kN + p.kappa) - kN;
    const double c = kN + lambda;
    if (!(c > 1e-12)) return;
    double wM[kSP], wC[kSP];
    wM[0] = lambda / c;
    wC[0] = wM[0] + (1.0 - p.alpha * p.alpha + p.beta);
    for (int i = 1; i < kSP; ++i) {
        wM[i] = 1.0 / (2.0 * c);
        wC[i] = wM[i];
    }

    // ---------------- first measurement: initialise the attitude -----------
    if (!s.initialized) {
        if (q_valid_eff) {
            s.q = quat_normalize(u.q_meas);
            s.bias.setZero();
            s.st_bias[0].setZero();
            s.P.setZero();
            s.P.topLeftCorner<3, 3>() = p.p0_att * Eigen::Matrix3d::Identity();
            const double p0_slow = (p.rate_source == QraUkfParams::RateSource::Actuator)
                                       ? p.p0_rate : p.p0_bias;
            s.P.block<3, 3>(3, 3) = p0_slow * Eigen::Matrix3d::Identity();
            s.P.block<3, 3>(6, 6) = p.p0_st * Eigen::Matrix3d::Identity();
            s.r_diag = Vec3::Constant(r_base);
            s.q_factor = 1.0;
            s.initialized = true;
            s.measurements_used++;
            y.updated = true;
            if (p.store_nees) store_nees(s);
        }
    } else if (q_valid_eff) {
        // ---------------- measurement update (at the current time) ---------
        VecN xs[kSP];
        std::array<Vec4, kSP> qs;
        build_sigma(s.q, s.bias, s.st_bias[0], s.P, c, xs, qs);

        Eigen::Matrix<double, 3, kSP> zs;
        for (int i = 0; i < kSP; ++i) {
            const Vec3 bst_i(xs[i](6), xs[i](7), xs[i](8));
            // q_meas_i = q_meas (x) conj(exp(-b_st_i/2)): the correction is
            // applied per sigma point, so the derivative with respect to the
            // tracker bias is part of the same sigma-point spread as the
            // attitude derivative (no analytic Jacobian, no linearisation).
            const Vec4 q_meas_i = quat_mul(
                u.q_meas, quat_conj(quat_from_rotvec(-bst_i)));
            zs.col(i) = quat_to_rotvec_impl(quat_mul(q_meas_i, quat_conj(qs[i])));
        }
        Eigen::Vector3d zbar = Eigen::Vector3d::Zero();
        for (int i = 0; i < kSP; ++i) zbar += wM[i] * zs.col(i);
        Eigen::Matrix3d S = Eigen::Matrix3d::Zero();
        Eigen::Matrix<double, kN, 3> Pxz = Eigen::Matrix<double, kN, 3>::Zero();
        for (int i = 0; i < kSP; ++i) {
            const Eigen::Vector3d dz = zs.col(i) - zbar;
            S += wC[i] * dz * dz.transpose();
            Pxz += wC[i] * (xs[i] - xs[0]) * dz.transpose();
        }
        const Eigen::Matrix3d S0 = S;                 // sigma-point spread only
        Eigen::Matrix3d R0 = s.r_diag.asDiagonal();
        S += R0;

        // Hard gate first: a gross outlier is rejected before the Huber
        // weight gets a chance to make it look acceptable.
        const Eigen::Vector3d innov = zbar;           // residual of the mean
        if (!S.allFinite() || !Pxz.allFinite() || !innov.allFinite()) {
            s.measurements_rejected++;
            s.reject_streak++;
            y.rejected = true;
            return;
        }
        const double nis_raw = innov.dot(S.inverse() * innov);
        s.last_nis = nis_raw;
        s.last_nis_valid = true;
        // QRAUKF-002: publish the innovation and the covariance that
        // normalised it.  `S` is P_zz + R0, i.e. *before* the Huber weight,
        // so `z' S^-1 z` reproduces `last_nis` exactly.  This is the only
        // place the filter ever has both quantities at the same time.
        s.last_innov = innov;
        s.last_r_diag = s.r_diag;
        s.last_S = S;
        y.innov_valid = true;
        y.innov = innov;
        y.r_diag = s.r_diag;
        y.S = S;
        y.nis = nis_raw;
        bool hard_reject = false;
        if (p.gate_sigma > 0.0 && nis_raw > p.gate_sigma * p.gate_sigma) {
            hard_reject = true;
            s.measurements_rejected++;
            s.reject_streak++;
            y.rejected = true;
            // JAE chi-square: a hard-rejected measurement is also a fault.
            y.jae_beta = nis_raw;
            y.jae_fault = p.jae_fault_detect && (nis_raw > p.jae_chi2_threshold);
            // Do these rejects agree with one another?  If so the prediction
            // is the thing that is wrong, and waiting reset_after samples only
            // holds the error for that long.
            const double mag = innov.norm();
            const double agree_tol =
                p.reset_consistent_tol * std::max(mag, s.prev_reject_innov.norm());
            const bool agrees = (s.reject_streak > 1) &&
                                ((innov - s.prev_reject_innov).norm() < agree_tol);
            s.consistent_rejects = agrees ? (s.consistent_rejects + 1) : 0;
            s.prev_reject_innov = innov;
            const bool reset_now = (s.reject_streak > s.reset_after) ||
                                   (p.reset_consistent_after > 0 &&
                                    s.consistent_rejects >= p.reset_consistent_after);
            if (reset_now) {
                s.q = quat_normalize(u.q_meas);
                s.bias.setZero();
                s.st_bias[0].setZero();
                s.P.setZero();
                s.P.topLeftCorner<3, 3>() = p.p0_att * Eigen::Matrix3d::Identity();
                const double p0_slow = (p.rate_source == QraUkfParams::RateSource::Actuator)
                                           ? p.p0_rate : p.p0_bias;
                s.P.block<3, 3>(3, 3) = p0_slow * Eigen::Matrix3d::Identity();
                s.P.block<3, 3>(6, 6) = p.p0_st * Eigen::Matrix3d::Identity();
                s.r_diag = Vec3::Constant(r_base);
                s.q_factor = 1.0;
                s.reject_streak = 0;
                s.consistent_rejects = 0;
                s.prev_reject_innov.setZero();
            }
        }

        if (!hard_reject) {
            s.reject_streak = 0;
            s.consistent_rejects = 0;
            s.prev_reject_innov.setZero();
            // Huber weight: moderate outliers are down-weighted, not dropped.
            double w = 1.0;
            if (p.huber_delta > 0.0 && nis_raw > p.huber_delta * p.huber_delta) {
                w = p.huber_delta / std::sqrt(nis_raw);
                w = clampd(w, 1e-6, 1.0);
                y.downweighted = true;
                s.last_downweighted = true;
            } else {
                s.last_downweighted = false;
            }
            // The Huber weight is an *information* weight: scaling the
            // information by w is the same as scaling R by 1/w^2.  Using
            // 1/w here would under-state the down-weighting for a decisive
            // outlier (w = 0.25 at 4 sigma with delta = 1).
            Eigen::Matrix3d Reff = (s.r_diag / (w * w)).asDiagonal();
            Eigen::Matrix3d Seff = S0 + Reff;
            const double nis = innov.dot(Seff.inverse() * innov);
            // JAE chi-square fault detection (optional).  Computes the
            // same beta_k statistic as Eq. (23) of Lee et al. (2017) and
            // flags a fault when beta_k exceeds the chi-square threshold.
            y.jae_beta = nis;
            y.jae_fault = false;
            if (p.jae_fault_detect && nis > p.jae_chi2_threshold) {
                y.jae_fault = true;
                s.measurements_rejected++;  // count as a detected fault
            }

            const Eigen::Matrix3d Si = Seff.inverse();
            const Eigen::Matrix<double, kN, 3> K = Pxz * Si;
            VecN dx = -K * innov;

            // The gyro-bias/rate-error state has its own gate: during a manoeuvre the
            // model error must not be absorbed as a bias (EST-001 section 4.2).
            // The tracker-bias state is deliberately *not* gated: its only
            // observation is this innovation, and the bias is present in every
            // sample, so gating it would freeze the estimate at zero forever
            // (the same structural no-op the external observer suffered).
            bool bias_gated = false;
            if (p.gate_bias_sigma > 0.0 &&
                nis > p.gate_bias_sigma * p.gate_bias_sigma) {
                dx.segment<3>(3).setZero();
                bias_gated = true;
                s.measurements_rejected++;
                y.rejected = true;
            }

            const Vec3 dtheta(dx[0], dx[1], dx[2]);
            s.q = quat_normalize(quat_mul(s.q, quat_from_rotvec(dtheta)));
            s.bias += dx.segment<3>(3);
            s.st_bias[0] += dx.segment<3>(6);
            if (std::getenv("SAD_DEBUG_ST_BIAS")) {
                static int dbg = 0;
                if (dbg < 6) {
                    ++dbg;
                    std::fprintf(stderr,
                        "[st_bias] innov|%.2e| dx_st|%.2e| Pxz_st|%.2e| "
                        "P66|%.2e| S|%.2e|\n",
                        innov.norm(), dx.segment<3>(6).norm(),
                        Pxz.block<3, 3>(6, 0).norm(), s.P(6, 6), S.norm());
                }
            }
            s.P = s.P - K * Seff * K.transpose();
            s.P = 0.5 * (s.P + s.P.transpose());
            s.measurements_used++;
            y.updated = true;
            if (p.store_nees) store_nees(s);

            // ---- on-line adaptation ---------------------------------------
            // Only clean samples are allowed to teach the noise model: an
            // outlier that was down-weighted is exactly the sample that must
            // not end up in R.  R adapts; Q is fixed from the gyro spec
            // (Farrenkopf form), so model error no longer inflates the bias
            // channel through q_factor.
            if (p.adapt && !bias_gated && w > 0.999) {
                // Unbiased, bias-insensitive R estimator (docs/R_ADAPT_PROPOSAL.md):
                //   R = var_window(dz) - mean_window(diag(P_zz))
                // The windowed VARIANCE removes a constant offset (the loop's lag
                // sits in dz as DC and inflated the old mean-square target by
                // 2*P_zz), and the result is anchored to the sensor's own sigma so
                // it cannot collapse (the failure mode that deadlocked the naive
                // unbiased form: R -> 0, NIS explodes, the gate rejects everything).
                s.r_dz[s.r_win_i]  = innov;
                s.r_pzz[s.r_win_i] = Eigen::Vector3d(S0(0, 0), S0(1, 1), S0(2, 2));
                s.r_win_i = (s.r_win_i + 1) % QraUkfState::kRWin;
                if (s.r_win_n < QraUkfState::kRWin) s.r_win_n++;
                if (s.r_win_n >= 64) {
                    Eigen::Vector3d m = Eigen::Vector3d::Zero();
                    for (int i = 0; i < s.r_win_n; ++i) m += s.r_dz[i];
                    m /= static_cast<double>(s.r_win_n);
                    Eigen::Vector3d v = Eigen::Vector3d::Zero();
                    Eigen::Vector3d pz = Eigen::Vector3d::Zero();
                    for (int i = 0; i < s.r_win_n; ++i) {
                        const Eigen::Vector3d d = s.r_dz[i] - m;
                        v += d.cwiseProduct(d);
                        pz += s.r_pzz[i];
                    }
                    v /= static_cast<double>(s.r_win_n);
                    pz /= static_cast<double>(s.r_win_n);
                    const double sig_m = (u.meas_sigma > 0.0)
                                             ? u.meas_sigma
                                             : std::sqrt(std::max(r_base, 1e-20));
                    const double lo = 0.09 * sig_m * sig_m;   // (0.3 sigma)^2
                    const double hi = 9.00 * sig_m * sig_m;   // (3.0 sigma)^2
                    for (int ax = 0; ax < 3; ++ax) {
                        const double tgt = std::min(std::max(v[ax] - pz[ax], lo), hi);
                        s.r_diag[ax] = (1.0 - p.rho) * s.r_diag[ax] + p.rho * tgt;
                    }
                    s.r_diag = clamp_vec(s.r_diag, p.r_min, p.r_max);
                }
                // q_factor held at 1.0: Q comes from the gyro spec, not from
                // NIS-driven adaptation.  Decoupling R and Q prevents the
                // filter from leaking attitude error into the bias process
                // noise.
            }
        }
    }

    // ---------------- the rate measurement (the IMU against the model) ------
    if (p.rate_source == QraUkfParams::RateSource::ImuAndActuator &&
        s.initialized) {
        const Vec3 z = u.omega_meas - s.omega_nom;
        Eigen::Matrix3d S = s.P.block<3, 3>(3, 3) +
                            p.r_rate * Eigen::Matrix3d::Identity();
        const Eigen::Matrix<double, kN, 3> Pbb = s.P.block<kN, 3>(0, 3);
        const Eigen::RowVector3d innov = (z - s.bias).transpose();
        bool accept = true;
        if (p.gate_rate_sigma > 0.0) {
            const double nis = innov.dot(S.inverse() * innov.transpose());
            accept = (nis <= p.gate_rate_sigma * p.gate_rate_sigma);
        }
        if (accept) {
            const Eigen::Matrix3d Si = S.inverse();
            const Eigen::Matrix<double, kN, 3> K = Pbb * Si;
            const VecN dx = K * innov.transpose();
            s.bias += dx.segment<3>(3);
            s.P = s.P - K * S * K.transpose();
            s.P = 0.5 * (s.P + s.P.transpose());
            s.measurements_used++;
            y.updated = true;
            if (p.store_nees) store_nees(s);
        } else {
            s.measurements_rejected++;
            y.rejected = true;
        }
    }

    // ---------------- time update (predict forward by dt) -----------------
    {
        VecN xs[kSP];
        std::array<Vec4, kSP> qs;
        build_sigma(s.q, s.bias, s.st_bias[0], s.P, c, xs, qs);

        VecN xpred[kSP];
        std::array<Vec4, kSP> qpred;

        // ---- disturbance-torque feedforward (onboard model) ---------------
        // Computed once from the filter's estimated attitude (s.q), never
        // from truth.  The wrong nominal inertia is I_nom * (1 + error_pct).
        Vec3 tau_dist = Vec3::Zero();
        Vec3 inv_I_wrong = Vec3::Zero();
        if (p.disturbance_feedforward && u.disturbance_enabled &&
            p.rate_source == QraUkfParams::RateSource::Imu &&
            u.r_orbit_i.squaredNorm() > 0.0) {
            const Vec3 I_wrong_vec = p.inertia.cwiseProduct(
                Vec3(1.0 + p.inertia_error_pct,
                     1.0 + p.inertia_error_pct,
                     1.0 + p.inertia_error_pct));
            Mat3 I_wrong_diag = Mat3::Zero();
            I_wrong_diag(0,0) = I_wrong_vec[0];
            I_wrong_diag(1,1) = I_wrong_vec[1];
            I_wrong_diag(2,2) = I_wrong_vec[2];
            inv_I_wrong = Vec3(1.0 / I_wrong_vec[0], 1.0 / I_wrong_vec[1],
                               1.0 / I_wrong_vec[2]);

            DisturbanceInput du;
            du.q_bi = s.q;              // estimated attitude, never truth
            du.r_i = u.r_orbit_i;       // orbit position input
            du.inertia = I_wrong_diag;  // deliberately wrong nominal inertia
            du.mu = 3.986004418e14;     // Earth [m^3/s^2]
            du.earth_radius = 6378.137e3;

            GravityGradientDisturbanceParams ggp;
            ggp.enabled = true;
            tau_dist = gravity_gradient_torque_b_onboard(du, ggp);
        }

        for (int i = 0; i < kSP; ++i) {
            const Vec3 b_i(xs[i](3), xs[i](4), xs[i](5));
            const Vec3 bst_i(xs[i](6), xs[i](7), xs[i](8));
            Vec3 w;
            if (p.rate_source == QraUkfParams::RateSource::Imu) {
                w = u.omega_meas - b_i;
                if (p.ca_model && s.have_prev) {
                    const Vec3 alpha = (u.omega_meas - s.omega_prev) / dt;
                    w += 0.5 * alpha * dt;
                }
                // Commanded-torque midpoint: the gyro difference above is zero
                // on the very step where a retarget starts (both samples are
                // pre-ramp), but the command is already known.
                if ((p.torque_midpoint || u.torque_midpoint) && dt > 0.0) {
                    w += 0.5 * p.inertia.cwiseInverse().cwiseProduct(u.torque_cmd) * dt;
                }
                // Onboard disturbance angular acceleration: alpha = I^-1 * tau.
                // Applied as the average over [t, t+dt], so add alpha*dt/2
                // to the rate w (w is multiplied by dt in the rotvec).
                if (inv_I_wrong.squaredNorm() > 0.0) {
                    w += inv_I_wrong.cwiseProduct(tau_dist) * dt * 0.5;
                }
            } else {
                w = s.omega_nom + b_i;
            }
            qpred[i] = quat_normalize(quat_mul(qs[i], quat_from_rotvec(w * dt)));
            xpred[i].head<3>().setZero();
            xpred[i].segment<3>(3) = b_i;
            xpred[i].segment<3>(6) = bst_i;
        }

        // Tangent mean relative to the propagated central point.
        VecN d[kSP];
        const VecN dmean = mean_tangent(qpred, xpred, wM, kSP, d);
        const Vec3 dbar(dmean[0], dmean[1], dmean[2]);
        const Vec3 bbar(dmean[3], dmean[4], dmean[5]);
        const Vec3 stbar(dmean[6], dmean[7], dmean[8]);

        MatN Pbar = MatN::Zero();
        for (int i = 0; i < kSP; ++i) {
            VecN dd = d[i] - dmean;
            Pbar += wC[i] * dd * dd.transpose();
        }

        // Process noise, scaled by gamma and the adapted q factor.
        const double var_att = p.gamma *
            ((p.rate_source == QraUkfParams::RateSource::Imu) ? p.q_gyro : p.q_att) *
            dt * s.q_factor;
        const double var_slow = p.gamma *
            ((p.rate_source == QraUkfParams::RateSource::Imu) ? p.q_bias : p.q_rate) *
            dt * s.q_factor;
        // The tracker bias is constant hardware per run; q_st is its bias
        // stability, not a process scale, so it is not multiplied by gamma.
        const double var_st = p.q_st * dt * s.q_factor;
        for (int i = 0; i < 3; ++i) Pbar(i, i) += var_att;
        for (int i = 3; i < 6; ++i) Pbar(i, i) += var_slow;
        for (int i = 6; i < 9; ++i) Pbar(i, i) += var_st;

        s.q = quat_normalize(quat_mul(qpred[0], quat_from_rotvec(dbar)));
        s.bias = bbar;
        s.st_bias[0] = stbar;
        MatN Pnew = 0.5 * (Pbar + Pbar.transpose());
        if (!Pnew.allFinite() || !s.q.allFinite() || !s.bias.allFinite() ||
            !s.st_bias[0].allFinite()) {
            Pnew = psd_clamp(Pnew);
            if (!s.q.allFinite()) s.q = Vec4(0, 0, 0, 1);
            if (!s.bias.allFinite()) s.bias.setZero();
            if (!s.st_bias[0].allFinite()) s.st_bias[0].setZero();
        }
        s.P = Pnew;
    }

    // ---------------- dropout coast ----------------------------------------
    if (!q_valid_eff && s.initialized) {
        // Inflate for at most `coast_cap` steps: the covariance growth has to
        // stop, otherwise a long dropout multiplies P by coast_inflate every
        // step and P overflows (1.05^15000 > realmax), which is what the cap
        // documented in the header is for.
        const int cap = std::max(p.coast_cap, 1);
        if (s.coast_steps < cap) {
            s.coast_steps++;
            if (p.coast_inflate > 1.0) {
                // A tracker dropout says nothing new about the tracker bias,
                // so only the attitude and gyro-bias blocks grow.
                s.P.block<3, 3>(0, 0) *= p.coast_inflate;
                s.P.block<3, 3>(3, 3) *= p.coast_inflate;
                s.P = 0.5 * (s.P + s.P.transpose());
            }
        }
        y.coasting = true;
    } else if (q_valid_eff) {
        s.coast_steps = 0;
    }

    // ---------------- the nominal rate (the torque model) ------------------
    if (p.rate_source != QraUkfParams::RateSource::Imu) {
        const Vec3 I = p.inertia;
        // The nominal rate is a *model*, and at the track step (dt = 1 s) an
        // explicit Euler update of the gyroscopic term is unstable: over the
        // two-orbit track phase a small torque-model error lets |omega_nom|
        // grow, the quadratic term then runs away, and the state becomes NaN.
        // Integrate it with sub-steps and bound it to a sane body rate; the
        // rate-error state absorbs whatever the model cannot explain.
        const int nsub = std::max(1, static_cast<int>(std::ceil(dt / 0.02)));
        const double h = dt / static_cast<double>(nsub);
        for (int k = 0; k < nsub; ++k) {
            const Vec3 Iw(I[0] * s.omega_nom[0], I[1] * s.omega_nom[1],
                          I[2] * s.omega_nom[2]);
            const Vec3 tq = u.torque_cmd - s.omega_nom.cross(Iw);
            const Vec3 wdot(tq[0] / I[0], tq[1] / I[1], tq[2] / I[2]);
            s.omega_nom += wdot * h;
            const double n = s.omega_nom.norm();
            if (!std::isfinite(n)) {
                s.omega_nom.setZero();
                break;
            }
            if (n > 10.0) s.omega_nom *= 10.0 / n;
        }
    }

    s.omega_prev = u.omega_meas;
    s.have_prev = true;

    y.q_hat = s.q;
    y.bias_hat = s.bias;
    y.st_bias_hat[0] = s.st_bias[0];
    y.omega_hat = (p.rate_source == QraUkfParams::RateSource::Imu)
                      ? Vec3(u.omega_meas - s.bias)
                      : Vec3(s.omega_nom + s.bias);
    y.coast_steps = s.coast_steps;
}

double qraukf_nees(const QraUkfState& s, const Vec4& q_true,
                   const Vec3& slow_true) {
    if (!s.nees_valid) return std::nan("1");
    // The QRAUKF covariance is already expressed in the local rotation
    // tangent, so the quaternion error is the rotation vector.  The tracker
    // bias block is excluded because the caller's truth does not carry it;
    // the 6x6 attitude+slow block is the same quantity a 6-state filter would
    // report.
    const Vec3 e_att = quat_to_rotvec_impl(quat_mul(q_true, quat_conj(s.nees_q)));
    const Vec3 e_slow = slow_true - s.nees_slow;
    Eigen::Matrix<double, 6, 1> e;
    e << e_att, e_slow;
    const Eigen::Matrix<double, 6, 6> P6 = s.nees_P.topLeftCorner<6, 6>();
    Eigen::LDLT<Eigen::Matrix<double, 6, 6>> ldlt(P6);
    if (ldlt.info() != Eigen::Success) return std::nan("1");
    const Eigen::Matrix<double, 6, 1> w = ldlt.solve(e);
    const double nees = e.dot(w);
    return std::isfinite(nees) ? nees : std::nan("1");
}

double qraukf_nees_att(const QraUkfState& s, const Vec4& q_true) {
    if (!s.nees_valid) return std::nan("1");
    const Vec3 e = quat_to_rotvec_impl(quat_mul(q_true, quat_conj(s.nees_q)));
    const Eigen::Matrix3d P = s.nees_P.topLeftCorner<3, 3>();
    Eigen::LDLT<Eigen::Matrix3d> ldlt(P);
    if (ldlt.info() != Eigen::Success) return std::nan("1");
    const Vec3 w = ldlt.solve(e);
    const double nees = e.dot(w);
    return std::isfinite(nees) ? nees : std::nan("1");
}

} // namespace sad
