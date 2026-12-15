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

// ---------------------------------------------------------------------------
// Effective dimension of the QRAUKF tangent state (ST_BIAS_STATE_FIX_PLAN 4):
//
//   kN = 6 + 3 * NST   [dtheta (3) | gyro bias / rate error (3) | b_st,j ...]
//
// NST = 1 is the 9-state filter that has been flying.  NST = 2 adds the second
// head's tracker-bias block (12 states), so fusion estimates each head's bias
// instead of a single common value.  The *storage* in QraUkfState is always
// kQraUkfN = 6 + 3 * kMaxStHeads; each instantiation uses only its leading
// block, which keeps NST = 1 bit-identical to the 9-state recursion.
// ---------------------------------------------------------------------------
template <int NST>
struct Dim {
    static constexpr int kN  = 6 + 3 * NST;
    static constexpr int kSP = 2 * kN + 1;
    using Vec = Eigen::Matrix<double, kN, 1>;
    using Mat = Eigen::Matrix<double, kN, kN>;
};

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

// Central tangent vector: zero attitude increment, absolute slow block and
// one absolute tracker-bias block per head (head j at offset 6 + 3 j).
template <int NST>
inline void pack_central(typename Dim<NST>::Vec& x, const Vec3& b,
                         const Vec3* bst) {
    x.setZero();
    x.template segment<3>(3) = b;
    for (int j = 0; j < NST; ++j)
        x.template segment<3>(6 + 3 * j) = bst[j];
}

// Sigma points in the tangent space at (q, b, b_st[0..NST-1]): column 0 is the
// nominal, the next kN columns are +sqrt(c) L_i, the last kN are -sqrt(c) L_i.
// The attitude part of every column is a local rotation vector; the quaternion
// of each sigma point is returned alongside, so the measurement model never
// re-converts a chart.
template <int NST, typename MatType>
inline typename Dim<NST>::Mat psd_clamp(const MatType& Pin,
                                        double floor = 1e-18) {
    using D = Dim<NST>;
    typename D::Mat S = 0.5 * (Pin + Pin.transpose());
    if (!S.allFinite()) return floor * D::Mat::Identity();
    Eigen::SelfAdjointEigenSolver<typename D::Mat> es(S);
    if (es.info() != Eigen::Success) return floor * D::Mat::Identity();
    Eigen::Matrix<double, D::kN, 1> ev = es.eigenvalues();
    bool changed = false;
    for (int i = 0; i < D::kN; ++i) {
        if (!std::isfinite(ev[i]) || ev[i] < floor) {
            ev[i] = floor;
            changed = true;
        }
    }
    if (!changed) return S;
    return es.eigenvectors() * ev.asDiagonal() *
           es.eigenvectors().transpose();
}

template <int NST, bool WITH_Q = true, typename MatType>
inline void build_sigma(const Vec4& q, const Vec3& b, const Vec3* bst,
                        const MatType& Pin, double c,
                        typename Dim<NST>::Vec* xs,
                        std::array<Vec4, Dim<NST>::kSP>& qs) {
    using D = Dim<NST>;
    typename D::Mat L;
    {
    SAD_TIME(TQraBuildLLT);
    typename D::Mat Ps = 0.5 * (Pin + Pin.transpose());
    Eigen::LLT<typename D::Mat> llt(Ps);
    if (llt.info() != Eigen::Success) {
        // A negative eigenvalue can appear when the scaled-UKF central weight
        // is negative (alpha < 1).  Rebuild the factor from a clamped
        // eigendecomposition rather than propagating a garbage L.
        Ps = psd_clamp<NST>(Ps);
        llt.compute(Ps);
        if (llt.info() != Eigen::Success) {
            Ps = 1e-12 * D::Mat::Identity();
            llt.compute(Ps);
        }
    }
    L = llt.matrixL();
    }
    {
    SAD_TIME(TQraBuildPoints);
    pack_central<NST>(xs[0], b, bst);
    const double sc = std::sqrt(c);
    for (int i = 0; i < D::kN; ++i) {
        const typename D::Vec d = sc * L.col(i);
        xs[1 + i] = xs[0] + d;
        xs[1 + D::kN + i] = xs[0] - d;
        if constexpr (WITH_Q) {
            // The sigma points come in +/- pairs, so exp(-r) = conj(exp(r))
            // and one exp-map serves both.  This halves the sin/cos (or
            // series) calls in the most expensive inner loop.
            const Vec3 dtheta(d[0], d[1], d[2]);
            const Vec4 qp = quat_from_rotvec(dtheta);
            const Vec4 qm(-qp[0], -qp[1], -qp[2], qp[3]);
            qs[1 + i] = quat_normalize(quat_mul(q, qp));
            qs[1 + D::kN + i] = quat_normalize(quat_mul(q, qm));
        }
    }
    if constexpr (WITH_Q) qs[0] = quat_normalize(q);
    }
}

// Weighted quaternion increments: return the weighted mean of the tangent
// deviations of qs[i] relative to q_ref, and store the deviations.  The slow
// and tracker-bias blocks are already absolute, so their means are direct; the
// attitude part is a local increment relative to qs[0].
template <int NST>
inline typename Dim<NST>::Vec mean_tangent(
    const std::array<Vec4, Dim<NST>::kSP>& qs,
    const typename Dim<NST>::Vec* xs, const double* wM, int n,
    typename Dim<NST>::Vec* dout) {
    using D = Dim<NST>;
    typename D::Vec mean = D::Vec::Zero();
    for (int i = 0; i < n; ++i) {
        const Vec3 d = quat_to_rotvec_impl(quat_mul(quat_conj(qs[0]), qs[i]));
        dout[i].template head<3>() << d[0], d[1], d[2];
        dout[i].template segment<3>(3) = xs[i].template segment<3>(3);
        for (int j = 0; j < NST; ++j)
            dout[i].template segment<3>(6 + 3 * j) =
                xs[i].template segment<3>(6 + 3 * j);
    }
    for (int i = 0; i < n; ++i) mean += wM[i] * dout[i];
    return mean;
}

// ---------------------------------------------------------------------------
// Measurement update, fixed-size on the measurement dimension NZ (3 for one
// head, 6 for the joint two-head fusion).
//
// The old update built ~12 dynamic-size Eigen objects (`MatrixXd`,
// `VectorXd`, `Matrix<double, Dynamic, kSP>`) and called `.inverse()` three
// times per fused frame.  A `sample` profile of the replay attributed ~20-25 %
// of `qraukf_step` to the resulting malloc/free churn, while the algebra is
// only 3- or 6-dimensional.  This version keeps every matrix on the stack and
// replaces the explicit inverses with LDLT solves.  The sigma points, the
// weights, the R0/adaptation law, the Huber weight, the hard gate and the
// state/covariance update are the same expressions in the same order.
//
// Returns false when the innovation is non-finite; the caller must turn that
// into an early return from the step (the old code returned from step_impl
// directly, skipping the gauge and the time update).
// ---------------------------------------------------------------------------
template <int NST, int NZ>
static bool measurement_update(QraUkfState& s, QraUkfOutput& y,
                               const QraUkfParams& p, const QraUkfInput& u,
                               bool q_valid_eff, int h, double r_base, double r_base2,
                               double c, const double* wM, const double* wC,
                               bool retry_after_reset = false) {
    using D = Dim<NST>;
    using VecN = Eigen::Matrix<double, NZ, 1>;
    using MatN = Eigen::Matrix<double, NZ, NZ>;
    using MatKN = Eigen::Matrix<double, D::kN, NZ>;
    constexpr int NM = NZ / 3;
    constexpr int kN = D::kN;
    constexpr int kSP = D::kSP;
    constexpr bool TWO = (NZ == 6);
    auto P = s.P.template topLeftCorner<kN, kN>();

    s.last_q_pred = s.q;
    int h2 = u.st_head2;
    if (h2 < 0 || h2 >= NST) h2 = (h == 0 && NST > 1) ? 1 : 0;

    int hm[NM];
    Vec4 qmm[NM];
    double sig[NM];
    if constexpr (TWO) {
        hm[0] = h; hm[1] = h2;
        qmm[0] = u.q_meas; qmm[1] = u.q_meas2;
        sig[0] = (u.meas_sigma > 0.0) ? u.meas_sigma
                                      : std::sqrt(std::max(r_base, 1e-20));
        sig[1] = (u.meas_sigma2 > 0.0) ? u.meas_sigma2
                                       : std::sqrt(std::max(r_base2, 1e-20));
    } else {
        hm[0] = q_valid_eff ? h : h2;
        qmm[0] = q_valid_eff ? u.q_meas : u.q_meas2;
        sig[0] = q_valid_eff
                     ? ((u.meas_sigma > 0.0) ? u.meas_sigma
                                             : std::sqrt(std::max(r_base, 1e-20)))
                     : ((u.meas_sigma2 > 0.0) ? u.meas_sigma2
                                              : std::sqrt(std::max(r_base2, 1e-20)));
    }

    // Keep the common r_diag meaningful when adaptation is off: each frame's
    // effective sigma is the measured one, not a value left over from an
    // earlier adaptation episode.  The second head's effective diagonal is
    // tracked separately (r_diag2) because one Vec3 cannot hold both heads.
    if (!p.adapt) s.r_diag = Vec3::Constant(sig[0] * sig[0]);
    Vec3 r_diag2_eff = Vec3::Zero();
    if constexpr (TWO) {
        r_diag2_eff = p.adapt ? s.r_diag
                              : Vec3::Constant(sig[1] * sig[1]);
    }

    Vec3 bst_arr[kMaxStHeads] = {Vec3::Zero(), Vec3::Zero()};
    for (int j = 0; j < NST; ++j) bst_arr[j] = s.st_bias[j];
    for (int j = 0; j < kMaxStHeads; ++j)
        s.last_st_bias_prior[j] = (j < NST) ? s.st_bias[j] : Vec3::Zero();

    typename D::Vec xs[kSP];
    std::array<Vec4, kSP> qs;
    {
        SAD_TIME(TQraSigmaMeas);
        build_sigma<NST>(s.q, s.bias, bst_arr, P, c, xs, qs);
    }

    Eigen::Matrix<double, NZ, kSP> zs;
    {
        SAD_TIME(TQraMeasModel);
        for (int i = 0; i < kSP; ++i) {
            for (int r = 0; r < NM; ++r) {
                const Vec3 b_r = xs[i].template segment<3>(6 + 3 * hm[r]);
                // q_meas_i = q_meas (x) conj(exp(-b_st_i)): the correction is
                // applied per sigma point, so the derivative with respect to
                // the tracker bias is part of the same sigma-point spread.
                const Vec4 qm_r = quat_mul(qmm[r],
                                           quat_conj(quat_from_rotvec(-b_r)));
                zs.template block<3, 1>(3 * r, i) =
                    quat_to_rotvec_impl(quat_mul(qm_r, quat_conj(qs[i])));
            }
        }
    }
    VecN zbar = VecN::Zero();
    MatN S = MatN::Zero();
    MatKN Pxz = MatKN::Zero();
    MatN S0;
    MatN R0;
    {
        SAD_TIME(TQraMeasCov);
        for (int i = 0; i < kSP; ++i) zbar += wM[i] * zs.col(i);
        // NZ is only 3 or 6, so the rank-1 loop beats a fixed-size GEMM here
        // (measured: 49 vs 139 ms/run).  The predict keeps D W D^T, where the
        // matrices are kN x kN and the GEMM wins.
        for (int i = 0; i < kSP; ++i) {
            const VecN dz = zs.col(i) - zbar;
            S.noalias() += wC[i] * dz * dz.transpose();
            Pxz.noalias() += wC[i] * (xs[i] - xs[0]) * dz.transpose();
        }
        S0 = S;                        // sigma-point spread only
        R0 = MatN::Zero();
        for (int r = 0; r < NM; ++r) {
            // With adaptation on, both heads share the adapted diagonal (the
            // differential estimator identifies their common noise).  With
            // adaptation off, each head uses its own measured sigma; the old
            // r == 0 branch always used r_diag and silently gave the two heads
            // different R after r_diag had been adapted.
            if (p.adapt) {
                R0.template block<3, 3>(3 * r, 3 * r) = s.r_diag.asDiagonal();
            } else {
                R0.template block<3, 3>(3 * r, 3 * r) =
                    Vec3::Constant(sig[r] * sig[r]).asDiagonal();
            }
        }
        S += R0;
    }

    const VecN innov = zbar;           // residual of the mean
    // Mode-resolved NIS (two heads only): (d, c) = ((z1-z2), (z1+z2))/sqrt2.
    s.last_modes_valid = false;
    if constexpr (TWO) {
        const Eigen::Vector3d z1v(innov.template head<3>());
        const Eigen::Vector3d z2v(innov.template tail<3>());
        const Eigen::Vector3d dv((z1v - z2v) * 0.7071067811865476);
        const Eigen::Vector3d cv((z1v + z2v) * 0.7071067811865476);
        const Eigen::Matrix3d S11 = S.template topLeftCorner<3, 3>();
        const Eigen::Matrix3d S22 = S.template bottomRightCorner<3, 3>();
        const Eigen::Matrix3d S12 = S.template topRightCorner<3, 3>();
        const Eigen::Matrix3d S21 = S.template bottomLeftCorner<3, 3>();
        const Eigen::Matrix3d Sdd = 0.5 * (S11 + S22 - S12 - S21);
        const Eigen::Matrix3d Scc = 0.5 * (S11 + S22 + S12 + S21);
        if (Sdd.allFinite() && Scc.allFinite()) {
            s.last_nis_diff = dv.dot(Sdd.ldlt().solve(dv));
            s.last_nis_common = cv.dot(Scc.ldlt().solve(cv));
            s.last_modes_valid = std::isfinite(s.last_nis_diff) &&
                                 std::isfinite(s.last_nis_common);
        }
    }

    bool hard_reject = false;
    bool bias_gated = false;
    {
    SAD_TIME(TQraMeasSolve);
    const bool _tm = g_timing.enabled;
    double _t = _tm ? sad_now_ns() : 0.0;
    if (!S.allFinite() || !Pxz.allFinite() || !innov.allFinite()) {
        s.measurements_rejected++;
        s.measurements_hard_reject++;
        s.reject_streak++;
        y.rejected = true;
        return false;
    }
    auto ldlt_S = S.ldlt();
    const double nis_raw = innov.dot(ldlt_S.solve(innov));
    s.last_nis = nis_raw;
    s.last_nis_valid = true;
    s.last_innov = innov.template head<3>();
    if constexpr (TWO) s.last_innov2 = Vec3(innov.template tail<3>());
    else                s.last_innov2 = Vec3::Zero();
    s.last_r_diag = s.r_diag;
    s.last_r_diag2 = r_diag2_eff;
    s.last_S = S.template topLeftCorner<3, 3>();
    s.last_S_full.setZero();
    s.last_S_full.template topLeftCorner<NZ, NZ>() = S;
    s.last_nz = NZ;
    if constexpr (TWO) s.last_heads = (1 << hm[0]) | (1 << hm[1]);
    else                s.last_heads = (1 << hm[0]);
    y.innov_valid = true;
    y.innov = innov.template head<3>();
    y.innov2_valid = TWO;
    if constexpr (TWO) y.innov2 = innov.template tail<3>();
    y.r_diag = s.r_diag;
    y.r_diag2 = r_diag2_eff;
    y.S = S.template topLeftCorner<3, 3>();
    y.nis = nis_raw;
    // The gate threshold is a per-dof sigma: scale it with the dimension.
    const double gate2 = p.gate_sigma * p.gate_sigma *
                         (static_cast<double>(NZ) / 3.0);
    // A hard reject is a measurement decision, not a filter stop.  The
    // update below is skipped, but the state is still propagated on the IMU
    // (and the gauge/rate/hybrid path still runs) so the filter keeps a
    // current prior for the next frame.  Only the non-finite covariance path
    // returns before the time update.
    if (!retry_after_reset && p.gate_sigma > 0.0 && nis_raw > gate2) {
        hard_reject = true;
        s.measurements_rejected++;
        s.measurements_hard_reject++;
        s.reject_streak++;
        y.rejected = true;
        // JAE chi-square: a hard-rejected measurement is also a fault.
        y.jae_beta = nis_raw;
        y.jae_fault = p.jae_fault_detect && (nis_raw > p.jae_chi2_threshold);
        // Do these rejects agree with one another?  If so the prediction is
        // the thing that is wrong, and waiting reset_after samples only holds
        // the error for that long.
        const double mag = innov.norm();
        const double agree_tol =
            p.reset_consistent_tol * std::max(mag, s.prev_reject_innov.norm());
        const Vec3 e3 = innov.template head<3>();
        const bool agrees = (s.reject_streak > 1) &&
                            ((e3 - s.prev_reject_innov).norm() < agree_tol);
        s.consistent_rejects = agrees ? (s.consistent_rejects + 1) : 0;
        s.prev_reject_innov = e3;
        const bool reset_now = (s.reject_streak > s.reset_after) ||
                               (p.reset_consistent_after > 0 &&
                                s.consistent_rejects >= p.reset_consistent_after);
        if (reset_now) {
            s.q = quat_normalize(q_valid_eff ? u.q_meas : u.q_meas2);
            s.bias.setZero();
            for (int j = 0; j < NST; ++j) s.st_bias[j].setZero();
            P.setZero();
            P.template topLeftCorner<3, 3>() = p.p0_att * Eigen::Matrix3d::Identity();
            const double p0_slow = (p.rate_source == QraUkfParams::RateSource::Actuator)
                                       ? p.p0_rate : p.p0_bias;
            P.template block<3, 3>(3, 3) = p0_slow * Eigen::Matrix3d::Identity();
            for (int j = 0; j < NST; ++j)
                P.template block<3, 3>(6 + 3 * j, 6 + 3 * j) =
                    p.p0_st * Eigen::Matrix3d::Identity();
            s.r_diag = Vec3::Constant(r_base);
            s.q_factor = 1.0;
            // A reset is a fresh start: do not let pre-reset samples seed the
            // next adaptation window, and do not carry a stale coast/nominal
            // rate state into the recovered filter.
            s.r_win_n = 0;
            s.r_win_i = 0;
            s.r_adapt_updates = 0;
            for (int i = 0; i < QraUkfState::kRWin; ++i) {
                s.r_dz[i].setZero();
                s.r_pzz[i].setZero();
                s.r_diff[i].setZero();
            }
            s.coast_steps = 0;
            s.omega_nom.setZero();
            s.omega_prev.setZero();
            s.have_prev = false;
            s.tau_prev.setZero();
            s.have_tau_prev = false;
            s.reject_streak = 0;
            s.consistent_rejects = 0;
            s.prev_reject_innov.setZero();
            // Recompute sigma points and innovation statistics from the
            // reset prior before fusing the triggering frame. Retry once.
            y.rejected = false;
            if (_tm) g_timing.add(TQraSolveGate, sad_now_ns() - _t);
            return measurement_update<NST, NZ>(s, y, p, u, q_valid_eff, h,
                                                r_base, r_base2, c, wM, wC, true);
        }
    }
    if (_tm) g_timing.add(TQraSolveGate, sad_now_ns() - _t);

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
        // The Huber weight is an *information* weight: scaling the information
        // by w is the same as scaling R by 1/w^2.
        const MatN Reff = R0 / (w * w);
        const MatN Seff = S0 + Reff;
        // When the Huber weight is 1, Seff == S exactly (R0/1 == R0), so reuse
        // the NIS factorisation instead of a second LDLT.
        Eigen::LDLT<MatN> ldlt_eff;
        _t = _tm ? sad_now_ns() : 0.0;
        if (w == 1.0) ldlt_eff = ldlt_S;
        else ldlt_eff = Seff.ldlt();
        const double nis = innov.dot(ldlt_eff.solve(innov));
        y.jae_beta = nis;
        y.jae_fault = false;
        if (p.jae_fault_detect && nis > p.jae_chi2_threshold) {
            y.jae_fault = true;
            s.measurements_rejected++;  // count as a detected fault
            s.measurements_jae_fault++;
        }
        if (_tm) g_timing.add(TQraSolveFactor, sad_now_ns() - _t);
        const MatN I = MatN::Identity();
        _t = _tm ? sad_now_ns() : 0.0;
        MatKN K = Pxz * ldlt_eff.solve(I);
        bool gain_masked = false;

        // The gyro-bias/rate-error state has its own gate: during a manoeuvre
        // the model error must not be absorbed as a bias.
        if (p.gate_bias_sigma > 0.0 &&
            nis > p.gate_bias_sigma * p.gate_bias_sigma) {
            K.template middleRows<3>(3).setZero();
            gain_masked = true;
            bias_gated = true;
            s.measurements_rejected++;
            s.measurements_bias_gated++;
            y.rejected = true;
        }
        if constexpr (NST == 2 && !TWO) {
            // Preserve the unobserved head's state and marginal covariance.
            K.template middleRows<3>(6 + 3 * (1 - hm[0])).setZero();
            gain_masked = true;
        }
        const Eigen::Matrix<double, kN, 1> dx = -K * innov;
        if (_tm) g_timing.add(TQraSolveGain, sad_now_ns() - _t);
        _t = _tm ? sad_now_ns() : 0.0;

        const Vec3 dtheta(dx[0], dx[1], dx[2]);
        s.q = quat_normalize(quat_mul(s.q, quat_from_rotvec(dtheta)));
        s.bias += dx.template segment<3>(3);
        // Apply the tracker-bias correction to the bias block that actually
        // produced the fused frame.  For the joint path hm = {h, h2}; for the
        // single path hm[0] is h or h2, whichever frame was selected above.
        // Using h here would write a lone head-2 correction into block 0.
        s.st_bias[hm[0]] += dx.template segment<3>(6 + 3 * hm[0]);
        if constexpr (TWO) {
            if (hm[1] != hm[0])
                s.st_bias[hm[1]] += dx.template segment<3>(6 + 3 * hm[1]);
        }
        if (std::getenv("SAD_DEBUG_ST_BIAS")) {
            static int dbg = 0;
            ++dbg;
            if (dbg % 500 == 0) {
                std::fprintf(stderr,
                    "[st_bias] head %d/%d innov|%.2e| dx_st|%.2e| Pxz_st|%.2e| "
                    "P|%.2e| S|%.2e| sig|%.2e| rate|%.2e|\n",
                    h, TWO ? h2 : -1, innov.norm(),
                    dx.template segment<3>(6 + 3 * h).norm(),
                    Pxz.template block<3, 3>(6 + 3 * h, 0).norm(),
                    s.P(6 + 3 * h, 6 + 3 * h), S.norm(), u.meas_sigma,
                    u.st_rate);
            }
        }
        if (gain_masked) {
            // The compact covariance downdate assumes the unconstrained
            // Kalman gain. Account for the gain actually applied instead.
            const typename D::Mat cross = K * Pxz.transpose();
            P += K * Seff * K.transpose() - cross - cross.transpose();
        } else {
            P -= K * Seff * K.transpose();
        }
        P = 0.5 * (P + P.transpose()).eval();
        s.measurements_used++;
        s.measurements_st_used++;
        y.updated = true;
        if (_tm) g_timing.add(TQraSolveCov, sad_now_ns() - _t);
        }
    }
    if (!hard_reject) {
        SAD_TIME(TQraAdapt);
        // ---- on-line adaptation -----------------------------------------
        // Only clean samples are allowed to teach the noise model.
        const bool r_frozen = (p.adapt_freeze_after > 0 &&
                               s.r_adapt_updates >= p.adapt_freeze_after);
        if (p.adapt && !bias_gated && !r_frozen) {
            if constexpr (TWO) {
                // P-free differential estimator: R = var_window(z1-z2)/2.
                const Vec3 d = innov.template head<3>() - innov.template tail<3>();
                s.r_diff[s.r_win_i] = d;
                s.r_win_i = (s.r_win_i + 1) % QraUkfState::kRWin;
                if (s.r_win_n < QraUkfState::kRWin) s.r_win_n++;
                s.r_adapt_updates++;
                if (s.r_win_n >= 64) {
                    Vec3 m = Vec3::Zero();
                    for (int i = 0; i < s.r_win_n; ++i) m += s.r_diff[i];
                    m /= static_cast<double>(s.r_win_n);
                    // Winsorised variance: each component of d is clipped at
                    // 3 sigma_d = 3 * sqrt(2 R_current) before squaring.
                    Vec3 v = Vec3::Zero();
                    for (int i = 0; i < s.r_win_n; ++i) {
                        const Vec3 dd = s.r_diff[i] - m;
                        for (int ax = 0; ax < 3; ++ax) {
                            const double sg = std::sqrt(
                                2.0 * std::max(s.r_diag[ax], 1e-20));
                            const double cc = std::min(
                                std::max(dd[ax], -3.0 * sg), 3.0 * sg);
                            v[ax] += cc * cc;
                        }
                    }
                    v /= static_cast<double>(s.r_win_n);
                    const double sig_nom = (u.meas_sigma > 0.0)
                                               ? u.meas_sigma
                                               : std::sqrt(std::max(r_base, 1e-20));
                    const double lo = 0.0625 * sig_nom * sig_nom;
                    const double hi = 16.00 * sig_nom * sig_nom;
                    const double vbar = (v[0] + v[1] + v[2]) / 3.0;
                    const double tgt =
                        std::min(std::max(0.5 * vbar, lo), hi);
                    for (int ax = 0; ax < 3; ++ax) {
                        s.r_diag[ax] = (1.0 - p.rho) * s.r_diag[ax]
                                       + p.rho * tgt;
                    }
                    s.r_diag = clamp_vec(s.r_diag, p.r_min, p.r_max);
                }
            } else if constexpr (NST == 1) {
                // Single-head windowed form.  A fused-pair filter with only
                // one frame this step must not fall back to it: the
                // differential R estimator needs both heads to cancel the
                // common attitude error, and the 12-state S0 is not the
                // 3-state quantity this single-head form subtracts.
                s.r_dz[s.r_win_i] = innov.template head<3>();
                s.r_pzz[s.r_win_i] =
                    Eigen::Vector3d(S0(0, 0), S0(1, 1), S0(2, 2));
                s.r_win_i = (s.r_win_i + 1) % QraUkfState::kRWin;
                if (s.r_win_n < QraUkfState::kRWin) s.r_win_n++;
                s.r_adapt_updates++;
                if (s.r_win_n >= 64) {
                    Eigen::Vector3d m = Eigen::Vector3d::Zero();
                    for (int i = 0; i < s.r_win_n; ++i) m += s.r_dz[i];
                    m /= static_cast<double>(s.r_win_n);
                    Eigen::Vector3d v = Eigen::Vector3d::Zero();
                    Eigen::Vector3d pz = Eigen::Vector3d::Zero();
                    for (int i = 0; i < s.r_win_n; ++i) {
                        const Eigen::Vector3d dd = s.r_dz[i] - m;
                        v += dd.cwiseProduct(dd);
                        pz += s.r_pzz[i];
                    }
                    v /= static_cast<double>(s.r_win_n);
                    pz /= static_cast<double>(s.r_win_n);
                    const double sig_m = (u.meas_sigma > 0.0)
                                             ? u.meas_sigma
                                             : std::sqrt(std::max(r_base, 1e-20));
                    const double lo = 0.09 * sig_m * sig_m;
                    const double hi = 9.00 * sig_m * sig_m;
                    for (int ax = 0; ax < 3; ++ax) {
                        const double tgt =
                            std::min(std::max(v[ax] - pz[ax], lo), hi);
                        s.r_diag[ax] = (1.0 - p.rho) * s.r_diag[ax]
                                       + p.rho * tgt;
                    }
                    s.r_diag = clamp_vec(s.r_diag, p.r_min, p.r_max);
                }
            }
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// Tangent-space (error-state) time update.  EXPERIMENTAL, behind
// QraUkfParams::tangent_predict.
//
// The exact predict propagates every sigma point with its own exp-map
// (`qpred_i = q_i * exp(w_i dt)`) and then takes 25 logarithms to form the
// tangent deviations.  Over one control step the IMU-driven error dynamics are
// nearly linear, so the sigma-point deviation can be propagated directly,
//
//     dtheta_i(t+dt) = dtheta_i(t) + (w_i - w_0) dt,
//
// with one exp for the central attitude and one for the mean.  The only
// per-point rate difference is the gyro-bias sigma point (the torque,
// disturbance and ca terms are common to all points), so the term is
// `sgn * (b_i - b_0) dt`.
//
// This is first-order in the BCH sense; the neglected commutator is
// O(|dtheta| |w dt|) ~ 1e-8 rad in the track regime, far below the 1e-4 rad
// measurement noise.  The driver compares it against redrawing before it is
// enabled by default.
// ---------------------------------------------------------------------------
template <int NST>
static void time_update_tangent(QraUkfState& s, const QraUkfParams& p,
                                const QraUkfInput& u, double dt, double c,
                                const double* wM, const double* wC) {
    using D = Dim<NST>;
    auto P = s.P.template topLeftCorner<D::kN, D::kN>();
    Vec3 bst_arr[kMaxStHeads] = {Vec3::Zero(), Vec3::Zero()};
    for (int j = 0; j < NST; ++j) bst_arr[j] = s.st_bias[j];

    typename D::Vec xs[D::kSP];
    std::array<Vec4, D::kSP> qs_unused;
    {
        SAD_TIME(TQraSigmaPred);
        build_sigma<NST, false>(s.q, s.bias, bst_arr, P, c, xs, qs_unused);
    }

    {
    SAD_TIME(TQraPredict);
    // Same onboard disturbance model as the exact predict.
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
        du.q_bi = s.q;
        du.r_i = u.r_orbit_i;
        du.inertia = I_wrong_diag;
        du.mu = 3.986004418e14;
        du.earth_radius = 6378.137e3;
        GravityGradientDisturbanceParams ggp;
        ggp.enabled = true;
        tau_dist = gravity_gradient_torque_b_onboard(du, ggp);
    }

    auto rate_of = [&](const Vec3& b) -> Vec3 {
        Vec3 w;
        if (p.rate_source == QraUkfParams::RateSource::Imu) {
            w = u.omega_meas - b;
            if (p.ca_model && s.have_prev) {
                const Vec3 alpha = (u.omega_meas - s.omega_prev) / dt;
                w += 0.5 * alpha * dt;
            }
            if ((p.torque_midpoint || u.torque_midpoint) && dt > 0.0) {
                Vec3 tau_ff = u.torque_cmd;
                if (p.torque_lead != 0.0 && s.have_tau_prev)
                    tau_ff += p.torque_lead * (u.torque_cmd - s.tau_prev);
                if (u.rigid_body_midpoint) {
                    const Vec3 rate = u.omega_meas - b;
                    tau_ff -= rate.cross(p.inertia.cwiseProduct(rate));
                }
                w += 0.5 * p.torque_scale *
                     p.inertia.cwiseInverse().cwiseProduct(tau_ff) * dt;
            }
            if (inv_I_wrong.squaredNorm() > 0.0) {
                w += inv_I_wrong.cwiseProduct(tau_dist) * dt * 0.5;
            }
        } else {
            w = s.omega_nom + b;
        }
        return w;
    };

    const Vec3 b0 = s.bias;
    const Vec3 w0 = rate_of(b0);
    const double sgn = (p.rate_source == QraUkfParams::RateSource::Imu)
                           ? -1.0 : 1.0;

    typename D::Vec d[D::kSP];
    for (int i = 0; i < D::kSP; ++i) {
        const Vec3 bi(xs[i](3), xs[i](4), xs[i](5));
        const Vec3 dtheta = xs[i].template head<3>() + sgn * (bi - b0) * dt;
        d[i].template head<3>() = dtheta;
        d[i].template segment<3>(3) = xs[i].template segment<3>(3);
        for (int j = 0; j < NST; ++j)
            d[i].template segment<3>(6 + 3 * j) =
                xs[i].template segment<3>(6 + 3 * j);
    }

    typename D::Vec dmean = D::Vec::Zero();
    for (int i = 0; i < D::kSP; ++i) dmean += wM[i] * d[i];

    const Vec4 qpred0 = quat_normalize(quat_mul(s.q, quat_from_rotvec(w0 * dt)));
    s.q = quat_normalize(quat_mul(
        qpred0, quat_from_rotvec(Vec3(dmean[0], dmean[1], dmean[2]))));
    s.bias = Vec3(dmean[3], dmean[4], dmean[5]);
    for (int j = 0; j < NST; ++j)
        s.st_bias[j] = Vec3(dmean[6 + 3 * j], dmean[7 + 3 * j],
                            dmean[8 + 3 * j]);

    typename D::Mat Pbar = D::Mat::Zero();
    Eigen::Matrix<double, D::kN, D::kSP> Dm;
    Eigen::Matrix<double, D::kSP, 1> wcv;
    for (int i = 0; i < D::kSP; ++i) {
        Dm.col(i) = d[i] - dmean;
        wcv[i] = wC[i];
    }
    Pbar.noalias() = Dm * wcv.asDiagonal() * Dm.transpose();

    const double var_att = p.gamma *
        ((p.rate_source == QraUkfParams::RateSource::Imu) ? p.q_gyro : p.q_att) *
        dt * s.q_factor;
    const double var_slow = p.gamma *
        ((p.rate_source == QraUkfParams::RateSource::Imu) ? p.q_bias : p.q_rate) *
        dt * s.q_factor;
    const double var_st = p.q_st * dt * s.q_factor;
    for (int i = 0; i < 3; ++i) Pbar(i, i) += var_att;
    for (int i = 3; i < 6; ++i) Pbar(i, i) += var_slow;
    for (int j = 0; j < NST; ++j)
        for (int i = 6 + 3 * j; i < 9 + 3 * j; ++i) Pbar(i, i) += var_st;

    typename D::Mat Pnew = 0.5 * (Pbar + Pbar.transpose());
    bool finite = Pnew.allFinite() && s.q.allFinite() && s.bias.allFinite();
    for (int j = 0; j < NST; ++j) finite = finite && s.st_bias[j].allFinite();
    if (!finite) {
        Pnew = psd_clamp<NST>(Pnew);
        if (!s.q.allFinite()) s.q = Vec4(0, 0, 0, 1);
        if (!s.bias.allFinite()) s.bias.setZero();
        for (int j = 0; j < NST; ++j)
            if (!s.st_bias[j].allFinite()) s.st_bias[j].setZero();
    }
    P = Pnew;
    }
}

// One QRAUKF step for a given number of star-tracker heads.  The head being
// fused is u.st_head; its bias is the only one this measurement observes, the
// others are carried by the predict step.
template <int NST>
void step_impl(const QraUkfInput& u, QraUkfState& s, QraUkfOutput& y,
               double dt) {
    using D = Dim<NST>;
    const QraUkfParams& p = s.params;
    const int h = (u.st_head >= 0 && u.st_head < NST) ? u.st_head : 0;
    // Leading block of the (always kMaxStHeads-wide) stored covariance.
    auto P = s.P.template topLeftCorner<D::kN, D::kN>();

    y.q_hat = s.q;
    y.bias_hat = s.bias;
    for (int j = 0; j < NST; ++j) y.st_bias_hat[j] = s.st_bias[j];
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
    // Per-head sun exclusion for the second tracker.  The catalogue and v3
    // sensors already apply their own boresight cone and report q_valid2; this
    // optional pair is for callers that want the filter to enforce a second
    // body-frame cone as well.  sun_exclusion_deg2 = 0 disables it, which
    // keeps the historical primary-only behaviour.
    bool q_valid2_eff = u.q_valid2;
    if (u.sun_dir_b2.norm() > 1e-9 && u.sun_exclusion_deg2 > 0.0) {
        Vec3 _sd2 = u.sun_dir_b2.normalized();
        double _ce2 = std::cos(u.sun_exclusion_deg2 * 3.14159265358979323846 / 180.0);
        if (_sd2[0] > _ce2) q_valid2_eff = false;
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
    // Second head: its own sigma if provided, else its own rate band, else
    // the primary r_base.  This keeps the historical fallback when st_rate2
    // is not supplied, while allowing a per-head rate band.
    double r_base2 = r_base;
    if (u.meas_sigma2 > 0.0) {
        r_base2 = u.meas_sigma2 * u.meas_sigma2;
    } else if (u.st_rate2 > 0.0) {
        double _sig2;
        if (u.st_rate2 <= 0.00872665) _sig2 = 2.8e-6;
        else if (u.st_rate2 <= 0.0261799) _sig2 = 8.1e-6;
        else _sig2 = 2.9e-5;
        if (_sig2 < 3.5e-6) _sig2 = 3.5e-6;
        r_base2 = _sig2 * _sig2;
    }
    y.jae_fault = false;
    y.jae_beta = 0.0;
    if (!p.enabled) return;

    // ---------------- scaled-UKF weights (Basilisk convention) -------------
    const double lambda = p.alpha * p.alpha * (D::kN + p.kappa) - D::kN;
    const double c = D::kN + lambda;
    if (!(c > 1e-12)) return;
    double wM[D::kSP], wC[D::kSP];
    wM[0] = lambda / c;
    wC[0] = wM[0] + (1.0 - p.alpha * p.alpha + p.beta);
    for (int i = 1; i < D::kSP; ++i) {
        wM[i] = 1.0 / (2.0 * c);
        wC[i] = wM[i];
    }

    // ---------------- first measurement: initialise the attitude -----------
    if (!s.initialized) {
        if (q_valid_eff || q_valid2_eff) {
            s.q = quat_normalize(q_valid_eff ? u.q_meas : u.q_meas2);
            s.bias.setZero();
            for (int j = 0; j < NST; ++j) s.st_bias[j].setZero();
            P.setZero();
            P.template topLeftCorner<3, 3>() = p.p0_att * Eigen::Matrix3d::Identity();
            const double p0_slow = (p.rate_source == QraUkfParams::RateSource::Actuator)
                                       ? p.p0_rate : p.p0_bias;
            P.template block<3, 3>(3, 3) = p0_slow * Eigen::Matrix3d::Identity();
            for (int j = 0; j < NST; ++j)
                P.template block<3, 3>(6 + 3 * j, 6 + 3 * j) =
                    p.p0_st * Eigen::Matrix3d::Identity();
            s.r_diag = Vec3::Constant(r_base);
            s.q_factor = 1.0;
            s.initialized = true;
            s.measurements_used++;
            s.measurements_initialized++;
            y.updated = true;
        }
    } else if (q_valid_eff || q_valid2_eff) {
        // The joint form needs two distinct heads.  If a caller accidentally
        // sets st_head2 == st_head, fall back to the single-head path; both
        // rows would otherwise observe the same bias block and the 6x6 S can
        // be singular.
        int h2 = u.st_head2;
        if (h2 < 0 || h2 >= NST) h2 = (h == 0 && NST > 1) ? 1 : 0;
        const bool two = (q_valid_eff && q_valid2_eff && h2 != h);
        const bool ok = two
            ? measurement_update<NST, 6>(s, y, p, u, q_valid_eff, h,
                                         r_base, r_base2, c, wM, wC)
            : measurement_update<NST, 3>(s, y, p, u, q_valid_eff, h,
                                         r_base, r_base2, c, wM, wC);
        if (!ok) return;
    }

    // ---------------- declared gauge (ST_BIAS_STATE_FIX_PLAN 4.3) ----------
    // Only the DIFFERENCE of the per-head biases is observable; their common
    // mode is a gauge that the data cannot resolve.  Hold it at its prior
    // (zero mean) by moving the mean into the attitude, which is the direction
    // that has to absorb it:
    //     q <- q (x) exp(-c),   b_j <- b_j - c,   c = mean_j b_j
    // The residual is q_meas (x) exp(+b_j) (x) q^-1, so the shift
    // (q -> q exp(d), b_j -> b_j + d) leaves every residual unchanged; taking
    // d = -c puts the bias mean at zero and the attitude takes the difference.
    //
    // The projection is a pure mean shift along an unobservable direction.
    // The tangent covariance is invariant under that shift to first order:
    // the gauge direction carries no likelihood curvature, so P is
    // intentionally not transformed here.  The NEES excludes the tracker-bias
    // blocks; a consumer must not add a truth prior on the common bias mode.
    if (NST > 1 && !p.disable_gauge) {
        SAD_TIME(TQraGauge);
        Vec3 c = Vec3::Zero();
        for (int j = 0; j < NST; ++j) c += s.st_bias[j];
        c /= static_cast<double>(NST);
        s.q = quat_normalize(quat_mul(s.q, quat_from_rotvec(-c)));
        for (int j = 0; j < NST; ++j) s.st_bias[j] -= c;
    }

    // ---------------- the rate measurement (the IMU against the model) ------
    if (p.rate_source == QraUkfParams::RateSource::ImuAndActuator &&
        s.initialized) {
        SAD_TIME(TQraRateMeas);
        const Vec3 z = u.omega_meas - s.omega_nom;
        Eigen::Matrix3d S = P.template block<3, 3>(3, 3) +
                            p.r_rate * Eigen::Matrix3d::Identity();
        const Eigen::Matrix<double, D::kN, 3> Pbb =
            P.template topLeftCorner<D::kN, 3>();
        const Eigen::RowVector3d innov = (z - s.bias).transpose();
        bool accept = true;
        if (p.gate_rate_sigma > 0.0) {
            const double nis = innov.dot(S.inverse() * innov.transpose());
            accept = (nis <= p.gate_rate_sigma * p.gate_rate_sigma);
        }
        if (accept) {
            const Eigen::Matrix3d Si = S.inverse();
            const Eigen::Matrix<double, D::kN, 3> K = Pbb * Si;
            const typename D::Vec dx = K * innov.transpose();
            s.bias += dx.template segment<3>(3);
            P = P - K * S * K.transpose();
            P = 0.5 * (P + P.transpose());
            s.measurements_used++;
            s.measurements_rate_used++;
            y.updated = true;
        } else {
            s.measurements_rejected++;
            s.measurements_rate_rejected++;
            y.rejected = true;
        }
    }

    // Posterior at the measurement epoch, after the update, the gauge and the
    // optional hybrid rate update.  q_hat is written after the predict below
    // and is the propagated state; this is the snapshot a truth comparison
    // should use.
    if (y.updated) {
        y.q_post = s.q;
        y.bias_post = s.bias;
        for (int j = 0; j < NST; ++j) y.st_bias_post[j] = s.st_bias[j];
        y.post_valid = true;
        // Single NEES snapshot for the epoch, after the update, the gauge and
        // the hybrid rate update, and before the predict.  Storing inside the
        // update would miss the gauge shift and could be overwritten by the
        // rate measurement later in the same step.
        if (p.store_nees) store_nees(s);
    }

    // ---------------- time update (predict forward by dt) -----------------
    const bool _z = (dt == 0.0) && g_timing.enabled;
    double _tz = _z ? sad_now_ns() : 0.0;
    if (dt == 0.0 && p.skip_zero_predict) {
        // No propagation and no process noise at dt=0: the time update is an
        // identity up to the sigma-point round trip.  Skipping it removes the
        // redundant predict on the second-head sequential calls.
    } else if (p.tangent_predict) {
        time_update_tangent<NST>(s, p, u, dt, c, wM, wC);
    } else {
        Vec3 bst_arr[kMaxStHeads] = {Vec3::Zero(), Vec3::Zero()};
        for (int j = 0; j < NST; ++j) bst_arr[j] = s.st_bias[j];
        typename D::Vec xs[D::kSP];
        std::array<Vec4, D::kSP> qs;
        {
            SAD_TIME(TQraSigmaPred);
            build_sigma<NST>(s.q, s.bias, bst_arr, P, c, xs, qs);
        }

typename D::Vec xpred[D::kSP];
        std::array<Vec4, D::kSP> qpred;
        typename D::Vec d[D::kSP];
        typename D::Vec dmean;
        Vec3 dbar = Vec3::Zero();
        Vec3 bbar = Vec3::Zero();
        Vec3 stbar[kMaxStHeads] = {Vec3::Zero(), Vec3::Zero()};
        typename D::Mat Pbar = D::Mat::Zero();
        {
            SAD_TIME(TQraPredict);
            // ---- disturbance-torque feedforward (onboard model) -----------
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

            for (int i = 0; i < D::kSP; ++i) {
                const Vec3 b_i(xs[i](3), xs[i](4), xs[i](5));
                Vec3 w;
                if (p.rate_source == QraUkfParams::RateSource::Imu) {
                    w = u.omega_meas - b_i;
                    if (p.ca_model && s.have_prev) {
                        const Vec3 alpha = (u.omega_meas - s.omega_prev) / dt;
                        w += 0.5 * alpha * dt;
                    }
                    // Commanded-torque midpoint: the gyro difference above is
                    // zero on the very step where a retarget starts (both
                    // samples are pre-ramp), but the command is already known.
                    if ((p.torque_midpoint || u.torque_midpoint) && dt > 0.0) {
                        Vec3 tau_ff = u.torque_cmd;
                        if (p.torque_lead != 0.0 && s.have_tau_prev)
                            tau_ff += p.torque_lead * (u.torque_cmd - s.tau_prev);
                        if (u.rigid_body_midpoint) {
                            const Vec3 rate = u.omega_meas - b_i;
                            tau_ff -= rate.cross(p.inertia.cwiseProduct(rate));
                        }
                        w += 0.5 * p.torque_scale *
                             p.inertia.cwiseInverse().cwiseProduct(tau_ff) * dt;
                    }
                    // Onboard disturbance angular acceleration: alpha = I^-1
                    // * tau, applied as the average over [t, t+dt].
                    if (inv_I_wrong.squaredNorm() > 0.0) {
                        w += inv_I_wrong.cwiseProduct(tau_dist) * dt * 0.5;
                    }
                } else {
                    w = s.omega_nom + b_i;
                }
                qpred[i] = quat_normalize(quat_mul(qs[i], quat_from_rotvec(w * dt)));
                xpred[i].template head<3>().setZero();
                xpred[i].template segment<3>(3) = b_i;
                for (int j = 0; j < NST; ++j)
                    xpred[i].template segment<3>(6 + 3 * j) =
                        xs[i].template segment<3>(6 + 3 * j);
            }

            // Tangent mean relative to the propagated central point.
            dmean = mean_tangent<NST>(qpred, xpred, wM, D::kSP, d);
            dbar = Vec3(dmean[0], dmean[1], dmean[2]);
            bbar = Vec3(dmean[3], dmean[4], dmean[5]);
            for (int j = 0; j < NST; ++j)
                stbar[j] = dmean.template segment<3>(6 + 3 * j);

            Pbar = D::Mat::Zero();
            Eigen::Matrix<double, D::kN, D::kSP> Dm;
            Eigen::Matrix<double, D::kSP, 1> wcv;
            for (int i = 0; i < D::kSP; ++i) {
                Dm.col(i) = d[i] - dmean;
                wcv[i] = wC[i];
            }
            // D W D^T as one fixed-size matrix product (see the update).
            Pbar.noalias() = Dm * wcv.asDiagonal() * Dm.transpose();
        }

        {
            SAD_TIME(TQraNoise);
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
            for (int j = 0; j < NST; ++j)
                for (int i = 6 + 3 * j; i < 9 + 3 * j; ++i) Pbar(i, i) += var_st;

            s.q = quat_normalize(quat_mul(qpred[0], quat_from_rotvec(dbar)));
            s.bias = bbar;
            for (int j = 0; j < NST; ++j) s.st_bias[j] = stbar[j];
            typename D::Mat Pnew = 0.5 * (Pbar + Pbar.transpose());
            bool finite = Pnew.allFinite() && s.q.allFinite() && s.bias.allFinite();
            for (int j = 0; j < NST; ++j) finite = finite && s.st_bias[j].allFinite();
            if (!finite) {
                Pnew = psd_clamp<NST>(Pnew);
                if (!s.q.allFinite()) s.q = Vec4(0, 0, 0, 1);
                if (!s.bias.allFinite()) s.bias.setZero();
                for (int j = 0; j < NST; ++j)
                    if (!s.st_bias[j].allFinite()) s.st_bias[j].setZero();
            }
            P = Pnew;
        }
    }
    if (_z) g_timing.add(TQraZeroPredict, sad_now_ns() - _tz);

    // ---------------- dropout coast ----------------------------------------
    // A valid frame from EITHER head means the epoch is not a dropout.  The
    // old test used q_valid_eff only, so a lone head-2 frame was fused and
    // then immediately treated as a coast (and the coast counter was not
    // reset).  Keep the frame-availability test separate from the update
    // result: a rejected frame still counts as data for the coast schedule,
    // matching the primary-head behaviour.
    const bool frame_available = q_valid_eff || q_valid2_eff;
    if (!frame_available && s.initialized) {
        SAD_TIME(TQraCoast);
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
                P.template block<3, 3>(0, 0) *= p.coast_inflate;
                P.template block<3, 3>(3, 3) *= p.coast_inflate;
                P = 0.5 * (P + P.transpose());
            }
        }
        y.coasting = true;
    } else if (frame_available) {
        s.coast_steps = 0;
    }

    // ---------------- the nominal rate (the torque model) ------------------
    if (p.rate_source != QraUkfParams::RateSource::Imu) {
        SAD_TIME(TQraRateModel);
        const Vec3 I = p.inertia;
        // The nominal rate is a *model*, and at the track step (dt = 1 s) an
        // explicit Euler update of the gyroscopic term is unstable: over the
        // two-orbit track phase a small torque-model error lets |omega_nom|
        // grow, the quadratic term then runs away, and the state becomes NaN.
        // Integrate it with sub-steps and bound it to a sane body rate; the
        // rate-error state absorbs whatever the model cannot explain.
        const int nsub = std::max(1, static_cast<int>(std::ceil(dt / 0.02)));
        const double hh = dt / static_cast<double>(nsub);
        for (int k = 0; k < nsub; ++k) {
            const Vec3 Iw(I[0] * s.omega_nom[0], I[1] * s.omega_nom[1],
                          I[2] * s.omega_nom[2]);
            const Vec3 tq = u.torque_cmd - s.omega_nom.cross(Iw);
            const Vec3 wdot(tq[0] / I[0], tq[1] / I[1], tq[2] / I[2]);
            s.omega_nom += wdot * hh;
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
    s.tau_prev = u.torque_cmd;
    s.have_tau_prev = true;

    y.q_hat = s.q;
    y.bias_hat = s.bias;
    for (int j = 0; j < NST; ++j) y.st_bias_hat[j] = s.st_bias[j];
    y.omega_hat = (p.rate_source == QraUkfParams::RateSource::Imu)
                      ? Vec3(u.omega_meas - s.bias)
                      : Vec3(s.omega_nom + s.bias);
    y.coast_steps = s.coast_steps;
}

} // namespace

void qraukf_init(QraUkfState& s, const QraUkfParams& p) {
    s.params = p;
    // The storage and the step dispatch cap the filter at kMaxStHeads = 2.
    // Clamp instead of silently accepting a value that the recursion cannot
    // represent; a third head has no q_meas3/st_head3 input.
    const int n_heads = std::min(std::max(p.n_st_heads, 1), kMaxStHeads);
    s.params.n_st_heads = n_heads;
    s.q = quat_normalize(p.q0);
    s.bias.setZero();
    s.P.setZero();
    s.P.topLeftCorner<3, 3>() = p.p0_att * Eigen::Matrix3d::Identity();
    const double p0_slow = (p.rate_source == QraUkfParams::RateSource::Actuator)
                               ? p.p0_rate : p.p0_bias;
    s.P.block<3, 3>(3, 3) = p0_slow * Eigen::Matrix3d::Identity();
    // One tracker-bias block per configured head.  With n_st_heads = 1 the
    // remaining storage rows stay zero and the kernel never touches them, so
    // the filter is the 9-state recursion exactly.
    for (int j = 0; j < kMaxStHeads; ++j) {
        s.st_bias[j].setZero();
        if (j < n_heads)
            s.P.block<3, 3>(6 + 3 * j, 6 + 3 * j) =
                p.p0_st * Eigen::Matrix3d::Identity();
    }
    s.initialized = false;
    s.omega_prev.setZero();
    s.have_prev = false;
    s.tau_prev.setZero();
    s.have_tau_prev = false;
    s.omega_nom.setZero();
    s.r_diag = Vec3::Constant(p.q_obs);
    s.r_win_n = 0;
    s.r_win_i = 0;
    s.r_adapt_updates = 0;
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
    s.measurements_initialized = 0;
    s.measurements_st_used = 0;
    s.measurements_rate_used = 0;
    s.measurements_hard_reject = 0;
    s.measurements_bias_gated = 0;
    s.measurements_jae_fault = 0;
    s.measurements_rate_rejected = 0;
    s.reject_streak = 0;
    s.prev_reject_innov.setZero();
    s.consistent_rejects = 0;
}

void qraukf_reset(QraUkfState& s) {
    qraukf_init(s, s.params);
}

void qraukf_step(const QraUkfInput& u, QraUkfState& s, QraUkfOutput& y, double dt) {
    SAD_TIME(TQraUkf);
    if (s.params.n_st_heads >= 2) {
        step_impl<2>(u, s, y, dt);
    } else {
        step_impl<1>(u, s, y, dt);
    }
}

double qraukf_nees(const QraUkfState& s, const Vec4& q_true,
                   const Vec3& slow_true) {
    if (!s.nees_valid) return std::nan("1");
    // The QRAUKF covariance is already expressed in the local rotation
    // tangent, so the quaternion error is the rotation vector.  The tracker
    // bias blocks are excluded because the caller's truth does not carry them
    // (and, for two heads, their difference is the observable part while their
    // common mode is a gauge freedom -- a NEES against truth would penalise an
    // unobservable direction).  The 6x6 attitude+slow block is the same
    // quantity a 6-state filter would report.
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