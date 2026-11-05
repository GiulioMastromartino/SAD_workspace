#include "sad_att_ukf.h"
#include "sad_timing.h"

#include <cmath>

namespace sad {

namespace {
constexpr int kN = 6;            // states: 3 attitude + 3 bias
constexpr int kSP = 2 * kN + 1;   // sigma points

// Modified Rodrigues (Gibbs) parameters <-> quaternion.
inline Vec4 gibbs_to_quat_impl(const Vec3& v) {
    const double n2 = v.squaredNorm();
    const double d = 1.0 + n2;
    Vec4 q;
    q[0] = 2.0 * v[0] / d;
    q[1] = 2.0 * v[1] / d;
    q[2] = 2.0 * v[2] / d;
    q[3] = (1.0 - n2) / d;
    return q;
}
inline Vec3 quat_to_gibbs_impl(const Vec4& q) {
    const double d = 1.0 + q[3];
    if (std::fabs(d) < 1e-12) return Vec3::Zero();
    return Vec3(q[0] / d, q[1] / d, q[2] / d);
}
// sigma points of the (attitude, bias) state around the nominal
inline void sigma_points(const Vec3& v, const Vec3& b,
                         const Eigen::Matrix<double, 6, 6>& P, double c,
                         Eigen::Matrix<double, 6, 2 * kN + 1>& xs) {
    const Eigen::Matrix<double, 6, 6> L = P.llt().matrixL();
    xs.col(0) << v, b;
    for (int i = 0; i < kN; ++i) {
        const Eigen::Matrix<double, 6, 1> d = std::sqrt(c) * L.col(i);
        xs.col(1 + i)     = xs.col(0) + d;
        xs.col(1 + kN + i) = xs.col(0) - d;
    }
}

inline Vec3 quat_to_rotvec_impl(const Vec4& q) {
    Vec3 v(q[0], q[1], q[2]);
    const double n = v.norm();
    if (n < 1e-14) return Vec3::Zero();
    double w = q[3];
    if (w < 0.0) { v = -v; w = -w; }        // shortest path
    const double ang = 2.0 * std::atan2(n, w);
    return v * (ang / n);
}

// Snapshot the posterior at a fused measurement.  NEES is evaluated later,
// when the caller has the truth at the same instant.
inline void store_nees(AttUkfState& s) {
    s.nees_q = s.q;
    s.nees_slow = s.bias;
    s.nees_omega_nom = s.omega_nom;
    s.nees_P = s.P;
    s.nees_valid = true;
}
} // namespace

Vec4 gibbs_to_quat(const Vec3& v) { return gibbs_to_quat_impl(v); }
Vec3 quat_to_gibbs(const Vec4& q) { return quat_to_gibbs_impl(q); }
Vec3 quat_to_rotvec(const Vec4& q) { return quat_to_rotvec_impl(q); }

void att_ukf_init(AttUkfState& s, const AttUkfParams& p) {
    s.params = p;
    s.q = p.q0;
    s.bias.setZero();
    s.P.setZero();
    s.P.topLeftCorner<3, 3>() = p.p0_att * Eigen::Matrix3d::Identity();
    // The second slot is the gyro bias (IMU mode) or the rate error
    // (actuator mode): the two need very different initial variances.
    const double p0_slow = (p.rate_source == AttUkfParams::RateSource::Actuator)
                             ? p.p0_rate : p.p0_bias;
    s.P.bottomRightCorner<3, 3>() = p0_slow * Eigen::Matrix3d::Identity();
    s.initialized = false;
    s.omega_prev.setZero();
    s.have_prev = false;
    s.omega_nom.setZero();
    s.measurements_used = 0;
    s.measurements_rejected = 0;
    s.reject_streak = 0;
    s.last_nis = 0.0;
    s.last_nis_valid = false;
    s.nees_q = s.q;
    s.nees_slow = s.bias;
    s.nees_omega_nom = s.omega_nom;
    s.nees_P = s.P;
    s.nees_valid = false;
}

void att_ukf_reset(AttUkfState& s) {
    att_ukf_init(s, s.params);
}

void att_ukf_step(const AttUkfInput& u, AttUkfState& s, AttUkfOutput& y, double dt) {
    SAD_TIME(TAttUkf);
    const AttUkfParams& p = s.params;
    y.q_hat = s.q;
    y.bias_hat = s.bias;
    y.omega_hat = (p.rate_source == AttUkfParams::RateSource::Imu)
                     ? Vec3(u.omega_meas - s.bias)
                     : Vec3(s.omega_nom + s.bias);
    y.updated = false;
    y.rejected = false;
    s.last_nis_valid = false;
    s.nees_valid = false;
    if (!p.enabled) return;

    // ---------------- scaled-UKF weights (Basilisk convention) -------------
    const double lambda = p.alpha * p.alpha * (kN + p.kappa) - kN;
    const double c = kN + lambda;
    if (!(c > 1e-12)) return;                 // degenerate parameters
    double wM[kSP], wC[kSP];
    wM[0] = lambda / c;
    wC[0] = wM[0] + (1.0 - p.alpha * p.alpha + p.beta);
    for (int i = 1; i < kSP; ++i) {
        wM[i] = 1.0 / (2.0 * c);
        wC[i] = wM[i];
    }

    // ---------------- first measurement: initialise the attitude -----------
    if (!s.initialized) {
        if (u.q_valid) {
            s.q = quat_normalize(u.q_meas);
            s.bias.setZero();
            s.P.setZero();
            s.P.topLeftCorner<3, 3>() = p.p0_att * Eigen::Matrix3d::Identity();
            const double p0_slow = (p.rate_source == AttUkfParams::RateSource::Actuator)
                                     ? p.p0_rate : p.p0_bias;
            s.P.bottomRightCorner<3, 3>() = p0_slow * Eigen::Matrix3d::Identity();
            s.initialized = true;
            s.measurements_used++;
            y.updated = true;
            store_nees(s);
        }
    } else if (u.q_valid) {
        // ---------------- measurement update (at the current time) ---------
        // The state is at the time of the measurement: the previous step
        // predicted it forward by exactly one step.  Fusing a *stale*
        // measurement (one step old) would put the whole model error into
        // the innovation, and the weakly observable gyro bias would absorb
        // it.
        Eigen::Matrix<double, 6, 1> x0;
        x0.head<3>() = quat_to_gibbs(s.q);
        x0.tail<3>() = s.bias;
        Eigen::Matrix<double, 6, kSP> xs;
        sigma_points(x0.head<3>(), x0.tail<3>(), s.P, c, xs);

        // measurement model: the rotation vector of q_meas relative to each
        // sigma point's attitude (body frame)
        Eigen::Matrix<double, 3, kSP> zs;
        for (int i = 0; i < kSP; ++i) {
            const Vec4 q_i = gibbs_to_quat(Vec3(xs(0, i), xs(1, i), xs(2, i)));
            zs.col(i) = quat_to_rotvec(quat_mul(u.q_meas, quat_conj(q_i)));
        }
        Eigen::Matrix<double, 3, 1> zbar = Eigen::Matrix<double, 3, 1>::Zero();
        for (int i = 0; i < kSP; ++i) zbar += wM[i] * zs.col(i);
        Eigen::Matrix<double, 3, 3> S = Eigen::Matrix<double, 3, 3>::Zero();
        Eigen::Matrix<double, 6, 3> Pxz = Eigen::Matrix<double, 6, 3>::Zero();
        // Cache the sigma-point deviations dx_i = xs.col(i) - x0 so the
        // second loop does not recompute them (pure CSE, same rounding).
        Eigen::Matrix<double, 6, kSP> dX;
        for (int i = 0; i < kSP; ++i) {
            const Eigen::Matrix<double, 3, 1> dz = zs.col(i) - zbar;
            S += wC[i] * dz * dz.transpose();
            dX.col(i) = xs.col(i) - x0;
            Pxz += wC[i] * dX.col(i) * dz.transpose();
        }
        S(0, 0) += p.q_obs;
        S(1, 1) += p.q_obs;
        S(2, 2) += p.q_obs;

        // Innovation gate: the normalised innovation squared (NIS) against the
        // measurement covariance catches a per-axis outlier.
        const Eigen::Matrix<double, 3, 1> innov = zbar;   // residual of the mean
        const Eigen::Matrix<double, 3, 3> Si = S.inverse();
        const double nis = innov.dot(Si * innov);
        s.last_nis = nis;
        s.last_nis_valid = true;
        if (p.gate_sigma > 0.0) {
            if (nis > p.gate_sigma * p.gate_sigma) {
                s.measurements_rejected++;
                s.reject_streak++;
                y.rejected = true;
                if (s.reject_streak > s.reset_after) {
                    // The gate must not be able to starve the filter: after a
                    // run of rejected measurements the attitude is re-anchored
                    // on the measurement and the covariance is reset.
                    s.q = quat_normalize(u.q_meas);
                    s.P.setZero();
                    s.P.topLeftCorner<3, 3>() = p.p0_att * Eigen::Matrix3d::Identity();
                    const double p0_slow = (p.rate_source == AttUkfParams::RateSource::Actuator)
                                             ? p.p0_rate : p.p0_bias;
                    s.P.bottomRightCorner<3, 3>() = p0_slow * Eigen::Matrix3d::Identity();
                    s.reject_streak = 0;
                }
            } else {
                s.reject_streak = 0;
                const Eigen::Matrix<double, 6, 3> K = Pxz * Si;
                // The "measurement" of this filter is the identity rotation,
                // so the innovation is z_meas - z_bar = -z_bar.
                Eigen::Matrix<double, 6, 1> dx = -K * innov;
                // The bias is only updated when the innovation is consistent
                // with the model; otherwise the model error would be
                // attributed to the bias and the estimate would run away.
                if (p.gate_bias_sigma > 0.0 &&
                    nis > p.gate_bias_sigma * p.gate_bias_sigma) {
                    dx.tail<3>().setZero();
                    s.measurements_rejected++;
                    y.rejected = true;
                }
                const Vec3 v_new = quat_to_gibbs(s.q) + dx.head<3>();
                s.q = quat_normalize(gibbs_to_quat(v_new));
                s.bias += dx.tail<3>();
                s.P = s.P - K * S * K.transpose();
                s.P = 0.5 * (s.P + s.P.transpose());
                s.measurements_used++;
                y.updated = true;
                store_nees(s);
            }
        } else {
            const Eigen::Matrix<double, 6, 3> K = Pxz * Si;
            Eigen::Matrix<double, 6, 1> dx = -K * innov;
            if (p.gate_bias_sigma > 0.0 &&
                nis > p.gate_bias_sigma * p.gate_bias_sigma) {
                dx.tail<3>().setZero();
                s.measurements_rejected++;
            }
            const Vec3 v_new = quat_to_gibbs(s.q) + dx.head<3>();
            s.q = quat_normalize(gibbs_to_quat(v_new));
            s.bias += dx.tail<3>();
            s.P = s.P - K * S * K.transpose();
            s.P = 0.5 * (s.P + s.P.transpose());
            s.measurements_used++;
            y.updated = true;
            store_nees(s);
        }
    }

    // ---------------- the rate measurement (the IMU against the model) ------
    // Only in the ImuAndActuator variant.  The torque model gives the
    // nominal rate omega_nom and the IMU measures the truth, so their
    // difference *is* the rate error:
    //
    //     z = omega_meas - omega_nom = b + noise
    //
    // This is a linear measurement of the slow state, so the update is the
    // plain Kalman algebra on that block.  What it buys is observability:
    // the slow state (the gyro bias, folded into the rate error) is now
    // measured every sample instead of being inferred from the attitude
    // sequence, which is what makes the estimator survive a star-tracker
    // dropout during the high-rate manoeuvre.
    if (p.rate_source == AttUkfParams::RateSource::ImuAndActuator &&
        s.initialized) {
        const Vec3 z = u.omega_meas - s.omega_nom;
        Eigen::Matrix3d S = s.P.bottomRightCorner<3, 3>() +
                            p.r_rate * Eigen::Matrix3d::Identity();
        const Eigen::Matrix<double, 6, 3> Pbb = s.P.rightCols<3>();
        const Eigen::Matrix<double, 1, 3> innov = (z - s.bias).transpose();
        bool accept = true;
        Eigen::Matrix3d Si = S.inverse();
        if (p.gate_rate_sigma > 0.0) {
            const double nis = innov.dot(Si * innov.transpose());
            accept = (nis <= p.gate_rate_sigma * p.gate_rate_sigma);
        }
        if (accept) {
            const Eigen::Matrix<double, 6, 3> K = Pbb * Si;
            const Eigen::Matrix<double, 6, 1> dx = K * innov.transpose();
            s.bias += dx.tail<3>();
            s.P = s.P - K * S * K.transpose();
            s.P = 0.5 * (s.P + s.P.transpose());
            s.measurements_used++;
            y.updated = true;
            store_nees(s);
        } else {
            s.measurements_rejected++;
            y.rejected = true;
        }
    }

    // ---------------- time update (predict forward by dt) -----------------
    {
        Eigen::Matrix<double, 6, kSP> xs;
        sigma_points(quat_to_gibbs(s.q), s.bias, s.P, c, xs);
        Eigen::Matrix<double, 6, kSP> xs_pred;
        for (int i = 0; i < kSP; ++i) {
            const Vec4 q_i = gibbs_to_quat(Vec3(xs(0, i), xs(1, i), xs(2, i)));
            const Vec3 b_i(xs(3, i), xs(4, i), xs(5, i));
            Vec3 w;
            if (p.rate_source == AttUkfParams::RateSource::Imu) {
                // The rate is measured: the gyro, less the estimated bias.
                w = u.omega_meas - b_i;
                if (p.ca_model && s.have_prev) {
                    // mid-step rate: extrapolate the (piecewise linear) rate
                    const Vec3 alpha = (u.omega_meas - s.omega_prev) / dt;
                    w = w + 0.5 * alpha * dt;
                }
            } else {
                // The rate comes from the control output (with or without an
                // IMU): the filter's own nominal rate, propagated from the
                // commanded torque, plus the estimated rate error.
                w = s.omega_nom + b_i;
            }
            const double a = w.norm();
            Vec4 dq(0, 0, 0, 1);
            if (a > 1e-14) {
                const double s = std::sin(0.5 * a * dt) / a;
                dq = Vec4(w[0] * s, w[1] * s, w[2] * s, std::cos(0.5 * a * dt));
            }
            const Vec4 q_new = quat_normalize(quat_mul(q_i, dq));
            xs_pred.block<3, 1>(0, i) = quat_to_gibbs(q_new);
            xs_pred.block<3, 1>(3, i) = b_i;
        }
        Eigen::Matrix<double, 6, 1> xbar = Eigen::Matrix<double, 6, 1>::Zero();
        for (int i = 0; i < kSP; ++i) xbar += wM[i] * xs_pred.col(i);
        Eigen::Matrix<double, 6, 6> Pbar = Eigen::Matrix<double, 6, 6>::Zero();
        for (int i = 0; i < kSP; ++i) {
            const Eigen::Matrix<double, 6, 1> d = xs_pred.col(i) - xbar;
            Pbar += wC[i] * d * d.transpose();
        }
        // process noise, scaled by gamma (the Basilisk tuning parameter)
        if (p.rate_source == AttUkfParams::RateSource::Imu) {
            // The gyro's random walk drives the attitude; the bias has its
            // own random walk.
            Pbar(0, 0) += p.gamma * p.q_gyro * dt;
            Pbar(1, 1) += p.gamma * p.q_gyro * dt;
            Pbar(2, 2) += p.gamma * p.q_gyro * dt;
            Pbar(3, 3) += p.gamma * p.q_bias * dt;
            Pbar(4, 4) += p.gamma * p.q_bias * dt;
            Pbar(5, 5) += p.gamma * p.q_bias * dt;
        } else {
            // The attitude random walk (the torque model is not perfect) and
            // the rate-error random walk (the commanded torque is not the
            // applied one).
            Pbar(0, 0) += p.gamma * p.q_att * dt;
            Pbar(1, 1) += p.gamma * p.q_att * dt;
            Pbar(2, 2) += p.gamma * p.q_att * dt;
            Pbar(3, 3) += p.gamma * p.q_rate * dt;
            Pbar(4, 4) += p.gamma * p.q_rate * dt;
            Pbar(5, 5) += p.gamma * p.q_rate * dt;
        }

        s.q = quat_normalize(gibbs_to_quat(Vec3(xbar(0), xbar(1), xbar(2))));
        s.bias = Vec3(xbar(3), xbar(4), xbar(5));
        s.P = 0.5 * (Pbar + Pbar.transpose());
    }

    // ---------------- the nominal rate (the torque model) ------------------
    // Only in the actuator mode: the filter advances its own nominal rate
    // with the *commanded* torque and the nominal inertia,
    //
    //     omega_dot = I^-1 (tau_cmd - omega x I omega)
    //
    // so that the next interval is propagated with the same model.  The
    // difference between this and the truth -- the applied torque is not the
    // commanded one -- is what the rate-error state has to estimate.
    if (p.rate_source != AttUkfParams::RateSource::Imu) {
        const Vec3 I = p.inertia;
        const Vec3 Iw = Vec3(I[0] * s.omega_nom[0], I[1] * s.omega_nom[1], I[2] * s.omega_nom[2]);
        const Vec3 tq = u.torque_cmd - s.omega_nom.cross(Iw);
        const Vec3 wdot(tq[0] / I[0], tq[1] / I[1], tq[2] / I[2]);
        s.omega_nom += wdot * dt;
    }

    s.omega_prev = u.omega_meas;
    s.have_prev = true;

    y.q_hat = s.q;
    y.bias_hat = s.bias;
    // The filter's rate estimate: the gyro less the bias, or the torque
    // model's nominal rate plus the estimated rate error.
    y.omega_hat = (p.rate_source == AttUkfParams::RateSource::Imu)
                     ? Vec3(u.omega_meas - s.bias)
                     : Vec3(s.omega_nom + s.bias);
}

double att_ukf_nees(const AttUkfState& s, const Vec4& q_true,
                    const Vec3& slow_true) {
    if (!s.nees_valid) return std::nan("1");
    // The AttUkf covariance lives in the local Gibbs chart.  The error is
    // the same local rotation the measurement update uses, expressed in that
    // chart; for small errors this is also the rotation vector.
    const Vec3 e_att = quat_to_gibbs(quat_mul(q_true, quat_conj(s.nees_q)));
    const Vec3 e_slow = slow_true - s.nees_slow;
    Eigen::Matrix<double, 6, 1> e;
    e << e_att, e_slow;
    Eigen::LDLT<Eigen::Matrix<double, 6, 6>> ldlt(s.nees_P);
    if (ldlt.info() != Eigen::Success) return std::nan("1");
    const Eigen::Matrix<double, 6, 1> w = ldlt.solve(e);
    const double nees = e.dot(w);
    return std::isfinite(nees) ? nees : std::nan("1");
}

double att_ukf_nees_att(const AttUkfState& s, const Vec4& q_true) {
    if (!s.nees_valid) return std::nan("1");
    const Vec3 e = quat_to_gibbs(quat_mul(q_true, quat_conj(s.nees_q)));
    const Eigen::Matrix3d P = s.nees_P.topLeftCorner<3, 3>();
    Eigen::LDLT<Eigen::Matrix3d> ldlt(P);
    if (ldlt.info() != Eigen::Success) return std::nan("1");
    const Vec3 w = ldlt.solve(e);
    const double nees = e.dot(w);
    return std::isfinite(nees) ? nees : std::nan("1");
}

} // namespace sad
