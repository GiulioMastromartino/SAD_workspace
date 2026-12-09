#include "sad_controller_quat_pd.h"
#include "sad_timing.h"

namespace sad {
void quatpd_init(QuatPDState& s, const QuatPDParams& p) {
    // Every *_init() must fully define the state: reset() re-derives a run from
    // the configuration, and a surviving integral term would make it depend on
    // whatever ran before (found by the ABI reset test).
    s.params = p;
    s.mode = CtrlMode::Detumble;
    s.integral.setZero();
}
void quatpd_step(const QuatPDInput& u, QuatPDState& s, QuatPDOutput& y, double dt) {
    SAD_TIME(TQuatPD);
    const QuatPDParams& p = s.params;
    s.mode = u.mode;
    double K, P, Ki;
    switch (u.mode) {
        case CtrlMode::Detumble: K = p.detumble_K; P = p.detumble_P; Ki = p.detumble_Ki; break;
        case CtrlMode::Slew:     K = p.slew_K;     P = p.slew_P;     Ki = p.slew_Ki;     break;
        case CtrlMode::Track:    K = p.track_K;    P = p.track_P;    Ki = p.track_Ki;    break;
    }
    Vec3 e;
    if (p.error_form == 1) {
        // MRP of the shortest rotation from the desired to the current
        // attitude.  sigma = v / (1 + w), with the quaternion sign chosen
        // so w >= 0 (the shadow set).  The factor 2 makes 2*sigma match the
        // vector part of the quaternion error for small angles, so the
        // existing K/P gains retain their small-angle meaning.
        Vec4 qe = quat_normalize(quat_mul(quat_conj(u.q_desired), u.q_current));
        if (qe[3] < 0.0) { qe = -qe; }
        const double denom = 1.0 + qe[3];
        e = (2.0 / denom) * Vec3(qe[0], qe[1], qe[2]);
    } else if (p.error_form == 2) {
        // Quaternion vector without the shortest-path sign flip.  This is
        // continuous through 180 deg (no direction ambiguity), so the PD
        // keeps pushing in the same sense and rotates through the long way
        // instead of chattering on the anti-target saddle.
        Vec4 qe = quat_normalize(quat_mul(quat_conj(u.q_desired), u.q_current));
        e = Vec3(qe[0], qe[1], qe[2]);
    } else if (p.error_form == 3) {
        // Basilisk-style MRP feedback: raw sigma (no 2x scaling), shadow set.
        Vec4 qe = quat_normalize(quat_mul(quat_conj(u.q_desired), u.q_current));
        if (qe[3] < 0.0) { qe = -qe; }
        const double denom = 1.0 + qe[3];
        e = (1.0 / denom) * Vec3(qe[0], qe[1], qe[2]);
    } else {
        e = quat_error_vec(u.q_desired, u.q_current);
    }
    if (u.error_scale != 1.0) e *= u.error_scale;
    if (u.use_los_gain) {
        const double ec = e.dot(u.los_axis_cross);
        const double ei = e.dot(u.los_axis_inplane);
        e += (u.los_gain_cross - 1.0) * ec * u.los_axis_cross;
        e += (u.los_gain_inplane - 1.0) * ei * u.los_axis_inplane;
    }
    // integral with anti-windup clamp
    s.integral += e * dt;
    for (int i = 0; i < 3; ++i) {
        if (s.integral[i] > p.integral_limit) s.integral[i] = p.integral_limit;
        if (s.integral[i] < -p.integral_limit) s.integral[i] = -p.integral_limit;
    }
    // Step-aware effective gains: the explicit torque below is algebraically
    // equivalent to a backward-Euler update of the per-axis attitude/rate loop.
    const bool implicit_allowed =
        p.implicit_dt && (!p.implicit_track_only || u.mode == CtrlMode::Track);
    for (int i = 0; i < 3; ++i) {
        double Ke = K, Pe = P, Kie = Ki;
        if (implicit_allowed && dt > 0.0 && p.inertia[i] > 0.0) {
            const double D = quatpd_implicit_scale(K, P, p.inertia[i], dt);
            Ke = K / D;
            Pe = (P + 0.5 * dt * K) / D;
            Kie = Ki / D;
        }
        y.torque_b[i] = -Ke * e[i] - Pe * (u.omega[i] - u.omega_ref[i]) - Kie * s.integral[i];
    }
}
void quatpd_reset(QuatPDState& s) { s.mode = CtrlMode::Detumble; s.integral.setZero(); }
} // namespace sad
