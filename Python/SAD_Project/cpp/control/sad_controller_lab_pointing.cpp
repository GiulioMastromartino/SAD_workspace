#include "sad_controller_lab_pointing.h"

namespace sad {

Vec3 lab10_nominal_inertia() {
    constexpr double mass = 10.0, lx = 0.366, ly = 0.2263, lz = 0.100;
    return mass / 12.0 * Vec3(ly * ly + lz * lz, lx * lx + lz * lz, lx * lx + ly * ly);
}

LabPointingParams lab10_pointing_params() {
    LabPointingParams p;
    p.inertia = lab10_nominal_inertia();
    p.k2 = 8.0 * 2.4e-6 / 190e-6;
    p.k1 = 2.0 * 0.7 * std::sqrt(p.k2 * p.inertia.maxCoeff());
    return p;
}

void lab_pointing_init(LabPointingState& s, const LabPointingParams& p) {
    s.params = p;
}

void lab_pointing_step(const LabPointingInput& u, LabPointingState& s,
                       LabPointingOutput& y, double dt) {
    (void)dt;                       // memoryless

    const Vec4 q_hat = quat_normalize(u.q);
    const Vec4 q_d   = quat_normalize(u.q_d);

    // q_e = Q(q_d) q_hat = conj(q_d) (x) q_hat, the lab's 4x4 Q matrix.
    Vec4 q_e = quat_normalize(quat_mul(quat_conj(q_d), q_hat));
    const Mat3 A_e = quat_to_dcm(q_e);

    // The rate error lives in body axes: omega_e = omega_hat - A_e omega_d.
    const Vec3 omega_e = u.omega - A_e * u.omega_d;

    y.q_e = q_e;
    y.omega_e = omega_e;

    if (!u.pointing) {
        // Start-up rate damping branch of the lab's mode logic.
        y.torque_b = -s.params.k1 * u.omega;
        return;
    }

    const Vec3 q_v(q_e[0], q_e[1], q_e[2]);
    const Vec3 J = s.params.inertia;

    // u_p = -k1 omega_e - 2 k2 q4e q_e,v
    Vec3 tau = -s.params.k1 * omega_e - (2.0 * s.params.k2 * q_e[3]) * q_v;

    // u_g = omega x J omega (kills the gyroscopic term in V_dot).
    tau += u.omega.cross(Vec3(J[0] * u.omega[0],
                              J[1] * u.omega[1],
                              J[2] * u.omega[2]));

    // u_t = J (A_e omega_d_dot - omega_e x A_e omega_d)
    const Vec3 A_wd = A_e * u.omega_d;
    const Vec3 ff = A_e * u.omega_d_dot - omega_e.cross(A_wd);
    tau += Vec3(J[0] * ff[0], J[1] * ff[1], J[2] * ff[2]);

    y.torque_b = tau;
}

void lab_pointing_reset(LabPointingState& s) {
    (void)s;
}

} // namespace sad
