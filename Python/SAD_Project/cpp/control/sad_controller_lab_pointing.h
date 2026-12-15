#pragma once
// Lab 10 Task 2 controller: Lyapunov attitude pointing / tracking law.
//
// The error and the law are the ones of the Lab 10 notes (part 3, pp. 56-59)
// and of the colleague's `Control_System/Control` subsystem:
//
//   q_e     = Q(q_d) q_hat = conj(q_d) (x) q_hat     (scalar-last)
//   A_e     = A(q_e)
//   omega_e = omega_hat - A_e omega_d
//
//   u = -k1 omega_e - 2 k2 q4e q_e,v
//       + omega_hat x (J omega_hat)
//       + J ( A_e omega_d_dot - omega_e x (A_e omega_d) )
//
// with H(q4e) = 1 - q4e^2 (no unwinding: the factor q4e flips the proportional
// action when the error quaternion changes hemisphere).
//
// `pointing = false` reproduces the lab's start-up mode logic: while the
// estimate has not been initialised the law is rate damping only,
//
//   u = -k1 omega_hat.
//
// The module is memoryless: the reference attitude and its two derivatives are
// inputs, because the lab's Reference subsystem (nadir / OCTL tracking frame)
// is a separate component and is validated separately.  The torque is NOT
// saturated here: the lab's Control subsystem outputs u_id unsat and the
// actuator applies tau_max.  Saturating in the block would break parity.

#include "sad_types.h"

namespace sad {

struct LabPointingParams {
    double k1 = 0.0;                 // rate gain [N m s/rad]
    double k2 = 0.0;                 // attitude gain [N m/rad]
    Vec3 inertia = Vec3::Ones();     // diagonal J used by the law [kg m^2]
};

// Shared Lab 10 caller preset for the Simulink blocks and mission kernel.
Vec3 lab10_nominal_inertia();
LabPointingParams lab10_pointing_params();

struct LabPointingState {
    LabPointingParams params;
};

struct LabPointingInput {
    Vec4 q = Vec4(0, 0, 0, 1);          // attitude estimate/truth, scalar-last
    Vec3 omega = Vec3::Zero();          // body rate estimate/truth
    Vec4 q_d = Vec4(0, 0, 0, 1);        // reference attitude, scalar-last
    Vec3 omega_d = Vec3::Zero();        // reference rate, reference axes
    Vec3 omega_d_dot = Vec3::Zero();    // reference angular acceleration
    bool pointing = true;               // false = rate damping only (mode 0)
};

struct LabPointingOutput {
    Vec3 torque_b = Vec3::Zero();
    Vec4 q_e = Vec4(0, 0, 0, 1);        // normalised error quaternion
    Vec3 omega_e = Vec3::Zero();        // body-frame rate error
};

void lab_pointing_init(LabPointingState& s, const LabPointingParams& p);
void lab_pointing_step(const LabPointingInput& u, LabPointingState& s,
                       LabPointingOutput& y, double dt);
void lab_pointing_reset(LabPointingState& s);

} // namespace sad
