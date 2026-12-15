#pragma once
// Lab 10 Task 1 controller: proportional rate damper (detumbling).
//
//   omega_e = omega_hat - omega_d,        omega_d = 0 in the lab
//   u       = -K omega_e                 K = diag(K)
//
// The law is the one of the Lab 10 whiteboard and of notes part 3, pp. 52-54:
// V = 1/2 omega' I omega, V_dot = omega' u = -omega' K omega < 0 for any
// symmetric positive-definite K.  The lab caller offers two gain choices:
//
//   gain_id = 1:  K = k I,  k = I_max / T_c   (T_c on the slowest axis)
//   gain_id = 2:  K = I / T_c                 (T_c on every axis)
//
// The block exposes K directly, so either choice is a mask value and the
// module has no notion of "gain mode".  The torque is NOT saturated here: the
// lab's Control subsystem outputs u_id unsat, and the actuator chain applies
// tau_max.  Saturating in the block would break parity with that reference.

#include "sad_types.h"

namespace sad {

struct LabDetumbleParams {
    // Diagonal torque gain [N m s].  Every component must be >= 0.
    Vec3 K = Vec3::Zero();
};

struct LabDetumbleState {
    LabDetumbleParams params;
};

struct LabDetumbleInput {
    Vec3 omega = Vec3::Zero();      // measured/true body rate
    Vec3 omega_ref = Vec3::Zero();  // reference rate (the lab's omega_d)
};

struct LabDetumbleOutput {
    Vec3 torque_b = Vec3::Zero();
    Vec3 omega_e = Vec3::Zero();
};

void lab_detumble_init(LabDetumbleState& s, const LabDetumbleParams& p);
void lab_detumble_step(const LabDetumbleInput& u, LabDetumbleState& s,
                       LabDetumbleOutput& y, double dt);
void lab_detumble_reset(LabDetumbleState& s);

} // namespace sad
