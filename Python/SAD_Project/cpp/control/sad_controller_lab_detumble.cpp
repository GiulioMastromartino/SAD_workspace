#include "sad_controller_lab_detumble.h"

namespace sad {

void lab_detumble_init(LabDetumbleState& s, const LabDetumbleParams& p) {
    s.params = p;
}

void lab_detumble_step(const LabDetumbleInput& u, LabDetumbleState& s,
                       LabDetumbleOutput& y, double dt) {
    (void)dt;                       // memoryless
    y.omega_e = u.omega - u.omega_ref;
    for (int i = 0; i < 3; ++i) y.torque_b[i] = -s.params.K[i] * y.omega_e[i];
}

void lab_detumble_reset(LabDetumbleState& s) {
    // params are configuration, not state; nothing to reset.
    (void)s;
}

} // namespace sad
