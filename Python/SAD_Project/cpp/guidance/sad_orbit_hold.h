#pragma once
// sad::OrbitHold -- in-flight hold of the orbit radius (REQ-001, option b).
//
// The ACS has no authority over the orbit as long as the thrusters are used
// for torque only: the allocation asks for zero net force, so the radius is
// set by the injection and nothing else can move it.  This module adds the
// missing capability: it turns the radius error into a commanded inertial
// acceleration, which the allocator turns into a thrust direction.
//
// The requirement (REQ-001) is a one-sided bound on the radius:
//
//     |r| - R_orbit <= 5 km   over the track phase
//
// so the controller is a *box hold*, not a station-keeping law: it only acts
// when the error leaves the deadband, which makes the propellant duty cycle
// proportional to how often the requirement is actually at risk.
//
// Two errors have to be distinguished:
//
//   * the energy error (the semi-major axis is off by dA) -- this is what
//     makes the *mean* radius wrong and it is the expensive one to fix: it
//     needs a prograde/retrograde burn (dV = v*dA/(2*a)).
//   * the shape error (the eccentricity) -- this is the oscillation of the
//     radius inside one orbit and cannot be cancelled by a slow servo.
//
// The law therefore nulls the energy error down to a deadband and damps the
// radial excursion, and it does not attempt to circularise.

#include "sad_types.h"

namespace sad {

struct OrbitHoldParams {
    bool enabled = false;
    double r_ref = 0.0;          // reference radius [m]
    double a_deadband = 0.0;      // energy deadband [m]: stop burning below it
    double deadband = 0.0;        // radial deadband [m]: no radial thrust inside it
    double k_a = 0.0;             // energy servo gain [1/s^2]
    double k_x = 0.0;             // radial position gain [1/s^2]
    double k_xd = 0.0;            // radial rate gain [1/s]
    double max_accel = 0.125;     // acceleration limit [m/s^2] (1 N on 8 kg)
};

struct OrbitHoldInput {
    Vec3 r;                      // inertial position [m]
    Vec3 v;                      // inertial velocity [m/s]
    double mu = 3.986004418e14;  // gravitational parameter [m^3/s^2]
};

struct OrbitHoldOutput {
    Vec3 accel = Vec3::Zero();   // commanded inertial acceleration [m/s^2]
    double radial_err = 0.0;     // |r| - r_ref [m]
    double radial_rate = 0.0;    // d(|r|)/dt [m/s]
    double a_err = 0.0;          // semi-major axis - r_ref [m]
    bool active = false;         // true when the controller is thrusting
};

// Evaluate the box-hold law.  Pure function of the input: no state, no time.
void orbit_hold_step(const OrbitHoldParams& p, const OrbitHoldInput& in, OrbitHoldOutput& out);

} // namespace sad
