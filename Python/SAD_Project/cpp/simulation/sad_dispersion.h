#pragma once
// sad::Dispersion -- the Monte-Carlo initial-condition ensemble.
//
// ONE implementation, used by the batch (the optimizer's Monte Carlo), by the
// Simulink Monte-Carlo model and by the diagnostics, so that every Monte Carlo
// in the project draws the same ensemble and a run index means the same thing
// everywhere.
//
// THE LAW
// -------
// Every dispersed quantity is stated as a **3-sigma envelope** (the number the
// launcher or the ACS declares), and the draw is a **white Gaussian truncated
// at 3 sigma**:
//
//     x = N(0, (E/3)^2),  rejected outside [-E, E]
//
// with E the declared envelope.  Two properties matter:
//
//   * the *support* of every draw is exactly the declared envelope, so the
//     ensemble can never leave the stated bounds;
//   * the law is white: the draws of one run are independent, and the whole
//     ensemble is a deterministic function of (seed, run index), so common
//     random numbers hold -- the same (seed, run) always produces the same
//     initial condition, whatever else is being compared.
//
// The alternative law `flat = true` draws uniformly on [-E, E] instead.  It is
// the *baseline* law (the one the REQ-001 evidence was measured against before
// the injection spec was tightened) and is kept only as a conservative bracket:
// it puts more probability in the tails, so a requirement that holds under it
// holds under the production law too.

#include "sad_types.h"

#include <cstdint>

namespace sad {

// The declared 3-sigma envelopes of the dispersed quantities.
struct DispersionParams {
    // Injection state (the launcher's spec).
    double disp_r_m   = 1000.0;    // injection position [m]
    double disp_v_mps = 0.5;       // injection velocity [m/s]
    // ACS-side dispersions.
    double mass_sigma    = 0.05;   // relative mass
    double inertia_sigma = 0.05;   // relative inertia
    double tmax_sigma    = 0.05;   // relative thruster limit
    double st_sigma      = 0.2;    // relative star-tracker noise
    double att_sigma     = 0.08;   // attitude error, per component [rad]
    double tip_sigma     = 1.5 * 3.14159265358979323846 / 180.0;  // tip-off [rad]
    // The baseline (uniform) law instead of the 3-sigma Gaussian.
    bool   flat = false;
    unsigned seed = 12345;
};

// One run's dispersed initial condition.
struct DispersionDraw {
    double mass   = 1.0;                // relative multiplier
    double inertia[3] = {1, 1, 1};      // relative multipliers
    double tmax[12] = {1};              // relative multipliers
    double st_sigma_mult = 1.0;         // relative tracker noise
    double att_err[3] = {0, 0, 0};      // rad
    double tip[3] = {0, 0, 0};          // rad
    double r0[3] = {0, 0, 0};           // inertial position [m]
    double v0[3] = {0, 0, 0};           // inertial velocity [m/s]
    double q0[4] = {0, 0, 0, 1};        // body-from-inertial, scalar last
    double w0[3] = {0, 0, 0};           // body rate [rad/s]
};

// Draw run `run` (0-based) of the ensemble.  `nominal_r0`/`nominal_v0` are the
// un-dispersed injection state and `nominal_q0`/`nominal_w0` the un-dispersed
// attitude; the draws are added to them.
void dispersion_draw(const DispersionParams& p, int run,
                     const double nominal_r0[3], const double nominal_v0[3],
                     const double nominal_q0[4], const double nominal_w0[3],
                     int n_thr, DispersionDraw& out);

} // namespace sad
