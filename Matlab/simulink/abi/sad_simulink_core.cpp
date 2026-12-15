// sad_simulink_core.cpp — implementation of the C ABI in contract/sad_simulink_api.h.
//
// This file is the *only* place where the C boundary touches C++.  It owns
// three responsibilities and nothing else:
//
//   1. translate `sad_sl_config` into `sad::ScenarioSpec` (a re-parameterisation)
//   2. run the kernel (`sad::SingleRun`) or, for Tier B, the bare plant
//   3. translate every C++ failure into a status code plus a message
//
// Rules honoured here (contract/BLOCKS.md §5, §8, §9):
//   * no exception ever leaves this translation unit
//   * no global mutable state; everything lives in `struct sad_sl_handle`
//   * a failed init leaves the handle destructible and re-initialisable
//   * physics faults (NaN state, budget exceeded) are results, not errors:
//     they latch phase = -1 and the block keeps running
//
// Numerics are untouched: this layer does no smoothing, clipping or scaling.

#include "sad_simulink_api.h"
#include "sad_single_run.h"
#include "sad_qraukf.h"
#include "sad_controller_lab_detumble.h"
#include "sad_controller_lab_pointing.h"
#include "external_environment/sad_external_environment.h"

#include <Eigen/Dense>

#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <iomanip>
#include <new>
#include <sstream>
#include <string>

namespace {

using sad::Mat3;
using sad::Vec3;
using sad::Vec4;

constexpr int kMaxThr = SAD_SL_MAX_THRUSTERS;

// ---------------------------------------------------------------------------
// Diagnostics
// ---------------------------------------------------------------------------
// Returns the status code it was given, so call sites read `return errf(...)`.
int errf(int code, char* err, std::size_t errlen, const char* fmt, ...) {
    if (err != nullptr && errlen > 0) {
        va_list ap;
        va_start(ap, fmt);
        std::vsnprintf(err, errlen, fmt, ap);
        va_end(ap);
        err[errlen - 1] = '\0';
    }
    return code;
}

int ok(char* err, std::size_t errlen) {
    if (err != nullptr && errlen > 0) err[0] = '\0';
    return SAD_SL_OK;
}

bool finite3(const double* v) {
    return std::isfinite(v[0]) && std::isfinite(v[1]) && std::isfinite(v[2]);
}

// ---------------------------------------------------------------------------
// Validation — the single implementation used by sad_sl_config_validate() and
// by sad_sl_init().  Pure: no allocation, no state, safe in mdlInitializeSizes.
// Every message names the field, because the user reads it in the diagnostic
// viewer (contract/BLOCKS.md §8).
// ---------------------------------------------------------------------------
// ---- per-group validators -------------------------------------------------
// Each returns SAD_SL_OK or a specific message.  check_config() calls only the
// groups the selected block kind consumes, which is what lets a user close a
// loop around one module without satisfying the other modules' requirements.

int check_plant(const sad_sl_config& c, char* err, std::size_t errlen) {
    if (!(c.R_orbit > 6.371e6))
        return errf(SAD_SL_ERR_CONFIG, err, errlen,
                    "R_orbit = %.17g m must be above the Earth's surface (> 6.371e6)",
                    c.R_orbit);
    if (!(c.mu > 0.0))
        return errf(SAD_SL_ERR_CONFIG, err, errlen, "mu = %.17g must be > 0", c.mu);
    if (!(c.mass > 0.0))
        return errf(SAD_SL_ERR_CONFIG, err, errlen, "mass = %.17g kg must be > 0", c.mass);

    for (int i = 0; i < 9; ++i) {
        if (!std::isfinite(c.inertia[i]))
            return errf(SAD_SL_ERR_CONFIG, err, errlen,
                        "inertia[%d] = %.17g is not finite", i, c.inertia[i]);
    }
    Mat3 I;
    for (int r = 0; r < 3; ++r)
        for (int k = 0; k < 3; ++k) I(r, k) = c.inertia[3 * r + k];
    const double scale = I.norm();
    if ((I - I.transpose()).norm() > 1e-9 * (scale > 0.0 ? scale : 1.0))
        return errf(SAD_SL_ERR_CONFIG, err, errlen,
                    "inertia is not symmetric: I = [%g %g %g; %g %g %g; %g %g %g]",
                    I(0, 0), I(0, 1), I(0, 2), I(1, 0), I(1, 1), I(1, 2),
                    I(2, 0), I(2, 1), I(2, 2));
    if (!(I.diagonal().minCoeff() > 0.0))
        return errf(SAD_SL_ERR_CONFIG, err, errlen,
                    "inertia diagonal must be > 0; got [%g %g %g]",
                    I(0, 0), I(1, 1), I(2, 2));
    {
        // Cholesky: a singular matrix must never reach Eigen::inverse().
        Eigen::LLT<Mat3> llt(I);
        if (llt.info() != Eigen::Success)
            return errf(SAD_SL_ERR_CONFIG, err, errlen,
                        "inertia is not positive definite");
    }

    for (int i = 0; i < 4; ++i) {
        if (!std::isfinite(c.q0[i]))
            return errf(SAD_SL_ERR_CONFIG, err, errlen,
                        "q0[%d] = %.17g is not finite", i, c.q0[i]);
    }
    const double qn = std::sqrt(c.q0[0] * c.q0[0] + c.q0[1] * c.q0[1] +
                                c.q0[2] * c.q0[2] + c.q0[3] * c.q0[3]);
    if (!(qn > 0.5))
        return errf(SAD_SL_ERR_CONFIG, err, errlen,
                    "q0 = [%g %g %g %g] is not a usable quaternion (norm %.3g); "
                    "it is normalised internally",
                    c.q0[0], c.q0[1], c.q0[2], c.q0[3], qn);
    if (!finite3(c.w0))
        return errf(SAD_SL_ERR_CONFIG, err, errlen, "w0 must be finite");
    /* The initial orbital state: all-zero means the nominal circular orbit. */
    if (!finite3(c.r0) || !finite3(c.v0))
        return errf(SAD_SL_ERR_CONFIG, err, errlen,
                    "r0 and v0 must be finite");
    {
        const bool r_zero = (c.r0[0] == 0.0 && c.r0[1] == 0.0 && c.r0[2] == 0.0);
        const bool v_zero = (c.v0[0] == 0.0 && c.v0[1] == 0.0 && c.v0[2] == 0.0);
        if (r_zero != v_zero)
            return errf(SAD_SL_ERR_CONFIG, err, errlen,
                        "r0 and v0 must both be zero (the nominal orbit) or "
                        "both be set (a dispersed injection state)");
    }
    if (c.gravity_gradient != 0 && c.gravity_gradient != 1)
        return errf(SAD_SL_ERR_CONFIG, err, errlen,
                    "gravity_gradient = %d must be 0 or 1", c.gravity_gradient);
    return ok(err, errlen);
}

int check_control(const sad_sl_config& c, char* err, std::size_t errlen) {
    const double gains[9] = {c.K_det,  c.P_det,  c.Ki_det,
                             c.K_slew, c.P_slew, c.Ki_slew,
                             c.K_track, c.P_track, c.Ki_track};
    static const char* const gname[9] = {"K_det", "P_det", "Ki_det",
                                         "K_slew", "P_slew", "Ki_slew",
                                         "K_track", "P_track", "Ki_track"};
    for (int i = 0; i < 9; ++i) {
        if (!(gains[i] >= 0.0))
            return errf(SAD_SL_ERR_CONFIG, err, errlen,
                        "%s = %.17g must be >= 0", gname[i], gains[i]);
    }
    for (int p = 0; p < 3; ++p) {
        if (gains[3 * p] == 0.0 && gains[3 * p + 1] == 0.0 && gains[3 * p + 2] == 0.0)
            return errf(SAD_SL_ERR_CONFIG, err, errlen,
                        "%s, %s and %s are all zero: the controller would be open loop",
                        gname[3 * p], gname[3 * p + 1], gname[3 * p + 2]);
    }
    if (c.implicit_pd) {
        if (c.implicit_track_only != 0 && c.implicit_track_only != 1)
            return errf(SAD_SL_ERR_CONFIG, err, errlen,
                        "implicit_track_only = %d must be 0 or 1", c.implicit_track_only);
        for (int i = 0; i < 3; ++i) {
            if (!(c.nominal_inertia[i] > 0.0))
                return errf(SAD_SL_ERR_CONFIG, err, errlen,
                            "nominal_inertia[%d] = %.17g must be > 0 when implicit_pd is on",
                            i, c.nominal_inertia[i]);
        }
    }
    if (!(c.tau_max > 0.0))
        return errf(SAD_SL_ERR_CONFIG, err, errlen, "tau_max = %.17g N m must be > 0", c.tau_max);
    return ok(err, errlen);
}

/* Lab 10 Task 1: the diagonal gain of the rate damper.  No saturation, so the
 * only failure mode is a negative or all-zero gain (an open loop). */
int check_lab_detumble(const sad_sl_config& c, char* err, std::size_t errlen) {
    bool any = false;
    for (int i = 0; i < 3; ++i) {
        if (!std::isfinite(c.lab_detumble_K[i]) || !(c.lab_detumble_K[i] >= 0.0))
            return errf(SAD_SL_ERR_CONFIG, err, errlen,
                        "lab_detumble_K[%d] = %.17g must be finite and >= 0 "
                        "(it is a diagonal torque gain)", i, c.lab_detumble_K[i]);
        any = any || (c.lab_detumble_K[i] > 0.0);
    }
    if (!any)
        return errf(SAD_SL_ERR_CONFIG, err, errlen,
                    "lab_detumble_K is all zero: the detumbling law would be open loop");
    return ok(err, errlen);
}

/* Lab 10 Task 2: the Lyapunov gains and the diagonal inertia the law uses. */
int check_lab_pointing(const sad_sl_config& c, char* err, std::size_t errlen) {
    if (!std::isfinite(c.lab_point_k1) || !(c.lab_point_k1 >= 0.0))
        return errf(SAD_SL_ERR_CONFIG, err, errlen,
                    "lab_point_k1 = %.17g must be finite and >= 0", c.lab_point_k1);
    if (!std::isfinite(c.lab_point_k2) || !(c.lab_point_k2 >= 0.0))
        return errf(SAD_SL_ERR_CONFIG, err, errlen,
                    "lab_point_k2 = %.17g must be finite and >= 0", c.lab_point_k2);
    if (c.lab_point_k1 == 0.0 && c.lab_point_k2 == 0.0)
        return errf(SAD_SL_ERR_CONFIG, err, errlen,
                    "lab_point_k1 and lab_point_k2 are both zero: the pointing law "
                    "would be open loop");
    for (int i = 0; i < 3; ++i) {
        if (!std::isfinite(c.lab_point_inertia[i]) || !(c.lab_point_inertia[i] > 0.0))
            return errf(SAD_SL_ERR_CONFIG, err, errlen,
                        "lab_point_inertia[%d] = %.17g must be finite and > 0",
                        i, c.lab_point_inertia[i]);
    }
    return ok(err, errlen);
}

int check_mission(const sad_sl_config& c, char* err, std::size_t errlen) {
    if (!(c.detumble_rate_tol > 0.0))
        return errf(SAD_SL_ERR_CONFIG, err, errlen,
                    "detumble_rate_tol = %.17g rad/s must be > 0", c.detumble_rate_tol);
    if (!(c.detumble_time_min >= 0.0))
        return errf(SAD_SL_ERR_CONFIG, err, errlen,
                    "detumble_time_min = %.17g s must be >= 0", c.detumble_time_min);
    if (!(c.slew_angle_tol > 0.0))
        return errf(SAD_SL_ERR_CONFIG, err, errlen,
                    "slew_angle_tol = %.17g rad must be > 0", c.slew_angle_tol);
    if (!(c.slew_rate_tol > 0.0))
        return errf(SAD_SL_ERR_CONFIG, err, errlen,
                    "slew_rate_tol = %.17g rad/s must be > 0", c.slew_rate_tol);
    double n2 = 0.0;
    for (int i = 0; i < 4; ++i) {
        if (!std::isfinite(c.q_slew[i]))
            return errf(SAD_SL_ERR_CONFIG, err, errlen,
                        "q_slew[%d] = %.17g is not finite", i, c.q_slew[i]);
        n2 += c.q_slew[i] * c.q_slew[i];
    }
    if (!(std::sqrt(n2) > 0.5))
        return errf(SAD_SL_ERR_CONFIG, err, errlen,
                    "q_slew = [%g %g %g %g] is not a usable quaternion",
                    c.q_slew[0], c.q_slew[1], c.q_slew[2], c.q_slew[3]);
    if (!(c.t_settle_budget > 0.0))
        return errf(SAD_SL_ERR_CONFIG, err, errlen,
                    "t_settle_budget = %.17g s must be > 0", c.t_settle_budget);
    if (!(c.t_track >= 0.0))
        return errf(SAD_SL_ERR_CONFIG, err, errlen,
                    "t_track = %.17g s must be >= 0 (0 means two orbital periods)", c.t_track);
    if (!(c.t_timeout_extra >= 0.0))
        return errf(SAD_SL_ERR_CONFIG, err, errlen,
                    "t_timeout_extra = %.17g s must be >= 0", c.t_timeout_extra);
    return ok(err, errlen);
}

int check_thrusters(const sad_sl_config& c, char* err, std::size_t errlen) {
    const int n = c.n_thr;
    if (n < 1 || n > kMaxThr)
        return errf(SAD_SL_ERR_CONFIG, err, errlen,
                    "n_thr = %d must be in 1..%d", n, kMaxThr);
    for (int i = 0; i < n; ++i) {
        const double* p = c.thr_pos + 3 * i;
        const double* d = c.thr_dir + 3 * i;
        if (!finite3(p))
            return errf(SAD_SL_ERR_CONFIG, err, errlen,
                        "thr_pos(%d,:) is not finite", i + 1);
        const double dn = std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
        if (!(dn > 0.5))
            return errf(SAD_SL_ERR_CONFIG, err, errlen,
                        "thr_dir(%d,:) = [%g %g %g] is not a usable direction (norm %.3g)",
                        i + 1, d[0], d[1], d[2], dn);
        if (!(c.thr_tmax[i] >= 0.0))
            return errf(SAD_SL_ERR_CONFIG, err, errlen,
                        "thr_tmax(%d) = %.17g N must be >= 0", i + 1, c.thr_tmax[i]);
    }
    if (!(c.isp > 0.0))
        return errf(SAD_SL_ERR_CONFIG, err, errlen, "isp = %.17g s must be > 0", c.isp);
    if (!(c.g0 > 0.0))
        return errf(SAD_SL_ERR_CONFIG, err, errlen, "g0 = %.17g m/s^2 must be > 0", c.g0);
    if (c.thruster_mode < 0 || c.thruster_mode > 3)
        return errf(SAD_SL_ERR_CONFIG, err, errlen,
                    "thruster_mode = %d must be 0 (pseudo-inverse), 1 (direct torque), "
                    "2 (pair allocator) or 3 (L1 block allocator)", c.thruster_mode);
    if (c.thruster_mode == 2 && n != kMaxThr)
        return errf(SAD_SL_ERR_CONFIG, err, errlen,
                    "thruster_mode 2 (pair allocator) requires n_thr = %d, got %d",
                    kMaxThr, n);
    if (c.cached_alloc != 0 && c.cached_alloc != 1)
        return errf(SAD_SL_ERR_CONFIG, err, errlen,
                    "cached_alloc = %d must be 0 or 1", c.cached_alloc);
    return ok(err, errlen);
}

int check_star(const sad_sl_config& c, char* err, std::size_t errlen) {
    if (!(c.st_sigma >= 0.0))
        return errf(SAD_SL_ERR_CONFIG, err, errlen, "st_sigma = %.17g rad must be >= 0", c.st_sigma);
    if (!(c.st_rate_cap >= 0.0))
        return errf(SAD_SL_ERR_CONFIG, err, errlen,
                    "st_rate_cap = %.17g rad/s must be >= 0", c.st_rate_cap);
    if (!(c.st_dropout >= 0.0 && c.st_dropout <= 1.0))
        return errf(SAD_SL_ERR_CONFIG, err, errlen,
                    "st_dropout = %.17g must be in [0, 1]", c.st_dropout);
    if (!(c.st_acq_rate >= 0.0))
        return errf(SAD_SL_ERR_CONFIG, err, errlen,
                    "st_acq_rate = %.17g Hz must be >= 0", c.st_acq_rate);
    if (!(c.st_acq_rate_sigma >= 0.0))
        return errf(SAD_SL_ERR_CONFIG, err, errlen,
                    "st_acq_rate_sigma = %.17g s must be >= 0", c.st_acq_rate_sigma);
    if (!(c.st_failure_rate >= 0.0))
        return errf(SAD_SL_ERR_CONFIG, err, errlen,
                    "st_failure_rate = %.17g 1/s must be >= 0", c.st_failure_rate);
    if (!(c.st_reacq_time >= 0.0))
        return errf(SAD_SL_ERR_CONFIG, err, errlen,
                    "st_reacq_time = %.17g s must be >= 0", c.st_reacq_time);
    if (!(c.st_reacq_time_sigma >= 0.0))
        return errf(SAD_SL_ERR_CONFIG, err, errlen,
                    "st_reacq_time_sigma = %.17g s must be >= 0", c.st_reacq_time_sigma);
    return ok(err, errlen);
}

int check_sun(const sad_sl_config& c, char* err, std::size_t errlen) {
    if (!(c.sun_distance > 0.0))
        return errf(SAD_SL_ERR_CONFIG, err, errlen,
                    "sun_distance = %.17g m must be > 0", c.sun_distance);
    if (!(c.sun_year > 0.0))
        return errf(SAD_SL_ERR_CONFIG, err, errlen, "sun_year = %.17g s must be > 0", c.sun_year);
    if (!finite3(c.sun_roll_ref))
        return errf(SAD_SL_ERR_CONFIG, err, errlen, "sun_roll_ref must be finite");
    return ok(err, errlen);
}

int check_config(const sad_sl_config& c, char* err, std::size_t errlen) {
    if (c.abi_version != SAD_SL_ABI_VERSION)
        return errf(SAD_SL_ERR_ABI, err, errlen,
                    "sad_sl_config.abi_version is %d, this library implements ABI %d. "
                    "Rebuild the block with sad_build.",
                    c.abi_version, SAD_SL_ABI_VERSION);

    if (c.block_kind < SAD_SL_BLOCK_PLANT_ACS ||
        c.block_kind > SAD_SL_BLOCK_CONTROLLER_POINTING)
        return errf(SAD_SL_ERR_CONFIG, err, errlen,
                    "block_kind = %d is not a block kind (1 = PLANT_ACS, 2 = PLANT, "
                    "3 = THRUSTER, 4 = STARTRACKER, 5 = CONTROLLER, "
                    "6 = SEQUENCER, 7 = SUN, 8 = ORBIT_HOLD, 9 = ESTIMATOR, "
                    "10 = QUAT_ERR, 11 = IMU, 12 = CONTROLLER_DETUMBLE, "
                    "13 = CONTROLLER_POINTING)",
                    c.block_kind);

    // A block validates only what it consumes: closing your own loop around the
    // controller must not fail on a star-tracker dropout you do not use.  The
    // ACS kind consumes everything, so it is the union of all the others.
    const bool acs            = (c.block_kind == SAD_SL_BLOCK_PLANT_ACS);
    const bool needs_plant    = acs || c.block_kind == SAD_SL_BLOCK_PLANT;
    const bool needs_control  = acs || c.block_kind == SAD_SL_BLOCK_CONTROLLER;
    const bool needs_mission  = acs || c.block_kind == SAD_SL_BLOCK_SEQUENCER;
    const bool needs_thruster = acs || c.block_kind == SAD_SL_BLOCK_THRUSTER;
    const bool needs_star     = acs || c.block_kind == SAD_SL_BLOCK_STARTRACKER;
    const bool needs_sun      = acs || c.block_kind == SAD_SL_BLOCK_SUN;
    const bool needs_ldet     = c.block_kind == SAD_SL_BLOCK_CONTROLLER_DETUMBLE;
    const bool needs_lpt      = c.block_kind == SAD_SL_BLOCK_CONTROLLER_POINTING;

    if (!(c.dt > 0.0 && c.dt <= 10.0))
        return errf(SAD_SL_ERR_CONFIG, err, errlen,
                    "dt = %.17g s is outside (0, 10]", c.dt);
    if (c.max_steps < 0)
        return errf(SAD_SL_ERR_CONFIG, err, errlen,
                    "max_steps = %d must be >= 0 (0 = unlimited)", c.max_steps);

    int rc;
    if (needs_plant    && (rc = check_plant(c, err, errlen))       != SAD_SL_OK) return rc;
    if (needs_control  && (rc = check_control(c, err, errlen))     != SAD_SL_OK) return rc;
    if (needs_mission  && (rc = check_mission(c, err, errlen))     != SAD_SL_OK) return rc;
    if (needs_thruster && (rc = check_thrusters(c, err, errlen))   != SAD_SL_OK) return rc;
    if (needs_star     && (rc = check_star(c, err, errlen))        != SAD_SL_OK) return rc;
    if (needs_sun      && (rc = check_sun(c, err, errlen))         != SAD_SL_OK) return rc;
    if (needs_ldet     && (rc = check_lab_detumble(c, err, errlen)) != SAD_SL_OK) return rc;
    if (needs_lpt      && (rc = check_lab_pointing(c, err, errlen)) != SAD_SL_OK) return rc;

    // The gyro model is selected by the ACS kernel and by the IMU block.
    if ((acs || c.block_kind == SAD_SL_BLOCK_IMU) &&
        c.imu_model != 0 && c.imu_model != 1)
        return errf(SAD_SL_ERR_CONFIG, err, errlen,
                    "imu_model = %d must be 0 (Basilisk) or 1 (Safran)", c.imu_model);

    if (acs) {
        if (c.star_tracker_model < 0 || c.star_tracker_model > 2)
            return errf(SAD_SL_ERR_CONFIG, err, errlen,
                        "star_tracker_model = %d must be 0 (Basilisk), 1 (Terma) "
                        "or 2 (catalogue)", c.star_tracker_model);
        if (c.point_mode != 0 && c.point_mode != 1)
            return errf(SAD_SL_ERR_CONFIG, err, errlen,
                        "point_mode = %d must be 0 (sun) or 1 (Earth)", c.point_mode);
        const int bools[] = { c.qraukf, c.ctrl_use_est, c.ctrl_predict, c.lqg_ordering,
                              c.ctrl_use_est_rate, c.ctrl_delay, c.feedforward_mag,
                              c.disturbance_drag, c.disturbance_magnetic,
                              c.disturbance_third_body, c.disturbance_solar_radiation,
                              c.external_environment, c.earth_pointing_zenith };
        static const char* const bnames[] = { "qraukf", "ctrl_use_est", "ctrl_predict",
            "lqg_ordering", "ctrl_use_est_rate", "ctrl_delay", "feedforward_mag",
            "disturbance_drag", "disturbance_magnetic", "disturbance_third_body",
            "disturbance_solar_radiation", "external_environment", "earth_pointing_zenith" };
        for (int i = 0; i < 13; ++i) {
            if (bools[i] != 0 && bools[i] != 1)
                return errf(SAD_SL_ERR_CONFIG, err, errlen,
                            "%s = %d must be 0 or 1", bnames[i], bools[i]);
        }
        if (!std::isfinite(c.earth_target_lon_deg) || !std::isfinite(c.earth_target_lat_deg))
            return errf(SAD_SL_ERR_CONFIG, err, errlen,
                        "earth_target_lon_deg / lat_deg must be finite");
        if (c.qraukf_rate_source < 0 || c.qraukf_rate_source > 2)
            return errf(SAD_SL_ERR_CONFIG, err, errlen,
                        "qraukf_rate_source = %d must be 0, 1 or 2", c.qraukf_rate_source);
        if (c.external_environment) {
                return errf(SAD_SL_ERR_CONFIG, err, errlen,
                            "external_environment_epoch_year = %d must be >= 1900",
                            c.external_environment_epoch_year);
            if (c.external_environment_epoch_doy < 1 || c.external_environment_epoch_doy > 366)
                return errf(SAD_SL_ERR_CONFIG, err, errlen,
                            "external_environment_epoch_doy = %d must be in [1, 366]",
                            c.external_environment_epoch_doy);
            if (!(c.external_environment_epoch_sec >= 0.0 && c.external_environment_epoch_sec <= 86400.0))
                return errf(SAD_SL_ERR_CONFIG, err, errlen,
                            "external_environment_epoch_sec = %.17g must be in [0, 86400]",
                            c.external_environment_epoch_sec);
        }

    }

    return ok(err, errlen);
}

// ---------------------------------------------------------------------------
// Mapping.  Everything is set explicitly: nothing is inherited from a previous
// configuration, so re-init cannot leak a stale field.
// ---------------------------------------------------------------------------
// One mapping per module, used by BOTH the ACS kernel spec and the Tier B
// handle.  A single function per module is what makes "the block and the
// kernel run the same code with the same numbers" true by construction.
sad::ThrusterParams thrusters_from(const sad_sl_config& c) {
    sad::ThrusterParams t;
    t.n = c.n_thr;
    t.pos.assign(static_cast<std::size_t>(c.n_thr), Vec3::Zero());
    t.dir.assign(static_cast<std::size_t>(c.n_thr), Vec3::Zero());
    t.tmax.assign(static_cast<std::size_t>(c.n_thr), 0.0);
    for (int i = 0; i < c.n_thr; ++i) {
        t.pos[static_cast<std::size_t>(i)] =
            Vec3(c.thr_pos[3 * i], c.thr_pos[3 * i + 1], c.thr_pos[3 * i + 2]);
        t.dir[static_cast<std::size_t>(i)] =
            Vec3(c.thr_dir[3 * i], c.thr_dir[3 * i + 1], c.thr_dir[3 * i + 2]);
        t.tmax[static_cast<std::size_t>(i)] = c.thr_tmax[i];
    }
    t.isp = c.isp;
    t.g0  = c.g0;
    return t;
}

sad::AttUkfParams att_ukf_from(const sad_sl_config& c) {
    sad::AttUkfParams p;
    p.enabled              = (c.att_ukf != 0);
    p.alpha                = c.ukf_alpha;
    p.beta                 = c.ukf_beta;
    p.kappa                = c.ukf_kappa;
    p.gamma                = c.ukf_gamma;
    p.q_obs                = c.ukf_q_obs;
    p.q_gyro               = c.ukf_q_gyro;
    p.q_bias               = c.ukf_q_bias;
    p.p0_att               = c.ukf_p0_att;
    p.p0_bias              = c.ukf_p0_bias;
    p.gate_sigma           = c.ukf_gate_sigma;
    p.gate_bias_sigma      = c.ukf_gate_bias_sigma;
    // The production rate source (EST-001): the IMU measures the rate, the
    // second state slot is the gyro bias.  The estimator *block* therefore
    // needs no torque model; `tau` is wired anyway so the other two sources
    // of EST-001 section 7 can be exercised without changing the model.
    p.rate_source          = sad::AttUkfParams::RateSource::Imu;
    p.inertia              = Vec3(c.inertia[0], c.inertia[4], c.inertia[8]);
    return p;
}

sad::QraUkfParams qraukf_from(const sad_sl_config& c) {
    sad::QraUkfParams p;
    p.enabled              = (c.qraukf != 0);
    p.alpha                = c.qraukf_alpha;
    p.beta                 = c.qraukf_beta;
    p.kappa                = c.qraukf_kappa;
    p.gamma                = c.qraukf_gamma;
    p.q_obs                = c.qraukf_q_obs;
    p.q_gyro               = c.qraukf_q_gyro;
    p.q_bias               = c.qraukf_q_bias;
    p.p0_att               = c.qraukf_p0_att;
    p.p0_bias              = c.qraukf_p0_bias;
    p.gate_sigma           = c.qraukf_gate_sigma;
    p.gate_bias_sigma      = c.qraukf_gate_bias_sigma;
    if (c.qraukf_rho > 0.0)         p.rho = c.qraukf_rho;
    if (c.qraukf_huber_delta > 0.0) p.huber_delta = c.qraukf_huber_delta;
    p.rate_source          = static_cast<sad::QraUkfParams::RateSource>(c.qraukf_rate_source);
    p.inertia              = Vec3(c.inertia[0], c.inertia[4], c.inertia[8]);
    p.adapt                = (c.qraukf_adapt != 0);
    return p;
}

// The gyro the IMU block consumes.  The noise shape is the module default --
// the same numbers the kernel's preset uses -- and the seed is the block's
// seed, so a model reproduces the kernel's gyro sample for sample.
sad::IMUParams imu_from(const sad_sl_config& c) {
    sad::IMUParams p;
    p.seed = c.seed;
    return p;
}

// The same, for the flight gyro (imu_model = 1).
sad::SafranIMUParams safran_from(const sad_sl_config& c) {
    sad::SafranIMUParams p;
    p.seed = c.seed;
    return p;
}

sad::CatalogueStarTrackerParams catalogue_from(const sad_sl_config& c) {
    sad::CatalogueStarTrackerParams p;
    p.sigma_static     = c.st_sigma;
    p.w_max            = (c.st_rate_cap > 0.0) ? c.st_rate_cap : p.w_max;
    p.dropout_prob     = c.st_dropout;
    p.acq_rate         = c.st_acq_rate;
    p.acq_rate_sigma   = c.st_acq_rate_sigma;
    p.failure_rate     = c.st_failure_rate;
    p.reacq_time       = c.st_reacq_time;
    p.reacq_time_sigma = c.st_reacq_time_sigma;
    p.seed             = c.seed;
    return p;
}

sad::FilterBankParams bank_from(const sad_sl_config& c) {
    sad::FilterBankParams b;
    b.n_total = (c.est_bank_n < 1) ? 1 : (c.est_bank_n > 4 ? 4 : c.est_bank_n);
    b.w_lo = c.bank_w_lo;
    b.w_hi = c.bank_w_hi;
    b.coast_enter = c.bank_coast_enter;
    b.coast_exit = c.bank_coast_exit;
    b.handover_copy = (c.bank_handover != 0);
    const double* m[3] = {&c.bank1_alpha, &c.bank2_alpha, &c.bank3_alpha};
    for (int k = 0; k < 3; ++k) {
        sad::QraUkfParams p;
        p.enabled = true;
        p.alpha   = m[k][0];
        p.gamma   = m[k][1];
        p.q_obs   = m[k][2];
        p.q_gyro  = m[k][3];
        p.q_bias  = m[k][4];
        p.rho     = m[k][5];
        p.huber_delta = m[k][6];
        p.beta = 2.0;  p.kappa = 0.0;
        p.gate_sigma = 5.0;  p.gate_bias_sigma = 3.0;
        p.adapt = true;
        p.rate_source = sad::QraUkfParams::RateSource::Imu;
        b.extra[k].kind = sad::BankKind::QraUkf;
        b.extra[k].qra = p;
    }
    return b;
}

sad::StarTrackerParams star_from(const sad_sl_config& c) {
    sad::StarTrackerParams p;
    p.sigma        = c.st_sigma;
    p.rate_cap     = c.st_rate_cap;
    p.dropout_prob = c.st_dropout;
    p.seed         = c.seed;
    return p;
}

sad::QuatPDParams pd_from(const sad_sl_config& c) {
    sad::QuatPDParams p;
    p.detumble_K  = c.K_det;
    p.detumble_P  = c.P_det;
    p.detumble_Ki = c.Ki_det;
    p.slew_K      = c.K_slew;
    p.slew_P      = c.P_slew;
    p.slew_Ki     = c.Ki_slew;
    p.track_K     = c.K_track;
    p.track_P     = c.P_track;
    p.track_Ki    = c.Ki_track;
    p.inertia     = Vec3(c.nominal_inertia[0], c.nominal_inertia[1],
                         c.nominal_inertia[2]);
    p.implicit_dt         = (c.implicit_pd != 0);
    p.implicit_track_only = (c.implicit_track_only != 0);
    return p;
}

sad::MissionParams mission_from(const sad_sl_config& c) {
    sad::MissionParams m;
    m.detumble_rate_tol = c.detumble_rate_tol;
    m.detumble_time_min = c.detumble_time_min;
    m.slew_angle_tol    = c.slew_angle_tol;
    m.slew_rate_tol     = c.slew_rate_tol;
    return m;
}

sad::SunParams sun_from(const sad_sl_config& c) {
    sad::SunParams s;
    s.distance = c.sun_distance;
    s.year     = c.sun_year;
    s.phase0   = c.sun_phase0;
    s.roll_ref = Vec3(c.sun_roll_ref[0], c.sun_roll_ref[1], c.sun_roll_ref[2]);
    return s;
}

sad::ScenarioSpec spec_from_config(const sad_sl_config& c) {
    sad::ScenarioSpec s;      // defaults only for fields the ABI does not expose

    s.R_orbit = c.R_orbit;
    s.mu      = c.mu;

    s.mass = c.mass;
    for (int r = 0; r < 3; ++r)
        for (int k = 0; k < 3; ++k) s.inertia(r, k) = c.inertia[3 * r + k];
    s.q0 = Vec4(c.q0[0], c.q0[1], c.q0[2], c.q0[3]);
    s.w0 = Vec3(c.w0[0], c.w0[1], c.w0[2]);
    // The initial orbital state: zero means the nominal circular orbit, a
    // Monte-Carlo run sets the dispersed injection state.
    s.r0 = Vec3(c.r0[0], c.r0[1], c.r0[2]);
    s.v0 = Vec3(c.v0[0], c.v0[1], c.v0[2]);
    s.gravity_gradient = (c.gravity_gradient != 0);

    s.pd      = pd_from(c);
    s.tau_max = c.tau_max;

    s.mission = mission_from(c);
    s.q_slew  = Vec4(c.q_slew[0], c.q_slew[1], c.q_slew[2], c.q_slew[3]);

    s.thrusters     = thrusters_from(c);
    s.thruster_mode = c.thruster_mode;
    s.cached_alloc  = (c.cached_alloc != 0);

    // in-flight orbit radius hold (REQ-001 option b)
    s.orbit_hold.enabled    = (c.orbit_hold != 0);
    s.orbit_hold.r_ref      = c.R_orbit;
    s.orbit_hold.deadband   = c.orbit_hold_deadband_m;
    s.orbit_hold.a_deadband = c.orbit_hold_a_deadband_m;
    s.orbit_hold.k_a        = c.orbit_hold_k_a;
    s.orbit_hold.k_x        = c.orbit_hold_k_x;
    s.orbit_hold.k_xd       = c.orbit_hold_k_xd;
    s.orbit_hold.max_accel  = c.orbit_hold_max_accel;

    // star-tracker + IMU attitude estimator (EST-001)
    s.att_ukf        = att_ukf_from(c);
    s.est_track_only = (c.est_track_only != 0);

    s.star = star_from(c);
    s.imu  = imu_from(c);      // the kernel's estimator uses the same gyro
    s.bank = bank_from(c);
    s.star_tracker_model = c.star_tracker_model;
    s.imu_model          = c.imu_model;
    s.st_acq_rate          = c.st_acq_rate;
    s.st_acq_rate_sigma    = c.st_acq_rate_sigma;
    s.st_failure_rate      = c.st_failure_rate;
    s.st_reacq_time        = c.st_reacq_time;
    s.st_reacq_time_sigma  = c.st_reacq_time_sigma;

    // pointing target
    s.point_mode            = c.point_mode;
    s.earth_pointing_zenith = (c.earth_pointing_zenith != 0);
    s.earth_target_lon_deg  = c.earth_target_lon_deg;
    s.earth_target_lat_deg  = c.earth_target_lat_deg;

    // QRAUKF: selected when enabled; tuning comes from the mask (or preset).
    s.qraukf.enabled = (c.qraukf != 0);
    s.qraukf.alpha   = c.qraukf_alpha;
    s.qraukf.beta    = c.qraukf_beta;
    s.qraukf.kappa   = c.qraukf_kappa;
    s.qraukf.gamma   = c.qraukf_gamma;
    s.qraukf.q_obs   = c.qraukf_q_obs;
    s.qraukf.q_gyro  = c.qraukf_q_gyro;
    s.qraukf.q_bias  = c.qraukf_q_bias;
    s.qraukf.p0_att  = c.qraukf_p0_att;
    s.qraukf.p0_bias = c.qraukf_p0_bias;
    s.qraukf.gate_sigma      = c.qraukf_gate_sigma;
    s.qraukf.gate_bias_sigma = c.qraukf_gate_bias_sigma;
    s.qraukf.rate_source = (c.qraukf_rate_source == 1)
        ? sad::QraUkfParams::RateSource::Actuator
        : (c.qraukf_rate_source == 2)
            ? sad::QraUkfParams::RateSource::ImuAndActuator
            : sad::QraUkfParams::RateSource::Imu;
    s.qraukf.adapt = (c.qraukf_adapt != 0);

    // controller options
    s.ctrl_use_est      = (c.ctrl_use_est != 0);
    s.ctrl_predict      = (c.ctrl_predict != 0);
    s.lqg_ordering      = (c.lqg_ordering != 0);
    s.ctrl_use_est_rate = (c.ctrl_use_est_rate != 0);
    s.ctrl_delay        = (c.ctrl_delay != 0);
    s.feedforward_mag   = (c.feedforward_mag != 0);

    // disturbance sources (gravity_gradient is already mapped above)
    s.disturbance.drag.enabled            = (c.disturbance_drag != 0);
    s.disturbance.magnetic.enabled        = (c.disturbance_magnetic != 0);
    s.disturbance.third_body.enabled      = (c.disturbance_third_body != 0);
    s.disturbance.solar_radiation.enabled = (c.disturbance_solar_radiation != 0);
    s.disturbance.gravity_gradient.enabled =
        s.disturbance.gravity_gradient.enabled && s.gravity_gradient;

    s.seed = c.seed;

    s.sun = sun_from(c);

    // One sample time: the block treats cfg.dt as *the* control interval.
    // The settle phase is integrated (and sensed) settle_substeps times
    // faster, with the controller updated every settle_ctrl_decim sub-steps.
    s.dt_settle = c.dt;
    s.dt_track  = c.dt;
    s.settle_substeps   = c.settle_substeps;
    s.settle_ctrl_decim = c.settle_ctrl_decim;
    s.t_settle_budget = c.t_settle_budget;
    s.t_track         = c.t_track;
    s.t_timeout_extra = c.t_timeout_extra;
    s.max_steps       = c.max_steps;
    s.stop_at_track_start = false;
    return s;
}

// Plant-only configuration (Tier B).  Uses the same source values, but the
// handle keeps a bare DynamicsState instead of a SingleRun.
sad::DynamicsParams plant_from_config(const sad_sl_config& c) {
    sad::DynamicsParams p;
    p.mass = c.mass;
    p.mu = c.mu;
    p.gravity_gradient = (c.gravity_gradient != 0);
    for (int r = 0; r < 3; ++r)
        for (int k = 0; k < 3; ++k) p.inertia(r, k) = c.inertia[3 * r + k];
    p.inv_inertia = p.inertia.inverse();
    // The initial orbital state: zero means the nominal circular orbit (the
    // default); a Monte-Carlo run sets the dispersed injection state.
    p.r0 = (c.r0[0] == 0.0 && c.r0[1] == 0.0 && c.r0[2] == 0.0)
             ? Vec3(c.R_orbit, 0.0, 0.0)
             : Vec3(c.r0[0], c.r0[1], c.r0[2]);
    p.v0 = (c.v0[0] == 0.0 && c.v0[1] == 0.0 && c.v0[2] == 0.0)
             ? Vec3(0.0, std::sqrt(c.mu / c.R_orbit), 0.0)
             : Vec3(c.v0[0], c.v0[1], c.v0[2]);
    p.q0 = Vec4(c.q0[0], c.q0[1], c.q0[2], c.q0[3]);
    p.w0 = Vec3(c.w0[0], c.w0[1], c.w0[2]);
    return p;
}

int kind_input_width(int kind) {
    switch (kind) {
        case SAD_SL_BLOCK_PLANT_ACS:   return SAD_SL_U_ACS_COUNT;
        case SAD_SL_BLOCK_PLANT:       return SAD_SL_PLANT_U_COUNT;
        case SAD_SL_BLOCK_THRUSTER:    return SAD_SL_THR_U_COUNT;
        case SAD_SL_BLOCK_STARTRACKER: return SAD_SL_ST_U_COUNT;
        case SAD_SL_BLOCK_CONTROLLER:  return SAD_SL_PD_U_COUNT;
        case SAD_SL_BLOCK_SEQUENCER:   return SAD_SL_SEQ_U_COUNT;
        case SAD_SL_BLOCK_SUN:         return SAD_SL_SUN_U_COUNT;
        case SAD_SL_BLOCK_ORBIT_HOLD:  return SAD_SL_OH_U_COUNT;
        case SAD_SL_BLOCK_ESTIMATOR:   return SAD_SL_EST_U_COUNT;
        case SAD_SL_BLOCK_QUAT_ERR:    return SAD_SL_QE_U_COUNT;
        case SAD_SL_BLOCK_CONTROLLER_DETUMBLE: return SAD_SL_LDET_U_COUNT;
        case SAD_SL_BLOCK_CONTROLLER_POINTING: return SAD_SL_LPT_U_COUNT;
        case SAD_SL_BLOCK_IMU:         return SAD_SL_IMU_U_COUNT;
        default:                       return 0;
    }
}

int kind_output_width(int kind) {
    switch (kind) {
        case SAD_SL_BLOCK_PLANT_ACS:   return SAD_SL_Y_ACS_COUNT;
        case SAD_SL_BLOCK_PLANT:       return SAD_SL_PLANT_Y_COUNT;
        case SAD_SL_BLOCK_THRUSTER:    return SAD_SL_THR_Y_COUNT;
        case SAD_SL_BLOCK_STARTRACKER: return SAD_SL_ST_Y_COUNT;
        case SAD_SL_BLOCK_CONTROLLER:  return SAD_SL_PD_Y_COUNT;
        case SAD_SL_BLOCK_SEQUENCER:   return SAD_SL_SEQ_Y_COUNT;
        case SAD_SL_BLOCK_SUN:         return SAD_SL_SUN_Y_COUNT;
        case SAD_SL_BLOCK_ORBIT_HOLD:  return SAD_SL_OH_Y_COUNT;
        case SAD_SL_BLOCK_ESTIMATOR:   return SAD_SL_EST_Y_COUNT;
        case SAD_SL_BLOCK_QUAT_ERR:    return SAD_SL_QE_Y_COUNT;
        case SAD_SL_BLOCK_CONTROLLER_DETUMBLE: return SAD_SL_LDET_Y_COUNT;
        case SAD_SL_BLOCK_CONTROLLER_POINTING: return SAD_SL_LPT_Y_COUNT;
        case SAD_SL_BLOCK_IMU:         return SAD_SL_IMU_Y_COUNT;
        default:                       return 0;
    }
}

} // namespace

// ---------------------------------------------------------------------------
// Binary snapshot of one feedthrough component (sad_sl_set_codec(h, 1)).
// Field for field the same state that save_kind()/restore_kind() serialise, but
// as a plain copy: the star tracker's 624-word RNG state is copied, not printed
// as 6 760 decimal characters.  Numerically identical to the text codec.
// ---------------------------------------------------------------------------
struct BinSnapshot {
    int kind = 0;
    double t = 0.0;
    double dt = 0.0;

    // THRUSTER
    double fuel = 0.0;
    std::array<double, kMaxThr> last{};
    std::array<double, kMaxThr> on_time{};

    // STARTRACKER
    int  st_valid = 0;
    double st_q_meas[4] = {0, 0, 0, 1};
    std::mt19937 rng;

    // CONTROLLER
    int    pd_mode = 0;
    double integral[3] = {0, 0, 0};
    double torque[3] = {0, 0, 0};

    // SEQUENCER
    int    phase = 0;
    double phase_time = 0.0;
    double q_target[4] = {0, 0, 0, 1};
    double q_slew[4] = {0, 0, 0, 1};
    double q_desired[4] = {0, 0, 0, 1};
    int    ctrl_mode = 0;
    int    phase_out = 0;

    // SUN
    double sun_n[3] = {0, 0, 0};
    double q_sun[4] = {0, 0, 0, 1};

    // ORBIT_HOLD
    double oh_f_b[3] = {0, 0, 0};
    double oh_rad_err = 0.0;
    double oh_a_err = 0.0;

    // QUAT_ERR
    double qe_out[3] = {0, 0, 0};

    double lab_out[SAD_SL_LPT_Y_COUNT] = {};

    // ESTIMATOR: the filter state, the gyro's bias and its RNG stream.  The
    // published outputs are derived from these, so they are not duplicated.
    int    est_initialized = 0;
    double est_q[4] = {0, 0, 0, 1};
    double est_bias[3] = {0, 0, 0};
    double est_st_bias[3] = {0, 0, 0};
    double est_st_bias2[3] = {0, 0, 0};
    double est_P[sad::kQraUkfN * sad::kQraUkfN] = {};
    int    est_have_prev = 0;
    double est_omega_prev[3] = {0, 0, 0};
    double est_omega_nom[3] = {0, 0, 0};
    long long est_used = 0;
    long long est_rejected = 0;
    int    est_streak = 0;
    int    est_coast_steps = 0;
    double est_q_factor = 1.0;
    double est_r_diag[3] = {0, 0, 0};
    double est_omega_hat[3] = {0, 0, 0};

    // IMU
    int    imu_model = 0;
    double imu_bias[3] = {0, 0, 0};
    double imu_omega[3] = {0, 0, 0};
    std::mt19937 imu_rng;
};

// ---------------------------------------------------------------------------
// The opaque handle.  Defined here so that nothing outside this file depends
// on its layout; the header only forward-declares it.
// ---------------------------------------------------------------------------
struct sad_sl_handle {
    int kind = 0;
    double dt = 0.1;
    bool configured = false;

    // PLANT_ACS: the kernel.
    sad::SingleRun run;

    // PLANT: the bare plant.
    sad::DynamicsParams plant_params;
    sad::DynamicsState  plant_state;
    sad::DynamicsInput  plant_in;
    sad::DynamicsOutput plant_out;
    double plant_t = 0.0;

    // THRUSTER.
    int                    thr_mode = 0;
    sad::ThrusterParams    thr_params;
    sad::ThrusterState     thr_state;
    sad::ThrusterAllocator thr_alloc;
    sad::ThrusterInput     thr_in;
    sad::ThrusterOutput    thr_out;
    std::array<double, kMaxThr> thr_last{};
    double thr_t = 0.0;

    // STARTRACKER.
    int st_model = 0;                          // star_tracker_model
    sad::StarTrackerParams st_params;
    sad::StarTrackerState  st_state;
    sad::StarTrackerInput  st_in;
    sad::StarTrackerOutput st_out;
    sad::CatalogueStarTrackerParams cat_st_params;
    sad::CatalogueStarTrackerState  cat_st_state;
    sad::CatalogueStarTrackerInput  cat_st_in;
    sad::CatalogueStarTrackerOutput cat_st_out;
    double st_t = 0.0;

    // CONTROLLER.
    double pd_tau_max = 0.0;
    sad::QuatPDParams pd_params;
    sad::QuatPDState  pd_state;
    sad::QuatPDInput  pd_in;
    sad::QuatPDOutput pd_out;
    double pd_t = 0.0;

    // SEQUENCER.  q_slew is kept here because mission_init() overwrites the
    // state's copy with the built-in 90 deg target.
    sad::MissionParams seq_params;
    sad::MissionState  seq_state;
    sad::MissionInput  seq_in;
    sad::MissionOutput seq_out;
    Vec4 seq_q_slew = Vec4(0, 0, 0, 1);
    double seq_t = 0.0;

    // ORBIT_HOLD.
    sad::OrbitHoldParams oh_params;
    sad::OrbitHoldOutput  oh_out;
    Vec3   oh_force_b = Vec3::Zero();   // the commanded body force [N]
    double oh_t = 0.0;
    double mass = 8.0;
    double mu = 3.986004418e14;

    // ESTIMATOR: the flight filter.  The gyro is the IMU block, not this one.
    sad::AttUkfParams est_params;
    sad::AttUkfState  est_state;
    sad::AttUkfInput  est_in;
    sad::AttUkfOutput est_out;
    bool              est_use_qraukf = false;  // true => qraukf_* is active instead
    sad::QraUkfParams qraukf_params;
    sad::QraUkfState  qraukf_state;
    sad::QraUkfInput  qraukf_in;
    sad::QraUkfOutput qraukf_out;
    double est_t = 0.0;
    // attitude filter bank (est_bank_n > 1): extras + the published estimate
    sad::FilterBankParams bank_params;
    sad::FilterBankState  bank;
    Vec4 pub_q = Vec4(0, 0, 0, 1);
    Vec3 pub_bias = Vec3::Zero();
    Vec3 pub_omega = Vec3::Zero();
    bool pub_init = false;
    int  pub_member = 0;

    // IMU: the gyro model, selectable (0 = project IMU, 1 = Safran STIM277H).
    int imu_model = 0;
    sad::IMUParams       imu_params;
    sad::IMUState        imu_state;
    sad::IMUInput        imu_in;
    sad::IMUOutput       imu_out;
    sad::SafranIMUParams safran_params;
    sad::SafranIMUState  safran_state;
    sad::SafranIMUInput  safran_in;
    sad::SafranIMUOutput safran_out;
    double imu_t = 0.0;

    // SUN.
    sad::SunParams sun_params;
    sad::SunState  sun_state;
    sad::SunInput  sun_in;
    sad::SunOutput sun_out;
    double sun_t = 0.0;

    // QUAT_ERR: a memoryless attitude difference.  Only the clock and the
    // published angles are kept, so the state codec round-trips the block like
    // every other kind (eval/commit roll the step back through it).
    double qe_out[3] = {0.0, 0.0, 0.0};
    double qe_t = 0.0;

    sad::LabDetumbleState lab_detumble;
    sad::LabPointingState lab_pointing;
    double lab_out[SAD_SL_LPT_Y_COUNT] = {};
    double lab_t = 0.0;

    // Last output, so that mdlOutputs is idempotent and needs no step.
    double y[SAD_SL_MAX_OUTPUTS] = {};

    // Feedthrough evaluation: sad_sl_eval() steps a scratch copy and restores
    // this state; sad_sl_commit() adopts the scratch state.  Two codecs:
    // 0 = the text blob shared with SimState (default), 1 = the binary snapshot
    // above.  Both are exact; 1 exists because the star tracker's RNG blob is
    // 6 760 characters and formatting it dominates the loop's step time.
    int codec = 0;
    std::string pending;
    BinSnapshot snap_before;
    BinSnapshot snap_pending;
    bool has_pending = false;

    void publish() {
        double* out = y;
        switch (kind) {
            case SAD_SL_BLOCK_PLANT:
                for (int i = 0; i < 3; ++i) out[SAD_SL_PLANT_Y_R + i] = plant_state.r[i];
                for (int i = 0; i < 3; ++i) out[SAD_SL_PLANT_Y_V + i] = plant_state.v[i];
                for (int i = 0; i < 4; ++i) out[SAD_SL_PLANT_Y_Q + i] = plant_state.q[i];
                for (int i = 0; i < 3; ++i) out[SAD_SL_PLANT_Y_W + i] = plant_state.w[i];
                return;

            case SAD_SL_BLOCK_THRUSTER:
                for (int i = 0; i < 3; ++i) out[SAD_SL_THR_Y_F_B + i] = thr_out.force_b[i];
                for (int i = 0; i < 3; ++i) out[SAD_SL_THR_Y_T_B + i] = thr_out.torque_b[i];
                for (int i = 0; i < kMaxThr; ++i) out[SAD_SL_THR_Y_THR + i] = thr_last[i];
                out[SAD_SL_THR_Y_FUEL] = thr_state.fuel_used;
                return;

            case SAD_SL_BLOCK_STARTRACKER:
                for (int i = 0; i < 4; ++i) out[SAD_SL_ST_Y_Q_MEAS + i] = st_out.q_meas[i];
                out[SAD_SL_ST_Y_VALID] = st_out.valid ? 1.0 : 0.0;
                return;

            case SAD_SL_BLOCK_CONTROLLER:
                for (int i = 0; i < 3; ++i) out[SAD_SL_PD_Y_TAU + i] = pd_out.torque_b[i];
                return;

            case SAD_SL_BLOCK_SEQUENCER:
                for (int i = 0; i < 4; ++i) out[SAD_SL_SEQ_Y_Q_DES + i] = seq_out.q_desired[i];
                out[SAD_SL_SEQ_Y_MODE]  = static_cast<double>(static_cast<int>(seq_out.ctrl_mode));
                out[SAD_SL_SEQ_Y_PHASE] = static_cast<double>(static_cast<int>(seq_out.phase));
                return;

            case SAD_SL_BLOCK_SUN:
                for (int i = 0; i < 3; ++i) out[SAD_SL_SUN_Y_N + i] = sun_out.sun_n[i];
                for (int i = 0; i < 4; ++i) out[SAD_SL_SUN_Y_Q + i] = sun_out.q_sun_pointing[i];
                return;

            case SAD_SL_BLOCK_ORBIT_HOLD: {
                for (int i = 0; i < 3; ++i) out[SAD_SL_OH_Y_F_B + i] = oh_force_b[i];
                out[SAD_SL_OH_Y_RAD_ERR] = oh_out.radial_err;
                out[SAD_SL_OH_Y_A_ERR] = oh_out.a_err;
                return;
            }

            case SAD_SL_BLOCK_ESTIMATOR:
                // the published member of the bank (with one filter: the
                // primary, exactly as before)
                for (int i = 0; i < 4; ++i) out[SAD_SL_EST_Y_Q_HAT + i] = pub_q[i];
                out[SAD_SL_EST_Y_VALID] = pub_init ? 1.0 : 0.0;
                for (int i = 0; i < 3; ++i) out[SAD_SL_EST_Y_BIAS + i] = pub_bias[i];
                for (int i = 0; i < 3; ++i) out[SAD_SL_EST_Y_OMEGA_HAT + i] = pub_omega[i];
                out[SAD_SL_EST_Y_MEMBER] = static_cast<double>(pub_member);
                return;

            case SAD_SL_BLOCK_IMU: {
                const double* omega = (imu_model == 1) ? safran_out.omega_meas.data()
                                                       : imu_out.omega_meas.data();
                // The bias the filter has to estimate: the turn-on part plus
                // the random walk (the STIM277H model keeps them apart).
                const Vec3 bias = (imu_model == 1) ? safran_imu_true_bias(safran_state)
                                                   : imu_state.bias;
                for (int i = 0; i < 3; ++i) out[SAD_SL_IMU_Y_OMEGA_MEAS + i] = omega[i];
                for (int i = 0; i < 3; ++i) out[SAD_SL_IMU_Y_BIAS + i] = bias[i];
                return;
            }

            case SAD_SL_BLOCK_CONTROLLER_DETUMBLE:
            case SAD_SL_BLOCK_CONTROLLER_POINTING:
                std::copy_n(lab_out, kind_output_width(kind), out);
                return;

            case SAD_SL_BLOCK_QUAT_ERR:
                out[SAD_SL_QE_Y_YAW]   = qe_out[0];
                out[SAD_SL_QE_Y_PITCH] = qe_out[1];
                out[SAD_SL_QE_Y_ROLL]  = qe_out[2];
                return;

            default:
                break;
        }

        const sad::RunTelemetry& t = run.telemetry();
        out[SAD_SL_Y_T] = t.t;
        for (int i = 0; i < 3; ++i) out[SAD_SL_Y_R + i]  = t.r[i];
        for (int i = 0; i < 3; ++i) out[SAD_SL_Y_V + i]  = t.v[i];
        for (int i = 0; i < 4; ++i) out[SAD_SL_Y_Q + i]  = t.q[i];
        for (int i = 0; i < 3; ++i) out[SAD_SL_Y_W + i]  = t.w[i];
        out[SAD_SL_Y_FUEL]        = t.fuel_kg;
        out[SAD_SL_Y_PHASE]       = static_cast<double>(t.phase);
        out[SAD_SL_Y_SUN_ANG_DEG] = t.sun_ang_deg;
        out[SAD_SL_Y_ATT_ERR_DEG] = t.att_err_deg;
        out[SAD_SL_Y_TAU_MAG]     = t.tau_mag;
        for (int i = 0; i < 3; ++i) out[SAD_SL_Y_TAU_B + i] = t.tau_cmd_b[i];
        for (int i = 0; i < kMaxThr; ++i) out[SAD_SL_Y_THR + i] = t.thr[i];
        for (int i = 0; i < 4; ++i) out[SAD_SL_Y_EST_Q_HAT + i] = t.est_q_hat[i];
        out[SAD_SL_Y_EST_ERR_DEG] = t.est_valid ? t.est_att_err_deg : 0.0;
    }
};

// ---------------------------------------------------------------------------
// Build identity
// ---------------------------------------------------------------------------
extern "C" int sad_sl_abi_version(void) { return SAD_SL_ABI_VERSION; }

extern "C" const char* sad_sl_build_info(void) {
    static const char kInfo[] =
        "0.3.0 abi9 "
#ifdef __clang__
        "clang-" __clang_version__
#elif defined(__GNUC__)
        "gcc-" __VERSION__
#elif defined(_MSC_VER)
        "msvc"
#else
        "unknown"
#endif
        " " __DATE__;
    return kInfo;
}

// ---------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------
extern "C" void sad_sl_config_default(sad_sl_config* cfg) {
    if (cfg == nullptr) return;
    std::memset(cfg, 0, sizeof(*cfg));

    const sad::ScenarioSpec s = sad::default_scenario();

    cfg->abi_version = SAD_SL_ABI_VERSION;
    cfg->block_kind  = SAD_SL_BLOCK_PLANT_ACS;

    cfg->dt        = 0.1;     // the block's one and only sample time
    cfg->max_steps = 0;       // unlimited

    cfg->R_orbit = s.R_orbit;
    cfg->mu      = s.mu;

    cfg->mass = s.mass;
    for (int r = 0; r < 3; ++r)
        for (int k = 0; k < 3; ++k) cfg->inertia[3 * r + k] = s.inertia(r, k);
    for (int i = 0; i < 4; ++i) cfg->q0[i] = s.q0[i];
    for (int i = 0; i < 3; ++i) cfg->w0[i] = s.w0[i];
    cfg->gravity_gradient = s.gravity_gradient ? 1 : 0;

    cfg->K_det   = s.pd.detumble_K;
    cfg->P_det   = s.pd.detumble_P;
    cfg->Ki_det  = s.pd.detumble_Ki;
    cfg->K_slew  = s.pd.slew_K;
    cfg->P_slew  = s.pd.slew_P;
    cfg->Ki_slew = s.pd.slew_Ki;
    cfg->K_track = s.pd.track_K;
    cfg->P_track = s.pd.track_P;
    cfg->Ki_track = s.pd.track_Ki;
    for (int i = 0; i < 3; ++i) cfg->nominal_inertia[i] = s.pd.inertia[i];
    cfg->implicit_pd         = s.pd.implicit_dt ? 1 : 0;
    cfg->implicit_track_only = s.pd.implicit_track_only ? 1 : 0;
    cfg->tau_max             = s.tau_max;

    const sad::LabPointingParams lab = sad::lab10_pointing_params();
    std::fill_n(cfg->lab_detumble_K, 3, lab.inertia.maxCoeff() / 60.0);
    std::copy_n(lab.inertia.data(), 3, cfg->lab_point_inertia);
    cfg->lab_point_k2 = lab.k2;
    cfg->lab_point_k1 = lab.k1;

    cfg->detumble_rate_tol = s.mission.detumble_rate_tol;
    cfg->detumble_time_min = s.mission.detumble_time_min;
    cfg->slew_angle_tol    = s.mission.slew_angle_tol;
    cfg->slew_rate_tol     = s.mission.slew_rate_tol;
    for (int i = 0; i < 4; ++i) cfg->q_slew[i] = s.q_slew[i];
    cfg->t_settle_budget = s.t_settle_budget;
    cfg->t_track         = s.t_track;
    cfg->t_timeout_extra = s.t_timeout_extra;

    cfg->n_thr = s.thrusters.n;
    for (int i = 0; i < s.thrusters.n; ++i) {
        for (int k = 0; k < 3; ++k) cfg->thr_pos[3 * i + k] = s.thrusters.pos[static_cast<std::size_t>(i)][k];
        for (int k = 0; k < 3; ++k) cfg->thr_dir[3 * i + k] = s.thrusters.dir[static_cast<std::size_t>(i)][k];
        cfg->thr_tmax[i] = s.thrusters.tmax[static_cast<std::size_t>(i)];
    }
    cfg->isp = s.thrusters.isp;
    cfg->g0  = s.thrusters.g0;
    cfg->thruster_mode = s.thruster_mode;
    cfg->cached_alloc  = s.cached_alloc ? 1 : 0;

    cfg->st_sigma    = s.star.sigma;
    cfg->st_rate_cap = s.star.rate_cap;
    cfg->st_dropout  = s.star.dropout_prob;
    cfg->st_acq_rate          = s.st_acq_rate;
    cfg->st_acq_rate_sigma    = s.st_acq_rate_sigma;
    cfg->st_failure_rate      = s.st_failure_rate;
    cfg->st_reacq_time        = s.st_reacq_time;
    cfg->st_reacq_time_sigma  = s.st_reacq_time_sigma;
    cfg->seed        = s.seed;

    cfg->sun_distance = s.sun.distance;
    cfg->sun_year     = s.sun.year;
    cfg->sun_phase0   = s.sun.phase0;
    for (int i = 0; i < 3; ++i) cfg->sun_roll_ref[i] = s.sun.roll_ref[i];

    // The settle phase is integrated and sensed at 100 Hz while the
    // controller keeps its 10 Hz interval (see the header).
    cfg->settle_substeps   = 10;
    cfg->settle_ctrl_decim = 10;

    // The nominal injection state (zero = the nominal circular orbit) and the
    // 3-sigma envelopes of the Monte-Carlo dispersion (the launcher's spec).
    for (int i = 0; i < 3; ++i) { cfg->r0[i] = 0.0; cfg->v0[i] = 0.0; }
    cfg->disp_r_m   = 700.0;
    cfg->disp_v_mps = 0.35;

    // The orbit hold and the attitude estimator come from the preset, so the
    // block and the kernel can never drift (the same rule as the gains).
    cfg->orbit_hold              = s.orbit_hold.enabled ? 1 : 0;
    cfg->orbit_hold_deadband_m   = s.orbit_hold.deadband;
    cfg->orbit_hold_a_deadband_m = s.orbit_hold.a_deadband;
    cfg->orbit_hold_k_a          = s.orbit_hold.k_a;
    cfg->orbit_hold_k_x          = s.orbit_hold.k_x;
    cfg->orbit_hold_k_xd         = s.orbit_hold.k_xd;
    cfg->orbit_hold_max_accel    = s.orbit_hold.max_accel;

    cfg->att_ukf             = s.att_ukf.enabled ? 1 : 0;
    cfg->est_track_only      = s.est_track_only ? 1 : 0;
    cfg->ukf_alpha           = s.att_ukf.alpha;
    cfg->ukf_beta            = s.att_ukf.beta;
    cfg->ukf_kappa           = s.att_ukf.kappa;
    cfg->ukf_gamma           = s.att_ukf.gamma;
    cfg->ukf_q_obs           = s.att_ukf.q_obs;
    cfg->ukf_q_gyro          = s.att_ukf.q_gyro;
    cfg->ukf_q_bias          = s.att_ukf.q_bias;
    cfg->ukf_p0_att          = s.att_ukf.p0_att;
    cfg->ukf_p0_bias         = s.att_ukf.p0_bias;
    cfg->ukf_gate_sigma      = s.att_ukf.gate_sigma;
    cfg->ukf_gate_bias_sigma = s.att_ukf.gate_bias_sigma;

    /* ABI 6 capabilities */
    cfg->imu_model              = s.imu_model;
    cfg->star_tracker_model     = s.star_tracker_model;
    cfg->point_mode             = s.point_mode;
    cfg->earth_pointing_zenith  = s.earth_pointing_zenith ? 1 : 0;
    cfg->earth_target_lon_deg   = s.earth_target_lon_deg;
    cfg->earth_target_lat_deg   = s.earth_target_lat_deg;
    cfg->qraukf                 = s.qraukf.enabled ? 1 : 0;
    cfg->qraukf_alpha           = s.qraukf.alpha;
    cfg->qraukf_beta            = s.qraukf.beta;
    cfg->qraukf_kappa          = s.qraukf.kappa;
    cfg->qraukf_gamma          = s.qraukf.gamma;
    cfg->qraukf_q_obs          = s.qraukf.q_obs;
    cfg->qraukf_q_gyro         = s.qraukf.q_gyro;
    cfg->qraukf_q_bias         = s.qraukf.q_bias;
    cfg->qraukf_p0_att         = s.qraukf.p0_att;
    cfg->qraukf_p0_bias        = s.qraukf.p0_bias;
    cfg->qraukf_gate_sigma     = s.qraukf.gate_sigma;
    cfg->qraukf_gate_bias_sigma = s.qraukf.gate_bias_sigma;
    cfg->qraukf_rate_source    = static_cast<int>(s.qraukf.rate_source);
    cfg->qraukf_adapt          = s.qraukf.adapt ? 1 : 0;
    cfg->qraukf_rho            = s.qraukf.rho;
    cfg->qraukf_huber_delta    = s.qraukf.huber_delta;

    // The filter bank is off by default; the members start from the published
    // QRAUKF tuning so that turning it on is immediately meaningful.
    cfg->est_bank_n      = s.bank.n_total;
    cfg->bank_w_lo       = s.bank.w_lo;
    cfg->bank_w_hi       = s.bank.w_hi;
    cfg->bank_coast_enter = s.bank.coast_enter;
    cfg->bank_coast_exit  = s.bank.coast_exit;
    cfg->bank_handover    = s.bank.handover_copy ? 1 : 0;
    for (int k = 0; k < 3; ++k) {
        const sad::QraUkfParams& q = (k < 3 && s.bank.extra[k].kind == sad::BankKind::QraUkf)
            ? s.bank.extra[k].qra : s.qraukf;
        double* base = (k == 0) ? &cfg->bank1_alpha
                     : (k == 1) ? &cfg->bank2_alpha : &cfg->bank3_alpha;
        base[0] = q.alpha;
        base[1] = q.gamma;
        base[2] = q.q_obs;
        base[3] = q.q_gyro;
        base[4] = q.q_bias;
        base[5] = q.rho;
        base[6] = q.huber_delta;
    }
    cfg->ctrl_use_est           = s.ctrl_use_est ? 1 : 0;
    cfg->ctrl_predict           = s.ctrl_predict ? 1 : 0;
    cfg->lqg_ordering           = s.lqg_ordering ? 1 : 0;
    cfg->ctrl_use_est_rate      = s.ctrl_use_est_rate ? 1 : 0;
    cfg->ctrl_delay             = s.ctrl_delay ? 1 : 0;
    cfg->feedforward_mag        = s.feedforward_mag ? 1 : 0;
    cfg->disturbance_drag       = s.disturbance.drag.enabled ? 1 : 0;
    cfg->disturbance_magnetic   = s.disturbance.magnetic.enabled ? 1 : 0;
    cfg->disturbance_third_body = s.disturbance.third_body.enabled ? 1 : 0;
    cfg->disturbance_solar_radiation = s.disturbance.solar_radiation.enabled ? 1 : 0;
    cfg->external_environment    = 0;   // off by default, matching the kernel
    cfg->external_environment_epoch_year = 2026;
    cfg->external_environment_epoch_doy  = 200;
    cfg->external_environment_epoch_sec  = 0.0;
}

extern "C" int sad_sl_config_validate(const sad_sl_config* cfg, char* err,
                                      std::size_t errlen) {
    if (cfg == nullptr) return errf(SAD_SL_ERR_ARGUMENT, err, errlen, "cfg is NULL");
    return check_config(*cfg, err, errlen);
}

extern "C" int sad_sl_input_width(const sad_sl_config* cfg) {
    return (cfg == nullptr) ? 0 : kind_input_width(cfg->block_kind);
}

extern "C" int sad_sl_output_width(const sad_sl_config* cfg) {
    return (cfg == nullptr) ? 0 : kind_output_width(cfg->block_kind);
}

// ---------------------------------------------------------------------------
// Lifecycle
// ---------------------------------------------------------------------------
namespace {

Vec3 vec3_of(const double* p) { return Vec3(p[0], p[1], p[2]); }
Vec4 vec4_of(const double* p) { return Vec4(p[0], p[1], p[2], p[3]); }

bool input_finite(const double* u, int n) {
    for (int i = 0; i < n; ++i) {
        if (!std::isfinite(u[i])) return false;
    }
    return true;
}

double clock_of(const sad_sl_handle& h) {
    switch (h.kind) {
        case SAD_SL_BLOCK_PLANT:       return h.plant_t;
        case SAD_SL_BLOCK_THRUSTER:    return h.thr_t;
        case SAD_SL_BLOCK_STARTRACKER: return h.st_t;
        case SAD_SL_BLOCK_CONTROLLER:  return h.pd_t;
        case SAD_SL_BLOCK_SEQUENCER:   return h.seq_t;
        case SAD_SL_BLOCK_SUN:         return h.sun_t;
        case SAD_SL_BLOCK_ORBIT_HOLD:  return h.oh_t;
        case SAD_SL_BLOCK_ESTIMATOR:   return h.est_t;
        case SAD_SL_BLOCK_QUAT_ERR:    return h.qe_t;
        case SAD_SL_BLOCK_CONTROLLER_DETUMBLE:
        case SAD_SL_BLOCK_CONTROLLER_POINTING: return h.lab_t;
        case SAD_SL_BLOCK_IMU:         return h.imu_t;
        default:                       return h.run.t();
    }
}

const char* kind_name(int kind) {
    switch (kind) {
        case SAD_SL_BLOCK_PLANT_ACS:   return "PLANT_ACS";
        case SAD_SL_BLOCK_PLANT:       return "PLANT";
        case SAD_SL_BLOCK_THRUSTER:    return "THRUSTER";
        case SAD_SL_BLOCK_STARTRACKER: return "STARTRACKER";
        case SAD_SL_BLOCK_CONTROLLER:  return "CONTROLLER";
        case SAD_SL_BLOCK_SEQUENCER:   return "SEQUENCER";
        case SAD_SL_BLOCK_SUN:         return "SUN";
        case SAD_SL_BLOCK_ORBIT_HOLD:  return "ORBIT_HOLD";
        case SAD_SL_BLOCK_ESTIMATOR:   return "ESTIMATOR";
        case SAD_SL_BLOCK_QUAT_ERR:    return "QUAT_ERR";
        case SAD_SL_BLOCK_CONTROLLER_DETUMBLE: return "CONTROLLER_DETUMBLE";
        case SAD_SL_BLOCK_CONTROLLER_POINTING: return "CONTROLLER_POINTING";
        case SAD_SL_BLOCK_IMU:         return "IMU";
        default:                       return "unknown";
    }
}

// ---------------------------------------------------------------------------
// QUAT_ERR.  The three Euler angles of the rotation that takes q_ref to q.
// ---------------------------------------------------------------------------
constexpr double kRadToArcsec = 180.0 / 3.14159265358979323846 * 3600.0;

// q_err = q (x) conj(q_ref): the rotation that takes q_ref to q.  Its ZYX
// Euler triple is what MATLAB's quat2eul(q_err,'ZYX') returns (scalar-first
// quatmultiply(q, quatconj(q_ref))), so an attitude that differs by +d reads
// as +d on that axis.  quat_to_dcm() is body-from-inertial (passive) while
// quat2eul() works from the active matrix, hence the transposed indices below.
// Angles are wrapped to (-pi, pi] and returned in arcseconds.
void quat_err_euler_arcsec(const Vec4& q_ref_in, const Vec4& q_in, double* out) {
    const Vec4 q_ref = sad::quat_normalize(q_ref_in);
    const Vec4 q     = sad::quat_normalize(q_in);

    Vec4 qe = sad::quat_mul(q, sad::quat_conj(q_ref));
    if (qe[3] < 0.0) qe = -qe;             // shortest path: same rotation

    const Mat3 R = sad::quat_to_dcm(qe);   // R = Rz(yaw) * Ry(pitch) * Rx(roll)
    double s = -R(0, 2);                   // -R_active(2,0), R_active = R^T
    if (s >  1.0) s =  1.0;
    if (s < -1.0) s = -1.0;

    out[0] = std::atan2(R(0, 1), R(0, 0)) * kRadToArcsec;   // yaw
    out[1] = std::asin(s)                 * kRadToArcsec;   // pitch
    out[2] = std::atan2(R(1, 2), R(2, 2)) * kRadToArcsec;   // roll
}

// The 12-jet paired allocator of the flight kernel, reproduced here because it
// is a property of that specific geometry, not of the general allocator.  It
// writes thrust per jet in newtons.  Torque-only by construction.
void pair_allocate(const Vec3& tau, double* f) {
    const double eps = 1e-6;
    {
        // Z torque: positive pair (0,3), negative pair (1,2), arm 0.10 each
        const double s = std::sqrt(tau[2] * tau[2] + eps * eps);
        const double fpos = (s + tau[2]) / (2.0 * 0.20);
        const double fneg = (s - tau[2]) / (2.0 * 0.20);
        f[0] = fpos; f[3] = fpos;
        f[1] = fneg; f[2] = fneg;
    }
    {
        // Y torque: positive pair (4,7), negative pair (5,6), arm 0.05 each
        const double s = std::sqrt(tau[1] * tau[1] + eps * eps);
        const double fpos = (s + tau[1]) / (2.0 * 0.10);
        const double fneg = (s - tau[1]) / (2.0 * 0.10);
        f[4] = fpos; f[7] = fpos;
        f[5] = fneg; f[6] = fneg;
    }
    {
        // X torque: positive pair (8,11), negative pair (9,10), arm 0.15 each
        const double s = std::sqrt(tau[0] * tau[0] + eps * eps);
        const double fpos = (s + tau[0]) / (2.0 * 0.30);
        const double fneg = (s - tau[0]) / (2.0 * 0.30);
        f[8] = fpos;  f[11] = fpos;
        f[9] = fneg;  f[10] = fneg;
    }
}

// Initialise one kind.  Every branch fully defines its state: re-init after a
// reset must not inherit anything from the previous run.
void init_kind(sad_sl_handle& h, const sad_sl_config& c) {
    switch (c.block_kind) {
        case SAD_SL_BLOCK_PLANT:
            h.plant_params = plant_from_config(c);
            h.plant_in.force_b.setZero();
            h.plant_in.torque_b.setZero();
            sad::dynamics_init(h.plant_state, h.plant_params);
            h.plant_t = 0.0;
            break;

        case SAD_SL_BLOCK_THRUSTER:
            h.thr_params = thrusters_from(c);
            h.thr_mode = c.thruster_mode;
            sad::thruster_init(h.thr_state, h.thr_params);
            // The block always uses the cached allocator: the S-function step
            // path must not allocate, and one SVD per init is free.
            sad::thruster_allocator_init(h.thr_alloc, h.thr_params);
            h.thr_in = sad::ThrusterInput();
            h.thr_in.u.assign(static_cast<std::size_t>(h.thr_params.n), 0.0);
            h.thr_in.dt = c.dt;
            h.thr_out = sad::ThrusterOutput();
            h.thr_last.fill(0.0);
            h.thr_t = 0.0;
            break;

        case SAD_SL_BLOCK_STARTRACKER:
            h.st_model = c.star_tracker_model;
            if (h.st_model == 2) {
                h.cat_st_params = catalogue_from(c);
                sad::catalogue_startracker_init(h.cat_st_state, h.cat_st_params);
                h.cat_st_in  = sad::CatalogueStarTrackerInput();
                h.cat_st_out = sad::CatalogueStarTrackerOutput();
            }
            h.st_params = star_from(c);
            sad::startracker_init(h.st_state, h.st_params);
            h.st_in = sad::StarTrackerInput();
            h.st_out = sad::StarTrackerOutput();   // no measurement at t = 0
            h.st_t = 0.0;
            break;

        case SAD_SL_BLOCK_CONTROLLER:
            h.pd_params = pd_from(c);
            h.pd_tau_max = c.tau_max;
            sad::quatpd_init(h.pd_state, h.pd_params);
            h.pd_in = sad::QuatPDInput();
            h.pd_out = sad::QuatPDOutput();
            h.pd_t = 0.0;
            break;

        case SAD_SL_BLOCK_SEQUENCER:
            h.seq_params = mission_from(c);
            sad::mission_init(h.seq_state, h.seq_params);
            h.seq_q_slew = vec4_of(c.q_slew);
            h.seq_state.q_slew = h.seq_q_slew;
            h.seq_in = sad::MissionInput();
            h.seq_out = sad::MissionOutput();
            h.seq_t = 0.0;
            break;

        case SAD_SL_BLOCK_ORBIT_HOLD:
            h.oh_params.enabled    = (c.orbit_hold != 0);
            h.oh_params.r_ref      = c.R_orbit;
            h.oh_params.deadband   = c.orbit_hold_deadband_m;
            h.oh_params.a_deadband = c.orbit_hold_a_deadband_m;
            h.oh_params.k_a        = c.orbit_hold_k_a;
            h.oh_params.k_x        = c.orbit_hold_k_x;
            h.oh_params.k_xd       = c.orbit_hold_k_xd;
            h.oh_params.max_accel  = c.orbit_hold_max_accel;
            h.mass = c.mass;
            h.mu = c.mu;
            h.oh_t = 0.0;
            break;

        case SAD_SL_BLOCK_ESTIMATOR:
            h.est_use_qraukf = (c.qraukf != 0);
            if (h.est_use_qraukf) {
                h.qraukf_params = qraukf_from(c);
                h.qraukf_params.enabled = true;      // the block *is* the estimator
                sad::qraukf_init(h.qraukf_state, h.qraukf_params);
                h.qraukf_in  = sad::QraUkfInput();
                h.qraukf_out = sad::QraUkfOutput();
            } else {
                h.est_params = att_ukf_from(c);
                h.est_params.enabled = true;      // the block *is* the estimator
                sad::att_ukf_init(h.est_state, h.est_params);
                h.est_in  = sad::AttUkfInput();
                h.est_out = sad::AttUkfOutput();
            }
            h.bank_params = bank_from(c);
            sad::filter_bank_init(h.bank, h.bank_params);
            h.pub_q = Vec4(0, 0, 0, 1);
            h.pub_bias = Vec3::Zero();
            h.pub_omega = Vec3::Zero();
            h.pub_init = false;
            h.pub_member = 0;
            h.est_t = 0.0;
            break;

        case SAD_SL_BLOCK_IMU:
            h.imu_model = c.imu_model;
            if (h.imu_model == 1) {
                h.safran_params = safran_from(c);
                sad::safran_imu_init(h.safran_state, h.safran_params);
                h.safran_in  = sad::SafranIMUInput();
                h.safran_out = sad::SafranIMUOutput();
            } else {
                h.imu_params = imu_from(c);
                sad::imu_init(h.imu_state, h.imu_params);
                h.imu_in  = sad::IMUInput();
                h.imu_out = sad::IMUOutput();
            }
            h.imu_t = 0.0;
            break;

        case SAD_SL_BLOCK_SUN:
            h.sun_params = sun_from(c);
            sad::sun_init(h.sun_state, h.sun_params);
            h.sun_in = sad::SunInput();
            h.sun_out = sad::SunOutput();
            h.sun_t = 0.0;
            // The sun is a pure function of time: fill the t = 0 output now so
            // that mdlOutputs has something valid before the first step.
            sad::sun_step(h.sun_in, h.sun_state, h.sun_out, 0.0);
            break;

        case SAD_SL_BLOCK_CONTROLLER_DETUMBLE:
            sad::lab_detumble_init(h.lab_detumble, {vec3_of(c.lab_detumble_K)});
            std::fill_n(h.lab_out, SAD_SL_LDET_Y_COUNT, 0.0);
            h.lab_t = 0.0;
            break;

        case SAD_SL_BLOCK_CONTROLLER_POINTING:
            sad::lab_pointing_init(h.lab_pointing, {c.lab_point_k1, c.lab_point_k2,
                                                    vec3_of(c.lab_point_inertia)});
            std::fill_n(h.lab_out, SAD_SL_LPT_Y_COUNT, 0.0);
            h.lab_out[SAD_SL_LPT_Y_Q_E + 3] = 1.0;
            h.lab_t = 0.0;
            break;

        case SAD_SL_BLOCK_QUAT_ERR:
            // Memoryless: the identity difference (zero angles) is the only
            // meaningful t = 0 output.
            for (int i = 0; i < 3; ++i) h.qe_out[i] = 0.0;
            h.qe_t = 0.0;
            break;

        default:
            h.run.init(spec_from_config(c));
            if (c.external_environment) {
                sad::ExternalEnvironmentParams ep;
                ep.enabled = true;
                ep.epoch_year = c.external_environment_epoch_year;
                ep.epoch_doy  = c.external_environment_epoch_doy;
                ep.epoch_sec  = c.external_environment_epoch_sec;
                h.run.set_environment_provider(
                    sad::make_nrlmsise_igrf_environment(ep));
            }
            break;
    }
}

void reset_kind(sad_sl_handle& h) {
    switch (h.kind) {
        case SAD_SL_BLOCK_PLANT:
            sad::dynamics_init(h.plant_state, h.plant_params);
            h.plant_t = 0.0;
            break;

        case SAD_SL_BLOCK_THRUSTER:
            sad::thruster_init(h.thr_state, h.thr_params);
            h.thr_in.u.assign(static_cast<std::size_t>(h.thr_params.n), 0.0);
            h.thr_out = sad::ThrusterOutput();
            h.thr_last.fill(0.0);
            h.thr_t = 0.0;
            break;

        case SAD_SL_BLOCK_STARTRACKER:
            sad::startracker_init(h.st_state, h.st_params);
            if (h.st_model == 2) {
                sad::catalogue_startracker_reset(h.cat_st_state);
                h.cat_st_in  = sad::CatalogueStarTrackerInput();
                h.cat_st_out = sad::CatalogueStarTrackerOutput();
            }
            h.st_in = sad::StarTrackerInput();
            h.st_out = sad::StarTrackerOutput();
            h.st_t = 0.0;
            break;

        case SAD_SL_BLOCK_CONTROLLER:
            sad::quatpd_init(h.pd_state, h.pd_params);
            h.pd_in = sad::QuatPDInput();
            h.pd_out = sad::QuatPDOutput();
            h.pd_t = 0.0;
            break;

        case SAD_SL_BLOCK_SEQUENCER:
            sad::mission_init(h.seq_state, h.seq_params);
            h.seq_state.q_slew = h.seq_q_slew;
            h.seq_in = sad::MissionInput();
            h.seq_out = sad::MissionOutput();
            h.seq_t = 0.0;
            break;

        case SAD_SL_BLOCK_ESTIMATOR:
            if (h.est_use_qraukf) {
                sad::qraukf_reset(h.qraukf_state);
                h.qraukf_in  = sad::QraUkfInput();
                h.qraukf_out = sad::QraUkfOutput();
            } else {
                sad::att_ukf_reset(h.est_state);
                h.est_in  = sad::AttUkfInput();
                h.est_out = sad::AttUkfOutput();
            }
            sad::filter_bank_reset(h.bank);
            h.pub_q = Vec4(0, 0, 0, 1);
            h.pub_bias = Vec3::Zero();
            h.pub_omega = Vec3::Zero();
            h.pub_init = false;
            h.pub_member = 0;
            h.est_t = 0.0;
            break;

        case SAD_SL_BLOCK_IMU:
            if (h.imu_model == 1) {
                sad::safran_imu_reset(h.safran_state);
                h.safran_in  = sad::SafranIMUInput();
                h.safran_out = sad::SafranIMUOutput();
            } else {
                sad::imu_reset(h.imu_state);
                h.imu_in  = sad::IMUInput();
                h.imu_out = sad::IMUOutput();
            }
            h.imu_t = 0.0;
            break;

        case SAD_SL_BLOCK_SUN:
            sad::sun_init(h.sun_state, h.sun_params);
            h.sun_in = sad::SunInput();
            h.sun_out = sad::SunOutput();
            h.sun_t = 0.0;
            sad::sun_step(h.sun_in, h.sun_state, h.sun_out, 0.0);
            break;

        case SAD_SL_BLOCK_CONTROLLER_DETUMBLE:
        case SAD_SL_BLOCK_CONTROLLER_POINTING:
            std::fill_n(h.lab_out, kind_output_width(h.kind), 0.0);
            if (h.kind == SAD_SL_BLOCK_CONTROLLER_POINTING) h.lab_out[SAD_SL_LPT_Y_Q_E + 3] = 1.0;
            h.lab_t = 0.0;
            break;

        case SAD_SL_BLOCK_QUAT_ERR:
            for (int i = 0; i < 3; ++i) h.qe_out[i] = 0.0;
            h.qe_t = 0.0;
            break;

        default:
            h.run.reset();
            break;
    }
}

// One step of one kind.  Returns SAD_SL_OK or a status with a message; the
// caller publishes afterwards.
int step_kind(sad_sl_handle& h, const double* u, char* err, std::size_t errlen) {
    // Tier B has no phase output, so a non-finite input cannot be latched the
    // way the ACS latches a physics fault: it is reported instead.
    if (h.kind != SAD_SL_BLOCK_PLANT_ACS &&
        !input_finite(u, kind_input_width(h.kind))) {
        return errf(SAD_SL_ERR_NUMERIC, err, errlen,
                    "%s block input contains NaN or Inf at t = %.6f s",
                    kind_name(h.kind), clock_of(h));
    }

    switch (h.kind) {
        case SAD_SL_BLOCK_PLANT: {
            h.plant_in.force_b  = vec3_of(u + SAD_SL_PLANT_U_F_B);
            h.plant_in.torque_b = vec3_of(u + SAD_SL_PLANT_U_T_B);
            sad::dynamics_step(h.plant_in, h.plant_state, h.plant_out, h.dt);
            h.plant_t += h.dt;

            if (!h.plant_state.r.allFinite() || !h.plant_state.v.allFinite() ||
                !h.plant_state.q.allFinite() || !h.plant_state.w.allFinite()) {
                return errf(SAD_SL_ERR_NUMERIC, err, errlen,
                            "non-finite plant state at t = %.6f s (r = [%g %g %g])",
                            h.plant_t, h.plant_state.r[0], h.plant_state.r[1],
                            h.plant_state.r[2]);
            }
            break;
        }

        case SAD_SL_BLOCK_THRUSTER: {
            const Vec3 f_des = vec3_of(u + SAD_SL_THR_U_F_DES);
            const Vec3 t_des = vec3_of(u + SAD_SL_THR_U_T_DES);

            if (h.thr_mode == 1) {
                // Direct torque: the wrench bypasses the jets and no fuel is
                // spent, exactly as in the ACS kernel.
                h.thr_out.force_b  = f_des;
                h.thr_out.torque_b = t_des;
                h.thr_out.fuel_rate = 0.0;
                h.thr_last.fill(0.0);
            } else {
                double f[kMaxThr] = {0};
                if (h.thr_mode == 2) {
                    if (f_des.norm() > 1e-12) {
                        return errf(SAD_SL_ERR_CONFIG, err, errlen,
                                    "THRUSTER block: thruster_mode 2 (paired allocator) "
                                    "is torque-only; F_des must be zero, got [%g %g %g]",
                                    f_des[0], f_des[1], f_des[2]);
                    }
                    pair_allocate(t_des, f);
                } else if (h.thr_mode == 3) {
                    // Production path: L1 (propellant-optimal) block
                    // allocation.  Unlike the legacy pseudo-inverse path it
                    // delivers the whole commanded wrench.
                    sad::thruster_allocate_l1_into(h.thr_alloc, h.thr_params,
                                                  f_des, t_des, f);
                } else {
                    sad::thruster_allocate_cached_into(h.thr_alloc, h.thr_params,
                                                       f_des, t_des, f);
                }

                const int n = h.thr_params.n;
                for (int i = 0; i < n; ++i) {
                    const double tmax = h.thr_params.tmax[static_cast<std::size_t>(i)];
                    double th = (tmax > 0.0) ? f[i] / tmax : 0.0;
                    if (th < 0.0) th = 0.0;
                    if (th > 1.0) th = 1.0;
                    h.thr_in.u[static_cast<std::size_t>(i)] = th;
                    h.thr_last[static_cast<std::size_t>(i)] = th;
                }
                h.thr_in.dt = h.dt;
                sad::thruster_step(h.thr_in, h.thr_state, h.thr_out, h.dt);
            }
            h.thr_t += h.dt;
            break;
        }

        case SAD_SL_BLOCK_STARTRACKER: {
            h.st_in.q_true = sad::quat_normalize(vec4_of(u + SAD_SL_ST_U_Q));
            h.st_in.omega_body = vec3_of(u + SAD_SL_ST_U_W);
            h.st_in.sun_dir_b.setZero();      // legacy models: never enabled
            h.st_in.r_i = vec3_of(u + SAD_SL_ST_U_R);
            h.st_in.sun_dir_i = vec3_of(u + SAD_SL_ST_U_SUN_N);
            if (h.st_model == 2) {
                // pseudo-realistic catalogue sensor, same code as the kernel
                h.cat_st_in.q_true = h.st_in.q_true;
                h.cat_st_in.omega_body = h.st_in.omega_body;
                h.cat_st_in.r_i = h.st_in.r_i;
                h.cat_st_in.sun_dir_i = h.st_in.sun_dir_i;
                sad::catalogue_startracker_step(h.cat_st_in, h.cat_st_state, h.cat_st_out, h.dt);
                h.st_out.valid = h.cat_st_out.valid;
                h.st_out.q_meas = h.cat_st_out.q_meas;
                h.st_out.sigma = h.cat_st_out.sigma;
                h.st_out.n_st = h.cat_st_out.n_st;
            } else {
                sad::startracker_step(h.st_in, h.st_state, h.st_out, h.dt);
                h.st_out.n_st = 0;
            }
            h.st_t += h.dt;
            break;
        }

        case SAD_SL_BLOCK_CONTROLLER: {
            const double mode_d = u[SAD_SL_PD_U_MODE];
            const long mode = std::lround(mode_d);
            if (mode < 0 || mode > 2 || std::fabs(mode_d - static_cast<double>(mode)) > 1e-9) {
                return errf(SAD_SL_ERR_ARGUMENT, err, errlen,
                            "CONTROLLER block: mode input = %g must be 0 (detumble), "
                            "1 (slew) or 2 (track)", mode_d);
            }
            h.pd_in.q_current = sad::quat_normalize(vec4_of(u + SAD_SL_PD_U_Q));
            h.pd_in.omega = vec3_of(u + SAD_SL_PD_U_W);
            h.pd_in.q_desired = sad::quat_normalize(vec4_of(u + SAD_SL_PD_U_Q_DES));
            h.pd_in.mode = static_cast<sad::CtrlMode>(mode);
            sad::quatpd_step(h.pd_in, h.pd_state, h.pd_out, h.dt);
            // Saturate like the flight loop does after the controller.
            for (int i = 0; i < 3; ++i) {
                if (h.pd_out.torque_b[i] > h.pd_tau_max) h.pd_out.torque_b[i] = h.pd_tau_max;
                if (h.pd_out.torque_b[i] < -h.pd_tau_max) h.pd_out.torque_b[i] = -h.pd_tau_max;
            }
            h.pd_t += h.dt;
            break;
        }

        case SAD_SL_BLOCK_SEQUENCER: {
            h.seq_in.q = sad::quat_normalize(vec4_of(u + SAD_SL_SEQ_U_Q));
            h.seq_in.omega = vec3_of(u + SAD_SL_SEQ_U_W);
            h.seq_in.q_sun = sad::quat_normalize(vec4_of(u + SAD_SL_SEQ_U_Q_SUN));
            h.seq_in.t = u[SAD_SL_SEQ_U_T];
            sad::mission_step(h.seq_in, h.seq_state, h.seq_out, h.dt);
            h.seq_t = h.seq_in.t;
            break;
        }

        case SAD_SL_BLOCK_ORBIT_HOLD: {
            sad::OrbitHoldInput ohi;
            ohi.r = vec3_of(u + SAD_SL_OH_U_R);
            ohi.v = vec3_of(u + SAD_SL_OH_U_V);
            ohi.mu = h.mu;
            sad::OrbitHoldOutput oho;
            sad::orbit_hold_step(h.oh_params, ohi, oho);
            const Vec3 f_inertial = h.mass * oho.accel;
            const Vec4 q = vec4_of(u + SAD_SL_OH_U_Q);
            h.oh_out.accel = oho.accel;
            h.oh_out.radial_err = oho.radial_err;
            h.oh_out.a_err = oho.a_err;
            // The inertial force into the body frame.  quat_to_dcm() is the
            // inertial-from-body matrix (the same one the kernel uses to map
            // the sun direction into the body), so the body force is
            // R_bi * F_inertial -- not its transpose, which would point the
            // thrust the wrong way.  See the kernel: force_cmd_b =
            // mass * (quat_to_dcm(q) * accel).
            h.oh_force_b = sad::quat_to_dcm(q) * f_inertial;
            h.oh_t += h.dt;
            break;
        }

        case SAD_SL_BLOCK_ESTIMATOR: {
            // The gyro is the IMU block's output; the filter only corrects it.
            if (h.est_use_qraukf) {
                h.qraukf_in.omega_meas = vec3_of(u + SAD_SL_EST_U_OMEGA_MEAS);
                h.qraukf_in.q_meas     = vec4_of(u + SAD_SL_EST_U_Q_MEAS);
                h.qraukf_in.q_valid    = (u[SAD_SL_EST_U_VALID] >= 0.5);
                h.qraukf_in.torque_cmd = vec3_of(u + SAD_SL_EST_U_TAU);
                h.qraukf_in.dt         = h.dt;
                sad::qraukf_step(h.qraukf_in, h.qraukf_state, h.qraukf_out, h.dt);
                h.est_t += h.dt;
                {
                    sad::BankInput bin;
                    bin.q_meas     = h.qraukf_in.q_meas;
                    bin.q_valid    = h.qraukf_in.q_valid;
                    bin.omega_meas = h.qraukf_in.omega_meas;
                    bin.tau        = h.qraukf_in.torque_cmd;
                    bin.dt         = h.dt;
                    sad::FilterBankPrimary prim;
                    prim.kind = 2; prim.qra = &h.qraukf_state; prim.qra_out = &h.qraukf_out;
                    sad::filter_bank_run(bin, h.bank, prim, &h.pub_q, &h.pub_bias,
                                         &h.pub_omega, &h.pub_init);
                    h.pub_member = h.bank.published;
                }

                if (!h.qraukf_state.q.allFinite() || !h.qraukf_state.bias.allFinite() ||
                    !h.qraukf_state.P.allFinite()) {
                    return errf(SAD_SL_ERR_NUMERIC, err, errlen,
                                "non-finite estimator state at t = %.6f s "
                                "(q_hat = [%g %g %g %g])", h.est_t,
                                h.qraukf_state.q[0], h.qraukf_state.q[1],
                                h.qraukf_state.q[2], h.qraukf_state.q[3]);
                }
            } else {
                h.est_in.omega_meas = vec3_of(u + SAD_SL_EST_U_OMEGA_MEAS);
                h.est_in.q_meas     = vec4_of(u + SAD_SL_EST_U_Q_MEAS);
                h.est_in.q_valid    = (u[SAD_SL_EST_U_VALID] >= 0.5);
                h.est_in.torque_cmd = vec3_of(u + SAD_SL_EST_U_TAU);
                h.est_in.dt         = h.dt;
                sad::att_ukf_step(h.est_in, h.est_state, h.est_out, h.dt);
                h.est_t += h.dt;
                {
                    sad::BankInput bin;
                    bin.q_meas     = h.est_in.q_meas;
                    bin.q_valid    = h.est_in.q_valid;
                    bin.omega_meas = h.est_in.omega_meas;
                    bin.tau        = h.est_in.torque_cmd;
                    bin.dt         = h.dt;
                    sad::FilterBankPrimary prim;
                    prim.kind = 1; prim.att = &h.est_state; prim.att_out = &h.est_out;
                    sad::filter_bank_run(bin, h.bank, prim, &h.pub_q, &h.pub_bias,
                                         &h.pub_omega, &h.pub_init);
                    h.pub_member = h.bank.published;
                }

                if (!h.est_state.q.allFinite() || !h.est_state.bias.allFinite() ||
                    !h.est_state.P.allFinite()) {
                    return errf(SAD_SL_ERR_NUMERIC, err, errlen,
                                "non-finite estimator state at t = %.6f s "
                                "(q_hat = [%g %g %g %g])", h.est_t,
                                h.est_state.q[0], h.est_state.q[1],
                                h.est_state.q[2], h.est_state.q[3]);
                }
            }
            break;
        }

        case SAD_SL_BLOCK_SUN: {
            h.sun_in.t = u[SAD_SL_SUN_U_T];
            // roll_ref is a signal, exactly as in the kernel: SingleRun sets it
            // from the current body +Y before every sun_step().
            h.sun_state.params.roll_ref = vec3_of(u + SAD_SL_SUN_U_ROLL_REF);
            sad::sun_step(h.sun_in, h.sun_state, h.sun_out, h.dt);
            h.sun_t = h.sun_in.t;
            break;
        }

        case SAD_SL_BLOCK_CONTROLLER_DETUMBLE: {
            const sad::LabDetumbleInput in{vec3_of(u + SAD_SL_LDET_U_W),
                                            vec3_of(u + SAD_SL_LDET_U_W_REF)};
            sad::LabDetumbleOutput out;
            sad::lab_detumble_step(in, h.lab_detumble, out, h.dt);
            std::copy_n(out.torque_b.data(), 3, h.lab_out + SAD_SL_LDET_Y_TAU);
            std::copy_n(out.omega_e.data(), 3, h.lab_out + SAD_SL_LDET_Y_W_E);
            h.lab_t += h.dt;
            return SAD_SL_OK;
        }

        case SAD_SL_BLOCK_CONTROLLER_POINTING: {
            const sad::LabPointingInput in{vec4_of(u + SAD_SL_LPT_U_Q),
                                            vec3_of(u + SAD_SL_LPT_U_W),
                                            vec4_of(u + SAD_SL_LPT_U_Q_D),
                                            vec3_of(u + SAD_SL_LPT_U_W_D),
                                            vec3_of(u + SAD_SL_LPT_U_W_D_DOT),
                                            u[SAD_SL_LPT_U_MODE] > 0.5};
            sad::LabPointingOutput out;
            sad::lab_pointing_step(in, h.lab_pointing, out, h.dt);
            std::copy_n(out.torque_b.data(), 3, h.lab_out + SAD_SL_LPT_Y_TAU);
            std::copy_n(out.q_e.data(), 4, h.lab_out + SAD_SL_LPT_Y_Q_E);
            std::copy_n(out.omega_e.data(), 3, h.lab_out + SAD_SL_LPT_Y_W_E);
            h.lab_t += h.dt;
            return SAD_SL_OK;
        }

        case SAD_SL_BLOCK_QUAT_ERR: {
            const Vec4 q_ref = vec4_of(u + SAD_SL_QE_U_Q_REF);
            const Vec4 q     = vec4_of(u + SAD_SL_QE_U_Q);
            // A zero quaternion is a wiring bug (an unconnected port reads as
            // zeros), not an attitude: name the port instead of silently
            // reporting the identity difference.
            if (q_ref.norm() < 1e-9 || q.norm() < 1e-9) {
                return errf(SAD_SL_ERR_NUMERIC, err, errlen,
                            "QUAT_ERR block needs two non-zero quaternions at "
                            "t = %.6f s (|q_ref| = %g, |q| = %g)",
                            h.qe_t, q_ref.norm(), q.norm());
            }
            quat_err_euler_arcsec(q_ref, q, h.qe_out);
            h.qe_t += h.dt;
            break;
        }

        case SAD_SL_BLOCK_IMU: {
            const Vec3 w = vec3_of(u + SAD_SL_IMU_U_W);
            if (h.imu_model == 1) {
                h.safran_in.omega_true = w;
                sad::safran_imu_step(h.safran_in, h.safran_state, h.safran_out, h.dt);
                if (!h.safran_out.omega_meas.allFinite())
                    return errf(SAD_SL_ERR_NUMERIC, err, errlen,
                                "non-finite Safran gyro output at t = %.6f s", h.imu_t);
            } else {
                h.imu_in.omega_true = w;
                sad::imu_step(h.imu_in, h.imu_state, h.imu_out, h.dt);
                if (!h.imu_out.omega_meas.allFinite())
                    return errf(SAD_SL_ERR_NUMERIC, err, errlen,
                                "non-finite gyro output at t = %.6f s", h.imu_t);
            }
            h.imu_t += h.dt;
            break;
        }

        default: {
            sad::ExternalInput ext;
            ext.force_b  = vec3_of(u + SAD_SL_U_F_EXT);
            ext.torque_b = vec3_of(u + SAD_SL_U_T_EXT);
            ext.q_cmd    = vec4_of(u + SAD_SL_U_Q_CMD);
            ext.q_cmd_enable = (u[SAD_SL_U_Q_CMD_EN] >= 0.5);

            h.run.set_external(ext);
            h.run.step();
            // A physics fault is latched in the telemetry (phase = -1); the
            // block keeps running so the user sees the failure in the scope
            // instead of losing the whole simulation.
            break;
        }
    }
    return SAD_SL_OK;
}

std::string save_kind(const sad_sl_handle& h) {
    switch (h.kind) {
        case SAD_SL_BLOCK_PLANT: {
            char tmp[512];
            std::snprintf(tmp, sizeof(tmp),
                          "sad_sl_plant 1\nclock %.17g %.17g\nstate %.17g %.17g %.17g "
                          "%.17g %.17g %.17g %.17g %.17g %.17g %.17g %.17g %.17g %.17g\n",
                          h.plant_t, h.dt,
                          h.plant_state.r[0], h.plant_state.r[1], h.plant_state.r[2],
                          h.plant_state.v[0], h.plant_state.v[1], h.plant_state.v[2],
                          h.plant_state.q[0], h.plant_state.q[1], h.plant_state.q[2],
                          h.plant_state.q[3], h.plant_state.w[0], h.plant_state.w[1],
                          h.plant_state.w[2]);
            return std::string(tmp);
        }

        case SAD_SL_BLOCK_THRUSTER: {
            std::ostringstream os;
            os << std::setprecision(17);
            os << "sad_sl_thr 1\nclock " << h.thr_t << ' ' << h.dt << "\nfuel "
               << h.thr_state.fuel_used << "\nlast";
            for (int i = 0; i < kMaxThr; ++i) os << ' ' << h.thr_last[static_cast<std::size_t>(i)];
            os << "\nontime";
            for (double v : h.thr_state.on_time_accum) os << ' ' << v;
            os << "\n";
            return os.str();
        }

        case SAD_SL_BLOCK_STARTRACKER: {
            std::ostringstream os;
            os << std::setprecision(17);
            os << "sad_sl_st 2\nclock " << h.st_t << ' ' << h.dt
               << "\nmodel " << h.st_model
               << "\nvalid " << (h.st_out.valid ? 1 : 0) << "\nqmeas";
            for (int i = 0; i < 4; ++i) os << ' ' << h.st_out.q_meas[i];
            os << "\nsigma " << h.st_out.sigma << "\nnst " << h.st_out.n_st;
            os << "\nrng " << h.st_state.rng;
            if (h.st_model == 2) {
                // the catalogue model keeps the bias matrix, the timers and its
                // own RNG: they belong in the snapshot
                os << "\ncat ";
                for (int r = 0; r < 3; ++r)
                    for (int k = 0; k < 3; ++k) os << h.cat_st_state.A_eps(r, k) << ' ';
                os << h.cat_st_state.t << ' ' << h.cat_st_state.sub << ' '
                   << h.cat_st_state.k_ok << ' ' << h.cat_st_state.t_next_acq << ' '
                   << (h.cat_st_state.failed ? 1 : 0) << ' ' << h.cat_st_state.t_recover;
                os << "\ncatrng " << h.cat_st_state.rng;
            }
            os << "\n";
            return os.str();
        }

        case SAD_SL_BLOCK_CONTROLLER: {
            std::ostringstream os;
            os << std::setprecision(17);
            os << "sad_sl_pd 1\nclock " << h.pd_t << ' ' << h.dt << "\nstate "
               << static_cast<int>(h.pd_state.mode);
            for (int i = 0; i < 3; ++i) os << ' ' << h.pd_state.integral[i];
            for (int i = 0; i < 3; ++i) os << ' ' << h.pd_out.torque_b[i];
            os << "\n";
            return os.str();
        }

        case SAD_SL_BLOCK_SEQUENCER: {
            std::ostringstream os;
            os << std::setprecision(17);
            os << "sad_sl_seq 1\nclock " << h.seq_t << ' ' << h.dt << "\nstate "
               << static_cast<int>(h.seq_state.phase) << ' ' << h.seq_state.phase_time;
            for (int i = 0; i < 4; ++i) os << ' ' << h.seq_state.q_target[i];
            for (int i = 0; i < 4; ++i) os << ' ' << h.seq_state.q_slew[i];
            for (int i = 0; i < 4; ++i) os << ' ' << h.seq_out.q_desired[i];
            os << ' ' << static_cast<int>(h.seq_out.ctrl_mode)
               << ' ' << static_cast<int>(h.seq_out.phase) << "\n";
            return os.str();
        }

        case SAD_SL_BLOCK_ORBIT_HOLD: {
            std::ostringstream os;
            os << std::setprecision(17);
            os << "sad_sl_orbit_hold 1\nclock " << h.oh_t << ' ' << h.dt << "\nstate";
            for (int i = 0; i < 3; ++i) os << ' ' << h.oh_force_b[i];
            os << ' ' << h.oh_out.radial_err << ' ' << h.oh_out.a_err;
            os << "\n";
            return os.str();
        }

        case SAD_SL_BLOCK_ESTIMATOR: {
            std::ostringstream os;
            os << std::setprecision(17);
            os << "sad_sl_est 4\nclock " << h.est_t << ' ' << h.dt << "\n"
               << (h.est_use_qraukf ? "qraukf" : "ukf");
            if (h.est_use_qraukf) {
                for (int i = 0; i < 4; ++i) os << ' ' << h.qraukf_state.q[i];
                for (int i = 0; i < 3; ++i) os << ' ' << h.qraukf_state.bias[i];
                for (int i = 0; i < 3; ++i) os << ' ' << h.qraukf_state.st_bias[0][i];
                for (int i = 0; i < 3; ++i) os << ' ' << h.qraukf_state.st_bias[1][i];
                for (int r = 0; r < sad::kQraUkfN; ++r)
                    for (int k = 0; k < sad::kQraUkfN; ++k)
                        os << ' ' << h.qraukf_state.P(r, k);
                os << ' ' << (h.qraukf_state.initialized ? 1 : 0)
                   << ' ' << h.qraukf_state.measurements_used
                   << ' ' << h.qraukf_state.measurements_rejected
                   << ' ' << h.qraukf_state.reject_streak
                   << ' ' << h.qraukf_state.coast_steps
                   << ' ' << h.qraukf_state.q_factor;
                for (int i = 0; i < 3; ++i) os << ' ' << h.qraukf_state.r_diag[i];
                for (int i = 0; i < 3; ++i) os << ' ' << h.qraukf_state.omega_prev[i];
                os << ' ' << (h.qraukf_state.have_prev ? 1 : 0);
                for (int i = 0; i < 3; ++i) os << ' ' << h.qraukf_state.omega_nom[i];
                os << "\nomega";
                for (int i = 0; i < 3; ++i) os << ' ' << h.qraukf_out.omega_hat[i];
            } else {
                for (int i = 0; i < 4; ++i) os << ' ' << h.est_state.q[i];
                for (int i = 0; i < 3; ++i) os << ' ' << h.est_state.bias[i];
                for (int r = 0; r < 6; ++r)
                    for (int k = 0; k < 6; ++k) os << ' ' << h.est_state.P(r, k);
                os << ' ' << (h.est_state.initialized ? 1 : 0)
                   << ' ' << h.est_state.measurements_used
                   << ' ' << h.est_state.measurements_rejected
                   << ' ' << h.est_state.reject_streak;
                for (int i = 0; i < 3; ++i) os << ' ' << h.est_state.omega_prev[i];
                os << ' ' << (h.est_state.have_prev ? 1 : 0);
                for (int i = 0; i < 3; ++i) os << ' ' << h.est_state.omega_nom[i];
                os << "\nomega";
                for (int i = 0; i < 3; ++i) os << ' ' << h.est_out.omega_hat[i];
            }
            os << "\n";
            return os.str();
        }

        case SAD_SL_BLOCK_IMU: {
            std::ostringstream os;
            os << std::setprecision(17);
            os << "sad_sl_imu 2\nclock " << h.imu_t << ' ' << h.dt
               << "\nmodel " << h.imu_model << "\nbias";
            const Vec3& b = (h.imu_model == 1) ? h.safran_state.bias : h.imu_state.bias;
            for (int i = 0; i < 3; ++i) os << ' ' << b[i];
            // The STIM277H model carries the turn-on bias and the gain matrix
            // (scale factor * misalignment) as state, drawn once at init:
            // they belong in the snapshot or a resumed run would lose them.
            os << "\nb0";
            for (int i = 0; i < 3; ++i) os << ' ' << h.safran_state.b0[i];
            os << "\nga";
            for (int r = 0; r < 3; ++r)
                for (int k = 0; k < 3; ++k) os << ' ' << h.safran_state.GA(r, k);
            os << "\nrng "
               << ((h.imu_model == 1) ? h.safran_state.rng : h.imu_state.rng)
               << "\nomega";
            const Vec3& w = (h.imu_model == 1) ? h.safran_out.omega_meas
                                               : h.imu_out.omega_meas;
            for (int i = 0; i < 3; ++i) os << ' ' << w[i];
            os << "\n";
            return os.str();
        }

        case SAD_SL_BLOCK_SUN: {
            std::ostringstream os;
            os << std::setprecision(17);
            os << "sad_sl_sun 1\nclock " << h.sun_t << ' ' << h.dt << "\nstate";
            for (int i = 0; i < 3; ++i) os << ' ' << h.sun_out.sun_n[i];
            for (int i = 0; i < 4; ++i) os << ' ' << h.sun_out.q_sun_pointing[i];
            os << "\n";
            return os.str();
        }

        case SAD_SL_BLOCK_CONTROLLER_DETUMBLE:
        case SAD_SL_BLOCK_CONTROLLER_POINTING: {
            std::ostringstream os;
            os << std::setprecision(17);
            os << kind_name(h.kind) << " 1\nclock " << h.lab_t << ' ' << h.dt << "\nstate";
            for (int i = 0; i < kind_output_width(h.kind); ++i) os << ' ' << h.lab_out[i];
            os << "\n";
            return os.str();
        }

        case SAD_SL_BLOCK_QUAT_ERR: {
            std::ostringstream os;
            os << std::setprecision(17);
            os << "sad_sl_quaterr 1\nclock " << h.qe_t << ' ' << h.dt << "\nstate";
            for (int i = 0; i < 3; ++i) os << ' ' << h.qe_out[i];
            os << "\n";
            return os.str();
        }

        default:
            return h.run.save();
    }
}

int restore_kind(sad_sl_handle& h, const char* buf, char* err, std::size_t errlen) {
    if (h.kind == SAD_SL_BLOCK_PLANT) {
        double t = 0.0, dt = 0.0;
        double v[13] = {0};
        const int n = std::sscanf(buf,
                                  "sad_sl_plant 1 clock %lf %lf state %lf %lf %lf "
                                  "%lf %lf %lf %lf %lf %lf %lf %lf %lf %lf",
                                  &t, &dt, &v[0], &v[1], &v[2], &v[3], &v[4],
                                  &v[5], &v[6], &v[7], &v[8], &v[9], &v[10],
                                  &v[11], &v[12]);
        if (n != 15)
            return errf(SAD_SL_ERR_ARGUMENT, err, errlen,
                        "state blob is not a SAD plant snapshot (parsed %d of 15 "
                        "numbers)", n);
        if (dt != h.dt)
            return errf(SAD_SL_ERR_STATE, err, errlen,
                        "state blob was produced with dt = %.17g s but the block "
                        "runs at %.17g s", dt, h.dt);
        h.plant_t = t;
        for (int i = 0; i < 3; ++i) h.plant_state.r[i] = v[i];
        for (int i = 0; i < 3; ++i) h.plant_state.v[i] = v[3 + i];
        for (int i = 0; i < 4; ++i) h.plant_state.q[i] = v[6 + i];
        for (int i = 0; i < 3; ++i) h.plant_state.w[i] = v[10 + i];
        h.plant_state.t = t;
        return SAD_SL_OK;
    }

    if (h.kind == SAD_SL_BLOCK_PLANT_ACS) {
        std::string msg;
        if (!h.run.restore(std::string(buf), &msg))
            return errf(SAD_SL_ERR_STATE, err, errlen, "restore rejected: %s",
                        msg.empty() ? "unknown reason" : msg.c_str());
        return SAD_SL_OK;
    }

    // Tier B kinds: "tag version / clock t dt / ..." -- every field is parsed
    // strictly, so a blob from another kind or another release is refused.
    std::istringstream is(buf);
    std::string blob_tag, tag;
    int version = 0;
    double t = 0.0, dt = 0.0;
    if (!(is >> blob_tag >> version)) {
        return errf(SAD_SL_ERR_ARGUMENT, err, errlen,
                    "state blob has no header (expected 'sad_sl_<kind> 1 ...')");
    }
    if (!(is >> tag) || tag != "clock" || !(is >> t >> dt)) {
        return errf(SAD_SL_ERR_ARGUMENT, err, errlen,
                    "state blob has no clock (expected 'clock <t> <dt>')");
    }
    if (dt != h.dt) {
        return errf(SAD_SL_ERR_STATE, err, errlen,
                    "state blob was produced with dt = %.17g s but the block "
                    "runs at %.17g s", dt, h.dt);
    }

    switch (h.kind) {
        case SAD_SL_BLOCK_THRUSTER: {
            if (version != 1 || blob_tag != "sad_sl_thr")
                return errf(SAD_SL_ERR_ARGUMENT, err, errlen, "state blob is not a SAD thruster snapshot");
            double fuel = 0.0;
            if (!(is >> tag >> fuel) || tag != "fuel")
                return errf(SAD_SL_ERR_ARGUMENT, err, errlen, "malformed thruster snapshot (fuel)");
            if (!(is >> tag) || tag != "last")
                return errf(SAD_SL_ERR_ARGUMENT, err, errlen, "malformed thruster snapshot (last)");
            for (int i = 0; i < kMaxThr; ++i) is >> h.thr_last[static_cast<std::size_t>(i)];
            if (!(is >> tag) || tag != "ontime")
                return errf(SAD_SL_ERR_ARGUMENT, err, errlen, "malformed thruster snapshot (ontime)");
            for (double& v : h.thr_state.on_time_accum) is >> v;
            if (is.fail())
                return errf(SAD_SL_ERR_ARGUMENT, err, errlen, "thruster snapshot truncated");
            h.thr_state.fuel_used = fuel;
            h.thr_t = t;
            // Recompute the produced wrench from the restored throttles so the
            // first output after a resume is the same as without one.
            h.thr_in.dt = h.dt;
            for (int i = 0; i < h.thr_params.n; ++i)
                h.thr_in.u[static_cast<std::size_t>(i)] = h.thr_last[static_cast<std::size_t>(i)];
            if (h.thr_mode == 1) {
                h.thr_out = sad::ThrusterOutput();
            } else {
                sad::thruster_step(h.thr_in, h.thr_state, h.thr_out, 0.0);
            }
            return SAD_SL_OK;
        }

        case SAD_SL_BLOCK_STARTRACKER: {
            int valid = 0;
            int model = 0;
            if (version != 2 || blob_tag != "sad_sl_st")
                return errf(SAD_SL_ERR_ARGUMENT, err, errlen, "state blob is not a SAD star-tracker snapshot (v2)");
            if (!(is >> tag >> model) || tag != "model")
                return errf(SAD_SL_ERR_ARGUMENT, err, errlen, "malformed star-tracker snapshot (model)");
            if (model != h.st_model)
                return errf(SAD_SL_ERR_STATE, err, errlen,
                            "star-tracker snapshot is for star_tracker_model %d but the "
                            "block runs model %d", model, h.st_model);
            if (!(is >> tag >> valid) || tag != "valid")
                return errf(SAD_SL_ERR_ARGUMENT, err, errlen, "malformed star-tracker snapshot (valid)");
            if (!(is >> tag) || tag != "qmeas")
                return errf(SAD_SL_ERR_ARGUMENT, err, errlen, "malformed star-tracker snapshot (qmeas)");
            for (int i = 0; i < 4; ++i) is >> h.st_out.q_meas[i];
            if (!(is >> tag) || tag != "sigma")
                return errf(SAD_SL_ERR_ARGUMENT, err, errlen, "malformed star-tracker snapshot (sigma)");
            is >> h.st_out.sigma;
            if (!(is >> tag) || tag != "nst")
                return errf(SAD_SL_ERR_ARGUMENT, err, errlen, "malformed star-tracker snapshot (nst)");
            is >> h.st_out.n_st;
            if (!(is >> tag) || tag != "rng")
                return errf(SAD_SL_ERR_ARGUMENT, err, errlen, "malformed star-tracker snapshot (rng)");
            is >> h.st_state.rng;
            if (h.st_model == 2) {
                if (!(is >> tag) || tag != "cat")
                    return errf(SAD_SL_ERR_ARGUMENT, err, errlen, "malformed star-tracker snapshot (cat)");
                for (int r = 0; r < 3; ++r)
                    for (int k = 0; k < 3; ++k) is >> h.cat_st_state.A_eps(r, k);
                int failed = 0;
                is >> h.cat_st_state.t >> h.cat_st_state.sub >> h.cat_st_state.k_ok
                   >> h.cat_st_state.t_next_acq >> failed >> h.cat_st_state.t_recover;
                h.cat_st_state.failed = (failed != 0);
                if (!(is >> tag) || tag != "catrng")
                    return errf(SAD_SL_ERR_ARGUMENT, err, errlen, "malformed star-tracker snapshot (catrng)");
                is >> h.cat_st_state.rng;
                // the held outputs of the catalogue model come from its state
                h.cat_st_state.valid = (valid != 0);
                h.cat_st_state.q_meas = h.st_out.q_meas;
                h.cat_st_state.sigma = h.st_out.sigma;
                h.cat_st_state.n_st = h.st_out.n_st;
            }
            if (is.fail())
                return errf(SAD_SL_ERR_ARGUMENT, err, errlen, "star-tracker snapshot truncated");
            h.st_out.valid = (valid != 0);
            h.st_t = t;
            return SAD_SL_OK;
        }

        case SAD_SL_BLOCK_CONTROLLER: {
            int mode = 0;
            if (version != 1 || blob_tag != "sad_sl_pd")
                return errf(SAD_SL_ERR_ARGUMENT, err, errlen, "state blob is not a SAD controller snapshot");
            if (!(is >> tag >> mode) || tag != "state")
                return errf(SAD_SL_ERR_ARGUMENT, err, errlen, "malformed controller snapshot (state)");
            if (mode < 0 || mode > 2)
                return errf(SAD_SL_ERR_ARGUMENT, err, errlen, "controller snapshot has mode %d", mode);
            h.pd_state.mode = static_cast<sad::CtrlMode>(mode);
            for (int i = 0; i < 3; ++i) is >> h.pd_state.integral[i];
            for (int i = 0; i < 3; ++i) is >> h.pd_out.torque_b[i];
            if (is.fail())
                return errf(SAD_SL_ERR_ARGUMENT, err, errlen, "controller snapshot truncated");
            h.pd_t = t;
            return SAD_SL_OK;
        }

        case SAD_SL_BLOCK_SEQUENCER: {
            int phase = 0, mode = 0, phase_out = 0;
            if (version != 1 || blob_tag != "sad_sl_seq")
                return errf(SAD_SL_ERR_ARGUMENT, err, errlen, "state blob is not a SAD sequencer snapshot");
            if (!(is >> tag >> phase >> h.seq_state.phase_time) || tag != "state")
                return errf(SAD_SL_ERR_ARGUMENT, err, errlen, "malformed sequencer snapshot (state)");
            if (phase < 0 || phase > 2)
                return errf(SAD_SL_ERR_ARGUMENT, err, errlen, "sequencer snapshot has phase %d", phase);
            h.seq_state.phase = static_cast<sad::MissionPhase>(phase);
            for (int i = 0; i < 4; ++i) is >> h.seq_state.q_target[i];
            for (int i = 0; i < 4; ++i) is >> h.seq_state.q_slew[i];
            for (int i = 0; i < 4; ++i) is >> h.seq_out.q_desired[i];
            is >> mode >> phase_out;
            if (is.fail() || mode < 0 || mode > 2 || phase_out < 0 || phase_out > 2)
                return errf(SAD_SL_ERR_ARGUMENT, err, errlen, "sequencer snapshot truncated");
            h.seq_out.ctrl_mode = static_cast<sad::CtrlMode>(mode);
            h.seq_out.phase = static_cast<sad::MissionPhase>(phase_out);
            h.seq_t = t;
            return SAD_SL_OK;
        }

        case SAD_SL_BLOCK_ORBIT_HOLD: {
            if (version != 1 || blob_tag != "sad_sl_orbit_hold")
                return errf(SAD_SL_ERR_ARGUMENT, err, errlen,
                            "state blob is not a SAD orbit-hold snapshot");
            if (!(is >> tag) || tag != "state")
                return errf(SAD_SL_ERR_ARGUMENT, err, errlen,
                            "malformed orbit-hold snapshot (state)");
            for (int i = 0; i < 3; ++i) is >> h.oh_force_b[i];
            is >> h.oh_out.radial_err >> h.oh_out.a_err;
            if (is.fail())
                return errf(SAD_SL_ERR_ARGUMENT, err, errlen,
                            "orbit-hold snapshot truncated");
            h.oh_t = t;
            return SAD_SL_OK;
        }

        case SAD_SL_BLOCK_ESTIMATOR: {
            if (version != 4 || blob_tag != "sad_sl_est")
                return errf(SAD_SL_ERR_ARGUMENT, err, errlen,
                            "state blob is not a SAD estimator snapshot (v3)");
            if (h.est_use_qraukf) {
                if (!(is >> tag) || tag != "qraukf")
                    return errf(SAD_SL_ERR_ARGUMENT, err, errlen,
                                "malformed estimator snapshot (qraukf)");
                for (int i = 0; i < 4; ++i) is >> h.qraukf_state.q[i];
                for (int i = 0; i < 3; ++i) is >> h.qraukf_state.bias[i];
                for (int i = 0; i < 3; ++i) is >> h.qraukf_state.st_bias[0][i];
                for (int i = 0; i < 3; ++i) is >> h.qraukf_state.st_bias[1][i];
                for (int r = 0; r < sad::kQraUkfN; ++r)
                    for (int k = 0; k < sad::kQraUkfN; ++k)
                        is >> h.qraukf_state.P(r, k);
                int init = 0, have_prev = 0;
                is >> init >> h.qraukf_state.measurements_used
                   >> h.qraukf_state.measurements_rejected >> h.qraukf_state.reject_streak
                   >> h.qraukf_state.coast_steps >> h.qraukf_state.q_factor;
                for (int i = 0; i < 3; ++i) is >> h.qraukf_state.r_diag[i];
                for (int i = 0; i < 3; ++i) is >> h.qraukf_state.omega_prev[i];
                is >> have_prev;
                for (int i = 0; i < 3; ++i) is >> h.qraukf_state.omega_nom[i];
                if (is.fail())
                    return errf(SAD_SL_ERR_ARGUMENT, err, errlen,
                                "estimator snapshot truncated (qraukf)");
                h.qraukf_state.initialized = (init != 0);
                h.qraukf_state.have_prev   = (have_prev != 0);
                if (!(is >> tag) || tag != "omega")
                    return errf(SAD_SL_ERR_ARGUMENT, err, errlen,
                                "malformed estimator snapshot (omega)");
                for (int i = 0; i < 3; ++i) is >> h.qraukf_out.omega_hat[i];
                if (is.fail())
                    return errf(SAD_SL_ERR_ARGUMENT, err, errlen,
                                "estimator snapshot truncated (omega)");
            } else {
                if (!(is >> tag) || tag != "ukf")
                    return errf(SAD_SL_ERR_ARGUMENT, err, errlen,
                                "malformed estimator snapshot (ukf)");
                for (int i = 0; i < 4; ++i) is >> h.est_state.q[i];
                for (int i = 0; i < 3; ++i) is >> h.est_state.bias[i];
                for (int r = 0; r < 6; ++r)
                    for (int k = 0; k < 6; ++k) is >> h.est_state.P(r, k);
                int init = 0, have_prev = 0;
                is >> init >> h.est_state.measurements_used
                   >> h.est_state.measurements_rejected >> h.est_state.reject_streak;
                for (int i = 0; i < 3; ++i) is >> h.est_state.omega_prev[i];
                is >> have_prev;
                for (int i = 0; i < 3; ++i) is >> h.est_state.omega_nom[i];
                if (is.fail())
                    return errf(SAD_SL_ERR_ARGUMENT, err, errlen,
                                "estimator snapshot truncated (ukf)");
                h.est_state.initialized = (init != 0);
                h.est_state.have_prev   = (have_prev != 0);
                if (!(is >> tag) || tag != "omega")
                    return errf(SAD_SL_ERR_ARGUMENT, err, errlen,
                                "malformed estimator snapshot (omega)");
                for (int i = 0; i < 3; ++i) is >> h.est_out.omega_hat[i];
                if (is.fail())
                    return errf(SAD_SL_ERR_ARGUMENT, err, errlen,
                                "estimator snapshot truncated (omega)");
            }
            // the published estimate is a copy of the primary while the bank
            // is off; re-sync it so the first output after a restore matches
            if (h.est_use_qraukf) {
                h.pub_q = h.qraukf_state.q;
                h.pub_bias = h.qraukf_state.bias;
                h.pub_omega = h.qraukf_out.omega_hat;
                h.pub_init = h.qraukf_state.initialized;
            } else {
                h.pub_q = h.est_state.q;
                h.pub_bias = h.est_state.bias;
                h.pub_omega = h.est_out.omega_hat;
                h.pub_init = h.est_state.initialized;
            }
            h.pub_member = 0;
            h.est_t = t;
            return SAD_SL_OK;
        }

        case SAD_SL_BLOCK_IMU: {
            if (version != 2 || blob_tag != "sad_sl_imu")
                return errf(SAD_SL_ERR_ARGUMENT, err, errlen,
                            "state blob is not a SAD IMU snapshot (v2)");
            int model = 0;
            if (!(is >> tag >> model) || tag != "model")
                return errf(SAD_SL_ERR_ARGUMENT, err, errlen,
                            "malformed IMU snapshot (model)");
            if (model != h.imu_model)
                return errf(SAD_SL_ERR_STATE, err, errlen,
                            "IMU snapshot is for imu_model %d but the block runs "
                            "imu_model %d", model, h.imu_model);
            if (!(is >> tag) || tag != "bias")
                return errf(SAD_SL_ERR_ARGUMENT, err, errlen,
                            "malformed IMU snapshot (bias)");
            Vec3& b = (h.imu_model == 1) ? h.safran_state.bias : h.imu_state.bias;
            for (int i = 0; i < 3; ++i) is >> b[i];
            if (!(is >> tag) || tag != "b0")
                return errf(SAD_SL_ERR_ARGUMENT, err, errlen,
                            "malformed IMU snapshot (b0)");
            for (int i = 0; i < 3; ++i) is >> h.safran_state.b0[i];
            if (!(is >> tag) || tag != "ga")
                return errf(SAD_SL_ERR_ARGUMENT, err, errlen,
                            "malformed IMU snapshot (ga)");
            for (int r = 0; r < 3; ++r)
                for (int k = 0; k < 3; ++k) is >> h.safran_state.GA(r, k);
            if (!(is >> tag) || tag != "rng")
                return errf(SAD_SL_ERR_ARGUMENT, err, errlen,
                            "malformed IMU snapshot (rng)");
            if (h.imu_model == 1) is >> h.safran_state.rng;
            else                  is >> h.imu_state.rng;
            if (!(is >> tag) || tag != "omega")
                return errf(SAD_SL_ERR_ARGUMENT, err, errlen,
                            "malformed IMU snapshot (omega)");
            Vec3& w = (h.imu_model == 1) ? h.safran_out.omega_meas : h.imu_out.omega_meas;
            for (int i = 0; i < 3; ++i) is >> w[i];
            if (is.fail())
                return errf(SAD_SL_ERR_ARGUMENT, err, errlen,
                            "IMU snapshot truncated");
            h.imu_t = t;
            return SAD_SL_OK;
        }

        case SAD_SL_BLOCK_SUN: {
            if (version != 1 || blob_tag != "sad_sl_sun")
                return errf(SAD_SL_ERR_ARGUMENT, err, errlen, "state blob is not a SAD sun snapshot");
            if (!(is >> tag) || tag != "state")
                return errf(SAD_SL_ERR_ARGUMENT, err, errlen, "malformed sun snapshot (state)");
            for (int i = 0; i < 3; ++i) is >> h.sun_out.sun_n[i];
            for (int i = 0; i < 4; ++i) is >> h.sun_out.q_sun_pointing[i];
            if (is.fail())
                return errf(SAD_SL_ERR_ARGUMENT, err, errlen, "sun snapshot truncated");
            h.sun_t = t;
            return SAD_SL_OK;
        }

        case SAD_SL_BLOCK_CONTROLLER_DETUMBLE:
        case SAD_SL_BLOCK_CONTROLLER_POINTING: {
            if (version != 1 || blob_tag != kind_name(h.kind) || !(is >> tag) || tag != "state")
                return errf(SAD_SL_ERR_ARGUMENT, err, errlen, "invalid Lab 10 controller snapshot");
            double out[SAD_SL_LPT_Y_COUNT];
            const int n = kind_output_width(h.kind);
            for (int i = 0; i < n; ++i) is >> out[i];
            if (is.fail())
                return errf(SAD_SL_ERR_ARGUMENT, err, errlen, "Lab 10 controller snapshot truncated");
            std::copy_n(out, n, h.lab_out);
            h.lab_t = t;
            return SAD_SL_OK;
        }

        case SAD_SL_BLOCK_QUAT_ERR: {
            if (version != 1 || blob_tag != "sad_sl_quaterr")
                return errf(SAD_SL_ERR_ARGUMENT, err, errlen,
                            "state blob is not a SAD quaternion-error snapshot");
            if (!(is >> tag) || tag != "state")
                return errf(SAD_SL_ERR_ARGUMENT, err, errlen,
                            "malformed quaternion-error snapshot (state)");
            for (int i = 0; i < 3; ++i) is >> h.qe_out[i];
            if (is.fail())
                return errf(SAD_SL_ERR_ARGUMENT, err, errlen,
                            "quaternion-error snapshot truncated");
            h.qe_t = t;
            return SAD_SL_OK;
        }

        default:
            return errf(SAD_SL_ERR_ARGUMENT, err, errlen, "unknown block kind %d", h.kind);
    }
}

// ---------------------------------------------------------------------------
// Binary codec.  snapshot_kind() is the exact counterpart of save_kind() and
// apply_kind() of restore_kind(): every field that the text path writes and
// reads appears here, in the same order, with the same post-restore recompute
// for the thruster.  No allocation, no formatting.
// ---------------------------------------------------------------------------
void snapshot_kind(const sad_sl_handle& h, BinSnapshot& s) {
    s = BinSnapshot();
    s.kind = h.kind;
    switch (h.kind) {
        case SAD_SL_BLOCK_THRUSTER:
            s.t = h.thr_t;
            s.dt = h.dt;
            s.fuel = h.thr_state.fuel_used;
            for (int i = 0; i < kMaxThr; ++i) s.last[static_cast<std::size_t>(i)] =
                h.thr_last[static_cast<std::size_t>(i)];
            for (int i = 0; i < kMaxThr; ++i) s.on_time[static_cast<std::size_t>(i)] =
                h.thr_state.on_time_accum[static_cast<std::size_t>(i)];
            break;

        case SAD_SL_BLOCK_STARTRACKER:
            s.t = h.st_t;
            s.dt = h.dt;
            s.st_valid = h.st_out.valid ? 1 : 0;
            for (int i = 0; i < 4; ++i) s.st_q_meas[i] = h.st_out.q_meas[i];
            s.rng = h.st_state.rng;
            break;

        case SAD_SL_BLOCK_CONTROLLER:
            s.t = h.pd_t;
            s.dt = h.dt;
            s.pd_mode = static_cast<int>(h.pd_state.mode);
            for (int i = 0; i < 3; ++i) s.integral[i] = h.pd_state.integral[i];
            for (int i = 0; i < 3; ++i) s.torque[i] = h.pd_out.torque_b[i];
            break;

        case SAD_SL_BLOCK_SEQUENCER:
            s.t = h.seq_t;
            s.dt = h.dt;
            s.phase = static_cast<int>(h.seq_state.phase);
            s.phase_time = h.seq_state.phase_time;
            for (int i = 0; i < 4; ++i) s.q_target[i] = h.seq_state.q_target[i];
            for (int i = 0; i < 4; ++i) s.q_slew[i] = h.seq_state.q_slew[i];
            for (int i = 0; i < 4; ++i) s.q_desired[i] = h.seq_out.q_desired[i];
            s.ctrl_mode = static_cast<int>(h.seq_out.ctrl_mode);
            s.phase_out = static_cast<int>(h.seq_out.phase);
            break;

        case SAD_SL_BLOCK_SUN:
            s.t = h.sun_t;
            s.dt = h.dt;
            for (int i = 0; i < 3; ++i) s.sun_n[i] = h.sun_out.sun_n[i];
            for (int i = 0; i < 4; ++i) s.q_sun[i] = h.sun_out.q_sun_pointing[i];
            break;

        case SAD_SL_BLOCK_CONTROLLER_DETUMBLE:
        case SAD_SL_BLOCK_CONTROLLER_POINTING:
            s.t = h.lab_t;
            s.dt = h.dt;
            std::copy_n(h.lab_out, kind_output_width(h.kind), s.lab_out);
            break;

        case SAD_SL_BLOCK_QUAT_ERR:
            s.t = h.qe_t;
            s.dt = h.dt;
            for (int i = 0; i < 3; ++i) s.qe_out[i] = h.qe_out[i];
            break;

        case SAD_SL_BLOCK_ORBIT_HOLD:
            s.t = h.oh_t;
            s.dt = h.dt;
            for (int i = 0; i < 3; ++i) s.oh_f_b[i] = h.oh_force_b[i];
            s.oh_rad_err = h.oh_out.radial_err;
            s.oh_a_err = h.oh_out.a_err;
            break;

        case SAD_SL_BLOCK_ESTIMATOR:
            s.t = h.est_t;
            s.dt = h.dt;
            if (h.est_use_qraukf) {
                s.est_initialized = h.qraukf_state.initialized ? 1 : 0;
                for (int i = 0; i < 4; ++i) s.est_q[i] = h.qraukf_state.q[i];
                for (int i = 0; i < 3; ++i) s.est_bias[i] = h.qraukf_state.bias[i];
                for (int i = 0; i < 3; ++i) s.est_st_bias[i] = h.qraukf_state.st_bias[0][i];
                for (int i = 0; i < 3; ++i) s.est_st_bias2[i] = h.qraukf_state.st_bias[1][i];
                for (int r = 0; r < sad::kQraUkfN; ++r)
                    for (int k = 0; k < sad::kQraUkfN; ++k)
                        s.est_P[sad::kQraUkfN * r + k] = h.qraukf_state.P(r, k);
                s.est_have_prev = h.qraukf_state.have_prev ? 1 : 0;
                for (int i = 0; i < 3; ++i) s.est_omega_prev[i] = h.qraukf_state.omega_prev[i];
                for (int i = 0; i < 3; ++i) s.est_omega_nom[i] = h.qraukf_state.omega_nom[i];
                s.est_used = h.qraukf_state.measurements_used;
                s.est_rejected = h.qraukf_state.measurements_rejected;
                s.est_streak = h.qraukf_state.reject_streak;
                s.est_coast_steps = h.qraukf_state.coast_steps;
                s.est_q_factor = h.qraukf_state.q_factor;
                for (int i = 0; i < 3; ++i) s.est_r_diag[i] = h.qraukf_state.r_diag[i];
                for (int i = 0; i < 3; ++i) s.est_omega_hat[i] = h.qraukf_out.omega_hat[i];
            } else {
                s.est_initialized = h.est_state.initialized ? 1 : 0;
                for (int i = 0; i < 4; ++i) s.est_q[i] = h.est_state.q[i];
                for (int i = 0; i < 3; ++i) s.est_bias[i] = h.est_state.bias[i];
                for (int r = 0; r < 6; ++r)
                    for (int k = 0; k < 6; ++k) s.est_P[6 * r + k] = h.est_state.P(r, k);
                s.est_have_prev = h.est_state.have_prev ? 1 : 0;
                for (int i = 0; i < 3; ++i) s.est_omega_prev[i] = h.est_state.omega_prev[i];
                for (int i = 0; i < 3; ++i) s.est_omega_nom[i] = h.est_state.omega_nom[i];
                s.est_used = h.est_state.measurements_used;
                s.est_rejected = h.est_state.measurements_rejected;
                s.est_streak = h.est_state.reject_streak;
                for (int i = 0; i < 3; ++i) s.est_omega_hat[i] = h.est_out.omega_hat[i];
            }
            break;

        case SAD_SL_BLOCK_IMU:
            s.t = h.imu_t;
            s.dt = h.dt;
            s.imu_model = h.imu_model;
            if (h.imu_model == 1) {
                for (int i = 0; i < 3; ++i) s.imu_bias[i] = h.safran_state.bias[i];
                for (int i = 0; i < 3; ++i) s.imu_omega[i] = h.safran_out.omega_meas[i];
                s.imu_rng = h.safran_state.rng;
            } else {
                for (int i = 0; i < 3; ++i) s.imu_bias[i] = h.imu_state.bias[i];
                for (int i = 0; i < 3; ++i) s.imu_omega[i] = h.imu_out.omega_meas[i];
                s.imu_rng = h.imu_state.rng;
            }
            break;

        default:
            break;   /* not a feedthrough kind; eval/commit never gets here */
    }
}

int apply_kind(sad_sl_handle& h, const BinSnapshot& s, char* err, std::size_t errlen) {
    if (s.kind != h.kind)
        return errf(SAD_SL_ERR_ARGUMENT, err, errlen,
                    "binary snapshot is for kind %d but the block is kind %d",
                    s.kind, h.kind);
    if (s.dt != h.dt)
        return errf(SAD_SL_ERR_STATE, err, errlen,
                    "binary snapshot was produced with dt = %.17g s but the block "
                    "runs at %.17g s", s.dt, h.dt);

    switch (h.kind) {
        case SAD_SL_BLOCK_THRUSTER:
            h.thr_t = s.t;
            h.thr_state.fuel_used = s.fuel;
            for (int i = 0; i < kMaxThr; ++i) h.thr_last[static_cast<std::size_t>(i)] =
                s.last[static_cast<std::size_t>(i)];
            for (int i = 0; i < kMaxThr; ++i) h.thr_state.on_time_accum[static_cast<std::size_t>(i)] =
                s.on_time[static_cast<std::size_t>(i)];
            /* Same recompute as restore_kind(): the first output after a resume
             * is the one the text blob produces. */
            h.thr_in.dt = h.dt;
            for (int i = 0; i < h.thr_params.n; ++i)
                h.thr_in.u[static_cast<std::size_t>(i)] = h.thr_last[static_cast<std::size_t>(i)];
            if (h.thr_mode == 1) {
                h.thr_out = sad::ThrusterOutput();
            } else {
                sad::thruster_step(h.thr_in, h.thr_state, h.thr_out, 0.0);
            }
            return SAD_SL_OK;

        case SAD_SL_BLOCK_STARTRACKER:
            h.st_t = s.t;
            h.st_out.valid = (s.st_valid != 0);
            for (int i = 0; i < 4; ++i) h.st_out.q_meas[i] = s.st_q_meas[i];
            h.st_state.rng = s.rng;
            return SAD_SL_OK;

        case SAD_SL_BLOCK_CONTROLLER:
            h.pd_t = s.t;
            h.pd_state.mode = static_cast<sad::CtrlMode>(s.pd_mode);
            for (int i = 0; i < 3; ++i) h.pd_state.integral[i] = s.integral[i];
            for (int i = 0; i < 3; ++i) h.pd_out.torque_b[i] = s.torque[i];
            return SAD_SL_OK;

        case SAD_SL_BLOCK_SEQUENCER:
            h.seq_t = s.t;
            h.seq_state.phase = static_cast<sad::MissionPhase>(s.phase);
            h.seq_state.phase_time = s.phase_time;
            for (int i = 0; i < 4; ++i) h.seq_state.q_target[i] = s.q_target[i];
            for (int i = 0; i < 4; ++i) h.seq_state.q_slew[i] = s.q_slew[i];
            for (int i = 0; i < 4; ++i) h.seq_out.q_desired[i] = s.q_desired[i];
            h.seq_out.ctrl_mode = static_cast<sad::CtrlMode>(s.ctrl_mode);
            h.seq_out.phase = static_cast<sad::MissionPhase>(s.phase_out);
            return SAD_SL_OK;

        case SAD_SL_BLOCK_SUN:
            h.sun_t = s.t;
            for (int i = 0; i < 3; ++i) h.sun_out.sun_n[i] = s.sun_n[i];
            for (int i = 0; i < 4; ++i) h.sun_out.q_sun_pointing[i] = s.q_sun[i];
            return SAD_SL_OK;

        case SAD_SL_BLOCK_CONTROLLER_DETUMBLE:
        case SAD_SL_BLOCK_CONTROLLER_POINTING:
            h.lab_t = s.t;
            std::copy_n(s.lab_out, kind_output_width(h.kind), h.lab_out);
            return SAD_SL_OK;

        case SAD_SL_BLOCK_QUAT_ERR:
            h.qe_t = s.t;
            for (int i = 0; i < 3; ++i) h.qe_out[i] = s.qe_out[i];
            return SAD_SL_OK;

        case SAD_SL_BLOCK_ORBIT_HOLD:
            h.oh_t = s.t;
            for (int i = 0; i < 3; ++i) h.oh_force_b[i] = s.oh_f_b[i];
            h.oh_out.radial_err = s.oh_rad_err;
            h.oh_out.a_err = s.oh_a_err;
            return SAD_SL_OK;

        case SAD_SL_BLOCK_ESTIMATOR:
            h.est_t = s.t;
            if (h.est_use_qraukf) {
                h.qraukf_state.initialized = (s.est_initialized != 0);
                for (int i = 0; i < 4; ++i) h.qraukf_state.q[i] = s.est_q[i];
                for (int i = 0; i < 3; ++i) h.qraukf_state.bias[i] = s.est_bias[i];
                for (int i = 0; i < 3; ++i) h.qraukf_state.st_bias[0][i] = s.est_st_bias[i];
                for (int i = 0; i < 3; ++i) h.qraukf_state.st_bias[1][i] = s.est_st_bias2[i];
                for (int r = 0; r < sad::kQraUkfN; ++r)
                    for (int k = 0; k < sad::kQraUkfN; ++k)
                        h.qraukf_state.P(r, k) = s.est_P[sad::kQraUkfN * r + k];
                h.qraukf_state.have_prev = (s.est_have_prev != 0);
                for (int i = 0; i < 3; ++i) h.qraukf_state.omega_prev[i] = s.est_omega_prev[i];
                for (int i = 0; i < 3; ++i) h.qraukf_state.omega_nom[i] = s.est_omega_nom[i];
                h.qraukf_state.measurements_used = s.est_used;
                h.qraukf_state.measurements_rejected = s.est_rejected;
                h.qraukf_state.reject_streak = s.est_streak;
                h.qraukf_state.coast_steps = s.est_coast_steps;
                h.qraukf_state.q_factor = s.est_q_factor;
                for (int i = 0; i < 3; ++i) h.qraukf_state.r_diag[i] = s.est_r_diag[i];
                for (int i = 0; i < 3; ++i) h.qraukf_out.omega_hat[i] = s.est_omega_hat[i];
            } else {
                h.est_state.initialized = (s.est_initialized != 0);
                for (int i = 0; i < 4; ++i) h.est_state.q[i] = s.est_q[i];
                for (int i = 0; i < 3; ++i) h.est_state.bias[i] = s.est_bias[i];
                for (int r = 0; r < 6; ++r)
                    for (int k = 0; k < 6; ++k) h.est_state.P(r, k) = s.est_P[6 * r + k];
                h.est_state.have_prev = (s.est_have_prev != 0);
                for (int i = 0; i < 3; ++i) h.est_state.omega_prev[i] = s.est_omega_prev[i];
                for (int i = 0; i < 3; ++i) h.est_state.omega_nom[i] = s.est_omega_nom[i];
                h.est_state.measurements_used = s.est_used;
                h.est_state.measurements_rejected = s.est_rejected;
                h.est_state.reject_streak = s.est_streak;
                for (int i = 0; i < 3; ++i) h.est_out.omega_hat[i] = s.est_omega_hat[i];
            }
            return SAD_SL_OK;

        case SAD_SL_BLOCK_IMU:
            if (s.imu_model != h.imu_model)
                return errf(SAD_SL_ERR_STATE, err, errlen,
                            "binary snapshot is for imu_model %d but the block runs "
                            "imu_model %d", s.imu_model, h.imu_model);
            h.imu_t = s.t;
            if (h.imu_model == 1) {
                for (int i = 0; i < 3; ++i) h.safran_state.bias[i] = s.imu_bias[i];
                for (int i = 0; i < 3; ++i) h.safran_out.omega_meas[i] = s.imu_omega[i];
                h.safran_state.rng = s.imu_rng;
            } else {
                for (int i = 0; i < 3; ++i) h.imu_state.bias[i] = s.imu_bias[i];
                for (int i = 0; i < 3; ++i) h.imu_out.omega_meas[i] = s.imu_omega[i];
                h.imu_state.rng = s.imu_rng;
            }
            return SAD_SL_OK;

        default:
            return errf(SAD_SL_ERR_ARGUMENT, err, errlen,
                        "binary codec does not apply to kind %d", h.kind);
    }
}

} // namespace

extern "C" sad_sl_handle* sad_sl_create(void) {
    return new (std::nothrow) sad_sl_handle();
}

extern "C" void sad_sl_destroy(sad_sl_handle* h) { delete h; }

extern "C" int sad_sl_init(sad_sl_handle* h, const sad_sl_config* cfg, char* err,
                           std::size_t errlen) {
    if (h == nullptr) return errf(SAD_SL_ERR_ARGUMENT, err, errlen, "handle is NULL");
    if (cfg == nullptr) return errf(SAD_SL_ERR_ARGUMENT, err, errlen, "cfg is NULL");

    h->configured = false;

    const int rc = check_config(*cfg, err, errlen);
    if (rc != SAD_SL_OK) return rc;

    try {
        init_kind(*h, *cfg);
    } catch (const std::bad_alloc&) {
        return errf(SAD_SL_ERR_INTERNAL, err, errlen,
                    "out of memory while initialising the SAD block");
    } catch (const std::invalid_argument& e) {
        // check_config() should have caught this; if the kernel disagrees, its
        // message is the more specific one and must win.
        return errf(SAD_SL_ERR_CONFIG, err, errlen, "%s", e.what());
    } catch (const std::exception& e) {
        return errf(SAD_SL_ERR_INTERNAL, err, errlen,
                    "unexpected failure while initialising: %s", e.what());
    } catch (...) {
        return errf(SAD_SL_ERR_INTERNAL, err, errlen,
                    "unexpected non-standard exception while initialising");
    }

    h->kind = cfg->block_kind;
    h->dt = cfg->dt;
    h->configured = true;
    h->has_pending = false;
    h->pending.clear();
    h->publish();
    return ok(err, errlen);
}

extern "C" int sad_sl_reset(sad_sl_handle* h, char* err, std::size_t errlen) {
    if (h == nullptr) return errf(SAD_SL_ERR_ARGUMENT, err, errlen, "handle is NULL");
    if (!h->configured)
        return errf(SAD_SL_ERR_STATE, err, errlen,
                    "sad_sl_reset called before a successful sad_sl_init");

    try {
        reset_kind(*h);
    } catch (const std::bad_alloc&) {
        return errf(SAD_SL_ERR_INTERNAL, err, errlen, "out of memory while resetting");
    } catch (const std::exception& e) {
        return errf(SAD_SL_ERR_INTERNAL, err, errlen, "reset failed: %s", e.what());
    } catch (...) {
        return errf(SAD_SL_ERR_INTERNAL, err, errlen, "reset failed");
    }

    h->publish();
    h->has_pending = false;
    h->pending.clear();
    return ok(err, errlen);
}

extern "C" int sad_sl_step(sad_sl_handle* h, const double* u, double* y, char* err,
                           std::size_t errlen) {
    if (h == nullptr) return errf(SAD_SL_ERR_ARGUMENT, err, errlen, "handle is NULL");
    if (!h->configured)
        return errf(SAD_SL_ERR_STATE, err, errlen,
                    "sad_sl_step called before a successful sad_sl_init");
    if (u == nullptr)
        return errf(SAD_SL_ERR_ARGUMENT, err, errlen,
                    "input vector is NULL (this block kind has %d inputs)",
                    kind_input_width(h->kind));

    try {
        const int rc = step_kind(*h, u, err, errlen);
        if (rc != SAD_SL_OK) return rc;
    } catch (const std::bad_alloc&) {
        return errf(SAD_SL_ERR_INTERNAL, err, errlen, "out of memory during a step");
    } catch (const std::exception& e) {
        return errf(SAD_SL_ERR_INTERNAL, err, errlen, "step failed: %s", e.what());
    } catch (...) {
        return errf(SAD_SL_ERR_INTERNAL, err, errlen, "step failed");
    }

    h->publish();
    h->has_pending = false;
    if (y != nullptr) {
        const int n = kind_output_width(h->kind);
        for (int i = 0; i < n; ++i) y[i] = h->y[i];
    }
    return ok(err, errlen);
}

extern "C" int sad_sl_last_output(const sad_sl_handle* h, double* y) {
    if (h == nullptr || y == nullptr) return SAD_SL_ERR_ARGUMENT;
    if (!h->configured) return SAD_SL_ERR_STATE;
    const int n = kind_output_width(h->kind);
    for (int i = 0; i < n; ++i) y[i] = h->y[i];
    return SAD_SL_OK;
}

extern "C" int sad_sl_kind_feedthrough(int kind) {
    switch (kind) {
        case SAD_SL_BLOCK_THRUSTER:
        case SAD_SL_BLOCK_STARTRACKER:
        case SAD_SL_BLOCK_CONTROLLER:
        case SAD_SL_BLOCK_SEQUENCER:
        case SAD_SL_BLOCK_SUN:
        case SAD_SL_BLOCK_ORBIT_HOLD:
        case SAD_SL_BLOCK_ESTIMATOR:
        case SAD_SL_BLOCK_CONTROLLER_DETUMBLE:
        case SAD_SL_BLOCK_CONTROLLER_POINTING:
        case SAD_SL_BLOCK_QUAT_ERR:
        case SAD_SL_BLOCK_IMU:
            return 1;
        default:
            return 0;
    }
}

extern "C" int sad_sl_set_codec(sad_sl_handle* h, int mode) {
    if (h == nullptr) return SAD_SL_ERR_ARGUMENT;
    if (mode != 0 && mode != 1) return SAD_SL_ERR_ARGUMENT;
    if (h->has_pending) return SAD_SL_ERR_STATE;
    h->codec = mode;
    return SAD_SL_OK;
}

// Evaluate a component without committing the step.  The component state is
// advanced on a scratch copy and rolled back through the state codec, so the
// rollback uses exactly the values SimState would restore.
extern "C" int sad_sl_eval(sad_sl_handle* h, const double* u, double* y, char* err,
                           std::size_t errlen) {
    if (h == nullptr) return errf(SAD_SL_ERR_ARGUMENT, err, errlen, "handle is NULL");
    if (!h->configured)
        return errf(SAD_SL_ERR_STATE, err, errlen,
                    "sad_sl_eval called before a successful sad_sl_init");
    if (u == nullptr)
        return errf(SAD_SL_ERR_ARGUMENT, err, errlen, "input vector is NULL");
    if (!sad_sl_kind_feedthrough(h->kind))
        return errf(SAD_SL_ERR_STATE, err, errlen,
                    "%s publishes its state; sad_sl_eval applies only to the "
                    "feedthrough kinds (see sad_sl_kind_feedthrough())",
                    kind_name(h->kind));

    try {
        if (h->codec == 1) {
            snapshot_kind(*h, h->snap_before);
            const int rc = step_kind(*h, u, err, errlen);
            if (rc != SAD_SL_OK) {
                char ignored[SAD_SL_ERR_LEN];
                apply_kind(*h, h->snap_before, ignored, sizeof ignored);
                h->has_pending = false;
                return rc;
            }

            h->publish();
            if (y != nullptr) {
                const int n = kind_output_width(h->kind);
                for (int i = 0; i < n; ++i) y[i] = h->y[i];
            }
            snapshot_kind(*h, h->snap_pending);
            h->has_pending = true;

            char ignored[SAD_SL_ERR_LEN];
            const int rb = apply_kind(*h, h->snap_before, ignored, sizeof ignored);
            if (rb != SAD_SL_OK) {
                h->has_pending = false;
                return errf(SAD_SL_ERR_INTERNAL, err, errlen,
                            "feedthrough evaluation could not be rolled back: %s",
                            ignored);
            }
            return ok(err, errlen);
        }

        const std::string before = save_kind(*h);
        const int rc = step_kind(*h, u, err, errlen);
        if (rc != SAD_SL_OK) {
            char ignored[SAD_SL_ERR_LEN];
            restore_kind(*h, before.c_str(), ignored, sizeof ignored);
            h->has_pending = false;
            return rc;
        }

        h->publish();
        if (y != nullptr) {
            const int n = kind_output_width(h->kind);
            for (int i = 0; i < n; ++i) y[i] = h->y[i];
        }
        h->pending = save_kind(*h);
        h->has_pending = true;

        char ignored[SAD_SL_ERR_LEN];
        const int rb = restore_kind(*h, before.c_str(), ignored, sizeof ignored);
        if (rb != SAD_SL_OK) {
            h->has_pending = false;
            return errf(SAD_SL_ERR_INTERNAL, err, errlen,
                        "feedthrough evaluation could not be rolled back: %s",
                        ignored);
        }
        return ok(err, errlen);
    } catch (const std::bad_alloc&) {
        h->has_pending = false;
        return errf(SAD_SL_ERR_INTERNAL, err, errlen,
                    "out of memory during a feedthrough evaluation");
    } catch (const std::exception& e) {
        h->has_pending = false;
        return errf(SAD_SL_ERR_INTERNAL, err, errlen,
                    "feedthrough evaluation failed: %s", e.what());
    } catch (...) {
        h->has_pending = false;
        return errf(SAD_SL_ERR_INTERNAL, err, errlen,
                    "feedthrough evaluation failed");
    }
}

extern "C" int sad_sl_commit(sad_sl_handle* h, char* err, std::size_t errlen) {
    if (h == nullptr) return errf(SAD_SL_ERR_ARGUMENT, err, errlen, "handle is NULL");
    if (!h->configured)
        return errf(SAD_SL_ERR_STATE, err, errlen,
                    "sad_sl_commit called before a successful sad_sl_init");
    if (!h->has_pending)
        return errf(SAD_SL_ERR_STATE, err, errlen,
                    "sad_sl_commit called without a preceding sad_sl_eval");

    try {
        if (h->codec == 1) {
            const int rc = apply_kind(*h, h->snap_pending, err, errlen);
            h->has_pending = false;
            if (rc != SAD_SL_OK) return rc;
            h->publish();
            return ok(err, errlen);
        }

        const int rc = restore_kind(*h, h->pending.c_str(), err, errlen);
        h->has_pending = false;
        if (rc != SAD_SL_OK) return rc;
        h->publish();
        return ok(err, errlen);
    } catch (const std::bad_alloc&) {
        return errf(SAD_SL_ERR_INTERNAL, err, errlen,
                    "out of memory while committing a feedthrough evaluation");
    } catch (const std::exception& e) {
        return errf(SAD_SL_ERR_INTERNAL, err, errlen,
                    "commit failed: %s", e.what());
    } catch (...) {
        return errf(SAD_SL_ERR_INTERNAL, err, errlen, "commit failed");
    }
}

// ---------------------------------------------------------------------------
// State serialisation
// ---------------------------------------------------------------------------
extern "C" int sad_sl_save(const sad_sl_handle* h, char* buf, std::size_t* len) {
    if (h == nullptr || len == nullptr) return SAD_SL_ERR_ARGUMENT;
    if (!h->configured) return SAD_SL_ERR_STATE;
    // A bank carries three extra filter states; the component snapshot format
    // does not hold them yet, so refuse rather than write a lossy blob.
    if (h->kind == SAD_SL_BLOCK_ESTIMATOR && h->bank.n_extra > 0)
        return SAD_SL_ERR_STATE;

    std::string blob;
    try {
        blob = save_kind(*h);
    } catch (const std::bad_alloc&) {
        return SAD_SL_ERR_INTERNAL;
    } catch (...) {
        return SAD_SL_ERR_INTERNAL;
    }

    const std::size_t need = blob.size() + 1;   // include the terminating NUL
    if (buf == nullptr) {
        *len = need;
        return SAD_SL_OK;
    }
    if (*len < need) {
        *len = need;
        return SAD_SL_ERR_ARGUMENT;
    }
    std::memcpy(buf, blob.c_str(), need);
    *len = need;
    return SAD_SL_OK;
}

extern "C" int sad_sl_restore(sad_sl_handle* h, const char* buf, char* err,
                              std::size_t errlen) {
    if (h == nullptr) return errf(SAD_SL_ERR_ARGUMENT, err, errlen, "handle is NULL");
    if (buf == nullptr) return errf(SAD_SL_ERR_ARGUMENT, err, errlen, "buffer is NULL");
    if (!h->configured)
        return errf(SAD_SL_ERR_STATE, err, errlen,
                    "sad_sl_restore called before a successful sad_sl_init");

    try {
        const int rc = restore_kind(*h, buf, err, errlen);
        if (rc != SAD_SL_OK) return rc;
    } catch (const std::bad_alloc&) {
        return errf(SAD_SL_ERR_INTERNAL, err, errlen, "out of memory during restore");
    } catch (const std::exception& e) {
        return errf(SAD_SL_ERR_INTERNAL, err, errlen, "restore failed: %s", e.what());
    } catch (...) {
        return errf(SAD_SL_ERR_INTERNAL, err, errlen, "restore failed");
    }

    h->publish();
    h->has_pending = false;
    return ok(err, errlen);
}
