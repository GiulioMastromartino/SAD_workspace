// sad_config_default.cpp — small MEX helper that returns the validated default
// configuration as a 1x1 MATLAB struct.
//
//   cfg = sad_config_default();
//   cfg.tau_max = 0.05;              % change only what you need
//   set_param(blk, 'Parameters', 'cfg');
//
// The struct field names are exactly the member names of `sad_sl_config`, so
// the S-function's field reader (and this function) cannot drift apart: both
// are checked by the compiler against the frozen header.
//
// Why a MEX and not a .m file with hard-coded numbers: the preset lives in
// `sad::default_scenario()`.  Copying it into MATLAB would create a second
// source of truth for the validated gains, which is exactly the class of bug
// this project is trying to remove.

#include "mex.h"

#include "sad_simulink_api.h"

#include <cstring>
#include <cstdio>

namespace {

void add_double(mxArray* m, const char* name, double v) {
    mxAddField(m, name);
    mxSetField(m, 0, name, mxCreateDoubleScalar(v));
}

void add_int(mxArray* m, const char* name, int v) {
    add_double(m, name, static_cast<double>(v));
}

void add_vec(mxArray* m, const char* name, const double* v, int n) {
    mxArray* a = mxCreateDoubleMatrix(1, n, mxREAL);
    std::memcpy(mxGetPr(a), v, static_cast<std::size_t>(n) * sizeof(double));
    mxAddField(m, name);
    mxSetField(m, 0, name, a);
}

void add_mat3(mxArray* m, const char* name, const double* rowmajor) {
    mxArray* a = mxCreateDoubleMatrix(3, 3, mxREAL);
    double* p = mxGetPr(a);           // column-major
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c) p[r + 3 * c] = rowmajor[3 * r + c];
    mxAddField(m, name);
    mxSetField(m, 0, name, a);
}

// n x 3 matrix from a row-major triplet array.
void add_mat_n3(mxArray* m, const char* name, const double* rowmajor, int n) {
    mxArray* a = mxCreateDoubleMatrix(n, 3, mxREAL);
    double* p = mxGetPr(a);           // column-major
    for (int r = 0; r < n; ++r)
        for (int c = 0; c < 3; ++c) p[r + n * c] = rowmajor[3 * r + c];
    mxAddField(m, name);
    mxSetField(m, 0, name, a);
}

} // namespace

void mexFunction(int nlhs, mxArray* plhs[], int nrhs, const mxArray* prhs[]) {
    (void)nrhs;
    (void)prhs;

    if (nlhs > 1)
        mexErrMsgIdAndTxt("sad:config:tooManyOutputs",
                          "sad_config_default returns one struct.");

    sad_sl_config cfg;
    sad_sl_config_default(&cfg);

    mxArray* m = mxCreateStructMatrix(1, 1, 0, NULL);

    add_int(m, "abi_version", cfg.abi_version);
    add_int(m, "block_kind", cfg.block_kind);
    add_double(m, "dt", cfg.dt);
    add_int(m, "max_steps", cfg.max_steps);

    add_double(m, "R_orbit", cfg.R_orbit);
    add_double(m, "mu", cfg.mu);

    add_double(m, "mass", cfg.mass);
    add_vec(m, "r0", cfg.r0, 3);
    add_vec(m, "v0", cfg.v0, 3);
    add_mat3(m, "inertia", cfg.inertia);
    add_vec(m, "q0", cfg.q0, 4);
    add_vec(m, "w0", cfg.w0, 3);
    add_int(m, "gravity_gradient", cfg.gravity_gradient);

    add_double(m, "K_det", cfg.K_det);
    add_double(m, "P_det", cfg.P_det);
    add_double(m, "Ki_det", cfg.Ki_det);
    add_double(m, "K_slew", cfg.K_slew);
    add_double(m, "P_slew", cfg.P_slew);
    add_double(m, "Ki_slew", cfg.Ki_slew);
    add_double(m, "K_track", cfg.K_track);
    add_double(m, "P_track", cfg.P_track);
    add_double(m, "Ki_track", cfg.Ki_track);
    add_vec(m, "nominal_inertia", cfg.nominal_inertia, 3);
    add_int(m, "implicit_pd", cfg.implicit_pd);
    add_int(m, "implicit_track_only", cfg.implicit_track_only);
    add_double(m, "tau_max", cfg.tau_max);

    /* Lab 10 controllers */
    add_vec(m, "lab_detumble_K", cfg.lab_detumble_K, 3);
    add_double(m, "lab_point_k1", cfg.lab_point_k1);
    add_double(m, "lab_point_k2", cfg.lab_point_k2);
    add_vec(m, "lab_point_inertia", cfg.lab_point_inertia, 3);

    add_double(m, "detumble_rate_tol", cfg.detumble_rate_tol);
    add_double(m, "detumble_time_min", cfg.detumble_time_min);
    add_double(m, "slew_angle_tol", cfg.slew_angle_tol);
    add_double(m, "slew_rate_tol", cfg.slew_rate_tol);
    add_vec(m, "q_slew", cfg.q_slew, 4);
    add_double(m, "t_settle_budget", cfg.t_settle_budget);
    add_double(m, "t_track", cfg.t_track);
    add_double(m, "t_timeout_extra", cfg.t_timeout_extra);

    add_int(m, "n_thr", cfg.n_thr);
    add_mat_n3(m, "thr_pos", cfg.thr_pos, cfg.n_thr);
    add_mat_n3(m, "thr_dir", cfg.thr_dir, cfg.n_thr);
    add_vec(m, "thr_tmax", cfg.thr_tmax, cfg.n_thr);
    add_double(m, "isp", cfg.isp);
    add_double(m, "g0", cfg.g0);
    add_int(m, "thruster_mode", cfg.thruster_mode);
    add_int(m, "cached_alloc", cfg.cached_alloc);

    add_double(m, "st_sigma", cfg.st_sigma);
    add_double(m, "st_rate_cap", cfg.st_rate_cap);
    add_double(m, "st_dropout", cfg.st_dropout);
    add_double(m, "st_acq_rate", cfg.st_acq_rate);
    add_double(m, "st_acq_rate_sigma", cfg.st_acq_rate_sigma);
    add_double(m, "st_failure_rate", cfg.st_failure_rate);
    add_double(m, "st_reacq_time", cfg.st_reacq_time);
    add_double(m, "st_reacq_time_sigma", cfg.st_reacq_time_sigma);
    add_double(m, "seed", static_cast<double>(cfg.seed));

    add_double(m, "disp_r_m", cfg.disp_r_m);
    add_double(m, "disp_v_mps", cfg.disp_v_mps);

    add_double(m, "sun_distance", cfg.sun_distance);
    add_double(m, "sun_year", cfg.sun_year);
    add_double(m, "sun_phase0", cfg.sun_phase0);
    add_vec(m, "sun_roll_ref", cfg.sun_roll_ref, 3);

    add_int(m, "settle_substeps", cfg.settle_substeps);
    add_int(m, "settle_ctrl_decim", cfg.settle_ctrl_decim);

    add_int(m, "orbit_hold", cfg.orbit_hold);
    add_double(m, "orbit_hold_deadband_m", cfg.orbit_hold_deadband_m);
    add_double(m, "orbit_hold_a_deadband_m", cfg.orbit_hold_a_deadband_m);
    add_double(m, "orbit_hold_k_a", cfg.orbit_hold_k_a);
    add_double(m, "orbit_hold_k_x", cfg.orbit_hold_k_x);
    add_double(m, "orbit_hold_k_xd", cfg.orbit_hold_k_xd);
    add_double(m, "orbit_hold_max_accel", cfg.orbit_hold_max_accel);

    add_int(m, "att_ukf", cfg.att_ukf);
    add_int(m, "est_track_only", cfg.est_track_only);
    add_double(m, "ukf_alpha", cfg.ukf_alpha);
    add_double(m, "ukf_beta", cfg.ukf_beta);
    add_double(m, "ukf_kappa", cfg.ukf_kappa);
    add_double(m, "ukf_gamma", cfg.ukf_gamma);
    add_double(m, "ukf_q_obs", cfg.ukf_q_obs);
    add_double(m, "ukf_q_gyro", cfg.ukf_q_gyro);
    add_double(m, "ukf_q_bias", cfg.ukf_q_bias);
    add_double(m, "ukf_p0_att", cfg.ukf_p0_att);
    add_double(m, "ukf_p0_bias", cfg.ukf_p0_bias);
    add_double(m, "ukf_gate_sigma", cfg.ukf_gate_sigma);
    add_double(m, "ukf_gate_bias_sigma", cfg.ukf_gate_bias_sigma);

    /* ABI 6 capabilities */
    add_int(m, "imu_model", cfg.imu_model);
    add_int(m, "star_tracker_model", cfg.star_tracker_model);
    add_int(m, "point_mode", cfg.point_mode);
    add_int(m, "earth_pointing_zenith", cfg.earth_pointing_zenith);
    add_double(m, "earth_target_lon_deg", cfg.earth_target_lon_deg);
    add_double(m, "earth_target_lat_deg", cfg.earth_target_lat_deg);
    add_int(m, "qraukf", cfg.qraukf);
    add_double(m, "qraukf_alpha", cfg.qraukf_alpha);
    add_double(m, "qraukf_beta", cfg.qraukf_beta);
    add_double(m, "qraukf_kappa", cfg.qraukf_kappa);
    add_double(m, "qraukf_gamma", cfg.qraukf_gamma);
    add_double(m, "qraukf_q_obs", cfg.qraukf_q_obs);
    add_double(m, "qraukf_q_gyro", cfg.qraukf_q_gyro);
    add_double(m, "qraukf_q_bias", cfg.qraukf_q_bias);
    add_double(m, "qraukf_p0_att", cfg.qraukf_p0_att);
    add_double(m, "qraukf_p0_bias", cfg.qraukf_p0_bias);
    add_double(m, "qraukf_gate_sigma", cfg.qraukf_gate_sigma);
    add_double(m, "qraukf_gate_bias_sigma", cfg.qraukf_gate_bias_sigma);
    add_int(m, "qraukf_rate_source", cfg.qraukf_rate_source);
    add_int(m, "qraukf_adapt", cfg.qraukf_adapt);
    add_double(m, "qraukf_rho", cfg.qraukf_rho);
    add_double(m, "qraukf_huber_delta", cfg.qraukf_huber_delta);

    add_int(m, "est_bank_n", cfg.est_bank_n);
    add_double(m, "bank_w_lo", cfg.bank_w_lo);
    add_double(m, "bank_w_hi", cfg.bank_w_hi);
    add_double(m, "bank_coast_enter", cfg.bank_coast_enter);
    add_double(m, "bank_coast_exit", cfg.bank_coast_exit);
    add_int(m, "bank_handover", cfg.bank_handover);
    for (int k = 1; k <= 3; ++k) {
        const double* base = (k == 1) ? &cfg.bank1_alpha
                           : (k == 2) ? &cfg.bank2_alpha : &cfg.bank3_alpha;
        static const char* names[7] = {"alpha", "gamma", "q_obs", "q_gyro",
                                       "q_bias", "rho", "delta"};
        for (int i = 0; i < 7; ++i) {
            char field[32];
            std::snprintf(field, sizeof(field), "bank%d_%s", k, names[i]);
            add_double(m, field, base[i]);
        }
    }
    add_int(m, "ctrl_use_est", cfg.ctrl_use_est);
    add_int(m, "ctrl_predict", cfg.ctrl_predict);
    add_int(m, "lqg_ordering", cfg.lqg_ordering);
    add_int(m, "ctrl_use_est_rate", cfg.ctrl_use_est_rate);
    add_int(m, "ctrl_delay", cfg.ctrl_delay);
    add_int(m, "feedforward_mag", cfg.feedforward_mag);
    add_int(m, "disturbance_drag", cfg.disturbance_drag);
    add_int(m, "disturbance_magnetic", cfg.disturbance_magnetic);
    add_int(m, "disturbance_third_body", cfg.disturbance_third_body);
    add_int(m, "disturbance_solar_radiation", cfg.disturbance_solar_radiation);
    add_int(m, "external_environment", cfg.external_environment);
    add_int(m, "external_environment_epoch_year", cfg.external_environment_epoch_year);
    add_int(m, "external_environment_epoch_doy", cfg.external_environment_epoch_doy);
    add_double(m, "external_environment_epoch_sec", cfg.external_environment_epoch_sec);

    plhs[0] = m;
}
