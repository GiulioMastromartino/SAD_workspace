/*
 * sfun_sad_block.c — Simulink S-function gateway for the SAD flight kernel.
 *
 * One MEX serves every block kind: the `block_kind` field of the mask struct
 * selects the port geometry and the component behind it (contract/BLOCKS.md
 * §7).  The gateway itself stays dumb: it owns one `sad_sl_handle` per block
 * instance, copies ports to/from the flat ABI vectors and turns every non-zero
 * status into an `ssSetErrorStatus` carrying the library's own message.
 *
 * Plain C99, on purpose: the ABI in ../contract/ is C99, so this file never
 * includes a C++ header, never sees Eigen, and never needs `extern "C"` around
 * `simulink.c`.  All the C++ lives behind `sad_simulink_api.h`.
 *
 * Mapping (contract/BLOCKS.md §6):
 *   mdlInitializeSizes -> sizes, port widths, sample time from cfg.dt
 *   mdlStart           -> open the mask struct, validate, create + init
 *   mdlOutputs         -> sad_sl_last_output()  (no computation, idempotent)
 *   mdlUpdate          -> assemble u, sad_sl_step()
 *   mdlTerminate       -> destroy
 *   mdlGet/SetSimState -> sad_sl_save / sad_sl_restore
 *
 * Nothing here allocates in the step path: the u/y staging buffers live in
 * fixed-size arrays inside the gateway.
 */

#define S_FUNCTION_NAME  sfun_sad_block
#define S_FUNCTION_LEVEL 2

/* Optional level-2 methods are compiled into the Simulink trailer only when
 * they are switched on here.  Forget one and the block links and runs happily
 * while that method is never called — no warning, no error.  Without MDL_START
 * every output is zero (the handle stays NULL); without MDL_UPDATE the state
 * never advances and the block looks like a constant.  Both failure modes were
 * observed during P2. */
#define MDL_START
#define MDL_UPDATE
#define MDL_SIM_STATE

#include "simstruc.h"

#include "sad_simulink_api.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* The mask parameter: one struct whose fields mirror `sad_sl_config`
 * (missing fields keep their validated default, empty means "all defaults").
 * The struct may carry one extra field, `codec_mode` (0 = text codec, the
 * default; 1 = the binary snapshot).  It is read by name, so it never enters
 * the C struct and never changes the ABI. */
#define PARAM_CFG 0
#define NPARAMS   1

#define ERRLEN SAD_SL_ERR_LEN

/* ------------------------------------------------------------------------- */
/* Port layout: a named partition of the flat ABI vector.                     */
/*                                                                            */
/* An S-function cannot label its ports, so the names here are what the       */
/* wrapper subsystem (P3) uses for its Inport/Outport blocks; the user sees   */
/* them on the library block, not on the raw S-function.  These tables are    */
/* the single source of port names/widths: Matlab/lib/sad_block_ports.m reads */
/* them to build the library, and the tests fail if the two disagree.         */
/* ------------------------------------------------------------------------- */
typedef struct {
    const char* name;
    int width;
    int offset;      /* index of the first element in the flat ABI vector */
} PortSpec;

static const PortSpec kAcsIn[] = {
    {"F_ext_b",  3, SAD_SL_U_F_EXT},
    {"T_ext_b",  3, SAD_SL_U_T_EXT},
    {"q_cmd",    4, SAD_SL_U_Q_CMD},
    {"q_cmd_en", 1, SAD_SL_U_Q_CMD_EN},
};
static const int kAcsInN = (int)(sizeof(kAcsIn) / sizeof(kAcsIn[0]));

static const PortSpec kAcsOut[] = {
    {"t",           1, SAD_SL_Y_T},
    {"r",           3, SAD_SL_Y_R},
    {"v",           3, SAD_SL_Y_V},
    {"q",           4, SAD_SL_Y_Q},
    {"w",           3, SAD_SL_Y_W},
    {"fuel_kg",     1, SAD_SL_Y_FUEL},
    {"phase",       1, SAD_SL_Y_PHASE},
    {"sun_ang_deg", 1, SAD_SL_Y_SUN_ANG_DEG},
    {"att_err_deg", 1, SAD_SL_Y_ATT_ERR_DEG},
    {"tau_mag",     1, SAD_SL_Y_TAU_MAG},
    {"tau_cmd_b",   3, SAD_SL_Y_TAU_B},
    {"thr",        12, SAD_SL_Y_THR},
    {"est_q_hat",   4, SAD_SL_Y_EST_Q_HAT},
    {"est_err_deg", 1, SAD_SL_Y_EST_ERR_DEG},
};
static const int kAcsOutN = (int)(sizeof(kAcsOut) / sizeof(kAcsOut[0]));

static const PortSpec kPlantIn[] = {
    {"F_b", 3, SAD_SL_PLANT_U_F_B},
    {"T_b", 3, SAD_SL_PLANT_U_T_B},
};
static const int kPlantInN = (int)(sizeof(kPlantIn) / sizeof(kPlantIn[0]));

static const PortSpec kPlantOut[] = {
    {"r", 3, SAD_SL_PLANT_Y_R},
    {"v", 3, SAD_SL_PLANT_Y_V},
    {"q", 4, SAD_SL_PLANT_Y_Q},
    {"w", 3, SAD_SL_PLANT_Y_W},
};
static const int kPlantOutN = (int)(sizeof(kPlantOut) / sizeof(kPlantOut[0]));

static const PortSpec kThrIn[] = {
    {"F_des", 3, SAD_SL_THR_U_F_DES},
    {"T_des", 3, SAD_SL_THR_U_T_DES},
};
static const int kThrInN = (int)(sizeof(kThrIn) / sizeof(kThrIn[0]));

static const PortSpec kThrOut[] = {
    {"F_b",     3, SAD_SL_THR_Y_F_B},
    {"T_b",     3, SAD_SL_THR_Y_T_B},
    {"thr",    12, SAD_SL_THR_Y_THR},
    {"fuel_kg", 1, SAD_SL_THR_Y_FUEL},
};
static const int kThrOutN = (int)(sizeof(kThrOut) / sizeof(kThrOut[0]));

static const PortSpec kStIn[] = {
    {"q", 4, SAD_SL_ST_U_Q},
    {"w", 3, SAD_SL_ST_U_W},
    /* truth geometry for the catalogue model (star_tracker_model = 2): the
     * Earth-limb clearance needs r, the Sun exclusion needs the Sun.  Models
     * 0 and 1 ignore both. */
    {"r_i",   3, SAD_SL_ST_U_R},
    {"sun_n", 3, SAD_SL_ST_U_SUN_N},
};
static const int kStInN = (int)(sizeof(kStIn) / sizeof(kStIn[0]));

static const PortSpec kStOut[] = {
    {"q_meas", 4, SAD_SL_ST_Y_Q_MEAS},
    {"valid",  1, SAD_SL_ST_Y_VALID},
};
static const int kStOutN = (int)(sizeof(kStOut) / sizeof(kStOut[0]));

static const PortSpec kPdIn[] = {
    {"q",     4, SAD_SL_PD_U_Q},
    {"w",     3, SAD_SL_PD_U_W},
    {"q_des", 4, SAD_SL_PD_U_Q_DES},
    {"mode",  1, SAD_SL_PD_U_MODE},
};
static const int kPdInN = (int)(sizeof(kPdIn) / sizeof(kPdIn[0]));

static const PortSpec kPdOut[] = {
    {"tau", 3, SAD_SL_PD_Y_TAU},
};
static const int kPdOutN = (int)(sizeof(kPdOut) / sizeof(kPdOut[0]));

static const PortSpec kSeqIn[] = {
    {"q",     4, SAD_SL_SEQ_U_Q},
    {"w",     3, SAD_SL_SEQ_U_W},
    {"q_sun", 4, SAD_SL_SEQ_U_Q_SUN},
    {"t",     1, SAD_SL_SEQ_U_T},
};
static const int kSeqInN = (int)(sizeof(kSeqIn) / sizeof(kSeqIn[0]));

static const PortSpec kSeqOut[] = {
    {"q_des", 4, SAD_SL_SEQ_Y_Q_DES},
    {"mode",  1, SAD_SL_SEQ_Y_MODE},
    {"phase", 1, SAD_SL_SEQ_Y_PHASE},
};
static const int kSeqOutN = (int)(sizeof(kSeqOut) / sizeof(kSeqOut[0]));

static const PortSpec kOhIn[] = {
    {"r",     3, SAD_SL_OH_U_R},
    {"v",     3, SAD_SL_OH_U_V},
    {"q",     4, SAD_SL_OH_U_Q},
};
static const int kOhInN = (int)(sizeof(kOhIn) / sizeof(kOhIn[0]));

static const PortSpec kOhOut[] = {
    {"f_b",   3, SAD_SL_OH_Y_F_B},
    {"rad_err", 1, SAD_SL_OH_Y_RAD_ERR},
    {"a_err", 1, SAD_SL_OH_Y_A_ERR},
};
static const int kOhOutN = (int)(sizeof(kOhOut) / sizeof(kOhOut[0]));

static const PortSpec kEstIn[] = {
    {"q_meas", 4, SAD_SL_EST_U_Q_MEAS},
    {"valid",  1, SAD_SL_EST_U_VALID},
    {"omega_meas", 3, SAD_SL_EST_U_OMEGA_MEAS},
    {"tau",    3, SAD_SL_EST_U_TAU},
};
static const int kEstInN = (int)(sizeof(kEstIn) / sizeof(kEstIn[0]));

static const PortSpec kEstOut[] = {
    {"q_hat",    4, SAD_SL_EST_Y_Q_HAT},
    {"est_valid", 1, SAD_SL_EST_Y_VALID},
    {"bias_hat", 3, SAD_SL_EST_Y_BIAS},
    {"omega_hat", 3, SAD_SL_EST_Y_OMEGA_HAT},
    {"member",   1, SAD_SL_EST_Y_MEMBER},   /* the published bank member */
};
static const int kEstOutN = (int)(sizeof(kEstOut) / sizeof(kEstOut[0]));

static const PortSpec kSunIn[] = {
    {"t",        1, SAD_SL_SUN_U_T},
    {"roll_ref", 3, SAD_SL_SUN_U_ROLL_REF},
};
static const int kSunInN = (int)(sizeof(kSunIn) / sizeof(kSunIn[0]));

static const PortSpec kSunOut[] = {
    {"sun_n", 3, SAD_SL_SUN_Y_N},
    {"q_sun", 4, SAD_SL_SUN_Y_Q},
};
static const int kSunOutN = (int)(sizeof(kSunOut) / sizeof(kSunOut[0]));

static const PortSpec kQeIn[] = {
    {"q_ref", 4, SAD_SL_QE_U_Q_REF},
    {"q",     4, SAD_SL_QE_U_Q},
};
static const int kQeInN = (int)(sizeof(kQeIn) / sizeof(kQeIn[0]));

static const PortSpec kQeOut[] = {
    {"yaw_arcsec",   1, SAD_SL_QE_Y_YAW},
    {"pitch_arcsec", 1, SAD_SL_QE_Y_PITCH},
    {"roll_arcsec",  1, SAD_SL_QE_Y_ROLL},
};
static const int kQeOutN = (int)(sizeof(kQeOut) / sizeof(kQeOut[0]));

static const PortSpec kLdetIn[] = {
    {"omega_hat", 3, SAD_SL_LDET_U_W},
    {"omega_d", 3, SAD_SL_LDET_U_W_REF},
};
static const int kLdetInN = (int)(sizeof(kLdetIn) / sizeof(kLdetIn[0]));

static const PortSpec kLdetOut[] = {
    {"u_id", 3, SAD_SL_LDET_Y_TAU},
    {"omega_e", 3, SAD_SL_LDET_Y_W_E},
};
static const int kLdetOutN = (int)(sizeof(kLdetOut) / sizeof(kLdetOut[0]));

static const PortSpec kLptIn[] = {
    {"q_hat", 4, SAD_SL_LPT_U_Q},
    {"omega_hat", 3, SAD_SL_LPT_U_W},
    {"q_d", 4, SAD_SL_LPT_U_Q_D},
    {"omega_d", 3, SAD_SL_LPT_U_W_D},
    {"omega_d_dot", 3, SAD_SL_LPT_U_W_D_DOT},
    {"mode", 1, SAD_SL_LPT_U_MODE},
};
static const int kLptInN = (int)(sizeof(kLptIn) / sizeof(kLptIn[0]));

static const PortSpec kLptOut[] = {
    {"u_id", 3, SAD_SL_LPT_Y_TAU},
    {"q_e", 4, SAD_SL_LPT_Y_Q_E},
    {"omega_e", 3, SAD_SL_LPT_Y_W_E},
};
static const int kLptOutN = (int)(sizeof(kLptOut) / sizeof(kLptOut[0]));

static const PortSpec kImuIn[] = {
    {"w", 3, SAD_SL_IMU_U_W},
};
static const int kImuInN = (int)(sizeof(kImuIn) / sizeof(kImuIn[0]));

static const PortSpec kImuOut[] = {
    {"omega_meas", 3, SAD_SL_IMU_Y_OMEGA_MEAS},
    {"bias",       3, SAD_SL_IMU_Y_BIAS},
};
static const int kImuOutN = (int)(sizeof(kImuOut) / sizeof(kImuOut[0]));

/* ------------------------------------------------------------------------- */
/* Per-instance data.  Lives in PWork; nothing is global.                     */
/* ------------------------------------------------------------------------- */
typedef struct {
    sad_sl_handle* h;
    int kind;
    int feedthrough;                /* 1 = y(k) uses u(k); see the ABI */
    double u[SAD_SL_MAX_INPUTS];    /* staging: largest input  */
    double y[SAD_SL_MAX_OUTPUTS];   /* staging: largest output */
} BlockData;

/* ssSetErrorStatus does not copy the string: it must outlive the call. */
static char g_err[ERRLEN];

static void set_error(SimStruct* S, const char* msg) {
    size_t n = strlen(msg);
    if (n >= sizeof(g_err)) n = sizeof(g_err) - 1;
    memcpy(g_err, msg, n);
    g_err[n] = '\0';
    ssSetErrorStatus(S, g_err);
}

/* ------------------------------------------------------------------------- */
/* Mask parameter reading.                                                    */
/* Each reader returns 1 on success (including "field absent") and 0 on a     */
/* type error, after writing a message that names the offending field.        */
/* ------------------------------------------------------------------------- */
static const mxArray* get_field(const mxArray* s, const char* name) {
    if (s == NULL || !mxIsStruct(s) || mxGetNumberOfElements(s) != 1) return NULL;
    return mxGetField(s, 0, name);
}

static int field_msg(char* err, const char* name, const char* what) {
    snprintf(err, ERRLEN, "sad_sl config field '%s' %s", name, what);
    return 0;
}

static int read_double(const mxArray* s, const char* name, double* dst,
                       char* err) {
    const mxArray* f = get_field(s, name);
    if (f == NULL) return 1;                       /* keep the default */
    if (!mxIsNumeric(f) || mxIsComplex(f) || mxGetNumberOfElements(f) != 1)
        return field_msg(err, name, "must be a real scalar");
    *dst = (double)mxGetScalar(f);
    return 1;
}

static int read_int(const mxArray* s, const char* name, int* dst, char* err) {
    const mxArray* f = get_field(s, name);
    if (f == NULL) return 1;
    if (!mxIsNumeric(f) || mxIsComplex(f) || mxGetNumberOfElements(f) != 1)
        return field_msg(err, name, "must be a real scalar integer");
    {
        const double v = (double)mxGetScalar(f);
        if (!(v == floor(v)) || v < -2147483648.0 || v > 2147483647.0)
            return field_msg(err, name, "must be a 32-bit integer");
        *dst = (int)v;
    }
    return 1;
}

static int read_uint(const mxArray* s, const char* name, unsigned int* dst,
                     char* err) {
    const mxArray* f = get_field(s, name);
    if (f == NULL) return 1;
    if (!mxIsNumeric(f) || mxIsComplex(f) || mxGetNumberOfElements(f) != 1)
        return field_msg(err, name, "must be a real scalar integer");
    {
        const double v = (double)mxGetScalar(f);
        if (!(v == floor(v)) || v < 0.0 || v > 4294967295.0)
            return field_msg(err, name, "must be an unsigned 32-bit integer");
        *dst = (unsigned int)v;
    }
    return 1;
}

/* Vector: any orientation, exactly `len` elements. */
static int read_vec(const mxArray* s, const char* name, double* dst, int len,
                    char* err) {
    const mxArray* f = get_field(s, name);
    int i;
    if (f == NULL) return 1;
    if (!mxIsDouble(f) || mxIsComplex(f) ||
        (int)mxGetNumberOfElements(f) != len) {
        snprintf(err, ERRLEN,
                 "sad_sl config field '%s' must be a real vector of %d elements",
                 name, len);
        return 0;
    }
    {
        const double* p = mxGetPr(f);
        for (i = 0; i < len; ++i) dst[i] = p[i];
    }
    return 1;
}

/* Matrix: exactly rows x cols (column-major storage), stored row-major. */
static int read_mat(const mxArray* s, const char* name, double* dst, int rows,
                    int cols, char* err) {
    const mxArray* f = get_field(s, name);
    int r, c;
    if (f == NULL) return 1;
    if (!mxIsDouble(f) || mxIsComplex(f) ||
        mxGetNumberOfDimensions(f) != 2) {
        snprintf(err, ERRLEN, "sad_sl config field '%s' must be a real %dx%d matrix",
                 name, rows, cols);
        return 0;
    }
    if ((int)mxGetM(f) != rows || (int)mxGetN(f) != cols) {
        snprintf(err, ERRLEN,
                 "sad_sl config field '%s' must be %dx%d, got %dx%d",
                 name, rows, cols, (int)mxGetM(f), (int)mxGetN(f));
        return 0;
    }
    {
        const double* p = mxGetPr(f);
        for (r = 0; r < rows; ++r)
            for (c = 0; c < cols; ++c) dst[r * cols + c] = p[r + c * rows];
    }
    return 1;
}

/*
 * Build the configuration: start from the validated preset, then overlay every
 * field the user provided.  Returns 1 on success; on failure `err` names the
 * field and nothing else is touched.
 */
static int read_config(SimStruct* S, sad_sl_config* cfg, int* codec_mode, char* err) {
    const mxArray* p;

    sad_sl_config_default(cfg);
    if (codec_mode != NULL) *codec_mode = 0;

    if (ssGetNumSFcnParams(S) < NPARAMS) return 1;
    p = ssGetSFcnParam(S, PARAM_CFG);
    if (p == NULL || mxIsEmpty(p)) return 1;      /* "all defaults" */

    if (!mxIsStruct(p) || mxGetNumberOfElements(p) != 1) {
        snprintf(err, ERRLEN,
                 "SAD block parameter must be a 1x1 struct of sad_sl_config "
                 "fields (for example sad_sl_default_config()), or empty for the "
                 "validated preset");
        return 0;
    }

    /* Integers first: n_thr sizes the thruster matrices. */
    if (!read_int(p, "abi_version", &cfg->abi_version, err)) return 0;
    if (!read_int(p, "block_kind", &cfg->block_kind, err)) return 0;
    if (!read_double(p, "dt", &cfg->dt, err)) return 0;
    /* Optional, and not part of the C struct: the state codec the component
     * uses to roll back during the Simulink output pass.  Absent = 0 (text). */
    if (codec_mode != NULL) {
        int mode = 0;
        if (!read_int(p, "codec_mode", &mode, err)) return 0;
        if (mode != 0 && mode != 1) {
            snprintf(err, ERRLEN,
                     "codec_mode must be 0 (text) or 1 (binary), got %d", mode);
            return 0;
        }
        *codec_mode = mode;
    }
    if (!read_int(p, "max_steps", &cfg->max_steps, err)) return 0;

    if (!read_double(p, "R_orbit", &cfg->R_orbit, err)) return 0;
    if (!read_double(p, "mu", &cfg->mu, err)) return 0;

    if (!read_double(p, "mass", &cfg->mass, err)) return 0;
    if (!read_mat(p, "inertia", cfg->inertia, 3, 3, err)) return 0;
    if (!read_vec(p, "q0", cfg->q0, 4, err)) return 0;
    if (!read_vec(p, "w0", cfg->w0, 3, err)) return 0;
    /* The initial orbital state: zero means the nominal circular orbit, a
     * Monte-Carlo run sets the dispersed injection state. */
    if (!read_vec(p, "r0", cfg->r0, 3, err)) return 0;
    if (!read_vec(p, "v0", cfg->v0, 3, err)) return 0;
    if (!read_int(p, "gravity_gradient", &cfg->gravity_gradient, err)) return 0;

    if (!read_double(p, "K_det", &cfg->K_det, err)) return 0;
    if (!read_double(p, "P_det", &cfg->P_det, err)) return 0;
    if (!read_double(p, "Ki_det", &cfg->Ki_det, err)) return 0;
    if (!read_double(p, "K_slew", &cfg->K_slew, err)) return 0;
    if (!read_double(p, "P_slew", &cfg->P_slew, err)) return 0;
    if (!read_double(p, "Ki_slew", &cfg->Ki_slew, err)) return 0;
    if (!read_double(p, "K_track", &cfg->K_track, err)) return 0;
    if (!read_double(p, "P_track", &cfg->P_track, err)) return 0;
    if (!read_double(p, "Ki_track", &cfg->Ki_track, err)) return 0;
    if (!read_vec(p, "nominal_inertia", cfg->nominal_inertia, 3, err)) return 0;
    if (!read_int(p, "implicit_pd", &cfg->implicit_pd, err)) return 0;
    if (!read_int(p, "implicit_track_only", &cfg->implicit_track_only, err)) return 0;
    if (!read_double(p, "tau_max", &cfg->tau_max, err)) return 0;
    if (!read_vec(p, "lab_detumble_K", cfg->lab_detumble_K, 3, err)) return 0;
    if (!read_double(p, "lab_point_k1", &cfg->lab_point_k1, err)) return 0;
    if (!read_double(p, "lab_point_k2", &cfg->lab_point_k2, err)) return 0;
    if (!read_vec(p, "lab_point_inertia", cfg->lab_point_inertia, 3, err)) return 0;

    if (!read_double(p, "detumble_rate_tol", &cfg->detumble_rate_tol, err)) return 0;
    if (!read_double(p, "detumble_time_min", &cfg->detumble_time_min, err)) return 0;
    if (!read_double(p, "slew_angle_tol", &cfg->slew_angle_tol, err)) return 0;
    if (!read_double(p, "slew_rate_tol", &cfg->slew_rate_tol, err)) return 0;
    if (!read_vec(p, "q_slew", cfg->q_slew, 4, err)) return 0;
    if (!read_double(p, "t_settle_budget", &cfg->t_settle_budget, err)) return 0;
    if (!read_double(p, "t_track", &cfg->t_track, err)) return 0;
    if (!read_double(p, "t_timeout_extra", &cfg->t_timeout_extra, err)) return 0;

    if (!read_int(p, "n_thr", &cfg->n_thr, err)) return 0;
    if (cfg->n_thr < 1 || cfg->n_thr > SAD_SL_MAX_THRUSTERS) {
        snprintf(err, ERRLEN, "sad_sl config field 'n_thr' = %d is outside 1..%d",
                 cfg->n_thr, SAD_SL_MAX_THRUSTERS);
        return 0;
    }
    if (!read_mat(p, "thr_pos", cfg->thr_pos, cfg->n_thr, 3, err)) return 0;
    if (!read_mat(p, "thr_dir", cfg->thr_dir, cfg->n_thr, 3, err)) return 0;
    if (!read_vec(p, "thr_tmax", cfg->thr_tmax, cfg->n_thr, err)) return 0;
    if (!read_double(p, "isp", &cfg->isp, err)) return 0;
    if (!read_double(p, "g0", &cfg->g0, err)) return 0;
    if (!read_int(p, "thruster_mode", &cfg->thruster_mode, err)) return 0;
    if (!read_int(p, "cached_alloc", &cfg->cached_alloc, err)) return 0;

    if (!read_double(p, "st_sigma", &cfg->st_sigma, err)) return 0;
    if (!read_double(p, "st_rate_cap", &cfg->st_rate_cap, err)) return 0;
    if (!read_double(p, "st_dropout", &cfg->st_dropout, err)) return 0;
    if (!read_double(p, "st_acq_rate", &cfg->st_acq_rate, err)) return 0;
    if (!read_double(p, "st_acq_rate_sigma", &cfg->st_acq_rate_sigma, err)) return 0;
    if (!read_double(p, "st_failure_rate", &cfg->st_failure_rate, err)) return 0;
    if (!read_double(p, "st_reacq_time", &cfg->st_reacq_time, err)) return 0;
    if (!read_double(p, "st_reacq_time_sigma", &cfg->st_reacq_time_sigma, err)) return 0;
    if (!read_uint(p, "seed", &cfg->seed, err)) return 0;

    if (!read_double(p, "sun_distance", &cfg->sun_distance, err)) return 0;
    if (!read_double(p, "sun_year", &cfg->sun_year, err)) return 0;
    if (!read_double(p, "sun_phase0", &cfg->sun_phase0, err)) return 0;
    if (!read_vec(p, "sun_roll_ref", cfg->sun_roll_ref, 3, err)) return 0;

    /* ---- settle-phase rate, orbit hold, attitude estimator ---------- */
    if (!read_int(p, "settle_substeps", &cfg->settle_substeps, err)) return 0;
    if (!read_int(p, "settle_ctrl_decim", &cfg->settle_ctrl_decim, err)) return 0;

    if (!read_int(p, "orbit_hold", &cfg->orbit_hold, err)) return 0;
    if (!read_double(p, "orbit_hold_deadband_m", &cfg->orbit_hold_deadband_m, err)) return 0;
    if (!read_double(p, "orbit_hold_a_deadband_m", &cfg->orbit_hold_a_deadband_m, err)) return 0;
    if (!read_double(p, "orbit_hold_k_a", &cfg->orbit_hold_k_a, err)) return 0;
    if (!read_double(p, "orbit_hold_k_x", &cfg->orbit_hold_k_x, err)) return 0;
    if (!read_double(p, "orbit_hold_k_xd", &cfg->orbit_hold_k_xd, err)) return 0;
    if (!read_double(p, "orbit_hold_max_accel", &cfg->orbit_hold_max_accel, err)) return 0;

    if (!read_int(p, "att_ukf", &cfg->att_ukf, err)) return 0;
    if (!read_int(p, "est_track_only", &cfg->est_track_only, err)) return 0;
    if (!read_double(p, "ukf_alpha", &cfg->ukf_alpha, err)) return 0;
    if (!read_double(p, "ukf_beta", &cfg->ukf_beta, err)) return 0;
    if (!read_double(p, "ukf_kappa", &cfg->ukf_kappa, err)) return 0;
    if (!read_double(p, "ukf_gamma", &cfg->ukf_gamma, err)) return 0;
    if (!read_double(p, "ukf_q_obs", &cfg->ukf_q_obs, err)) return 0;
    if (!read_double(p, "ukf_q_gyro", &cfg->ukf_q_gyro, err)) return 0;
    if (!read_double(p, "ukf_q_bias", &cfg->ukf_q_bias, err)) return 0;
    if (!read_double(p, "ukf_p0_att", &cfg->ukf_p0_att, err)) return 0;
    if (!read_double(p, "ukf_p0_bias", &cfg->ukf_p0_bias, err)) return 0;
    if (!read_double(p, "ukf_gate_sigma", &cfg->ukf_gate_sigma, err)) return 0;
    if (!read_double(p, "ukf_gate_bias_sigma", &cfg->ukf_gate_bias_sigma, err)) return 0;

    if (!read_int(p, "qraukf", &cfg->qraukf, err)) return 0;
    if (!read_int(p, "qraukf_rate_source", &cfg->qraukf_rate_source, err)) return 0;
    if (!read_int(p, "qraukf_adapt", &cfg->qraukf_adapt, err)) return 0;
    if (!read_double(p, "qraukf_alpha", &cfg->qraukf_alpha, err)) return 0;
    if (!read_double(p, "qraukf_beta", &cfg->qraukf_beta, err)) return 0;
    if (!read_double(p, "qraukf_kappa", &cfg->qraukf_kappa, err)) return 0;
    if (!read_double(p, "qraukf_gamma", &cfg->qraukf_gamma, err)) return 0;
    if (!read_double(p, "qraukf_q_obs", &cfg->qraukf_q_obs, err)) return 0;
    if (!read_double(p, "qraukf_q_gyro", &cfg->qraukf_q_gyro, err)) return 0;
    if (!read_double(p, "qraukf_q_bias", &cfg->qraukf_q_bias, err)) return 0;
    if (!read_double(p, "qraukf_p0_att", &cfg->qraukf_p0_att, err)) return 0;
    if (!read_double(p, "qraukf_p0_bias", &cfg->qraukf_p0_bias, err)) return 0;
    if (!read_double(p, "qraukf_gate_sigma", &cfg->qraukf_gate_sigma, err)) return 0;
    if (!read_double(p, "qraukf_gate_bias_sigma", &cfg->qraukf_gate_bias_sigma, err)) return 0;
    if (!read_double(p, "qraukf_rho", &cfg->qraukf_rho, err)) return 0;
    if (!read_double(p, "qraukf_huber_delta", &cfg->qraukf_huber_delta, err)) return 0;

    /* attitude filter bank */
    if (!read_int(p, "est_bank_n", &cfg->est_bank_n, err)) return 0;
    if (!read_double(p, "bank_w_lo", &cfg->bank_w_lo, err)) return 0;
    if (!read_double(p, "bank_w_hi", &cfg->bank_w_hi, err)) return 0;
    if (!read_double(p, "bank_coast_enter", &cfg->bank_coast_enter, err)) return 0;
    if (!read_double(p, "bank_coast_exit", &cfg->bank_coast_exit, err)) return 0;
    if (!read_int(p, "bank_handover", &cfg->bank_handover, err)) return 0;
    if (!read_double(p, "bank1_alpha",   &cfg->bank1_alpha, err)) return 0;
    if (!read_double(p, "bank1_gamma",   &cfg->bank1_gamma, err)) return 0;
    if (!read_double(p, "bank1_q_obs",   &cfg->bank1_q_obs, err)) return 0;
    if (!read_double(p, "bank1_q_gyro",  &cfg->bank1_q_gyro, err)) return 0;
    if (!read_double(p, "bank1_q_bias",  &cfg->bank1_q_bias, err)) return 0;
    if (!read_double(p, "bank1_rho",     &cfg->bank1_rho, err)) return 0;
    if (!read_double(p, "bank1_delta",   &cfg->bank1_delta, err)) return 0;
    if (!read_double(p, "bank2_alpha",   &cfg->bank2_alpha, err)) return 0;
    if (!read_double(p, "bank2_gamma",   &cfg->bank2_gamma, err)) return 0;
    if (!read_double(p, "bank2_q_obs",   &cfg->bank2_q_obs, err)) return 0;
    if (!read_double(p, "bank2_q_gyro",  &cfg->bank2_q_gyro, err)) return 0;
    if (!read_double(p, "bank2_q_bias",  &cfg->bank2_q_bias, err)) return 0;
    if (!read_double(p, "bank2_rho",     &cfg->bank2_rho, err)) return 0;
    if (!read_double(p, "bank2_delta",   &cfg->bank2_delta, err)) return 0;
    if (!read_double(p, "bank3_alpha",   &cfg->bank3_alpha, err)) return 0;
    if (!read_double(p, "bank3_gamma",   &cfg->bank3_gamma, err)) return 0;
    if (!read_double(p, "bank3_q_obs",   &cfg->bank3_q_obs, err)) return 0;
    if (!read_double(p, "bank3_q_gyro",  &cfg->bank3_q_gyro, err)) return 0;
    if (!read_double(p, "bank3_q_bias",  &cfg->bank3_q_bias, err)) return 0;
    if (!read_double(p, "bank3_rho",     &cfg->bank3_rho, err)) return 0;
    if (!read_double(p, "bank3_delta",   &cfg->bank3_delta, err)) return 0;

    /* Sensor selection.  These two were in the ABI and in the mask dialogs but
     * were never read here, so the block silently ran the preset model 0. */
    if (!read_int(p, "star_tracker_model", &cfg->star_tracker_model, err)) return 0;
    if (!read_int(p, "imu_model", &cfg->imu_model, err)) return 0;

    /* Control / mission options that were in the same state. */
    if (!read_int(p, "ctrl_use_est", &cfg->ctrl_use_est, err)) return 0;
    if (!read_int(p, "ctrl_use_est_rate", &cfg->ctrl_use_est_rate, err)) return 0;
    if (!read_int(p, "ctrl_predict", &cfg->ctrl_predict, err)) return 0;
    if (!read_int(p, "ctrl_delay", &cfg->ctrl_delay, err)) return 0;
    if (!read_int(p, "lqg_ordering", &cfg->lqg_ordering, err)) return 0;
    if (!read_int(p, "feedforward_mag", &cfg->feedforward_mag, err)) return 0;
    if (!read_int(p, "point_mode", &cfg->point_mode, err)) return 0;
    if (!read_int(p, "earth_pointing_zenith", &cfg->earth_pointing_zenith, err)) return 0;
    if (!read_double(p, "earth_target_lon_deg", &cfg->earth_target_lon_deg, err)) return 0;
    if (!read_double(p, "earth_target_lat_deg", &cfg->earth_target_lat_deg, err)) return 0;

    /* Disturbance budget and the live environment provider. */
    if (!read_int(p, "disturbance_drag", &cfg->disturbance_drag, err)) return 0;
    if (!read_int(p, "disturbance_magnetic", &cfg->disturbance_magnetic, err)) return 0;
    if (!read_int(p, "disturbance_third_body", &cfg->disturbance_third_body, err)) return 0;
    if (!read_int(p, "disturbance_solar_radiation", &cfg->disturbance_solar_radiation, err)) return 0;
    if (!read_int(p, "external_environment", &cfg->external_environment, err)) return 0;
    if (!read_int(p, "external_environment_epoch_year", &cfg->external_environment_epoch_year, err)) return 0;
    if (!read_int(p, "external_environment_epoch_doy", &cfg->external_environment_epoch_doy, err)) return 0;
    if (!read_double(p, "external_environment_epoch_sec", &cfg->external_environment_epoch_sec, err)) return 0;

    /* Monte-Carlo injection envelopes (used by sad_dispersion, not the block). */
    if (!read_double(p, "disp_r_m", &cfg->disp_r_m, err)) return 0;
    if (!read_double(p, "disp_v_mps", &cfg->disp_v_mps, err)) return 0;

    return 1;
}

static const PortSpec* in_ports(int kind, int* n) {
    switch (kind) {
        case SAD_SL_BLOCK_PLANT:       *n = kPlantInN; return kPlantIn;
        case SAD_SL_BLOCK_THRUSTER:    *n = kThrInN;   return kThrIn;
        case SAD_SL_BLOCK_STARTRACKER: *n = kStInN;    return kStIn;
        case SAD_SL_BLOCK_CONTROLLER:  *n = kPdInN;    return kPdIn;
        case SAD_SL_BLOCK_SEQUENCER:   *n = kSeqInN;   return kSeqIn;
        case SAD_SL_BLOCK_ORBIT_HOLD: *n = kOhInN;    return kOhIn;
        case SAD_SL_BLOCK_SUN:         *n = kSunInN;   return kSunIn;
        case SAD_SL_BLOCK_ESTIMATOR:   *n = kEstInN;   return kEstIn;
        case SAD_SL_BLOCK_QUAT_ERR:    *n = kQeInN;    return kQeIn;
        case SAD_SL_BLOCK_CONTROLLER_DETUMBLE: *n = kLdetInN; return kLdetIn;
        case SAD_SL_BLOCK_CONTROLLER_POINTING: *n = kLptInN; return kLptIn;
        case SAD_SL_BLOCK_IMU:         *n = kImuInN;   return kImuIn;
        default:                       *n = kAcsInN;   return kAcsIn;
    }
}

static const PortSpec* out_ports(int kind, int* n) {
    switch (kind) {
        case SAD_SL_BLOCK_PLANT:       *n = kPlantOutN; return kPlantOut;
        case SAD_SL_BLOCK_THRUSTER:    *n = kThrOutN;   return kThrOut;
        case SAD_SL_BLOCK_STARTRACKER: *n = kStOutN;    return kStOut;
        case SAD_SL_BLOCK_CONTROLLER:  *n = kPdOutN;    return kPdOut;
        case SAD_SL_BLOCK_SEQUENCER:   *n = kSeqOutN;   return kSeqOut;
        case SAD_SL_BLOCK_ORBIT_HOLD: *n = kOhOutN;   return kOhOut;
        case SAD_SL_BLOCK_SUN:         *n = kSunOutN;   return kSunOut;
        case SAD_SL_BLOCK_ESTIMATOR:   *n = kEstOutN;   return kEstOut;
        case SAD_SL_BLOCK_QUAT_ERR:    *n = kQeOutN;    return kQeOut;
        case SAD_SL_BLOCK_CONTROLLER_DETUMBLE: *n = kLdetOutN; return kLdetOut;
        case SAD_SL_BLOCK_CONTROLLER_POINTING: *n = kLptOutN; return kLptOut;
        case SAD_SL_BLOCK_IMU:         *n = kImuOutN;   return kImuOut;
        default:                       *n = kAcsOutN;   return kAcsOut;
    }
}

/* ------------------------------------------------------------------------- */
/* Simulink callbacks                                                         */
/* ------------------------------------------------------------------------- */
static void mdlInitializeSizes(SimStruct* S) {
    sad_sl_config cfg;
    char err[ERRLEN];
    int kind;

    /* An empty Parameters field means "use the validated preset", which is how
     * the block behaves before the P3 mask exists.  Anything else must match. */
    if (ssGetSFcnParamsCount(S) == 0) {
        ssSetNumSFcnParams(S, 0);
    } else {
        ssSetNumSFcnParams(S, NPARAMS);
        if (ssGetNumSFcnParams(S) != ssGetSFcnParamsCount(S)) return;
    }

    if (!read_config(S, &cfg, NULL, err)) { set_error(S, err); return; }
    kind = cfg.block_kind;

    if (kind < SAD_SL_BLOCK_PLANT_ACS || kind > SAD_SL_BLOCK_CONTROLLER_POINTING) {
        snprintf(err, sizeof(err),
                 "block_kind = %d is not a SAD block kind (1 = PLANT_ACS, 2 = PLANT, "
                 "3 = THRUSTER, 4 = STARTRACKER, 5 = CONTROLLER, 6 = SEQUENCER, "
                 "7 = SUN, 8 = ORBIT_HOLD, 9 = ESTIMATOR, 10 = QUAT_ERR, 11 = IMU, 12 = CONTROLLER_DETUMBLE, 13 = CONTROLLER_POINTING)", kind);
        set_error(S, err);
        return;
    }

    {
        int n = 0;
        const PortSpec* pin = in_ports(kind, &n);
        int i;

        if (!ssSetNumInputPorts(S, n)) return;
        for (i = 0; i < n; ++i) {
            ssSetInputPortWidth(S, i, pin[i].width);
            ssSetInputPortDataType(S, i, SS_DOUBLE);
            /* Components are memoryless maps: y(k) uses u(k), so a loop closes
             * with the same timing as the kernel's procedural step.  PLANT and
             * PLANT_ACS publish their state (y(k) is the state at t(k)), which
             * is what breaks the loop and keeps it free of algebraic loops. */
            ssSetInputPortDirectFeedThrough(S, i,
                                            sad_sl_kind_feedthrough(kind));
            /* mdlUpdate reads the input, so the buffer must be contiguous and
             * must not be declared reusable: with SS_REUSABLE_AND_LOCAL the
             * signal pointer is not valid at update time and the block crashes. */
            ssSetInputPortRequiredContiguous(S, i, 1);
        }
    }

    {
        int n = 0;
        int i;
        const PortSpec* pout = out_ports(kind, &n);
        if (!ssSetNumOutputPorts(S, n)) return;
        for (i = 0; i < n; ++i) {
            ssSetOutputPortWidth(S, i, pout[i].width);
            ssSetOutputPortDataType(S, i, SS_DOUBLE);
        }
    }

    ssSetNumSampleTimes(S, 1);
    ssSetNumRWork(S, 0);
    ssSetNumIWork(S, 0);
    ssSetNumPWork(S, 1);
    ssSetNumModes(S, 0);
    ssSetNumNonsampledZCs(S, 0);
    ssSetNumContStates(S, 0);
    ssSetNumDiscStates(S, 0);

    ssSetOptions(S, SS_OPTION_EXCEPTION_FREE_CODE |
                        SS_OPTION_DISALLOW_CONSTANT_SAMPLE_TIME);

    ssSetSimStateCompliance(S, USE_CUSTOM_SIM_STATE);

    /* The parameter is a configuration, not a signal: changing it must force
     * a rebuild of the model's initialisation, never a mid-run tweak. */
    if (ssGetNumSFcnParams(S) > 0) {
        ssSetSFcnParamTunable(S, PARAM_CFG, SS_PRM_NOT_TUNABLE);
    }
}

static void mdlInitializeSampleTimes(SimStruct* S) {
    sad_sl_config cfg;
    char err[ERRLEN];
    double dt = 0.1;

    if (read_config(S, &cfg, NULL, err) && cfg.dt > 0.0) dt = cfg.dt;

    ssSetSampleTime(S, 0, dt);
    ssSetOffsetTime(S, 0, 0.0);
}

static void mdlStart(SimStruct* S) {
    sad_sl_config cfg;
    char err[ERRLEN];
    BlockData* bd;
    int rc;
    int codec_mode = 0;

    if (!read_config(S, &cfg, &codec_mode, err)) { set_error(S, err); return; }

    rc = sad_sl_config_validate(&cfg, err, sizeof(err));
    if (rc != SAD_SL_OK) { set_error(S, err); return; }

    if (sad_sl_abi_version() != SAD_SL_ABI_VERSION) {
        snprintf(err, sizeof(err),
                 "SAD block/ABI mismatch: block compiled against ABI %d, MEX "
                 "implements ABI %d. Rebuild with sad_build.",
                 SAD_SL_ABI_VERSION, sad_sl_abi_version());
        set_error(S, err);
        return;
    }

    bd = (BlockData*)calloc(1, sizeof(BlockData));
    if (bd == NULL) { set_error(S, "out of memory for the SAD block state"); return; }

    bd->h = sad_sl_create();
    if (bd->h == NULL) {
        free(bd);
        set_error(S, "out of memory creating the SAD simulation handle");
        return;
    }
    bd->kind = cfg.block_kind;
    bd->feedthrough = sad_sl_kind_feedthrough(cfg.block_kind);

    rc = sad_sl_init(bd->h, &cfg, err, sizeof(err));
    if (rc != SAD_SL_OK) {
        snprintf(g_err, sizeof(g_err), "SAD block failed to initialise: %s", err);
        ssSetErrorStatus(S, g_err);
        sad_sl_destroy(bd->h);
        free(bd);
        return;
    }

    if (sad_sl_set_codec(bd->h, codec_mode) != SAD_SL_OK) {
        snprintf(g_err, sizeof(g_err),
                 "SAD block codec must be 0 (text) or 1 (binary), got %d",
                 codec_mode);
        ssSetErrorStatus(S, g_err);
        sad_sl_destroy(bd->h);
        free(bd);
        return;
    }

    /* Valid before the first step: y(0) is the t = 0 state. */
    sad_sl_last_output(bd->h, bd->y);

    ssSetPWorkValue(S, 0, bd);
}

static void mdlOutputs(SimStruct* S, int_T tid) {
    BlockData* bd = (BlockData*)ssGetPWorkValue(S, 0);
    char err[ERRLEN];
    int n = 0, i;
    const PortSpec* pout;
    (void)tid;

    if (bd == NULL) return;

    if (bd->feedthrough) {
        int nin = 0;
        int k;
        const PortSpec* pin = in_ports(bd->kind, &nin);
        for (k = 0; k < nin; ++k) {
            const real_T* u = ssGetInputPortRealSignal(S, k);
            memcpy(&bd->u[pin[k].offset], u, (size_t)pin[k].width * sizeof(real_T));
        }
        if (sad_sl_eval(bd->h, bd->u, bd->y, err, sizeof(err)) != SAD_SL_OK) {
            snprintf(g_err, sizeof(g_err), "SAD block evaluation failed: %s", err);
            ssSetErrorStatus(S, g_err);
            return;
        }
    } else if (sad_sl_last_output(bd->h, bd->y) != SAD_SL_OK) {
        set_error(S, "SAD block has no output (handle not initialised)");
        return;
    }

    pout = out_ports(bd->kind, &n);
    for (i = 0; i < n; ++i) {
        real_T* y = ssGetOutputPortRealSignal(S, i);
        memcpy(y, &bd->y[pout[i].offset], (size_t)pout[i].width * sizeof(real_T));
    }
}

static void mdlUpdate(SimStruct* S, int_T tid) {
    BlockData* bd = (BlockData*)ssGetPWorkValue(S, 0);
    char err[ERRLEN];
    int nin = 0, i, rc;
    const PortSpec* pin;
    (void)tid;

    if (bd == NULL) return;

    if (bd->feedthrough) {
        /* The evaluation in mdlOutputs already produced the next state; adopt
         * it.  This is the commit half of the procedural step. */
        if (sad_sl_commit(bd->h, err, sizeof(err)) != SAD_SL_OK) {
            snprintf(g_err, sizeof(g_err), "SAD block step failed: %s", err);
            ssSetErrorStatus(S, g_err);
        }
        return;
    }

    pin = in_ports(bd->kind, &nin);
    for (i = 0; i < nin; ++i) {
        const real_T* u = ssGetInputPortRealSignal(S, i);
        memcpy(&bd->u[pin[i].offset], u, (size_t)pin[i].width * sizeof(real_T));
    }

    rc = sad_sl_step(bd->h, bd->u, bd->y, err, sizeof(err));
    if (rc != SAD_SL_OK) {
        /* A configuration error, an out-of-order call or a non-finite plant.
         * Physics faults inside the ACS are latched as phase = -1 and do not
         * reach this branch (contract/BLOCKS.md §3). */
        snprintf(g_err, sizeof(g_err), "SAD block step failed: %s", err);
        ssSetErrorStatus(S, g_err);
    }
}

static void mdlTerminate(SimStruct* S) {
    BlockData* bd = (BlockData*)ssGetPWorkValue(S, 0);
    if (bd != NULL) {
        sad_sl_destroy(bd->h);
        free(bd);
        ssSetPWorkValue(S, 0, NULL);
    }
}

/* ------------------------------------------------------------------------- */
/* SimState: the handle is the state, so it is serialised as one byte buffer. */
/* ------------------------------------------------------------------------- */
static mxArray* mdlGetSimState(SimStruct* S) {
    BlockData* bd = (BlockData*)ssGetPWorkValue(S, 0);
    size_t need = 0;
    mxArray* out;

    if (bd == NULL) return mxCreateNumericMatrix(0, 0, mxUINT8_CLASS, mxREAL);
    if (sad_sl_save(bd->h, NULL, &need) != SAD_SL_OK || need == 0)
        return mxCreateNumericMatrix(0, 0, mxUINT8_CLASS, mxREAL);

    out = mxCreateNumericMatrix(1, (mwSize)need, mxUINT8_CLASS, mxREAL);
    if (out == NULL) return NULL;
    if (sad_sl_save(bd->h, (char*)mxGetData(out), &need) != SAD_SL_OK)
        return mxCreateNumericMatrix(0, 0, mxUINT8_CLASS, mxREAL);
    return out;
}

static void mdlSetSimState(SimStruct* S, const mxArray* in) {
    BlockData* bd = (BlockData*)ssGetPWorkValue(S, 0);
    char err[ERRLEN];
    char* text;
    size_t n;

    if (bd == NULL) { set_error(S, "SAD block cannot restore state before it starts"); return; }
    if (in == NULL || !mxIsUint8(in)) {
        set_error(S, "SAD block state is not a uint8 buffer (was it saved by this block?)");
        return;
    }

    n = (size_t)mxGetNumberOfElements(in);
    if (n == 0) return;

    text = (char*)malloc(n + 1);
    if (text == NULL) { set_error(S, "out of memory restoring the SAD block state"); return; }
    memcpy(text, mxGetData(in), n);
    text[n] = '\0';

    if (sad_sl_restore(bd->h, text, err, sizeof(err)) != SAD_SL_OK) {
        snprintf(g_err, sizeof(g_err), "SAD block could not restore its state: %s", err);
        ssSetErrorStatus(S, g_err);
    }
    free(text);
}

/* Required S-function trailer. */
#ifdef  MATLAB_MEX_FILE
#include "simulink.c"
#else
#include "cg_sfun.h"
#endif
