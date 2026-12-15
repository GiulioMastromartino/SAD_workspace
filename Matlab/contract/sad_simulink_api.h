/*
 * sad_simulink_api.h — the only interface between the SAD C++ library and
 * Simulink (or any other C consumer).  ABI version 11: the Lab 10 controllers
 * are their own component blocks (SAD_SL_BLOCK_CONTROLLER_DETUMBLE = 12 and
 * SAD_SL_BLOCK_CONTROLLER_POINTING = 13).  ABI 10 had the IMU as its own
 * component block (SAD_SL_BLOCK_IMU = 11), with the filter taking the measured
 * rate and publishing its bias-corrected `omega_hat`.
 *
 * Contract rules (see ../contract/BLOCKS.md for the prose version):
 *   - C99, no C++, no Eigen, no STL, no variable-length arrays.
 *   - No exception ever crosses this boundary; every call returns an int
 *     status and may write a human-readable message into `err`.
 *   - No global mutable state: every mutable object lives behind a handle.
 *   - All numbers are IEEE-754 double unless the field says otherwise.
 *   - Nothing here prints to stdout/stderr.
 *
 * Frame and unit conventions are in ../contract/CONVENTIONS.md.
 * Quaternions are Hamiltonian, scalar-LAST: q = [qx qy qz qw].
 * Unless stated otherwise, `q` is body-from-inertial (passive DCM).
 */

#ifndef SAD_SIMULINK_API_H
#define SAD_SIMULINK_API_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define SAD_SL_ABI_VERSION 11
#define SAD_SL_ERR_LEN     512
#define SAD_SL_MAX_THRUSTERS 12

/* Largest flat input/output vector over all block kinds.  A consumer may size
 * its staging buffers with these two constants instead of switching on kind.
 * 18 = the Lab 10 pointing controller, which takes q, w, q_d, omega_d,
 * omega_d_dot and the mode flag. */
#define SAD_SL_MAX_INPUTS  18
#define SAD_SL_MAX_OUTPUTS 39

/* ------------------------------------------------------------------ */
/* Status codes.  0 = success, anything else = failure.                */
/* ------------------------------------------------------------------ */
enum sad_sl_status {
    SAD_SL_OK             = 0,
    SAD_SL_ERR_ARGUMENT   = 1,  /* null pointer / bad length                  */
    SAD_SL_ERR_ABI        = 2,  /* header and binary disagree on the version  */
    SAD_SL_ERR_CONFIG     = 3,  /* a field is outside its valid range         */
    SAD_SL_ERR_STATE      = 4,  /* init/reset/restore not possible now        */
    SAD_SL_ERR_NUMERIC    = 5,  /* non-finite state produced                  */
    SAD_SL_ERR_INTERNAL   = 6   /* allocation or unexpected library failure   */
};

/* ------------------------------------------------------------------ */
/* Block kinds.  One binary serves every kind; `block_kind` selects it. */
/*                                                                     */
/* One block is one *component*: it owns exactly the state of that      */
/* component and exposes only its own ports.  Wiring the Tier B blocks  */
/* together reproduces the Tier A kernel step for step (see             */
/* contract/BLOCKS.md §6.4).                                            */
/* ------------------------------------------------------------------ */
enum sad_sl_block_kind {
    SAD_SL_BLOCK_PLANT_ACS   = 1,  /* scenario runner: sensors+ACS+actuators+plant */
    SAD_SL_BLOCK_PLANT       = 2,  /* wrench in, 13-state out                      */
    SAD_SL_BLOCK_THRUSTER    = 3,  /* wrench command in, jet throttles + fuel out  */
    SAD_SL_BLOCK_STARTRACKER = 4,  /* truth attitude/rate in, measurement out      */
    SAD_SL_BLOCK_CONTROLLER  = 5,  /* quaternion PD, one of three gain sets        */
    SAD_SL_BLOCK_SEQUENCER   = 6,  /* phase logic: detumble -> slew -> track       */
    SAD_SL_BLOCK_SUN         = 7,  /* time in, sun direction + pointing quaternion */
    SAD_SL_BLOCK_ORBIT_HOLD  = 8,  /* state in, commanded body force out       */
    SAD_SL_BLOCK_ESTIMATOR   = 9,  /* tracker + measured rate in, estimate out */
    SAD_SL_BLOCK_QUAT_ERR    = 10, /* two attitudes in, Euler difference out    */
    SAD_SL_BLOCK_IMU         = 11, /* truth rate in, gyro measurement + bias    */
    SAD_SL_BLOCK_CONTROLLER_DETUMBLE = 12, /* Lab 10 Task 1: u = -K (w - w_d)    */
    SAD_SL_BLOCK_CONTROLLER_POINTING = 13  /* Lab 10 Task 2: Lyapunov pointing  */
};

/* Mission phase encoding used by the `phase` output. */
enum sad_sl_phase {
    SAD_SL_PHASE_DETUMBLE = 0,
    SAD_SL_PHASE_SLEW     = 1,
    SAD_SL_PHASE_TRACK    = 2,
    SAD_SL_PHASE_FAULT    = -1   /* failed run: NaN state or budget exceeded     */
};

/* ------------------------------------------------------------------ */
/* Port geometry — frozen.  Appending a signal means appending to the  */
/* enum and bumping SAD_SL_ABI_VERSION.                                */
/*                                                                     */
/* PLANT_ACS:   u = 11 signals, y = 34 signals.                        */
/* PLANT:       u =  6 signals, y = 13 signals.                        */
/* THRUSTER:    u =  6 signals, y = 19 signals.                        */
/* STARTRACKER: u =  7 signals, y =  5 signals.                        */
/* CONTROLLER:  u = 12 signals, y =  3 signals.                        */
/* SEQUENCER:   u = 12 signals, y =  6 signals.                        */
/* SUN:         u =  4 signals, y =  7 signals.                        */
/* QUAT_ERR:    u =  8 signals, y =  3 signals.                        */
/* IMU:         u =  3 signals, y =  6 signals.                        */
/*                                                                     */
/* Direct feedthrough: the component kinds (THRUSTER .. QUAT_ERR) are   */
/* memoryless maps of (current input, state): y(k) uses u(k), and the   */
/* ABI exposes that as eval/commit.  PLANT and PLANT_ACS publish their  */
/* state, so y(k) is the state at the start of step k and uses the      */
/* wrench from step k-1.  See sad_sl_kind_feedthrough() and             */
/* contract/BLOCKS.md §6.                                               */
/* ------------------------------------------------------------------ */
enum sad_sl_acs_input {
    SAD_SL_U_F_EXT       = 0,   /* [0..2]  external body force  [N]    */
    SAD_SL_U_T_EXT       = 3,   /* [3..5]  external body torque [N m]  */
    SAD_SL_U_Q_CMD       = 6,   /* [6..9]  attitude override, scalar-last */
    SAD_SL_U_Q_CMD_EN    = 10,  /* [10]    1 = use Q_CMD as reference  */
    SAD_SL_U_ACS_COUNT   = 11
};

enum sad_sl_acs_output {
    SAD_SL_Y_T           = 0,   /*   0  simulation time                    [s]   */
    SAD_SL_Y_R           = 1,   /*   1  ECI position                       [m]   */
    SAD_SL_Y_V           = 4,   /*   2  ECI velocity                       [m/s] */
    SAD_SL_Y_Q           = 7,   /*   3  body-from-inertial, scalar-last          */
    SAD_SL_Y_W           = 11,  /*   4  body rate                          [rad/s] */
    SAD_SL_Y_FUEL        = 14,  /*   5  propellant used                     [kg]  */
    SAD_SL_Y_PHASE       = 15,  /*   6  see enum sad_sl_phase                    */
    SAD_SL_Y_SUN_ANG_DEG = 16,  /*   7  body +X to sun line                 [deg] */
    SAD_SL_Y_ATT_ERR_DEG = 17,  /*   8  attitude error to reference         [deg] */
    SAD_SL_Y_TAU_MAG     = 18,  /*   9  |commanded body torque|             [N m] */
    SAD_SL_Y_TAU_B       = 19,  /*  10  commanded body torque               [N m] */
    SAD_SL_Y_THR         = 22,  /*  11  12 throttle commands [0..1]               */
    SAD_SL_Y_EST_Q_HAT   = 34,  /*  12  estimated attitude, scalar-last             */
    SAD_SL_Y_EST_ERR_DEG = 38,  /*  13  attitude estimation error            [deg]  */
    SAD_SL_Y_ACS_COUNT   = 39
};

enum sad_sl_plant_input {
    SAD_SL_PLANT_U_F_B   = 0,   /* [0..2] body force   [N]   */
    SAD_SL_PLANT_U_T_B   = 3,   /* [3..5] body torque  [N m] */
    SAD_SL_PLANT_U_COUNT = 6
};

enum sad_sl_plant_output {
    SAD_SL_PLANT_Y_R     = 0,   /* [0..2]   ECI position [m]        */
    SAD_SL_PLANT_Y_V     = 3,   /* [3..5]   ECI velocity [m/s]      */
    SAD_SL_PLANT_Y_Q     = 6,   /* [6..9]   scalar-last             */
    SAD_SL_PLANT_Y_W     = 10,  /* [10..12] body rate    [rad/s]    */
    SAD_SL_PLANT_Y_COUNT = 13
};

/* THRUSTER: one solver step of the thruster set.  `F_des`/`T_des` are the
 * requested body wrench; the block allocates, clamps, fires the jets and
 * integrates the propellant.  mode 1 (direct torque) passes the wrench through
 * without firing anything and therefore without using fuel. */
enum sad_sl_thruster_input {
    SAD_SL_THR_U_F_DES   = 0,   /* [0..2]  requested body force  [N]   */
    SAD_SL_THR_U_T_DES   = 3,   /* [3..5]  requested body torque [N m] */
    SAD_SL_THR_U_COUNT   = 6
};

enum sad_sl_thruster_output {
    SAD_SL_THR_Y_F_B     = 0,   /* [0..2]   force actually produced  [N]   */
    SAD_SL_THR_Y_T_B     = 3,   /* [3..5]   torque actually produced [N m] */
    SAD_SL_THR_Y_THR     = 6,   /* [6..17]  throttle per jet [0..1], 12 wide */
    SAD_SL_THR_Y_FUEL    = 18,  /* [18]     propellant used so far    [kg]  */
    SAD_SL_THR_Y_COUNT   = 19
};

/* STARTRACKER: truth in, noisy measurement out.  `valid` is 0 when the rate
 * limit or a dropout suppresses the measurement; `q_meas` then holds the last
 * valid attitude (it is never a NaN). */
enum sad_sl_startracker_input {
    SAD_SL_ST_U_Q        = 0,   /* [0..3]  true body-from-inertial attitude  */
    SAD_SL_ST_U_W        = 4,   /* [4..6]  true body rate            [rad/s] */
    SAD_SL_ST_U_R        = 7,   /* [7..9]  orbit position, N frame      [m]  */
    SAD_SL_ST_U_SUN_N    = 10,  /* [10..12] Sun direction, N frame  (unit)   */
    SAD_SL_ST_U_COUNT    = 13
};

enum sad_sl_startracker_output {
    SAD_SL_ST_Y_Q_MEAS   = 0,   /* [0..3]  measured attitude, scalar-last    */
    SAD_SL_ST_Y_VALID    = 4,   /* [4]     1 = fresh measurement this step   */
    SAD_SL_ST_Y_COUNT    = 5
};

/* ESTIMATOR: the star-tracker attitude filter of EST-001 (scaled UKF).
 *
 * The IMU is *outside* the block, as its own component (SAD_SL_BLOCK_IMU):
 * this block takes the gyro's measured rate, not the truth rate, so it never
 * sees the truth it is estimating and the same filter can be fed a real
 * gyro, a laboratory recording or a different IMU model.
 *
 * `tau` is the control output.  The IMU rate source (the production one)
 * ignores it; the actuator and hybrid sources of EST-001 §7 use it as the
 * rigid-body model's input.  `est_valid` is 0 until the first measurement has
 * been fused.  `bias_hat` holds the second state slot (the gyro bias with the
 * IMU source, the rate error with the actuator source), and `omega_hat` is
 * the bias-corrected rate the filter propagated with -- the rate estimate a
 * control law would use when it runs on the estimate rather than on the gyro.
 *
 * The block is the always-on configuration (est_track_only = 0), one step
 * per sample at cfg.dt, i.e. the same order and rate as the ACS kernel. */
enum sad_sl_estimator_input {
    SAD_SL_EST_U_Q_MEAS     = 0,  /* [0..3]  tracker measurement, scalar-last  */
    SAD_SL_EST_U_VALID      = 4,  /* [4]     1 = fresh measurement this step   */
    SAD_SL_EST_U_OMEGA_MEAS = 5,  /* [5..7]  gyro measurement          [rad/s] */
    SAD_SL_EST_U_TAU        = 8,  /* [8..10] commanded body torque      [N m]  */
    SAD_SL_EST_U_COUNT      = 11
};

enum sad_sl_estimator_output {
    SAD_SL_EST_Y_Q_HAT      = 0,  /* [0..3]  estimated attitude, scalar-last   */
    SAD_SL_EST_Y_VALID      = 4,  /* [4]     1 = the filter is initialised     */
    SAD_SL_EST_Y_BIAS       = 5,  /* [5..7]  second state slot (see above)     */
    SAD_SL_EST_Y_OMEGA_HAT  = 8,  /* [8..10] bias-corrected rate       [rad/s] */
    SAD_SL_EST_Y_MEMBER     = 11, /* [11]    published bank member (0..3)      */
    SAD_SL_EST_Y_COUNT      = 12
};

/* IMU: the gyro as its own component block.  `w` is the true body rate and
 * the block applies the selected IMU model's turn-on bias, angle random walk
 * and bias random walk (cfg.seed seeds its RNG, so the same seed reproduces a
 * run and the same numbers the ACS kernel's internal gyro produces).
 * `imu_model` selects 0 = the project IMU (Basilisk-style) or 1 = the Safran
 * STIM277H of the flight hardware.
 *
 * `bias` is the true bias the model injected this step.  When the filter runs
 * behind this block, bias_hat converges to it -- the pair is what a bias
 * calibration or an estimator consistency check needs. */
enum sad_sl_imu_input {
    SAD_SL_IMU_U_W         = 0,   /* [0..2]  true body rate           [rad/s] */
    SAD_SL_IMU_U_COUNT     = 3
};

enum sad_sl_imu_output {
    SAD_SL_IMU_Y_OMEGA_MEAS = 0,  /* [0..2]  measured body rate       [rad/s] */
    SAD_SL_IMU_Y_BIAS       = 3,  /* [3..5]  true bias this step      [rad/s] */
    SAD_SL_IMU_Y_COUNT      = 6
};

/* Lab 10 Task 1: proportional detumbling law, u = -K (omega_hat - omega_d).
 * `K` is a diagonal gain (cfg.lab_detumble_K); `omega_d` is zero in the lab but
 * is an input so the block matches the reference Sum.  The torque is not
 * saturated: the actuator chain owns tau_max and the reference u_id is unsat. */
enum sad_sl_lab_detumble_input {
    SAD_SL_LDET_U_W       = 0,   /* [0..2]  measured/true body rate [rad/s] */
    SAD_SL_LDET_U_W_REF   = 3,   /* [3..5]  reference body rate     [rad/s] */
    SAD_SL_LDET_U_COUNT   = 6
};

enum sad_sl_lab_detumble_output {
    SAD_SL_LDET_Y_TAU     = 0,   /* [0..2]  commanded body torque   [N m]   */
    SAD_SL_LDET_Y_W_E     = 3,   /* [3..5]  rate error              [rad/s] */
    SAD_SL_LDET_Y_COUNT   = 6
};

/* Lab 10 Task 2: Lyapunov pointing / tracking law.
 *
 *   q_e = conj(q_d) (x) q_hat,  A_e = A(q_e),  omega_e = omega_hat - A_e omega_d
 *   u   = -k1 omega_e - 2 k2 q4e q_e,v + omega_hat x (J omega_hat)
 *         + J (A_e omega_d_dot - omega_e x (A_e omega_d))
 *
 * `mode` is the lab's mode logic: 1 = pointing (the law above), 0 = rate
 * damping only (u = -k1 omega_hat, used before the attitude estimate is
 * initialised).  `q_e` and `omega_e` are published for parity with the
 * reference `Attitude_error` subsystem.  Again, no saturation in the block. */
enum sad_sl_lab_pointing_input {
    SAD_SL_LPT_U_Q        = 0,   /* [0..3]  attitude estimate, scalar-last    */
    SAD_SL_LPT_U_W        = 4,   /* [4..6]  body rate                [rad/s]  */
    SAD_SL_LPT_U_Q_D      = 7,   /* [7..10] reference attitude, scalar-last   */
    SAD_SL_LPT_U_W_D      = 11,  /* [11..13] reference rate, reference axes   */
    SAD_SL_LPT_U_W_D_DOT  = 14,  /* [14..16] reference angular acceleration   */
    SAD_SL_LPT_U_MODE     = 17,  /* [17]    >0.5 pointing, else rate damping        */
    SAD_SL_LPT_U_COUNT    = 18
};

enum sad_sl_lab_pointing_output {
    SAD_SL_LPT_Y_TAU      = 0,   /* [0..2]  commanded body torque     [N m]  */
    SAD_SL_LPT_Y_Q_E      = 3,   /* [3..6]  error quaternion, scalar-last     */
    SAD_SL_LPT_Y_W_E      = 7,   /* [7..9]  body-frame rate error     [rad/s] */
    SAD_SL_LPT_Y_COUNT    = 10
};

/* CONTROLLER: quaternion PD, gain set chosen by `mode` (0 detumble, 1 slew,
 * 2 track).  The torque is saturated at cfg.tau_max, exactly like the ACS. */
enum sad_sl_controller_input {
    SAD_SL_PD_U_Q        = 0,   /* [0..3]   current attitude, scalar-last    */
    SAD_SL_PD_U_W        = 4,   /* [4..6]   current body rate       [rad/s]  */
    SAD_SL_PD_U_Q_DES    = 7,   /* [7..10]  reference attitude, scalar-last  */
    SAD_SL_PD_U_MODE     = 11,  /* [11]     0 detumble, 1 slew, 2 track      */
    SAD_SL_PD_U_COUNT    = 12
};

enum sad_sl_controller_output {
    SAD_SL_PD_Y_TAU      = 0,   /* [0..2]   commanded body torque   [N m]    */
    SAD_SL_PD_Y_COUNT    = 3
};

/* SEQUENCER: the mission phase logic alone.  `t` is not used for the phase
 * decision (the sequencer owns its phase clock, as the kernel does); it is
 * exposed so traces can be aligned with a clock. */enum sad_sl_sequencer_input {
    SAD_SL_SEQ_U_Q       = 0,   /* [0..3]   current attitude, scalar-last    */
    SAD_SL_SEQ_U_W       = 4,   /* [4..6]   current body rate       [rad/s]  */
    SAD_SL_SEQ_U_Q_SUN   = 7,   /* [7..10]  sun-pointing attitude, scalar-last */
    SAD_SL_SEQ_U_T       = 11,  /* [11]     simulation time          [s]     */
    SAD_SL_SEQ_U_COUNT   = 12
};

enum sad_sl_sequencer_output {
    SAD_SL_SEQ_Y_Q_DES   = 0,   /* [0..3]   attitude reference for this phase */
    SAD_SL_SEQ_Y_MODE    = 4,   /* [4]      controller mode 0/1/2            */
    SAD_SL_SEQ_Y_PHASE   = 5,   /* [5]      see enum sad_sl_phase            */
    SAD_SL_SEQ_Y_COUNT   = 6
};

/* SUN: pure function of (time, roll reference).  `roll_ref` is the inertial
 * direction used to pin the roll about the sun line: the kernel feeds the
 * current body +Y axis, so a loop that mirrors the kernel must compute it
 * from the plant attitude (see contract/BLOCKS.md §7). */
enum sad_sl_sun_input {
    SAD_SL_SUN_U_T       = 0,   /* [0]      simulation time          [s]     */
    SAD_SL_SUN_U_ROLL_REF = 1,  /* [1..3]   roll reference, inertial         */
    SAD_SL_SUN_U_COUNT   = 4
};

enum sad_sl_sun_output {
    SAD_SL_SUN_Y_N       = 0,   /* [0..2]   sun direction, inertial frame    */
    SAD_SL_SUN_Y_Q       = 3,   /* [3..6]   sun-pointing attitude, scalar-last */
    SAD_SL_SUN_Y_COUNT   = 7
};

/* ORBIT_HOLD: the in-flight radius hold (REQ-001 option b).  It turns the
 * radius error into a commanded body force; the thruster set then splits
 * that force between the jets.  A memoryless map of the orbital state. */
enum sad_sl_orbit_hold_input {
    SAD_SL_OH_U_R        = 0,   /* [0..2]  ECI position                  [m]  */
    SAD_SL_OH_U_V        = 3,   /* [3..5]  ECI velocity                  [m/s]*/
    SAD_SL_OH_U_Q        = 6,   /* [6..9]  body-from-inertial attitude, scalar-last */
    SAD_SL_OH_U_COUNT    = 10
};

enum sad_sl_orbit_hold_output {
    SAD_SL_OH_Y_F_B      = 0,   /* [0..2]  commanded body force            [N]  */
    SAD_SL_OH_Y_RAD_ERR  = 3,   /* [3]     |r| - r_ref                    [m]  */
    SAD_SL_OH_Y_A_ERR    = 4,   /* [4]     a - r_ref (energy error)        [m]  */
    SAD_SL_OH_Y_COUNT    = 5
};

/* QUAT_ERR: the attitude difference between two quaternions, as the three
 * Euler angles of the rotation that takes `q_ref` to `q`:
 *
 *     q_err = q (x) conj(q_ref)        shortest path (qw >= 0)
 *
 * The angles are the ZYX (yaw-pitch-roll) angles of q_err, i.e. the same
 * triple MATLAB's quat2eul(q_err,'ZYX') returns, wrapped to (-pi, pi] and
 * scaled to arcseconds.  An attitude that differs from the reference by +d on
 * an axis reads as +d, so the output is q - q_ref.  The block is memoryless:
 * no configuration beyond `dt`, no state, and therefore no latency in a
 * validation loop. */
enum sad_sl_quat_err_input {
    SAD_SL_QE_U_Q_REF = 0,      /* [0..3]  reference attitude, scalar-last   */
    SAD_SL_QE_U_Q     = 4,      /* [4..7]  measured attitude, scalar-last    */
    SAD_SL_QE_U_COUNT = 8
};

enum sad_sl_quat_err_output {
    SAD_SL_QE_Y_YAW   = 0,   /* yaw difference   [arcsec] */
    SAD_SL_QE_Y_PITCH = 1,   /* pitch difference [arcsec] */
    SAD_SL_QE_Y_ROLL  = 2,   /* roll difference  [arcsec] */
    SAD_SL_QE_Y_COUNT = 3
};

/* ------------------------------------------------------------------ */
/* Configuration.  POD, fixed size, mask-dialog friendly.              */
/*                                                                     */
/* Use sad_sl_config_default() to obtain the validated 6U mission      */
/* preset, then override only what the user changed.  Never rely on a  */
/* zero-initialised struct: many zeros are invalid (e.g. mass, dt).    */
/* ------------------------------------------------------------------ */
typedef struct sad_sl_config {
    int    abi_version;                     /* must be SAD_SL_ABI_VERSION  */
    int    block_kind;                      /* enum sad_sl_block_kind      */

    /* ---- time ---------------------------------------------------- */
    double dt;                              /* sample time [s], default 0.1 */
    int    max_steps;                       /* 0 = unlimited               */
    /* The settle phase (detumble + slew) is integrated and sensed faster
     * than the control loop: the attitude loop runs at 8-13 rad/s, which at
     * dt=0.1 s is 0.8-1.3 rad of phase advance per sample.  The plant (and
     * the star tracker / IMU / attitude filter) run at dt/settle_substeps
     * while the controller keeps the interval dt.
     *   settle_substeps    plant sub-steps per control interval (10 -> 100 Hz)
     *   settle_ctrl_decim  plant sub-steps between control updates
     *                      (10 -> the control stays at 10 Hz; 1 -> 100 Hz) */
    int    settle_substeps;               /* plant sub-steps per control interval */
    int    settle_ctrl_decim;             /* plant sub-steps between control updates */

    /* ---- orbit --------------------------------------------------- */
    double R_orbit;                         /* circular radius [m]         */
    double mu;                              /* gravitational parameter     */

    /* ---- spacecraft ---------------------------------------------- */
    double mass;                            /* [kg]                        */
    /* The plant's initial orbital state.  Zero means "the nominal circular
     * orbit at R_orbit"; the Monte-Carlo model sets it to the dispersed
     * injection state drawn from the shared dispersion law. */
    double r0[3];                           /* ECI position          [m]   */
    double v0[3];                           /* ECI velocity          [m/s] */
    double inertia[9];                      /* row-major 3x3 [kg m^2]      */
    double q0[4];                           /* initial attitude            */
    double w0[3];                           /* initial body rate [rad/s]   */
    int    gravity_gradient;                /* 1 = include GG torque       */

    /* ---- control ------------------------------------------------- */
    double K_det,  P_det,  Ki_det;
    double K_slew, P_slew, Ki_slew;
    double K_track, P_track, Ki_track;
    double nominal_inertia[3];              /* diag used by implicit_dt    */
    int    implicit_pd;
    int    implicit_track_only;
    double tau_max;                         /* [N m]                       */

    /* ---- Lab 10 controllers -------------------------------------- */
    /* Task 1: diagonal gain of u = -K (omega_hat - omega_d) [N m s]. */
    double lab_detumble_K[3];
    /* Task 2: Lyapunov gains and the diagonal inertia J of the law. */
    double lab_point_k1;                    /* [N m s/rad]                 */
    double lab_point_k2;                    /* [N m/rad]                   */
    double lab_point_inertia[3];            /* diag J [kg m^2]             */

    /* ---- mission ------------------------------------------------- */
    double detumble_rate_tol;               /* [rad/s]                     */
    double detumble_time_min;               /* [s]                         */
    double slew_angle_tol;                  /* [rad]                       */
    double slew_rate_tol;                   /* [rad/s]                     */
    double q_slew[4];                       /* slew target, scalar-last    */
    double t_settle_budget;                 /* detumble+slew budget [s]    */
    double t_track;                         /* track duration [s], 0=2 orb */
    double t_timeout_extra;                 /* grace before fault [s]      */

    /* ---- actuators ----------------------------------------------- */
    int    n_thr;                           /* 1..SAD_SL_MAX_THRUSTERS     */
    double thr_pos[3 * SAD_SL_MAX_THRUSTERS];  /* body-frame positions [m] */
    double thr_dir[3 * SAD_SL_MAX_THRUSTERS];  /* unit exhaust directions  */
    double thr_tmax[SAD_SL_MAX_THRUSTERS];     /* max thrust [N]           */
    double isp;                             /* [s]                         */
    double g0;                              /* [m/s^2]                     */
    int    thruster_mode;                   /* 0 pseudo-inv, 1 torque, 2 pair,
                                             * 3 L1 block (production)        */
    int    cached_alloc;                    /* 1 = precompute pseudo-inverse */
    /* ---- orbit radius hold (REQ-001 option b) ------------------- */
    int    orbit_hold;                      /* 1 = hold the radius in flight  */
    double orbit_hold_deadband_m;           /* radial deadband [m]           */
    double orbit_hold_a_deadband_m;         /* energy deadband [m]           */
    double orbit_hold_k_a;                  /* energy servo gain [1/s^2]     */
    double orbit_hold_k_x;                  /* radial position gain [1/s^2]  */
    double orbit_hold_k_xd;                 /* radial rate gain [1/s]        */
    double orbit_hold_max_accel;            /* acceleration limit [m/s^2]     */
    /* ---- attitude estimator (EST-001) --------------------------- */
    int    att_ukf;                         /* 1 = run the star-tracker + IMU
                                             *     scaled unscented Kalman filter */
    int    est_track_only;                  /* 1 = only in the track phase    */
    double ukf_alpha;                       /* sigma-point spread            */
    double ukf_beta;                        /* sigma-point parameter (2.0)    */
    double ukf_kappa;                       /* sigma-point parameter (0.0)    */
    double ukf_gamma;                       /* process-noise scale            */
    double ukf_q_obs;                       /* measurement noise var [rad^2]  */
    double ukf_q_gyro;                      /* attitude random walk           */
    double ukf_q_bias;                      /* gyro bias random walk          */
    double ukf_p0_att;                      /* initial attitude var [rad^2]   */
    double ukf_p0_bias;                     /* initial bias var               */
    double ukf_gate_sigma;                  /* innovation gate [sigma]        */
    double ukf_gate_bias_sigma;             /* bias-update gate [sigma]       */

    /* ---- sensors ------------------------------------------------- */
    double st_sigma;                        /* star tracker noise [rad]    */
    double st_rate_cap;                     /* [rad/s]                     */
    double st_dropout;                      /* probability [0..1]          */
    /* Terma T1 acquisition/failure model (ABI 6 extension) */
    double st_acq_rate;                     /* acquisition rate [Hz], 0 = off */
    double st_acq_rate_sigma;               /* acquisition interval jitter [s], 3-sigma */
    double st_failure_rate;                 /* failure hazard [1/s]        */
    double st_reacq_time;                   /* reacquisition time [s]      */
    double st_reacq_time_sigma;             /* reacquisition time jitter [s], 3-sigma */
    unsigned int seed;                      /* RNG seed (deterministic)    */

    /* ---- Monte-Carlo dispersion ------------------------------------ */
    /* The 3-sigma envelopes of the injection dispersion.  The draws come
     * from cpp/simulation/sad_dispersion.cpp -- the same law the batch uses. */
    double disp_r_m;                        /* injection position envelope [m]   */
    double disp_v_mps;                      /* injection velocity envelope [m/s] */

    /* ---- environment --------------------------------------------- */
    double sun_distance;                    /* [m]                         */
    double sun_year;                        /* [s]                         */
    double sun_phase0;                      /* [rad]                       */
    double sun_roll_ref[3];                 /* initial roll reference      */

    /* ---- ABI 6: capabilities from the newer kernel ---------------- */
    /* sensor models */
    int    imu_model;                       /* 0 = Basilisk, 1 = Safran STIM277H */
    int    star_tracker_model;              /* 0 = Basilisk, 1 = Terma T1 */
    /* pointing target (point_mode 0 = sun, 1 = Earth) */
    int    point_mode;                      /* 0 = sun, 1 = Earth */
    int    earth_pointing_zenith;           /* 1 = zenith instead of nadir */
    double earth_target_lon_deg;            /* Earth target longitude [deg] */
    double earth_target_lat_deg;            /* Earth target latitude  [deg] */
    /* estimator / controller options */
    int    qraukf;                          /* 1 = use QRAUKF instead of att_ukf */
    /* QRAUKF tuning (mirror of the scaled-UKF block above) */
    double qraukf_alpha;
    double qraukf_beta;
    double qraukf_kappa;
    double qraukf_gamma;
    double qraukf_q_obs;
    double qraukf_q_gyro;
    double qraukf_q_bias;
    double qraukf_p0_att;
    double qraukf_p0_bias;
    double qraukf_gate_sigma;
    double qraukf_gate_bias_sigma;
    int    qraukf_rate_source;              /* 0 = IMU, 1 = actuator, 2 = both */
    int    qraukf_adapt;                    /* 1 = on-line adaptation */
    double qraukf_rho;                      /* adaptation forgetting factor */
    double qraukf_huber_delta;              /* Huber threshold [sigma] */

    /* ---- attitude filter bank (Lab 2 Task 6 pattern) ----------------------
     * est_bank_n = 1 is the single filter above.  n > 1 adds members 1..3,
     * scheduled on the measured rate (deg/s) and the age of the last fused
     * frame (s).  A bank member is always a QRAUKF. */
    int    est_bank_n;                      /* 1..4 total filters */
    double bank_w_lo;                       /* full tracker performance [deg/s] */
    double bank_w_hi;                       /* tracker blind above     [deg/s] */
    double bank_coast_enter;                /* age of the last frame [s] */
    double bank_coast_exit;                 /* hysteresis [s] */
    int    bank_handover;                   /* 1 = copy into a cold member */
    /* member k (k = 1..3): the QRAUKF knobs that move the estimate */
    double bank1_alpha, bank1_gamma, bank1_q_obs, bank1_q_gyro, bank1_q_bias,
           bank1_rho, bank1_delta;
    double bank2_alpha, bank2_gamma, bank2_q_obs, bank2_q_gyro, bank2_q_bias,
           bank2_rho, bank2_delta;
    double bank3_alpha, bank3_gamma, bank3_q_obs, bank3_q_gyro, bank3_q_bias,
           bank3_rho, bank3_delta;
    int    ctrl_use_est;                    /* 1 = controller uses q_hat */
    int    ctrl_predict;                    /* 1 = predict q_hat forward */
    int    lqg_ordering;                    /* 1 = filter before controller */
    int    ctrl_use_est_rate;               /* 1 = use omega_hat */
    int    ctrl_delay;                      /* 1 = delay controller input */
    int    feedforward_mag;                 /* 1 = magnetic feedforward torque */
    /* disturbance sources (gravity_gradient is already exposed above) */
    int    disturbance_drag;                /* 1 = aerodynamic drag */
    int    disturbance_magnetic;            /* 1 = magnetic dipole */
    int    disturbance_third_body;          /* 1 = third body (Sun/Moon) */
    int    disturbance_solar_radiation;     /* 1 = solar radiation pressure */
    /* live environment (NRLMSISE-00 + IGRF-13) */
    int    external_environment;            /* 1 = install the provider */
    int    external_environment_epoch_year; /* UTC year of t = 0 */
    int    external_environment_epoch_doy;  /* day of year of t = 0 */
    double external_environment_epoch_sec;  /* seconds of day of t = 0 */
} sad_sl_config;

/* ------------------------------------------------------------------ */
/* Opaque instance.  One handle == one independent simulation.         */
/* ------------------------------------------------------------------ */
typedef struct sad_sl_handle sad_sl_handle;

/* ------------------------------------------------------------------ */
/* Build identity                                                      */
/* ------------------------------------------------------------------ */
int         sad_sl_abi_version(void);
const char* sad_sl_build_info(void);   /* "0.3.0 abi3 clang-21 O3 Release" */

/* Fills `*cfg` with the validated 6U mission preset (never fails). */
void sad_sl_config_default(sad_sl_config* cfg);

/* Returns SAD_SL_OK or SAD_SL_ERR_CONFIG with a specific message.
 * Pure function: safe to call from mdlInitializeSizes and from a mask callback. */
int sad_sl_config_validate(const sad_sl_config* cfg, char* err, size_t errlen);

/* Port widths implied by the configuration.  Pure functions. */
int sad_sl_input_width(const sad_sl_config* cfg);
int sad_sl_output_width(const sad_sl_config* cfg);

/* ------------------------------------------------------------------ */
/* Lifecycle                                                           */
/* ------------------------------------------------------------------ */
sad_sl_handle* sad_sl_create(void);
void           sad_sl_destroy(sad_sl_handle* h);

/* Configure and initialise.  `h` must not be NULL.
 * On failure the handle stays unusable but destructible: call reset/init
 * again after fixing the configuration. */
int sad_sl_init(sad_sl_handle* h, const sad_sl_config* cfg, char* err, size_t errlen);

/* Return to t = 0 with the configuration from the last successful init.
 * Also called implicitly by a Simulink re-init. */
int sad_sl_reset(sad_sl_handle* h, char* err, size_t errlen);

/* Advance exactly cfg.dt.  `u` may be NULL only if the block has no inputs.
 * `y` receives input_width()/output_width() doubles (see the enums above).
 * `y` may be NULL: the result is then only retrievable via sad_sl_last_output. */
int sad_sl_step(sad_sl_handle* h, const double* u, double* y, char* err, size_t errlen);

/* 1 for the memoryless component kinds (THRUSTER .. SUN), 0 for PLANT and
 * PLANT_ACS.  A Simulink gateway sets ssSetInputPortDirectFeedThrough() from
 * this predicate. */
int sad_sl_kind_feedthrough(int kind);

/* Select the internal state codec used by sad_sl_eval()/sad_sl_commit().
 *   0 (default)  the textual, self-describing blob shared with sad_sl_save()
 *   1            a fixed-size binary snapshot (a few hundred ns per copy)
 * Both restore the exact same bits; mode 1 only removes the decimal formatting
 * and parsing from the Simulink per-step path.  sad_sl_save()/restore() are
 * unaffected: they always emit and accept the text blob (SimState, Fast
 * Restart, golden runs).  Call it after sad_sl_create() and before the first
 * eval; changing it with an evaluation pending returns SAD_SL_ERR_STATE. */
int sad_sl_set_codec(sad_sl_handle* h, int mode);

/* Evaluate a feedthrough kind from the current inputs and state *without*
 * advancing the state, and return y(k).  sad_sl_commit() then advances the
 * state to the value produced by that evaluation.  A gateway calls eval from
 * mdlOutputs and commit from mdlUpdate, which gives the component the same
 * u(k)-in / y(k)-out timing as the kernel's procedural step.  Only valid for
 * feedthrough kinds; returns SAD_SL_ERR_STATE for PLANT and PLANT_ACS. */
int sad_sl_eval(sad_sl_handle* h, const double* u, double* y, char* err, size_t errlen);
int sad_sl_commit(sad_sl_handle* h, char* err, size_t errlen);

/* Copy the most recent output vector without advancing time.  This is what
 * mdlOutputs calls, so that outputs are idempotent and no algebraic loop can
 * form.  Valid immediately after init: before the first step it returns the
 * t = 0 state, so a discrete block can be queried at t = 0. */
int sad_sl_last_output(const sad_sl_handle* h, double* y);

/* ------------------------------------------------------------------ */
/* State serialisation (Simulink SimState / Fast Restart / golden runs) */
/*                                                                     */
/* Textual, NUL-terminated, self-describing blob.  Two-call convention: */
/*   sad_sl_save(h, NULL, &len)   -> writes the required length to len   */
/*   sad_sl_save(h, buf, &len)    -> fills buf, sets len to bytes written*/
/* restore() requires the same configuration that produced the blob;    */
/* a configuration mismatch is reported, never silently accepted.       */
/* ------------------------------------------------------------------ */
int sad_sl_save(const sad_sl_handle* h, char* buf, size_t* len);
int sad_sl_restore(sad_sl_handle* h, const char* buf, char* err, size_t errlen);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* SAD_SIMULINK_API_H */
