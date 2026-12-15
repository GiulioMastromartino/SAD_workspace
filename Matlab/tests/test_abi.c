/*
 * test_abi.c — the C ABI, tested from plain C.
 *
 * Two things matter here and nothing else:
 *   1. a C program can include sad_simulink_api.h, link against the C++ library
 *      and drive a full simulation without seeing Eigen, STL or exceptions;
 *   2. the lifecycle rules of contract/BLOCKS.md §5 and the validation rules of
 *      §8 hold exactly as written.
 *
 * Build and run: ./run_abi_tests.sh
 */

#include "sad_simulink_api.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_checks = 0;
static int g_fail = 0;

#define CHECK(cond, ...)                                                      \
    do {                                                                      \
        ++g_checks;                                                           \
        if (!(cond)) {                                                        \
            ++g_fail;                                                         \
            printf("  FAIL %s:%d  ", __FILE__, __LINE__);                     \
            printf(__VA_ARGS__);                                              \
            printf("\n");                                                     \
        }                                                                     \
    } while (0)

#define CHECK_MSG_CONTAINS(err, needle)                                       \
    do {                                                                      \
        ++g_checks;                                                           \
        if (strstr((err), (needle)) == NULL) {                                \
            ++g_fail;                                                         \
            printf("  FAIL %s:%d  message \"%s\" does not mention \"%s\"\n",  \
                   __FILE__, __LINE__, (err), (needle));                      \
        }                                                                     \
    } while (0)

static void zeros(double* v, int n) {
    int i;
    for (i = 0; i < n; ++i) v[i] = 0.0;
}

static void print_section(const char* name) { printf("\n%s\n", name); }

/* ------------------------------------------------------------------------- */
static void test_identity(void) {
    print_section("identity");
    CHECK(sad_sl_abi_version() == SAD_SL_ABI_VERSION,
          "abi_version %d != %d", sad_sl_abi_version(), SAD_SL_ABI_VERSION);
    CHECK(sad_sl_build_info() != NULL && sad_sl_build_info()[0] != '\0',
          "build_info is empty");
    printf("  %s\n", sad_sl_build_info());
}

/* ------------------------------------------------------------------------- */
static void test_defaults_and_geometry(void) {
    sad_sl_config cfg;
    char err[SAD_SL_ERR_LEN];
    int rc;

    print_section("defaults and port geometry");

    memset(&cfg, 0, sizeof(cfg));
    sad_sl_config_default(&cfg);

    rc = sad_sl_config_validate(&cfg, err, sizeof(err));
    CHECK(rc == SAD_SL_OK, "default config rejected: %s", err);
    CHECK(cfg.abi_version == SAD_SL_ABI_VERSION, "default abi_version %d", cfg.abi_version);
    CHECK(cfg.block_kind == SAD_SL_BLOCK_PLANT_ACS, "default kind %d", cfg.block_kind);
    CHECK(cfg.dt == 0.1, "default dt %g", cfg.dt);
    CHECK(cfg.n_thr == 12, "default n_thr %d", cfg.n_thr);
    CHECK(fabs(cfg.mass - 8.0) < 1e-12, "default mass %g", cfg.mass);
    CHECK(cfg.q0[3] == 1.0, "default q0 not identity");

    CHECK(sad_sl_input_width(&cfg) == 11, "ACS input width %d", sad_sl_input_width(&cfg));
    CHECK(sad_sl_output_width(&cfg) == 39, "ACS output width %d", sad_sl_output_width(&cfg));

    cfg.block_kind = SAD_SL_BLOCK_PLANT;
    CHECK(sad_sl_input_width(&cfg) == 6, "plant input width %d", sad_sl_input_width(&cfg));
    CHECK(sad_sl_output_width(&cfg) == 13, "plant output width %d", sad_sl_output_width(&cfg));
    CHECK(sad_sl_config_validate(&cfg, err, sizeof(err)) == SAD_SL_OK,
          "plant-kind config rejected: %s", err);

    cfg.block_kind = SAD_SL_BLOCK_THRUSTER;
    CHECK(sad_sl_input_width(&cfg) == 6, "thruster input width %d", sad_sl_input_width(&cfg));
    CHECK(sad_sl_output_width(&cfg) == 19, "thruster output width %d",
          sad_sl_output_width(&cfg));

    cfg.block_kind = SAD_SL_BLOCK_STARTRACKER;
    CHECK(sad_sl_input_width(&cfg) == 13, "star-tracker input width %d",
          sad_sl_input_width(&cfg));
    CHECK(sad_sl_output_width(&cfg) == 5, "star-tracker output width %d",
          sad_sl_output_width(&cfg));

    cfg.block_kind = SAD_SL_BLOCK_CONTROLLER;
    CHECK(sad_sl_input_width(&cfg) == 12, "controller input width %d",
          sad_sl_input_width(&cfg));
    CHECK(sad_sl_output_width(&cfg) == 3, "controller output width %d",
          sad_sl_output_width(&cfg));

    cfg.block_kind = SAD_SL_BLOCK_SEQUENCER;
    CHECK(sad_sl_input_width(&cfg) == 12, "sequencer input width %d",
          sad_sl_input_width(&cfg));
    CHECK(sad_sl_output_width(&cfg) == 6, "sequencer output width %d",
          sad_sl_output_width(&cfg));

    cfg.block_kind = SAD_SL_BLOCK_SUN;
    CHECK(sad_sl_input_width(&cfg) == 4, "sun input width %d", sad_sl_input_width(&cfg));
    CHECK(sad_sl_output_width(&cfg) == 7, "sun output width %d", sad_sl_output_width(&cfg));

    cfg.block_kind = SAD_SL_BLOCK_QUAT_ERR;
    CHECK(sad_sl_input_width(&cfg) == 8, "quat-error input width %d",
          sad_sl_input_width(&cfg));
    CHECK(sad_sl_output_width(&cfg) == 3, "quat-error output width %d",
          sad_sl_output_width(&cfg));

    cfg.block_kind = SAD_SL_BLOCK_ESTIMATOR;
    CHECK(sad_sl_input_width(&cfg) == 11, "estimator input width %d",
          sad_sl_input_width(&cfg));
    CHECK(sad_sl_output_width(&cfg) == 12, "estimator output width %d",
          sad_sl_output_width(&cfg));

    cfg.block_kind = SAD_SL_BLOCK_IMU;
    CHECK(sad_sl_input_width(&cfg) == 3, "imu input width %d", sad_sl_input_width(&cfg));
    CHECK(sad_sl_output_width(&cfg) == 6, "imu output width %d", sad_sl_output_width(&cfg));

    /* every advertised kind validates with the preset, and the staging bounds
     * in the header really are the maximum over the kinds */
    for (int k = SAD_SL_BLOCK_PLANT_ACS; k <= SAD_SL_BLOCK_CONTROLLER_POINTING; ++k) {
        cfg.block_kind = k;
        CHECK(sad_sl_config_validate(&cfg, err, sizeof(err)) == SAD_SL_OK,
              "kind %d rejected with the preset: %s", k, err);
        CHECK(sad_sl_input_width(&cfg) <= SAD_SL_MAX_INPUTS,
              "kind %d needs %d inputs, SAD_SL_MAX_INPUTS is %d", k,
              sad_sl_input_width(&cfg), SAD_SL_MAX_INPUTS);
        CHECK(sad_sl_output_width(&cfg) <= SAD_SL_MAX_OUTPUTS,
              "kind %d needs %d outputs, SAD_SL_MAX_OUTPUTS is %d", k,
              sad_sl_output_width(&cfg), SAD_SL_MAX_OUTPUTS);
    }

    CHECK(sad_sl_input_width(NULL) == 0, "NULL config should have width 0");
    CHECK(sad_sl_output_width(NULL) == 0, "NULL config should have width 0");
}

/* ------------------------------------------------------------------------- */
static void test_validation(void) {
    sad_sl_config base;
    sad_sl_config cfg;
    char err[SAD_SL_ERR_LEN];

    print_section("validation messages");

    sad_sl_config_default(&base);

    /* ABI */
    cfg = base;
    cfg.abi_version = 99;
    memset(err, 0, sizeof(err));
    CHECK(sad_sl_config_validate(&cfg, err, sizeof(err)) == SAD_SL_ERR_ABI,
          "wrong ABI accepted");
    CHECK_MSG_CONTAINS(err, "abi_version");

    /* mass */
    cfg = base;
    cfg.mass = -1.0;
    memset(err, 0, sizeof(err));
    CHECK(sad_sl_config_validate(&cfg, err, sizeof(err)) == SAD_SL_ERR_CONFIG,
          "negative mass accepted");
    CHECK_MSG_CONTAINS(err, "mass");
    CHECK_MSG_CONTAINS(err, "-1");

    /* dt */
    cfg = base;
    cfg.dt = 0.0;
    CHECK(sad_sl_config_validate(&cfg, err, sizeof(err)) == SAD_SL_ERR_CONFIG,
          "dt = 0 accepted");
    CHECK_MSG_CONTAINS(err, "dt");

    cfg = base;
    cfg.dt = 11.0;
    CHECK(sad_sl_config_validate(&cfg, err, sizeof(err)) == SAD_SL_ERR_CONFIG,
          "dt = 11 accepted");

    /* block kind */
    cfg = base;
    cfg.block_kind = 99;
    CHECK(sad_sl_config_validate(&cfg, err, sizeof(err)) == SAD_SL_ERR_CONFIG,
          "block_kind 99 accepted");
    CHECK_MSG_CONTAINS(err, "block_kind");

    /* inertia: asymmetric, indefinite, singular */
    cfg = base;
    cfg.inertia[1] = 0.5;          /* I(0,1) != I(1,0) */
    CHECK(sad_sl_config_validate(&cfg, err, sizeof(err)) == SAD_SL_ERR_CONFIG,
          "asymmetric inertia accepted");
    CHECK_MSG_CONTAINS(err, "symmetric");

    cfg = base;
    cfg.inertia[0] = -1.0;
    CHECK(sad_sl_config_validate(&cfg, err, sizeof(err)) == SAD_SL_ERR_CONFIG,
          "negative diagonal accepted");

    cfg = base;
    cfg.inertia[0] = 0.0;
    cfg.inertia[4] = 0.0;
    cfg.inertia[8] = 0.0;
    CHECK(sad_sl_config_validate(&cfg, err, sizeof(err)) == SAD_SL_ERR_CONFIG,
          "singular inertia accepted");

    /* quaternion */
    cfg = base;
    cfg.q0[0] = cfg.q0[1] = cfg.q0[2] = cfg.q0[3] = 0.0;
    CHECK(sad_sl_config_validate(&cfg, err, sizeof(err)) == SAD_SL_ERR_CONFIG,
          "zero quaternion accepted");
    CHECK_MSG_CONTAINS(err, "q0");

    /* gains: negative, and all-zero phase */
    cfg = base;
    cfg.K_det = -1.0;
    CHECK(sad_sl_config_validate(&cfg, err, sizeof(err)) == SAD_SL_ERR_CONFIG,
          "negative gain accepted");
    CHECK_MSG_CONTAINS(err, "K_det");

    cfg = base;
    cfg.K_track = cfg.P_track = cfg.Ki_track = 0.0;
    CHECK(sad_sl_config_validate(&cfg, err, sizeof(err)) == SAD_SL_ERR_CONFIG,
          "all-zero track gains accepted");
    CHECK_MSG_CONTAINS(err, "K_track");

    /* thrusters */
    cfg = base;
    cfg.n_thr = 13;
    CHECK(sad_sl_config_validate(&cfg, err, sizeof(err)) == SAD_SL_ERR_CONFIG,
          "n_thr = 13 accepted");
    CHECK_MSG_CONTAINS(err, "n_thr");

    cfg = base;
    cfg.n_thr = 0;
    CHECK(sad_sl_config_validate(&cfg, err, sizeof(err)) == SAD_SL_ERR_CONFIG,
          "n_thr = 0 accepted");

    cfg = base;
    cfg.thr_dir[0] = cfg.thr_dir[1] = cfg.thr_dir[2] = 0.0;
    CHECK(sad_sl_config_validate(&cfg, err, sizeof(err)) == SAD_SL_ERR_CONFIG,
          "zero thruster direction accepted");
    CHECK_MSG_CONTAINS(err, "thr_dir");

    cfg = base;
    cfg.thr_tmax[3] = -0.1;
    CHECK(sad_sl_config_validate(&cfg, err, sizeof(err)) == SAD_SL_ERR_CONFIG,
          "negative tmax accepted");
    CHECK_MSG_CONTAINS(err, "thr_tmax");

    cfg = base;
    cfg.thruster_mode = 4;
    CHECK(sad_sl_config_validate(&cfg, err, sizeof(err)) == SAD_SL_ERR_CONFIG,
          "thruster_mode 4 accepted");

    cfg = base;
    cfg.thruster_mode = 2;
    cfg.n_thr = 8;
    CHECK(sad_sl_config_validate(&cfg, err, sizeof(err)) == SAD_SL_ERR_CONFIG,
          "pair allocator with 8 jets accepted");

    /* sensor / environment */
    cfg = base;
    cfg.st_dropout = 1.5;
    CHECK(sad_sl_config_validate(&cfg, err, sizeof(err)) == SAD_SL_ERR_CONFIG,
          "dropout 1.5 accepted");

    cfg = base;
    cfg.sun_distance = 0.0;
    CHECK(sad_sl_config_validate(&cfg, err, sizeof(err)) == SAD_SL_ERR_CONFIG,
          "zero sun distance accepted");

    /* the plant kind deliberately ignores the ACS half */
    cfg = base;
    cfg.block_kind = SAD_SL_BLOCK_PLANT;
    cfg.K_det = -1.0;
    cfg.tau_max = -1.0;
    CHECK(sad_sl_config_validate(&cfg, err, sizeof(err)) == SAD_SL_OK,
          "plant kind should ignore ACS fields: %s", err);

    /* Each Tier B kind validates only its own group, and does validate it. */
    cfg = base;
    cfg.block_kind = SAD_SL_BLOCK_THRUSTER;
    cfg.mass = -1.0;
    cfg.K_det = -1.0;
    cfg.detumble_rate_tol = -1.0;
    cfg.st_dropout = 2.0;
    cfg.sun_distance = 0.0;
    CHECK(sad_sl_config_validate(&cfg, err, sizeof(err)) == SAD_SL_OK,
          "thruster kind should ignore the other groups: %s", err);
    cfg.n_thr = 0;
    CHECK(sad_sl_config_validate(&cfg, err, sizeof(err)) == SAD_SL_ERR_CONFIG,
          "thruster kind accepted n_thr = 0");

    cfg = base;
    cfg.block_kind = SAD_SL_BLOCK_STARTRACKER;
    cfg.mass = -1.0;
    cfg.n_thr = 0;
    cfg.K_det = -1.0;
    cfg.sun_distance = 0.0;
    CHECK(sad_sl_config_validate(&cfg, err, sizeof(err)) == SAD_SL_OK,
          "star-tracker kind should ignore the other groups: %s", err);
    cfg.st_dropout = 2.0;
    CHECK(sad_sl_config_validate(&cfg, err, sizeof(err)) == SAD_SL_ERR_CONFIG,
          "star-tracker kind accepted dropout 2.0");

    cfg = base;
    cfg.block_kind = SAD_SL_BLOCK_CONTROLLER;
    cfg.mass = -1.0;
    cfg.n_thr = 0;
    cfg.detumble_rate_tol = -1.0;
    cfg.st_dropout = 2.0;
    cfg.sun_distance = 0.0;
    CHECK(sad_sl_config_validate(&cfg, err, sizeof(err)) == SAD_SL_OK,
          "controller kind should ignore the other groups: %s", err);
    cfg.K_det = -1.0;
    CHECK(sad_sl_config_validate(&cfg, err, sizeof(err)) == SAD_SL_ERR_CONFIG,
          "controller kind accepted K_det = -1");

    cfg = base;
    cfg.block_kind = SAD_SL_BLOCK_SEQUENCER;
    cfg.mass = -1.0;
    cfg.n_thr = 0;
    cfg.K_det = -1.0;
    cfg.st_dropout = 2.0;
    cfg.sun_distance = 0.0;
    CHECK(sad_sl_config_validate(&cfg, err, sizeof(err)) == SAD_SL_OK,
          "sequencer kind should ignore the other groups: %s", err);
    cfg.detumble_rate_tol = 0.0;
    CHECK(sad_sl_config_validate(&cfg, err, sizeof(err)) == SAD_SL_ERR_CONFIG,
          "sequencer kind accepted detumble_rate_tol = 0");

    cfg = base;
    cfg.block_kind = SAD_SL_BLOCK_SUN;
    cfg.mass = -1.0;
    cfg.n_thr = 0;
    cfg.K_det = -1.0;
    cfg.detumble_rate_tol = -1.0;
    cfg.st_dropout = 2.0;
    CHECK(sad_sl_config_validate(&cfg, err, sizeof(err)) == SAD_SL_OK,
          "sun kind should ignore the other groups: %s", err);
    cfg.sun_year = 0.0;
    CHECK(sad_sl_config_validate(&cfg, err, sizeof(err)) == SAD_SL_ERR_CONFIG,
          "sun kind accepted sun_year = 0");

    /* NULL pointer */
    CHECK(sad_sl_config_validate(NULL, err, sizeof(err)) == SAD_SL_ERR_ARGUMENT,
          "NULL config accepted");
}

/* ------------------------------------------------------------------------- */
static void test_lifecycle(void) {
    sad_sl_config cfg;
    sad_sl_handle* h;
    char err[SAD_SL_ERR_LEN];
    double y[SAD_SL_Y_ACS_COUNT];
    double u[SAD_SL_U_ACS_COUNT];
    int rc;

    print_section("lifecycle");

    sad_sl_config_default(&cfg);
    zeros(u, SAD_SL_U_ACS_COUNT);

    sad_sl_destroy(NULL);          /* must not crash */

    h = sad_sl_create();
    CHECK(h != NULL, "create returned NULL");

    /* before init */
    CHECK(sad_sl_step(h, u, y, err, sizeof(err)) == SAD_SL_ERR_STATE,
          "step before init did not return ERR_STATE");
    CHECK(sad_sl_reset(h, err, sizeof(err)) == SAD_SL_ERR_STATE,
          "reset before init did not return ERR_STATE");
    CHECK(sad_sl_last_output(h, y) == SAD_SL_ERR_STATE,
          "last_output before init did not return ERR_STATE");

    /* a failing init leaves the handle destructible and re-initialisable */
    {
        sad_sl_config bad = cfg;
        bad.mass = 0.0;
        CHECK(sad_sl_init(h, &bad, err, sizeof(err)) == SAD_SL_ERR_CONFIG,
              "init with bad mass succeeded");
        CHECK(sad_sl_step(h, u, y, err, sizeof(err)) == SAD_SL_ERR_STATE,
              "step after failed init did not return ERR_STATE");
    }

    rc = sad_sl_init(h, &cfg, err, sizeof(err));
    CHECK(rc == SAD_SL_OK, "init failed: %s", err);

    /* t = 0 state is available before the first step */
    rc = sad_sl_last_output(h, y);
    CHECK(rc == SAD_SL_OK, "last_output after init failed");
    CHECK(y[SAD_SL_Y_T] == 0.0, "t at init is %g", y[SAD_SL_Y_T]);
    CHECK(fabs(y[SAD_SL_Y_R] - 6978137.0) < 1e-6, "r_x at init is %g", y[SAD_SL_Y_R]);
    CHECK(y[SAD_SL_Y_Q + 3] == 1.0, "q_w at init is %g", y[SAD_SL_Y_Q + 3]);
    CHECK(y[SAD_SL_Y_PHASE] == SAD_SL_PHASE_DETUMBLE, "phase at init is %g",
          y[SAD_SL_Y_PHASE]);

    /* one step */
    rc = sad_sl_step(h, u, y, err, sizeof(err));
    CHECK(rc == SAD_SL_OK, "step failed: %s", err);
    CHECK(fabs(y[SAD_SL_Y_T] - 0.1) < 1e-12, "t after one step is %.17g", y[SAD_SL_Y_T]);
    CHECK(isnan(y[SAD_SL_Y_R]) == 0, "r is NaN");
    /* the orbit moves in +y at roughly 755 m per 0.1 s */
    CHECK(fabs(y[SAD_SL_Y_R + 1] - 755.7865) < 1.0, "r_y after one step is %g",
          y[SAD_SL_Y_R + 1]);
    CHECK(y[SAD_SL_Y_PHASE] >= 0, "phase after one step is %g", y[SAD_SL_Y_PHASE]);

    /* step with y == NULL is allowed; the result is still retrievable */
    rc = sad_sl_step(h, u, NULL, err, sizeof(err));
    CHECK(rc == SAD_SL_OK, "step with y == NULL failed: %s", err);
    {
        double y2[SAD_SL_Y_ACS_COUNT];
        CHECK(sad_sl_last_output(h, y2) == SAD_SL_OK, "last_output failed");
        CHECK(fabs(y2[SAD_SL_Y_T] - 0.2) < 1e-12, "t after two steps is %.17g",
              y2[SAD_SL_Y_T]);
    }

    /* NULL arguments */
    CHECK(sad_sl_step(h, NULL, y, err, sizeof(err)) == SAD_SL_ERR_ARGUMENT,
          "step with u == NULL did not return ERR_ARGUMENT");
    CHECK(sad_sl_init(NULL, &cfg, err, sizeof(err)) == SAD_SL_ERR_ARGUMENT,
          "init with NULL handle did not return ERR_ARGUMENT");
    CHECK(sad_sl_init(h, NULL, err, sizeof(err)) == SAD_SL_ERR_ARGUMENT,
          "init with NULL config did not return ERR_ARGUMENT");

    sad_sl_destroy(h);
}

/* ------------------------------------------------------------------------- */
static void test_determinism_and_save_restore(void) {
    sad_sl_config cfg;
    sad_sl_handle *a, *b;
    char err[SAD_SL_ERR_LEN];
    double u[SAD_SL_U_ACS_COUNT];
    double ya[SAD_SL_Y_ACS_COUNT], yb[SAD_SL_Y_ACS_COUNT];
    size_t len = 0;
    char* blob;
    int k;

    print_section("determinism, save/restore, independence");

    sad_sl_config_default(&cfg);
    zeros(u, SAD_SL_U_ACS_COUNT);

    a = sad_sl_create();
    b = sad_sl_create();
    CHECK(a && b, "create failed");
    CHECK(sad_sl_init(a, &cfg, err, sizeof(err)) == SAD_SL_OK, "init a: %s", err);
    CHECK(sad_sl_init(b, &cfg, err, sizeof(err)) == SAD_SL_OK, "init b: %s", err);

    /* two handles with the same config are bit-identical */
    for (k = 0; k < 20; ++k) {
        sad_sl_step(a, u, ya, err, sizeof(err));
        sad_sl_step(b, u, yb, err, sizeof(err));
    }
    CHECK(memcmp(ya, yb, sizeof(ya)) == 0, "identical configs diverged after 20 steps");

    /* save from a, restore into a fresh handle, continue: same trajectory */
    CHECK(sad_sl_save(a, NULL, &len) == SAD_SL_OK, "save length failed");
    CHECK(len > 0, "save length is 0");
    blob = (char*)malloc(len);
    CHECK(blob != NULL, "out of memory");
    if (blob != NULL) {
        size_t written = len;
        CHECK(sad_sl_save(a, blob, &written) == SAD_SL_OK, "save failed");
        CHECK(written == len, "save wrote %zu bytes, expected %zu", written, len);

        {
            sad_sl_handle* c = sad_sl_create();
            CHECK(c != NULL, "create c failed");
            CHECK(sad_sl_init(c, &cfg, err, sizeof(err)) == SAD_SL_OK, "init c: %s", err);
            CHECK(sad_sl_restore(c, blob, err, sizeof(err)) == SAD_SL_OK,
                  "restore failed: %s", err);

            /* continue both: the restored run must track the original */
            for (k = 0; k < 10; ++k) {
                sad_sl_step(a, u, ya, err, sizeof(err));
                sad_sl_step(c, u, yb, err, sizeof(err));
            }
            CHECK(memcmp(ya, yb, sizeof(ya)) == 0,
                  "restored run diverged from the original");

            /* a different configuration must be refused, not silently accepted */
            {
                sad_sl_config other = cfg;
                other.dt = 0.2;
                sad_sl_handle* d = sad_sl_create();
                CHECK(sad_sl_init(d, &other, err, sizeof(err)) == SAD_SL_OK,
                      "init d: %s", err);
                CHECK(sad_sl_restore(d, blob, err, sizeof(err)) == SAD_SL_ERR_STATE,
                      "restore into a different configuration was accepted");
                sad_sl_destroy(d);
            }
            sad_sl_destroy(c);
        }
        free(blob);
    }

    /* reset returns to t = 0 and reproduces the first step exactly */
    {
        double y0[SAD_SL_Y_ACS_COUNT];
        double y1[SAD_SL_Y_ACS_COUNT];
        sad_sl_handle* fresh = sad_sl_create();

        CHECK(sad_sl_init(fresh, &cfg, err, sizeof(err)) == SAD_SL_OK,
              "init fresh: %s", err);
        CHECK(sad_sl_step(fresh, u, y0, err, sizeof(err)) == SAD_SL_OK, "step fresh");
        sad_sl_destroy(fresh);

        CHECK(sad_sl_reset(a, err, sizeof(err)) == SAD_SL_OK, "reset a: %s", err);
        CHECK(sad_sl_last_output(a, y1) == SAD_SL_OK, "last_output after reset");
        CHECK(y1[SAD_SL_Y_T] == 0.0, "t after reset is %g", y1[SAD_SL_Y_T]);
        CHECK(sad_sl_step(a, u, y1, err, sizeof(err)) == SAD_SL_OK, "step after reset");
        CHECK(memcmp(y0, y1, sizeof(y0)) == 0, "reset did not reproduce the first step");

        /* and the reset handle must still agree with b, which never restarted */
        CHECK(sad_sl_last_output(b, y1) == SAD_SL_OK, "last_output b");
        CHECK(memcmp(y0, y1, sizeof(y0)) != 0, "internal: b should not be at the first step");
    }

    /* independence: b has not moved while a ran */
    CHECK(sad_sl_last_output(b, yb) == SAD_SL_OK, "last_output b");
    CHECK(fabs(yb[SAD_SL_Y_T] - 2.0) < 1e-12, "handle b moved to t = %g (expected 2.0)",
          yb[SAD_SL_Y_T]);

    sad_sl_destroy(a);
    sad_sl_destroy(b);
}

/* ------------------------------------------------------------------------- */
static void test_external_input(void) {
    sad_sl_config cfg;
    sad_sl_handle *h;
    char err[SAD_SL_ERR_LEN];
    double u[SAD_SL_U_ACS_COUNT];
    double y0[SAD_SL_Y_ACS_COUNT], y1[SAD_SL_Y_ACS_COUNT];

    print_section("external inputs reach the plant");

    sad_sl_config_default(&cfg);
    cfg.thruster_mode = 1;        /* direct torque: no jet quantisation */
    cfg.gravity_gradient = 0;
    cfg.w0[0] = cfg.w0[1] = cfg.w0[2] = 0.0;
    cfg.st_dropout = 0.0;
    cfg.st_sigma = 0.0;

    h = sad_sl_create();
    CHECK(sad_sl_init(h, &cfg, err, sizeof(err)) == SAD_SL_OK, "init: %s", err);

    /* baseline: no external torque, one step */
    zeros(u, SAD_SL_U_ACS_COUNT);
    CHECK(sad_sl_step(h, u, y0, err, sizeof(err)) == SAD_SL_OK, "step baseline");
    CHECK(sad_sl_reset(h, err, sizeof(err)) == SAD_SL_OK, "reset");

    /* same step, with 0.05 N m about +X injected */
    zeros(u, SAD_SL_U_ACS_COUNT);
    u[SAD_SL_U_T_EXT + 0] = 0.05;
    CHECK(sad_sl_step(h, u, y1, err, sizeof(err)) == SAD_SL_OK, "step with torque");

    CHECK(y1[SAD_SL_Y_W + 0] > y0[SAD_SL_Y_W + 0],
          "positive torque did not increase w_x (%.17g vs %.17g)",
          y1[SAD_SL_Y_W + 0], y0[SAD_SL_Y_W + 0]);
    CHECK(y1[SAD_SL_Y_W + 0] - y0[SAD_SL_Y_W + 0] > 1e-4,
          "torque had no measurable effect: dw = %g",
          y1[SAD_SL_Y_W + 0] - y0[SAD_SL_Y_W + 0]);

    /* q_cmd override: enabling it must change the reference, hence the torque */
    CHECK(sad_sl_reset(h, err, sizeof(err)) == SAD_SL_OK, "reset");
    zeros(u, SAD_SL_U_ACS_COUNT);
    u[SAD_SL_U_Q_CMD + 0] = 1.0;      /* 180 deg about X */
    u[SAD_SL_U_Q_CMD_EN] = 1.0;
    CHECK(sad_sl_step(h, u, y1, err, sizeof(err)) == SAD_SL_OK, "step with q_cmd");
    CHECK(fabs(y1[SAD_SL_Y_ATT_ERR_DEG] - 180.0) < 1.0,
          "att_err with a 180 deg override is %g deg, expected ~180",
          y1[SAD_SL_Y_ATT_ERR_DEG]);

    sad_sl_destroy(h);
}

/* ------------------------------------------------------------------------- */
static void test_plant_kind(void) {
    sad_sl_config cfg;
    sad_sl_handle* h;
    char err[SAD_SL_ERR_LEN];
    double u[SAD_SL_PLANT_U_COUNT];
    double y[SAD_SL_PLANT_Y_COUNT];
    double w_expected;

    print_section("Tier B: plant only");

    sad_sl_config_default(&cfg);
    cfg.block_kind = SAD_SL_BLOCK_PLANT;
    cfg.gravity_gradient = 0;
    cfg.w0[0] = cfg.w0[1] = cfg.w0[2] = 0.0;
    cfg.inertia[0] = 0.10;
    cfg.inertia[4] = 0.12;
    cfg.inertia[8] = 0.14;
    cfg.inertia[1] = cfg.inertia[2] = cfg.inertia[3] = 0.0;
    cfg.inertia[5] = cfg.inertia[6] = cfg.inertia[7] = 0.0;

    h = sad_sl_create();
    CHECK(sad_sl_init(h, &cfg, err, sizeof(err)) == SAD_SL_OK, "plant init: %s", err);

    zeros(u, SAD_SL_PLANT_U_COUNT);
    u[SAD_SL_PLANT_U_T_B + 0] = 0.05;

    CHECK(sad_sl_step(h, u, y, err, sizeof(err)) == SAD_SL_OK, "plant step: %s", err);
    w_expected = 0.05 * 0.1 / 0.10;
    CHECK(fabs(y[SAD_SL_PLANT_Y_W] - w_expected) < 1e-9,
          "w_x = %.17g, expected %.17g", y[SAD_SL_PLANT_Y_W], w_expected);

    /* the plant ignores the ACS half of the config */
    {
        double y2[SAD_SL_PLANT_Y_COUNT];
        CHECK(sad_sl_last_output(h, y2) == SAD_SL_OK, "plant last_output");
        CHECK(y2[SAD_SL_PLANT_Y_W] == y[SAD_SL_PLANT_Y_W],
              "last_output disagrees with step");
    }

    sad_sl_destroy(h);
}

/* ------------------------------------------------------------------------- */
/* Drive one Tier B kind through init, steps, save/restore and reset.         */
static void kind_roundtrip(sad_sl_config cfg, const double* u, int nout,
                           const char* name) {
    sad_sl_handle *a, *b;
    char err[SAD_SL_ERR_LEN];
    double ya[SAD_SL_MAX_OUTPUTS], yb[SAD_SL_MAX_OUTPUTS], y0[SAD_SL_MAX_OUTPUTS];
    size_t len = 0;
    char* blob;
    int k;

    a = sad_sl_create();
    b = sad_sl_create();
    CHECK(a != NULL && b != NULL, "%s: create failed", name);

    CHECK(sad_sl_init(a, &cfg, err, sizeof(err)) == SAD_SL_OK, "%s: init: %s", name, err);

    for (k = 0; k < 3; ++k) {
        CHECK(sad_sl_step(a, u, ya, err, sizeof(err)) == SAD_SL_OK,
              "%s: step %d: %s", name, k, err);
    }

    CHECK(sad_sl_save(a, NULL, &len) == SAD_SL_OK, "%s: save length failed", name);
    CHECK(len > 0, "%s: save length is 0", name);
    blob = (char*)malloc(len);
    CHECK(blob != NULL, "%s: out of memory", name);
    if (blob == NULL) { sad_sl_destroy(a); sad_sl_destroy(b); return; }

    {
        size_t w = len;
        CHECK(sad_sl_save(a, blob, &w) == SAD_SL_OK, "%s: save failed", name);
        CHECK(w == len, "%s: save wrote %zu of %zu bytes", name, w, len);
    }

    CHECK(sad_sl_init(b, &cfg, err, sizeof(err)) == SAD_SL_OK, "%s: init b: %s", name, err);
    CHECK(sad_sl_restore(b, blob, err, sizeof(err)) == SAD_SL_OK,
          "%s: restore: %s", name, err);

    CHECK(sad_sl_last_output(b, yb) == SAD_SL_OK, "%s: last_output b failed", name);
    CHECK(memcmp(ya, yb, (size_t)nout * sizeof(double)) == 0,
          "%s: last_output is not the saved one", name);

    for (k = 0; k < 3; ++k) {
        CHECK(sad_sl_step(a, u, ya, err, sizeof(err)) == SAD_SL_OK, "%s: step a", name);
        CHECK(sad_sl_step(b, u, yb, err, sizeof(err)) == SAD_SL_OK, "%s: step b", name);
        CHECK(memcmp(ya, yb, (size_t)nout * sizeof(double)) == 0,
              "%s: restored run diverged at step %d", name, k);
    }

    /* reset returns to t = 0 and reproduces the first step exactly */
    CHECK(sad_sl_reset(b, err, sizeof(err)) == SAD_SL_OK, "%s: reset: %s", name, err);
    CHECK(sad_sl_step(b, u, yb, err, sizeof(err)) == SAD_SL_OK, "%s: step after reset", name);
    {
        sad_sl_handle* fresh = sad_sl_create();
        CHECK(sad_sl_init(fresh, &cfg, err, sizeof(err)) == SAD_SL_OK,
              "%s: init fresh: %s", name, err);
        CHECK(sad_sl_step(fresh, u, y0, err, sizeof(err)) == SAD_SL_OK,
              "%s: step fresh", name);
        CHECK(memcmp(y0, yb, (size_t)nout * sizeof(double)) == 0,
              "%s: reset did not reproduce the first step", name);
        sad_sl_destroy(fresh);
    }

    free(blob);
    sad_sl_destroy(a);
    sad_sl_destroy(b);
}

static void test_tierb_kinds(void) {
    sad_sl_config cfg;
    sad_sl_handle* h;
    char err[SAD_SL_ERR_LEN];
    double u[SAD_SL_MAX_INPUTS];
    double y[SAD_SL_MAX_OUTPUTS];
    int k;

    print_section("Tier B: component blocks");

    /* ---- thruster set ---------------------------------------------------- */
    sad_sl_config_default(&cfg);
    cfg.block_kind = SAD_SL_BLOCK_THRUSTER;
    zeros(u, SAD_SL_THR_U_COUNT);
    u[SAD_SL_THR_U_F_DES + 2] = 1.0;     /* 1 N along body +Z */
    u[SAD_SL_THR_U_T_DES + 0] = 0.02;    /* 0.02 N m about +X */
    kind_roundtrip(cfg, u, SAD_SL_THR_Y_COUNT, "thruster");

    h = sad_sl_create();
    CHECK(sad_sl_init(h, &cfg, err, sizeof(err)) == SAD_SL_OK, "thruster init: %s", err);
    CHECK(sad_sl_step(h, u, y, err, sizeof(err)) == SAD_SL_OK, "thruster step: %s", err);
    CHECK(y[SAD_SL_THR_Y_FUEL] > 0.0, "thruster fired but used no fuel");
    {
        int i, any = 0;
        for (i = 0; i < 12; ++i) {
            CHECK(y[SAD_SL_THR_Y_THR + i] >= 0.0 && y[SAD_SL_THR_Y_THR + i] <= 1.0,
                  "throttle %d out of [0,1]: %g", i, y[SAD_SL_THR_Y_THR + i]);
            if (y[SAD_SL_THR_Y_THR + i] > 0.0) any = 1;
        }
        CHECK(any, "thruster command produced no firing");
    }

    /* the produced wrench follows the *clamped* allocation: the pseudo-inverse
     * solution may use negative thrusts, which the allocator clamps, so the
     * realised torque is a fraction of the request rather than exactly it. */
    CHECK(sad_sl_reset(h, err, sizeof(err)) == SAD_SL_OK, "thruster reset");
    zeros(u, SAD_SL_THR_U_COUNT);
    u[SAD_SL_THR_U_T_DES + 0] = 0.02;
    CHECK(sad_sl_step(h, u, y, err, sizeof(err)) == SAD_SL_OK,
          "thruster pure-torque step: %s", err);
    CHECK(y[SAD_SL_THR_Y_T_B + 0] > 0.0, "positive torque command produced no torque");
    CHECK(y[SAD_SL_THR_Y_T_B + 0] <= 0.02 + 1e-12,
          "allocated torque %.6g exceeds the request", y[SAD_SL_THR_Y_T_B + 0]);
    CHECK(fabs(y[SAD_SL_THR_Y_F_B + 0]) < 1e-9 &&
          fabs(y[SAD_SL_THR_Y_F_B + 1]) < 1e-9 &&
          fabs(y[SAD_SL_THR_Y_F_B + 2]) < 1e-9,
          "pure-torque command produced a net force");

    /* NaN input is loud for a block with no phase output */
    {
        double bad[SAD_SL_THR_U_COUNT];
        memcpy(bad, u, sizeof(bad));
        bad[SAD_SL_THR_U_F_DES + 0] = (double)NAN;
        CHECK(sad_sl_step(h, bad, y, err, sizeof(err)) == SAD_SL_ERR_NUMERIC,
              "NaN thruster input accepted");
        CHECK_MSG_CONTAINS(err, "NaN");
    }

    /* paired allocator is torque-only */
    {
        sad_sl_config pair = cfg;
        pair.thruster_mode = 2;
        CHECK(sad_sl_init(h, &pair, err, sizeof(err)) == SAD_SL_OK, "pair init: %s", err);
        zeros(u, SAD_SL_THR_U_COUNT);
        u[SAD_SL_THR_U_F_DES + 0] = 0.5;
        u[SAD_SL_THR_U_T_DES + 1] = 0.01;
        CHECK(sad_sl_step(h, u, y, err, sizeof(err)) == SAD_SL_ERR_CONFIG,
              "paired allocator accepted a force command");
        CHECK_MSG_CONTAINS(err, "torque-only");
        zeros(u, SAD_SL_THR_U_COUNT);
        u[SAD_SL_THR_U_T_DES + 1] = 0.01;
        CHECK(sad_sl_step(h, u, y, err, sizeof(err)) == SAD_SL_OK,
              "paired allocator step: %s", err);
        CHECK(y[SAD_SL_THR_Y_THR + 4] > 0.0 || y[SAD_SL_THR_Y_THR + 7] > 0.0,
              "paired allocator did not fire the +Y pair");
    }

    /* direct-torque mode spends no fuel */
    {
        sad_sl_config direct = cfg;
        direct.thruster_mode = 1;
        CHECK(sad_sl_init(h, &direct, err, sizeof(err)) == SAD_SL_OK,
              "direct init: %s", err);
        CHECK(sad_sl_step(h, u, y, err, sizeof(err)) == SAD_SL_OK, "direct step");
        CHECK(y[SAD_SL_THR_Y_FUEL] == 0.0, "direct torque mode used fuel");
        CHECK(y[SAD_SL_THR_Y_T_B + 1] == 0.01, "direct torque did not pass through");
    }
    sad_sl_destroy(h);

    /* ---- star tracker ---------------------------------------------------- */
    sad_sl_config_default(&cfg);
    cfg.block_kind = SAD_SL_BLOCK_STARTRACKER;
    cfg.st_sigma = 0.0;
    cfg.st_dropout = 0.0;
    zeros(u, SAD_SL_ST_U_COUNT);
    u[SAD_SL_ST_U_Q + 3] = 1.0;
    u[SAD_SL_ST_U_W + 0] = 0.01;
    kind_roundtrip(cfg, u, SAD_SL_ST_Y_COUNT, "star tracker");

    h = sad_sl_create();
    CHECK(sad_sl_init(h, &cfg, err, sizeof(err)) == SAD_SL_OK, "st init: %s", err);
    CHECK(sad_sl_step(h, u, y, err, sizeof(err)) == SAD_SL_OK, "st step: %s", err);
    CHECK(y[SAD_SL_ST_Y_VALID] == 1.0, "noise-free, slow tracker reported invalid");
    CHECK(fabs(y[SAD_SL_ST_Y_Q_MEAS + 3] - 1.0) < 1e-12,
          "noise-free tracker changed the attitude: qw = %.17g",
          y[SAD_SL_ST_Y_Q_MEAS + 3]);

    u[SAD_SL_ST_U_W + 0] = 10.0;         /* above the 0.1 rad/s rate cap */
    CHECK(sad_sl_step(h, u, y, err, sizeof(err)) == SAD_SL_OK, "st fast step");
    CHECK(y[SAD_SL_ST_Y_VALID] == 0.0, "over-rate tracker reported a valid measurement");
    sad_sl_destroy(h);

    /* ---- controller ------------------------------------------------------ */
    sad_sl_config_default(&cfg);
    cfg.block_kind = SAD_SL_BLOCK_CONTROLLER;
    cfg.w0[0] = cfg.w0[1] = cfg.w0[2] = 0.0;
    zeros(u, SAD_SL_PD_U_COUNT);
    u[SAD_SL_PD_U_Q + 3] = 1.0;
    u[SAD_SL_PD_U_Q_DES + 0] = 1.0;      /* 180 deg about +X */
    u[SAD_SL_PD_U_MODE] = 2.0;
    kind_roundtrip(cfg, u, SAD_SL_PD_Y_COUNT, "controller");

    h = sad_sl_create();
    CHECK(sad_sl_init(h, &cfg, err, sizeof(err)) == SAD_SL_OK, "pd init: %s", err);
    CHECK(sad_sl_step(h, u, y, err, sizeof(err)) == SAD_SL_OK, "pd step: %s", err);
    CHECK(fabs(y[SAD_SL_PD_Y_TAU + 0]) > 0.0, "controller produced no torque");
    CHECK(fabs(y[SAD_SL_PD_Y_TAU + 0]) <= cfg.tau_max + 1e-12,
          "controller torque %.17g exceeds tau_max %g", y[SAD_SL_PD_Y_TAU + 0], cfg.tau_max);

    u[SAD_SL_PD_U_MODE] = 1.5;
    CHECK(sad_sl_step(h, u, y, err, sizeof(err)) == SAD_SL_ERR_ARGUMENT,
          "fractional controller mode accepted");
    CHECK_MSG_CONTAINS(err, "mode");
    sad_sl_destroy(h);

    /* ---- sequencer ------------------------------------------------------- */
    sad_sl_config_default(&cfg);
    cfg.block_kind = SAD_SL_BLOCK_SEQUENCER;
    cfg.detumble_time_min = 0.0;
    cfg.detumble_rate_tol = 0.05;
    zeros(u, SAD_SL_SEQ_U_COUNT);
    u[SAD_SL_SEQ_U_Q + 3] = 1.0;
    u[SAD_SL_SEQ_U_Q_SUN + 3] = 1.0;
    kind_roundtrip(cfg, u, SAD_SL_SEQ_Y_COUNT, "sequencer");

    h = sad_sl_create();
    CHECK(sad_sl_init(h, &cfg, err, sizeof(err)) == SAD_SL_OK, "seq init: %s", err);
    CHECK(sad_sl_step(h, u, y, err, sizeof(err)) == SAD_SL_OK, "seq step: %s", err);
    CHECK(y[SAD_SL_SEQ_Y_PHASE] == SAD_SL_PHASE_SLEW,
          "zero-rate, zero-min detumble stayed in phase %.0f", y[SAD_SL_SEQ_Y_PHASE]);

    /* a rate above the tolerance keeps it in detumble */
    CHECK(sad_sl_reset(h, err, sizeof(err)) == SAD_SL_OK, "seq reset");
    u[SAD_SL_SEQ_U_W + 0] = 1.0;
    CHECK(sad_sl_step(h, u, y, err, sizeof(err)) == SAD_SL_OK, "seq fast step");
    CHECK(y[SAD_SL_SEQ_Y_PHASE] == SAD_SL_PHASE_DETUMBLE,
          "spinning spacecraft left detumble");
    sad_sl_destroy(h);

    /* ---- sun ------------------------------------------------------------- */
    sad_sl_config_default(&cfg);
    cfg.block_kind = SAD_SL_BLOCK_SUN;
    zeros(u, SAD_SL_SUN_U_COUNT);
    u[SAD_SL_SUN_U_T] = 12.0;
    u[SAD_SL_SUN_U_ROLL_REF + 0] = 1.0;
    u[SAD_SL_SUN_U_ROLL_REF + 1] = 0.0;
    u[SAD_SL_SUN_U_ROLL_REF + 2] = 0.0;
    kind_roundtrip(cfg, u, SAD_SL_SUN_Y_COUNT, "sun");

    h = sad_sl_create();
    CHECK(sad_sl_init(h, &cfg, err, sizeof(err)) == SAD_SL_OK, "sun init: %s", err);
    CHECK(sad_sl_step(h, u, y, err, sizeof(err)) == SAD_SL_OK, "sun step: %s", err);
    {
        double n2 = y[SAD_SL_SUN_Y_N + 0] * y[SAD_SL_SUN_Y_N + 0] +
                    y[SAD_SL_SUN_Y_N + 1] * y[SAD_SL_SUN_Y_N + 1] +
                    y[SAD_SL_SUN_Y_N + 2] * y[SAD_SL_SUN_Y_N + 2];
        double q2 = y[SAD_SL_SUN_Y_Q + 0] * y[SAD_SL_SUN_Y_Q + 0] +
                    y[SAD_SL_SUN_Y_Q + 1] * y[SAD_SL_SUN_Y_Q + 1] +
                    y[SAD_SL_SUN_Y_Q + 2] * y[SAD_SL_SUN_Y_Q + 2] +
                    y[SAD_SL_SUN_Y_Q + 3] * y[SAD_SL_SUN_Y_Q + 3];
        CHECK(fabs(n2 - 1.0) < 1e-12, "sun direction norm is %g", sqrt(n2));
        CHECK(fabs(q2 - 1.0) < 1e-12, "sun pointing quaternion norm is %g", sqrt(q2));
    }

    /* the roll reference is a signal: another reference must change q_sun */
    {
        double y_other[SAD_SL_SUN_Y_COUNT];
        double diff = 0.0;
        u[SAD_SL_SUN_U_ROLL_REF + 0] = 0.0;
        u[SAD_SL_SUN_U_ROLL_REF + 1] = 0.0;
        u[SAD_SL_SUN_U_ROLL_REF + 2] = 1.0;
        CHECK(sad_sl_step(h, u, y_other, err, sizeof(err)) == SAD_SL_OK, "sun other roll");
        for (int i = 0; i < 4; ++i) {
            const double d = y_other[SAD_SL_SUN_Y_Q + i] - y[SAD_SL_SUN_Y_Q + i];
            if (fabs(d) > diff) diff = fabs(d);
        }
        CHECK(diff > 1e-6, "roll_ref input did not change q_sun (max diff %g)", diff);
        u[SAD_SL_SUN_U_ROLL_REF + 0] = 1.0;
        u[SAD_SL_SUN_U_ROLL_REF + 1] = 0.0;
        u[SAD_SL_SUN_U_ROLL_REF + 2] = 0.0;
    }

    /* half a year apart, the sun must be (nearly) opposite */
    {
        double y_half[SAD_SL_SUN_Y_COUNT];
        double y_zero[SAD_SL_SUN_Y_COUNT];
        double dot;
        u[SAD_SL_SUN_U_T] = 0.0;
        CHECK(sad_sl_step(h, u, y_zero, err, sizeof(err)) == SAD_SL_OK, "sun t=0");
        u[SAD_SL_SUN_U_T] = 0.5 * cfg.sun_year;
        CHECK(sad_sl_step(h, u, y_half, err, sizeof(err)) == SAD_SL_OK, "sun t=T/2");
        dot = y_zero[SAD_SL_SUN_Y_N + 0] * y_half[SAD_SL_SUN_Y_N + 0] +
              y_zero[SAD_SL_SUN_Y_N + 1] * y_half[SAD_SL_SUN_Y_N + 1] +
              y_zero[SAD_SL_SUN_Y_N + 2] * y_half[SAD_SL_SUN_Y_N + 2];
        CHECK(dot < -0.99, "sun did not reverse after half a year (dot = %g)", dot);
    }
    sad_sl_destroy(h);

    /* ---- attitude filter ------------------------------------------------- */
    sad_sl_config_default(&cfg);
    cfg.block_kind = SAD_SL_BLOCK_ESTIMATOR;
    zeros(u, SAD_SL_EST_U_COUNT);
    u[SAD_SL_EST_U_Q_MEAS + 3] = 1.0;
    u[SAD_SL_EST_U_VALID] = 1.0;
    kind_roundtrip(cfg, u, SAD_SL_EST_Y_COUNT, "attitude filter");

    /* the 9-state QRAUKF: same block, tracker-bias state + 9x9 covariance in
     * the snapshot (sad_sl_est 3) */
    cfg.qraukf = 1;
    kind_roundtrip(cfg, u, SAD_SL_EST_Y_COUNT, "attitude filter (QRAUKF)");
    cfg.qraukf = 0;

    h = sad_sl_create();
    CHECK(sad_sl_init(h, &cfg, err, sizeof(err)) == SAD_SL_OK, "est init: %s", err);
    /* before the first measurement the block publishes a neutral estimate */
    CHECK(sad_sl_last_output(h, y) == SAD_SL_OK, "est last_output");
    CHECK(y[SAD_SL_EST_Y_VALID] == 0.0,
          "an uninitialised filter reported a valid estimate");
    CHECK(y[SAD_SL_EST_Y_Q_HAT + 3] == 1.0,
          "an uninitialised filter does not publish the identity");

    /* a stationary spacecraft with a noise-free tracker: the estimate holds */
    for (k = 0; k < 20; ++k)
        CHECK(sad_sl_step(h, u, y, err, sizeof(err)) == SAD_SL_OK, "est step: %s", err);
    CHECK(y[SAD_SL_EST_Y_VALID] == 1.0, "the filter never initialised");
    CHECK(fabs(y[SAD_SL_EST_Y_Q_HAT + 3] - 1.0) < 1e-3,
          "the estimate drifted off the truth (qw = %.17g)", y[SAD_SL_EST_Y_Q_HAT + 3]);
    CHECK(fabs(y[SAD_SL_EST_Y_BIAS + 0]) < 1e-3,
          "the bias estimate ran away with a clean gyro (bx = %g)",
          y[SAD_SL_EST_Y_BIAS + 0]);
    CHECK(fabs(y[SAD_SL_EST_Y_OMEGA_HAT + 0]) < 1e-6,
          "a stationary vehicle reported a rate estimate (wx_hat = %g)",
          y[SAD_SL_EST_Y_OMEGA_HAT + 0]);

    /* no measurement: the filter coasts, it does not lose its lock */
    u[SAD_SL_EST_U_VALID] = 0.0;
    CHECK(sad_sl_step(h, u, y, err, sizeof(err)) == SAD_SL_OK, "est coast step");
    CHECK(y[SAD_SL_EST_Y_VALID] == 1.0,
          "the filter lost its lock when the tracker dropped out");

    /* A persistently wrong measurement is gated, then re-anchored after
     * reset_after rejections: 90 deg about +X is far from the estimate, so
     * nothing but the reset can explain the jump (and 90 deg avoids the
     * antipode, where two quaternions describe the same rotation). */
    u[SAD_SL_EST_U_VALID] = 1.0;
    u[SAD_SL_EST_U_Q_MEAS + 0] = 0.70710678118654752;
    u[SAD_SL_EST_U_Q_MEAS + 3] = 0.70710678118654752;
    for (k = 0; k < 12; ++k)
        CHECK(sad_sl_step(h, u, y, err, sizeof(err)) == SAD_SL_OK, "est wrong step");
    CHECK(fabs(y[SAD_SL_EST_Y_Q_HAT + 0]) > 0.6,
          "the filter did not re-anchor on a persistently wrong measurement "
          "(qx = %.17g)", y[SAD_SL_EST_Y_Q_HAT + 0]);

    /* and it recovers when the tracker does */
    u[SAD_SL_EST_U_Q_MEAS + 0] = 0.0;
    u[SAD_SL_EST_U_Q_MEAS + 3] = 1.0;
    for (k = 0; k < 12; ++k)
        CHECK(sad_sl_step(h, u, y, err, sizeof(err)) == SAD_SL_OK, "est recover step");
    CHECK(fabs(y[SAD_SL_EST_Y_Q_HAT + 3]) > 0.9,
          "the filter did not recover after the tracker came back (qw = %.17g)",
          y[SAD_SL_EST_Y_Q_HAT + 3]);

    /* NaN is loud */
    {
        double bad[SAD_SL_EST_U_COUNT];
        memcpy(bad, u, sizeof(bad));
        bad[SAD_SL_EST_U_OMEGA_MEAS + 0] = (double)NAN;
        CHECK(sad_sl_step(h, bad, y, err, sizeof(err)) == SAD_SL_ERR_NUMERIC,
              "NaN rate accepted by the filter");
        CHECK_MSG_CONTAINS(err, "NaN");
    }
    sad_sl_destroy(h);
}

/* ------------------------------------------------------------------------- */
/* IMU: truth rate in, the gyro measurement and the injected bias out.        */
/* ------------------------------------------------------------------------- */
static void test_imu(void) {
    sad_sl_config cfg;
    sad_sl_handle *a, *b;
    char err[SAD_SL_ERR_LEN];
    double u[SAD_SL_MAX_INPUTS], y[SAD_SL_MAX_OUTPUTS], y2[SAD_SL_MAX_OUTPUTS];
    double first[SAD_SL_IMU_Y_COUNT];
    const double w[3] = {0.1, -0.2, 0.3};
    int i;

    print_section("IMU block");

    sad_sl_config_default(&cfg);
    cfg.block_kind = SAD_SL_BLOCK_IMU;
    CHECK(sad_sl_config_validate(&cfg, err, sizeof(err)) == SAD_SL_OK,
          "imu config rejected: %s", err);

    zeros(u, SAD_SL_IMU_U_COUNT);
    for (i = 0; i < 3; ++i) u[SAD_SL_IMU_U_W + i] = w[i];

    /* the state blob carries the RNG, so a resume continues the same stream */
    kind_roundtrip(cfg, u, SAD_SL_IMU_Y_COUNT, "imu");

    a = sad_sl_create();
    b = sad_sl_create();
    CHECK(a != NULL && b != NULL, "imu create failed");
    if (a == NULL || b == NULL) { sad_sl_destroy(a); sad_sl_destroy(b); return; }

    CHECK(sad_sl_init(a, &cfg, err, sizeof(err)) == SAD_SL_OK, "imu init a: %s", err);
    CHECK(sad_sl_init(b, &cfg, err, sizeof(err)) == SAD_SL_OK, "imu init b: %s", err);
    CHECK(sad_sl_step(a, u, first, err, sizeof(err)) == SAD_SL_OK, "imu first step: %s", err);
    CHECK(sad_sl_step(b, u, y, err, sizeof(err)) == SAD_SL_OK, "imu second handle: %s", err);
    for (i = 0; i < SAD_SL_IMU_Y_COUNT; ++i)
        CHECK(first[i] == y[i], "the same seed gave a different sample (%d)", i);

    for (i = 0; i < 3; ++i) {
        CHECK(fabs(first[SAD_SL_IMU_Y_OMEGA_MEAS + i] - w[i]) < 1e-3,
              "gyro axis %d is %.6g off the truth", i,
              first[SAD_SL_IMU_Y_OMEGA_MEAS + i] - w[i]);
        CHECK(fabs(first[SAD_SL_IMU_Y_BIAS + i]) < 1e-4,
              "the gyro bias started at %g", first[SAD_SL_IMU_Y_BIAS + i]);
    }

    /* a different seed gives a different noise realisation */
    {
        sad_sl_config other = cfg;
        other.seed = 4242;
        CHECK(sad_sl_init(b, &other, err, sizeof(err)) == SAD_SL_OK, "imu reseed: %s", err);
        CHECK(sad_sl_step(b, u, y2, err, sizeof(err)) == SAD_SL_OK, "imu reseeded step");
        CHECK(y2[SAD_SL_IMU_Y_OMEGA_MEAS + 0] != first[SAD_SL_IMU_Y_OMEGA_MEAS + 0] ||
              y2[SAD_SL_IMU_Y_OMEGA_MEAS + 1] != first[SAD_SL_IMU_Y_OMEGA_MEAS + 1] ||
              y2[SAD_SL_IMU_Y_OMEGA_MEAS + 2] != first[SAD_SL_IMU_Y_OMEGA_MEAS + 2],
              "the seed does not reach the gyro noise");
    }

    /* the flight gyro has a turn-on bias; a snapshot names its model */
    {
        sad_sl_config saf = cfg;
        char* blob = NULL;
        size_t len = 0;
        saf.imu_model = 1;
        CHECK(sad_sl_init(a, &saf, err, sizeof(err)) == SAD_SL_OK, "safran init: %s", err);
        CHECK(sad_sl_step(a, u, y, err, sizeof(err)) == SAD_SL_OK, "safran step: %s", err);
        CHECK(fabs(y[SAD_SL_IMU_Y_BIAS + 0]) > 1e-6 ||
              fabs(y[SAD_SL_IMU_Y_BIAS + 1]) > 1e-6 ||
              fabs(y[SAD_SL_IMU_Y_BIAS + 2]) > 1e-6,
              "the Safran turn-on bias is zero");
        CHECK(sad_sl_save(a, NULL, &len) == SAD_SL_OK, "safran save length failed");
        blob = (char*)malloc(len);
        CHECK(blob != NULL, "safran snapshot: out of memory");
        if (blob != NULL) {
            size_t wlen = len;
            CHECK(sad_sl_save(a, blob, &wlen) == SAD_SL_OK, "safran save failed");
            CHECK(sad_sl_restore(b, blob, err, sizeof(err)) == SAD_SL_ERR_STATE,
                  "a Safran snapshot was accepted by a project-IMU block");
            free(blob);
        }
    }

    /* an unknown gyro model is a configuration error, not a silent default */
    {
        sad_sl_config bad = cfg;
        bad.imu_model = 2;
        CHECK(sad_sl_config_validate(&bad, err, sizeof(err)) == SAD_SL_ERR_CONFIG,
              "imu_model = 2 was accepted");
        CHECK_MSG_CONTAINS(err, "imu_model");
    }

    /* NaN in, loud out */
    {
        double bad[SAD_SL_IMU_U_COUNT];
        memcpy(bad, u, sizeof(bad));
        bad[SAD_SL_IMU_U_W + 1] = (double)NAN;
        CHECK(sad_sl_step(a, bad, y, err, sizeof(err)) == SAD_SL_ERR_NUMERIC,
              "NaN rate accepted by the IMU");
        CHECK_MSG_CONTAINS(err, "NaN");
    }

    sad_sl_destroy(a);
    sad_sl_destroy(b);
}

/* ------------------------------------------------------------------------- */
/* Direct feedthrough: eval + commit must be exactly one step.                */
/* ------------------------------------------------------------------------- */
static void eval_commit_matches_step(sad_sl_config cfg, const double* u, int nout,
                                     const char* name) {
    sad_sl_handle *he = sad_sl_create();
    sad_sl_handle *hs = sad_sl_create();
    char err[SAD_SL_ERR_LEN];
    double ye[SAD_SL_MAX_OUTPUTS], ys[SAD_SL_MAX_OUTPUTS];
    double ye2[SAD_SL_MAX_OUTPUTS], ys2[SAD_SL_MAX_OUTPUTS];
    int i;

    CHECK(he != NULL && hs != NULL, "%s: create failed", name);
    if (he == NULL || hs == NULL) { sad_sl_destroy(he); sad_sl_destroy(hs); return; }

    CHECK(sad_sl_init(he, &cfg, err, sizeof(err)) == SAD_SL_OK,
          "%s: eval handle init: %s", name, err);
    CHECK(sad_sl_init(hs, &cfg, err, sizeof(err)) == SAD_SL_OK,
          "%s: step handle init: %s", name, err);

    CHECK(sad_sl_eval(he, u, ye, err, sizeof(err)) == SAD_SL_OK,
          "%s: eval 1: %s", name, err);
    CHECK(sad_sl_commit(he, err, sizeof(err)) == SAD_SL_OK,
          "%s: commit 1: %s", name, err);
    CHECK(sad_sl_step(hs, u, ys, err, sizeof(err)) == SAD_SL_OK,
          "%s: step 1: %s", name, err);
    for (i = 0; i < nout; ++i)
        CHECK(ye[i] == ys[i], "%s: eval output %d is %.17g, step gives %.17g",
              name, i, ye[i], ys[i]);

    /* the committed state must be exactly the stepped state */
    CHECK(sad_sl_eval(he, u, ye2, err, sizeof(err)) == SAD_SL_OK,
          "%s: eval 2: %s", name, err);
    CHECK(sad_sl_commit(he, err, sizeof(err)) == SAD_SL_OK,
          "%s: commit 2: %s", name, err);
    CHECK(sad_sl_step(hs, u, ys2, err, sizeof(err)) == SAD_SL_OK,
          "%s: step 2: %s", name, err);
    for (i = 0; i < nout; ++i)
        CHECK(ye2[i] == ys2[i],
              "%s: second eval output %d is %.17g, step gives %.17g",
              name, i, ye2[i], ys2[i]);

    sad_sl_destroy(he);
    sad_sl_destroy(hs);
}

/* ------------------------------------------------------------------------- */
/* QUAT_ERR: two quaternions -> the ZYX Euler difference, in arcseconds.      */
/* ------------------------------------------------------------------------- */
static void test_quat_err(void) {
    static const double kPi = 3.14159265358979323846;
    const double rad2arcsec = 180.0 / kPi * 3600.0;
    const double a1 = 2e-3, a2 = 5e-3;      /* rad, about body +X */
    sad_sl_config cfg;
    sad_sl_handle* h;
    char err[SAD_SL_ERR_LEN];
    double u[SAD_SL_MAX_INPUTS];
    double y[SAD_SL_MAX_OUTPUTS];

    print_section("quaternion error block");

    sad_sl_config_default(&cfg);
    cfg.block_kind = SAD_SL_BLOCK_QUAT_ERR;
    CHECK(sad_sl_config_validate(&cfg, err, sizeof(err)) == SAD_SL_OK,
          "quat-error config rejected: %s", err);

    h = sad_sl_create();
    CHECK(h != NULL, "quat-error create failed");
    CHECK(sad_sl_init(h, &cfg, err, sizeof(err)) == SAD_SL_OK,
          "quat-error init: %s", err);

    /* identity vs identity: exactly zero on all three axes */
    zeros(u, SAD_SL_QE_U_COUNT);
    u[SAD_SL_QE_U_Q_REF + 3] = 1.0;
    u[SAD_SL_QE_U_Q + 3] = 1.0;
    CHECK(sad_sl_step(h, u, y, err, sizeof(err)) == SAD_SL_OK,
          "quat-error identity step: %s", err);
    CHECK(y[0] == 0.0 && y[1] == 0.0 && y[2] == 0.0,
          "identity difference is not zero: %g %g %g", y[0], y[1], y[2]);

    /* rot_x(a1) -> rot_x(a2): a2 - a1 on roll, nothing on yaw or pitch */
    u[SAD_SL_QE_U_Q_REF + 0] = sin(a1 / 2.0);
    u[SAD_SL_QE_U_Q_REF + 3] = cos(a1 / 2.0);
    u[SAD_SL_QE_U_Q + 0]     = sin(a2 / 2.0);
    u[SAD_SL_QE_U_Q + 3]     = cos(a2 / 2.0);
    CHECK(sad_sl_step(h, u, y, err, sizeof(err)) == SAD_SL_OK,
          "quat-error roll step: %s", err);
    CHECK(fabs(y[0]) < 1e-6, "roll difference leaked into yaw: %g", y[0]);
    CHECK(fabs(y[1]) < 1e-6, "roll difference leaked into pitch: %g", y[1]);
    CHECK(fabs(y[2] - (a2 - a1) * rad2arcsec) < 1e-6,
          "roll difference %g arcsec, expected %g", y[2], (a2 - a1) * rad2arcsec);

    /* the order is q - q_ref, not the other way round */
    u[SAD_SL_QE_U_Q_REF + 0] = sin(a2 / 2.0);
    u[SAD_SL_QE_U_Q_REF + 3] = cos(a2 / 2.0);
    u[SAD_SL_QE_U_Q + 0]     = sin(a1 / 2.0);
    u[SAD_SL_QE_U_Q + 3]     = cos(a1 / 2.0);
    CHECK(sad_sl_step(h, u, y, err, sizeof(err)) == SAD_SL_OK,
          "quat-error reversed step: %s", err);
    CHECK(fabs(y[2] + (a2 - a1) * rad2arcsec) < 1e-6,
          "reversed roll difference %g arcsec, expected %g",
          y[2], -(a2 - a1) * rad2arcsec);

    /* a zero quaternion is a wiring bug (an unconnected port), not identity */
    u[SAD_SL_QE_U_Q + 0] = 0.0;
    u[SAD_SL_QE_U_Q + 3] = 0.0;
    CHECK(sad_sl_step(h, u, y, err, sizeof(err)) == SAD_SL_ERR_NUMERIC,
          "a zero quaternion was accepted");
    CHECK_MSG_CONTAINS(err, "quaternions");

    /* the clock and the published angles survive the state codec */
    {
        char blob[512];
        size_t len = sizeof(blob);
        double y2[SAD_SL_MAX_OUTPUTS];

        u[SAD_SL_QE_U_Q_REF + 0] = sin(a1 / 2.0);
        u[SAD_SL_QE_U_Q_REF + 3] = cos(a1 / 2.0);
        u[SAD_SL_QE_U_Q + 0]     = sin(a2 / 2.0);
        u[SAD_SL_QE_U_Q + 3]     = cos(a2 / 2.0);
        CHECK(sad_sl_step(h, u, y, err, sizeof(err)) == SAD_SL_OK,
              "quat-error pre-save step: %s", err);
        CHECK(sad_sl_save(h, blob, &len) == SAD_SL_OK, "quat-error save failed");
        CHECK(sad_sl_restore(h, blob, err, sizeof(err)) == SAD_SL_OK,
              "quat-error restore: %s", err);
        CHECK(sad_sl_last_output(h, y2) == SAD_SL_OK, "quat-error last_output failed");
        CHECK(y2[2] == y[2], "restore changed the published angle: %.17g vs %.17g",
              y2[2], y[2]);
    }

    sad_sl_destroy(h);

    /* one eval + commit must match one step, like every feedthrough kind */
    zeros(u, SAD_SL_QE_U_COUNT);
    u[SAD_SL_QE_U_Q_REF + 3] = 1.0;
    u[SAD_SL_QE_U_Q + 0] = sin(a2 / 2.0);
    u[SAD_SL_QE_U_Q + 3] = cos(a2 / 2.0);
    eval_commit_matches_step(cfg, u, SAD_SL_QE_Y_COUNT, "quaternion error");
}

static void test_feedthrough(void) {
    sad_sl_config cfg;
    char err[SAD_SL_ERR_LEN];
    double u[SAD_SL_MAX_INPUTS], v[SAD_SL_MAX_INPUTS];
    double y[SAD_SL_MAX_OUTPUTS], y_ref[SAD_SL_MAX_OUTPUTS];
    sad_sl_handle* h;
    int k, i;

    print_section("feedthrough components (eval + commit == step)");

    for (k = SAD_SL_BLOCK_PLANT_ACS; k <= SAD_SL_BLOCK_CONTROLLER_POINTING; ++k) {
        const int want = (k >= SAD_SL_BLOCK_THRUSTER) ? 1 : 0;
        CHECK(sad_sl_kind_feedthrough(k) == want,
              "kind %d: feedthrough = %d, expected %d", k,
              sad_sl_kind_feedthrough(k), want);
    }

    sad_sl_config_default(&cfg);
    cfg.block_kind = SAD_SL_BLOCK_CONTROLLER_DETUMBLE;
    h = sad_sl_create();
    zeros(u, SAD_SL_LDET_U_COUNT);
    u[SAD_SL_LDET_U_W] = 0.125;
    u[SAD_SL_LDET_U_W_REF] = 0.0625;
    CHECK(sad_sl_init(h, &cfg, err, sizeof(err)) == SAD_SL_OK, "lab detumble init: %s", err);
    CHECK(sad_sl_step(h, u, y, err, sizeof(err)) == SAD_SL_OK, "lab detumble step: %s", err);
    CHECK(y[SAD_SL_LDET_Y_W_E] == 0.0625, "lab detumble rate error was overwritten");
    CHECK(y[SAD_SL_LDET_Y_TAU] == -cfg.lab_detumble_K[0] * 0.0625,
          "lab detumble torque was overwritten");
    sad_sl_destroy(h);

    cfg.block_kind = SAD_SL_BLOCK_CONTROLLER_POINTING;
    h = sad_sl_create();
    zeros(u, SAD_SL_LPT_U_COUNT);
    u[SAD_SL_LPT_U_Q + 3] = 1.0;
    u[SAD_SL_LPT_U_Q_D + 3] = 1.0;
    u[SAD_SL_LPT_U_W] = 0.125;
    u[SAD_SL_LPT_U_W_D] = 0.0625;
    u[SAD_SL_LPT_U_MODE] = 0.5;
    CHECK(sad_sl_init(h, &cfg, err, sizeof(err)) == SAD_SL_OK, "lab pointing init: %s", err);
    CHECK(sad_sl_step(h, u, y, err, sizeof(err)) == SAD_SL_OK, "lab pointing step: %s", err);
    CHECK(y[SAD_SL_LPT_Y_TAU] == -cfg.lab_point_k1 * 0.125,
          "lab pointing mode at 0.5 should use rate damping");
    CHECK(y[SAD_SL_LPT_Y_Q_E + 3] == 1.0 && y[SAD_SL_LPT_Y_W_E] == 0.0625,
          "lab pointing attitude or rate error was overwritten");
    sad_sl_destroy(h);

    /* thruster: a torque through the allocator (mode 0) */
    sad_sl_config_default(&cfg);
    cfg.block_kind = SAD_SL_BLOCK_THRUSTER;
    zeros(u, SAD_SL_THR_U_COUNT);
    u[SAD_SL_THR_U_T_DES + 0] = 0.002;
    u[SAD_SL_THR_U_T_DES + 1] = -0.001;
    eval_commit_matches_step(cfg, u, SAD_SL_THR_Y_COUNT, "thruster");

    /* star tracker: the RNG must advance exactly once per committed step */
    sad_sl_config_default(&cfg);
    cfg.block_kind = SAD_SL_BLOCK_STARTRACKER;
    zeros(u, SAD_SL_ST_U_COUNT);
    u[SAD_SL_ST_U_Q + 3] = 1.0;
    u[SAD_SL_ST_U_W + 0] = 0.01;
    eval_commit_matches_step(cfg, u, SAD_SL_ST_Y_COUNT, "star tracker");

    /* two evals before one commit must not advance the RNG twice */
    {
        sad_sl_handle *a = sad_sl_create(), *b = sad_sl_create();
        double y1[SAD_SL_MAX_OUTPUTS], y2[SAD_SL_MAX_OUTPUTS];
        CHECK(sad_sl_init(a, &cfg, err, sizeof(err)) == SAD_SL_OK, "st idem init a");
        CHECK(sad_sl_init(b, &cfg, err, sizeof(err)) == SAD_SL_OK, "st idem init b");
        CHECK(sad_sl_eval(a, u, y1, err, sizeof(err)) == SAD_SL_OK, "st idem eval 1: %s", err);
        CHECK(sad_sl_eval(a, u, y2, err, sizeof(err)) == SAD_SL_OK, "st idem eval 2: %s", err);
        for (i = 0; i < SAD_SL_ST_Y_COUNT; ++i)
            CHECK(y1[i] == y2[i],
                  "star tracker eval is not idempotent at %d (%.17g vs %.17g)",
                  i, y1[i], y2[i]);
        CHECK(sad_sl_commit(a, err, sizeof(err)) == SAD_SL_OK, "st idem commit");
        CHECK(sad_sl_step(b, u, y2, err, sizeof(err)) == SAD_SL_OK, "st idem step");
        for (i = 0; i < SAD_SL_ST_Y_COUNT; ++i)
            CHECK(y1[i] == y2[i],
                  "star tracker committed state diverged at %d (%.17g vs %.17g)",
                  i, y1[i], y2[i]);
        sad_sl_destroy(a);
        sad_sl_destroy(b);
    }

    /* controller: detumble mode, nonzero rate */
    sad_sl_config_default(&cfg);
    cfg.block_kind = SAD_SL_BLOCK_CONTROLLER;
    zeros(u, SAD_SL_PD_U_COUNT);
    u[SAD_SL_PD_U_Q + 3] = 1.0;
    u[SAD_SL_PD_U_Q_DES + 3] = 1.0;
    u[SAD_SL_PD_U_W + 0] = 0.01;
    u[SAD_SL_PD_U_MODE] = 0.0;
    eval_commit_matches_step(cfg, u, SAD_SL_PD_Y_COUNT, "controller");

    /* sequencer: crosses detumble -> slew on the first step */
    sad_sl_config_default(&cfg);
    cfg.block_kind = SAD_SL_BLOCK_SEQUENCER;
    cfg.detumble_time_min = 0.0;
    cfg.detumble_rate_tol = 0.05;
    zeros(u, SAD_SL_SEQ_U_COUNT);
    u[SAD_SL_SEQ_U_Q + 3] = 1.0;
    u[SAD_SL_SEQ_U_Q_SUN + 3] = 1.0;
    u[SAD_SL_SEQ_U_W + 0] = 0.02;
    eval_commit_matches_step(cfg, u, SAD_SL_SEQ_Y_COUNT, "sequencer");

    /* attitude filter: the whole filter state must roll back with the
     * eval/commit pair, like the star tracker's noise stream */
    sad_sl_config_default(&cfg);
    cfg.block_kind = SAD_SL_BLOCK_ESTIMATOR;
    zeros(u, SAD_SL_EST_U_COUNT);
    u[SAD_SL_EST_U_Q_MEAS + 3] = 1.0;
    u[SAD_SL_EST_U_VALID] = 1.0;
    eval_commit_matches_step(cfg, u, SAD_SL_EST_Y_COUNT, "attitude filter");

    /* imu: the gyro noise advances exactly once per committed step */
    sad_sl_config_default(&cfg);
    cfg.block_kind = SAD_SL_BLOCK_IMU;
    zeros(u, SAD_SL_IMU_U_COUNT);
    u[SAD_SL_IMU_U_W + 0] = 0.05;
    eval_commit_matches_step(cfg, u, SAD_SL_IMU_Y_COUNT, "imu");

    /* sun: roll_ref is a signal */
    sad_sl_config_default(&cfg);
    cfg.block_kind = SAD_SL_BLOCK_SUN;
    zeros(u, SAD_SL_SUN_U_COUNT);
    u[SAD_SL_SUN_U_T] = 12.0;
    u[SAD_SL_SUN_U_ROLL_REF + 0] = 1.0;
    eval_commit_matches_step(cfg, u, SAD_SL_SUN_Y_COUNT, "sun");

    /* state blocks refuse eval */
    sad_sl_config_default(&cfg);
    cfg.block_kind = SAD_SL_BLOCK_PLANT;
    zeros(u, SAD_SL_PLANT_U_COUNT);
    h = sad_sl_create();
    CHECK(sad_sl_init(h, &cfg, err, sizeof(err)) == SAD_SL_OK, "plant init");
    CHECK(sad_sl_eval(h, u, y, err, sizeof(err)) == SAD_SL_ERR_STATE,
          "plant accepted sad_sl_eval");
    CHECK(sad_sl_commit(h, err, sizeof(err)) == SAD_SL_ERR_STATE,
          "commit without eval was accepted");
    sad_sl_destroy(h);

    cfg.block_kind = SAD_SL_BLOCK_PLANT_ACS;
    zeros(u, SAD_SL_U_ACS_COUNT);
    u[SAD_SL_U_Q_CMD + 3] = 1.0;
    h = sad_sl_create();
    CHECK(sad_sl_init(h, &cfg, err, sizeof(err)) == SAD_SL_OK, "acs init");
    CHECK(sad_sl_eval(h, u, y, err, sizeof(err)) == SAD_SL_ERR_STATE,
          "PLANT_ACS accepted sad_sl_eval");
    sad_sl_destroy(h);

    /* commit before eval is a state error; step always clears a stale eval */
    cfg.block_kind = SAD_SL_BLOCK_CONTROLLER;
    zeros(u, SAD_SL_PD_U_COUNT);
    u[SAD_SL_PD_U_Q + 3] = 1.0;
    u[SAD_SL_PD_U_Q_DES + 3] = 1.0;
    h = sad_sl_create();
    CHECK(sad_sl_init(h, &cfg, err, sizeof(err)) == SAD_SL_OK, "pd commit test init");
    CHECK(sad_sl_commit(h, err, sizeof(err)) == SAD_SL_ERR_STATE,
          "commit before eval was accepted");
    CHECK(sad_sl_eval(h, u, y, err, sizeof(err)) == SAD_SL_OK, "pd eval before step");
    CHECK(sad_sl_step(h, u, y, err, sizeof(err)) == SAD_SL_OK,
          "step after an uncommitted eval: %s", err);
    CHECK(sad_sl_commit(h, err, sizeof(err)) == SAD_SL_ERR_STATE,
          "pending eval survived a step");
    sad_sl_destroy(h);

    /* a rejected eval leaves the state untouched */
    cfg.block_kind = SAD_SL_BLOCK_CONTROLLER;
    zeros(u, SAD_SL_PD_U_COUNT);
    u[SAD_SL_PD_U_Q + 3] = 1.0;
    u[SAD_SL_PD_U_Q_DES + 3] = 1.0;
    u[SAD_SL_PD_U_W + 1] = 0.02;
    for (i = 0; i < SAD_SL_PD_U_COUNT; ++i) v[i] = u[i];
    v[SAD_SL_PD_U_Q + 1] = 0.0 / 0.0;   /* NaN in q */

    {
        sad_sl_handle* ref = sad_sl_create();
        CHECK(sad_sl_init(ref, &cfg, err, sizeof(err)) == SAD_SL_OK, "nan ref init");
        CHECK(sad_sl_step(ref, u, y_ref, err, sizeof(err)) == SAD_SL_OK, "nan ref step");

        h = sad_sl_create();
        CHECK(sad_sl_init(h, &cfg, err, sizeof(err)) == SAD_SL_OK, "nan init");
        CHECK(sad_sl_eval(h, v, y, err, sizeof(err)) == SAD_SL_ERR_NUMERIC,
              "NaN input was accepted by eval");
        CHECK_MSG_CONTAINS(err, "NaN");
        CHECK(sad_sl_step(h, u, y, err, sizeof(err)) == SAD_SL_OK,
              "step after a rejected eval: %s", err);
        for (i = 0; i < SAD_SL_PD_Y_COUNT; ++i)
            CHECK(y[i] == y_ref[i],
                  "rejected eval advanced the state (tau[%d] %.17g vs %.17g)",
                  i, y[i], y_ref[i]);
        sad_sl_destroy(h);
        sad_sl_destroy(ref);
    }
}


/* ------------------------------------------------------------------------- */
/* The binary state codec must be bit-identical to the text one, and the      */
/* SimState blob must not depend on it.                                        */
/* ------------------------------------------------------------------------- */
static void test_codec(void) {
    sad_sl_config cfg;
    char err[SAD_SL_ERR_LEN];
    double u[SAD_SL_MAX_INPUTS];
    double yt[SAD_SL_MAX_OUTPUTS], yb[SAD_SL_MAX_OUTPUTS];
    sad_sl_handle *ht, *hb;
    int k, i, nout;

    print_section("state codec (text vs binary)");

    CHECK(sad_sl_set_codec(NULL, 1) == SAD_SL_ERR_ARGUMENT,
          "set_codec accepted a NULL handle");

    for (k = SAD_SL_BLOCK_THRUSTER; k <= SAD_SL_BLOCK_CONTROLLER_POINTING; ++k) {
        sad_sl_config_default(&cfg);
        cfg.block_kind = k;
        nout = sad_sl_output_width(&cfg);

        ht = sad_sl_create();
        hb = sad_sl_create();
        CHECK(ht != NULL && hb != NULL, "codec: create failed");
        if (ht == NULL || hb == NULL) { sad_sl_destroy(ht); sad_sl_destroy(hb); continue; }

        CHECK(sad_sl_init(ht, &cfg, err, sizeof(err)) == SAD_SL_OK,
              "codec init (text): %s", err);
        CHECK(sad_sl_init(hb, &cfg, err, sizeof(err)) == SAD_SL_OK,
              "codec init (binary): %s", err);
        CHECK(sad_sl_set_codec(hb, 1) == SAD_SL_OK, "codec: set_codec(1) refused");
        CHECK(sad_sl_set_codec(hb, 2) == SAD_SL_ERR_ARGUMENT,
              "codec: set_codec(2) was accepted");

        for (i = 0; i < SAD_SL_MAX_INPUTS; ++i) u[i] = 0.01 * (double)(i + 1);
        /* the controller's mode input is an enum, not a number */
        if (k == SAD_SL_BLOCK_CONTROLLER) u[SAD_SL_PD_U_MODE] = 1.0;
        if (k == SAD_SL_BLOCK_CONTROLLER_POINTING) u[SAD_SL_LPT_U_MODE] = 1.0;

        CHECK(sad_sl_eval(ht, u, yt, err, sizeof(err)) == SAD_SL_OK,
              "codec eval (text): %s", err);
        CHECK(sad_sl_commit(ht, err, sizeof(err)) == SAD_SL_OK,
              "codec commit (text): %s", err);
        CHECK(sad_sl_eval(hb, u, yb, err, sizeof(err)) == SAD_SL_OK,
              "codec eval (binary): %s", err);
        CHECK(sad_sl_commit(hb, err, sizeof(err)) == SAD_SL_OK,
              "codec commit (binary): %s", err);
        for (i = 0; i < nout; ++i)
            CHECK(yt[i] == yb[i],
                  "kind %d: binary output %d is %.17g, the text codec gives %.17g",
                  k, i, yb[i], yt[i]);

        /* the SimState blob is the text one in both modes */
        {
            size_t lt = 0, lb = 0;
            char bt[16384], bb[16384];
            CHECK(sad_sl_save(ht, NULL, &lt) == SAD_SL_OK, "codec save (text) length");
            CHECK(sad_sl_save(hb, NULL, &lb) == SAD_SL_OK, "codec save (binary) length");
            if (lt > 0 && lt < sizeof(bt) && lb > 0 && lb < sizeof(bb)) {
                CHECK(sad_sl_save(ht, bt, &lt) == SAD_SL_OK, "codec save (text)");
                CHECK(sad_sl_save(hb, bb, &lb) == SAD_SL_OK, "codec save (binary)");
                CHECK(lt == lb && memcmp(bt, bb, lt) == 0,
                      "the state blob differs between the two codecs");
            }
        }

        sad_sl_destroy(ht);
        sad_sl_destroy(hb);
    }
}


/* ------------------------------------------------------------------------- */
/* The QRAUKF estimator branch has a 9x9 covariance and the tracker-bias     */
/* state; the binary codec must match the text one bit for bit.              */
/* ------------------------------------------------------------------------- */
static void test_codec_qraukf(void) {
    sad_sl_config cfg;
    char err[SAD_SL_ERR_LEN];
    double u[SAD_SL_MAX_INPUTS];
    double yt[SAD_SL_MAX_OUTPUTS], yb[SAD_SL_MAX_OUTPUTS];
    sad_sl_handle *ht, *hb;
    int k, i, nout;

    print_section("state codec: QRAUKF estimator");

    sad_sl_config_default(&cfg);
    cfg.block_kind = SAD_SL_BLOCK_ESTIMATOR;
    cfg.qraukf = 1;
    nout = sad_sl_output_width(&cfg);
    zeros(u, SAD_SL_EST_U_COUNT);
    u[SAD_SL_EST_U_Q_MEAS + 3] = 1.0;
    u[SAD_SL_EST_U_VALID] = 1.0;

    ht = sad_sl_create();
    hb = sad_sl_create();
    CHECK(ht != NULL && hb != NULL, "qraukf codec: create failed");
    if (ht == NULL || hb == NULL) { sad_sl_destroy(ht); sad_sl_destroy(hb); return; }

    CHECK(sad_sl_init(ht, &cfg, err, sizeof(err)) == SAD_SL_OK,
          "qraukf codec init (text): %s", err);
    CHECK(sad_sl_init(hb, &cfg, err, sizeof(err)) == SAD_SL_OK,
          "qraukf codec init (binary): %s", err);
    CHECK(sad_sl_set_codec(hb, 1) == SAD_SL_OK, "qraukf codec: set_codec(1) refused");

    for (k = 0; k < 12; ++k) {
        CHECK(sad_sl_step(ht, u, yt, err, sizeof(err)) == SAD_SL_OK,
              "qraukf codec step (text): %s", err);
        CHECK(sad_sl_step(hb, u, yb, err, sizeof(err)) == SAD_SL_OK,
              "qraukf codec step (binary): %s", err);
        for (i = 0; i < nout; ++i)
            CHECK(yt[i] == yb[i],
                  "qraukf codec: output %d differs (%.17g vs %.17g)",
                  i, yt[i], yb[i]);
    }
    sad_sl_destroy(ht);
    sad_sl_destroy(hb);
}

/* ------------------------------------------------------------------------- */
int main(void) {
    printf("SAD C ABI tests (ABI %d)\n", SAD_SL_ABI_VERSION);

    test_identity();
    test_defaults_and_geometry();
    test_validation();
    test_lifecycle();
    test_determinism_and_save_restore();
    test_external_input();
    test_plant_kind();
    test_tierb_kinds();
    test_quat_err();
    test_imu();
    test_feedthrough();
    test_codec();
    test_codec_qraukf();

    printf("\n%d checks, %d failure(s)\n", g_checks, g_fail);
    return g_fail == 0 ? 0 : 1;
}
