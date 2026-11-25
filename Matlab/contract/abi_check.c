/* Compile-only proof that sad_simulink_api.h is valid C99.
 *
 * Build:
 *   cc -std=c99 -Wall -Wextra -pedantic -Werror -c abi_check.c
 *
 * This file must never need a C++ compiler. It is the guard against somebody
 * adding an Eigen/STL dependency to the public boundary by accident.
 */
#include "sad_simulink_api.h"

/* Width and layout invariants are part of the frozen contract. */
typedef char assert_acs_in_width[   (SAD_SL_U_ACS_COUNT   == 11) ? 1 : -1];
typedef char assert_acs_out_width[  (SAD_SL_Y_ACS_COUNT   == 34) ? 1 : -1];
typedef char assert_plant_in_width[ (SAD_SL_PLANT_U_COUNT == 6)  ? 1 : -1];
typedef char assert_plant_out_width[(SAD_SL_PLANT_Y_COUNT == 13) ? 1 : -1];
typedef char assert_thr_in_width[   (SAD_SL_THR_U_COUNT   == 6)  ? 1 : -1];
typedef char assert_thr_out_width[  (SAD_SL_THR_Y_COUNT   == 19) ? 1 : -1];
typedef char assert_st_in_width[    (SAD_SL_ST_U_COUNT    == 7)  ? 1 : -1];
typedef char assert_st_out_width[   (SAD_SL_ST_Y_COUNT    == 5)  ? 1 : -1];
typedef char assert_pd_in_width[    (SAD_SL_PD_U_COUNT    == 12) ? 1 : -1];
typedef char assert_pd_out_width[   (SAD_SL_PD_Y_COUNT    == 3)  ? 1 : -1];
typedef char assert_seq_in_width[   (SAD_SL_SEQ_U_COUNT   == 12) ? 1 : -1];
typedef char assert_seq_out_width[  (SAD_SL_SEQ_Y_COUNT   == 6)  ? 1 : -1];
typedef char assert_sun_in_width[   (SAD_SL_SUN_U_COUNT   == 4)  ? 1 : -1];
typedef char assert_sun_out_width[  (SAD_SL_SUN_Y_COUNT   == 7)  ? 1 : -1];
typedef char assert_abi[           (SAD_SL_ABI_VERSION    == 7)  ? 1 : -1];

/* The staging maxima are part of the surface too. */
typedef char assert_max_in[ (SAD_SL_MAX_INPUTS  >= SAD_SL_PD_U_COUNT) ? 1 : -1];
typedef char assert_max_out[(SAD_SL_MAX_OUTPUTS >= SAD_SL_Y_ACS_COUNT) ? 1 : -1];

/* Offsets must be contiguous and non-overlapping: 0,1,4,7,11,14,15,16,17,18,19,22 */
typedef char assert_y_t[     (SAD_SL_Y_T     == 0)  ? 1 : -1];
typedef char assert_y_r[     (SAD_SL_Y_R     == 1)  ? 1 : -1];
typedef char assert_y_v[     (SAD_SL_Y_V     == 4)  ? 1 : -1];
typedef char assert_y_q[     (SAD_SL_Y_Q     == 7)  ? 1 : -1];
typedef char assert_y_w[     (SAD_SL_Y_W     == 11) ? 1 : -1];
typedef char assert_y_fuel[  (SAD_SL_Y_FUEL  == 14) ? 1 : -1];
typedef char assert_y_phase[ (SAD_SL_Y_PHASE == 15) ? 1 : -1];
typedef char assert_y_sun[   (SAD_SL_Y_SUN_ANG_DEG == 16) ? 1 : -1];
typedef char assert_y_att[   (SAD_SL_Y_ATT_ERR_DEG == 17) ? 1 : -1];
typedef char assert_y_taum[  (SAD_SL_Y_TAU_MAG == 18) ? 1 : -1];
typedef char assert_y_taub[  (SAD_SL_Y_TAU_B   == 19) ? 1 : -1];
typedef char assert_y_thr[   (SAD_SL_Y_THR     == 22) ? 1 : -1];
typedef char assert_thr_fits[(SAD_SL_Y_THR + SAD_SL_MAX_THRUSTERS == SAD_SL_Y_ACS_COUNT) ? 1 : -1];

/* The struct must stay POD, modest in size, and 8-byte aligned: it is copied
 * into a Simulink mask and hashed for config identity.  Pointer-freeness is
 * guaranteed by this translation unit compiling as C99 with -pedantic. */
typedef char assert_size_sane[(sizeof(sad_sl_config) < 4096) ? 1 : -1];
typedef char assert_size_aligned[(sizeof(sad_sl_config) % 8 == 0) ? 1 : -1];

static void use_all(void)
{
    sad_sl_config cfg;
    char err[SAD_SL_ERR_LEN];
    sad_sl_handle* h;
    double u[SAD_SL_MAX_INPUTS];
    double y[SAD_SL_MAX_OUTPUTS];
    size_t len = 0;

    sad_sl_config_default(&cfg);
    (void)sad_sl_config_validate(&cfg, err, sizeof err);
    (void)sad_sl_input_width(&cfg);
    (void)sad_sl_output_width(&cfg);
    h = sad_sl_create();
    (void)sad_sl_init(h, &cfg, err, sizeof err);
    (void)sad_sl_step(h, u, y, err, sizeof err);
    (void)sad_sl_last_output(h, y);
    (void)sad_sl_save(h, 0, &len);
    (void)sad_sl_restore(h, "", err, sizeof err);
    (void)sad_sl_reset(h, err, sizeof err);
    sad_sl_destroy(h);
    (void)sad_sl_abi_version();
    (void)sad_sl_build_info();
}

int main(void)
{
    use_all();
    return 0;
}
