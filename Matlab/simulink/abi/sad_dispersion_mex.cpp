// sad_dispersion.mex — one draw of the Monte-Carlo dispersion ensemble.
//
//   d = sad_dispersion(seed, run);                 % the preset's envelopes
//   d = sad_dispersion(seed, run, r_env, v_env);   % the 3-sigma envelopes
//
// Returns a struct with the dispersed initial condition of run `run`:
//   d.r0, d.v0   the dispersed injection state [m], [m/s]
//   d.q0, d.w0   the dispersed attitude and body rate
//   d.att_err, d.tip   the attitude error and the tip-off
//   d.mass_mult, d.inertia_mult, d.tmax_mult, d.st_sigma_mult
//
// The law is the one the batch uses (cpp/simulation/sad_dispersion.{h,cpp}):
// a white Gaussian with sigma = envelope/3, truncated at 3 sigma, so the
// envelope is the 3-sigma value and no draw ever leaves it.  One
// implementation, so the Simulink Monte-Carlo and the batch Monte-Carlo are
// the same ensemble.
//
// The MEX exists because the *block* deliberately has no dispersion (the
// contract: the block takes explicit initial conditions); the caller asks this
// helper for them.

#include "mex.h"

#include "sad_dispersion.h"
#include "sad_simulink_api.h"

#include <cmath>
#include <cstring>

namespace {

void add_double(mxArray* m, const char* name, double v) {
    mxAddField(m, name);
    mxSetField(m, 0, name, mxCreateDoubleScalar(v));
}

void add_vec(mxArray* m, const char* name, const double* v, int n) {
    mxArray* a = mxCreateDoubleMatrix(1, n, mxREAL);
    std::memcpy(mxGetPr(a), v, sizeof(double) * static_cast<std::size_t>(n));
    mxAddField(m, name);
    mxSetField(m, 0, name, a);
}

} // namespace

void mexFunction(int nlhs, mxArray* plhs[], int nrhs, const mxArray* prhs[]) {
    if (nlhs > 1)
        mexErrMsgIdAndTxt("sad:disp:tooManyOutputs",
                          "sad_dispersion returns one struct.");

    if (nrhs < 2 || nrhs > 4)
        mexErrMsgIdAndTxt("sad:disp:args",
                          "sad_dispersion(seed, run [, r_env, v_env]).");

    const unsigned seed = static_cast<unsigned>(mxGetScalar(prhs[0]));
    const int run = static_cast<int>(mxGetScalar(prhs[1]));

    // The nominal state comes from the validated preset, so the dispersed
    // injection state is centred exactly on the plant's nominal orbit.
    sad_sl_config cfg;
    sad_sl_config_default(&cfg);

    sad::DispersionParams p;
    p.seed       = seed;
    p.disp_r_m   = cfg.disp_r_m;
    p.disp_v_mps = cfg.disp_v_mps;
    if (nrhs >= 3) p.disp_r_m   = mxGetScalar(prhs[2]);
    if (nrhs >= 4) p.disp_v_mps = mxGetScalar(prhs[3]);

    const double nom_r[3] = {cfg.R_orbit, 0.0, 0.0};
    const double nom_v[3] = {0.0, std::sqrt(cfg.mu / cfg.R_orbit), 0.0};
    const double nom_q[4] = {0.0, 0.0, 0.0, 1.0};
    const double nom_w[3] = {0.017, 0.0087, -0.0087};

    sad::DispersionDraw d;
    sad::dispersion_draw(p, run, nom_r, nom_v, nom_q, nom_w, 12, d);

    mxArray* m = mxCreateStructMatrix(1, 1, 0, NULL);
    add_vec(m, "r0", d.r0, 3);
    add_vec(m, "v0", d.v0, 3);
    add_vec(m, "q0", d.q0, 4);
    add_vec(m, "w0", d.w0, 3);
    add_vec(m, "att_err", d.att_err, 3);
    add_vec(m, "tip", d.tip, 3);
    add_vec(m, "inertia_mult", d.inertia, 3);
    add_vec(m, "tmax_mult", d.tmax, 12);
    add_double(m, "mass_mult", d.mass);
    add_double(m, "st_sigma_mult", d.st_sigma_mult);
    plhs[0] = m;
}
