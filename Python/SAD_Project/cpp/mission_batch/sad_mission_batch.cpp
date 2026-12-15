#include "sad_mission_batch.h"
#include "sad_single_run.h"
#include "sad_dispersion.h"
#include "sad_disturbance_config.h"
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <vector>

#ifdef SAD_WITH_HEYOKA
#include "sad_dynamics_heyoka.h"
#include "sad_dynamics_heyoka_track.h"
#endif

namespace sad {

// Standard 12-thruster 6-DOF geometry (same layout as core/config.py):
// 4 on +/-X, 4 on +/-Z, 4 on +/-Y, at the face edges.  Rank 6, full +/- authority.

// ---------------------------------------------------------------------------
// Dispersion draws (P1 of REQ-001)
// ---------------------------------------------------------------------------
// One independent stream per run index.  This makes the dispersion
//   * white in the run index        (independent draws, no structure),
//   * common random numbers         (identical for every candidate, so a
//     candidate-to-candidate comparison cancels the injection dispersion),
//   * independent of N               (run i always draws the same numbers).
// The old code used a single stream shared by all runs, which made the draws
// depend on how many runs preceded them.

static inline std::uint64_t splitmix64(std::uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

// The dispersion law lives in cpp/simulation/sad_dispersion.h: one
// implementation, shared by the batch, the Simulink MC model and the
// diagnostics.

// ---------------------------------------------------------------------------
// PREFIRE-like 6U disturbance preset.  The numbers live in
// sad_disturbance_config.h; this only maps them onto BatchParams.  Controller
// and thruster tuning remain the default 6U values.
// ---------------------------------------------------------------------------
BatchParams prefire_batch_params() {
    BatchParams bp;
    bp.mass        = prefire::MASS_KG;
    bp.R_ORBIT     = prefire::R_ORBIT_M;
    bp.MU          = prefire::MU_EARTH_M3_S2;
    bp.inclination_deg = prefire::INCLINATION_DEG;
    bp.box_x       = prefire::BOX_X_M;
    bp.box_y       = prefire::BOX_Y_M;
    bp.box_z       = prefire::BOX_Z_M;
    bp.inertia_xx  = prefire::IXX_KGM2;
    bp.inertia_yy  = prefire::IYY_KGM2;
    bp.inertia_zz  = prefire::IZZ_KGM2;
    bp.thruster_truth.enabled            = true;
    bp.thruster_truth.sigma_thrust       = prefire::THRUST_SIGMA_REL;
    bp.thruster_truth.sigma_thrust_bias  = prefire::THRUST_SCALE_SIGMA_REL;
    bp.thruster_truth.sigma_misalign_deg = prefire::THRUST_MISALIGN_SIGMA_DEG;
    bp.thruster_truth.seed               = 0u;   // use the per-run seed
    bp.disturbance = prefire::disturbance_params();
    return bp;
}

// ---------------------------------------------------------------------------
// "Complete" 6U batch preset: all five disturbance sources active, with the
// atmosphere and magnetic field reference values taken from NRLMSISE-00/JB2008
// and IGRF-13.  The orbit/spacecraft/thruster numbers come from the PREFIRE
// reference (sad_disturbance_config.h); only the disturbance budget changes.
// ---------------------------------------------------------------------------
BatchParams complete_batch_params() {
    BatchParams bp = prefire_batch_params();

    // All five sources active.
    bp.disturbance.gravity_gradient.enabled = true;
    bp.disturbance.drag.enabled       = true;
    bp.disturbance.magnetic.enabled   = true;
    bp.disturbance.third_body.enabled = true;
    bp.disturbance.solar_radiation.enabled = true;

    // NRLMSISE-00 / JB2008 representative total mass density at 520 km,
    // high solar activity (PREFIRE RHO_SOLAR_MAX).  The exponential fallback
    // uses this as rho_ref; a caller may inject a live NRLMSISE-00/JB2008
    // evaluation through DisturbanceInput::rho (sad_single_run.cpp).
    bp.disturbance.drag.rho_ref = prefire::RHO_SOLAR_MAX;

    // IGRF-13 representative equatorial surface field.
    bp.disturbance.magnetic.b0 = 3.12e-5;

    // Residual dipole: |m| = 0.028 A m^2 along the reference direction.
    bp.disturbance.magnetic.dipole_b = Vec3(prefire::DIPOLE_B_X,
                                            prefire::DIPOLE_B_Y,
                                            prefire::DIPOLE_B_Z);

    return bp;
}

static void run_mission_batch_impl(int N, unsigned seed, const BatchParams &bp,
                                   BatchResult &out, const TunerHook &hook,
                                   const EnvironmentProvider &env,
                                   const std::vector<double>& calibration_epochs = {},
                                   const CalibrationHook& calibration = {}) {
    out.final_rate.assign(N, 0.0);
    out.fuel_used.assign(N, 0.0);
    out.detumble_settle.assign(N, 0.0);
    out.slew_settle.assign(N, 0.0);
    out.orbit_err.assign(N, 0.0);
    out.box_max.assign(N, 0.0);
    out.track_ang_mean.assign(N, 0.0);
    out.track_ang_max.assign(N, 0.0);
    out.point_ang_rms.assign(N, std::nan("1"));
    out.point_raw_rms_deg.assign(N, std::nan("1"));
    out.point_ground_rms_m.assign(N, std::nan("1"));
    out.point_ground_mean_m.assign(N, std::nan("1"));
    out.point_ground_max_m.assign(N, std::nan("1"));
    out.point_ground_p50_m.assign(N, std::nan("1"));
    out.point_ground_p68_m.assign(N, std::nan("1"));
    out.point_ground_p95_m.assign(N, std::nan("1"));
    out.ground_pass_r95_m.resize(N);
    out.ground_pass_coverage.resize(N);
    out.ground_pass_visible.resize(N);
    out.point_axis_cross_p50_m.assign(N, std::nan("1"));
    out.point_axis_cross_p95_m.assign(N, std::nan("1"));
    out.point_axis_inplane_p50_m.assign(N, std::nan("1"));
    out.point_axis_inplane_p95_m.assign(N, std::nan("1"));
    out.point_raw_max_deg.assign(N, std::nan("1"));

    out.point_ang_mean.assign(N, std::nan("1"));
    out.point_ang_max.assign(N, std::nan("1"));
    out.point_cone_rms.assign(N, std::nan("1"));
    out.point_cone_max.assign(N, std::nan("1"));
    out.point_cone_frac.assign(N, std::nan("1"));
    out.point_visible_frac.assign(N, std::nan("1"));
    out.est_att_rms.assign(N, 0.0);
    out.est_att_max.assign(N, 0.0);
    out.est_att_rms_track.assign(N, 0.0);
    out.est_att_rms_settle.assign(N, 0.0);
    out.est_att_rms_detumble.assign(N, 0.0);
    out.est_att_rms_slew.assign(N, 0.0);
    out.est_att_rms_obs.assign(N, 0.0);
    out.est_att_rms_quiet.assign(N, 0.0);

    out.est_att_rms_coast.assign(N, 0.0);
    out.est_t_first_fix.assign(N, 0.0);
    out.est_t_max.assign(N, 0.0);
    out.st_meas_rms.assign(N, 0.0);
    out.st_meas_max.assign(N, 0.0);
    out.st_meas_rms_band.assign(N, 0.0);
    out.st_meas_max_band.assign(N, 0.0);
    out.ctrl_accel_rms_settle_deg_s2.assign(N, 0.0);
    out.ctrl_accel_rms_track_deg_s2.assign(N, 0.0);
    out.ctrl_accel_max_settle_deg_s2.assign(N, 0.0);
    out.ctrl_accel_max_track_deg_s2.assign(N, 0.0);
    out.ctrl_rate_max_settle_deg_s.assign(N, 0.0);
    out.ctrl_rate_max_track_deg_s.assign(N, 0.0);
    out.thr_fire_frac_settle.assign(N, 0.0);
    out.thr_fire_frac_track.assign(N, 0.0);
    out.thr_switch_per_s_settle.assign(N, 0.0);
    out.thr_switch_per_s_track.assign(N, 0.0);
    out.ctrl_jerk_rms_settle_deg_s3.assign(N, 0.0);
    out.ctrl_jerk_rms_track_deg_s3.assign(N, 0.0);
    out.settle_blind_frac.assign(N, 0.0);
    out.st_max_outage_s.assign(N, 0.0);
    out.st_frames_total.assign(N, 0.0);
    out.st_frames_valid.assign(N, 0.0);
    out.st_bad_rate.assign(N, 0.0);
    out.st_bad_stars.assign(N, 0.0);
    out.st_bad_sun.assign(N, 0.0);
    out.st_bad_earth.assign(N, 0.0);
    out.st_unacquired.assign(N, 0.0);
    out.st_dropout.assign(N, 0.0);
    out.st_failed.assign(N, 0.0);



    out.est_att_max_detumble.assign(N, 0.0);
    out.est_att_max_slew.assign(N, 0.0);
    out.est_att_max_track.assign(N, 0.0);
    out.est_bias_rms.assign(N, 0.0);
    out.est_st_bias_hat.assign(static_cast<std::size_t>(N) * 3, 0.0);
    out.est_st_bias2_hat.assign(static_cast<std::size_t>(N) * 3, 0.0);
    out.est_st_bias_drawn.assign(static_cast<std::size_t>(N) * 3, 0.0);
    out.est_st_bias2_drawn.assign(static_cast<std::size_t>(N) * 3, 0.0);
    out.est_st_bias_err_rms.assign(N, std::nan("1"));
    out.est_st_bias2_err_rms.assign(N, std::nan("1"));
    out.est_st_bias_diff_err_rms.assign(N, std::nan("1"));
    out.est_nis_diff_per_dof.assign(N, std::nan("1"));
    out.est_nis_common_per_dof.assign(N, std::nan("1"));
    out.st_geom_frac.assign(N, std::nan("1"));
    out.st_streak_px.assign(N, std::nan("1"));
    out.st_sig_geom.assign(N, std::nan("1"));
    out.st_n_st.assign(N, std::nan("1"));
    out.bank_rms.assign(static_cast<std::size_t>(N) * 4, 0.0);
    out.bank_max.assign(static_cast<std::size_t>(N) * 4, 0.0);
    out.bank_pub.assign(static_cast<std::size_t>(N) * 4, 0.0);
    out.est_nis_mean.assign(N, std::nan("1"));
    out.est_nis_track_mean.assign(N, std::nan("1"));
    out.est_nis_cover95.assign(N, std::nan("1"));
    out.est_nees_mean.assign(N, std::nan("1"));
    out.est_nees_track_mean.assign(N, std::nan("1"));
    out.est_nees_cover95.assign(N, std::nan("1"));
    out.est_nees_att_mean.assign(N, std::nan("1"));
    out.est_nees_att_track_mean.assign(N, std::nan("1"));
    out.est_nees_att_cover95.assign(N, std::nan("1"));
    out.jae_faults.assign(N, 0);
    out.reached_track.assign(N, 0);
    out.failed.assign(N, 0);
    out.track_gate_open.assign(N, 0);
    out.track_gate_count.assign(N, 0);
    out.track_gate_ang_max.assign(N, std::nan("1"));

    // fresh timing payload
    out.timing = BatchTiming();
    out.timing.enabled = bp.timing;
    out.timing.run_ms.clear();
    out.timing.run_setup_ms.clear();
    out.timing.run_dispersion_ms.clear();
    out.timing.run_steps.clear();
    out.timing.run_phase_steps.clear();
    // One allocation per vector instead of log2(N) reallocations.
    if (N > 0) {
        const auto n = static_cast<std::size_t>(N);
        out.timing.run_ms.reserve(n);
        out.timing.run_setup_ms.reserve(n);
        out.timing.run_dispersion_ms.reserve(n);
        out.timing.run_steps.reserve(n);
        out.timing.run_phase_steps.reserve(n);
    }

    const bool timing = bp.timing;
    g_timing.reset();
    g_timing.enabled = timing;
    double _batch_t0 = timing ? sad_now_ns() : 0.0;

    const bool cached_alloc = bp.cached_alloc;

    // Native environment provider built once: it only carries the model
    // configuration, so every run can share it.  An explicit provider passed
    // to run_mission_batch takes precedence.
    const EnvironmentProvider native_env =
        (!env && bp.external_environment.enabled)
            ? make_nrlmsise_igrf_environment(bp.external_environment)
            : EnvironmentProvider{};

#ifdef SAD_WITH_HEYOKA
    // One compiled Taylor system is reused across all runs and optimizer calls.
    HeyokaDynamics *hey = nullptr;
    if (bp.use_heyoka) {
        hey = &heyoka_dynamics_shared(bp.heyoka_tol, bp.heyoka_compact);
    }
#else
    if (bp.use_heyoka) {
        throw std::runtime_error("Heyoka backend is not available in this build");
    }
#endif

    // nominal inertia: explicit principal values win, otherwise derive from
    // the box (legacy 6U behaviour).
    double mass0 = bp.mass;
    const double LX = bp.box_x, LY = bp.box_y, LZ = bp.box_z;
    double IX = (bp.inertia_xx > 0.0) ? bp.inertia_xx
                                      : mass0/12.0*(LY*LY+LZ*LZ);
    double IY = (bp.inertia_yy > 0.0) ? bp.inertia_yy
                                      : mass0/12.0*(LX*LX+LZ*LZ);
    double IZ = (bp.inertia_zz > 0.0) ? bp.inertia_zz
                                      : mass0/12.0*(LX*LX+LY*LY);
    Mat3 inertia0 = Mat3::Zero();
    inertia0(0,0)=IX; inertia0(1,1)=IY; inertia0(2,2)=IZ;

#ifdef SAD_WITH_HEYOKA
    HeyokaTrack* hey_track = nullptr;
    if (bp.track_embedded) hey_track = &heyoka_track_shared(bp.heyoka_tol, bp.heyoka_compact);
    // Two-orbit horizon of the optional embedded accelerator.  Only the
    // embedded branch consumes it; the closed-loop path leaves it out.
    const double T_ORBIT = 2.0 * M_PI * std::sqrt(bp.R_ORBIT*bp.R_ORBIT*bp.R_ORBIT / bp.MU);
    const double TRACK_DUR = 2.0 * T_ORBIT;
#endif

    // Adapter: the batch keeps its Heyoka Taylor backend, while sad::SingleRun
    // stays free of any Heyoka/Boost dependency (which is what lets the
    // Simulink block build with a plain C++ toolchain).
#ifdef SAD_WITH_HEYOKA
    struct HeyokaAdapter final : PlantIntegrator {
        HeyokaDynamics* h = nullptr;
        void reset(const DynamicsState& s) override { if (h) h->reset(s); }
        void step(const DynamicsInput& u, DynamicsState& s, DynamicsOutput& y, double dt) override {
            if (h) h->step(u, s, y, dt);
            else   dynamics_step(u, s, y, dt);
        }
    } hey_adapter;
    if (hey) hey_adapter.h = hey;
#endif

    // Per-run invariants: identical for every run and every candidate, so
    // they are built once outside the loop (the dispersion only scales them).
    const ThrusterParams tp_base = default_thruster_params(bp.thruster_preset);
    const Vec3 pd_inertia0(IX, IY, IZ);
    const double inc_rad = bp.inclination_deg * M_PI / 180.0;
    const double inc_c = std::cos(inc_rad);
    const double inc_s = std::sin(inc_rad);
    const double raan_rad = bp.raan_deg * M_PI / 180.0;
    const double raan_c = std::cos(raan_rad);
    const double raan_s = std::sin(raan_rad);
    // Elliptical orbit: perigee radius and perigee speed from semi-major axis
    // (R_ORBIT) and eccentricity.  Spacecraft starts at perigee on the +X axis.
    const double rp = bp.R_ORBIT * (1.0 - bp.eccentricity);
    const double v_p = std::sqrt(bp.MU * (2.0 / rp - 1.0 / bp.R_ORBIT));
    const double nom_r[3] = {rp, 0.0, 0.0};
    const double nom_v[3] = {0.0, v_p, 0.0};
    const double* nom_w = bp.initial_body_rate.data();
    const double nom_q[4] = {0.0, 0.0, 0.0, 1.0};

    for (int run = 0; run < N; ++run) {
        const int run_global = bp.run_offset + run;
        double _run_t0 = timing ? sad_now_ns() : 0.0;

        // ---------------- dispersion ----------------
        double _disp_t0 = timing ? sad_now_ns() : 0.0;
        double mass = mass0;
        Mat3 inertia = inertia0;
        Vec4 q0(0,0,0,1);
        Vec3 w0(nom_w[0], nom_w[1], nom_w[2]); // OMEGA0
        Vec3 r0(nom_r[0], nom_r[1], nom_r[2]);
        Vec3 v0(nom_v[0], nom_v[1], nom_v[2]);

        // The dispersion ensemble: one implementation, shared with the
        // Simulink MC model and the diagnostics
        // (cpp/simulation/sad_dispersion).  The law is a white Gaussian
        // truncated at 3 sigma; the configured magnitudes are the 3-sigma
        // envelope.
        double tmax_mult[12];
        for (int i = 0; i < 12; ++i) tmax_mult[i] = 1.0;
        double st_sigma_mult = 1.0;
        if (bp.disperse) {
            sad::DispersionParams dp;
            dp.disp_r_m   = bp.disp_r_m;
            dp.disp_v_mps = bp.disp_v_mps;
            dp.seed       = seed;
            dp.flat       = bp.disp_flat;
            sad::DispersionDraw d;
            sad::dispersion_draw(dp, run_global, nom_r, nom_v, nom_q, nom_w, 12, d);
            mass = mass0 * d.mass;
            for (int i=0;i<3;++i) inertia(i,i) *= d.inertia[i];
            w0 = Vec3(nom_w[0], nom_w[1], nom_w[2]) + Vec3(d.tip[0], d.tip[1], d.tip[2]);
            q0 = Vec4(d.q0[0], d.q0[1], d.q0[2], d.q0[3]);
            r0 = Vec3(d.r0[0], d.r0[1], d.r0[2]);
            v0 = Vec3(d.v0[0], d.v0[1], d.v0[2]);
            for (int i = 0; i < 12; ++i) tmax_mult[i] = d.tmax[i];
            st_sigma_mult = d.st_sigma_mult;
        }
        if (bp.inclination_deg != 0.0) {
            // Rotate the (possibly dispersed) initial state about the x axis
            // (inclination), then about the z axis (RAAN).
            const Vec3 r_inc(r0.x(), inc_c * r0.y() - inc_s * r0.z(),
                             inc_s * r0.y() + inc_c * r0.z());
            const Vec3 v_inc(v0.x(), inc_c * v0.y() - inc_s * v0.z(),
                             inc_s * v0.y() + inc_c * v0.z());
            if (bp.raan_deg != 0.0) {
                const Vec3 r_rot(raan_c * r_inc.x() - raan_s * r_inc.y(),
                                 raan_s * r_inc.x() + raan_c * r_inc.y(),
                                 r_inc.z());
                const Vec3 v_rot(raan_c * v_inc.x() - raan_s * v_inc.y(),
                                 raan_s * v_inc.x() + raan_c * v_inc.y(),
                                 v_inc.z());
                r0 = r_rot;
                v0 = v_rot;
            } else {
                r0 = r_inc;
                v0 = v_inc;
            }
        }
        if (timing) {
            g_timing.add(TDispersion, sad_now_ns() - _disp_t0);
            out.timing.run_dispersion_ms.push_back((sad_now_ns() - _disp_t0) / 1e6);
        }

        // ---------------- per-run setup ----------------
        double _setup_t0 = timing ? sad_now_ns() : 0.0;
        // Geometry and nominal thrust come from the library preset, so the
        // batch and the Simulink block cannot drift apart.
        ThrusterParams tp = tp_base;
        if (bp.disperse) {
            for (int i = 0; i < tp.n && i < 12; ++i) tp.tmax[i] *= tmax_mult[i];
        }

        // star tracker
        StarTrackerParams stp;
        if (bp.star_tracker_model == 1) {
            stp.sigma = 3.5e-6; stp.rate_cap = 0.0523599; stp.dropout_prob = 0.0; stp.seed = seed + run_global;
            if (bp.disperse) stp.sigma = 3.5e-6 * st_sigma_mult;
        } else {
            stp.sigma = 1e-4; stp.rate_cap = 0.1; stp.dropout_prob = bp.st_dropout_prob;
            stp.seed = seed + run_global;
            if (bp.disperse) stp.sigma = 1e-4 * st_sigma_mult;
        }

        // ---------------- scenario ----------------
        ScenarioSpec spec;
        spec.R_orbit = bp.R_ORBIT;
        spec.mu      = bp.MU;
        spec.mass    = mass;
        spec.inertia = inertia;
        spec.q0      = q0;
        spec.w0      = w0;
        spec.r0      = r0;
        spec.v0      = v0;
        spec.gravity_gradient = true;
        spec.disturbance = bp.disturbance;

        spec.pd.detumble_K  = bp.detumble_K;
        spec.pd.detumble_P  = bp.detumble_P;
        spec.pd.detumble_Ki = bp.detumble_Ki;
        spec.pd.slew_K      = bp.slew_K;
        spec.pd.slew_P      = bp.slew_P;
        spec.pd.slew_Ki     = bp.slew_Ki;
        spec.pd.track_K     = bp.track_K;
        spec.pd.track_P     = bp.track_P;
        spec.pd.track_Ki    = bp.track_Ki;
        // nominal inertia for the step-aware PD (not the dispersed plant value)
        spec.pd.inertia = pd_inertia0;
        spec.pd.implicit_dt = bp.implicit_pd;
        spec.pd.implicit_track_only = bp.implicit_track_only;
        spec.pd.error_form = bp.att_error_form;
        spec.pd.integral_limit = bp.pd_integral_limit;
        spec.use_rw = bp.use_rw;
        spec.rw_tau_max = bp.rw_tau_max;
        spec.rw_momentum_max = bp.rw_momentum_max;
        spec.feedforward_mag = bp.feedforward_mag;
        spec.feedforward_analytic = bp.feedforward_analytic;
        spec.tau_max = bp.tau_max;

        spec.thrusters    = tp;
        spec.thruster_preset = bp.thruster_preset;
        spec.thrusters.truth = bp.thruster_truth;
        spec.thruster_mode = bp.thruster_mode;
        // ---- estimator chain ----
        spec.att_ukf.enabled    = bp.att_ukf && !bp.est_qraukf;
        spec.qraukf.enabled     = bp.est_qraukf;
        spec.qraukf.disable_gauge = bp.qraukf_disable_gauge;
        spec.qraukf_seed_truth_t_s = bp.qraukf_seed_truth_t_s;
        spec.qraukf_seed_truth_t2_s = bp.qraukf_seed_truth_t2_s;
        spec.maneuver_t0_s = bp.maneuver_t0_s;
        spec.maneuver_t2_s = bp.maneuver_t2_s;
        spec.maneuver_starts_s = bp.maneuver_starts_s;
        spec.common_bias_update_epochs_s = bp.common_bias_update_epochs_s;
        for (const auto& bias : bp.common_bias_updates)
            spec.common_bias_updates.emplace_back(bias.data());
        spec.maneuver_hold_s = bp.maneuver_hold_s;
        spec.maneuver_slew_s = bp.maneuver_slew_s;
        spec.maneuver_axes = bp.maneuver_axes;
        spec.maneuver_angle_deg = bp.maneuver_angle_deg;
        spec.est_track_only     = bp.est_track_only;
        spec.ctrl_use_est      = bp.ctrl_use_est;
        spec.ctrl_predict     = bp.ctrl_predict;
        spec.ctrl_predict_true_rate = bp.ctrl_predict_true_rate;
        spec.ctrl_use_imu_rate = bp.ctrl_use_imu_rate;
        spec.ctrl_predict_truth = bp.ctrl_predict_truth;
        spec.est_primary_sigma_scale = bp.est_primary_sigma_scale;
        spec.est_command_midpoint = bp.est_command_midpoint;
        spec.inertia_coast_start_s = bp.inertia_coast_start_s;
        spec.est_command_torque_gain = bp.est_command_torque_gain;
        spec.est_command_torque_gain_epoch_s = bp.est_command_torque_gain_epoch_s;
        spec.est_disturbance_observer_tau_s = bp.est_disturbance_observer_tau_s;
        spec.est_disturbance_observer_epoch_s = bp.est_disturbance_observer_epoch_s;
        spec.est_disturbance_observer_rate = bp.est_disturbance_observer_rate;
        spec.est_disturbance_observer_attitude = bp.est_disturbance_observer_attitude;
        spec.est_rigid_body_midpoint = bp.est_rigid_body_midpoint;
        spec.ctrl_disturbance_rejection = bp.ctrl_disturbance_rejection;
        spec.diagnostic_truth_net_torque = bp.diagnostic_truth_net_torque;
        spec.ctrl_disturbance_rejection_gain = bp.ctrl_disturbance_rejection_gain;
        spec.lqg_ordering     = bp.lqg_ordering;
        spec.ctrl_use_est_rate = bp.ctrl_use_est_rate;
        spec.ctrl_attitude_window_s = bp.ctrl_attitude_window_s;
        spec.ctrl_attitude_tracker_fit = bp.ctrl_attitude_tracker_fit;
        spec.tracker_fit_pair_sigma_arcsec = bp.tracker_fit_pair_sigma_arcsec;
        spec.tracker_fit_drift_sigma_arcsec_s = bp.tracker_fit_drift_sigma_arcsec_s;
        spec.ctrl_attitude_window_rate = bp.ctrl_attitude_window_rate;
        spec.ctrl_attitude_window_linear = bp.ctrl_attitude_window_linear;
        spec.ctrl_transport_rate_tau_s = bp.ctrl_transport_rate_tau_s;
        spec.ctrl_attitude_weight_tau_s = bp.ctrl_attitude_weight_tau_s;
        spec.ctrl_delay        = bp.ctrl_delay;
        spec.est_decimate       = bp.est_decimate;
        spec.est_ideal_rate     = bp.est_ideal_rate;
        spec.att_ukf.alpha      = bp.ukf_alpha;
        spec.att_ukf.beta       = bp.ukf_beta;
        spec.att_ukf.kappa      = bp.ukf_kappa;
        spec.att_ukf.gamma      = bp.ukf_gamma;
        spec.att_ukf.q_obs      = bp.ukf_q_obs;
        spec.att_ukf.q_gyro     = bp.ukf_q_gyro;
        spec.att_ukf.q_bias     = bp.ukf_q_bias;
        spec.att_ukf.p0_att     = bp.ukf_p0_att;
        spec.att_ukf.p0_bias    = bp.ukf_p0_bias;
        spec.att_ukf.gate_sigma = bp.ukf_gate_sigma;
        // The rate source (see BatchParams::est_variant).
        switch (bp.est_variant) {
            case 2:
                spec.att_ukf.rate_source = sad::AttUkfParams::RateSource::Actuator;
                break;
            case 3:
                spec.att_ukf.rate_source = sad::AttUkfParams::RateSource::ImuAndActuator;
                break;
            default:
                spec.att_ukf.rate_source = sad::AttUkfParams::RateSource::Imu;
                break;
        }
        spec.att_ukf.p0_rate    = bp.ukf_p0_rate;
        spec.att_ukf.q_rate     = bp.ukf_q_rate;
        spec.att_ukf.q_att      = bp.ukf_q_att;
        spec.att_ukf.r_rate     = bp.ukf_r_rate;

        // ---- QRAUKF (QRAUKF-001) ---------------------------------------
        spec.qraukf.alpha      = bp.qraukf_alpha;
        spec.qraukf.beta       = bp.qraukf_beta;
        spec.qraukf.kappa      = bp.qraukf_kappa;
        spec.qraukf.gamma      = bp.qraukf_gamma;
        spec.qraukf.q_obs      = bp.qraukf_q_obs;
        spec.qraukf.q_gyro     = bp.qraukf_q_gyro;
        spec.qraukf.q_bias     = bp.qraukf_q_bias;
        spec.qraukf.q_st       = bp.qraukf_q_st;
        spec.qraukf.p0_att     = bp.qraukf_p0_att;
        spec.qraukf.p0_bias    = bp.qraukf_p0_bias;
        spec.qraukf.p0_st      = bp.qraukf_p0_st;
        spec.qraukf.n_st_heads = bp.qraukf_n_st_heads;
        spec.qraukf.gate_sigma = bp.qraukf_gate_sigma;
        spec.qraukf.gate_bias_sigma = bp.qraukf_gate_bias_sigma;
        spec.qraukf.huber_delta = bp.qraukf_huber_delta;
        spec.qraukf.rho        = bp.qraukf_rho;
        spec.qraukf.adapt      = bp.qraukf_adapt;
        spec.qraukf.tangent_predict = bp.qraukf_tangent_predict;
        spec.qraukf.skip_zero_predict = bp.qraukf_skip_zero_predict;
        spec.qraukf.adapt_freeze_after = bp.qraukf_adapt_freeze;
        spec.qraukf.jae_fault_detect = bp.qraukf_jae_fault_detect;
        spec.qraukf.jae_chi2_threshold = bp.qraukf_jae_chi2_threshold;
        spec.qraukf.p0_rate    = bp.qraukf_p0_rate;
        spec.qraukf.q_rate     = bp.qraukf_q_rate;
        spec.qraukf.q_att      = bp.qraukf_q_att;
        spec.qraukf.r_rate     = bp.qraukf_r_rate;
        spec.qraukf.disturbance_feedforward = bp.qraukf_disturbance_feedforward;
        spec.qraukf.inertia_error_pct = bp.qraukf_inertia_error_pct;
        // The torque-model reference.  The actuator variant has no rate
        // measurement, so it needs the physical inertia; the hybrid measures
        // the rate error against the model, and the unit reference (the AttUkf
        // baseline) is the one its CMA-ES optimum was found on.  See
        // docs/QRAUKF_RESULTS.md, section 4.
        spec.qraukf.inertia = pd_inertia0;   // physical inertia for all variants
        switch (bp.est_variant) {
            case 2:
                spec.qraukf.rate_source = sad::QraUkfParams::RateSource::Actuator;
                break;
            case 3:
                spec.qraukf.rate_source = sad::QraUkfParams::RateSource::ImuAndActuator;
                break;
            case 4:
                // Experimental hybrid-feedforward variant: the IMU is the
                // rate source and the actuator enters only through the
                // commanded-torque midpoint feedforward.  This is the
                // "actuator as a control torque feedforward, not as a rate
                // model" test; the torque_midpoint flag is forced below.
                spec.qraukf.rate_source = sad::QraUkfParams::RateSource::Imu;
                break;
            default:
                spec.qraukf.rate_source = sad::QraUkfParams::RateSource::Imu;
                break;
        }
        spec.imu.seed           = seed + run_global;
        spec.imu_model          = bp.imu_model;
        if (bp.imu_model == 2) {
            // DMU41-02: 0.02 deg/sqrt(h) ARW (1.2 as/sqrt(s)), 7 deg/h
            // turn-on (7 as/s); the 0.1 deg/h bias instability is below the
            // ARW over a 58 s coast and is not added as a random walk.
            for (int k = 0; k < 3; ++k) {
                spec.imu.gyro_arw[k]       = 5.8178e-6;
                spec.imu.gyro_bias0[k]     = 3.3940e-5;
                spec.imu.gyro_bias_walk[k] = 0.0;
            }
            spec.imu.bias_tau = 300.0;
        }
        for (int k = 0; k < 3; ++k) {
            spec.imu.gyro_arw[k] *= bp.imu_noise_scale;
            spec.imu.gyro_bias0[k] *= bp.imu_noise_scale;
            spec.imu.gyro_bias_walk[k] *= bp.imu_noise_scale;
        }
        spec.cached_alloc  = cached_alloc;


        // orbit radius hold (REQ-001 option b)
        spec.phase_semimajor_offset_m = bp.phase_semimajor_offset_m;
        spec.phase_start_s = bp.phase_start_s;
        spec.phase_end_s = bp.phase_end_s;
        spec.orbit_hold.enabled    = bp.orbit_hold;
        spec.orbit_hold.r_ref      = bp.R_ORBIT;
        spec.orbit_hold.deadband   = bp.orbit_hold_deadband_m;
        spec.orbit_hold.a_deadband = bp.orbit_hold_a_deadband_m;
        spec.orbit_hold.k_a        = bp.orbit_hold_k_a;
        spec.orbit_hold.k_x        = bp.orbit_hold_k_x;
        spec.orbit_hold.k_xd       = bp.orbit_hold_k_xd;
        spec.orbit_hold.max_accel  = bp.orbit_hold_max_accel;

        spec.star = stp;
        // attitude filter bank: n = 1 leaves spec.bank at its default (the
        // single filter); above that the members come straight from BatchParams
        spec.bank.n_total       = bp.est_bank_n;
        spec.bank.w_lo          = bp.bank_w_lo;
        spec.bank.w_hi          = bp.bank_w_hi;
        spec.bank.coast_enter   = bp.bank_coast_enter;
        spec.bank.coast_exit    = bp.bank_coast_exit;
        spec.bank.handover_copy = bp.bank_handover;
        {
            const BankMemberBatch* mb[3] = {&bp.bank1, &bp.bank2, &bp.bank3};
            for (int k = 0; k < 3; ++k) {
                BankMemberParams& m = spec.bank.extra[k];
                m.kind = (mb[k]->kind == 1) ? BankKind::AttUkf : BankKind::QraUkf;
                m.qra.alpha    = mb[k]->alpha;
                m.qra.beta     = 2.0;
                m.qra.kappa    = 0.0;
                m.qra.gamma    = mb[k]->gamma;
                m.qra.q_obs    = mb[k]->q_obs;
                m.qra.q_gyro   = mb[k]->q_gyro;
                m.qra.q_bias   = mb[k]->q_bias;
                m.qra.rho      = mb[k]->rho;
                m.qra.huber_delta = mb[k]->delta;
                m.qra.gate_sigma  = mb[k]->gate_sigma;
                m.qra.gate_bias_sigma = 3.0;
                // The members follow the production adaptation switch (the
                // primary already does, at spec.qraukf.adapt).  Hardcoding
                // true here made them run the single-head estimator even
                // when the filter was configured with R fixed.
                m.qra.adapt    = spec.qraukf.adapt;
                m.qra.adapt_freeze_after = spec.qraukf.adapt_freeze_after;
                m.qra.rate_source = static_cast<QraUkfParams::RateSource>(mb[k]->rate_source);
                // The members' second-head sequential update is a dt=0 call;
                // carry the (experimental) skip switch so they don't pay for
                // the redundant identity time update either.
                m.qra.skip_zero_predict = spec.qraukf.skip_zero_predict;
            }
        }
        spec.star_tracker_model = bp.star_tracker_model;
        spec.catalogue_star.n_cat = bp.st_n_cat;
        spec.catalogue_star.noise_scale = bp.st_noise_scale;
        spec.catalogue_star.sigma_report_scale = bp.st_sigma_report_scale;
        spec.catalogue_star.bias_max = bp.st_bias_max;
        if (bp.st_sigma_static >= 0.0)
            spec.catalogue_star.sigma_static = bp.st_sigma_static;
        spec.catalogue_star.mount_cant_deg = bp.st_mount_cant_deg;
        spec.catalogue_star.mount_azim_deg = bp.st_mount_azim_deg;
        spec.catalogue_star.performance = (bp.star_tracker_model == 3);
        spec.catalogue_star.streak = bp.st_streak ||
                                      (bp.star_tracker_model == 4);
        spec.catalogue_star.streak_t_exp = bp.st_streak_t_exp;
        spec.catalogue_star.streak_ifov = bp.st_streak_ifov;
        spec.catalogue_star.streak_psf_sigma_px = bp.st_streak_psf_sigma_px;
        spec.catalogue_star.streak_max_px = bp.st_streak_max_px;
        if (bp.star_tracker_model == 3) {
            const double d2r = 3.14159265358979323846 / 180.0;
            auto fill_vec = [&](const std::vector<double>& flat,
                                std::vector<Vec3>& out) {
                out.clear();
                for (std::size_t i = 0; i + 2 < flat.size(); i += 3)
                    out.emplace_back(flat[i] * d2r, flat[i + 1] * d2r,
                                     flat[i + 2] * d2r);
            };
            fill_vec(bp.st_perf_bias_deg, spec.catalogue_star.perf_bias);
            fill_vec(bp.st_perf_bias2_deg, spec.catalogue_star.perf_bias2);
            fill_vec(bp.st_perf_white_deg, spec.catalogue_star.perf_white);
            fill_vec(bp.st_perf_white2_deg, spec.catalogue_star.perf_white2);
            spec.catalogue_star.perf_white_run_len = bp.st_perf_white_run_len;
            if (bp.st_perf_sigma_deg.size() >= 6) {
                spec.catalogue_star.perf_sigma = Vec3(
                    bp.st_perf_sigma_deg[0] * d2r,
                    bp.st_perf_sigma_deg[1] * d2r,
                    bp.st_perf_sigma_deg[2] * d2r);
                spec.catalogue_star.perf_sigma2 = Vec3(
                    bp.st_perf_sigma_deg[3] * d2r,
                    bp.st_perf_sigma_deg[4] * d2r,
                    bp.st_perf_sigma_deg[5] * d2r);
            }
            spec.catalogue_star.perf_seeds = bp.st_perf_seeds;
            spec.catalogue_star.perf_bad_stars = bp.st_perf_bad_stars;
            spec.catalogue_star.perf_sigma_report = bp.st_perf_sigma_report;
        }
        spec.imu_model = bp.imu_model;
        spec.point_mode = bp.point_mode;
        spec.earth_pointing_zenith = bp.earth_pointing_zenith;
        spec.earth_target_lon_deg = bp.earth_target_lon_deg;
        spec.earth_target_lat_deg = bp.earth_target_lat_deg;
        spec.point_cone_deg = bp.point_cone_deg;
        spec.point_ground_cone_deg = bp.point_ground_cone_deg;
        spec.point_error_mode = bp.point_error_mode;
        spec.ground_outer_gain = bp.ground_outer_gain;
        spec.ground_prediction_s = bp.ground_prediction_s;
        spec.ground_pass2_weight = bp.ground_pass2_weight;
        spec.ground_requirement_m = bp.ground_requirement_m;
        spec.cascade_outer_K  = bp.cascade_outer_K;
        spec.cascade_outer_P  = bp.cascade_outer_P;
        spec.cascade_outer_Ki = bp.cascade_outer_Ki;
        spec.point_axis_kpi = bp.point_axis_kpi;
        spec.point_axis_floor_deg = bp.point_axis_floor_deg;
        spec.lab10_detumble = bp.lab10_detumble;
        spec.lab10_pointing = bp.lab10_pointing;
        spec.point_controller = bp.point_controller;
        spec.intercept_horizon_s = bp.intercept_horizon_s;
        spec.intercept_capture_m = bp.intercept_capture_m;
        spec.intercept_low_horizon_s = bp.intercept_low_horizon_s;
        spec.intercept_low_capture_m = bp.intercept_low_capture_m;
        spec.intercept_torque_fraction = bp.intercept_torque_fraction;
        spec.point_task_lambda = bp.point_task_lambda;
        spec.point_task_floor_deg = bp.point_task_floor_deg;
        spec.point_task_kp_cross = bp.point_task_kp_cross;
        spec.point_task_kp_inplane = bp.point_task_kp_inplane;
        spec.point_task_kd_cross = bp.point_task_kd_cross;
        spec.point_task_kd_inplane = bp.point_task_kd_inplane;
        spec.point_task_ki_cross = bp.point_task_ki_cross;
        spec.point_task_ki_inplane = bp.point_task_ki_inplane;
        spec.point_controller_v2 = bp.point_controller_v2;
        spec.point_los_gain_cross = bp.point_los_gain_cross;
        spec.point_los_gain_inplane = bp.point_los_gain_inplane;
        spec.identity_attitude = bp.identity_attitude;
        spec.point_hold_nadir = bp.point_hold_nadir;
        spec.point_lead_s = bp.point_lead_s;
        spec.point_lead2_s = bp.point_lead2_s;
        spec.point_blend_settle_s = bp.point_blend_settle_s;
        spec.point_roll_avoid = bp.point_roll_avoid;
        spec.est_reset_t_s = bp.est_reset_t_s;
        spec.point_roll_max_deg = bp.point_roll_max_deg;
        spec.point_roll_rate_deg_s = bp.point_roll_rate_deg_s;
        spec.point_roll_margin_deg = bp.point_roll_margin_deg;
        spec.point_roll_release_deg_s = bp.point_roll_release_deg_s;
        spec.point_roll_n = bp.point_roll_n;
        spec.point_roll_dwell_s = bp.point_roll_dwell_s;
        spec.seed = seed + run_global;

        spec.sun.distance = 1.496e11;
        spec.sun.year     = 365.25 * 86400.0;
        spec.sun.phase0   = 0.5 * M_PI;
        spec.sun.roll_ref = Vec3(1, 0, 0);

        spec.mission.detumble_rate_tol = 0.05;
        spec.mission.detumble_time_min = 2.0;
        spec.mission.slew_angle_tol    = 0.1;
        spec.mission.slew_rate_tol     = 0.05;

        spec.dt_settle       = 0.1;
        spec.settle_substeps   = bp.settle_substeps;
        spec.track_ref_rate_max = bp.track_ref_rate_max;
        spec.point_blend_rate = bp.point_blend_rate;
        spec.point_hold_los = bp.point_hold_los;
        spec.track_fine_rate = bp.track_fine_rate;
        spec.est_torque_midpoint_rate = bp.est_torque_midpoint_rate;
        spec.est_update_then_predict = bp.est_update_then_predict;
        spec.st_secondary = bp.st_secondary;
        spec.st2_mount_cant_deg = bp.st2_mount_cant_deg;
        spec.st2_mount_azim_deg = bp.st2_mount_azim_deg;
        spec.qraukf.torque_midpoint = (bp.qraukf_torque_midpoint != 0);
        spec.qraukf.torque_scale = bp.qraukf_torque_scale;
        spec.qraukf.torque_lead = bp.qraukf_torque_lead;
        if (bp.est_variant == 4) {
            // Hybrid-feedforward: force the commanded-torque midpoint term on
            // every predict step; there is no actuator rate state or rate
            // measurement in this variant.
            spec.qraukf.torque_midpoint = true;
        }
        spec.qraukf.reset_consistent_after = bp.qraukf_reset_consistent;
        spec.settle_ctrl_decim = bp.settle_ctrl_decim;
        spec.dt_track        = bp.track_dt;
        spec.track_entry_gate_deg = bp.track_entry_gate_deg;
        spec.track_entry_hold_s   = bp.track_entry_hold_s;
        spec.track_entry_rate_tol = bp.track_entry_rate_tol;
        spec.t_settle_budget = bp.TS;
        spec.t_track         = bp.track_duration_s;
        spec.t_timeout_extra = 60.0;
        spec.stop_at_track_start = bp.track_embedded;
        spec.record_history = bp.record_history;
        spec.record_torque_diag = bp.record_torque_diag;
        spec.record_filter_diag = bp.record_filter_diag;
        spec.ctrl_noise_sigma_deg = bp.ctrl_noise_sigma_deg;
        spec.ctrl_rate_noise_sigma_deg_s = bp.ctrl_rate_noise_sigma_deg_s;
        spec.ctrl_rate_delay_steps = bp.ctrl_rate_delay_steps;
        spec.ctrl_rate_extrap_steps = bp.ctrl_rate_extrap_steps;
        spec.ctrl_lead_ref_steps = bp.ctrl_lead_ref_steps;
        spec.ctrl_st_common_bias = Vec3(bp.ctrl_st_common_bias.data());
        spec.ctrl_st_common_bias_epoch_s = bp.ctrl_st_common_bias_epoch_s;
        spec.ctrl_st_common_bias_second = Vec3(bp.ctrl_st_common_bias_second.data());
        spec.ctrl_st_common_bias_second_epoch_s = bp.ctrl_st_common_bias_second_epoch_s;
        spec.ctrl_est_shift_steps = bp.ctrl_est_shift_steps;

        SingleRun sim;
#ifdef SAD_WITH_HEYOKA
        if (hey) sim.set_integrator(&hey_adapter);
#endif
        sim.init(spec);
        // Live environment provider (NRLMSISE-00/JB2008 density, IGRF-13
        // field, ...).  Installed after init so the spec stays serialisable;
        // it is a runtime input, not configuration.
        if (env) sim.set_environment_provider(env);
        else if (native_env) sim.set_environment_provider(native_env);
        if (bp.online_tune) {
            OnlineTuneCfg tc;
            tc.enabled     = true;
            tc.horizon     = bp.online_horizon;
            tc.min_updates = bp.online_min_updates;
            tc.nis_window  = bp.online_nis_window;
            tc.nis_gate    = bp.online_nis_gate;
            sim.enable_online_tuning(tc);
        }
        if (timing) {
            g_timing.add(TPerRunSetup, sad_now_ns() - _setup_t0);
            out.timing.run_setup_ms.push_back((sad_now_ns() - _setup_t0) / 1e6);
        }

        // ---------------- one mission, one clock ----------------
        std::size_t calibration_index = 0;
        while (!sim.done()) {
            while (calibration && calibration_index < calibration_epochs.size() &&
                   sim.t() >= calibration_epochs[calibration_index]) {
                calibration(calibration_index, sim);
                ++calibration_index;
            }
            double _iter_t0 = timing ? sad_now_ns() : 0.0;
            sim.step();
            if (timing) g_timing.add(TLoopOverhead, sad_now_ns() - _iter_t0);
            // QRAUKF-002: the on-line horizon boundary.  The hook owns the
            // search; the simulation only supplies the stream and applies the
            // parameters it hands back.
            if (hook && sim.tuner_due()) {
                const QraUkfParams pnew = hook(run, sim.t(), sim.tuner_rows(),
                                               sim.qraukf_state().params);
                sim.apply_qraukf_params(pnew);
                sim.clear_tuner_rows();
            }
        }

        const RunSummary& rs = sim.summary();
        bool failed = rs.failed != 0;
        bool reached = rs.reached_track != 0;
        bool embedded = false;
        double t = sim.t();
        double final_rate = rs.final_rate;
        double fuel = rs.fuel_used;
        double detumble_settle_t = rs.detumble_settle;
        double slew_settle_t = rs.slew_settle;
        double orbit_err_mean = rs.orbit_err_mean;
        double box_max = rs.orbit_box_max;
        double track_ang_mean_v = rs.track_ang_mean;
        double track_ang_max_v = rs.track_ang_max;
        std::array<int,3> run_phase_steps{{(int)rs.phase_steps[0],
                                           (int)rs.phase_steps[1],
                                           (int)rs.phase_steps[2]}};
        int run_steps = (int)rs.steps;

        // ---------------- optional embedded two-orbit propagation ----------
        // Offline accelerator: instead of stepping the closed loop through the
        // track phase, propagate it with a compiled Taylor integrator.  It is a
        // different algorithm (not a step map), so it consumes the state at the
        // detumble/slew -> track boundary and computes its own KPIs.
#ifdef SAD_WITH_HEYOKA
        if (!failed && bp.track_embedded && hey_track != nullptr && sim.phase() == 2) {
            embedded = true;
            const DynamicsState& ds = sim.state();
            const ThrusterState& ts = sim.thruster();
            const QuatPDState&   qs = sim.controller();
            const double track_start = t;

            Mat3 Rbi_now = quat_to_dcm(ds.q);
            Vec3 frozen_roll = Rbi_now.transpose() * Vec3(0, 1, 0);

            HeyokaTrackInit init;
            init.r = ds.r;
            init.v = ds.v;
            init.q = ds.q;
            init.w = ds.w;
            init.z = qs.integral;
            init.fuel = ts.fuel_used;
            init.mass = mass;
            init.inertia = Vec3(inertia(0, 0), inertia(1, 1), inertia(2, 2));
            // The inverse is only ever consumed here (embedded initial state),
            // so the closed-loop path no longer computes it per run.
            const Mat3 invI = inertia.inverse();
            init.inv_inertia = Vec3(invI(0, 0), invI(1, 1), invI(2, 2));
            init.mu = bp.MU;
            init.tau_max = bp.tau_max;
            init.eps = 1e-6;
            init.z_max = 0.5;
            init.roll_ref = frozen_roll;

            double dtc = (bp.track_dt > 0) ? bp.track_dt : 1.0;
            double D0 = 1.0 + dtc * bp.track_P / IX + 0.5 * dtc * dtc * bp.track_K / IX;
            double D1 = 1.0 + dtc * bp.track_P / IY + 0.5 * dtc * dtc * bp.track_K / IY;
            double D2 = 1.0 + dtc * bp.track_P / IZ + 0.5 * dtc * dtc * bp.track_K / IZ;
            init.Keff[0] = bp.track_K / D0;
            init.Keff[1] = bp.track_K / D1;
            init.Keff[2] = bp.track_K / D2;
            init.Peff[0] = (bp.track_P + 0.5 * dtc * bp.track_K) / D0;
            init.Peff[1] = (bp.track_P + 0.5 * dtc * bp.track_K) / D1;
            init.Peff[2] = (bp.track_P + 0.5 * dtc * bp.track_K) / D2;
            init.Kieff[0] = bp.track_Ki / D0;
            init.Kieff[1] = bp.track_Ki / D1;
            init.Kieff[2] = bp.track_Ki / D2;

            hey_track->reset(init, t);

            int track_count = 0;
            double track_ang_sum = 0.0;
            double track_ang_max = 0.0;
            // Running accumulators: the vector used to be filled and then
            // walked twice (mean, then max).  Same order, same rounding.
            double orbit_err_sum = 0.0;
            long orbit_err_n = 0;

            HeyokaTrackResult seg = hey_track->propagate(track_start + TRACK_DUR, bp.track_sample_dt,
                [&](double tk, const std::array<double, 17>& st) {
                    Vec3 r(st[0], st[1], st[2]);
                    Vec4 q(st[6], st[7], st[8], st[9]);
                    q = quat_normalize(q);
                    Mat3 R = quat_to_dcm(q);

                    double sun_ang = 2.0 * M_PI * tk / (365.25 * 86400.0) + 0.5 * M_PI;
                    Vec3 sun_n(std::cos(sun_ang), std::sin(sun_ang), 0.0);
                    Vec3 sb = R * sun_n;
                    double cosang = sb[0];
                    if (cosang > 1.0) cosang = 1.0;
                    if (cosang < -1.0) cosang = -1.0;
                    double ang_sun = std::acos(cosang) * 180.0 / M_PI;

                    track_count++;
                    track_ang_sum += ang_sun;
                    if (ang_sun > track_ang_max) track_ang_max = ang_sun;

                    double rnorm = r.norm();
                    const double err_km = std::fabs(rnorm - bp.R_ORBIT) / 1000.0;
                    orbit_err_sum += err_km;
                    ++orbit_err_n;
                    if (err_km > box_max) box_max = err_km;
                });

            if (timing) {
                out.timing.heyoka_track_steps += seg.steps;
                if (out.timing.heyoka_track_min_step == 0.0 || seg.min_step < out.timing.heyoka_track_min_step)
                    out.timing.heyoka_track_min_step = seg.min_step;
                if (seg.max_step > out.timing.heyoka_track_max_step)
                    out.timing.heyoka_track_max_step = seg.max_step;
            }

            auto& last = seg.final_state;
            Vec4 qf(last[6], last[7], last[8], last[9]);
            qf = quat_normalize(qf);

            t = track_start + TRACK_DUR;
            fuel = last[16];
            final_rate = Vec3(last[10], last[11], last[12]).norm();
            reached = (track_count > 0);
            track_ang_mean_v = (track_count > 0) ? (track_ang_sum / track_count) : 0.0;
            track_ang_max_v = track_ang_max;
            if (orbit_err_n > 0) {
                orbit_err_mean = orbit_err_sum / static_cast<double>(orbit_err_n);
            } else {
                orbit_err_mean = 0.0;
                box_max = 0.0;
            }
        }
#endif

        out.final_rate[run] = failed ? std::nan("1") : final_rate;
        out.fuel_used[run] = fuel;
        out.detumble_settle[run] = (detumble_settle_t > 0.0) ? detumble_settle_t : t;
        out.slew_settle[run] = reached ? slew_settle_t : t;
        out.orbit_err[run] = orbit_err_mean;
        out.box_max[run] = box_max;
        out.track_ang_mean[run] = track_ang_mean_v;
        out.track_ang_max[run] = track_ang_max_v;
        out.point_ang_rms[run] = rs.point_ang_rms_deg;
        out.point_raw_rms_deg[run] = rs.point_raw_rms_deg;
        out.point_raw_max_deg[run] = rs.point_raw_max_deg;
        out.point_ground_rms_m[run] = rs.point_ground_rms_m;
        out.point_ground_mean_m[run] = rs.point_ground_mean_m;
        out.point_ground_max_m[run] = rs.point_ground_max_m;
        out.point_ground_p50_m[run] = rs.point_ground_p50_m;
        out.point_ground_p68_m[run] = rs.point_ground_p68_m;
        out.point_ground_p95_m[run] = rs.point_ground_p95_m;
        out.ground_pass_r95_m[run] = rs.ground_pass_r95_m;
        out.ground_pass_coverage[run] = rs.ground_pass_coverage;
        out.ground_pass_visible[run] = rs.ground_pass_visible;
        out.point_axis_cross_p50_m[run] = rs.point_axis_cross_p50_m;
        out.point_axis_cross_p95_m[run] = rs.point_axis_cross_p95_m;
        out.point_axis_inplane_p50_m[run] = rs.point_axis_inplane_p50_m;
        out.point_axis_inplane_p95_m[run] = rs.point_axis_inplane_p95_m;

        out.point_ang_mean[run] = rs.point_ang_mean_deg;
        out.point_ang_max[run] = rs.point_ang_max_deg;
        out.point_cone_rms[run] = rs.point_cone_rms_deg;
        out.point_cone_max[run] = rs.point_cone_max_deg;
        out.point_cone_frac[run] = rs.point_cone_frac;
        out.point_visible_frac[run] = rs.point_visible_frac;
        out.track_gate_open[run] = rs.track_gate_open;
        out.track_gate_count[run] = rs.track_gate_count;
        out.track_gate_ang_max[run] = rs.track_gate_ang_max;
        out.est_att_rms[run] = rs.est_att_rms_deg;
        out.est_att_max[run] = rs.est_att_max_deg;
        out.est_att_rms_track[run] = rs.est_att_rms_track_deg;
        out.est_att_rms_settle[run] = rs.est_att_rms_settle_deg;
        out.est_att_rms_detumble[run] = rs.est_att_rms_detumble_deg;
        out.est_att_rms_slew[run] = rs.est_att_rms_slew_deg;
        out.est_att_rms_obs[run] = rs.est_att_rms_obs_deg;
        out.est_att_rms_quiet[run] = rs.est_att_rms_quiet_deg;

        out.est_att_rms_coast[run] = rs.est_att_rms_coast_deg;
        out.est_t_first_fix[run] = rs.est_t_first_fix_s;
        out.est_t_max[run] = rs.est_t_max_s;
        out.st_meas_rms[run] = rs.st_meas_rms_deg;
        out.st_meas_max[run] = rs.st_meas_max_deg;
        out.st_meas_rms_band[run] = rs.st_meas_rms_band_deg;
        out.st_meas_max_band[run] = rs.st_meas_max_band_deg;
        out.ctrl_accel_rms_settle_deg_s2[run] = rs.ctrl_accel_rms_settle_deg_s2;
        out.ctrl_accel_rms_track_deg_s2[run] = rs.ctrl_accel_rms_track_deg_s2;
        out.ctrl_accel_max_settle_deg_s2[run] = rs.ctrl_accel_max_settle_deg_s2;
        out.ctrl_accel_max_track_deg_s2[run] = rs.ctrl_accel_max_track_deg_s2;
        out.ctrl_rate_max_settle_deg_s[run] = rs.ctrl_rate_max_settle_deg_s;
        out.ctrl_rate_max_track_deg_s[run] = rs.ctrl_rate_max_track_deg_s;
        out.thr_fire_frac_settle[run] = rs.thr_fire_frac_settle;
        out.thr_fire_frac_track[run] = rs.thr_fire_frac_track;
        out.thr_switch_per_s_settle[run] = rs.thr_switch_per_s_settle;
        out.thr_switch_per_s_track[run] = rs.thr_switch_per_s_track;
        out.ctrl_jerk_rms_settle_deg_s3[run] = rs.ctrl_jerk_rms_settle_deg_s3;
        out.ctrl_jerk_rms_track_deg_s3[run] = rs.ctrl_jerk_rms_track_deg_s3;
        out.settle_blind_frac[run] = rs.settle_blind_frac;
        out.st_max_outage_s[run] = rs.st_max_outage_s;
        out.st_frames_total[run] = rs.st_frames_total;
        out.st_frames_valid[run] = rs.st_frames_valid;
        out.st_bad_rate[run] = rs.st_bad_rate;
        out.st_bad_stars[run] = rs.st_bad_stars;
        out.st_bad_sun[run] = rs.st_bad_sun;
        out.st_bad_earth[run] = rs.st_bad_earth;
        out.st_unacquired[run] = rs.st_unacquired;
        out.st_dropout[run] = rs.st_dropout;
        out.st_failed[run] = rs.st_failed;



        out.est_att_max_detumble[run] = rs.est_att_max_detumble_deg;
        out.est_att_max_slew[run] = rs.est_att_max_slew_deg;
        out.est_att_max_track[run] = rs.est_att_max_track_deg;
        out.est_bias_rms[run] = rs.est_bias_rms;
        for (int k = 0; k < 3; ++k) {
            out.est_st_bias_hat[static_cast<std::size_t>(run) * 3 + k] =
                rs.est_st_bias_hat[k];
            out.est_st_bias2_hat[static_cast<std::size_t>(run) * 3 + k] =
                rs.est_st_bias2_hat[k];
            out.est_st_bias_drawn[static_cast<std::size_t>(run) * 3 + k] =
                rs.est_st_bias_drawn[k];
            out.est_st_bias2_drawn[static_cast<std::size_t>(run) * 3 + k] =
                rs.est_st_bias2_drawn[k];
        }
        out.est_st_bias_err_rms[run]  = rs.est_st_bias_err_rms;
        out.est_st_bias2_err_rms[run] = rs.est_st_bias2_err_rms;
        out.est_st_bias_diff_err_rms[run] = rs.est_st_bias_diff_err_rms;
        out.est_nis_diff_per_dof[run] = rs.est_nis_diff_per_dof;
        out.est_nis_common_per_dof[run] = rs.est_nis_common_per_dof;
        out.st_geom_frac[run] = rs.st_geom_frac;
        out.st_streak_px[run] = rs.st_streak_px;
        out.st_sig_geom[run] = rs.st_sig_geom;
        out.st_n_st[run] = rs.st_n_st;
        for (int k = 0; k < 4; ++k) {
            out.bank_rms[static_cast<std::size_t>(run) * 4 + k] = rs.bank_rms_deg[k];
            out.bank_max[static_cast<std::size_t>(run) * 4 + k] = rs.bank_max_deg[k];
            out.bank_pub[static_cast<std::size_t>(run) * 4 + k] = rs.bank_pub_frac[k];
        }
        out.est_nis_mean[run] = rs.est_nis_mean;
        out.est_nis_track_mean[run] = rs.est_nis_track_mean;
        out.est_nis_cover95[run] = rs.est_nis_cover95;
        out.est_nees_mean[run] = rs.est_nees_mean;
        out.est_nees_track_mean[run] = rs.est_nees_track_mean;
        out.est_nees_cover95[run] = rs.est_nees_cover95;
        out.est_nees_att_mean[run] = rs.est_nees_att_mean;
        out.est_nees_att_track_mean[run] = rs.est_nees_att_track_mean;
        out.est_nees_att_cover95[run] = rs.est_nees_att_cover95;
        out.jae_faults[run] = rs.jae_faults;
        out.reached_track[run] = reached ? 1 : 0;
        out.failed[run] = failed ? 1 : 0;
        if (reached) out.timing.reached_runs++;
        if (failed) out.timing.failed_runs++;

        // optional full trajectory history (selected run only)
        if (bp.record_history && run == bp.history_run && !out.has_history) {
            out.has_history = true;
            out.hist_n_thr = sim.hist_n_thr();
            auto append = [&](const std::vector<double>& v, std::vector<double>& dst) {
                dst.insert(dst.end(), v.begin(), v.end());
            };
            append(sim.hist_t(), out.hist_t);
            append(sim.hist_r(), out.hist_r);
            append(sim.hist_v(), out.hist_v);
            append(sim.hist_q(), out.hist_q);
            append(sim.hist_w(), out.hist_w);
            append(sim.hist_omega_imu(), out.hist_omega_imu);
            append(sim.hist_thr(), out.hist_thr);
            append(sim.hist_qhat(), out.hist_qhat);
            append(sim.hist_tau_cmd(), out.hist_tau_cmd);
            if (bp.record_torque_diag) {
                append(sim.hist_actuator_tau(), out.hist_actuator_tau);
                append(sim.hist_model_tau(), out.hist_model_tau);
                append(sim.hist_net_tau(), out.hist_net_tau);
                append(sim.hist_feedback_rate(), out.hist_feedback_rate);
                append(sim.hist_feedback_q(), out.hist_feedback_q);
                append(sim.hist_window_raw_q(), out.hist_window_raw_q);
                append(sim.hist_window_samples(), out.hist_window_samples);
                append(sim.hist_window_gyro_q(), out.hist_window_gyro_q);
                out.plant_inertia_diag = sim.plant_inertia_diag();
            }
            append(sim.hist_bias_hat(), out.hist_bias_hat);
            append(sim.hist_st_bias_hat(), out.hist_st_bias_hat);
            out.hist_est_valid.insert(out.hist_est_valid.end(),
                                      sim.hist_est_valid().begin(),
                                      sim.hist_est_valid().end());
            append(sim.hist_est_err_deg(), out.hist_est_err_deg);
            append(sim.hist_st_err_deg(), out.hist_st_err_deg);
            append(sim.hist_st_diff_err_deg(), out.hist_st_diff_err_deg);
            append(sim.hist_st_err1_deg(), out.hist_st_err1_deg);
            append(sim.hist_st_err2_deg(), out.hist_st_err2_deg);
            append(sim.hist_q1(), out.hist_q1);
            append(sim.hist_q2(), out.hist_q2);
            append(sim.hist_q_frame(), out.hist_q_frame);
            append(sim.hist_qhat_frame(), out.hist_qhat_frame);
            append(sim.hist_st_avg_err_deg(), out.hist_st_avg_err_deg);
            append(sim.hist_st_valid(), out.hist_st_valid);
            append(sim.hist_st_err_vec(), out.hist_st_err_vec);
            append(sim.hist_st_frame_err(), out.hist_st_frame_err);
            append(sim.hist_st_n_st(), out.hist_st_n_st);
            append(sim.hist_point_ang_deg(), out.hist_point_ang_deg);
            append(sim.hist_point_vis(), out.hist_point_vis);
            append(sim.hist_point_raw_ang_deg(), out.hist_point_raw_ang_deg);
            append(sim.hist_point_ground_m(), out.hist_point_ground_m);
            append(sim.hist_point_axis_cross_m(), out.hist_point_axis_cross_m);
            append(sim.hist_point_axis_inplane_m(), out.hist_point_axis_inplane_m);
            append(sim.hist_point_alt_ang_deg(), out.hist_point_alt_ang_deg);
            append(sim.hist_point_raw_dir(), out.hist_point_raw_dir);
            append(sim.hist_kpi_q(), out.hist_kpi_q);
            append(sim.hist_point_roll_deg(), out.hist_point_roll_deg);
            append(sim.hist_cons_t(), out.hist_cons_t);
            append(sim.hist_nis(), out.hist_nis);
            append(sim.hist_nees(), out.hist_nees);
            append(sim.hist_nees_att(), out.hist_nees_att);
            if (bp.record_filter_diag) {
                append(sim.hist_filt_t(), out.hist_filt_t);
                append(sim.hist_filt_innov(), out.hist_filt_innov);
                append(sim.hist_filt_innov2(), out.hist_filt_innov2);
                append(sim.hist_filt_r(), out.hist_filt_r);
                append(sim.hist_filt_S(), out.hist_filt_S);
                append(sim.hist_filt_S_full(), out.hist_filt_S_full);
                out.hist_filt_nz.insert(out.hist_filt_nz.end(),
                                        sim.hist_filt_nz().begin(),
                                        sim.hist_filt_nz().end());
                out.hist_filt_heads.insert(out.hist_filt_heads.end(),
                                           sim.hist_filt_heads().begin(),
                                           sim.hist_filt_heads().end());
                append(sim.hist_filt_st_bias(), out.hist_filt_st_bias);
                append(sim.hist_filt_qpred(), out.hist_filt_qpred);
            }
        }

        if (timing) {
            double run_ms = (sad_now_ns() - _run_t0) / 1e6;
            out.timing.run_ms.push_back(run_ms);
            out.timing.run_steps.push_back(run_steps);
            out.timing.run_phase_steps.push_back(run_phase_steps);
        }
        (void)embedded;
    }

    if (timing) {
        out.timing.batch_ms = (sad_now_ns() - _batch_t0) / 1e6;
        out.timing.steps = g_timing.steps;
        out.timing.phase_steps = g_timing.phase_steps;
        out.timing.ns = g_timing.ns;
        out.timing.calls = g_timing.calls;
        out.timing.phase_ns = g_timing.phase_ns;
        out.timing.phase_calls = g_timing.phase_calls;
    }
    g_timing.enabled = false;
}

void run_mission_batch(int N, unsigned seed, const BatchParams &bp, BatchResult &out) {
    run_mission_batch_impl(N, seed, bp, out, TunerHook{}, EnvironmentProvider{});
}

void run_mission_batch(int N, unsigned seed, const BatchParams &bp, BatchResult &out,
                       const TunerHook &hook) {
    run_mission_batch_impl(N, seed, bp, out, hook, EnvironmentProvider{});
}

void run_mission_batch(int N, unsigned seed, const BatchParams &bp, BatchResult &out,
                       const EnvironmentProvider &env) {
    run_mission_batch_impl(N, seed, bp, out, TunerHook{}, env);
}

void run_mission_batch(int N, unsigned seed, const BatchParams &bp, BatchResult &out,
                       const TunerHook &hook, const EnvironmentProvider &env,
                       const std::vector<double>& calibration_epochs,
                       const CalibrationHook& calibration) {
    run_mission_batch_impl(N, seed, bp, out, hook, env, calibration_epochs, calibration);
}

bool heyoka_available() {
#ifdef SAD_WITH_HEYOKA
    return true;
#else
    return false;
#endif
}

} // namespace sad
