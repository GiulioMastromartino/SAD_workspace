#include "sad_mission_batch.h"
#include "sad_single_run.h"
#include "sad_dispersion.h"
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

static inline int phase_index(MissionPhase p) {
    switch (p) {
        case MissionPhase::Detumble: return 0;
        case MissionPhase::Slew:     return 1;
        default:                     return 2; // Track
    }
}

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

void run_mission_batch(int N, unsigned seed, const BatchParams &bp, BatchResult &out,
                       const TunerHook &hook) {
    out.final_rate.assign(N, 0.0);
    out.fuel_used.assign(N, 0.0);
    out.detumble_settle.assign(N, 0.0);
    out.slew_settle.assign(N, 0.0);
    out.orbit_err.assign(N, 0.0);
    out.box_max.assign(N, 0.0);
    out.track_ang_mean.assign(N, 0.0);
    out.track_ang_max.assign(N, 0.0);
    out.est_att_rms.assign(N, 0.0);
    out.est_att_max.assign(N, 0.0);
    out.est_att_rms_track.assign(N, 0.0);
    out.est_att_rms_settle.assign(N, 0.0);
    out.est_att_rms_detumble.assign(N, 0.0);
    out.est_att_rms_slew.assign(N, 0.0);
    out.est_att_max_detumble.assign(N, 0.0);
    out.est_att_max_slew.assign(N, 0.0);
    out.est_att_max_track.assign(N, 0.0);
    out.est_bias_rms.assign(N, 0.0);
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

    // fresh timing payload
    out.timing = BatchTiming();
    out.timing.enabled = bp.timing;
    out.timing.run_ms.clear();
    out.timing.run_setup_ms.clear();
    out.timing.run_dispersion_ms.clear();
    out.timing.run_steps.clear();
    out.timing.run_phase_steps.clear();

    const bool timing = bp.timing;
    g_timing.reset();
    g_timing.enabled = timing;
    double _batch_t0 = timing ? sad_now_ns() : 0.0;

    const bool cached_alloc = bp.cached_alloc;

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

    double T_ORBIT = 2.0 * M_PI * std::sqrt(bp.R_ORBIT*bp.R_ORBIT*bp.R_ORBIT / bp.MU);
    double TRACK_DUR = 2.0 * T_ORBIT;

    // nominal inertia for 6U
    double mass0 = bp.mass;
    double IX = mass0/12.0*(0.2*0.2+0.3*0.3);
    double IY = mass0/12.0*(0.1*0.1+0.3*0.3);
    double IZ = mass0/12.0*(0.1*0.1+0.2*0.2);
    Mat3 inertia0 = Mat3::Zero();
    inertia0(0,0)=IX; inertia0(1,1)=IY; inertia0(2,2)=IZ;
    Mat3 invI0 = inertia0.inverse();

#ifdef SAD_WITH_HEYOKA
    HeyokaTrack* hey_track = nullptr;
    if (bp.track_embedded) hey_track = &heyoka_track_shared(bp.heyoka_tol, bp.heyoka_compact);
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

    for (int run = 0; run < N; ++run) {
        double _run_t0 = timing ? sad_now_ns() : 0.0;

        // ---------------- dispersion ----------------
        double _disp_t0 = timing ? sad_now_ns() : 0.0;
        double mass = mass0;
        Mat3 inertia = inertia0;
        Mat3 invI = invI0;
        Vec3 tip = Vec3::Zero();
        Vec4 q0(0,0,0,1);
        Vec3 w0(0.017, 0.0087, -0.0087); // OMEGA0
        Vec3 r0(bp.R_ORBIT, 0, 0);
        Vec3 v0(0, std::sqrt(bp.MU/bp.R_ORBIT), 0);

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
            const double nom_r[3] = {bp.R_ORBIT, 0.0, 0.0};
            const double nom_v[3] = {0.0, std::sqrt(bp.MU/bp.R_ORBIT), 0.0};
            const double nom_w[3] = {0.017, 0.0087, -0.0087};
            const double nom_q[4] = {0.0, 0.0, 0.0, 1.0};
            sad::DispersionDraw d;
            sad::dispersion_draw(dp, run, nom_r, nom_v, nom_q, nom_w, 12, d);
            mass = mass0 * d.mass;
            for (int i=0;i<3;++i) inertia(i,i) *= d.inertia[i];
            invI = inertia.inverse();
            w0 = Vec3(nom_w[0], nom_w[1], nom_w[2]) + Vec3(d.tip[0], d.tip[1], d.tip[2]);
            q0 = Vec4(d.q0[0], d.q0[1], d.q0[2], d.q0[3]);
            r0 = Vec3(d.r0[0], d.r0[1], d.r0[2]);
            v0 = Vec3(d.v0[0], d.v0[1], d.v0[2]);
            for (int i = 0; i < 12; ++i) tmax_mult[i] = d.tmax[i];
            st_sigma_mult = d.st_sigma_mult;
        }
        if (timing) {
            g_timing.add(TDispersion, sad_now_ns() - _disp_t0);
            out.timing.run_dispersion_ms.push_back((sad_now_ns() - _disp_t0) / 1e6);
        }

        // ---------------- per-run setup ----------------
        double _setup_t0 = timing ? sad_now_ns() : 0.0;
        // Geometry and nominal thrust come from the library preset, so the
        // batch and the Simulink block cannot drift apart.
        ThrusterParams tp = default_thruster_params();
        if (bp.disperse) {
            for (int i = 0; i < tp.n && i < 12; ++i) tp.tmax[i] *= tmax_mult[i];
        }

        // star tracker
        StarTrackerParams stp;
        if (bp.star_tracker_model == 1) {
            stp.sigma = 3.5e-6; stp.rate_cap = 0.0523599; stp.dropout_prob = 0.0; stp.seed = seed + run;
            if (bp.disperse) stp.sigma = 3.5e-6 * st_sigma_mult;
        } else {
            stp.sigma = 1e-4; stp.rate_cap = 0.1; stp.dropout_prob = 0.05; stp.seed = seed + run;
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
        spec.pd.inertia = Vec3(IX, IY, IZ);
        spec.pd.implicit_dt = bp.implicit_pd;
        spec.pd.implicit_track_only = bp.implicit_track_only;
        spec.tau_max = bp.tau_max;

        spec.thrusters    = tp;
        spec.thruster_mode = bp.thruster_mode;
        // ---- estimator chain ----
        spec.att_ukf.enabled    = bp.att_ukf && !bp.est_qraukf;
        spec.qraukf.enabled     = bp.att_ukf && bp.est_qraukf;
        spec.est_track_only     = bp.est_track_only;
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
        spec.qraukf.p0_att     = bp.qraukf_p0_att;
        spec.qraukf.p0_bias    = bp.qraukf_p0_bias;
        spec.qraukf.gate_sigma = bp.qraukf_gate_sigma;
        spec.qraukf.gate_bias_sigma = bp.qraukf_gate_bias_sigma;
        spec.qraukf.huber_delta = bp.qraukf_huber_delta;
        spec.qraukf.rho        = bp.qraukf_rho;
        spec.qraukf.adapt      = bp.qraukf_adapt;
        spec.qraukf.jae_fault_detect = bp.qraukf_jae_fault_detect;
        spec.qraukf.jae_chi2_threshold = bp.qraukf_jae_chi2_threshold;
        spec.qraukf.p0_rate    = bp.qraukf_p0_rate;
        spec.qraukf.q_rate     = bp.qraukf_q_rate;
        spec.qraukf.q_att      = bp.qraukf_q_att;
        spec.qraukf.r_rate     = bp.qraukf_r_rate;
        // The torque-model reference.  The actuator variant has no rate
        // measurement, so it needs the physical inertia; the hybrid measures
        // the rate error against the model, and the unit reference (the AttUkf
        // baseline) is the one its CMA-ES optimum was found on.  See
        // docs/QRAUKF_RESULTS.md, section 4.
        spec.qraukf.inertia = (bp.est_variant == 2)
            ? Vec3(IX, IY, IZ) : Vec3(1.0, 1.0, 1.0);
        switch (bp.est_variant) {
            case 2:
                spec.qraukf.rate_source = sad::QraUkfParams::RateSource::Actuator;
                break;
            case 3:
                spec.qraukf.rate_source = sad::QraUkfParams::RateSource::ImuAndActuator;
                break;
            default:
                spec.qraukf.rate_source = sad::QraUkfParams::RateSource::Imu;
                break;
        }
        spec.imu.seed           = seed + run;
        spec.imu_model          = bp.imu_model;
        spec.cached_alloc  = cached_alloc;


        // orbit radius hold (REQ-001 option b)
        spec.orbit_hold.enabled    = bp.orbit_hold;
        spec.orbit_hold.r_ref      = bp.R_ORBIT;
        spec.orbit_hold.deadband   = bp.orbit_hold_deadband_m;
        spec.orbit_hold.a_deadband = bp.orbit_hold_a_deadband_m;
        spec.orbit_hold.k_a        = bp.orbit_hold_k_a;
        spec.orbit_hold.k_x        = bp.orbit_hold_k_x;
        spec.orbit_hold.k_xd       = bp.orbit_hold_k_xd;
        spec.orbit_hold.max_accel  = bp.orbit_hold_max_accel;

        spec.star = stp;
        spec.star_tracker_model = bp.star_tracker_model;
        spec.seed = seed + run;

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
        spec.settle_ctrl_decim = bp.settle_ctrl_decim;
        spec.dt_track        = bp.track_dt;
        spec.t_settle_budget = bp.TS;
        spec.t_track         = 0.0;    // 0 => two orbital periods
        spec.t_timeout_extra = 60.0;
        spec.stop_at_track_start = bp.track_embedded;
        spec.record_history = bp.record_history;

        SingleRun sim;
#ifdef SAD_WITH_HEYOKA
        if (hey) sim.set_integrator(&hey_adapter);
#endif
        sim.init(spec);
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
        while (!sim.done()) {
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
            std::vector<double> orbit_errs;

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
                    orbit_errs.push_back(std::fabs(rnorm - bp.R_ORBIT) / 1000.0);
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
            if (!orbit_errs.empty()) {
                double sum = 0.0; for (double v : orbit_errs) sum += v;
                orbit_err_mean = sum / orbit_errs.size();
                for (double v : orbit_errs) if (v > box_max) box_max = v;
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
        out.est_att_rms[run] = rs.est_att_rms_deg;
        out.est_att_max[run] = rs.est_att_max_deg;
        out.est_att_rms_track[run] = rs.est_att_rms_track_deg;
        out.est_att_rms_settle[run] = rs.est_att_rms_settle_deg;
        out.est_att_rms_detumble[run] = rs.est_att_rms_detumble_deg;
        out.est_att_rms_slew[run] = rs.est_att_rms_slew_deg;
        out.est_att_max_detumble[run] = rs.est_att_max_detumble_deg;
        out.est_att_max_slew[run] = rs.est_att_max_slew_deg;
        out.est_att_max_track[run] = rs.est_att_max_track_deg;
        out.est_bias_rms[run] = rs.est_bias_rms;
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
            append(sim.hist_thr(), out.hist_thr);
            append(sim.hist_qhat(), out.hist_qhat);
            out.hist_est_valid.insert(out.hist_est_valid.end(),
                                      sim.hist_est_valid().begin(),
                                      sim.hist_est_valid().end());
            append(sim.hist_est_err_deg(), out.hist_est_err_deg);
            append(sim.hist_cons_t(), out.hist_cons_t);
            append(sim.hist_nis(), out.hist_nis);
            append(sim.hist_nees(), out.hist_nees);
            append(sim.hist_nees_att(), out.hist_nees_att);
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
    run_mission_batch(N, seed, bp, out, TunerHook{});
}

bool heyoka_available() {
#ifdef SAD_WITH_HEYOKA
    return true;
#else
    return false;
#endif
}

} // namespace sad
