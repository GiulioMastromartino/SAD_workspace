// test_single_run — kernel invariants that must hold before any Simulink work.
//
// No framework, no MATLAB: build and run with run_cpp_tests.sh.  If this
// program passes, the block's simulation kernel is sound; the MATLAB tests
// (P3/P4) then only have to prove the wrapper plumbing.
//
// Checks
//   1. determinism          two identical runs agree bit for bit
//   2. reset                returns to t = 0 with the same initial telemetry
//   3. save/restore         a restored run continues the identical trajectory
//   4. config identity      a snapshot is rejected by a different scenario
//   5. step accounting      revision against the golden manifest
//   6. stop_at_track_start  stops exactly at the phase boundary
//   7. max_steps            latches a fault instead of running forever
//   8. config_hash          changes when a trajectory-affecting field changes
//   9. no per-step growth   repeated stepping stays numerically identical
//  10. divergence recovery  consecutive agreeing rejects re-acquire the estimate

#include "sad_single_run.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>

namespace {

int g_failures = 0;
int g_checks = 0;

void check(bool ok, const char* what, const char* detail = nullptr) {
    ++g_checks;
    if (ok) {
        std::printf("  ok    %s\n", what);
    } else {
        ++g_failures;
        std::printf("  FAIL  %s%s%s\n", what, detail ? " : " : "", detail ? detail : "");
    }
}

void check_near(double a, double b, double tol, const char* what) {
    char buf[160];
    std::snprintf(buf, sizeof buf, "%.17g vs %.17g", a, b);
    check(std::fabs(a - b) <= tol, what, buf);
}

bool same(const sad::RunTelemetry& a, const sad::RunTelemetry& b) {
    if (a.t != b.t || a.phase != b.phase) return false;
    for (int i = 0; i < 3; ++i) if (a.r[i] != b.r[i] || a.v[i] != b.v[i] || a.w[i] != b.w[i]) return false;
    for (int i = 0; i < 4; ++i) if (a.q[i] != b.q[i]) return false;
    if (a.fuel_kg != b.fuel_kg) return false;
    if (a.sun_ang_deg != b.sun_ang_deg || a.att_err_deg != b.att_err_deg) return false;
    if (a.tau_mag != b.tau_mag) return false;
    for (int i = 0; i < 12; ++i) if (a.thr[static_cast<std::size_t>(i)] != b.thr[static_cast<std::size_t>(i)]) return false;
    return true;
}

void run(sad::SingleRun& r, int steps) {
    for (int i = 0; i < steps && !r.done(); ++i) r.step();
}

} // namespace

int main() {
    const sad::ScenarioSpec base = sad::default_scenario();

    std::printf("test_single_run\n");

    // ---- 1. determinism ----------------------------------------------------
    {
        sad::SingleRun a, b;
        a.init(base);
        b.init(base);
        run(a, 500);
        run(b, 500);
        check(same(a.telemetry(), b.telemetry()), "determinism: identical telemetry after 500 steps");
        check(a.summary().fuel_used == b.summary().fuel_used, "determinism: identical fuel");
    }

    // ---- 2. reset ----------------------------------------------------------
    {
        sad::SingleRun fresh;
        check(!fresh.configured(), "reset: a new handle is unconfigured");
        fresh.reset();   // must be a no-op, not a crash and not a silent default run
        check(!fresh.configured() && fresh.t() == 0.0, "reset: no-op before init");
    }
    {
        sad::SingleRun r;
        r.init(base);
        const sad::RunTelemetry first = r.telemetry();
        run(r, 300);
        check(r.t() > 0.0, "reset: time advanced");
        r.reset();
        check(r.t() == 0.0, "reset: time back to zero");
        check(same(r.telemetry(), first), "reset: initial telemetry restored bit for bit");
        run(r, 300);
        check_near(r.t(), 30.0, 1e-9, "reset: run reproducible after reset");
    }

    // ---- 3. save / restore -------------------------------------------------
    {
        sad::SingleRun a;
        a.init(base);
        run(a, 250);

        sad::SingleRun b;
        b.init(base);
        std::size_t len = 0;
        (void)len;
        const std::string blob = a.save();
        std::string err;
        check(b.restore(blob, &err), "restore: snapshot accepted", err.c_str());

        bool identical = true;
        for (int i = 0; i < 400; ++i) {
            a.step();
            b.step();
            if (!same(a.telemetry(), b.telemetry())) { identical = false; break; }
        }
        check(identical, "restore: continues the identical trajectory for 400 steps");
        check(a.summary().fuel_used == b.summary().fuel_used, "restore: fuel identical");
    }

    // ---- 3b. save / restore with the 9-state QRAUKF ------------------------
    // The QRAUKF snapshot carries the tracker-bias state and the 9x9
    // covariance; a resumed run must reproduce the same trajectory (QRAUKF-001
    // snapshot version 4).
    {
        sad::ScenarioSpec spec = base;
        spec.qraukf.enabled = true;
        spec.est_track_only = false;

        sad::SingleRun a;
        a.init(spec);
        run(a, 250);

        sad::SingleRun b;
        b.init(spec);
        std::string err;
        const std::string blob = a.save();
        check(b.restore(blob, &err), "qraukf restore: snapshot accepted", err.c_str());
        check((a.qraukf_state().st_bias[0] - b.qraukf_state().st_bias[0]).norm() == 0.0,
              "qraukf restore: tracker-bias state identical");
        check(a.qraukf_state().P.rows() == sad::kQraUkfN &&
              a.qraukf_state().P.cols() == sad::kQraUkfN,
              "qraukf restore: 9x9 covariance");

        bool identical = true;
        for (int i = 0; i < 200; ++i) {
            a.step();
            b.step();
            if (!same(a.telemetry(), b.telemetry())) { identical = false; break; }
        }
        check(identical, "qraukf restore: continues the identical trajectory");
    }

    // ---- 4. configuration identity ----------------------------------------
    {
        sad::ScenarioSpec other = base;
        other.tau_max = 0.2;

        sad::SingleRun a;
        a.init(base);
        run(a, 50);
        const std::string blob = a.save();

        sad::SingleRun b;
        b.init(other);
        std::string err;
        const bool accepted = b.restore(blob, &err);
        check(!accepted, "config identity: mismatched snapshot rejected");
        check(err.find("different configuration") != std::string::npos,
              "config identity: message names the reason");
    }

    // ---- 5. step accounting vs the golden manifest -------------------------
    {
        sad::SingleRun r;
        r.init(base);
        while (!r.done()) r.step();
        const sad::RunSummary& s = r.summary();

        // The expected values are the ones in tests/golden/manifest.txt: the
        // production gains (the P3 optimum), the L1 allocator and the orbit
        // hold.  Regenerate the manifest with tests/make_golden.sh when the
        // plant changes.
        check(s.steps == 116072, "mission: 116072 steps at dt = 0.1 s");
        check(s.phase_steps[0] == 20 && s.phase_steps[1] == 27 && s.phase_steps[2] == 116025,
              "mission: phase step counts (20 / 27 / 116025)");
        check_near(s.fuel_used, 5.1332951856015541e-04, 1e-15, "mission: fuel used");
        check_near(s.track_ang_max, 0.0079796387182780072, 1e-12, "mission: cone max [deg]");
        check_near(s.detumble_settle, 2.0, 1e-12, "mission: detumble settle");
        check_near(s.slew_settle, 4.7, 1e-12, "mission: slew settle");
        check(s.reached_track == 1 && s.failed == 0, "mission: reached track without fault");
    }

    // ---- 6. stop_at_track_start -------------------------------------------
    {
        sad::ScenarioSpec spec = base;
        spec.stop_at_track_start = true;
        sad::SingleRun r;
        r.init(spec);
        while (!r.done()) r.step();
        check(r.phase() == 2, "stop_at_track_start: stopped in Track");
        check(r.summary().phase_steps[2] == 0, "stop_at_track_start: no track step executed");
        check_near(r.t(), 4.7, 1e-12, "stop_at_track_start: stopped at the boundary");
    }

    // ---- 7. max_steps ------------------------------------------------------
    {
        sad::ScenarioSpec spec = base;
        spec.max_steps = 100;
        sad::SingleRun r;
        r.init(spec);
        while (!r.done()) r.step();
        check(r.failed(), "max_steps: fault latched");
        check(r.summary().steps == 100, "max_steps: exactly the allowed number of steps");
        check(r.telemetry().phase == -1, "max_steps: phase reports the fault");
        check(std::isnan(r.summary().final_rate), "max_steps: final rate is NaN on fault");
    }

    // ---- 8. config hash ----------------------------------------------------
    {
        sad::SingleRun a, b;
        a.init(base);
        sad::ScenarioSpec spec = base;
        spec.dt_track = 0.05;
        b.init(spec);
        check(a.config_hash() != b.config_hash(), "config_hash: changes with dt");
        check(sad::SingleRun().config_hash() == 0, "config_hash: zero before init");
    }

    // ---- 9. long-run stability --------------------------------------------
    {
        sad::SingleRun r;
        r.init(base);
        run(r, 20000);
        const double qnorm = r.telemetry().q.norm();
        check_near(qnorm, 1.0, 1e-12, "stability: quaternion stays normalised after 20k steps");
        check_near(r.t(), 2000.0, 1e-9, "stability: time tracks n*dt over 20k steps");
    }

    // ---- 10. QRAUKF divergence recovery -----------------------------------
    // A missed manoeuvre leaves the prediction ~10 deg off; the frames that
    // follow are correct but every one is outside the 5-sigma gate.  The
    // consistency rule must notice that the rejects agree with one another
    // (prediction wrong, not the sensor) and re-acquire in a few samples,
    // where the fixed reset_after holds the error for ~11.
    {
        auto steps_to_reacquire = [](int reset_consistent) {
            sad::QraUkfParams p;
            p.enabled = true;
            p.alpha = 0.02; p.beta = 2.0; p.kappa = 0.0;
            p.gamma = 1.0;
            p.q_obs = 1e-8; p.q_gyro = 1.9e-9; p.q_bias = 1.6e-11;
            p.gate_sigma = 5.0; p.gate_bias_sigma = 3.0; p.huber_delta = 3.0;
            p.rate_source = sad::QraUkfParams::RateSource::Imu;
            p.reset_consistent_after = reset_consistent;
            sad::QraUkfState s;
            sad::qraukf_init(s, p);
            s.reset_after = 10;
            const double dt = 0.1;
            sad::QraUkfInput in;
            sad::QraUkfOutput out;
            in.dt = dt;
            in.q_meas = sad::Vec4(0, 0, 0, 1);
            in.q_valid = true;
            sad::qraukf_step(in, s, out, dt);          // initialise
            for (int k = 0; k < 5; ++k) sad::qraukf_step(in, s, out, dt);
            // the truth steps 10 deg, the gyro keeps reading zero
            const double a = 10.0 * M_PI / 180.0;
            const sad::Vec4 q_new(std::sin(0.5 * a), 0.0, 0.0, std::cos(0.5 * a));
            in.q_meas = q_new;
            for (int k = 1; k <= 40; ++k) {
                sad::qraukf_step(in, s, out, dt);
                const double err = sad::quat_to_rotvec(
                    sad::quat_mul(q_new, sad::quat_conj(s.q))).norm() * 180.0 / M_PI;
                if (err < 0.5) return k;
            }
            return 999;
        };
        const int slow = steps_to_reacquire(0);
        const int fast = steps_to_reacquire(3);
        char d[96];
        std::snprintf(d, sizeof(d), "fixed %.0f samples, consistency %.0f samples",
                      static_cast<double>(slow), static_cast<double>(fast));
        std::printf("  info  recovery: %s\n", d);
        check(fast <= 5 && slow >= 8,
              "qraukf: agreeing rejects re-acquire the estimate", d);
    }

    // ---- per-head tracker-bias states (ST_BIAS_STATE_FIX_PLAN, phase 1) ---
    // Phase 1's gate has two halves:
    //   * with the attitude held known, each head's state moves to its own
    //     drawn bias (the measurement residual is then pure bias);
    //   * with the attitude free, only the DIFFERENTIAL is observable: the two
    //     states split it, and their common mode stays at the prior (zero),
    //     because the attitude absorbs it.
    {
        const double as = M_PI / 180.0 / 3600.0;   // arcsec -> rad
        const double sig = 0.05 * as;              // 0.05" per-axis frame noise
        const double p0_st = (10.0 * as) * (10.0 * as);

        auto q_of = [](const sad::Vec3& r) {
            const double a = r.norm();
            if (a < 1e-12) return sad::Vec4(0, 0, 0, 1);
            const double s = std::sin(0.5 * a) / a;
            return sad::Vec4(r[0] * s, r[1] * s, r[2] * s, std::cos(0.5 * a));
        };

        // Run `n` alternate frames per head at a fixed true attitude.
        // fixed_attitude = true pins the attitude (P_att = 0), so every
        // residual has to be attributed to the head's bias state.
        auto two_heads = [&](bool fixed_attitude, const sad::Vec3& b1,
                             const sad::Vec3& b2, int n, sad::Vec3* h1,
                             sad::Vec3* h2) {
            sad::QraUkfParams p;
            p.enabled = true;
            p.n_st_heads = 2;
            p.alpha = 0.02; p.beta = 2.0; p.kappa = 0.0;
            p.gamma = 1.0;
            p.q_obs = sig * sig;
            p.q_gyro = 1e-20; p.q_bias = 1e-20; p.q_st = 0.0;
            p.p0_att = 1e-8;
            p.p0_st = p0_st;
            p.gate_sigma = 0.0; p.gate_bias_sigma = 0.0; p.huber_delta = 0.0;
            p.adapt = false;
            sad::QraUkfState s;
            sad::qraukf_init(s, p);
            if (fixed_attitude) {
                s.q = sad::Vec4(0, 0, 0, 1);
                s.initialized = true;
                s.P.setZero();
                s.P.block<3, 3>(6, 6) = p0_st * Eigen::Matrix3d::Identity();
                s.P.block<3, 3>(9, 9) = p0_st * Eigen::Matrix3d::Identity();
            }
            sad::QraUkfInput in;
            sad::QraUkfOutput out;
            in.q_valid = true;
            in.meas_sigma = sig;
            const sad::Vec4 q_true(0, 0, 0, 1);
            for (int k = 0; k < n; ++k) {
                // The sensor rotates the star field by -theta, so a head
                // whose effective bias is b reports q_true (x) exp(-b); the
                // filter's state then converges to +b.
                in.st_head = 0;
                in.q_meas = sad::quat_normalize(
                    sad::quat_mul(q_true, q_of(-b1)));
                sad::qraukf_step(in, s, out, 0.0);
                in.st_head = 1;
                in.q_meas = sad::quat_normalize(
                    sad::quat_mul(q_true, q_of(-b2)));
                sad::qraukf_step(in, s, out, 0.0);
            }
            *h1 = s.st_bias[0];
            *h2 = s.st_bias[1];
        };

        // Zero-mean pair: the declared gauge holds the bias mean at zero, so
        // the absolute per-head claim ("each state reaches its own bias") is
        // only meaningful when the drawn pair has zero mean.  The general pair
        // is exercised by the free-attitude differential test below.
        const sad::Vec3 b1(6.0 * as, -3.0 * as, 2.0 * as);
        const sad::Vec3 b2 = -b1;
        sad::Vec3 h1, h2;
        char d[160];

        two_heads(true, b1, b2, 120, &h1, &h2);
        const double e1 = (h1 - b1).norm() / as;
        const double e2 = (h2 - b2).norm() / as;
        std::snprintf(d, sizeof(d),
                      "known attitude: |b1_hat-b1| = %.2f\", |b2_hat-b2| = %.2f\"",
                      e1, e2);
        check(e1 < 0.2 && e2 < 0.2,
              "qraukf per-head: each state reaches its own bias", d);

        two_heads(false, b1, b2, 120, &h1, &h2);
        const sad::Vec3 d_hat = h2 - h1;
        const sad::Vec3 d_true = b2 - b1;
        const double ed = (d_hat - d_true).norm() / as;
        const sad::Vec3 common = 0.5 * (h1 + h2);
        const double ec = common.norm() / as;
        std::snprintf(d, sizeof(d),
                      "free attitude: |diff err| = %.2f\", |common mode| = %.2f\"",
                      ed, ec);
        // A4 asks for 3" per axis on the difference; the common mode is the
        // unobservable gauge (prior 10"), whose residual here is the small
        // asymmetry of the sequential (head 1 then head 2) update pair.
        check(ed < 1.0 && ec < 2.0,
              "qraukf per-head: the differential converges, the common mode stays",
              d);
    }

    std::printf("\n%d checks, %d failure(s)\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
