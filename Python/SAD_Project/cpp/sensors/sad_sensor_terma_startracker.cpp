#include "sad_sensor_terma_startracker.h"
#include "sad_timing.h"
#include <cmath>

namespace sad {
static double deg2rad(double d) { return d * 3.14159265358979323846 / 180.0; }

void terma_startracker_init(TermaStarTrackerState& s, const TermaStarTrackerParams& p) {
    s.params = p;
    s.rng.seed(p.seed);
    s.valid = true;
    s.t_since_init = 0.0;
    s.t_next_acq = p.acquisition_time;
    s.failed = false;
    s.t_recover = 0.0;
}
void terma_startracker_step(const TermaStarTrackerInput& u, TermaStarTrackerState& s, TermaStarTrackerOutput& y, double dt) {
    const TermaStarTrackerParams& p = s.params;
    s.t_since_init += dt;
    y.valid = true;

    // Recovery from a previous failure: fresh acquisition cycle once recovered.
    if (s.failed) {
        if (s.t_since_init >= s.t_recover) {
            s.failed = false;
            s.t_next_acq = s.t_since_init + p.acquisition_time;
        } else {
            y.valid = false;
        }
    }

    // Failure hazard draw while operational.
    if (!s.failed && p.failure_rate > 0.0) {
        double p_fail = 1.0 - std::exp(-p.failure_rate * dt);
        std::uniform_real_distribution<double> ud(0.0, 1.0);
        if (ud(s.rng) < p_fail) {
            s.failed = true;
            double rec = p.reacquisition_time;
            if (p.reacquisition_time_sigma > 0.0) {
                std::normal_distribution<double> nd(0.0, p.reacquisition_time_sigma / 3.0);
                rec += nd(s.rng);
            }
            rec = std::max(rec, 0.0);
            s.t_recover = s.t_since_init + rec;
            y.valid = false;
        }
    }

    // Acquisition gate: no valid measurement before the next scheduled acquisition.
    if (!s.failed && s.t_since_init < s.t_next_acq) {
        y.valid = false;
    }

    // Rate limit: full invalid above reduced threshold.
    double rate = u.omega_body.norm();
    if (rate > p.rate_reduced) y.valid = false;

    // Sun exclusion cone around boresight (+X).
    if (u.sun_dir_b.norm() > 1e-9) {
        Vec3 sd = u.sun_dir_b.normalized();
        double cos_excl = std::cos(deg2rad(p.sun_exclusion_deg));
        if (sd[0] > cos_excl) y.valid = false; // Sun within exclusion cone
    }

    // Random dropout.
    std::uniform_real_distribution<double> ud2(0.0, 1.0);
    if (ud2(s.rng) < p.dropout_prob) y.valid = false;

    if (!y.valid) {
        y.q_meas = u.q_true;
        y.sigma = p.sigma_high;
        return;
    }

    // Schedule next acquisition (white-Gaussian jitter on interval, input given as 3-sigma).
    if (p.acquisition_rate > 0.0) {
        double interval = 1.0 / p.acquisition_rate;
        if (p.acquisition_rate_sigma > 0.0) {
            std::normal_distribution<double> nd(0.0, p.acquisition_rate_sigma / 3.0);
            interval += nd(s.rng);
        }
        interval = std::max(interval, 0.0);
        s.t_next_acq = s.t_since_init + interval;
    }

    // Select noise sigma by slew-rate band.
    double sigma = p.sigma_high;
    if (rate <= p.rate_full) sigma = p.sigma_low;
    else if (rate <= p.rate_mid) sigma = p.sigma_mid;
    sigma = std::max(sigma, p.sigma_static);

    // Add small rotation noise.
    std::normal_distribution<double> nd(0.0, sigma);
    Vec3 err(nd(s.rng), nd(s.rng), nd(s.rng));
    double a = err.norm();
    Vec4 qerr;
    if (a < 1e-12) qerr = Vec4(0,0,0,1);
    else {
        double s_ = std::sin(a/2.0)/a;
        qerr = Vec4(err[0]*s_, err[1]*s_, err[2]*s_, std::cos(a/2.0));
    }
    y.q_meas = quat_normalize(quat_mul(qerr, u.q_true));
    y.sigma = sigma;
}
void terma_startracker_reset(TermaStarTrackerState& s) {
    s.rng.seed(s.params.seed);
    s.valid = true;
    s.t_since_init = 0.0;
    s.t_next_acq = s.params.acquisition_time;
    s.failed = false;
    s.t_recover = 0.0;
}
} // namespace sad