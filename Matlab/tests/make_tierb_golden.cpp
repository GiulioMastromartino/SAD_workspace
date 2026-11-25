// make_tierb_golden.cpp — reference traces for the Tier B component blocks.
//
// Each block is a thin Simulink wrapper around one library module.  This
// program is the independent side of that claim: it calls the *modules*
// directly (never the C ABI), applies only the post-processing the block
// documents (quaternion normalisation, torque saturation, throttle clamping),
// and writes one CSV per kind:
//
//   time, <inputs...>, <outputs...>
//
// Row k holds the inputs at t = k*dt and the output of the step that consumes
// them: y(k) = f(u(k), state(k)).  That is exactly what a direct-feedthrough
// Simulink block shows (contract/BLOCKS.md §6).
//
// Build and run: ./run_tierb_golden.sh   (writes tests/golden/tierb_*.csv)
//
// The preset comes from sad::default_scenario(), the same source the mask
// defaults are generated from, so the reference cannot drift from the block's
// shipped values.

#include "sad_single_run.h"

#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

namespace {

constexpr double kDt = 0.1;
constexpr int    kSteps = 20;

struct Csv {
    std::FILE* f = nullptr;
    explicit Csv(const std::string& path, const char* header) {
        f = std::fopen(path.c_str(), "w");
        if (f == nullptr) std::perror(path.c_str());
        else std::fprintf(f, "%s\n", header);
    }
    ~Csv() { if (f != nullptr) std::fclose(f); }
    void row(double t, const double* u, int nu, const double* y, int ny) {
        if (f == nullptr) return;
        std::fprintf(f, "%.17g", t);
        for (int i = 0; i < nu; ++i) std::fprintf(f, ",%.17g", u[i]);
        for (int i = 0; i < ny; ++i) std::fprintf(f, ",%.17g", y[i]);
        std::fprintf(f, "\n");
    }
};

sad::Vec4 norm4(const sad::Vec4& q) { return sad::quat_normalize(q); }

// ---------------------------------------------------------------------------
void write_sun(const std::string& dir) {
    const sad::ScenarioSpec spec = sad::default_scenario();
    sad::SunState s;
    sad::sun_init(s, spec.sun);
    sad::SunInput in;
    sad::SunOutput out;

    Csv csv(dir + "/tierb_sun.csv",
            "t,u_t,rr_x,rr_y,rr_z,sun_n_x,sun_n_y,sun_n_z,"
            "q_sun_x,q_sun_y,q_sun_z,q_sun_w");
    double u[4];
    double y[7];
    for (int k = 0; k <= kSteps; ++k) {
        const double t = k * kDt;
        // A reference that is neither constant nor parallel to the sun: the
        // input must really drive q_sun.
        u[0] = t;
        u[1] = std::cos(0.5 * t);
        u[2] = std::sin(0.5 * t);
        u[3] = 0.25;

        s.params.roll_ref = sad::Vec3(u[1], u[2], u[3]);
        in.t = t;
        sad::sun_step(in, s, out, kDt);

        for (int i = 0; i < 3; ++i) y[i] = out.sun_n[i];
        for (int i = 0; i < 4; ++i) y[3 + i] = out.q_sun_pointing[i];
        csv.row(t, u, 4, y, 7);
    }
}

// ---------------------------------------------------------------------------
void write_startracker(const std::string& dir) {
    const sad::ScenarioSpec spec = sad::default_scenario();
    sad::StarTrackerParams p = spec.star;
    p.seed = spec.seed;
    sad::StarTrackerState s;
    sad::startracker_init(s, p);
    sad::StarTrackerInput in;
    sad::StarTrackerOutput out;

    Csv csv(dir + "/tierb_startracker.csv",
            "t,q_x,q_y,q_z,q_w,w_x,w_y,w_z,r_x,r_y,r_z,sun_x,sun_y,sun_z,"
            "qm_x,qm_y,qm_z,qm_w,valid");
    double u[13];   // q, w, r_i, sun_n (the last two feed star_tracker_model = 2)
    double y[5];
    for (int k = 0; k <= kSteps; ++k) {
        const double t = k * kDt;
        // A slow tumble: 3 deg/s about a tilted axis, so the tracker stays
        // valid and the noise sequence is the only non-trivial content.
        const double th = 0.05 * t;
        const sad::Vec4 q = norm4(sad::Vec4(0.2 * std::sin(th), 0.1 * std::sin(2.0 * th),
                                            std::sin(th), std::cos(th)));
        const sad::Vec3 w(0.05, 0.02, 0.01);

        // the catalogue model would need a real orbit/Sun; this golden only
        // replays the legacy models, so r and the Sun are zero (they are
        // ignored by models 0 and 1)
        const sad::Vec3 r_i = sad::Vec3::Zero();
        const sad::Vec3 sun_n = sad::Vec3::Zero();

        in.q_true = q;
        in.omega_body = w;
        in.sun_dir_b.setZero();
        sad::startracker_step(in, s, out, kDt);

        for (int i = 0; i < 4; ++i) u[i] = q[i];
        for (int i = 0; i < 3; ++i) u[4 + i] = w[i];
        for (int i = 0; i < 3; ++i) u[7 + i] = r_i[i];
        for (int i = 0; i < 3; ++i) u[10 + i] = sun_n[i];
        for (int i = 0; i < 4; ++i) y[i] = out.q_meas[i];
        y[4] = out.valid ? 1.0 : 0.0;
        csv.row(t, u, 13, y, 5);
    }
}

// ---------------------------------------------------------------------------
void write_sequencer(const std::string& dir) {
    const sad::ScenarioSpec spec = sad::default_scenario();
    sad::MissionParams p = spec.mission;
    p.detumble_time_min = 0.0;      // leave detumble as soon as the rate is low
    sad::MissionState s;
    sad::mission_init(s, p);
    s.q_slew = spec.q_slew;
    sad::MissionInput in;
    sad::MissionOutput out;

    Csv csv(dir + "/tierb_sequencer.csv",
            "t,q_x,q_y,q_z,q_w,w_x,w_y,w_z,qs_x,qs_y,qs_z,qs_w,t_in,"
            "qd_x,qd_y,qd_z,qd_w,mode,phase");
    double u[12];
    double y[6];
    for (int k = 0; k <= kSteps; ++k) {
        const double t = k * kDt;
        // Spin down over the first second, then coast at zero: the sequencer
        // must go Detumble -> Slew.  q_sun is the sun-pointing attitude.
        const double rate = (t < 1.0) ? (1.0 - t) * 0.2 : 0.0;
        const sad::Vec4 q = norm4(sad::Vec4(0.0, 0.0, std::sin(0.5 * t), std::cos(0.5 * t)));
        const sad::Vec3 w(rate, 0.0, 0.0);
        const sad::Vec4 q_sun(0.0, 0.0, 0.0, 1.0);

        in.q = q;
        in.omega = w;
        in.q_sun = q_sun;
        in.t = t;
        sad::mission_step(in, s, out, kDt);

        for (int i = 0; i < 4; ++i) u[i] = q[i];
        for (int i = 0; i < 3; ++i) u[4 + i] = w[i];
        for (int i = 0; i < 4; ++i) u[7 + i] = q_sun[i];
        u[11] = t;
        for (int i = 0; i < 4; ++i) y[i] = out.q_desired[i];
        y[4] = static_cast<double>(static_cast<int>(out.ctrl_mode));
        y[5] = static_cast<double>(static_cast<int>(out.phase));
        csv.row(t, u, 12, y, 6);
    }
}

// ---------------------------------------------------------------------------
void write_controller(const std::string& dir) {
    const sad::ScenarioSpec spec = sad::default_scenario();
    sad::QuatPDState s;
    sad::quatpd_init(s, spec.pd);
    sad::QuatPDInput in;
    sad::QuatPDOutput out;

    Csv csv(dir + "/tierb_controller.csv",
            "t,q_x,q_y,q_z,q_w,w_x,w_y,w_z,qd_x,qd_y,qd_z,qd_w,mode,"
            "tau_x,tau_y,tau_z");
    double u[12];
    double y[3];
    for (int k = 0; k <= kSteps; ++k) {
        const double t = k * kDt;
        const double a = 0.4 * std::sin(0.3 * t);
        const sad::Vec4 q = norm4(sad::Vec4(std::sin(a), 0.0, 0.0, std::cos(a)));
        const sad::Vec3 w(0.01 * std::cos(t), -0.005 * std::sin(t), 0.002);
        const sad::Vec4 qd = norm4(sad::Vec4(0.0, std::sin(0.7), 0.0, std::cos(0.7)));
        const int mode = (k / 7) % 3;      // exercise all three gain sets

        in.q_current = q;
        in.omega = w;
        in.q_desired = qd;
        in.mode = static_cast<sad::CtrlMode>(mode);
        sad::quatpd_step(in, s, out, kDt);
        for (int i = 0; i < 3; ++i) {
            if (out.torque_b[i] > spec.tau_max) out.torque_b[i] = spec.tau_max;
            if (out.torque_b[i] < -spec.tau_max) out.torque_b[i] = -spec.tau_max;
        }

        for (int i = 0; i < 4; ++i) u[i] = q[i];
        for (int i = 0; i < 3; ++i) u[4 + i] = w[i];
        for (int i = 0; i < 4; ++i) u[7 + i] = qd[i];
        u[11] = static_cast<double>(mode);
        for (int i = 0; i < 3; ++i) y[i] = out.torque_b[i];
        csv.row(t, u, 12, y, 3);
    }
}

// ---------------------------------------------------------------------------
void write_thruster(const std::string& dir) {
    const sad::ScenarioSpec spec = sad::default_scenario();
    sad::ThrusterState s;
    sad::thruster_init(s, spec.thrusters);
    sad::ThrusterAllocator a;
    sad::thruster_allocator_init(a, spec.thrusters);
    sad::ThrusterInput in;
    in.u.assign(static_cast<std::size_t>(spec.thrusters.n), 0.0);
    in.is_on_time = false;
    sad::ThrusterOutput out;

    char header[512];
    std::snprintf(header, sizeof(header),
                  "t,fx,fy,fz,tx,ty,tz,fb_x,fb_y,fb_z,tb_x,tb_y,tb_z,"
                  "thr1,thr2,thr3,thr4,thr5,thr6,thr7,thr8,thr9,thr10,thr11,thr12,"
                  "fuel");
    Csv csv(dir + "/tierb_thruster.csv", header);

    double u[6];
    double y[19];
    double last_thr[12] = {0};
    for (int k = 0; k <= kSteps; ++k) {
        const double t = k * kDt;
        const double amp = 0.01 + 0.001 * k;
        const sad::Vec3 f_des(0.0, 0.0, (k % 5 == 0) ? 0.2 : 0.0);
        const sad::Vec3 t_des(amp, -0.5 * amp, 0.25 * amp);

        double f[12] = {0};
        // the production allocator (L1 block): the library block's default
        // thruster_mode is 3, and the golden must be the same code path
        sad::thruster_allocate_l1_into(a, spec.thrusters, f_des, t_des, f);
        for (int i = 0; i < spec.thrusters.n; ++i) {
            const double tmax = spec.thrusters.tmax[static_cast<std::size_t>(i)];
            double th = (tmax > 0.0) ? f[i] / tmax : 0.0;
            if (th < 0.0) th = 0.0;
            if (th > 1.0) th = 1.0;
            in.u[static_cast<std::size_t>(i)] = th;
            last_thr[i] = th;
        }
        in.dt = kDt;
        sad::thruster_step(in, s, out, kDt);

        u[0] = f_des[0]; u[1] = f_des[1]; u[2] = f_des[2];
        u[3] = t_des[0]; u[4] = t_des[1]; u[5] = t_des[2];
        for (int i = 0; i < 3; ++i) y[i] = out.force_b[i];
        for (int i = 0; i < 3; ++i) y[3 + i] = out.torque_b[i];
        for (int i = 0; i < 12; ++i) y[6 + i] = last_thr[i];
        y[18] = s.fuel_used;
        csv.row(t, u, 6, y, 19);
    }
}

// ---------------------------------------------------------------------------
void write_estimator(const std::string& dir) {
    const sad::ScenarioSpec spec = sad::default_scenario();

    // The IMU is its own block now, so this generator plays its part: the
    // measured rate is written to the CSV and the replay feeds it to the
    // filter.  The tracker below is an input generator for the same reason --
    // its measurement stream is written out, so the replay feeds the block the
    // numbers, not the models.
    sad::StarTrackerParams tsp = spec.star;
    tsp.seed = spec.seed;
    sad::StarTrackerState tst;
    sad::startracker_init(tst, tsp);
    sad::StarTrackerInput tin;
    sad::StarTrackerOutput tout;

    sad::IMUParams ip;                 // module defaults, the kernel's gyro
    ip.seed = spec.seed;
    sad::IMUState imu;
    sad::imu_init(imu, ip);
    sad::IMUInput imu_in;
    sad::IMUOutput imu_out;

    sad::AttUkfParams up = spec.att_ukf;   // the tuned production preset
    up.enabled = true;
    sad::AttUkfState st;
    sad::att_ukf_init(st, up);
    sad::AttUkfInput in;
    sad::AttUkfOutput out;

    Csv csv(dir + "/tierb_estimator.csv",
            "t,qm_x,qm_y,qm_z,qm_w,valid,om_x,om_y,om_z,tau_x,tau_y,tau_z,"
            "qh_x,qh_y,qh_z,qh_w,ev,bx,by,bz,oh_x,oh_y,oh_z,member");
    double u[11];
    double y[12];

    const sad::Vec3 axis = sad::Vec3(0.36, 0.48, 0.8).normalized();
    const int n_steps = 40;
    for (int k = 0; k <= n_steps; ++k) {
        const double t = k * kDt;
        // A smooth tumble about one body axis, with the body rate that
        // generates it: the gyro and the tracker agree, so the filter tracks
        // and every rejection in the trace is the one injected below.
        const double th  = 0.5 * std::sin(0.6 * t) + 0.05 * t;
        const double thd = 0.3 * std::cos(0.6 * t) + 0.05;
        const sad::Vec4 q(norm4(sad::Vec4(axis[0] * std::sin(0.5 * th),
                                         axis[1] * std::sin(0.5 * th),
                                         axis[2] * std::sin(0.5 * th),
                                         std::cos(0.5 * th))));
        const sad::Vec3 w = axis * thd;

        tin.q_true = q;
        tin.omega_body = w;
        tin.sun_dir_b.setZero();
        sad::startracker_step(tin, tst, tout, kDt);

        sad::Vec4 qm = tout.q_meas;
        double valid = tout.valid ? 1.0 : 0.0;
        if (k == 5 || k == 6) valid = 0.0;          // a two-sample outage
        if (k == 25) {                              // one wild measurement
            const double a = 20.0 * 3.14159265358979323846 / 180.0;
            const sad::Vec4 spin(std::sin(0.5 * a), 0.0, 0.0, std::cos(0.5 * a));
            qm = sad::quat_normalize(sad::quat_mul(spin, qm));
        }

        imu_in.omega_true = w;
        sad::imu_step(imu_in, imu, imu_out, kDt);

        in.omega_meas = imu_out.omega_meas;
        in.q_meas     = qm;
        in.q_valid    = (valid > 0.5);
        in.torque_cmd = sad::Vec3(0.02 * std::sin(0.3 * t),
                                  0.02 * std::cos(0.2 * t), 0.01);
        in.dt = kDt;
        sad::att_ukf_step(in, st, out, kDt);

        for (int i = 0; i < 4; ++i) u[i] = qm[i];
        u[4] = valid;
        for (int i = 0; i < 3; ++i) u[5 + i] = imu_out.omega_meas[i];
        for (int i = 0; i < 3; ++i) u[8 + i] = in.torque_cmd[i];
        for (int i = 0; i < 4; ++i) y[i] = out.q_hat[i];
        y[4] = st.initialized ? 1.0 : 0.0;
        for (int i = 0; i < 3; ++i) y[5 + i] = out.bias_hat[i];
        for (int i = 0; i < 3; ++i) y[8 + i] = out.omega_hat[i];
        y[11] = 0.0;    // published bank member: the single filter is member 0
        csv.row(t, u, 11, y, 12);
    }
}

// ---------------------------------------------------------------------------
void write_imu(const std::string& dir) {
    const sad::ScenarioSpec spec = sad::default_scenario();

    sad::IMUParams ip;                 // module defaults, the kernel's gyro
    ip.seed = spec.seed;
    sad::IMUState imu;
    sad::imu_init(imu, ip);
    sad::IMUInput in;
    sad::IMUOutput out;

    Csv csv(dir + "/tierb_imu.csv", "t,w_x,w_y,w_z,om_x,om_y,om_z,bx,by,bz");
    double u[3];
    double y[6];

    const sad::Vec3 axis = sad::Vec3(0.36, 0.48, 0.8).normalized();
    const int n_steps = 40;
    for (int k = 0; k <= n_steps; ++k) {
        const double t = k * kDt;
        const sad::Vec3 w = axis * (0.3 * std::cos(0.6 * t) + 0.05);
        in.omega_true = w;
        sad::imu_step(in, imu, out, kDt);
        for (int i = 0; i < 3; ++i) u[i] = w[i];
        for (int i = 0; i < 3; ++i) y[i] = out.omega_meas[i];
        for (int i = 0; i < 3; ++i) y[3 + i] = imu.bias[i];
        csv.row(t, u, 3, y, 6);
    }
}

} // namespace

int main(int argc, char** argv) {
    const std::string dir = (argc > 1) ? argv[1] : "golden";
    write_sun(dir);
    write_startracker(dir);
    write_sequencer(dir);
    write_controller(dir);
    write_thruster(dir);
    write_estimator(dir);
    write_imu(dir);
    std::printf("wrote Tier B golden traces to %s\n", dir.c_str());
    return 0;
}
