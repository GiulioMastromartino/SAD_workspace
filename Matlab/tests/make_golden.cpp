// make_golden — produce the reference traces the MATLAB tests compare against.
//
// Built with the *same* source list as the Simulink MEX and with
// -DSAD_TIMING_DISABLE, so the trace is produced by the exact code path the
// block executes (same preset, same step order, same compiler flags).
//
// Usage: make_golden <output-directory>
//
// Outputs (all under <output-directory>):
//   takeoff_dt0p1.csv   t = 0 .. 20 s, every step   (step-level parity)
//   mission_dt0p1.csv   full detumble->track run, decimated to 1 s
//   manifest.txt        counts, aggregates and build identity

#include "sad_single_run.h"
#include "sad_simulink_api.h"   // only for SAD_SL_ABI_VERSION in the manifest

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>

namespace {

const char* kColumns[] = {
    "t",
    "r_x", "r_y", "r_z",
    "v_x", "v_y", "v_z",
    "q_x", "q_y", "q_z", "q_w",
    "w_x", "w_y", "w_z",
    "fuel_kg", "phase", "sun_ang_deg", "att_err_deg", "tau_mag",
    "tau_x", "tau_y", "tau_z",
    "thr_01", "thr_02", "thr_03", "thr_04", "thr_05", "thr_06",
    "thr_07", "thr_08", "thr_09", "thr_10", "thr_11", "thr_12",
};

constexpr int kColumnsCount = static_cast<int>(sizeof(kColumns) / sizeof(kColumns[0]));

// Every 100th step at dt = 0.1 s is 10 s: fine enough for a two-orbit trajectory
// (the dynamics timescale is ~100 s), small enough to commit (~700 kB).
// Step-level parity is covered separately by the 20 s take-off window.
constexpr int kMissionDecimation = 100;

void write_header(std::FILE* f) {
    for (int i = 0; i < kColumnsCount; ++i) {
        std::fprintf(f, "%s%s", i ? "," : "", kColumns[i]);
    }
    std::fprintf(f, "\n");
}

void write_row(std::FILE* f, const sad::RunTelemetry& t) {
    std::fprintf(f, "%.17g", t.t);
    for (int i = 0; i < 3; ++i) std::fprintf(f, ",%.17g", t.r[i]);
    for (int i = 0; i < 3; ++i) std::fprintf(f, ",%.17g", t.v[i]);
    for (int i = 0; i < 4; ++i) std::fprintf(f, ",%.17g", t.q[i]);
    for (int i = 0; i < 3; ++i) std::fprintf(f, ",%.17g", t.w[i]);
    std::fprintf(f, ",%.17g", t.fuel_kg);
    std::fprintf(f, ",%d", t.phase);
    std::fprintf(f, ",%.17g", t.sun_ang_deg);
    std::fprintf(f, ",%.17g", t.att_err_deg);
    std::fprintf(f, ",%.17g", t.tau_mag);
    for (int i = 0; i < 3; ++i) std::fprintf(f, ",%.17g", t.tau_cmd_b[i]);
    for (int i = 0; i < 12; ++i) std::fprintf(f, ",%.17g", t.thr[static_cast<std::size_t>(i)]);
    std::fprintf(f, "\n");
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <output-directory>\n", argv[0]);
        return 2;
    }
    const std::string dir = argv[1];

    sad::ScenarioSpec spec = sad::default_scenario();

    // ---- 1. take-off window: every step, 0 .. 20 s -----------------------
    {
        sad::SingleRun run;
        run.init(spec);
        const std::string path = dir + "/takeoff_dt0p1.csv";
        std::FILE* f = std::fopen(path.c_str(), "w");
        if (!f) { std::perror(path.c_str()); return 1; }
        write_header(f);
        write_row(f, run.telemetry());
        for (int k = 0; k < 200; ++k) {
            run.step();
            write_row(f, run.telemetry());
        }
        std::fclose(f);
        std::printf("wrote %s (201 rows)\n", path.c_str());
    }

    // ---- 2. full mission, decimated to 10 s ------------------------------
    long long rows = 0;
    sad::RunSummary sum;
    {
        sad::SingleRun run;
        run.init(spec);
        const std::string path = dir + "/mission_dt0p1.csv";
        std::FILE* f = std::fopen(path.c_str(), "w");
        if (!f) { std::perror(path.c_str()); return 1; }
        write_header(f);
        write_row(f, run.telemetry());
        ++rows;

        long long k = 0;
        while (!run.done()) {
            run.step();
            ++k;
            if (k % kMissionDecimation == 0) {
                write_row(f, run.telemetry());
                ++rows;
            }
        }
        std::fclose(f);
        sum = run.summary();
        std::printf("wrote %s (%lld rows, %lld steps)\n", path.c_str(), rows, sum.steps);
    }

    // ---- 3. manifest ------------------------------------------------------
    {
        const std::string path = dir + "/manifest.txt";
        std::FILE* f = std::fopen(path.c_str(), "w");
        if (!f) { std::perror(path.c_str()); return 1; }
        std::fprintf(f, "sad golden trace\n");
        std::fprintf(f, "abi_version      %d\n", SAD_SL_ABI_VERSION);
        std::fprintf(f, "dt               0.1\n");
        std::fprintf(f, "seed             %u\n", spec.seed);
        std::fprintf(f, "columns          %d\n", kColumnsCount);
        std::fprintf(f, "mission_decim    %d steps (%.1f s)\n", kMissionDecimation,
                     kMissionDecimation * spec.dt_track);
        std::fprintf(f, "mission_rows     %lld\n", rows);
        std::fprintf(f, "steps            %lld\n", sum.steps);
        std::fprintf(f, "phase_steps      %lld %lld %lld\n",
                     sum.phase_steps[0], sum.phase_steps[1], sum.phase_steps[2]);
        std::fprintf(f, "final_rate       %.17g\n", sum.final_rate);
        std::fprintf(f, "fuel_used_kg     %.17g\n", sum.fuel_used);
        std::fprintf(f, "detumble_settle  %.17g\n", sum.detumble_settle);
        std::fprintf(f, "slew_settle      %.17g\n", sum.slew_settle);
        std::fprintf(f, "track_ang_mean   %.17g\n", sum.track_ang_mean);
        std::fprintf(f, "track_ang_max    %.17g\n", sum.track_ang_max);
        std::fprintf(f, "orbit_err_mean   %.17g\n", sum.orbit_err_mean);
        std::fprintf(f, "orbit_box_max    %.17g\n", sum.orbit_box_max);
        std::fprintf(f, "reached_track    %d\n", sum.reached_track);
        std::fprintf(f, "failed           %d\n", sum.failed);
        std::fclose(f);
        std::printf("wrote %s\n", path.c_str());
    }

    return 0;
}
