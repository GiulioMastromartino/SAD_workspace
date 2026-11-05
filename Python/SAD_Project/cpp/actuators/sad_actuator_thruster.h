#pragma once
#include "sad_types.h"
#include "sad_module.h"

#include <array>
#include <cstdint>
#include <random>

namespace sad {

// Truth-model imperfections for the otherwise ideal thruster.
//
// The allocator always uses the nominal geometry.  `thruster_init` perturbs a
// copy of that geometry once per run, so the flight software keeps believing
// in the nominal block while the plant sees the misaligned one.  Per-command
// thrust noise is drawn every `thruster_step`.
struct ThrusterTruthParams {
    bool   enabled              = false;
    double sigma_thrust         = 0.02;  // relative 1-sigma per command
    double sigma_thrust_bias    = 0.0;   // relative 1-sigma unit scale, per run
    double sigma_misalign_deg   = 0.5;   // 1-sigma per tangent axis, per run
    unsigned seed               = 0;     // 0 => use the ScenarioSpec seed
};

struct ThrusterParams {
    int n = 8;
    std::vector<Vec3> pos;   // body-frame positions
    std::vector<Vec3> dir;   // thrust directions (exhaust) unit
    std::vector<double> tmax; // max thrust per thruster [N]
    double isp = 220.0;
    double g0 = 9.80665;
    ThrusterTruthParams truth;
};
struct ThrusterState {
    ThrusterParams params;
    std::vector<Vec3> dir_n;   // params.dir[i].normalized(), cached at init (invariant per run)
    std::vector<double> on_time_accum; // per-thruster accumulated on-time [s]
    double fuel_used = 0.0; // kg
    std::mt19937 rng;       // per-step thrust-noise stream
    unsigned rng_seed = 1;
};
struct ThrusterInput {
    std::vector<double> u; // throttle [0,1] per thruster (or on-time seconds)
    bool is_on_time = false; // if true, u is on-time seconds per dt
    double dt = 0.1;
};
struct ThrusterOutput {
    Vec3 force_b = Vec3::Zero();
    Vec3 torque_b = Vec3::Zero();
    double fuel_rate = 0.0; // kg/s
};

// Precomputed least-squares allocator.
//
// The influence matrix A (6 x n, [force; torque] = A * thrust) depends only on
// the thruster geometry, not on the commanded wrench. Building the JacobiSVD of
// A on every control step is therefore redundant: factor once per run and turn
// the per-step allocation into a single n x 6 mat-vec (plus the clamp/scale
// heuristic). Unlike the legacy one-shot path this keeps the hot loop free of
// dynamic allocations.
//
// The legacy path is kept for A/B validation only.  Its negative-clamp
// heuristic discards the negative half of the min-norm solution, so it
// delivers exactly half of the commanded wrench for a pure torque (see
// diagnostics/_check_allocator_delivery.py and docs/REQ-001_ORBIT_BOX.md).
//
// The production allocator is the L1 (propellant-optimal) block allocator below.

// One independent group of the influence matrix: a set of commands and the
// jets that can serve them.  For the standard 12-jet geometry the matrix
// splits into three 2-command blocks:
//     jets 0-3   -> (F_x, T_z)
//     jets 8-11  -> (F_y, T_x)
//     jets 4-7   -> (F_z, T_y)
// A block with two equality constraints has an L1-minimal solution with at
// most two non-zero jets, so it is solved in closed form by enumerating the
// extreme points of the reachable set.
struct ThrusterBlock {
    int ncmd = 0;                 // number of commands served (1 or 2)
    int cmd[2] = {-1, -1};        // command indices: 0..2 force, 3..5 torque
    int njet = 0;
    int jet[32];
    double a[32][2];              // A(cmd, jet) restricted to this block
};

struct ThrusterAllocator {
    int n = 0;
    Eigen::MatrixXd pinv;   // n x 6, u = pinv * [Fdes; Tdes]  (legacy path)

    // L1 block decomposition (production path).
    int  nblocks = 0;
    std::array<ThrusterBlock, 8> blocks{};
    bool l1_usable = false;  // false => every block has <= 2 commands
};

void thruster_init(ThrusterState& s, const ThrusterParams& p);
void thruster_step(const ThrusterInput& u, ThrusterState& s, ThrusterOutput& y, double dt);
void thruster_reset(ThrusterState& s);

// allocation helper: solve pinv for desired force+torque given thruster geometry
// returns throttle vector (size n) in [0,1]
std::vector<double> thruster_allocate(const ThrusterParams& p, const Vec3& Fdes, const Vec3& Tdes);

// Build the cached pseudo-inverse for this geometry (one JacobiSVD per call).
void thruster_allocator_init(ThrusterAllocator& a, const ThrusterParams& p);

// Hot path: u = pinv * b, then the same negative-clamp / saturation-scale /
// final-clamp sequence as thruster_allocate. Writes n values into `out`.
void thruster_allocate_cached_into(const ThrusterAllocator& a, const ThrusterParams& p,
                                   const Vec3& Fdes, const Vec3& Tdes, double* out);

// Convenience wrapper for callers that want a fresh vector.
std::vector<double> thruster_allocate_cached(const ThrusterAllocator& a, const ThrusterParams& p,
                                             const Vec3& Fdes, const Vec3& Tdes);

// ---------------------------------------------------------------------------
// Production allocator: L1 (propellant-optimal), non-negative, exact.
//
// Solves   min sum(u)   s.t.  A u = [Fdes; Tdes],  0 <= u <= tmax
// block by block.  Unlike the legacy path it delivers 100% of the commanded
// wrench whenever the hardware can, and it never asks a jet to push backwards.
// When a block cannot reach the command, the whole wrench is scaled down
// (direction preserved) -- the same graceful degradation the legacy clamp
// provided, but from a solution that is optimal to begin with.
void thruster_allocate_l1_into(const ThrusterAllocator& a, const ThrusterParams& p,
                               const Vec3& Fdes, const Vec3& Tdes, double* out);

std::vector<double> thruster_allocate_l1(const ThrusterAllocator& a, const ThrusterParams& p,
                                         const Vec3& Fdes, const Vec3& Tdes);
} // namespace sad
