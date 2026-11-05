#include "sad_actuator_thruster.h"
#include "sad_timing.h"
#include <Eigen/SVD>
#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <vector>

namespace sad {

// Defined below; splits the influence matrix into independent L1 blocks.
void build_l1_blocks(ThrusterAllocator& a, const Eigen::MatrixXd& A, const ThrusterParams& p);

namespace {

// One perturbation per run: unit-to-unit thrust scale and a small Gaussian
// direction misalignment.  The allocator never sees this copy.
void apply_truth_geometry(ThrusterParams& p) {
    if (!p.truth.enabled) return;
    const unsigned seed = (p.truth.seed != 0u) ? p.truth.seed : 1u;
    std::mt19937 gen(seed ^ 0x9E3779B9u);
    std::normal_distribution<double> nd(0.0, 1.0);

    const double sigma_rad =
        p.truth.sigma_misalign_deg * 3.14159265358979323846 / 180.0;

    for (int i = 0; i < p.n; ++i) {
        // Optional per-unit thrust scale.  Keep it positive and bounded so a
        // pathological draw cannot produce a negative or enormous jet.
        if (p.truth.sigma_thrust_bias > 0.0) {
            double scale = 1.0 + p.truth.sigma_thrust_bias * nd(gen);
            if (scale < 0.25) scale = 0.25;
            if (scale > 1.75) scale = 1.75;
            p.tmax[i] *= scale;
        }

        // Isotropic small-angle perturbation in the plane normal to the
        // nominal thrust.  sigma_misalign_deg is one sigma per tangent axis.
        if (sigma_rad > 0.0 && p.dir[i].squaredNorm() > 0.0) {
            const Vec3 d = p.dir[i].normalized();
            const Vec3 ref = (std::abs(d.x()) < 0.9) ? Vec3(1.0, 0.0, 0.0)
                                                     : Vec3(0.0, 1.0, 0.0);
            Vec3 e1 = d.cross(ref);
            if (e1.squaredNorm() <= 0.0) e1 = d.cross(Vec3(0.0, 1.0, 0.0));
            e1.normalize();
            const Vec3 e2 = d.cross(e1).normalized();
            const double a = sigma_rad * nd(gen);
            const double b = sigma_rad * nd(gen);
            p.dir[i] = (d + a * e1 + b * e2).normalized();
        }
    }
}

} // namespace

void thruster_init(ThrusterState& s, const ThrusterParams& p) {
    s.params = p;
    apply_truth_geometry(s.params);
    s.dir_n.resize(s.params.n);
    for (int i = 0; i < s.params.n; ++i) s.dir_n[i] = s.params.dir[i].normalized();
    s.rng_seed = (p.truth.seed != 0u) ? p.truth.seed : 1u;
    s.rng.seed(s.rng_seed ^ 0x85EBCA6Bu);
    s.on_time_accum.assign(p.n, 0.0);
    s.fuel_used = 0.0;
}

namespace {

// Shared post-processing: negative clamp, direction-preserving saturation
// scaling, then a final per-thruster clamp. `u` and `out` may alias.
inline void clamp_scale_copy(double* u, int n, const ThrusterParams& p, double* out) {
    // clamp negatives to 0
    for (int i=0;i<n;++i) if (u[i] < 0) u[i] = 0;
    // scale down if any thruster exceeds tmax (preserve direction)
    double scale = 1.0;
    for (int i=0;i<n;++i) {
        if (u[i] > 1e-12 && u[i] > p.tmax[i]) {
            double s = p.tmax[i] / u[i];
            if (s < scale) scale = s;
        }
    }
    if (scale < 1.0) for (int i=0;i<n;++i) u[i] *= scale;
    // final clamp (safety)
    for (int i=0;i<n;++i){
        double t = u[i];
        if (t < 0) t = 0;
        if (t > p.tmax[i]) t = p.tmax[i];
        out[i] = t;
    }
}

constexpr int kStackThrusters = 64;  // stack fast path; heap fallback above this

// ---------------------------------------------------------------------------
// L1 block allocator (production path)
// ---------------------------------------------------------------------------

// Enumerate the extreme points of a 2-command block's reachable set and keep
// the feasible one with the smallest total thrust (the L1-optimal solution).
// `free_mask` selects the jets that may still be used.
bool l1_solve_block(const ThrusterBlock& b, const bool* free_mask,
                    double b0, double b1, double* u_out, double* sum_out) {
    const int nj = b.njet;
    double best[32] = {0.0};
    double best_sum = std::numeric_limits<double>::infinity();

    // single jet (one command served, the other must already match)
    for (int i = 0; i < nj; ++i) {
        if (!free_mask[i]) continue;
        if (std::fabs(b.a[i][0]) > 1e-12) {
            const double u = b0 / b.a[i][0];
            if (u >= 0.0 && std::fabs(b.a[i][1] * u - b1) <= 1e-9 && u < best_sum) {
                best_sum = u;
                for (int k = 0; k < nj; ++k) best[k] = 0.0;
                best[i] = u;
            }
        }
        if (std::fabs(b.a[i][1]) > 1e-12) {
            const double u = b1 / b.a[i][1];
            if (u >= 0.0 && std::fabs(b.a[i][0] * u - b0) <= 1e-9 && u < best_sum) {
                best_sum = u;
                for (int k = 0; k < nj; ++k) best[k] = 0.0;
                best[i] = u;
            }
        }
    }
    // two jets (both commands served)
    for (int i = 0; i < nj; ++i) {
        if (!free_mask[i]) continue;
        for (int k = i + 1; k < nj; ++k) {
            if (!free_mask[k]) continue;
            const double det = b.a[i][0] * b.a[k][1] - b.a[k][0] * b.a[i][1];
            if (std::fabs(det) < 1e-12) continue;
            const double ui = ( b0 * b.a[k][1] - b.a[k][0] * b1) / det;
            const double uk = ( b.a[i][0] * b1 - b0 * b.a[i][1]) / det;
            if (ui < 0.0 || uk < 0.0) continue;
            const double s = ui + uk;
            if (s < best_sum) {
                best_sum = s;
                for (int m = 0; m < nj; ++m) best[m] = 0.0;
                best[i] = ui; best[k] = uk;
            }
        }
    }
    if (!std::isfinite(best_sum)) return false;
    for (int i = 0; i < nj; ++i) u_out[i] = best[i];
    if (sum_out) *sum_out = best_sum;
    return true;
}

// Solve one block honouring the per-jet thrust limits.  When the L1 solution
// exceeds tmax on some jet, that jet is pinned at tmax and the remainder is
// re-solved -- the usual active-set fix-up.
bool l1_solve_block_bounded(const ThrusterBlock& b, const ThrusterParams& p,
                            double b0, double b1, double* u_out) {
    const int nj = b.njet;
    bool mask[32];
    for (int i = 0; i < nj; ++i) mask[i] = true;
    double fixed0 = 0.0, fixed1 = 0.0;

    for (int iter = 0; iter < 8; ++iter) {
        double u[32] = {0.0};
        if (!l1_solve_block(b, mask, b0 - fixed0, b1 - fixed1, u, nullptr)) return false;

        int worst = -1;
        double excess = 0.0;
        for (int i = 0; i < nj; ++i) {
            if (!mask[i]) continue;
            const double tmax = p.tmax[b.jet[i]];
            if (u[i] > tmax + 1e-12 && (u[i] - tmax) > excess) {
                excess = u[i] - tmax;
                worst = i;
            }
        }
        if (worst < 0) {
            // keep the pinned jets at their bound: only the free jets come
            // from this solve (copying all of u would zero the pinned ones).
            for (int i = 0; i < nj; ++i) if (mask[i]) u_out[i] = u[i];
            return true;
        }
        const double tmax = p.tmax[b.jet[worst]];
        mask[worst] = false;
        fixed0 += tmax * b.a[worst][0];
        fixed1 += tmax * b.a[worst][1];
        u_out[worst] = tmax;
    }
    return false;
}

// Allocate the whole wrench at the given command scale.  Returns false when
// some block cannot reach its share of the command.
bool l1_allocate_at(const ThrusterAllocator& a, const ThrusterParams& p,
                    const double* b, double scale, double* out) {
    for (int i = 0; i < a.n; ++i) out[i] = 0.0;
    for (int ib = 0; ib < a.nblocks; ++ib) {
        const ThrusterBlock& blk = a.blocks[ib];
        double u[32] = {0.0};
        if (blk.ncmd == 2) {
            const double b0 = scale * b[blk.cmd[0]];
            const double b1 = scale * b[blk.cmd[1]];
            if (!l1_solve_block_bounded(blk, p, b0, b1, u)) return false;
        } else {
            const int c = blk.cmd[0];
            const double bc = scale * b[c];
            // pick the most efficient jet whose sign can satisfy the command
            int pick = -1;
            double best_gain = 0.0;
            for (int i = 0; i < blk.njet; ++i) {
                const double aij = blk.a[i][0];
                if (std::fabs(aij) < 1e-12) continue;
                if (aij * bc < 0.0) continue;          // would need negative thrust
                if (std::fabs(aij) > best_gain) { best_gain = std::fabs(aij); pick = i; }
            }
            if (pick < 0) {
                if (std::fabs(bc) <= 1e-15) continue;   // nothing to do
                return false;
            }
            u[pick] = bc / blk.a[pick][0];
            if (u[pick] > p.tmax[blk.jet[pick]]) return false;
        }
        for (int i = 0; i < blk.njet; ++i) out[blk.jet[i]] = u[i];
    }
    return true;
}

} // namespace

std::vector<double> thruster_allocate(const ThrusterParams& p, const Vec3& Fdes, const Vec3& Tdes) {
    SAD_TIME(TAlloc);
    int n = p.n;
    Eigen::MatrixXd A(6, n);
    Eigen::VectorXd b(6);
    {
        SAD_TIME(TAllocBuildA);
        for (int i=0;i<n;++i){
            Vec3 d = p.dir[i].normalized();
            Vec3 tau = p.pos[i].cross(d);
            for (int k=0;k<3;++k){ A(k,i)=d[k]; A(3+k,i)=tau[k]; }
        }
        for (int k=0;k<3;++k){ b[k]=Fdes[k]; b[3+k]=Tdes[k]; }
    }
    // pseudo-inverse via SVD
    Eigen::VectorXd u;
    {
        SAD_TIME(TAllocSVD);
        Eigen::JacobiSVD<Eigen::MatrixXd> svd(A, Eigen::ComputeThinU | Eigen::ComputeThinV);
        u = svd.solve(b);
    }
    std::vector<double> thr(n);
    {
        SAD_TIME(TAllocClamp);
        clamp_scale_copy(u.data(), n, p, thr.data());
    }
    return thr;
}

void thruster_allocator_init(ThrusterAllocator& a, const ThrusterParams& p) {
    SAD_TIME(TAllocInit);
    const int n = p.n;
    Eigen::MatrixXd A(6, n);
    {
        SAD_TIME(TAllocBuildA);
        for (int i=0;i<n;++i){
            Vec3 d = p.dir[i].normalized();
            Vec3 tau = p.pos[i].cross(d);
            for (int k=0;k<3;++k){ A(k,i)=d[k]; A(3+k,i)=tau[k]; }
        }
    }
    a.n = n;
    {
        SAD_TIME(TAllocSVD);
        Eigen::JacobiSVD<Eigen::MatrixXd> svd(A, Eigen::ComputeThinU | Eigen::ComputeThinV);
        // Minimum-norm least-squares inverse: V_r * diag(1/s_r) * U_r^T.
        // rank() uses the same singularity threshold as JacobiSVD::solve(), so
        // the cached path reproduces the legacy results (up to rounding).
        const int r = svd.rank();
        const auto& sv = svd.singularValues();
        a.pinv = Eigen::MatrixXd::Zero(n, 6);
        for (int i=0;i<r;++i)
            a.pinv.noalias() += (1.0/sv(i)) * svd.matrixV().col(i) * svd.matrixU().col(i).transpose();
    }
    build_l1_blocks(a, A, p);
}

// Split the influence matrix into independent command/jet groups and store
// the ones the L1 solver can handle (at most two commands per group).
void build_l1_blocks(ThrusterAllocator& a, const Eigen::MatrixXd& A, const ThrusterParams& p) {
    SAD_TIME(TAllocBlocks);
    const int n = a.n;
    const int ncmd = 6;
    // union-find over (commands 0..5, jets 6..6+n-1)
    std::vector<int> parent(ncmd + n);
    for (int i = 0; i < ncmd + n; ++i) parent[i] = i;
    std::function<int(int)> find = [&](int x) {
        while (parent[x] != x) { parent[x] = parent[parent[x]]; x = parent[x]; }
        return x;
    };
    for (int c = 0; c < ncmd; ++c) {
        for (int j = 0; j < n; ++j) {
            if (std::fabs(A(c, j)) > 1e-12) {
                const int ra = find(c), rb = find(ncmd + j);
                if (ra != rb) parent[ra] = rb;
            }
        }
    }
    // group by root
    std::vector<int> cmds[64], jets[64];
    int ngroups = 0;
    std::vector<int> root_index(ncmd + n, -1);
    for (int c = 0; c < ncmd; ++c) {
        const int r = find(c);
        if (root_index[r] < 0) root_index[r] = ngroups++;
        cmds[root_index[r]].push_back(c);
    }
    for (int j = 0; j < n; ++j) {
        const int r = find(ncmd + j);
        if (root_index[r] < 0) root_index[r] = ngroups++;
        jets[root_index[r]].push_back(j);
    }
    a.nblocks = 0;
    a.l1_usable = true;
    for (int g = 0; g < ngroups; ++g) {
        if (cmds[g].empty() || jets[g].empty()) continue;
        if (cmds[g].size() > 2) { a.l1_usable = false; continue; }
        if (a.nblocks >= static_cast<int>(a.blocks.size())) { a.l1_usable = false; break; }
        ThrusterBlock& blk = a.blocks[a.nblocks++];
        blk.ncmd = static_cast<int>(cmds[g].size());
        for (int i = 0; i < blk.ncmd; ++i) blk.cmd[i] = cmds[g][i];
        blk.njet = static_cast<int>(jets[g].size());
        for (int i = 0; i < blk.njet; ++i) {
            blk.jet[i] = jets[g][i];
            for (int k = 0; k < blk.ncmd; ++k) blk.a[i][k] = A(blk.cmd[k], blk.jet[i]);
        }
    }
}

void thruster_allocate_cached_into(const ThrusterAllocator& a, const ThrusterParams& p,
                                   const Vec3& Fdes, const Vec3& Tdes, double* out) {
    SAD_TIME(TAlloc);
    const int n = a.n;
    double b[6];
    for (int k=0;k<3;++k){ b[k]=Fdes[k]; b[3+k]=Tdes[k]; }

    double u_stack[kStackThrusters];
    std::vector<double> u_heap;
    double* u = u_stack;
    if (n > kStackThrusters) { u_heap.resize(n); u = u_heap.data(); }

    {
        SAD_TIME(TAllocSolve);
        // pinv is n x 6 column-major: P(i,k) = P[i + k*n].
        const double* P = a.pinv.data();
        for (int i=0;i<n;++i) {
            double s = 0.0;
            for (int k=0;k<6;++k) s += P[i + k*n] * b[k];
            u[i] = s;
        }
    }
    {
        SAD_TIME(TAllocClamp);
        clamp_scale_copy(u, n, p, out);
    }
}

std::vector<double> thruster_allocate_cached(const ThrusterAllocator& a, const ThrusterParams& p,
                                             const Vec3& Fdes, const Vec3& Tdes) {
    std::vector<double> thr(a.n);
    thruster_allocate_cached_into(a, p, Fdes, Tdes, thr.data());
    return thr;
}

void thruster_allocate_l1_into(const ThrusterAllocator& a, const ThrusterParams& p,
                               const Vec3& Fdes, const Vec3& Tdes, double* out) {
    SAD_TIME(TAllocL1);
    const int n = a.n;
    for (int i = 0; i < n; ++i) out[i] = 0.0;
    if (!a.l1_usable || a.nblocks == 0) {
        // No usable block structure: fall back to the legacy path.
        thruster_allocate_cached_into(a, p, Fdes, Tdes, out);
        return;
    }
    double b[6] = {Fdes[0], Fdes[1], Fdes[2], Tdes[0], Tdes[1], Tdes[2]};
    double scratch[64];
    if (l1_allocate_at(a, p, b, 1.0, scratch)) {
        for (int i = 0; i < n; ++i) out[i] = scratch[i];
        return;
    }
    // The hardware cannot deliver the command: scale the whole wrench down,
    // preserving its direction, until every block can be served.  Feasibility
    // is monotone in the scale (a smaller command is easier), so bisect for
    // the LARGEST feasible scale.
    double lo = 0.0, hi = 1.0;   // lo feasible, hi infeasible
    for (int it = 0; it < 30; ++it) {
        const double s = 0.5 * (lo + hi);
        if (l1_allocate_at(a, p, b, s, scratch)) lo = s; else hi = s;
    }
    l1_allocate_at(a, p, b, lo, out);
}

std::vector<double> thruster_allocate_l1(const ThrusterAllocator& a, const ThrusterParams& p,
                                         const Vec3& Fdes, const Vec3& Tdes) {
    std::vector<double> thr(a.n);
    thruster_allocate_l1_into(a, p, Fdes, Tdes, thr.data());
    return thr;
}

void thruster_step(const ThrusterInput& u, ThrusterState& s, ThrusterOutput& y, double dt) {
    SAD_TIME(TThrusterStep);
    const ThrusterParams& p = s.params;
    int n = p.n;
    double thr_stack[kStackThrusters];
    std::vector<double> thr_heap;
    double* thr = thr_stack;
    if (n > kStackThrusters) { thr_heap.assign(n, 0.0); thr = thr_heap.data(); }
    if (u.is_on_time) {
        // u.u are on-time seconds within dt
        for (int i=0;i<n && i<(int)u.u.size();++i) thr[i] = u.u[i];
    } else {
        // throttle [0,1] -> thrust
        for (int i=0;i<n && i<(int)u.u.size();++i) thr[i] = u.u[i]*p.tmax[i];
    }
    // if u.u is shorter than n, zero the tail (the stack buffer is not initialized)
    for (int i=(int)std::min<size_t>(u.u.size(), (size_t)n); i<n; ++i) thr[i] = 0.0;
    Vec3 F(0,0,0), T(0,0,0);
    double mdot = 0.0;
    std::normal_distribution<double> nd(0.0, 1.0);
    SAD_TIME(TThrNorm);
    for (int i=0;i<n;++i){
        double thrust = thr[i];
        if (!u.is_on_time) thrust = thr[i]; // already thrust
        // for on_time: thrust = (on_time/dt)*tmax
        if (u.is_on_time) thrust = (dt>0)? (thr[i]/dt)*p.tmax[i] : 0.0;
        if (thrust < 0) thrust = 0;
        if (thrust > p.tmax[i]) thrust = p.tmax[i];
        // Truth-model thrust noise: multiplicative, independent per command.
        // Draw once per jet even when the commanded thrust is zero, so the
        // stream does not depend on the allocator's active set.
        if (p.truth.enabled && p.truth.sigma_thrust > 0.0) {
            const double n = nd(s.rng);
            if (thrust > 0.0) {
                thrust *= std::max(0.0, 1.0 + p.truth.sigma_thrust * n);
                if (thrust > p.tmax[i]) thrust = p.tmax[i];
            }
        }
        Vec3 d = s.dir_n[i];
        F += thrust * d;
        T += p.pos[i].cross(thrust * d);
        mdot += thrust / (p.isp * p.g0);
        s.on_time_accum[i] += (u.is_on_time ? thr[i] : 0.0);
    }
    y.force_b = F;
    y.torque_b = T;
    y.fuel_rate = mdot;
    s.fuel_used += mdot*dt;
}

void thruster_reset(ThrusterState& s) {
    for (auto& a : s.on_time_accum) a = 0.0;
    s.fuel_used = 0.0;
    s.rng.seed(s.rng_seed ^ 0x85EBCA6Bu);
}
} // namespace sad
