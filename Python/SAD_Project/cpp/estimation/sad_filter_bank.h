#pragma once
// sad_filter_bank — several attitude filters on one measurement stream, with a
// discrete (hard) gate, in the spirit of the Lab 2 Task 6 multi-controller:
// a bank of regulators and a schedule that picks the one for the regime.
//
// Here the "regime" is not the mission phase (a label that would have to be
// re-mapped every time the mission changes) but the two physical facts that
// actually matter to an estimator:
//
//   |omega|        the body rate: the star tracker is at full performance
//                  below w_lo, blind above w_hi, degraded in between.  The
//                  defaults are the tracker's own bands, so a mission with a
//                  faster slews falls into the right member without editing
//                  anything.
//   t_since_valid  the age of the last fused frame: after coast_enter the
//                  filter is coasting and the tail-robust member takes over.
//
// Every threshold (w_lo, w_hi, coast_enter, coast_exit) and every member's
// filter parameters are plain numbers in FilterBankParams, i.e. they are part
// of the optimiser's free vector; nothing is hand-picked in code.
//
// The bank holds the *extra* members only.  Member 0 is the run's primary
// filter (SingleRun's ukf_/qraukf_), so n_total = 1 is today's behaviour and
// the code path is unchanged.

#include "sad_types.h"
#include "sad_att_ukf.h"
#include "sad_qraukf.h"

namespace sad {

constexpr int kMaxBankExtras = 3;   // members 1..3, i.e. up to 4 filters total

enum class BankKind { AttUkf = 1, QraUkf = 2 };

struct BankMemberParams {
    BankKind kind = BankKind::QraUkf;
    AttUkfParams att;               // used when kind == AttUkf
    QraUkfParams qra;               // used when kind == QraUkf
};

struct FilterBankParams {
    int n_total = 1;                // 1 = primary only (today's behaviour)
    BankMemberParams extra[kMaxBankExtras];

    // ---- the schedule: physical variables, never phase names ------------
    // The rate bands default to the star tracker's: full performance below
    // w_lo, blind above w_hi.  Both are degrees per second.
    double w_lo = 0.5;
    double w_hi = 3.0;
    // Age of the last fused frame [s], with hysteresis.
    double coast_enter = 0.5;
    double coast_exit  = 0.2;

    // Which member serves each band.  -1 = automatic (band order, clamped to
    // n_total-1), which is what the optimiser leaves alone; a positive value
    // pins the band to that member.
    int idx_low = -1, idx_mid = -1, idx_high = -1, idx_coast = -1;

    // Copy the outgoing member's q/bias/P into the incoming one when the gate
    // switches, so the published estimate is continuous across the change.
    bool handover_copy = true;
};

struct BankMemberState {
    BankKind kind = BankKind::QraUkf;
    AttUkfParams ap;  AttUkfState as;  AttUkfOutput ao;
    QraUkfParams qp;  QraUkfState qs;  QraUkfOutput qo;
};

struct BankInput {
    Vec4 q_meas = Vec4(0, 0, 0, 1);
    bool q_valid = false;
    Vec3 omega_meas = Vec3::Zero();
    Vec3 tau = Vec3::Zero();
    double dt = 0.1;
    // the QRAUKF extras, identical to what the primary filter receives
    double st_rate = 0.0;
    double meas_sigma = 0.0;
    Vec3 sun_dir_b = Vec3::Zero();
    Vec3 r_orbit_i = Vec3::Zero();
    bool disturbance_enabled = false;
    // TESTING (second star tracker, fusion mode): a second independent frame
    // applied as one more sequential measurement update in the same epoch.
    Vec4 q_meas2 = Vec4(0, 0, 0, 1);
    bool q_valid2 = false;
    double meas_sigma2 = 0.0;
    bool   torque_midpoint = false;   // manoeuvre interval: mean-rate predict
    bool   rigid_body_midpoint = false;
};

struct FilterBankState {
    FilterBankParams params;
    BankMemberState extra[kMaxBankExtras];
    int n_extra = 0;
    // schedule state
    bool coast = false;
    double t_since_valid = 1e9;     // [s], the age of the last fused frame
    int published = 0;              // 0 = primary, k = extra[k-1]
    // per-member error telemetry, filled by the caller that knows the truth
    long long steps[1 + kMaxBankExtras] = {0, 0, 0, 0};
    long long pub_steps[1 + kMaxBankExtras] = {0, 0, 0, 0};
    long long t_steps = 0;          // steps taken, the denominator of the above
    double    err_sq[1 + kMaxBankExtras] = {0, 0, 0, 0};
    double    err_max[1 + kMaxBankExtras] = {0, 0, 0, 0};
};

// The caller's single filter (member 0), which the bank does not own: the
// kernel keeps it in SingleRun's members, the Simulink gateway in the
// estimator block's state.  Only the kind that is in use needs to be set.
struct FilterBankPrimary {
    int kind = 2;                       // 1 = AttUkf, 2 = QraUkf
    QraUkfState*  qra = nullptr;
    QraUkfOutput* qra_out = nullptr;
    AttUkfState*  att = nullptr;
    AttUkfOutput* att_out = nullptr;
};

struct FilterBankSelection {
    int published = 0;              // 0 = primary, k = extra[k-1]
    int previous = 0;               // the member published until this step
    bool changed = false;           // the gate switched this step
    double rate_deg = 0.0;
    double t_since_valid = 0.0;
    bool coast = false;
};

void filter_bank_init(FilterBankState& s, const FilterBankParams& p);
void filter_bank_reset(FilterBankState& s);

// Step the extra members (the primary is stepped by the caller) and decide
// which member is published.  Returns the selection; `handover` (if enabled)
// is applied by the caller through filter_bank_handover().
FilterBankSelection filter_bank_step(const BankInput& in, FilterBankState& s);

// One call for both callers: step the extras, run the schedule, hand over into
// a cold member, and publish.  With n_total == 1 it just copies the primary.
void filter_bank_run(const BankInput& in, FilterBankState& s,
                     const FilterBankPrimary& prim,
                     Vec4* pub_q, Vec3* pub_bias, Vec3* pub_omega,
                     bool* pub_init);

// Copy q/bias/P from member `from` into member `to` (the primary is 0).
// `primary_q/primary_bias` describe member 0; they are only read when `from`
// or `to` is 0, and written back through the pointers in that case.
void filter_bank_handover(FilterBankState& s, int from, int to,
                          Vec4* primary_q, Vec3* primary_bias,
                          QraUkfState* primary_qra, AttUkfState* primary_att);

// Per-member diagnostics (member 0 = primary), accumulated by the run.
void filter_bank_track_error(FilterBankState& s, int member,
                             const Vec4& q_hat, const Vec4& q_true);

// Member k accessors (k = 0 is the primary, which the bank does not own).
Vec4 filter_bank_member_q(const FilterBankState& s, int k,
                          const Vec4& primary_q);
Vec3 filter_bank_member_bias(const FilterBankState& s, int k,
                             const Vec3& primary_bias);
Vec3 filter_bank_member_omega(const FilterBankState& s, int k,
                              const Vec3& primary_omega);
bool filter_bank_member_initialized(const FilterBankState& s, int k,
                                    bool primary_init);

} // namespace sad