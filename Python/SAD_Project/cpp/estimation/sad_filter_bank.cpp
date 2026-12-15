#include "sad_filter_bank.h"

#include <cmath>

namespace sad {

namespace {

inline double wrap_deg(double rad) { return rad * 180.0 / 3.14159265358979323846; }

// band order, clamped to the members that exist (-1 = automatic)
inline int resolve(int idx, int n_total, int band) {
    const int last = (n_total > 0) ? n_total - 1 : 0;
    const int want = (idx >= 0) ? idx : band;
    return (want > last) ? last : want;
}

// One member step: both filters take the same physical inputs, only the
// parameter block differs.
void step_member(BankMemberState& m, const BankInput& in) {
    if (m.kind == BankKind::QraUkf) {
        QraUkfInput i;
        i.omega_meas = in.omega_meas;
        i.q_meas = in.q_meas;
        i.q_valid = in.q_valid;
        i.torque_cmd = in.tau;
        i.dt = in.dt;
        i.st_rate = in.st_rate;
        i.meas_sigma = in.meas_sigma;
        // The bank's members normally run with their own tuned q_obs, and the
        // single-run path passes meas_sigma = 0 on purpose.  With per-head
        // bias states that is no longer harmless: q_obs = 0 means R = 0, so a
        // fused pair treats every frame as exact and the bias state absorbs
        // the frame noise (the differential then drifts with the fusion
        // order).  The fused-pair mode uses the sensor's own sigma for both
        // heads; the single-head flight configuration keeps its tuning.
        if (m.qs.params.n_st_heads >= 2 && in.meas_sigma > 0.0) {
            i.meas_sigma = in.meas_sigma;
        }
        i.sun_dir_b = in.sun_dir_b;
        i.r_orbit_i = in.r_orbit_i;
        i.disturbance_enabled = in.disturbance_enabled;
        i.torque_midpoint = in.torque_midpoint;
        i.rigid_body_midpoint = in.rigid_body_midpoint;
        m.qs.params.store_nees = false;   // only the primary reports NEES
        // Fusion.  The PER-HEAD filter (n_st_heads >= 2) takes both frames in
        // one joint update: that is the correct 6-d fusion, and the only form
        // in which both innovations share the prior (the differential R
        // estimator needs it; docs/R_ADAPT_PROPOSAL.md section 8).
        // The single-bias-state filter must keep the sequential pair: with the
        // bank's tuned q_obs = 0 the joint 6-d innovation covariance is
        // singular (both frames are the same function of the state), and the
        // per-head fusion that motivated the joint form does not exist there.
        if (m.qs.params.n_st_heads >= 2) {
            i.q_meas2 = in.q_meas2;
            i.q_valid2 = in.q_valid2;
            i.meas_sigma2 = in.meas_sigma2;
            i.st_head2 = 1;
            qraukf_step(i, m.qs, m.qo, in.dt);
        } else {
            qraukf_step(i, m.qs, m.qo, in.dt);
            if (in.q_valid2) {
                QraUkfInput i2 = i;
                i2.q_meas = in.q_meas2;
                i2.q_valid = true;
                i2.meas_sigma = in.meas_sigma2;
                i2.st_rate = 0.0;
                i2.st_head = 1;
                qraukf_step(i2, m.qs, m.qo, 0.0);
            }
        }
    } else {
        AttUkfInput i;
        i.omega_meas = in.omega_meas;
        i.q_meas = in.q_meas;
        i.q_valid = in.q_valid;
        i.torque_cmd = in.tau;
        i.dt = in.dt;
        att_ukf_step(i, m.as, m.ao, in.dt);
    }
}

} // namespace

void filter_bank_init(FilterBankState& s, const FilterBankParams& p) {
    s.params = p;
    s.n_extra = p.n_total - 1;
    if (s.n_extra < 0) s.n_extra = 0;
    if (s.n_extra > kMaxBankExtras) s.n_extra = kMaxBankExtras;
    for (int k = 0; k < kMaxBankExtras; ++k) {
        BankMemberState& m = s.extra[k];
        m.kind = p.extra[k].kind;
        // A bank member is always a running filter: `enabled` is the
        // single-estimator switch, not a per-member option.
        if (m.kind == BankKind::QraUkf) {
            m.qp = p.extra[k].qra;
            m.qp.enabled = true;
            qraukf_init(m.qs, m.qp);
            m.qo = QraUkfOutput();
        } else {
            m.ap = p.extra[k].att;
            m.ap.enabled = true;
            att_ukf_init(m.as, m.ap);
            m.ao = AttUkfOutput();
        }
    }
    s.coast = false;
    s.t_since_valid = 1e9;
    s.published = 0;
    for (int k = 0; k <= kMaxBankExtras; ++k) {
        s.steps[k] = 0;
        s.pub_steps[k] = 0;
        s.t_steps = 0;
        s.err_sq[k] = 0.0;
        s.err_max[k] = 0.0;
    }
}

void filter_bank_reset(FilterBankState& s) {
    const FilterBankParams p = s.params;
    filter_bank_init(s, p);
}

FilterBankSelection filter_bank_step(const BankInput& in, FilterBankState& s) {
    FilterBankSelection sel;
    sel.rate_deg = wrap_deg(in.omega_meas.norm());
    sel.t_since_valid = s.t_since_valid;

    // ---- the schedule, on physical variables only -------------------------
    // Data age first (with hysteresis), then the rate band.
    if (in.q_valid || in.q_valid2) s.t_since_valid = 0.0;
    else s.t_since_valid += in.dt;
    if (s.coast) {
        if (s.t_since_valid <= s.params.coast_exit) s.coast = false;
    } else {
        if (s.t_since_valid >= s.params.coast_enter) s.coast = true;
    }
    sel.t_since_valid = s.t_since_valid;
    sel.coast = s.coast;

    const int n_total = s.n_extra + 1;
    int band;
    if (s.params.w_lo > s.params.w_hi) {           // degenerate config: one band
        band = (sel.rate_deg > s.params.w_lo) ? 2 : 0;
    } else {
        band = (sel.rate_deg > s.params.w_hi) ? 2
             : (sel.rate_deg > s.params.w_lo) ? 1
             : 0;
    }
    const int want = s.coast ? resolve(s.params.idx_coast, n_total, 3)
                             : (band == 2 ? resolve(s.params.idx_high, n_total, 2)
                                : band == 1 ? resolve(s.params.idx_mid, n_total, 1)
                                            : resolve(s.params.idx_low, n_total, 0));

    // ---- step every member on the same stream ----------------------------
    for (int k = 0; k < s.n_extra; ++k) step_member(s.extra[k], in);

    s.t_steps++;
    sel.previous = s.published;
    sel.changed = (want != s.published);
    s.published = want;
    sel.published = s.published;
    return sel;
}

namespace {

// member 0's description, from whichever kind the caller is running
inline Vec4 prim_q(const FilterBankPrimary& p) {
    if (p.kind == 1) return p.att ? p.att->q : Vec4(0, 0, 0, 1);
    return p.qra ? p.qra->q : Vec4(0, 0, 0, 1);
}
inline Vec3 prim_bias(const FilterBankPrimary& p) {
    if (p.kind == 1) return p.att ? p.att->bias : Vec3::Zero();
    return p.qra ? p.qra->bias : Vec3::Zero();
}
inline Vec3 prim_omega(const FilterBankPrimary& p) {
    if (p.kind == 1) return p.att_out ? p.att_out->omega_hat : Vec3::Zero();
    return p.qra_out ? p.qra_out->omega_hat : Vec3::Zero();
}
inline bool prim_init(const FilterBankPrimary& p) {
    if (p.kind == 1) return p.att ? p.att->initialized : false;
    return p.qra ? p.qra->initialized : false;
}

} // namespace

void filter_bank_run(const BankInput& in, FilterBankState& s,
                     const FilterBankPrimary& prim,
                     Vec4* pub_q, Vec3* pub_bias, Vec3* pub_omega,
                     bool* pub_init) {
    // One filter: the published estimate is the primary, unchanged.
    if (s.n_extra <= 0) {
        s.t_since_valid = (in.q_valid || in.q_valid2) ? 0.0 : s.t_since_valid + in.dt;
        if (pub_q) *pub_q = prim_q(prim);
        if (pub_bias) *pub_bias = prim_bias(prim);
        if (pub_omega) *pub_omega = prim_omega(prim);
        if (pub_init) *pub_init = prim_init(prim);
        s.published = 0;
        return;
    }

    const FilterBankSelection sel = filter_bank_step(in, s);

    // Hand over only into a member that is not initialised yet: a cold start
    // inherits the leader's attitude instead of re-acquiring for t_acq.  A
    // warm member keeps its own state -- copying into it would let a diverged
    // member poison a good one.
    const bool warm = filter_bank_member_initialized(s, sel.published, prim_init(prim));
    if (sel.changed && s.params.handover_copy && !warm) {
        Vec4 q = prim_q(prim);
        Vec3 b = prim_bias(prim);
        filter_bank_handover(s, sel.previous, sel.published, &q, &b,
                             (prim.kind == 2) ? prim.qra : nullptr,
                             (prim.kind == 1) ? prim.att : nullptr);
    }

    const Vec4 m0q = prim_q(prim);
    const Vec3 m0b = prim_bias(prim);
    const bool m0i = prim_init(prim);
    if (pub_q) *pub_q = filter_bank_member_q(s, sel.published, m0q);
    if (pub_bias) *pub_bias = filter_bank_member_bias(s, sel.published, m0b);
    if (pub_omega) *pub_omega = filter_bank_member_omega(s, sel.published, prim_omega(prim));
    if (pub_init) *pub_init = filter_bank_member_initialized(s, sel.published, m0i);
    if (sel.published >= 0 && sel.published < 1 + kMaxBankExtras)
        s.pub_steps[sel.published]++;
}

void filter_bank_handover(FilterBankState& s, int from, int to,
                          Vec4* primary_q, Vec3* primary_bias,
                          QraUkfState* primary_qra, AttUkfState* primary_att) {
    if (from == to) return;
    // Source description.  QRAUKF carries a 12x12 covariance (the leading 9x9
    // for one head) and one tracker bias per head; AttUkf carries a 6x6 one.
    // A handover between different kinds copies the physical estimate (q, bias)
    // and leaves the target's covariance at its initial value: a 6-state
    // covariance is not a 9/12-state covariance and padding it would invent
    // information.
    Vec4 q = Vec4(0, 0, 0, 1);
    Vec3 b = Vec3::Zero();
    Vec3 st[kMaxStHeads] = {Vec3::Zero(), Vec3::Zero()};
    QraUkfMat P = QraUkfMat::Zero();
    bool init = false;
    bool src_qra = false;
    if (from == 0) {
        if (primary_q) q = *primary_q;
        if (primary_bias) b = *primary_bias;
        init = true;
        if (primary_qra) {
            src_qra = true;
            st[0] = primary_qra->st_bias[0];
            st[1] = primary_qra->st_bias[1];
            P = primary_qra->P;
            init = primary_qra->initialized;
        } else if (primary_att) {
            P.topLeftCorner<6, 6>() = primary_att->P;
            init = primary_att->initialized;
        } else {
            P.topLeftCorner<6, 6>() =
                1e-8 * Eigen::Matrix<double, 6, 6>::Identity();
        }
    } else {
        BankMemberState& m = s.extra[from - 1];
        if (m.kind == BankKind::QraUkf) {
            q = m.qs.q;  b = m.qs.bias;
            st[0] = m.qs.st_bias[0];
            st[1] = m.qs.st_bias[1];
            init = m.qs.initialized;  src_qra = true;
            P = m.qs.P;
        } else {
            q = m.as.q;  b = m.as.bias;  init = m.as.initialized;
            P.topLeftCorner<6, 6>() = m.as.P;
        }
    }
    if (!init) return;   // nothing worth copying: the target will initialise

    // Target write.
    if (to == 0) {
        if (primary_q) *primary_q = q;
        if (primary_bias) *primary_bias = b;
        if (primary_qra) {
            primary_qra->q = q;
            primary_qra->bias = b;
            if (src_qra) {
                primary_qra->st_bias[0] = st[0];
                primary_qra->st_bias[1] = st[1];
            }
            primary_qra->P = P;
            primary_qra->initialized = true;
        } else if (primary_att) {
            primary_att->q = q;
            primary_att->bias = b;
            if (!src_qra) primary_att->P = P.topLeftCorner<6, 6>();
            primary_att->initialized = true;
        }
    } else {
        BankMemberState& m = s.extra[to - 1];
        if (m.kind == BankKind::QraUkf) {
            m.qs.q = q;  m.qs.bias = b;  m.qs.initialized = true;
            if (src_qra) {
                m.qs.st_bias[0] = st[0];
                m.qs.st_bias[1] = st[1];
            }
            m.qs.P = P;
        } else {
            m.as.q = q;  m.as.bias = b;  m.as.initialized = true;
            if (!src_qra) m.as.P = P.topLeftCorner<6, 6>();
        }
    }
}

void filter_bank_track_error(FilterBankState& s, int member,
                             const Vec4& q_hat, const Vec4& q_true) {
    if (member < 0 || member > kMaxBankExtras) return;
    const Vec4 a = quat_normalize(q_hat);
    const Vec4 b = quat_normalize(q_true);
    // angle of the relative rotation (robust at 1)
    const double w = std::fabs(a[3]*b[3] + a[0]*b[0] + a[1]*b[1] + a[2]*b[2]);
    Vec3 v(a[3]*b[0] - b[3]*a[0] - (a[1]*b[2] - a[2]*b[1]),
           a[3]*b[1] - b[3]*a[1] - (a[2]*b[0] - a[0]*b[2]),
           a[3]*b[2] - b[3]*a[2] - (a[0]*b[1] - a[1]*b[0]));
    const double ang = 2.0 * std::atan2(v.norm(), w);
    s.steps[member]++;
    s.err_sq[member] += ang * ang;
    if (ang > s.err_max[member]) s.err_max[member] = ang;
}

Vec4 filter_bank_member_q(const FilterBankState& s, int k, const Vec4& primary_q) {
    if (k == 0) return primary_q;
    if (k < 1 || k > s.n_extra) return Vec4(0, 0, 0, 1);
    const BankMemberState& m = s.extra[k - 1];
    return (m.kind == BankKind::QraUkf) ? m.qs.q : m.as.q;
}

Vec3 filter_bank_member_bias(const FilterBankState& s, int k,
                             const Vec3& primary_bias) {
    if (k == 0) return primary_bias;
    if (k < 1 || k > s.n_extra) return Vec3::Zero();
    const BankMemberState& m = s.extra[k - 1];
    return (m.kind == BankKind::QraUkf) ? m.qs.bias : m.as.bias;
}

Vec3 filter_bank_member_omega(const FilterBankState& s, int k,
                              const Vec3& primary_omega) {
    if (k == 0) return primary_omega;
    if (k < 1 || k > s.n_extra) return primary_omega;
    const BankMemberState& m = s.extra[k - 1];
    return (m.kind == BankKind::QraUkf) ? m.qo.omega_hat : m.ao.omega_hat;
}

bool filter_bank_member_initialized(const FilterBankState& s, int k,
                                    bool primary_init) {
    if (k == 0) return primary_init;
    if (k < 1 || k > s.n_extra) return false;
    const BankMemberState& m = s.extra[k - 1];
    return (m.kind == BankKind::QraUkf) ? m.qs.initialized : m.as.initialized;
}

} // namespace sad