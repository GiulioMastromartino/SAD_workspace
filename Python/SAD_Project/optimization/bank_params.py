"""Attitude filter bank as an optimiser free vector (Lab 2 Task 6 pattern).

The bank is a set of filters plus a *schedule* that picks one from two physical
variables: the measured body rate and the age of the last fused frame.  Nothing
in it is hand-picked, so a mission that changes its detumble or slew rate falls
into the right member automatically -- and every number below is a CMA-ES
parameter, exactly like the switch distances r_sw of the multi-controller.

    names/bounds/defaults = space(n_total)
        m{k}_gamma, m{k}_alpha, m{k}_q_obs, m{k}_q_gyro, m{k}_q_bias,
        m{k}_rho, m{k}_delta          for k = 0 .. n_total-1
        w_lo, w_hi                    the schedule's rate bands [deg/s]
        coast_enter, coast_exit       the data-age gate [s]

    apply(bp, theta, n_total)         writes the vector into a BatchParams

Member 0 is the run's primary filter (bp.qraukf_*), members 1..3 are
bp.bank1..3.  The bands default to the star tracker's own: full performance
below w_lo (0.5 deg/s), blind above w_hi (3 deg/s), so they follow the sensor
specification rather than the mission profile.
"""
import numpy as np

MEMBER_KEYS = ('gamma', 'alpha', 'q_obs', 'q_gyro', 'q_bias', 'rho', 'delta')

# The schedule: physical ranges, not mission phases.
SCHEDULE_NAMES = ['w_lo', 'w_hi', 'coast_enter', 'coast_exit']
SCHEDULE_BOUNDS = [
    (0.05, 5.0),     # w_lo: full tracker performance [deg/s]
    (0.5, 60.0),     # w_hi: tracker blind above [deg/s]
    (0.10, 10.0),    # coast_enter: age of the last frame [s]
    (0.02, 5.0),     # coast_exit: hysteresis [s]
]
SCHEDULE_DEFAULTS = [0.5, 3.0, 0.5, 0.2]

MAX_MEMBERS = 4


def space(n_total=MAX_MEMBERS):
    """(names, bounds, defaults) of a bank of ``n_total`` filters."""
    from SAD_Project.optimization import qraukf_params as QP
    base_names, base_bounds, base_defaults = QP.space('imu')
    idx = [base_names.index(k) for k in MEMBER_KEYS]
    names, bounds, defaults = [], [], []
    for m in range(int(n_total)):
        for k in MEMBER_KEYS:
            i = base_names.index(k)
            names.append('m%d_%s' % (m, k))
            bounds.append(base_bounds[i])
            defaults.append(base_defaults[i])
    names += SCHEDULE_NAMES
    bounds += SCHEDULE_BOUNDS
    defaults += SCHEDULE_DEFAULTS
    del idx
    return names, bounds, defaults


def apply(bp, theta, n_total=MAX_MEMBERS):
    """Write a bank parameter vector into a sad_py.BatchParams."""
    names, _, _ = space(n_total)
    p = dict(zip(names, [float(x) for x in theta]))
    n_total = int(n_total)
    bp.est_bank_n = n_total

    # member 0 is the primary (the existing qraukf_* fields)
    bp.qraukf_alpha = p['m0_alpha']
    bp.qraukf_gamma = p['m0_gamma']
    bp.qraukf_q_obs = p['m0_q_obs']
    bp.qraukf_q_gyro = p['m0_q_gyro']
    bp.qraukf_q_bias = p['m0_q_bias']
    bp.qraukf_rho = p['m0_rho']
    bp.qraukf_huber_delta = p['m0_delta']

    members = (bp.bank1, bp.bank2, bp.bank3)
    for m in range(1, min(n_total, MAX_MEMBERS)):
        bm = members[m - 1]
        bm.kind = 2                       # QRAUKF
        bm.alpha = p['m%d_alpha' % m]
        bm.gamma = p['m%d_gamma' % m]
        bm.q_obs = p['m%d_q_obs' % m]
        bm.q_gyro = p['m%d_q_gyro' % m]
        bm.q_bias = p['m%d_q_bias' % m]
        bm.rho = p['m%d_rho' % m]
        bm.delta = p['m%d_delta' % m]
        bm.gate_sigma = 5.0
        bm.rate_source = 0                # IMU

    bp.bank_w_lo = p['w_lo']
    bp.bank_w_hi = p['w_hi']
    bp.bank_coast_enter = p['coast_enter']
    bp.bank_coast_exit = p['coast_exit']
    bp.bank_handover = True
    return bp


def report(res, n_total=MAX_MEMBERS, N=None):
    """One line per member from a run_mission_batch result."""
    rms = np.asarray(res['bank_rms'], float).reshape(-1, MAX_MEMBERS)
    mx = np.asarray(res['bank_max'], float).reshape(-1, MAX_MEMBERS)
    pub = np.asarray(res['bank_pub'], float).reshape(-1, MAX_MEMBERS)
    out = []
    for k in range(int(n_total)):
        out.append('member %d: rms %8.4f deg  max %8.4f  published %5.1f%%'
                   % (k, rms[:, k].mean(), mx[:, k].max(), 100.0 * pub[:, k].mean()))
    return '\n'.join(out)