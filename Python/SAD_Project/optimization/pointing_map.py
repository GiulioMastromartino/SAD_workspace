"""Where the payload points, in the plane that makes the error radial.

A ground footprint cannot be read as a pointing map: the ground distance for a
given angle is theta * R / cos(i), and cos(i) changes about threefold across a
pass, so a small error can land far from the target (exactly the confusion this
plot had).  This figure therefore plots the error in the **sky plane**: the
boresight offset from the line of sight, decomposed along the target's apparent
motion (u1) and across it (u2), in arcsec.  The distance from the origin *is* the
pointing angle, so the map is radially monotone by construction.

Per pass (rows) and per configuration (columns); colour is time since the pass
began, so the sweep of the pass is still visible.

    python -m SAD_Project.optimization.pointing_map --runs 6
    # truth-free maneuver, gauge vs absolute per-head bias, one 2x2 figure
    python -m SAD_Project.optimization.pointing_map --runs 6 --maneuver-t0 600 \
        --imu-model 2 --maneuver-only
"""
import argparse
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'python'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'Python'))

import SAD_Project.optimization.bank_optimizer as B
import SAD_Project.optimization.bank_params as BP
import SAD_Project.core.config as C
import sad_py
from SAD_Project.optimization.objective import build_batch_params
from SAD_Project.optimization.params import DEFAULTS as MISSION_DEFAULTS
from SAD_Project.optimization.qraukf_optimizer import apply_theta
from SAD_Project.optimization.qraukf_params import space as qraukf_space

HYBRID_FF_VECTOR = os.path.join(os.path.dirname(__file__), '..',
                               'results_opt',
                               'qraukf_result_hybrid_ff_v2.json')
_HYBRID_FF_META = None

A_E = 6378137.0
F_E = 1.0 / 298.257223563
B_E = A_E * (1.0 - F_E)
E2 = 1.0 - (B_E * B_E) / (A_E * A_E)
OMEGA_E = 7.2921159e-5
AS = 206264.806


def target_ecef():
    lat = np.radians(C.EARTH_TARGET_LAT_DEG)
    lon = np.radians(C.EARTH_TARGET_LON_DEG)
    Nn = A_E / np.sqrt(1.0 - E2 * np.sin(lat) ** 2)
    return np.array([Nn * np.cos(lat) * np.cos(lon),
                     Nn * np.cos(lat) * np.sin(lon),
                     Nn * (1.0 - E2) * np.sin(lat)])


TGT = target_ecef()


def target_elevation_deg(t, r_eci):
    """Spacecraft elevation above the target's local horizon [deg]."""
    lat = np.radians(float(C.EARTH_TARGET_LAT_DEG))
    lon = np.radians(float(C.EARTH_TARGET_LON_DEG))
    n0 = np.array([np.cos(lat) * np.cos(lon),
                   np.cos(lat) * np.sin(lon), np.sin(lat)])
    th = OMEGA_E * float(t)
    ct, st = np.cos(th), np.sin(th)
    R = np.array([[ct, -st, 0.0], [st, ct, 0.0], [0.0, 0.0, 1.0]])
    p = R @ TGT
    up = R @ n0
    d = np.asarray(r_eci, float) - p
    return float(np.degrees(np.arcsin(np.clip(
        np.dot(d / max(np.linalg.norm(d), 1e-9), up), -1.0, 1.0))))


def body_x(q):
    x, y, z, w = np.array(q, float) / np.linalg.norm(q)
    return np.array([1 - 2 * (y * y + z * z), 2 * (x * y + z * w), 2 * (x * z - y * w)])


# Filter head count for the fused case: 1 = the single-bias-state (9-state)
# budget the report has always shown, 2 = the per-head (12-state) design point.
NST = 1
# The controller hand-off.  The estimate aligns with the control epoch, so
# the one-step q_hat prediction is a lead unless the reference is led too
# (R_ADAPT_PROPOSAL 8.10/8.11).  Never rely on the batch default: it is
# explicit here and printed on every figure.
CTRL_PREDICT = False
# Roll-avoidance override (None/False = the scenario default).
ROLL = dict(avoid=False, max_deg=None, rate=None)
# Output suffix, so a variant (e.g. the roll study) does not overwrite the
# approved base figures.
SUFFIX = ''
ROLL_LABEL = ''
# Calibration truth seed: the ideal calibration at the first block end.
CAL_T = 0.0
CAL_T2 = 0.0
CAL_LABEL = ''
# Truth-free calibration maneuver: 0 = off; otherwise the block start [s].
# A second block can be scheduled at MANEUVER_T2 (e.g. 6840 = pre-pass-2).
MANEUVER_T0 = 0.0
MANEUVER_T2 = 0.0
MANEUVER_LABEL = ''
# Per-head gauge override: None = the scenario default (production gauge on),
# True = disable the gauge (keep the absolute per-head bias).
GAUGE_DISABLE = None
GAUGE_LABEL = ''
# Mission IMU model: 0 = default, 1 = Safran, 2 = DMU41-02.
IMU_MODEL = 0
IMU_LABEL = ''


def _hybrid_ff_meta():
    """(theta, torque_scale) of the hybrid-FF v2 result."""
    global _HYBRID_FF_META
    if _HYBRID_FF_META is None:
        d = json.load(open(HYBRID_FF_VECTOR))
        names, _, _ = qraukf_space('hybrid_ff')
        theta = np.array([float(d['params'][n]) for n in names], float)
        scale = float(d.get('torque_scale', 1.0))
        _HYBRID_FF_META = (theta, scale)
    return _HYBRID_FF_META


def _hybrid_ff_theta():
    return _hybrid_ff_meta()[0]


def run(th, dt, seed, ctrl_est, two=False, imu=None, maneuver_t0=None,
        maneuver_t2=None, gauge=None, roll=False, variant='imu',
        torque_scale=None, torque_lead=None, error_mode=0, lab10=False,
        bank2=False, row_theta=None, ctrl_est_rate=False,
        outer_gain=None, prediction_s=None, pass2_weight=None):
    if row_theta is not None:
        th = row_theta
    if variant == 'hybrid_ff':
        # Hybrid-FF v2: the current IMU member-0 q-vector plus the scalar
        # commanded-torque midpoint scale.  Build it at the current roll /
        # two-head / catalogue point, so the only difference from the IMU arm
        # is the feedforward term.
        bp, _ = build_batch_params(np.array(MISSION_DEFAULTS, float),
                                   disperse=True, timing=False, estimator=True)
        theta_ff, scale_ff = _hybrid_ff_meta()
        apply_theta(bp, theta_ff, 'hybrid_ff', ctrl_use_est=ctrl_est)
        # Match the IMU arm's control hand-off.  apply_theta() enables the
        # "proper" LQG ordering for closed-loop tuning; at this hand-off it
        # adds a one-step lead and costs ~140 arcsec of pointing (the filter
        # error itself is unchanged).  The production IMU figure does not use
        # it, so neither can the estimator comparison.
        bp.lqg_ordering = False
        bp.qraukf_torque_scale = (float(scale_ff) if torque_scale is None
                                   else float(torque_scale))
        bp.qraukf_torque_lead = (0.0 if torque_lead is None
                                 else float(torque_lead))
        bp.star_tracker_model = 2
        bp.st_mount_cant_deg = 53.5
        bp.st_mount_azim_deg = 145.0
        bp.st_secondary = 2
        bp.st2_mount_cant_deg = 100.0
        bp.st2_mount_azim_deg = 180.0
    else:
        bp = B._bp(th, 4, True)
    bp.track_dt = float(dt)
    bp.ctrl_use_est = bool(ctrl_est)
    bp.ctrl_predict = bool(CTRL_PREDICT)
    bp.imu_model = int(IMU_MODEL if imu is None else imu)
    bp.point_error_mode = int(error_mode)
    bp.ctrl_use_est_rate = bool(ctrl_est) and bool(ctrl_est_rate)
    if outer_gain is not None:
        bp.ground_outer_gain = float(outer_gain)
    if prediction_s is not None:
        bp.ground_prediction_s = float(prediction_s)
    if pass2_weight is not None:
        bp.ground_pass2_weight = float(pass2_weight)
    bp.point_ground_cone_deg = float(getattr(C, 'EARTH_POINT_CONE_DEG', 1.0))
    if CAL_T > 0.0:
        bp.qraukf_seed_truth_t_s = float(CAL_T)
        bp.qraukf_disable_gauge = True
    if CAL_T2 > 0.0:
        bp.qraukf_seed_truth_t2_s = float(CAL_T2)
    if gauge is not None:
        bp.qraukf_disable_gauge = bool(gauge)
    elif GAUGE_DISABLE is not None:
        bp.qraukf_disable_gauge = bool(GAUGE_DISABLE)
    if maneuver_t0 is not None:
        bp.maneuver_t0_s = float(maneuver_t0)
    elif MANEUVER_T0 > 0.0:
        bp.maneuver_t0_s = float(MANEUVER_T0)
    if maneuver_t2 is not None:
        bp.maneuver_t2_s = float(maneuver_t2)
    elif MANEUVER_T2 > 0.0:
        bp.maneuver_t2_s = float(MANEUVER_T2)
    if roll:
        bp.point_roll_avoid = True
        bp.point_roll_max_deg = 90.0
        bp.point_roll_rate_deg_s = 2.0
    if ROLL['avoid']:
        bp.point_roll_avoid = True
        if ROLL['max_deg'] is not None:
            bp.point_roll_max_deg = float(ROLL['max_deg'])
        if ROLL['rate'] is not None:
            bp.point_roll_rate_deg_s = float(ROLL['rate'])
    if two:
        bp.st_secondary = 2
        bp.st2_mount_cant_deg = 100.0
        bp.st2_mount_azim_deg = 180.0
        bp.qraukf_n_st_heads = int(NST)
    if lab10:
        bp.lab10_detumble = True
        bp.lab10_pointing = True
    if bank2:
        from SAD_Project.diagnostics.mc_bank2 import select_low_and_coast
        select_low_and_coast(bp)
        bp.qraukf_skip_zero_predict = True
    bp.record_history = True
    r = sad_py.run_mission_batch(1, seed, bp)
    t = np.array(r['hist_t'])
    q = np.array(r['hist_q']).reshape(len(t), 4)
    rv = np.array(r['hist_r']).reshape(len(t), 3)
    ang = np.array(r['hist_point_raw_ang_deg'], float)
    vis = np.array(r['hist_point_vis'], float) > 0.5
    keep = vis & (ang <= float(getattr(C, 'EARTH_POINT_CONE_DEG', 1.0)))
    return t, q, rv, vis, keep


def los_unit(t, rv):
    """Unit line of sight to the WGS84 target, in the inertial frame."""
    th = OMEGA_E * t
    ct, st = np.cos(th), np.sin(th)
    tgt = np.stack([ct * TGT[0] - st * TGT[1],
                    st * TGT[0] + ct * TGT[1],
                    np.full_like(t, TGT[2])], axis=1)
    d = tgt - rv
    return d / np.linalg.norm(d, axis=1)[:, None]


def sky_coords(t, q, rv):
    """(u1, u2) error components in arcsec, plus the total angle."""
    los = los_unit(t, rv)
    dlos = np.gradient(los, t, axis=0)                  # apparent motion of the LOS
    u1 = dlos - los * np.sum(dlos * los, axis=1)[:, None]
    n1 = np.linalg.norm(u1, axis=1)
    good = n1 > 1e-12
    u1[good] /= n1[good][:, None]
    u1[~good] = [1.0, 0.0, 0.0]
    u2 = np.cross(los, u1)
    out1 = np.full(len(t), np.nan)
    out2 = np.full(len(t), np.nan)
    ang = np.full(len(t), np.nan)
    for i in range(len(t)):
        b = body_x(q[i])
        e = b - los[i]
        m = np.linalg.norm(e)
        if m < 1e-15:
            out1[i] = out2[i] = 0.0
            ang[i] = 0.0
            continue
        e /= m
        out1[i] = m * np.dot(e, u1[i]) * AS
        out2[i] = m * np.dot(e, u2[i]) * AS
        ang[i] = np.degrees(np.arccos(np.clip(np.dot(b, los[i]), -1.0, 1.0))) * 3600.0
    return out1, out2, ang


def passes(t, vis):
    d = np.flatnonzero(np.diff(np.r_[0, vis.astype(np.int8), 0]))
    w = [(int(a), int(b)) for a, b in zip(d[::2], d[1::2]) if b - a > 30]
    lab = np.full(len(t), -1, int)
    if len(w) >= 2:
        mid = 0.5 * (t[w[0][1] - 1] + t[w[1][0]])
        lab[t < mid] = 0
        lab[t >= mid] = 1
    elif w:
        lab[:] = 0
    return lab, w


CASES = [('one head, 0.2 s', dict(dt=0.2, ctrl_est=True)),
         ('two heads (12-state), 0.2 s', dict(dt=0.2, ctrl_est=True, two=True))]


def ellipsoid_hit(r, d):
    r = np.asarray(r, float)
    d = np.asarray(d, float) / np.linalg.norm(d)
    q = np.array([r[0] / A_E, r[1] / A_E, r[2] / B_E])
    w = np.array([d[0] / A_E, d[1] / A_E, d[2] / B_E])
    Aq = float(w @ w); Bq = 2.0 * float(q @ w); Cq = float(q @ q) - 1.0
    disc = Bq * Bq - 4.0 * Aq * Cq
    if disc <= 0.0 or Aq <= 0.0:
        return None
    t = (-Bq - np.sqrt(disc)) / (2.0 * Aq)
    return None if t <= 0.0 else r + t * d


def _normal_ecef(p):
    n = np.array([p[0] / A_E ** 2, p[1] / A_E ** 2, p[2] / B_E ** 2])
    return n / np.linalg.norm(n)


def ground_pointing(t, r_eci, dir_eci, lon_deg=None, lat_deg=None,
                    floor_deg=1.0):
    """WGS84 intercept, per-axis ground error and 2x3 LOS Jacobian.

    Matches the C++ ``sad::ground_pointing_eci``.  ``J`` maps an inertial
    small rotation delta-theta to (cross-LOS, in-plane) ground displacement
    [m/rad].  The 1/sin(elevation) denominator is clipped at ``floor_deg``.
    """
    if lon_deg is None:
        lon_deg = float(C.EARTH_TARGET_LON_DEG)
    if lat_deg is None:
        lat_deg = float(C.EARTH_TARGET_LAT_DEG)
    r = np.asarray(r_eci, float)
    d = np.asarray(dir_eci, float)
    u = d / np.linalg.norm(d)
    th = OMEGA_E * float(t)
    ct, st = np.cos(th), np.sin(th)
    R = np.array([[ct, -st, 0.0], [st, ct, 0.0], [0.0, 0.0, 1.0]])
    Rt = R.T
    lon = np.radians(lon_deg); lat = np.radians(lat_deg)
    target_p = target_ecef()
    target_eci = R @ target_p
    los = target_eci - r
    slant = np.linalg.norm(los)
    if slant <= 1e-9:
        return {'valid': False}
    u_los = los / slant
    hit_ecef = ellipsoid_hit(Rt @ r, Rt @ u)
    if hit_ecef is None:
        return {'valid': False}
    hit_eci = R @ hit_ecef
    n_hit = R @ _normal_ecef(hit_ecef)
    n_tgt = R @ _normal_ecef(target_p)
    e_in = u_los - n_tgt * np.dot(n_tgt, u_los)
    if np.linalg.norm(e_in) < 1e-9:
        seed = np.array([0.0, 0.0, 1.0])
        if abs(np.dot(n_tgt, seed)) > 0.9:
            seed = np.array([1.0, 0.0, 0.0])
        e_in = seed - n_tgt * np.dot(n_tgt, seed)
    e_in = e_in / np.linalg.norm(e_in)
    e_cross = np.cross(n_tgt, e_in)
    e_cross = e_cross / np.linalg.norm(e_cross)
    dvec = hit_eci - target_eci
    rng = np.linalg.norm(hit_eci - r)
    angle = np.arccos(np.clip(np.dot(u, u_los), -1.0, 1.0))
    den = np.dot(n_hit, u)
    if floor_deg > 0.0:
        fl = np.sin(np.radians(floor_deg))
        if abs(den) < fl:
            den = fl if den >= 0.0 else -fl
    J = np.zeros((2, 3))
    if abs(den) > 1e-12:
        for j in range(3):
            ej = np.zeros(3); ej[j] = 1.0
            du = np.cross(ej, u)
            dp = rng * (du - u * (np.dot(n_hit, du) / den))
            J[0, j] = np.dot(dp, e_cross)
            J[1, j] = np.dot(dp, e_in)
    gcross = float(np.dot(dvec, e_cross))
    gin = float(np.dot(dvec, e_in))
    return {
        'valid': True,
        'hit_ecef': hit_ecef,
        'cross_axis_eci': e_cross,
        'inplane_axis_eci': e_in,
        'range_m': float(rng),
        'angle_rad': float(angle),
        'ground_cross_m': gcross,
        'ground_inplane_m': gin,
        'ground_distance_m': float(np.hypot(gcross, gin)),
        'elevation_deg': target_elevation_deg(t, r_eci),
        'J': J,
    }


def task_ground_rotation(J, e_cross_m, e_inplane_m, lambda_rel,
                         k_cross=1.0, k_inplane=1.0):
    """C++-equivalent minimum-norm ground-error rotation command.

    delta_theta = J^T (J J^T + lambda I)^-1 K e, inertial axes, radians.
    """
    J = np.asarray(J, float)
    a = float(J[0] @ J[0]); b = float(J[0] @ J[1]); d = float(J[1] @ J[1])
    reg = max(0.5 * lambda_rel * (a + d), 1e-12)
    A = a + reg; D = d + reg
    det = A * D - b * b
    if abs(det) <= 1e-30:
        return np.zeros(3)
    r0 = k_cross * e_cross_m; r1 = k_inplane * e_inplane_m
    x = (D * r0 - b * r1) / det
    y = (-b * r0 + A * r1) / det
    return J[0] * x + J[1] * y


def geodetic(p):
    x, y, z = p
    lon = np.arctan2(y, x)
    pxy = np.hypot(x, y)
    # e2 = 1 - (b/a)^2; the second eccentricity squared belongs on the
    # z/sin^3 term.  Using e2 there gives a ~42 m latitude error at 34 N.
    e2 = E2
    ep2 = (A_E * A_E - B_E * B_E) / (B_E * B_E)
    th = np.arctan2(z * A_E, pxy * B_E)
    lat = np.arctan2(z + ep2 * B_E * np.sin(th) ** 3,
                     pxy - e2 * A_E * np.cos(th) ** 3)
    return np.degrees(lat), np.degrees(lon)


def enu_km(lat0, lon0, lat, lon):
    sl, cl = np.sin(np.radians(lat0)), np.cos(np.radians(lat0))
    W = np.sqrt(1.0 - E2 * sl * sl)
    M = A_E * (1.0 - E2) / W ** 3
    Nn = A_E / W
    north = np.radians(lat - lat0) * M
    dlon = (lon - lon0 + 180.0) % 360.0 - 180.0
    east = np.radians(dlon) * Nn * cl
    return east / 1e3, north / 1e3


def ground_figure(th, runs, seed, span_km=80.0, p90_only=False, out=None):
    """Same samples, seen where they land: km east/north of the target."""
    import matplotlib
    lat0 = float(C.EARTH_TARGET_LAT_DEG); lon0 = float(C.EARTH_TARGET_LON_DEG)
    fig, axs = plt.subplots(2, 2, figsize=(10.4, 9.8))
    acc = {(pr, col): ([], [], [], []) for pr in range(2) for col in range(2)}
    for k in range(runs):
        for col, (lbl, kw) in enumerate(CASES):
            t, q, rv, vis, keep = run(th, seed=seed + k, **kw)
            lab, wins = passes(t, vis)
            for pr in range(min(2, len(wins))):
                sel = (lab == pr) & keep
                for i in np.flatnonzero(sel):
                    bx = body_x(q[i])
                    p = ellipsoid_hit(rv[i], bx)
                    if p is None:
                        continue
                    # No conditioning filter: pass 1 is intrinsically near-limb
                    # (65-67 deg off nadir), so any incidence cut deletes it.  The
                    # ill-conditioning is real and is stated in the title instead
                    # -- near the limb a 50" error can land 50 km away, which is
                    # what makes the ground map non-radial.
                    th_e = OMEGA_E * t[i]; ct, st = np.cos(th_e), np.sin(th_e)
                    pe = np.array([ct * p[0] + st * p[1], -st * p[0] + ct * p[1], p[2]])
                    la, lo = geodetic(pe)
                    e, n = enu_km(lat0, lon0, la, lo)
                    los = los_unit(np.array([t[i]]), rv[i:i + 1])[0]
                    ang = np.degrees(np.arccos(np.clip(bx @ los, -1.0, 1.0))) * 3600.0
                    acc[(pr, col)][0].append(e); acc[(pr, col)][1].append(n)
                    acc[(pr, col)][2].append(ang); acc[(pr, col)][3].append(rv[i].copy())

    for pr in range(2):
        for col in range(2):
            ax = axs[pr, col]
            e, n, ang, rvec = acc[(pr, col)]
            span = span_km
            if e and p90_only:
                # keep the bulk only: drop the upper decile of the ground radius,
                # which is where the grazing-incidence samples live
                rr = np.hypot(np.array(e), np.array(n))
                keep_p90 = rr <= np.percentile(rr, 90.0)
                e = [v for v, k in zip(e, keep_p90) if k]
                n = [v for v, k in zip(n, keep_p90) if k]
                ang = [v for v, k in zip(ang, keep_p90) if k]
                rvec = [v for v, k in zip(rvec, keep_p90) if k]
            if e:
                rr = np.hypot(np.array(e), np.array(n))
                span = float(np.clip(1.7 * np.percentile(rr, 99.5), 0.4, span_km))
                e = np.array(e); n = np.array(n); ang = np.array(ang)
                sc = ax.scatter(e, n, c=ang, s=4, cmap='viridis', alpha=0.6,
                                linewidths=0,
                                # full range: a percentile-capped norm paints the
                                # high-error tail with the *low* colour, which is
                                # what made the pass-edge arms look like good
                                # pointing
                                norm=matplotlib.colors.LogNorm(
                                    vmin=max(1.0, ang.min()),
                                    vmax=max(2.0, ang.max())))
                fig.colorbar(sc, ax=ax, pad=0.015, fraction=0.045,
                             label='pointing error [arcsec]')
                r_sc = np.mean(np.array(rvec), axis=0)
                los0 = los_unit(np.array([0.0]), r_sc)[0]
                decade = 10.0 ** np.floor(np.log10(max(span / 6.0, 0.1)))
                ring_set = [decade, 2 * decade, 5 * decade]
                for r_km in ring_set:
                    ax.add_patch(plt.Circle((0, 0), r_km, fill=False, lw=0.8,
                                            ls='--', color='#777777'))
                    aa = []
                    for az in np.linspace(0, 2 * np.pi, 16, endpoint=False):
                        lat_p = lat0 + np.degrees(r_km * np.sin(az) * 1e3 /
                                                  (A_E * np.pi / 180))
                        lon_p = lon0 + np.degrees(r_km * np.cos(az) * 1e3 /
                                                  (A_E * np.cos(np.radians(lat0)) *
                                                   np.pi / 180))
                        sl, cl = np.sin(np.radians(lat_p)), np.cos(np.radians(lat_p))
                        Nn = A_E / np.sqrt(1.0 - E2 * sl * sl)
                        pp = np.array([Nn * cl * np.cos(np.radians(lon_p)),
                                       Nn * cl * np.sin(np.radians(lon_p)),
                                       Nn * (1.0 - E2) * sl])
                        los_p = pp - r_sc
                        los_p /= np.linalg.norm(los_p)
                        aa.append(np.degrees(np.arccos(np.clip(los0 @ los_p, -1, 1))) * 3600)
                    aa = np.array(aa)
                    ax.annotate('%g km = %.0f-%.0f"' % (r_km, aa.min(), aa.max()),
                                (r_km * 0.70, -r_km * 0.70), fontsize=7,
                                color='#666666', rotation=-45, ha='center', va='top',
                                bbox=dict(fc='white', ec='none', alpha=0.7, pad=0.8))
                ax.annotate('centroid (%+.1f, %+.1f) km\nr68 %.1f km   p50 %.0f"'
                            % (np.median(e), np.median(n),
                               np.percentile(np.hypot(e, n), 68.3), np.median(ang)),
                            (0.02, 0.02), xycoords='axes fraction', fontsize=7.5,
                            va='bottom',
                            bbox=dict(fc='white', ec='none', alpha=0.85, pad=2))
            ax.plot(0, 0, marker='+', ms=13, mew=1.8, color='k', zorder=5)
            ax.set_aspect('equal', adjustable='box')
            ax.set_xlim(-span, span); ax.set_ylim(-span, span)
            ax.grid(alpha=0.22)
            ax.set_title('%s — pass %d' % (CASES[col][0], pr + 1), fontsize=10)
            if pr == 1:
                ax.set_xlabel('east of target [km]')
            if col == 0:
                ax.set_ylabel('north of target [km]')
    if p90_only:
        fig.suptitle('Ground offset from the target, bulk only (upper decile of the '
                     'radius removed)\n%d runs — this is the well-conditioned part: '
                     'radius tracks the angle' % runs, fontsize=11.5)
    else:
        fig.suptitle('The same samples where they land: ground offset from the target\n'
                     '%d runs — near-limb rays are ill-conditioned (a 50" error can '
                     'land 50 km out), so radius is not proportional to angle here'
                     % runs, fontsize=11.5)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    if out is None:
        out = os.path.join(os.path.dirname(__file__), '..', 'results_opt',
                           'fig_pointing_map_ground%s.png' % SUFFIX)
    fig.text(0.01, 0.005, 'hand-off: ctrl_predict=%s%s%s%s%s%s'
             % (CTRL_PREDICT, ROLL_LABEL, CAL_LABEL, IMU_LABEL,
                MANEUVER_LABEL, GAUGE_LABEL), fontsize=8)
    fig.savefig(out, dpi=150, bbox_inches='tight')
    print('wrote %s' % out)


def ground_log_figure(th, runs, seed):
    """Ground offset on a LOG radial axis: 1 m, 10 m, 100 m, 1 km, 10 km, 100 km.

    rho = log10(r / 1 m), so every decade is the same width and the whole span of
    the data -- metres near the target to tens of km at the limb -- fits in one
    panel.  (The earlier version of this function mixed the ring value in km with
    a coordinate in log-km; the rings came out at negative radius and the panels
    were unreadable.  This one is in metres throughout.)
    """
    lat0 = float(C.EARTH_TARGET_LAT_DEG); lon0 = float(C.EARTH_TARGET_LON_DEG)
    rings = [(1.0, '1 m'), (10.0, '10 m'), (100.0, '100 m'),
             (1e3, '1 km'), (1e4, '10 km'), (1e5, '100 km')]
    fig, axs = plt.subplots(2, 2, figsize=(10.4, 9.8))
    acc = {(pr, col): ([], [], []) for pr in range(2) for col in range(2)}
    for k in range(runs):
        for col, (lbl, kw) in enumerate(CASES):
            t, q, rv, vis, keep = run(th, seed=seed + k, **kw)
            lab, wins = passes(t, vis)
            for pr in range(min(2, len(wins))):
                for i in np.flatnonzero((lab == pr) & keep):
                    # KPI validity: below-horizon samples hit the near-side
                    # Earth, not the target; ray misses are also excluded.
                    if target_elevation_deg(t[i], rv[i]) <= 0.0:
                        continue
                    bx = body_x(q[i])
                    p = ellipsoid_hit(rv[i], bx)
                    if p is None:
                        continue
                    th_e = OMEGA_E * t[i]; ct, st = np.cos(th_e), np.sin(th_e)
                    pe = np.array([ct * p[0] + st * p[1], -st * p[0] + ct * p[1], p[2]])
                    la, lo = geodetic(pe)
                    e, n = enu_km(lat0, lon0, la, lo)          # km
                    los = los_unit(np.array([t[i]]), rv[i:i + 1])[0]
                    ang = np.degrees(np.arccos(np.clip(bx @ los, -1.0, 1.0))) * 3600.0
                    acc[(pr, col)][0].append(np.hypot(e, n) * 1e3)   # metres
                    acc[(pr, col)][1].append(np.arctan2(n, e))
                    acc[(pr, col)][2].append(ang)

    for pr in range(2):
        for col in range(2):
            ax = axs[pr, col]
            r, az, ang = acc[(pr, col)]
            if r:
                r = np.maximum(np.array(r), 1.0)        # metres, floor at 1 m
                az = np.array(az); ang = np.array(ang)
                rho = np.log10(r)                       # 1 m -> 0, 10 m -> 1, ...
                sc = ax.scatter(rho * np.cos(az), rho * np.sin(az), c=ang, s=4,
                                cmap='viridis', alpha=0.55, linewidths=0,
                                norm=matplotlib.colors.LogNorm(vmin=max(1.0, ang.min()),
                                                               vmax=max(2.0, ang.max())))
                fig.colorbar(sc, ax=ax, pad=0.015, fraction=0.045,
                             label='pointing error [arcsec]')
                for r_m, txt in rings:
                    rr = np.log10(r_m)
                    ax.add_patch(plt.Circle((0, 0), rr, fill=False, lw=0.8, ls='--',
                                            color='#888888'))
                    ax.annotate(txt, (rr * 0.71, -rr * 0.71), fontsize=7.5,
                                color='#555555', rotation=-45, ha='center', va='top',
                                bbox=dict(fc='white', ec='none', alpha=0.75, pad=0.8))
                ax.annotate('p50 %.0f"  gp50 %.0f m  r68 %.0f m  r95 %.0f m'
                            % (np.median(ang), np.median(r),
                               np.percentile(r, 68.3),
                               np.percentile(r, 95.5)),
                            (0.02, 0.02), xycoords='axes fraction', fontsize=7.5,
                            va='bottom',
                            bbox=dict(fc='white', ec='none', alpha=0.85, pad=2))
                lim = min(5.4, max(2.5, np.log10(np.percentile(r, 99.5)) + 0.4))
            else:
                lim = 5.0
            ax.plot(0, 0, marker='+', ms=13, mew=1.8, color='k', zorder=5)
            ax.set_aspect('equal', adjustable='box')
            ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
            ax.grid(alpha=0.18)
            ax.set_title('%s — pass %d' % (CASES[col][0], pr + 1), fontsize=10)
            if pr == 1:
                ax.set_xlabel('log radius, east positive')
            if col == 0:
                ax.set_ylabel('log radius, north positive')
            ax.annotate('each ring is one decade', (0.98, 0.02),
                        xycoords='axes fraction', fontsize=7, ha='right',
                        va='bottom', color='#777777')
    fig.suptitle('Ground offset from the target, LOG radial axis\n'
                 '%d runs — rings at 1 m, 10 m, 100 m, 1 km, 10 km, 100 km; '
                 'colour is the measured angle' % runs, fontsize=11.5)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    out = os.path.join(os.path.dirname(__file__), '..', 'results_opt',
                       'fig_pointing_map_ground_log%s.png' % SUFFIX)
    fig.text(0.01, 0.005, 'hand-off: ctrl_predict=%s%s%s%s%s%s'
             % (CTRL_PREDICT, ROLL_LABEL, CAL_LABEL, IMU_LABEL,
                MANEUVER_LABEL, GAUGE_LABEL), fontsize=8)
    fig.savefig(out, dpi=150, bbox_inches='tight')
    print('wrote %s' % out)


def _ground_log_rows(th, runs, seed, rows, title, footnote, out):
    """2x2 ground-log map for two rows of run configurations.

    ``rows`` is exactly two ``(label, kwargs)`` entries; the kwargs are passed
    to :func:`run`.  Columns are the two ground passes; every panel carries
    p50 and r68/r95, and the rings are decades of ground radius.
    """
    lat0 = float(C.EARTH_TARGET_LAT_DEG); lon0 = float(C.EARTH_TARGET_LON_DEG)
    rings = [(1.0, '1 m'), (10.0, '10 m'), (100.0, '100 m'),
             (1e3, '1 km'), (1e4, '10 km'), (1e5, '100 km')]
    fig, axs = plt.subplots(2, 2, figsize=(10.4, 9.8))
    acc = {(row, pr): ([], [], []) for row in range(2) for pr in range(2)}
    for k in range(runs):
        for row, (label, kw) in enumerate(rows):
            t, q, rv, vis, keep = run(th, seed=seed + k, **kw)
            lab, wins = passes(t, vis)
            for pr in range(min(2, len(wins))):
                for i in np.flatnonzero((lab == pr) & keep):
                    bx = body_x(q[i])
                    p = ellipsoid_hit(rv[i], bx)
                    if p is None:
                        continue
                    th_e = OMEGA_E * t[i]; ct, st = np.cos(th_e), np.sin(th_e)
                    pe = np.array([ct * p[0] + st * p[1],
                                   -st * p[0] + ct * p[1], p[2]])
                    la, lo = geodetic(pe)
                    e, n = enu_km(lat0, lon0, la, lo)
                    los = los_unit(np.array([t[i]]), rv[i:i + 1])[0]
                    ang = np.degrees(np.arccos(np.clip(bx @ los, -1.0, 1.0))) * 3600.0
                    acc[(row, pr)][0].append(np.hypot(e, n) * 1e3)
                    acc[(row, pr)][1].append(np.arctan2(n, e))
                    acc[(row, pr)][2].append(ang)

    for row in range(2):
        for pr in range(2):
            ax = axs[row, pr]
            r, az, ang = acc[(row, pr)]
            if r:
                r = np.maximum(np.array(r), 1.0)
                az = np.array(az); ang = np.array(ang)
                sc = ax.scatter(np.log10(r) * np.cos(az),
                                np.log10(r) * np.sin(az), c=ang, s=4,
                                cmap='viridis', alpha=0.55, linewidths=0,
                                norm=matplotlib.colors.LogNorm(
                                    vmin=max(1.0, ang.min()),
                                    vmax=max(2.0, ang.max())))
                fig.colorbar(sc, ax=ax, pad=0.015, fraction=0.045,
                             label='pointing error [arcsec]')
                for r_m, txt in rings:
                    rr = np.log10(r_m)
                    ax.add_patch(plt.Circle((0, 0), rr, fill=False, lw=0.8,
                                            ls='--', color='#888888'))
                    ax.annotate(txt, (rr * 0.71, -rr * 0.71), fontsize=7.5,
                                color='#555555', rotation=-45, ha='center',
                                va='top',
                                bbox=dict(fc='white', ec='none', alpha=0.75,
                                          pad=0.8))
                ax.annotate('p50 %.0f"  gp50 %.0f m  r68 %.0f m  r95 %.0f m'
                            % (np.median(ang), np.median(r),
                               np.percentile(r, 68.3),
                               np.percentile(r, 95.5)),
                            (0.02, 0.02), xycoords='axes fraction',
                            fontsize=7.5, va='bottom',
                            bbox=dict(fc='white', ec='none', alpha=0.85, pad=2))
                lim = min(5.4, max(2.5, np.log10(np.percentile(r, 99.5)) + 0.4))
            else:
                lim = 5.0
            ax.plot(0, 0, marker='+', ms=13, mew=1.8, color='k', zorder=5)
            ax.set_aspect('equal', adjustable='box')
            ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
            ax.grid(alpha=0.18)
            ax.set_title('%s — pass %d' % (rows[row][0], pr + 1), fontsize=10)
            if pr == 1:
                ax.set_xlabel('log radius, east positive')
            if row == 1:
                ax.set_ylabel('log radius, north positive')
    fig.suptitle(title, fontsize=11.5)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.text(0.01, 0.005, footnote, fontsize=8)
    fig.savefig(out, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print('wrote %s' % out)


def maneuver_gauge_figure(th, runs, seed, t0=600.0, t2=0.0, out=None):
    """Ground-log sibling of the truth-seeded calibration map, no truth.

    Two rows: the production per-head gauge (whose mean bias is projected to
    zero, so the absolute tracker bias is not retained) and the gauge disabled
    (the per-head block keeps whatever absolute value it has).  Columns are
    the two ground passes.  The truth-free calibration maneuver is flown
    through the guidance at `t0`; the filter sees only the star tracker and the
    IMU, and qraukf_seed_truth_t* stays zero.
    """
    common = dict(dt=0.2, ctrl_est=True, two=True, imu=2,
                  maneuver_t0=t0, maneuver_t2=t2, roll=True)
    rows = [('gauge / no calibration (production)', dict(common, gauge=False)),
            ('no gauge / calibration (absolute)', dict(common, gauge=True))]
    if out is None:
        out = os.path.join(os.path.dirname(__file__), '..', 'results_opt',
                           'fig_pointing_map_ground_log_maneuver_gauge_nogauge.png')
    starts = '%.0f s' % t0 if t2 <= 0.0 else '%.0f + %.0f s' % (t0, t2)
    _ground_log_rows(
        th, runs, seed, rows,
        'Ground offset from the target, LOG radial axis\n'
        '%d runs, truth-free calibration at %s — no truth seed'
        % (runs, starts),
        'maneuver t0=%.0f s%s  imu_model=2  ctrl_predict=%s  '
        'roll 90 deg @ 2 deg/s  '
        'row1 gauge/no calibration (disable_gauge=False)  '
        'row2 no gauge/calibration (disable_gauge=True)'
        % (t0, '' if t2 <= 0.0 else ' + t2=%.0f s' % t2, CTRL_PREDICT), out)


def maneuver_1head_figure(th, runs, seed, t0=600.0, t2=0.0, out=None):
    """One-head (9-state) sibling: no calibration vs the calibration block.

    Both rows fly the roll-avoid 90 deg @ 2 deg/s baseline, so the star
    tracker's pass-2 blind section is minimised in both.  Row 1 has no
    maneuver; row 2 flies the truth-free block at `t0`.  The single-head
    filter has no per-head gauge, so there is no gauge flag: this is the
    production flight mode's calibration contrast.  No truth seed is used.
    """
    common = dict(dt=0.2, ctrl_est=True, two=False, imu=2, roll=True)
    rows = [('no calibration (roll only)',
             dict(common, maneuver_t0=0.0, maneuver_t2=0.0)),
            ('calibration maneuver (roll + blocks)',
             dict(common, maneuver_t0=t0, maneuver_t2=t2))]
    if out is None:
        out = os.path.join(os.path.dirname(__file__), '..', 'results_opt',
                           'fig_pointing_map_ground_log_maneuver_1head_cal_vs_nocal.png')
    starts = '%.0f s' % t0 if t2 <= 0.0 else '%.0f + %.0f s' % (t0, t2)
    _ground_log_rows(
        th, runs, seed, rows,
        'Ground offset from the target, LOG radial axis\n'
        '%d runs, one head (9-state), roll 90 deg, truth-free calibration at '
        '%s' % (runs, starts),
        'maneuver t0=%.0f s%s  imu_model=2  ctrl_predict=%s  '
        'roll 90 deg @ 2 deg/s  one head (9-state)  '
        'row1 no calibration (no maneuver)  '
        'row2 calibration (truth-free maneuver)'
        % (t0, '' if t2 <= 0.0 else ' + t2=%.0f s' % t2, CTRL_PREDICT), out)


def maneuver_imu_hybrid_figure(th, runs, seed, t0=600.0, t2=0.0, out=None):
    """Ground-log sibling: IMU bank (top) vs hybrid-feedforward (bottom).

    Same truth-free calibration schedule, roll-avoid and catalogue/DMU41-02
    sensor point as :func:`maneuver_gauge_figure`; only the estimator differs.
    The IMU arm is the accepted two-head bank; the hybrid arm is v2: the
    current IMU member-0 q-vector plus the gradient-tuned scalar
    commanded-torque feedforward.
    """
    # Both arms use the current production point -- roll 90 @ 2 deg/s,
    # two-head catalogue, 0.2 s -- so the only difference is IMU-only vs
    # IMU + the gradient-tuned commanded-torque feedforward.
    common = dict(dt=0.2, ctrl_est=True, two=True, imu=2,
                  maneuver_t0=t0, maneuver_t2=t2, roll=True)
    rows = [('IMU bank (roll 90, catalogue)',
             dict(common, variant='imu')),
            ('hybrid FF v2 (roll 90, pointing-tuned scale)',
             dict(common, variant='hybrid_ff'))]
    if out is None:
        out = os.path.join(os.path.dirname(__file__), '..', 'results_opt',
                           'fig_pointing_map_ground_log_maneuver_imu_hybrid.png')
    starts = '%.0f s' % t0 if t2 <= 0.0 else '%.0f + %.0f s' % (t0, t2)
    _ground_log_rows(
        th, runs, seed, rows,
        'Ground offset from the target, LOG radial axis\n'
        '%d runs, truth-free calibration at %s — IMU vs hybrid FF v2 (pointing-tuned scale)'
        % (runs, starts),
        'maneuver t0=%.0f s%s  imu_model=2  ctrl_predict=%s  two heads, 0.2 s  '
        'roll 90 deg @ 2 deg/s, catalogue, 53.5/145 + 100/180  '
        'row1 IMU bank  row2 hybrid FF v2: current IMU q-vector + pointing-tuned scale'
        % (t0, '' if t2 <= 0.0 else ' + t2=%.0f s' % t2, CTRL_PREDICT), out)


def maneuver_pid_truth_figure(th, runs, seed, t0=600.0, t2=0.0, out=None):
    """Ground-log sibling: quaternion PID acting on truth vs on the estimate.

    Row 1 sets ``ctrl_use_est=False``, so the production quaternion PD/PID
    reads the plant's truth attitude and rate.  Row 2 keeps the same plant,
    sensor and manoeuvre but drives the controller from the accepted two-head
    IMU estimate.  The difference is the estimator contribution to pointing.
    """
    common = dict(dt=0.2, two=True, imu=2, maneuver_t0=t0, maneuver_t2=t2,
                  roll=True)
    rows = [('PID on truth (ctrl_use_est=False)',
             dict(common, variant='imu', ctrl_est=False)),
            ('PID on estimate (ctrl_use_est=True)',
             dict(common, variant='imu', ctrl_est=True))]
    if out is None:
        out = os.path.join(os.path.dirname(__file__), '..', 'results_opt',
                           'fig_pointing_map_ground_log_maneuver_pid_truth.png')
    starts = '%.0f s' % t0 if t2 <= 0.0 else '%.0f + %.0f s' % (t0, t2)
    _ground_log_rows(
        th, runs, seed, rows,
        'Ground offset from the target, LOG radial axis\n'
        '%d runs, truth-free calibration at %s — PID truth vs estimate'
        % (runs, starts),
        'maneuver t0=%.0f s%s  imu_model=2  two heads, 0.2 s  '
        'roll 90 deg @ 2 deg/s, catalogue, 53.5/145 + 100/180  '
        'row1 PID on truth (ctrl_use_est=False)  '
        'row2 PID on estimate (accepted IMU bank, ctrl_use_est=True)'
        % (t0, '' if t2 <= 0.0 else ' + t2=%.0f s' % t2), out)


def maneuver_pid_distance_figure(th, runs, seed, t0=600.0, t2=0.0, out=None):
    """Ground-log sibling: PID on boresight angle vs PID on ground distance.

    Both rows use the truth attitude/rate (``ctrl_use_est=False``); the only
    difference is the control error.  The distance law scales the quaternion
    error by J/J0, where J = ground_distance / boresight_angle is the local
    WGS84 Jacobian.  The new C++ ground-distance KPI is what the figure's
    ground panels and the validation script score.
    """
    common = dict(dt=0.2, ctrl_est=False, two=True, imu=2,
                  maneuver_t0=t0, maneuver_t2=t2, roll=True, variant='imu')
    rows = [('PID on angle (truth)',
             dict(common, error_mode=0)),
            ('PID on distance (truth)',
             dict(common, error_mode=1))]
    if out is None:
        out = os.path.join(os.path.dirname(__file__), '..', 'results_opt',
                           'fig_pointing_map_ground_log_maneuver_pid_angle_distance.png')
    starts = '%.0f s' % t0 if t2 <= 0.0 else '%.0f + %.0f s' % (t0, t2)
    _ground_log_rows(
        th, runs, seed, rows,
        'Ground offset from the target, LOG radial axis\n'
        '%d runs, truth-free calibration at %s — PID angle vs PID distance'
        % (runs, starts),
        'maneuver t0=%.0f s%s  imu_model=2  two heads, 0.2 s  '
        'roll 90 deg @ 2 deg/s, catalogue, 53.5/145 + 100/180  '
        'truth control (ctrl_use_est=False)  '
        'row1 angle error  row2 distance-conditioned error J/J0'
        % (t0, '' if t2 <= 0.0 else ' + t2=%.0f s' % t2), out)


def ground_meters_figure(th, runs, seed):
    """The fused pair's footprint near the target, in metres.

    Same samples as the km panels, but only the two-head configuration and a
    window of a few hundred metres -- the regime the fused pair actually operates
    in (45" at ~1.9 Mm is ~0.4 km before the obliquity stretch of 2-3, i.e. 1-1.5
    km on the ground).  Rings are labelled in metres and in arcsec at the panel's
    median range.
    """
    lat0 = float(C.EARTH_TARGET_LAT_DEG); lon0 = float(C.EARTH_TARGET_LON_DEG)
    lbl, kw = CASES[1]
    fig, axs = plt.subplots(1, 2, figsize=(11.0, 5.4))
    acc = {0: ([], [], [], []), 1: ([], [], [], [])}
    for k in range(runs):
        t, q, rv, vis, keep = run(th, seed=seed + k, **kw)
        lab, wins = passes(t, vis)
        for pr in range(min(2, len(wins))):
            for i in np.flatnonzero((lab == pr) & keep):
                bx = body_x(q[i])
                p = ellipsoid_hit(rv[i], bx)
                if p is None:
                    continue
                th_e = OMEGA_E * t[i]; ct, st = np.cos(th_e), np.sin(th_e)
                pe = np.array([ct * p[0] + st * p[1], -st * p[0] + ct * p[1], p[2]])
                la, lo = geodetic(pe)
                e, n = enu_km(lat0, lon0, la, lo)
                los = los_unit(np.array([t[i]]), rv[i:i + 1])[0]
                ang = np.degrees(np.arccos(np.clip(bx @ los, -1.0, 1.0))) * 3600.0
                acc[pr][0].append(e * 1e3); acc[pr][1].append(n * 1e3)
                acc[pr][2].append(ang); acc[pr][3].append(np.linalg.norm(p - rv[i]) / 1e3)

    for pr in range(2):
        ax = axs[pr]
        e, n, ang, rng = acc[pr]
        if not e:
            continue
        e = np.array(e); n = np.array(n); ang = np.array(ang); rng = np.array(rng)
        r_m = np.hypot(e, n)
        span_m = float(np.clip(1.5 * np.percentile(r_m, 95), 50.0, 4000.0))
        sc = ax.scatter(e, n, c=ang, s=7, cmap='viridis', alpha=0.7, linewidths=0,
                        norm=matplotlib.colors.LogNorm(vmin=max(1.0, ang.min()),
                                                       vmax=max(2.0, ang.max())))
        fig.colorbar(sc, ax=ax, pad=0.015, fraction=0.05,
                     label='pointing error [arcsec]')
        r_med = float(np.median(rng))
        for r_mm in (100.0, 500.0, 1000.0, 2000.0):
            if r_mm > 1.2 * span_m:
                continue
            ax.add_patch(plt.Circle((0, 0), r_mm, fill=False, lw=0.8, ls='--',
                                    color='#777777'))
            ax.annotate('%g m = %.0f"' % (r_mm, r_mm / 1e3 / r_med * AS),
                        (r_mm * 0.70, -r_mm * 0.70), fontsize=7, color='#666666',
                        rotation=-45, ha='center', va='top',
                        bbox=dict(fc='white', ec='none', alpha=0.75, pad=0.8))
        ax.plot(0, 0, marker='+', ms=14, mew=1.8, color='k', zorder=5)
        ax.annotate('p50 %.0f"   r68 %.0f m   r95 %.0f m\n'
                    'median range %.0f km  ->  1" = %.1f m there'
                    % (np.median(ang), np.percentile(r_m, 68.3),
                       np.percentile(r_m, 95.5), r_med, r_med * 1e3 / AS),
                    (0.02, 0.02), xycoords='axes fraction', fontsize=7.5, va='bottom',
                    bbox=dict(fc='white', ec='none', alpha=0.85, pad=2))
        ax.set_aspect('equal', adjustable='box')
        ax.set_xlim(-span_m, span_m); ax.set_ylim(-span_m, span_m)
        ax.grid(alpha=0.22)
        ax.set_xlabel('east of target [m]'); ax.set_ylabel('north of target [m]')
        ax.set_title('%s — pass %d' % (lbl, pr + 1), fontsize=10)
    fig.suptitle('Fused pair near the target, in metres — %d runs' % runs, fontsize=11.5)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    out = os.path.join(os.path.dirname(__file__), '..', 'results_opt',
                       'fig_pointing_map_ground_m%s.png' % SUFFIX)
    fig.text(0.01, 0.005, 'hand-off: ctrl_predict=%s%s%s%s%s%s'
             % (CTRL_PREDICT, ROLL_LABEL, CAL_LABEL, IMU_LABEL,
                MANEUVER_LABEL, GAUGE_LABEL), fontsize=8)
    fig.savefig(out, dpi=150, bbox_inches='tight')
    print('wrote %s' % out)


def main():
    global HYBRID_FF_VECTOR, _HYBRID_FF_META
    here = os.path.dirname(__file__)
    ap = argparse.ArgumentParser()
    ap.add_argument('--vector', default=os.path.join(here, '..', 'results_opt',
                                                     'bank_result_bank4_twohead_v2.json'))
    ap.add_argument('--runs', type=int, default=6)
    ap.add_argument('--seed', type=int, default=990000)
    ap.add_argument('--ctrl-predict', action='store_true',
                    help='one-step q_hat prediction at the controller hand-off '
                         '(default: off; a lead unless the reference is led too)')
    ap.add_argument('--filter-heads', type=int, default=2, choices=(1, 2),
                    help='bias states in the fused case: 1 = 9-state, '
                         '2 = per-head design point')
    ap.add_argument('--roll-avoid', action='store_true',
                    help='enable the roll-avoid bias (90 deg clamp)')
    ap.add_argument('--roll-max', type=float, default=90.0)
    ap.add_argument('--roll-rate', type=float, default=2.0)
    ap.add_argument('--suffix', default='',
                    help="output suffix, e.g. '_roll'")
    ap.add_argument('--calibration', action='store_true',
                    help='truth-seeded attitude/per-head bias at the first '
                         'calibration block end')
    ap.add_argument('--seed-truth-t', type=float, default=1170.0)
    ap.add_argument('--seed-truth-t2', type=float, default=0.0,
                    help='second calibration epoch [s]; 7410 = end of the '
                         '6840 s block, the last before pass 2')
    ap.add_argument('--imu-model', type=int, default=0, choices=(0, 1, 2),
                    help='0 = default, 1 = Safran, 2 = DMU41-02')
    ap.add_argument('--maneuver-t0', type=float, default=0.0,
                    help='truth-free calibration maneuver start [s]; 0 = off')
    ap.add_argument('--maneuver-t2', type=float, default=0.0,
                    help='second truth-free block start [s]; 0 = off, '
                         '6840 = pre-pass-2 (ends 7410 s)')
    ap.add_argument('--gauge', choices=('on', 'off'), default=None,
                    help='per-head gauge: on = production (disable_gauge='
                         'False), off = absolute bias retained '
                         '(disable_gauge=True); default leaves the scenario')
    ap.add_argument('--maneuver-only', action='store_true',
                    help='write only the gauge/no-gauge maneuver figure')
    ap.add_argument('--maneuver-1head', action='store_true',
                    help='write the one-head calibration vs no-calibration '
                         'figure (both with roll)')
    ap.add_argument('--maneuver-imu-hybrid', action='store_true',
                    help='write the IMU vs hybrid-feedforward maneuver figure')
    ap.add_argument('--maneuver-pid-truth', action='store_true',
                    help='write the PID-on-truth vs PID-on-estimate figure')
    ap.add_argument('--maneuver-pid-distance', action='store_true',
                    help='write the PID-on-angle vs PID-on-distance figure')
    ap.add_argument('--hybrid-vector', default=HYBRID_FF_VECTOR,
                    help='hybrid-feedforward result JSON for the sibling')
    a = ap.parse_args()

    global NST, CTRL_PREDICT, SUFFIX, ROLL_LABEL, CAL_T, CAL_T2, CAL_LABEL
    global IMU_MODEL, IMU_LABEL, MANEUVER_T0, MANEUVER_T2, MANEUVER_LABEL
    global GAUGE_DISABLE, GAUGE_LABEL
    HYBRID_FF_VECTOR = os.path.abspath(a.hybrid_vector)
    _HYBRID_FF_META = None
    NST = int(a.filter_heads)
    CTRL_PREDICT = bool(a.ctrl_predict)
    SUFFIX = str(a.suffix)
    if a.roll_avoid:
        ROLL.update(avoid=True, max_deg=a.roll_max, rate=a.roll_rate)
        ROLL_LABEL = '  roll %g deg @ %g deg/s' % (a.roll_max, a.roll_rate)
    if a.calibration:
        CAL_T = float(a.seed_truth_t)
        CAL_T2 = float(a.seed_truth_t2)
        CAL_LABEL = ('  calibration seed @ %.0f s' % CAL_T
                     + (' + %.0f s' % CAL_T2 if CAL_T2 > 0 else ''))
    IMU_MODEL = int(a.imu_model)
    IMU_LABEL = '  imu_model=%d' % IMU_MODEL
    if a.maneuver_t0 > 0.0:
        MANEUVER_T0 = float(a.maneuver_t0)
        MANEUVER_T2 = float(max(0.0, a.maneuver_t2))
        MANEUVER_LABEL = ('  maneuver @ %.0f s' % MANEUVER_T0
                          + (' + %.0f s' % MANEUVER_T2
                             if MANEUVER_T2 > 0.0 else '')
                          + ' (no truth seed)')
    if a.gauge is not None:
        GAUGE_DISABLE = (a.gauge == 'off')
        GAUGE_LABEL = '  gauge %s' % a.gauge
    print('pointing: filter_heads=%d ctrl_predict=%s%s%s%s%s'
          % (NST, CTRL_PREDICT, ROLL_LABEL, CAL_LABEL, IMU_LABEL,
             MANEUVER_LABEL))
    if a.maneuver_1head:
        print('  --maneuver-1head: both rows one head (9-state)')
    if a.maneuver_imu_hybrid:
        print('  --maneuver-imu-hybrid: IMU bank vs hybrid feedforward')
    if a.maneuver_pid_truth:
        print('  --maneuver-pid-truth: PID on truth vs PID on estimate')
    if a.maneuver_pid_distance:
        print('  --maneuver-pid-distance: PID on angle vs PID on distance')
    th = np.array([json.load(open(a.vector))['params'][n]
                   for n in BP.space(4)[0]], float)

    if (a.maneuver_only or a.maneuver_1head or a.maneuver_imu_hybrid
            or a.maneuver_pid_truth or a.maneuver_pid_distance):
        if MANEUVER_T0 <= 0.0:
            ap.error('--maneuver-only/--maneuver-1head/'
                     '--maneuver-imu-hybrid/--maneuver-pid-truth/'
                     '--maneuver-pid-distance require --maneuver-t0 > 0')
        if a.maneuver_1head:
            maneuver_1head_figure(th, a.runs, a.seed, t0=MANEUVER_T0,
                                  t2=MANEUVER_T2)
        if a.maneuver_only:
            maneuver_gauge_figure(th, a.runs, a.seed, t0=MANEUVER_T0,
                                  t2=MANEUVER_T2)
        if a.maneuver_imu_hybrid:
            maneuver_imu_hybrid_figure(th, a.runs, a.seed, t0=MANEUVER_T0,
                                       t2=MANEUVER_T2)
        if a.maneuver_pid_truth:
            maneuver_pid_truth_figure(th, a.runs, a.seed, t0=MANEUVER_T0,
                                      t2=MANEUVER_T2)
        if a.maneuver_pid_distance:
            maneuver_pid_distance_figure(th, a.runs, a.seed, t0=MANEUVER_T0,
                                         t2=MANEUVER_T2)
        return

    fig, axs = plt.subplots(2, 2, figsize=(10.4, 9.6))
    acc = {(pr, col): ([], [], [], []) for pr in range(2) for col in range(2)}
    for k in range(a.runs):
        for col, (lbl, kw) in enumerate(CASES):
            t, q, rv, vis, keep = run(th, seed=a.seed + k, **kw)
            x1, x2, ang = sky_coords(t, q, rv)
            lab, wins = passes(t, vis)
            for pr in range(min(2, len(wins))):
                sel = (lab == pr) & keep & np.isfinite(x1)
                if not sel.any():
                    continue
                t0 = t[np.flatnonzero(sel)[0]]
                acc[(pr, col)][0].append(x1[sel])
                acc[(pr, col)][1].append(x2[sel])
                acc[(pr, col)][2].append(ang[sel])
                acc[(pr, col)][3].append(t[sel] - t0)

    for pr in range(2):
        for col in range(2):
            ax = axs[pr, col]
            x1, x2, ang, dt_ = acc[(pr, col)]
            if x1:
                x1 = np.concatenate(x1); x2 = np.concatenate(x2)
                ang = np.concatenate(ang); dt_ = np.concatenate(dt_)
                sc = ax.scatter(x1, x2, c=dt_, s=4, cmap='viridis', alpha=0.6,
                                linewidths=0)
                fig.colorbar(sc, ax=ax, pad=0.015, fraction=0.045,
                             label='time since the pass began [s]')
                lim = max(20.0, 1.3 * np.percentile(np.hypot(x1, x2), 99.5))
                for r in (10.0, 100.0, 1000.0):
                    if r > 3 * lim:
                        continue
                    ax.add_patch(plt.Circle((0, 0), r, fill=False, lw=0.8, ls='--',
                                            color='#777777'))
                    ax.annotate('%g"' % r, (r * 0.72, -r * 0.72), fontsize=7,
                                color='#666666', rotation=-45, ha='center', va='top')
                ax.annotate('median %.0f"   p90 %.0f"   r68 %.0f"\n'
                            'kernel KPI median %.0f"'
                            % (np.median(ang), np.percentile(ang, 90),
                               np.percentile(np.hypot(x1, x2), 68.3),
                               np.median(ang)),
                            (0.02, 0.02), xycoords='axes fraction', fontsize=7.5,
                            va='bottom',
                            bbox=dict(fc='white', ec='none', alpha=0.85, pad=2))
                ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
            ax.plot(0, 0, marker='+', ms=13, mew=1.8, color='k', zorder=5)
            ax.set_aspect('equal', adjustable='box')
            ax.grid(alpha=0.22)
            ax.set_title('%s — pass %d' % (CASES[col][0], pr + 1), fontsize=10)
            if pr == 1:
                ax.set_xlabel('error along the apparent motion [arcsec]')
            if col == 0:
                ax.set_ylabel('error across it [arcsec]')

    fig.suptitle('Pointing error in the sky plane: distance from the cross is the '
                 'error\n%d runs, in-requirement samples, colour = time through the '
                 'pass' % a.runs, fontsize=11.5)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    out = os.path.join(here, '..', 'results_opt', 'fig_pointing_map%s.png' % SUFFIX)
    fig.text(0.01, 0.005, 'hand-off: ctrl_predict=%s%s%s%s%s%s'
             % (CTRL_PREDICT, ROLL_LABEL, CAL_LABEL, IMU_LABEL,
                MANEUVER_LABEL, GAUGE_LABEL), fontsize=8)
    fig.savefig(out, dpi=150, bbox_inches='tight')
    print('wrote %s' % out)
    for pr in range(2):
        for col in range(2):
            x1, x2, ang, _ = acc[(pr, col)]
            if not x1:
                continue
            ang = np.concatenate(ang)
            print('%-18s pass %d: median %5.0f"  p90 %5.0f"  max %6.0f"'
                  % (CASES[col][0], pr + 1, np.median(ang),
                     np.percentile(ang, 90), ang.max()))
    ground_figure(th, a.runs, a.seed)
    ground_log_figure(th, a.runs, a.seed)
    ground_meters_figure(th, a.runs, a.seed)
    ground_figure(th, a.runs, a.seed, p90_only=True,
                  out=os.path.join(here, '..', 'results_opt',
                                   'fig_pointing_map_ground_p90%s.png' % SUFFIX))
    if MANEUVER_T0 > 0.0:
        maneuver_gauge_figure(th, a.runs, a.seed, t0=MANEUVER_T0,
                              t2=MANEUVER_T2)


if __name__ == '__main__':
    main()