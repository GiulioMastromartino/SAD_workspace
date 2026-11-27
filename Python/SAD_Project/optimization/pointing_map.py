"""Where is the payload actually pointing?  A footprint map, centred on the target.

For every sample of the passes this takes the body +X axis, intersects it with the
Earth's surface and projects that ground point into a local tangent plane centred
on the mission target.  A perfect loop would draw a dot at the origin; what it
draws instead is the pointing error mapped onto the ground, where 1'' of angle at
528 km is 2.4 m and 1 deg is 9.2 km.

Three footprints are drawn on the same axes:

  * the flight loop (estimate, 1 s)      -- the mission as it flies
  * the two-head loop (estimate, 0.2 s)  -- the design point
  * the control floor (truth, 0.1 s, same one-step prediction) -- what the law
    does when the estimator is not in the way

    python -m SAD_Project.optimization.pointing_map --runs 12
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

R_E = C.R_EARTH
OMEGA_E = 7.2921159e-5


def theta(path):
    J = json.load(open(path))
    names, _, _ = BP.space(4)
    return np.array([J['params'][n] for n in names], float)


def body_x(q):
    """Body +X expressed in the inertial frame (row 0 of body-from-inertial)."""
    x, y, z, w = q / np.linalg.norm(q)
    # R e_x: the body +X axis in inertial.  Calibrated against the kernel's own
    # point_ang (the row-0 form is off by ~76 deg, so this model's quat_to_dcm is
    # inertial-from-body, not body-from-inertial).
    return np.array([1 - 2 * (y * y + z * z), 2 * (x * y + z * w), 2 * (x * z - y * w)])


def stretches(t, keep, gap_factor=3.0):
    """Split the kept samples into contiguous runs (no joining across a gap)."""
    idx = np.flatnonzero(keep)
    if idx.size == 0:
        return []
    dt = np.median(np.diff(t)) if len(t) > 1 else 1.0
    cuts = np.flatnonzero(np.diff(t[idx]) > gap_factor * dt)
    out, start = [], 0
    for c in cuts:
        out.append(idx[start:c + 1])
        start = c + 1
    out.append(idx[start:])
    return out


def footprint(t, q, r, idx, lat0, lon0):
    """Ground intercept of body +X, in local km east/north of (lat0, lon0)."""
    out_x, out_y, ranges = [], [], []
    for i in idx:
        d = body_x(q[i])
        b = float(np.dot(r[i], d))
        disc = b * b - (float(np.dot(r[i], r[i])) - R_E ** 2)
        if disc <= 0.0:            # boresight misses the planet
            continue
        s = -b - np.sqrt(disc)
        if s <= 0.0:
            continue
        p = r[i] + s * d
        p_eci = p
        th = OMEGA_E * t[i]                       # ECI -> ECEF
        ct, st = np.cos(th), np.sin(th)
        pe = np.array([ct * p[0] + st * p[1], -st * p[0] + ct * p[1], p[2]])
        lat = np.degrees(np.arcsin(pe[2] / np.linalg.norm(pe)))
        lon = np.degrees(np.arctan2(pe[1], pe[0]))
        dlon = (lon - lon0 + 180.0) % 360.0 - 180.0
        out_x.append(np.radians(dlon) * R_E * np.cos(np.radians(lat0)) / 1e3)
        out_y.append(np.radians(lat - lat0) * R_E / 1e3)
        ranges.append(np.linalg.norm(p_eci - r[i]) / 1e3)     # slant range [km]
    return np.array(out_x), np.array(out_y), np.array(ranges)


def run(th, dt, seed, ctrl_est, two=False, predict_truth=False):
    bp = B._bp(th, 4, True)
    bp.track_dt = float(dt)
    bp.ctrl_use_est = bool(ctrl_est)
    if predict_truth:
        bp.ctrl_predict_truth = True
    if two:
        bp.st_secondary = 2
        bp.st2_mount_cant_deg = 100.0
        bp.st2_mount_azim_deg = 180.0
    bp.record_history = True
    r = sad_py.run_mission_batch(1, seed, bp)
    t = np.array(r['hist_t'])
    q = np.array(r['hist_q']).reshape(len(t), 4)
    rv = np.array(r['hist_r']).reshape(len(t), 3)
    vis = np.array(r['hist_point_vis'], float) > 0.5
    raw = np.array(r['hist_point_raw_ang_deg'], float)
    keep = vis & (raw <= float(getattr(C, 'EARTH_POINT_CONE_DEG', 1.0)))
    return t, q, rv, keep, vis


CASES = [('one head, 1 s', dict(dt=1.0, ctrl_est=True), '#c2302b'),
         ('two heads, 0.2 s', dict(dt=0.2, ctrl_est=True, two=True), '#1e7f4f')]
FLOOR = dict(dt=0.1, ctrl_est=False)


def pass_ids(t, vis):
    """Label each sample by which visibility window it belongs to (0 or 1)."""
    d = np.flatnonzero(np.diff(np.r_[0, vis.astype(np.int8), 0]))
    wins = [(int(a), int(b)) for a, b in zip(d[::2], d[1::2]) if b - a > 30]
    lab = np.full(len(t), -1, int)
    if len(wins) >= 2:
        mid = 0.5 * (t[wins[0][1] - 1] + t[wins[1][0]])
        lab[(t < mid)] = 0
        lab[(t >= mid)] = 1
    elif wins:
        lab[:] = 0
    return lab, len(wins)


def main():
    here = os.path.dirname(__file__)
    ap = argparse.ArgumentParser()
    ap.add_argument('--vector', default=os.path.join(here, '..', 'results_opt',
                                                     'bank_current.json'))
    ap.add_argument('--runs', type=int, default=8)
    ap.add_argument('--seed', type=int, default=990000)
    ap.add_argument('--span-km', type=float, default=3.0)
    a = ap.parse_args()

    th = theta(a.vector)
    lat0 = float(C.EARTH_TARGET_LAT_DEG)
    lon0 = float(C.EARTH_TARGET_LON_DEG)

    # one figure, 2 x 2: rows are the two passes, columns the two configurations
    spans = [22.0, 3.0]        # per column: one head, two heads
    rings = [(5.0, ':'), (10.0, '--'), (20.0, '-')]
    fig, axs = plt.subplots(2, 2, figsize=(10.6, 10.2), sharey=False)
    acc = {(pr, col): [] for pr in range(2) for col in range(2)}
    for k in range(a.runs):
        # the visibility mask itself (not the requirement mask) defines the passes
        t, q, rv, keepv, visv = run(th, seed=a.seed + k, **FLOOR)
        lab, npass = pass_ids(t, visv)          # passes = visibility windows
        for col, (lbl, kw, colr) in enumerate(CASES):
            tr, qr, rvr, keepr, visr = run(th, seed=a.seed + k, **kw)
            # each run has its own time grid: label the passes on *its* grid,
            # never by index against the floor run's 0.1 s samples
            labr, npassr = pass_ids(tr, visr)
            for pr in range(min(2, npassr)):
                sel = (labr == pr) & keepr
                for idx in stretches(tr, sel, gap_factor=1.5):
                    x, y, rg = footprint(tr, qr, rvr, idx, lat0, lon0)
                    if len(x) < 3:
                        continue
                    xc, yc = x.copy(), y.copy()
                    out = np.hypot(xc, yc) > 1.05 * spans[col]
                    xc[out] = np.nan
                    axs[pr, col].plot(xc, yc, lw=0.7, color=colr, alpha=0.45)
                    acc[(pr, col)].append((x, y, rg))
        if npass < 2:
            print('warning: only %d visibility windows at seed %d' % (npass, a.seed + k))

    for pr in range(2):
        for col in range(2):
            ax = axs[pr, col]
            xy = acc[(pr, col)]
            if xy:
                x = np.concatenate([v[0] for v in xy])
                y = np.concatenate([v[1] for v in xy])
                rg = np.concatenate([v[2] for v in xy])
                r = np.hypot(x, y)
                r_med = float(np.median(rg))
                ring_set = rings if col == 0 else [(1.0, ':'), (2.0, '--'),
                                                  (3.0, '-')]
                for r_km, ls in ring_set:
                    ang = r_km / r_med * 206264.806
                    ax.add_patch(plt.Circle((0, 0), r_km, fill=False, ls=ls,
                                            lw=0.8, color='#999999'))
                    ax.annotate('%g km = %.0f"' % (r_km, ang),
                                (r_km * 0.70, -r_km * 0.70), fontsize=7,
                                color='#666666', rotation=-45, ha='center',
                                va='top',
                                bbox=dict(fc='white', ec='none', alpha=0.7, pad=0.8))
                ax.annotate('centroid (%+.2f, %+.2f) km  = (%.0f", %.0f")\n'
                            'r68 %.2f km = %.0f"   r95 %.2f km = %.0f"\n'
                            'slant range median %.0f km'
                            % (np.median(x), np.median(y),
                               np.median(x) / r_med * 206264.806,
                               np.median(y) / r_med * 206264.806,
                               np.percentile(r, 68.3),
                               np.percentile(r, 68.3) / r_med * 206264.806,
                               np.percentile(r, 95.5),
                               np.percentile(r, 95.5) / r_med * 206264.806,
                               r_med),
                            (0.02, 0.02), xycoords='axes fraction', fontsize=7.5,
                            color='#333333', va='bottom',
                            bbox=dict(fc='white', ec='none', alpha=0.85, pad=2))
                ax.plot(0, 0, marker='+', ms=12, mew=1.8, color='k', zorder=5)
    for col, (lbl, kw, colr) in enumerate(CASES):
        axs[1, col].set_xlabel('east of target [km]')
        for pr in range(2):
            axs[pr, col].set_title('%s — %s' % (lbl, 'pass 1' if pr == 0 else 'pass 2'),
                                   fontsize=10)
            axs[pr, col].set_aspect('equal', adjustable='box')
            axs[pr, col].set_xlim(-spans[col], spans[col])
            axs[pr, col].set_ylim(-spans[col], spans[col])
            axs[pr, col].grid(alpha=0.22)
    for pr in range(2):
        axs[pr, 0].set_ylabel('north of target [km]')
    fig.suptitle('Boresight footprint on the ground, per pass and per configuration\n'
                 '%d runs, in-requirement samples only; rings carry km and arcsec '
                 'at the panel\'s median slant range' % a.runs, fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.945))
    out = os.path.join(here, '..', 'results_opt', 'fig_pointing_map.png')
    fig.savefig(out, dpi=150, bbox_inches='tight')
    print('wrote %s' % out)


if __name__ == '__main__':
    main()