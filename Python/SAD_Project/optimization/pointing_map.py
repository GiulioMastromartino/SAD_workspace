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
    return t, q, rv, keep


CASES = [('flight, one head 1 s', dict(dt=1.0, ctrl_est=True), '#c2302b'),
         ('two heads, 0.2 s', dict(dt=0.2, ctrl_est=True, two=True), '#1e7f4f'),
         ('control floor (truth, 0.1 s)', dict(dt=0.1, ctrl_est=False,
                                               predict_truth=True), '#111111')]


def main():
    here = os.path.dirname(__file__)
    ap = argparse.ArgumentParser()
    ap.add_argument('--vector', default=os.path.join(here, '..', 'results_opt',
                                                     'bank_current.json'))
    ap.add_argument('--runs', type=int, default=12)
    ap.add_argument('--seed', type=int, default=990000)
    ap.add_argument('--span-km', type=float, default=6.0)
    a = ap.parse_args()

    th = theta(a.vector)
    lat0 = float(C.EARTH_TARGET_LAT_DEG)
    lon0 = float(C.EARTH_TARGET_LON_DEG)

    fig, ax = plt.subplots(figsize=(7.6, 7.0))
    rows = []
    ranges = []
    for lbl, kw, col in CASES:
        xs, ys = [], []
        for k in range(a.runs):
            t, q, rv, keep = run(th, seed=a.seed + k, **kw)
            for n, idx in enumerate(stretches(t, keep, gap_factor=1.5)):
                x, y, rg = footprint(t, q, rv, idx, lat0, lon0)
                if len(x) < 3:
                    continue
                ranges.append(rg)
                # a segment that leaves the plotted window must not be drawn as a
                # chord across it: those chords are what made the map look like a
                # star, and they carry no information about the pointing
                xc, yc = x.copy(), y.copy()
                out = np.hypot(xc, yc) > 1.05 * a.span_km
                xc[out] = np.nan
                ax.plot(xc, yc, lw=0.8, color=col, alpha=0.5,
                        label=lbl if (k == 0 and n == 0) else None)
                xs.append(x); ys.append(y)
        x = np.concatenate(xs); y = np.concatenate(ys)
        rr = np.hypot(x, y)
        rows.append((lbl, np.median(x), np.median(y), np.percentile(rr, 68.3),
                     np.percentile(rr, 95.5), rr.max()))
        print('%-32s centroid (%+5.2f, %+5.2f) km   r68 %5.2f km   r95 %5.2f km   '
              'worst %5.2f km' % rows[-1])

    ax.plot(0.0, 0.0, marker='+', ms=14, mew=2.0, color='k', zorder=5)
    ax.annotate('target\n%.3f N, %.3f E' % (lat0, lon0), (0, 0), xytext=(8, -22),
                textcoords='offset points', fontsize=8.5)
    r_all = np.concatenate(ranges) if ranges else np.array([1.0])
    r_med = float(np.median(r_all))
    # ground offset -> angle: theta = offset / slant range.  Measured, not assumed:
    # the median slant range of the plotted samples is r_med km, so 1 km on the
    # ground is 1/r_med rad there, and the rings can carry both units.
    for r_km, ls in ((1.0, ':'), (2.0, '--'), (4.0, '-')):
        ang = r_km / r_med * 206264.806          # arcsec at the median range
        ax.add_patch(plt.Circle((0, 0), r_km, fill=False, ls=ls, lw=0.8,
                                color='#888888'))
        ax.annotate('%g km = %.0f\"' % (r_km, ang),
                    (r_km * 0.707, -r_km * 0.707), fontsize=7.5, color='#666666',
                    rotation=-45, ha='center', va='top',
                    bbox=dict(fc='white', ec='none', alpha=0.75, pad=1.0))
        print('ring %g km -> %.0f arcsec at the median slant range %.0f km'
              % (r_km, ang, r_med))
    ax.annotate('slant range median %.0f km (%.0f..%.0f)\n'
                '1 km on the ground = %.0f\" of pointing here'
                % (r_med, r_all.min(), r_all.max(), 206264.806 / r_med),
                (0.02, 0.02), xycoords='axes fraction', fontsize=7.5,
                color='#555555', va='bottom',
                bbox=dict(fc='white', ec='none', alpha=0.85, pad=2))
    ax.set_aspect('equal', adjustable='box')
    ax.set_xlim(-a.span_km, a.span_km)
    ax.set_ylim(-a.span_km, a.span_km)
    ax.set_xlabel('east of target [km]')
    ax.set_ylabel('north of target [km]')
    ax.set_title('Where the payload actually points: boresight footprint on the '
                 'ground\n%d runs, all in-requirement samples of both passes'
                 % a.runs, fontsize=10.5)
    ax.grid(alpha=0.22)
    ax.legend(fontsize=8.5, loc='upper right', framealpha=0.92)
    fig.tight_layout()
    out = os.path.join(here, '..', 'results_opt', 'fig_pointing_map.png')
    fig.savefig(out, dpi=150, bbox_inches='tight')
    print('wrote %s' % out)


if __name__ == '__main__':
    main()