"""Where the payload actually points: boresight footprint on the WGS84 ellipsoid.

No spherical Earth, no flat-earth conversion, no assumed km <-> arcsec factor.

  * the ray from the spacecraft along body +X is intersected with the WGS84
    ellipsoid (closed form, not a sphere);
  * the intercept is converted to geodetic latitude via Bowring's formula and
    projected into the local east/north frame *at the target*, using the
    ellipsoidal normal (the tangent-plane error over +-25 km is millimetres, so
    this is a projection choice, not an approximation of the geometry);
  * every sample is coloured by its own true pointing angle --- taken from the
    kernel's corrected KPI, not derived from a ground distance --- so the
    km <-> arcsec question disappears instead of being approximated;
  * a locator map puts the target where it is, with coastlines and borders.

    python -m SAD_Project.optimization.pointing_map --runs 6
"""
import argparse
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cf

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'python'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'Python'))

import SAD_Project.optimization.bank_optimizer as B
import SAD_Project.optimization.bank_params as BP
import SAD_Project.core.config as C
import sad_py

# ---- WGS84 ---------------------------------------------------------------
A_E = 6378137.0
F_E = 1.0 / 298.257223563
B_E = A_E * (1.0 - F_E)
E2 = 1.0 - (B_E * B_E) / (A_E * A_E)
OMEGA_E = 7.2921159e-5


def ellipsoid_hit(r, d):
    """First intersection of the ray r + t d with the WGS84 ellipsoid, or None."""
    r = np.asarray(r, float)
    d = np.asarray(d, float) / np.linalg.norm(d)
    a2, b2 = A_E * A_E, B_E * B_E
    q = np.array([r[0] / A_E, r[1] / A_E, r[2] / B_E])
    w = np.array([d[0] / A_E, d[1] / A_E, d[2] / B_E])
    A = float(np.dot(w, w))
    Bq = 2.0 * float(np.dot(q, w))
    Cq = float(np.dot(q, q)) - 1.0
    disc = Bq * Bq - 4.0 * A * Cq
    if disc <= 0.0 or A <= 0.0:
        return None
    t = (-Bq - np.sqrt(disc)) / (2.0 * A)     # near root
    if t <= 0.0:
        return None
    return r + t * d


def geodetic(p):
    """Bowring's closed-form geodetic latitude / longitude on the ellipsoid."""
    x, y, z = p
    lon = np.arctan2(y, x)
    pxy = np.hypot(x, y)
    th = np.arctan2(z * A_E, pxy * B_E)
    lat = np.arctan2(z + E2 * B_E * np.sin(th) ** 3,
                     pxy - E2 * A_E * np.cos(th) ** 3)
    return np.degrees(lat), np.degrees(lon)


def enu_from_target(lat0, lon0, lat, lon):
    """Local east/north metres about the target, along the ellipsoid normal."""
    dlat = np.radians(lat - lat0)
    # meridional and prime-vertical radii at the target
    sl, cl = np.sin(np.radians(lat0)), np.cos(np.radians(lat0))
    W = np.sqrt(1.0 - E2 * sl * sl)
    M = A_E * (1.0 - E2) / W ** 3
    Nn = A_E / W
    north = dlat * M
    dlon = (lon - lon0 + 180.0) % 360.0 - 180.0
    east = np.radians(dlon) * Nn * cl
    return east / 1e3, north / 1e3


def body_x(q):
    x, y, z, w = np.array(q, float) / np.linalg.norm(q)
    return np.array([1 - 2 * (y * y + z * z), 2 * (x * y + z * w), 2 * (x * z - y * w)])


def run(th, dt, seed, ctrl_est, two=False):
    bp = B._bp(th, 4, True)
    bp.track_dt = float(dt)
    bp.ctrl_use_est = bool(ctrl_est)
    if two:
        bp.st_secondary = 2
        bp.st2_mount_cant_deg = 100.0
        bp.st2_mount_azim_deg = 180.0
    bp.record_history = True
    r = sad_py.run_mission_batch(1, seed, bp)
    t = np.array(r['hist_t'])
    return dict(t=t,
                q=np.array(r['hist_q']).reshape(len(t), 4),
                r=np.array(r['hist_r']).reshape(len(t), 3),
                vis=np.array(r['hist_point_vis'], float) > 0.5,
                ang=np.array(r['hist_point_raw_ang_deg'], float) * 3600.0,
                keep=(np.array(r['hist_point_raw_ang_deg'], float) * 3600.0
                      <= float(getattr(C, 'EARTH_POINT_CONE_DEG', 1.0)) * 3600.0))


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
    return lab, len(w)


CASES = [('one head, 1 s', dict(dt=1.0, ctrl_est=True), '#c2302b'),
         ('two heads, 0.2 s', dict(dt=0.2, ctrl_est=True, two=True), '#1e7f4f')]


def main():
    here = os.path.dirname(__file__)
    ap = argparse.ArgumentParser()
    ap.add_argument('--vector', default=os.path.join(here, '..', 'results_opt',
                                                     'bank_current.json'))
    ap.add_argument('--runs', type=int, default=6)
    ap.add_argument('--seed', type=int, default=990000)
    ap.add_argument('--span-km', type=float, default=3.0)
    a = ap.parse_args()

    th = np.array([json.load(open(a.vector))['params'][n]
                   for n in BP.space(4)[0]], float)
    lat0 = float(C.EARTH_TARGET_LAT_DEG)
    lon0 = float(C.EARTH_TARGET_LON_DEG)
    # The mission coordinate is a place: geodetic latitude on WGS84.  The kernel
    # puts the target on a *sphere* at geocentric latitude, which is 21 km / 645"
    # away from this point -- so the angles are measured here against the real
    # place, and the kernel's KPI is quoted alongside for comparison.
    sl, cl = np.sin(np.radians(lat0)), np.cos(np.radians(lat0))
    Nn0 = A_E / np.sqrt(1.0 - E2 * sl * sl)
    TGT = np.array([Nn0 * cl * np.cos(np.radians(lon0)),
                    Nn0 * cl * np.sin(np.radians(lon0)),
                    Nn0 * (1.0 - E2) * sl])

    # both columns use the same window: the footprint is displaced ~45 km from the
    # real target because the kernel aims at a spherical/geocentric point, and that
    # displacement is the thing worth seeing
    spans = [80.0, 80.0]
    fig = plt.figure(figsize=(11.0, 12.4))
    gs = fig.add_gridspec(3, 2, height_ratios=[1, 1, 0.62], hspace=0.28, wspace=0.22)

    acc = {(pr, col): [] for pr in range(2) for col in range(2)}
    for k in range(a.runs):
        for col, (lbl, kw, colr) in enumerate(CASES):
            d = run(th, seed=a.seed + k, **kw)
            lab, npass = passes(d['t'], d['vis'])
            for pr in range(min(2, npass)):
                sel = (lab == pr) & d['keep'] & d['vis'] & np.isfinite(d['ang'])
                for i in np.flatnonzero(sel):
                    th_e = OMEGA_E * d['t'][i]
                    ct, st = np.cos(th_e), np.sin(th_e)
                    # WGS84 target in the inertial frame at this instant
                    tgt_eci = np.array([ct * TGT[0] - st * TGT[1],
                                        st * TGT[0] + ct * TGT[1], TGT[2]])
                    los = tgt_eci - d['r'][i]
                    los /= np.linalg.norm(los)
                    bx = body_x(d['q'][i])
                    ang_true = np.degrees(np.arccos(np.clip(bx @ los, -1, 1))) * 3600
                    p = ellipsoid_hit(d['r'][i], bx)
                    if p is None:
                        continue
                    pe = np.array([ct * p[0] + st * p[1],
                                   -st * p[0] + ct * p[1], p[2]])
                    la, lo = geodetic(pe)
                    e, n = enu_from_target(lat0, lon0, la, lo)
                    acc[(pr, col)].append((e, n, ang_true, d['ang'][i]))

    for pr in range(2):
        for col in range(2):
            ax = fig.add_subplot(gs[pr, col])
            xy = acc[(pr, col)]
            if xy:
                e = np.array([v[0] for v in xy], float)
                n = np.array([v[1] for v in xy], float)
                ang = np.array([v[2] for v in xy], float)
                kpi = np.array([v[3] for v in xy], float)
                r = np.hypot(e, n)
                sc = ax.scatter(e, n, c=ang, s=3, cmap='viridis',
                                norm=matplotlib.colors.LogNorm(
                                    vmin=max(1.0, np.percentile(ang, 1)),
                                    vmax=min(4000.0, np.percentile(ang, 99.5))),
                                alpha=0.55, linewidths=0)
                for r_km in (20.0, 40.0, 60.0):
                    ax.add_patch(plt.Circle((0, 0), r_km, fill=False, lw=0.8,
                                            ls='--', color='#777777'))
                    ax.annotate('%g km' % r_km, (r_km * 0.72, -r_km * 0.72),
                                fontsize=7, color='#666666', rotation=-45,
                                ha='center', va='top')
                ax.plot(0, 0, marker='+', ms=13, mew=1.8, color='k', zorder=5)
                ax.annotate('centroid (%+.2f, %+.2f) km\n'
                            'r68 %.2f km   r95 %.2f km\n'
                            'angle to WGS84 target p50 %.0f"  p90 %.0f"\n'
                            '(kernel KPI, spherical target, p50 %.0f")'
                            % (np.median(e), np.median(n),
                               np.percentile(r, 68.3), np.percentile(r, 95.5),
                               np.percentile(ang, 50), np.percentile(ang, 90),
                               np.percentile(kpi, 50)),
                            (0.02, 0.02), xycoords='axes fraction', fontsize=7.5,
                            va='bottom',
                            bbox=dict(fc='white', ec='none', alpha=0.85, pad=2))
                fig.colorbar(sc, ax=ax, pad=0.015, fraction=0.045,
                             label='pointing error [arcsec]')
            ax.set_aspect('equal', adjustable='box')
            ax.set_xlim(-spans[col], spans[col])
            ax.set_ylim(-spans[col], spans[col])
            ax.set_title('%s — pass %d' % (CASES[col][0], pr + 1), fontsize=10)
            ax.grid(alpha=0.2)
            if pr == 1:
                ax.set_xlabel('east of target [km]')
            if col == 0:
                ax.set_ylabel('north of target [km]')

    # ---- locator: where the target is, with real coastlines -----------------
    axm = fig.add_subplot(gs[2, :], projection=ccrs.PlateCarree())
    axm.set_extent([lon0 - 6.0, lon0 + 6.0, lat0 - 5.0, lat0 + 5.0])
    axm.add_feature(cf.LAND, facecolor='#f4f1e8')
    axm.add_feature(cf.OCEAN, facecolor='#e8f1f7')
    axm.add_feature(cf.COASTLINE, lw=0.7)
    axm.add_feature(cf.BORDERS, lw=0.4, edgecolor='#888888')
    axm.add_feature(cf.LAKES, facecolor='#e8f1f7', edgecolor='#aaaaaa', lw=0.3)
    axm.plot(lon0, lat0, marker='+', ms=14, mew=2, color='k', transform=ccrs.PlateCarree())
    axm.annotate('target  %.3f N, %.3f E' % (lat0, lon0), (lon0, lat0),
                 xytext=(9, -14), textcoords='offset points', fontsize=8.5)
    gl = axm.gridlines(draw_labels=True, lw=0.4, color='#999999', alpha=0.6)
    gl.top_labels = gl.right_labels = False
    gl.xlabel_style = gl.ylabel_style = dict(size=8)
    axm.set_title('target location (WGS84, Natural Earth coastlines)', fontsize=9.5)

    fig.suptitle('Boresight footprint on the WGS84 ellipsoid, per pass and per '
                 'configuration\n%d runs — colour is the measured pointing angle, '
                 'not a distance conversion' % a.runs, fontsize=11.5)
    out = os.path.join(here, '..', 'results_opt', 'fig_pointing_map.png')
    fig.savefig(out, dpi=150, bbox_inches='tight')
    print('wrote %s' % out)
    for pr in range(2):
        for col in range(2):
            xy = acc[(pr, col)]
            if not xy:
                continue
            e = np.array([v[0] for v in xy], float)
            n = np.array([v[1] for v in xy], float)
            ang = np.array([v[2] for v in xy], float)
            r = np.hypot(e, n)
            print('%-18s pass %d: centroid (%+6.2f, %+6.2f) km  r68 %5.2f km  '
                  'r95 %5.2f km  angle p50 %4.0f"  p90 %4.0f"'
                  % (CASES[col][0], pr + 1, np.median(e), np.median(n),
                     np.percentile(r, 68.3), np.percentile(r, 95.5),
                     np.percentile(ang, 50), np.percentile(ang, 90)))


if __name__ == '__main__':
    main()