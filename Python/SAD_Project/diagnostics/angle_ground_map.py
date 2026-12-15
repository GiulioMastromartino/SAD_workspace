"""The metre cost of a pointing error, as a filled map per frame.

At a selected truth frame the geometry is known: spacecraft position, the line
of sight to the target, and the two sky axes of the pointing map.  For every
point (x, y) of the +/-100 arcsec disc this script *synthesises* the ray the
boresight would follow if it were offset by that much, intersects it with the
WGS84 ellipsoid and measures the ground distance from the target.  The result
is a filled disc whose colour is metres: iso-distance bands, not samples.

Ten frames per pass, one panel per frame, two images (pass 1, pass 2).

    python -m SAD_Project.diagnostics.angle_ground_map --runs 1 --frames 10
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'python'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'Python'))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LogNorm
from matplotlib.ticker import LogLocator

import SAD_Project.optimization.pointing_map as PM
import SAD_Project.optimization.bank_params as BP

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
RESULTS = os.path.join(HERE, '..', 'results_diagnostics')
FIGS = os.path.join(ROOT, 'Report', 'Figures')
VECTOR = os.path.join(HERE, '..', 'results_opt',
                      'bank_result_bank4_twohead_v2.json')

WINDOW_AS = 100.0          # radius of the disc
GRID = 201                 # cells per axis, 1 arcsec each
A_E, B_E = PM.A_E, PM.B_E


def design_theta():
    J = json.load(open(VECTOR))
    names, _, _ = BP.space(4)
    return np.array([J['params'][n] for n in names], float)


def sky_basis(t, rv):
    """Line of sight and the two sky axes of pointing_map.sky_coords."""
    los = PM.los_unit(t, rv)
    dlos = np.gradient(los, t, axis=0)
    u1 = dlos - los * np.sum(dlos * los, axis=1)[:, None]
    n1 = np.linalg.norm(u1, axis=1)
    good = n1 > 1e-12
    u1[good] /= n1[good][:, None]
    u1[~good] = [1.0, 0.0, 0.0]
    u2 = np.cross(los, u1)
    return los, u1, u2


def ground_field(t, r_eci, los, u1, u2, n=GRID, radius=WINDOW_AS):
    """Ground distance [m] of the intercept for every (x, y) in the disc.

    The direction for a sky offset (x, y) is ``los + x*u1 + y*u2`` normalised;
    the ray is intersected with the WGS84 ellipsoid in ECEF and the distance is
    measured from the target.  Outside the disc the map is masked, and a ray
    that misses the Earth stays NaN.
    """
    ax = np.linspace(-radius, radius, n)
    X, Y = np.meshgrid(ax, ax)
    disc = (X ** 2 + Y ** 2) <= radius ** 2 + 1e-9

    # ECI -> ECEF for this epoch.
    th = PM.OMEGA_E * float(t)
    ct, st = np.cos(th), np.sin(th)
    R = np.array([[ct, st, 0.0], [-st, ct, 0.0], [0.0, 0.0, 1.0]])

    a = (X.ravel() / PM.AS)[:, None]
    b = (Y.ravel() / PM.AS)[:, None]
    d_eci = los[None, :] + a * u1[None, :] + b * u2[None, :]
    d_eci /= np.linalg.norm(d_eci, axis=1)[:, None]
    d = d_eci @ R.T                      # rotate each direction into ECEF
    p = R @ np.asarray(r_eci, float)

    M = np.array([1.0 / A_E ** 2, 1.0 / A_E ** 2, 1.0 / B_E ** 2])
    A = np.sum(M * d * d, axis=1)
    B = 2.0 * np.sum(M * p * d, axis=1)
    C = float(np.sum(M * p * p)) - 1.0
    disc_q = B * B - 4.0 * A * C
    ok = disc_q > 0.0
    s = np.full_like(A, np.nan)
    s[ok] = (-B[ok] - np.sqrt(disc_q[ok])) / (2.0 * A[ok])
    ok &= s > 0.0
    hit = p[None, :] + s[:, None] * d
    dist = np.full(A.shape, np.nan)
    dist[ok] = np.linalg.norm(hit[ok] - PM.TGT[None, :], axis=1)

    out = np.full(X.size, np.nan)
    out[disc.ravel()] = dist[disc.ravel()]
    return out.reshape(X.shape), s


def frames_of_pass(t, rv, lab, keep, pr, n_frames, min_elev=2.0):
    """n_frames evenly spaced across the pass, above ``min_elev`` degrees.

    Below ~2 deg the 100 arcsec disc starts to cut the limb and the outer part
    of the map has no intercept at all, so those frames are not selectable.
    """
    idx = np.flatnonzero((lab == pr) & keep)
    if not idx.size:
        return idx
    elev = np.array([PM.target_elevation_deg(t[i], rv[i]) for i in idx])
    idx = idx[elev >= min_elev]
    if idx.size <= n_frames:
        return idx
    return idx[np.linspace(0, idx.size - 1, n_frames).round().astype(int)]


def collect(th, seed, n_frames):
    t, q, rv, vis, keep = PM.run(th, dt=0.2, seed=seed, ctrl_est=True,
                                 two=True)
    los, u1v, u2v = sky_basis(t, rv)
    x1, x2, ang = PM.sky_coords(t, q, rv)
    lab, wins = PM.passes(t, vis)
    out = {}
    for pr in range(min(2, len(wins))):
        frames = []
        for i in frames_of_pass(t, rv, lab, keep, pr, n_frames):
            field, _ = ground_field(t[i], rv[i], los[i], u1v[i], u2v[i])
            gp = PM.ground_pointing(t[i], rv[i], PM.body_x(q[i]))
            phase = PM.OMEGA_E * t[i]
            x, y, z = PM.TGT
            target = np.array([np.cos(phase)*x - np.sin(phase)*y,
                               np.sin(phase)*x + np.cos(phase)*y, z])
            frames.append(dict(
                t=float(t[i]),
                range_m=float(np.linalg.norm(target - rv[i])),
                u1=float(x1[i]), u2=float(x2[i]),
                ang=float(np.hypot(x1[i], x2[i])),
                dist_actual=(float(gp['ground_distance_m'])
                             if gp['valid'] else float('nan')),
                elev=float(PM.target_elevation_deg(t[i], rv[i])),
                filled=float(np.isfinite(field[np.hypot(*np.meshgrid(
                    np.linspace(-WINDOW_AS, WINDOW_AS, GRID),
                    np.linspace(-WINDOW_AS, WINDOW_AS, GRID))) <= WINDOW_AS]).mean()),
                field=field))
        out[pr + 1] = frames
    return out


def figure(frames, vmin, vmax, path, title):
    fig, axs = plt.subplots(2, 5, figsize=(12.8, 5.3))
    cmap = plt.get_cmap('viridis')
    cmap.set_bad('white')
    norm = LogNorm(vmin=vmin, vmax=vmax)
    for k, f in enumerate(frames):
        ax = axs.flat[k]
        ax.imshow(f['field'], origin='lower',
                  extent=[-WINDOW_AS, WINDOW_AS, -WINDOW_AS, WINDOW_AS],
                  cmap=cmap, norm=norm, interpolation='bilinear',
                  zorder=0)
        for r in (25, 50, 75, 100):
            ax.add_patch(plt.Circle((0, 0), r, fill=False, lw=0.55, ls='--',
                                    color='white', alpha=0.45, zorder=2))
        ax.set_xlim(-WINDOW_AS, WINDOW_AS)
        ax.set_ylim(-WINDOW_AS, WINDOW_AS)
        ax.set_aspect('equal')
        ax.tick_params(labelsize=7)
        ax.set_title(f"t = {f['t']:.0f} s", fontsize=8.5)
        txt = (f"elev {f['elev']:.1f}°\n"
               f"100″ → {f['edge_m']:,.0f} m")
        if np.isfinite(f['ang']) and f['ang'] <= WINDOW_AS:
            txt += (f"\nactual {f['ang']:.1f}″ → {f['dist_actual']:,.0f} m")
        ax.text(0.035, 0.965, txt, transform=ax.transAxes, fontsize=6.4,
                va='top', ha='left', color='0.1', zorder=5,
                bbox=dict(boxstyle='round,pad=0.18', fc='white', ec='none',
                          alpha=0.75))
        if k % 5 == 0:
            ax.set_ylabel('u₂ cross-track [arcsec]', fontsize=7.5)
        if k >= 5:
            ax.set_xlabel('u₁ along-track [arcsec]', fontsize=7.5)
    sm = ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cb = fig.colorbar(sm, ax=axs, fraction=0.02, pad=0.015, extend='max')
    cb.set_label('ground distance of the intercept [m] (log)', fontsize=8)
    cb.ax.tick_params(labelsize=7)
    cb.ax.yaxis.set_major_locator(LogLocator(subs=(1.0,)))
    cb.ax.yaxis.set_minor_locator(LogLocator(subs=()))
    cb.ax.yaxis.set_major_formatter(
        matplotlib.ticker.FuncFormatter(lambda v, _: f'{v:,.0f}'))
    fig.suptitle(title, fontsize=10)
    fig.savefig(path, bbox_inches='tight')
    fig.savefig(path.replace('.pdf', '.png'), dpi=150, bbox_inches='tight')
    print('wrote', path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', type=int, default=1,
                    help='how many truth missions to walk (default 1)')
    ap.add_argument('--frames', type=int, default=10)
    ap.add_argument('--seed', type=int, default=4242)
    ap.add_argument('--tag', default='')
    a = ap.parse_args()

    th = design_theta()
    PM.NST = 2
    ax = np.linspace(-WINDOW_AS, WINDOW_AS, GRID)
    X, Y = np.meshgrid(ax, ax)
    ring = np.abs(np.hypot(X, Y) - WINDOW_AS) < 0.75
    maps = {1: [], 2: []}
    for k in range(a.runs):
        got = collect(th, a.seed + k, a.frames)
        for pi in (1, 2):
            for f in got.get(pi, []):
                vals = f['field'][ring & np.isfinite(f['field'])]
                f['edge_m'] = float(np.nanmax(vals)) if vals.size else np.nan
                f['run'] = k
                maps[pi].append(f)
        print('run %d: %s' % (k, {p: len(v) for p, v in got.items()}))
        sys.stdout.flush()

    allv = np.concatenate([f['field'][np.isfinite(f['field'])]
                           for pi in (1, 2) for f in maps[pi]])
    allv = allv[allv > 0]
    # Fixed decades so a colour means the same metres in every panel.
    vmin, vmax = 10.0, 1.0e5
    print('field range %.0f .. %.0f m; colour %.0f .. %.0f m'
          % (np.nanmin(allv), np.nanmax(allv), vmin, vmax))

    with open(os.path.join(RESULTS, f'angle_ground_map{a.tag}.json'), 'w') as f:
        json.dump(dict(seed=a.seed, frames=a.frames, grid=GRID,
                       window_as=WINDOW_AS, vmin_m=vmin, vmax_m=vmax,
                       passes={str(pi): [dict(
                           run=q['run'], t=q['t'], elev=q['elev'],
                           actual_as=q['ang'],
                           actual_m=q['dist_actual'], edge_m=q['edge_m'])
                           for q in maps[pi]] for pi in (1, 2)}), f, indent=1)

    for pi in (1, 2):
        figure(maps[pi], vmin, vmax,
               os.path.join(FIGS, f'fig_angle_ground_pass{pi}{a.tag}.pdf'),
               f'Metre cost of a pointing error, one panel per truth frame — '
               f'pass {pi}')


if __name__ == '__main__':
    main()
