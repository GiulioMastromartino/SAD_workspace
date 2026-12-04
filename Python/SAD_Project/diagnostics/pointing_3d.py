"""3D version of the pointing map (Plotly), ground or sky plane.

The 2D `fig_pointing_map_ground_log` flattens the ground footprint onto a
log-radial plane: the radius encodes the ground distance, the colour the
pointing angle.  The reader has to decode two encodings, and near the limb a
small angle lands tens of km away (a 50" error can land 50 km out), so radius
is *not* proportional to angle there.

Two 3D modes:

* ``sky`` (default) -- x = along-track error [arcsec], y = cross-track error
  [arcsec], z = total pointing angle [arcsec].  By construction
  ``sqrt(x^2+y^2) = z``, so this is the consistent 3D pointing map (the same
  samples as `sky_coords`/`fig_pointing_map`).
* ``ground`` -- x = east [km], y = north [km], z = pointing error [arcsec,
  log].  Hover carries the target incidence and slant so the grazing geometry
  is visible (ground offset ~ angle * slant / cos(incidence)).

Pass 1 / pass 2 are separate traces; the target is the black cross at the
origin (ground mode).  Two-head case is the 12-state filter
(``PM.NST = 2``), matching `pointing_map --filter-heads 2`.

    PYTHONPATH=.:SAD_Project/python env/bin/python \
        -m SAD_Project.diagnostics.pointing_3d --seed 700454 --mode sky
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(__file__)
ROOT = os.path.join(HERE, '..', '..')
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(HERE, '..', 'python'))

import SAD_Project.optimization.bank_params as BP
import SAD_Project.optimization.pointing_map as PM

VECTOR = os.path.join(HERE, '..', 'results_opt',
                      'bank_result_bank4_twohead_v2.json')
DEFAULT_OUT = os.path.join(HERE, '..', 'results_opt',
                           'fig_pointing_map_3d.html')


def theta(path=VECTOR):
    J = json.load(open(path))
    names, _, _ = BP.space(4)
    return np.array([J['params'][n] for n in names], float)


def collect(th, seed, runs, dt=0.2, roll=False):
    """Ground and sky-plane samples, two-head 12-state design point."""
    PM.NST = 2                     # the point_map CLI default is 2; match it
    lat0 = float(PM.C.EARTH_TARGET_LAT_DEG)
    lon0 = float(PM.C.EARTH_TARGET_LON_DEG)
    lat = np.radians(lat0); lon = np.radians(lon0)
    nrm = np.array([np.cos(lat) * np.cos(lon),
                    np.cos(lat) * np.sin(lon), np.sin(lat)])
    out = {1: {k: [] for k in ('e', 'n', 'ang', 't', 'z', 'inc', 'slant',
                               'u1', 'u2')},
           2: {k: [] for k in ('e', 'n', 'ang', 't', 'z', 'inc', 'slant',
                               'u1', 'u2')}}
    for k in range(runs):
        t, q, rv, vis, keep = PM.run(th, dt=dt, seed=seed + k,
                                     ctrl_est=True, two=True, roll=roll)
        u1, u2, ang_sky = PM.sky_coords(t, q, rv)
        lab, wins = PM.passes(t, vis)
        for pr in range(min(2, len(wins))):
            t0_pass = t[wins[pr][0]]
            for i in np.flatnonzero((lab == pr) & keep):
                bx = PM.body_x(q[i])
                p = PM.ellipsoid_hit(rv[i], bx)
                if p is None:
                    continue
                th_e = PM.OMEGA_E * t[i]
                ct, st = np.cos(th_e), np.sin(th_e)
                pe = np.array([ct * p[0] + st * p[1],
                               -st * p[0] + ct * p[1], p[2]])
                la, lo = PM.geodetic(pe)
                e, n = PM.enu_km(lat0, lon0, la, lo)          # km
                los = PM.los_unit(np.array([t[i]]), rv[i:i + 1])[0]
                ang = np.degrees(np.arccos(np.clip(bx @ los, -1.0, 1.0))) * 3600.0
                inc = np.degrees(np.arccos(np.clip(los @ nrm, -1.0, 1.0)))
                slant = np.linalg.norm(PM.TGT - rv[i]) / 1e3
                d = out[pr + 1]
                d['e'].append(float(e)); d['n'].append(float(n))
                d['ang'].append(float(ang)); d['t'].append(float(t[i]))
                d['z'].append(float(t[i] - t0_pass))
                d['inc'].append(float(inc)); d['slant'].append(float(slant))
                d['u1'].append(float(u1[i])); d['u2'].append(float(u2[i]))
        # sanity: the sky-plane radius equals the angle to ~1e-9
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=700454,
                    help='MC seed (700454 = best pass-1+2 r95)')
    ap.add_argument('--runs', type=int, default=1)
    ap.add_argument('--roll', action='store_true',
                    help='roll-avoid 90 deg @ 2 deg/s (the _roll figure)')
    ap.add_argument('--mode', choices=('sky', 'ground', 'time'), default='sky')
    ap.add_argument('--vector', default=VECTOR)
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    if a.out is None:
        if a.mode == 'time':
            name = 'fig_pointing_map_ground_log_time%s_3d.html' % (
                '_roll' if a.roll else '')
        else:
            name = 'fig_pointing_map_%s_3d.html' % a.mode
        a.out = os.path.join(HERE, '..', 'results_opt', name)

    import plotly.graph_objects as go

    th = theta(a.vector)
    data = collect(th, a.seed, a.runs, roll=a.roll)
    fig = go.Figure()
    if a.mode == 'time':
        for pr in (1, 2):
            d = data[pr]
            if not d['e']:
                continue
            e = np.asarray(d['e']); n = np.asarray(d['n'])
            ang = np.asarray(d['ang']); z = np.asarray(d['z'])
            r = np.maximum(np.hypot(e, n) * 1e3, 1.0)   # metres, floor 1 m
            rho = np.log10(r); az = np.arctan2(n, e)
            x = rho * np.cos(az); y = rho * np.sin(az)
            mk = dict(size=2.0, color=ang, colorscale='Viridis',
                      opacity=0.7, line=dict(width=0))
            if pr == 1:
                mk['colorbar'] = dict(title='error [arcsec]', thickness=14)
            else:
                mk['showscale'] = False
            fig.add_trace(go.Scatter3d(
                x=x, y=y, z=z, mode='markers', marker=mk,
                name='pass %d' % pr,
                customdata=np.column_stack([e, n, r / 1e3, ang,
                                            np.asarray(d['t'])]),
                hovertemplate=('pass %d<br>east %%{customdata[0]:.2f} km'
                               '<br>north %%{customdata[1]:.2f} km'
                               '<br>radius %%{customdata[2]:.3f} km'
                               '<br>error %%{customdata[3]:.1f}"'
                               '<br>t=%%{customdata[4]:.1f} s'
                               '<extra></extra>' % pr)))
        for r_m in (1.0, 10.0, 100.0, 1e3, 1e4, 1e5):
            rr = np.log10(r_m); th = np.linspace(0.0, 2.0 * np.pi, 120)
            fig.add_trace(go.Scatter3d(
                x=rr * np.cos(th), y=rr * np.sin(th),
                z=np.zeros_like(th), mode='lines',
                line=dict(color='#888888', width=1), showlegend=False,
                hoverinfo='skip'))
        fig.add_trace(go.Scatter3d(
            x=[0.0], y=[0.0], z=[0.0], mode='markers+text',
            marker=dict(size=6, color='black', symbol='cross'),
            text=['target'], textposition='top center', showlegend=False,
            hoverinfo='skip'))
        fig.update_layout(
            title=dict(
                text=('Ground pointing map, 3D (time) — roll 90 @ 2 deg/s, '
                      'seed %d, %d runs'
                      '<br><span style="font-size:11px;color:#555">'
                      'x/y log10(radius / 1 m), east/north · '
                      'z time since pass start [s] · colour error [" ]'
                      '</span>' % (a.seed, a.runs)),
                x=0.5, xanchor='center', font=dict(size=15)),
            scene=dict(
                xaxis=dict(title='log radius, east'),
                yaxis=dict(title='log radius, north'),
                zaxis=dict(title='time since pass start [s]'),
                camera=dict(eye=dict(x=1.6, y=-1.6, z=1.0)),
                aspectmode='manual',
                aspectratio=dict(x=1.0, y=1.0, z=1.1)),
            legend=dict(x=0.02, y=0.92),
            margin=dict(l=40, r=0, t=110, b=0),
            template='plotly_white')
        fig.write_html(a.out, include_plotlyjs=True, full_html=True)
        print('wrote %s (%d + %d points)'
              % (a.out, len(data[1]['e']), len(data[2]['e'])))
        return

    colors = {1: '#1f77b4', 2: '#d62728'}
    sky = (a.mode == 'sky')
    for pr in (1, 2):
        d = data[pr]
        if not d['e']:
            continue
        if sky:
            x = np.asarray(d['u1']); y = np.asarray(d['u2'])
            z = np.asarray(d['ang'])
            hover = ('pass %d<br>along %%{x:.1f}\"<br>cross %%{y:.1f}\"'
                     '<br>error %%{z:.1f}\"<br>t=%%{customdata:.1f} s'
                     '<extra></extra>' % pr)
        else:
            x = np.asarray(d['e']); y = np.asarray(d['n'])
            z = np.asarray(d['ang'])
            inc = np.asarray(d['inc']); slant = np.asarray(d['slant'])
            hover = ('pass %d<br>east %%{x:.2f} km<br>north %%{y:.2f} km'
                     '<br>error %%{z:.1f}\"<br>incidence %%{customdata[0]:.1f} deg'
                     '<br>slant %%{customdata[1]:.0f} km'
                     '<br>t=%%{customdata[2]:.1f} s<extra></extra>' % pr)
        cd = (np.column_stack([inc, slant, np.asarray(d['t'])])
              if not sky else np.asarray(d['t']))
        fig.add_trace(go.Scatter3d(
            x=x, y=y, z=z, mode='markers',
            marker=dict(size=2.2, color=colors[pr], opacity=0.65,
                        line=dict(width=0)),
            name='pass %d' % pr, customdata=cd, hovertemplate=hover))

    if not sky:
        fig.add_trace(go.Scatter3d(
            x=[0.0], y=[0.0], z=[1.0], mode='markers+text',
            marker=dict(size=6, color='black', symbol='cross'),
            text=['target'], textposition='top center', showlegend=False,
            hoverinfo='skip'))

    if sky:
        zaxis = dict(title='total pointing angle [arcsec]')
        xlab = 'along-track error [arcsec]'
        ylab = 'cross-track error [arcsec]'
        sub = ('x along-track ["] · y cross-track ["] · z total angle ["] — '
               'radius = angle by construction')
    else:
        zaxis = dict(title='pointing error [arcsec, log]', type='log',
                     tickvals=[1, 2, 5, 10, 20, 50, 100, 200],
                     ticktext=['1', '2', '5', '10', '20', '50', '100', '200'])
        xlab = 'east [km]'
        ylab = 'north [km]'
        sub = ('x east [km] · y north [km] · z error [", log] — ground offset '
               'is angle × slant / cos(incidence), ill-conditioned at the limb')

    fig.update_layout(
        title=dict(
            text=('Pointing map, 3D (%s) — two heads 12-state, 0.2 s, seed %d'
                  '<br><span style="font-size:11px;color:#555">%s</span>'
                  % (a.mode, a.seed, sub)),
            x=0.5, xanchor='center', font=dict(size=15)),
        scene=dict(
            xaxis=dict(title=xlab),
            yaxis=dict(title=ylab),
            zaxis=zaxis,
            camera=dict(eye=dict(x=1.6, y=-1.6, z=0.9)),
            aspectmode='manual',
            aspectratio=dict(x=1.0, y=1.0, z=0.7),
        ),
        legend=dict(x=0.02, y=0.90),
        margin=dict(l=0, r=0, t=110, b=0),
        template='plotly_white',
    )
    fig.write_html(a.out, include_plotlyjs=True, full_html=True)
    print('wrote %s (%d + %d points)'
          % (a.out, len(data[1]['e']), len(data[2]['e'])))


if __name__ == '__main__':
    main()