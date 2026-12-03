"""3D version of the ground pointing map (Plotly).

The 2D `fig_pointing_map_ground_log` flattens the ground footprint onto a
log-radial plane: the radius encodes the ground distance, the colour the
pointing angle.  The reader has to decode two encodings at once, and the
decades of ground radius dominate the shape.

This script keeps the same samples and adds the measured angle as the third
axis: x = east [km], y = north [km], z = pointing error [arcsec] (log).  Pass 1
and pass 2 are separate traces; hover gives the mission time.  The target is
the black cross at the origin.

    PYTHONPATH=.:SAD_Project/python env/bin/python \
        -m SAD_Project.diagnostics.pointing_3d --seed 700454

Writes `results_opt/fig_pointing_map_ground_3d.html` (self-contained).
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
                           'fig_pointing_map_ground_3d.html')


def theta(path=VECTOR):
    J = json.load(open(path))
    names, _, _ = BP.space(4)
    return np.array([J['params'][n] for n in names], float)


def collect(th, seed, runs, dt=0.2):
    """Same extraction as pointing_map.ground_log_figure, two-head case."""
    lat0 = float(PM.C.EARTH_TARGET_LAT_DEG)
    lon0 = float(PM.C.EARTH_TARGET_LON_DEG)
    out = {1: dict(e=[], n=[], ang=[], t=[]),
           2: dict(e=[], n=[], ang=[], t=[])}
    for k in range(runs):
        t, q, rv, vis, keep = PM.run(th, dt=dt, seed=seed + k,
                                     ctrl_est=True, two=True)
        lab, wins = PM.passes(t, vis)
        for pr in range(min(2, len(wins))):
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
                d = out[pr + 1]
                d['e'].append(float(e)); d['n'].append(float(n))
                d['ang'].append(float(ang)); d['t'].append(float(t[i]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=700454,
                    help='MC seed (700454 = best pass-1+2 r95)')
    ap.add_argument('--runs', type=int, default=1)
    ap.add_argument('--vector', default=VECTOR)
    ap.add_argument('--out', default=DEFAULT_OUT)
    a = ap.parse_args()

    import plotly.graph_objects as go

    th = theta(a.vector)
    data = collect(th, a.seed, a.runs)
    fig = go.Figure()
    colors = {1: '#1f77b4', 2: '#d62728'}
    for pr in (1, 2):
        d = data[pr]
        if not d['e']:
            continue
        e = np.asarray(d['e']); n = np.asarray(d['n']); z = np.asarray(d['ang'])
        fig.add_trace(go.Scatter3d(
            x=e, y=n, z=z, mode='markers',
            marker=dict(size=2.2, color=colors[pr], opacity=0.65,
                        line=dict(width=0)),
            name='pass %d' % pr,
            customdata=np.asarray(d['t']),
            hovertemplate=('pass %d<br>east %%{x:.2f} km<br>'
                           'north %%{y:.2f} km<br>'
                           'error %%{z:.1f}\"<br>t=%%{customdata:.1f} s'
                           '<extra></extra>' % pr),
        ))

    fig.add_trace(go.Scatter3d(
        x=[0.0], y=[0.0], z=[1.0], mode='markers+text',
        marker=dict(size=6, color='black', symbol='cross'),
        text=['target'], textposition='top center', showlegend=False,
        hoverinfo='skip'))

    fig.update_layout(
        title=dict(
            text=('Ground pointing map, 3D — two heads, 0.2 s, seed %d'
                  '<br><span style="font-size:11px;color:#555">'
                  'x east [km] · y north [km] · z pointing error '
                  '[arcsec, log]</span>' % a.seed),
            x=0.5, xanchor='center', font=dict(size=15)),
        scene=dict(
            xaxis=dict(title='east [km]'),
            yaxis=dict(title='north [km]'),
            zaxis=dict(title='pointing error [arcsec, log]', type='log',
                       tickvals=[1, 2, 5, 10, 20, 50, 100, 200],
                       ticktext=['1', '2', '5', '10', '20', '50', '100',
                                 '200']),
            camera=dict(eye=dict(x=1.6, y=-1.6, z=0.9)),
            aspectmode='manual',
            aspectratio=dict(x=1.0, y=1.0, z=0.7),
        ),
        legend=dict(x=0.02, y=0.90),
        margin=dict(l=0, r=0, t=100, b=0),
        template='plotly_white',
    )
    fig.write_html(a.out, include_plotlyjs=True, full_html=True)
    print('wrote %s (%d + %d points)'
          % (a.out, len(data[1]['e']), len(data[2]['e'])))


if __name__ == '__main__':
    main()