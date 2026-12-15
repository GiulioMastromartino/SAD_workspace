"""Screen bounded orbit-phasing trajectories against a usable pass every orbit."""
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np
from scipy.spatial.transform import Rotation

from SAD_Project.diagnostics.compare_original_feedback import PROJECT, SEED, build_pointing_batch
from SAD_Project.diagnostics import validate_calibration_each_orbit as cal
from SAD_Project.optimization import pointing_map as pm

MIN_ELEVATION = 5.
MIN_DWELL = 60.
RADIUS_LIMIT = 5000.
RUNS = 4
PILOT_SEED = 991500
CANDIDATES = [(0., 0.)] + list(product((-1500., -750., 750., 1500.), (3., 8.)))


def geometry(result, period):
    t = np.asarray(result['hist_t'])
    r = np.asarray(result['hist_r']).reshape(-1, 3)
    v = np.asarray(result['hist_v']).reshape(-1, 3)
    earth = Rotation.from_rotvec(np.column_stack((0*t, 0*t, t*pm.OMEGA_E)))
    target = earth.apply(pm.TGT)
    lat, lon = np.deg2rad([pm.C.EARTH_TARGET_LAT_DEG, pm.C.EARTH_TARGET_LON_DEG])
    up = earth.apply([np.cos(lat)*np.cos(lon), np.cos(lat)*np.sin(lon), np.sin(lat)])
    ray = r - target
    el = np.rad2deg(np.arcsin(np.clip(
        np.einsum('ij,ij->i', ray, up)/np.linalg.norm(ray, axis=1), -1., 1.)))
    normal = np.cross(r, v)
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    target_unit = target / np.linalg.norm(target, axis=1, keepdims=True)
    plane_sep = np.rad2deg(np.arcsin(np.clip(abs(np.einsum('ij,ij->i', normal, target_unit)), 0., 1.)))
    rows = []
    dt = np.diff(np.r_[0., t])
    for i in range(10):
        orbit = (t >= i*period) & (t < (i+1)*period)
        good = orbit & (el >= MIN_ELEVATION)
        edges = np.flatnonzero(np.diff(np.r_[False, good, False]))
        dwell = max((float(dt[a:b].sum()) for a, b in zip(edges[::2], edges[1::2])), default=0.)
        rows.append(dict(orbit=i+1, peak_elevation_deg=float(el[orbit].max()),
                         longest_above_5deg_s=dwell, usable=dwell >= MIN_DWELL))
    return rows, t, plane_sep


def pilot(candidate, period, windows):
    import sad_py

    offset, end_orbit = candidate
    bp = build_pointing_batch('Low-elevation intercept', False, 50., True, True)
    bp.maneuver_t0_s = bp.maneuver_t2_s = 0.
    bp.maneuver_starts_s = [w[0] for w in windows]
    bp.phase_semimajor_offset_m = offset
    bp.phase_start_s = 120.
    bp.phase_end_s = end_orbit*period
    bp.track_duration_s = 10*period
    bp.record_history = True
    result = sad_py.run_mission_batch(1, PILOT_SEED, bp)
    rows, t, plane = geometry(result, period)
    radius = np.linalg.norm(np.asarray(result['hist_r']).reshape(-1, 3), axis=1)
    screen = None
    if offset == 0:
        # Optimistic near-circular plane-turn screen: free along-track phase,
        # largest allowed radius, and all commanded acceleration spent on
        # rotating the plane at the nominal tangential speed.
        maximum_radius = bp.R_ORBIT + RADIUS_LIMIT
        angle = np.deg2rad(MIN_ELEVATION)
        cone = np.rad2deg(np.arccos(np.linalg.norm(pm.TGT)/maximum_radius*np.cos(angle))-angle)
        required = np.maximum(0., plane-cone)
        ceiling = np.rad2deg(bp.orbit_hold_max_accel*t/np.sqrt(bp.MU/bp.R_ORBIT))
        screen = []
        for i in range(10):
            sel = (t >= i*period) & (t < (i+1)*period)
            screen.append(dict(orbit=i+1, minimum_plane_turn_deg=float(required[sel].min()),
                               minimum_required_minus_ceiling_deg=float((required-ceiling)[sel].min())))
    return dict(
        offset_m=offset, restore_after_orbit=end_orbit if offset else None,
        fuel_kg=float(result['fuel_used'][0]), failed=int(result['failed'][0]),
        max_radius_offset_m=float(np.max(radius-bp.R_ORBIT)),
        usable_orbits=sum(r['usable'] for r in rows), orbits=rows, plane_turn_screen=screen,
    )


def validate(i, period, windows, offset, end_orbit):
    original = cal.summarize

    def summarize(result, period_s, radius):
        report = original(result, period_s, radius)
        geometric, _, _ = geometry(result, period_s)
        for out, geom in zip(report['orbits'], geometric):
            out.update(geom)
        return report

    cal.summarize = summarize
    try:
        result = cal.run(i, period, windows, offset, True, 120., period*end_orbit)
    finally:
        cal.summarize = original
    return result['arms'][cal.NAMES[1]]


def main():
    out = PROJECT / 'Python/SAD_Project/results_diagnostics/ground_orbit_access_optimization'
    out.mkdir(parents=True, exist_ok=True)
    saved = json.loads((PROJECT / 'Python/SAD_Project/results_diagnostics/ground_calibration_each_orbit'
                        / 'summary.json').read_text())
    period = saved['period_s']
    windows = [(r['maneuver_start_s'], r['correction_epoch_s']) for r in saved['orbits']]
    with ProcessPoolExecutor(max_workers=4) as pool:
        trials = [pool.submit(pilot, candidate, period, windows) for candidate in CANDIDATES]
        screened = [f.result() for f in trials]
        valid = [s for s in screened if not s['failed'] and s['max_radius_offset_m'] <= RADIUS_LIMIT]
        if not valid:
            raise RuntimeError('No candidate passed the pilot radius and completion checks')
        feasible = [s for s in valid if s['usable_orbits'] == 10]
        # If no candidate meets the hard requirement, maximize the number of
        # usable orbits, then minimize fuel. Report that fallback separately.
        chosen = min(feasible or valid, key=lambda s: (-s['usable_orbits'], s['fuel_kg']))
        print('Pilot scores', [(s['offset_m'], s['restore_after_orbit'], s['usable_orbits'],
                                s['fuel_kg'], s['max_radius_offset_m']) for s in screened], flush=True)
        print('Selected', chosen['offset_m'], chosen['restore_after_orbit'], flush=True)
        jobs = [pool.submit(validate, i, period, windows, chosen['offset_m'],
                            chosen['restore_after_orbit'] or 0.) for i in range(RUNS)]
        results = []
        for i, job in enumerate(jobs, 1):
            results.append(job.result())
            print(f'Ten-orbit validation seeds complete {i}/{RUNS}', flush=True)

    per_orbit = []
    for i in range(10):
        rows = [r['orbits'][i] for r in results]
        cover = [r['coverage_pct'] for r in rows if r['coverage_pct'] is not None]
        per_orbit.append(dict(orbit=i+1, usable_seeds=sum(r['usable'] for r in rows),
                              mean_longest_usable_s=float(np.mean([r['longest_above_5deg_s'] for r in rows])),
                              mean_access_s=float(np.mean([r['visible_s'] for r in rows])),
                              mean_coverage_pct=float(np.mean(cover)) if cover else None))
    summary = dict(
        pilot_seed=PILOT_SEED, validation_seed=SEED, runs=RUNS, radius_limit_m=RADIUS_LIMIT,
        requirement=dict(elevation_deg=MIN_ELEVATION, continuous_dwell_s=MIN_DWELL),
        feasible_pilot_candidates=len(feasible), selected=chosen, pilot=screened,
        median_validation_fuel_kg=float(np.median([r['fuel_kg'] for r in results])),
        max_validation_radius_offset_m=max(r['max_radius_above_reference_m'] for r in results),
        seeds_with_ten_usable_orbits=sum(all(row['usable'] for row in r['orbits']) for r in results),
        validation_orbits=per_orbit, per_seed=results,
    )
    (out / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
    with (out / 'runs.csv').open('w', newline='') as stream:
        writer=csv.writer(stream)
        writer.writerow(['seed','orbit','peak_deg','longest_above_5deg_s','usable',
                         'geometric_access_s','coverage_50m_pct','fuel_kg','max_radius_offset_m'])
        for i, r in enumerate(results):
            for row in r['orbits']:
                writer.writerow([SEED+i,row['orbit'],row['peak_elevation_deg'],
                                 row['longest_above_5deg_s'],row['usable'],row['visible_s'],
                                 row['coverage_pct'],r['fuel_kg'],r['max_radius_above_reference_m']])
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(8,4),layout='constrained')
    x=np.arange(1,11)
    bars=ax.bar(x,[r['mean_longest_usable_s'] for r in per_orbit],
                color='#005A9C',edgecolor='#252525',hatch='//')
    ax.bar_label(bars,fmt='%.0f',padding=2,fontsize=8)
    ax.axhline(MIN_DWELL,color='#262626',linestyle='--',label='60 s minimum')
    ax.set(xticks=x,xlabel='Nominal orbit',ylabel='Mean longest interval above 5° [s]',
           title=f'Lowest-fuel fallback · {RUNS} ten-orbit validation seeds')
    ax.grid(axis='y',alpha=.2)
    ax.legend()
    fig.savefig(PROJECT / 'Report/Figures/fig_ground_orbit_access_optimization.png',dpi=180)
    print(json.dumps({k:v for k,v in summary.items() if k not in ('pilot','per_seed')},indent=2))


if __name__ == '__main__':
    main()
