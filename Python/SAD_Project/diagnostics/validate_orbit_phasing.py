"""Plan a bounded phasing offset, then compare ten-orbit calibrated missions."""
import csv
import json
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
from scipy.spatial.transform import Rotation

from SAD_Project.diagnostics.compare_original_feedback import PROJECT, SEED, build_pointing_batch
from SAD_Project.diagnostics.validate_calibration_each_orbit import NAMES as CAL_NAMES, plan, run

RUNS = 4
PILOT_SEED = 991500
NAMES = ('Nominal orbit', 'Phased orbit')


def geometry(result, period):
    from SAD_Project.optimization import pointing_map as pm

    t = np.asarray(result['hist_t'])
    r = np.asarray(result['hist_r']).reshape(-1, 3)
    earth = Rotation.from_rotvec(np.column_stack((0*t, 0*t, pm.OMEGA_E*t)))
    target = earth.apply(pm.TGT)
    lat, lon = np.deg2rad([pm.C.EARTH_TARGET_LAT_DEG, pm.C.EARTH_TARGET_LON_DEG])
    up = earth.apply([np.cos(lat)*np.cos(lon), np.cos(lat)*np.sin(lon), np.sin(lat)])
    vec = r-target
    elevation = np.rad2deg(np.arcsin(np.clip(
        np.einsum('ij,ij->i', vec, up)/np.linalg.norm(vec, axis=1), -1., 1.)))
    third = (t >= 2*period) & (t < 3*period)
    return float(elevation[third].max()), float(np.diff(np.r_[0., t])[third & (elevation > 0)].sum())


def screen(offset, period, windows):
    import sad_py

    bp = build_pointing_batch('Low-elevation intercept', False, 50., True, True)
    bp.maneuver_t0_s = bp.maneuver_t2_s = 0.
    bp.maneuver_starts_s = [w[0] for w in windows]
    bp.phase_semimajor_offset_m = offset
    bp.phase_start_s = 120.
    bp.phase_end_s = 3*period
    bp.track_duration_s = 3*period
    bp.record_history = True
    result = sad_py.run_mission_batch(1, PILOT_SEED, bp)
    max_elevation, access = geometry(result, period)
    radius = np.linalg.norm(np.asarray(result['hist_r']).reshape(-1, 3), axis=1)
    return dict(offset_m=offset, third_orbit_max_elevation_deg=max_elevation,
                third_orbit_access_s=access, failed=int(result['failed'][0]),
                max_above_reference_m=float(np.max(radius-bp.R_ORBIT)),
                fuel_kg=float(result['fuel_used'][0]))


def main():
    out = PROJECT / 'Python/SAD_Project/results_diagnostics/ground_orbit_phasing'
    out.mkdir(parents=True, exist_ok=True)
    period, windows = plan()
    paired = {name: {} for name in NAMES}
    with ProcessPoolExecutor(max_workers=4) as pool:
        pilots = [pool.submit(screen, offset, period, windows) for offset in (0., -1000., 1000.)]
        screening = [f.result() for f in pilots]
        candidates = [s for s in screening[1:] if not s['failed'] and s['max_above_reference_m'] <= 5000.]
        if not candidates:
            raise RuntimeError('Neither bounded phasing direction passed the pilot radius check')
        selected = max(candidates, key=lambda a: (a['third_orbit_access_s'],
                                                  a['third_orbit_max_elevation_deg']))
        print('Pilot screening', screening, flush=True)
        print('Selected phase offset', selected['offset_m'], flush=True)
        jobs = {pool.submit(run, i, period, windows, offset, True): (name, i)
                for i in range(RUNS)
                for name, offset in zip(NAMES, (0., selected['offset_m']))}
        for f in as_completed(jobs):
            name, i = jobs[f]
            paired[name][i] = f.result()
            print(f'Completed {name} seed {SEED+i}', flush=True)

    data = {n: [r['arms'][CAL_NAMES[1]] for _, r in sorted(paired[n].items())] for n in NAMES}
    summary = dict(runs_per_arm=RUNS, seed=SEED, pilot_seed=PILOT_SEED,
                   period_s=period, phase_start_s=120., phase_end_s=3.*period,
                   selected_offset_m=selected['offset_m'], pilot=screening, arms={})
    with (out / 'runs.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['case', 'seed', 'orbit', 'visible_s', 'coverage_pct', 'r95_m',
                         'fuel_kg_total', 'max_radius_above_reference_m', 'failed'])
        for name, results in data.items():
            n_orbits = len(results[0]['orbits'])
            per_orbit = []
            for j in range(n_orbits):
                rows = [r['orbits'][j] for r in results]
                cover = [r['coverage_pct'] for r in rows if r['coverage_pct'] is not None]
                per_orbit.append(dict(orbit=j+1, access_seeds=len(cover),
                                      mean_visible_s=float(np.mean([r['visible_s'] for r in rows])),
                                      mean_coverage_pct=float(np.mean(cover)) if cover else None,
                                      seeds_meeting_90_pct=sum(c >= 90. for c in cover)))
                for i, (row, r) in enumerate(zip(rows, results)):
                    writer.writerow([name, SEED+i, j+1, row['visible_s'], row['coverage_pct'],
                                     row['r95_m'], r['fuel_kg'], r['max_radius_above_reference_m'],
                                     r['failed']])
            summary['arms'][name] = dict(
                reached=sum(r['reached'] for r in results), failed=sum(r['failed'] for r in results),
                median_fuel_kg=float(np.median([r['fuel_kg'] for r in results])),
                max_above_reference_m=max(r['max_radius_above_reference_m'] for r in results),
                runs_exceeding_radius_box=sum(r['max_radius_above_reference_m'] > 5000 for r in results),
                per_orbit=per_orbit)
    summary['median_paired_extra_fuel_kg'] = float(np.median(
        [p['fuel_kg']-b['fuel_kg'] for p, b in zip(data[NAMES[1]], data[NAMES[0]])]))
    (out / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4), layout='constrained')
    for name, color, marker, style in zip(NAMES, ('#555555', '#005A9C'), ('s', 'o'), ('--', '-')):
        rows = summary['arms'][name]['per_orbit']
        x = [r['orbit'] for r in rows]
        a.plot(x, [r['mean_visible_s'] for r in rows], label=name, color=color, marker=marker, linestyle=style)
        b.plot(x, [r['mean_coverage_pct'] for r in rows], label=name, color=color, marker=marker, linestyle=style)
    a.set(ylabel='Mean target access [s]', title='Access over ten orbits')
    b.set(ylabel='Mean visible time within 50 m [%]', title='Pointing during access', ylim=(0, 100))
    b.axhline(90, color='#252525', linestyle=':', label='90% coverage goal')
    for ax in (a, b):
        ax.set(xticks=range(1, 11), xlabel='Nominal orbit')
        ax.grid(alpha=.22)
        ax.legend(fontsize=8)
    fig.suptitle(f'Orbit phasing · {RUNS} matched seeds · original errors and disturbances')
    fig.savefig(PROJECT / 'Report/Figures/fig_ground_orbit_phasing.png', dpi=180)


if __name__ == '__main__':
    main()
