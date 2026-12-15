"""Score calibrated nominal-orbit replays with a relative optical link budget."""
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass

import numpy as np
from scipy.special import ndtr, ndtri
from scipy.spatial.transform import Rotation

from SAD_Project.diagnostics import validate_calibration_each_orbit as cal
from SAD_Project.diagnostics.compare_original_feedback import PROJECT, SEED
from SAD_Project.optimization import pointing_map as pm

RUNS = 4
ROOT = PROJECT / 'Python/SAD_Project/results_diagnostics'
ARMS = ('Calibration off', 'Calibration on')
ORIGINAL = cal.summarize


@dataclass(frozen=True)
class Link:
    reference_elevation_deg: float = 25.
    reference_range_m: float = 1030000.
    # TBIRD Table 3 gives -34.9 dBm with 0.2 dB pointing loss.
    # Approximately -38 dBm 200G threshold in the CLEO example.
    reference_margin_db: float = 3.3
    zenith_optical_depth: float = .6*np.sin(np.deg2rad(25.))/4.343
    turbulence_db_per_decade: float = 6.
    beam_fwhm_urad: float = 380.
    # Illustrative Gaussian threshold smoothing anchored at the modeled
    # 90% throughput for the table's 3.1 dB margin with pointing included.
    fade_sigma_db: float = 3.1/ndtri(.9)


PROFILES = {
    'Reference': Link(),
    'Lower margin': Link(reference_margin_db=.3),
    'Higher margin': Link(reference_margin_db=6.3),
    'No elevation coupling slope': Link(turbulence_db_per_decade=0.),
    'Steeper coupling slope': Link(turbulence_db_per_decade=12.),
    '450 urad at fixed on-axis margin': Link(beam_fwhm_urad=450.),
}


def link_terms(range_m, sine, theta_rad, link):
    sin_ref = np.sin(np.deg2rad(link.reference_elevation_deg))
    free = 20*np.log10(link.reference_range_m/range_m)
    atmosphere = 4.343*link.zenith_optical_depth*(1/sine-1/sin_ref)
    turbulence = link.turbulence_db_per_decade*np.log10(sin_ref/sine)
    pointing = 12.04*(theta_rad/(link.beam_fwhm_urad*1e-6))**2
    return link.reference_margin_db + free - atmosphere - turbulence, pointing


def score_history(result, period, reference_radius, *, orbit_count=10, profiles=None):
    data = ORIGINAL(result, period, reference_radius)
    t = np.asarray(result['hist_t'])
    dt = np.diff(np.r_[0., t])
    r = np.asarray(result['hist_r']).reshape(-1, 3)
    q = np.asarray(result['hist_q']).reshape(-1, 4)
    earth = Rotation.from_rotvec(np.column_stack((0*t, 0*t, pm.OMEGA_E*t)))
    target = earth.apply(pm.TGT)
    lat, lon = np.deg2rad([pm.C.EARTH_TARGET_LAT_DEG, pm.C.EARTH_TARGET_LON_DEG])
    up = earth.apply([np.cos(lat)*np.cos(lon), np.cos(lat)*np.sin(lon), np.sin(lat)])
    los = target-r
    distance = np.linalg.norm(los, axis=1)
    los /= distance[:, None]
    sine = -np.einsum('ij,ij->i', los, up)
    visible = np.asarray(result['hist_point_vis'], dtype=bool) & (sine > 0) & (t < orbit_count*period)
    bore = Rotation.from_quat(q[visible]).apply([1., 0., 0.])
    look = los[visible]
    angle = np.arctan2(np.linalg.norm(np.cross(bore, look), axis=1),
                      np.einsum('ij,ij->i', bore, look))
    index = np.floor(t[visible]/period).astype(int)
    weights = dt[visible]
    values = {}
    for name, link in (PROFILES if profiles is None else profiles).items():
        margin, pointing = link_terms(distance[visible], sine[visible], angle, link)
        rate = ndtr((margin-pointing)/link.fade_sigma_db)
        ideal_rate = ndtr(margin/link.fade_sigma_db)
        j = np.bincount(index, weights=weights*rate, minlength=orbit_count)
        ideal = np.bincount(index, weights=weights*ideal_rate, minlength=orbit_count)
        values[name] = dict(j_s=j.tolist(), ideal_s=ideal.tolist())
    data['link'] = values
    return data


def run(offset, period, windows):
    cal.summarize = score_history
    try:
        return cal.run(offset, period, windows)
    finally:
        cal.summarize = ORIGINAL


def main():
    source = json.loads((ROOT/'ground_calibration_each_orbit/summary.json').read_text())
    period = source['period_s']
    windows = [(r['maneuver_start_s'], r['correction_epoch_s']) for r in source['orbits']]
    out = ROOT/'ground_optical_link_score'
    out.mkdir(parents=True, exist_ok=True)
    records = []
    with ProcessPoolExecutor(max_workers=4) as pool:
        for i, row in enumerate(pool.map(run, range(RUNS), [period]*RUNS, [windows]*RUNS), 1):
            records.append(row)
            print(f'Matched optical-score seeds completed {i}/{RUNS}', flush=True)
    results = {}
    with (out/'runs.csv').open('w', newline='') as stream:
        writer=csv.writer(stream)
        writer.writerow(['seed','case','profile','orbit','full_rate_equivalent_s',
                         'zero_pointing_loss_equivalent_s','visible_s','coverage_50_pct'])
        for profile in PROFILES:
            results[profile] = {}
            totals = []
            for name, key in zip(ARMS, cal.NAMES):
                histories = [r['arms'][key] for r in records]
                j = np.array([h['link'][profile]['j_s'] for h in histories])
                ideal = np.array([h['link'][profile]['ideal_s'] for h in histories])
                totals.append(j.sum(axis=1))
                results[profile][name] = dict(
                    mean_j_per_orbit_s=j.mean(axis=0).tolist(),
                    mean_ideal_per_orbit_s=ideal.mean(axis=0).tolist(),
                    mean_total_s=float(j.sum(axis=1).mean()),
                    mean_first_two_s=float(j[:,:2].sum(axis=1).mean()),
                    mean_total_ideal_s=float(ideal.sum(axis=1).mean()))
                for i, h in enumerate(histories):
                    for o, row in enumerate(h['orbits']):
                        writer.writerow([SEED+i,name,profile,o+1,j[i,o],ideal[i,o],
                                         row['visible_s'],row['coverage_pct']])
            results[profile]['paired_total_delta_s'] = (totals[1]-totals[0]).tolist()
    summary = dict(runs=RUNS, seed=SEED, geometry='propagated WGS84 positions',
                   rate_model='normal CDF of dB margin divided by assumed fade sigma',
                   calibration='single reference point from published model, not a telemetry fit',
                   profiles={k:asdict(v) for k,v in PROFILES.items()}, scores=results)
    (out/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig,(a,b)=plt.subplots(1,2,figsize=(11,4.1),layout='constrained')
    orbit=np.arange(1,11)
    for i,(name,col,hatch) in enumerate(zip(ARMS,('#555555','#005A9C'),('..','//'))):
        a.bar(orbit+.34*(i-.5),results['Reference'][name]['mean_j_per_orbit_s'],
              width=.32,color=col,hatch=hatch,edgecolor='#252525',label=name)
    a.set(xticks=orbit,xlabel='Nominal orbit',ylabel='Mean full-rate-equivalent seconds',
          title='Reference link score by orbit')
    a.legend(fontsize=8)
    deltas=[np.mean(results[name]['paired_total_delta_s']) for name in PROFILES]
    b.barh(range(len(deltas)),deltas,color='#624498',edgecolor='#252525',hatch='//')
    b.set_yticks(range(len(deltas)),PROFILES,fontsize=8)
    b.invert_yaxis()
    b.axvline(0,color='#252525',linewidth=.8)
    b.set(xlabel='Mean change with calibration [equivalent s]',title='Sensitivity to link assumptions')
    for ax in (a,b):
        ax.grid(axis='y' if ax is a else 'x',alpha=.2)
    fig.suptitle(f'Relative optical link score · {RUNS} matched nominal-orbit seeds')
    fig.savefig(PROJECT/'Report/Figures/fig_ground_optical_link_score.png',dpi=180)
    print(json.dumps(results,indent=2))


if __name__ == '__main__':
    main()
