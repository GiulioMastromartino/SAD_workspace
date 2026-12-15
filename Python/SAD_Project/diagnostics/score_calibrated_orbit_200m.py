"""Rescore the nominal ten-orbit staged-calibration replay at 200 m."""
import csv
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from SAD_Project.diagnostics import validate_calibration_each_orbit as cal
from SAD_Project.diagnostics.compare_original_feedback import PROJECT, SEED

RUNS = 4
ORIGIN = PROJECT / 'Python/SAD_Project/results_diagnostics'


def score_seed(i, period, windows):
    original = cal.summarize

    def summarize(result, period_s, radius):
        report = original(result, period_s, radius)
        t = np.asarray(result['hist_t'])
        dt = np.diff(np.r_[0., t])
        visible = np.asarray(result['hist_point_vis'], dtype=bool)
        ground = np.asarray(result['hist_point_ground_m'])
        inside = visible & np.isfinite(ground) & (ground < 200.)
        for orbit, row in enumerate(report['orbits']):
            sel = (t >= orbit*period_s) & (t < (orbit+1)*period_s)
            row['within200_s'] = float(dt[inside & sel].sum())
            row['coverage_200_pct'] = (
                100*row['within200_s']/row['visible_s'] if row['visible_s'] else None)
        return report

    cal.summarize = summarize
    try:
        results = cal.run(i, period, windows, corrections_only=True)
    finally:
        cal.summarize = original
    return results['arms'][cal.NAMES[1]]


def main():
    source = json.loads((ORIGIN / 'ground_calibration_each_orbit/summary.json').read_text())
    reference = json.loads((ORIGIN / 'ground_orbit_access_optimization/summary.json').read_text())
    period = source['period_s']
    windows = [(r['maneuver_start_s'], r['correction_epoch_s']) for r in source['orbits']]
    out = ORIGIN / 'ground_nominal_calibrated_200m'
    out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(score_seed, range(RUNS), [period]*RUNS, [windows]*RUNS))
    for before, after in zip(reference['per_seed'], results):
        np.testing.assert_array_equal(
            [x['coverage_pct'] for x in before['orbits']],
            [x['coverage_pct'] for x in after['orbits']])
    summary = dict(runs=RUNS, seed=SEED, threshold_m=200,
                   reached=sum(r['reached'] for r in results),
                   failed=sum(r['failed'] for r in results), orbits=[])
    for i in range(len(windows)):
        rows = [r['orbits'][i] for r in results]
        cover = [r['coverage_200_pct'] for r in rows if r['coverage_200_pct'] is not None]
        summary['orbits'].append(dict(
            orbit=i+1, visible_seeds=len(cover),
            mean_coverage_200_pct=float(np.mean(cover)) if cover else None,
            mean_visible_s=float(np.mean([r['visible_s'] for r in rows]))))
    per_seed = []
    for r in results:
        inside = sum(o['within200_s'] for o in r['orbits'])
        visible = sum(o['visible_s'] for o in r['orbits'])
        per_seed.append((inside, visible, 100*inside/visible))
    summary['mean_ten_orbit_coverage_200_pct'] = float(np.mean([s[2] for s in per_seed]))
    summary['pooled_ten_orbit_coverage_200_pct'] = float(
        100*sum(s[0] for s in per_seed)/sum(s[1] for s in per_seed))
    summary['per_seed_ten_orbit_coverage_200_pct'] = [s[2] for s in per_seed]
    (out/'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False)+'\n')
    with (out/'runs.csv').open('w', newline='') as stream:
        writer=csv.writer(stream)
        writer.writerow(['seed','orbit','visible_s','within200_s','coverage_200_pct','r95_m'])
        for i, r in enumerate(results):
            for o in r['orbits']:
                writer.writerow([SEED+i,o['orbit'],o['visible_s'],o['within200_s'],
                                 o['coverage_200_pct'],o['r95_m']])
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
