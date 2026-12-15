"""Audit the published attitude and tracker availability without altering sensor errors."""
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from SAD_Project.diagnostics.compare_original_feedback import (
    PROJECT, SEED, build_pointing_batch, paired,
)

ARCSEC = 3600.
FIELDS = ('failed', 'reached_track', 'ground_pass_coverage', 'bank_pub',
          'est_st_bias_drawn', 'est_st_bias2_drawn', 'est_st_bias_hat',
          'est_st_bias2_hat', 'est_att_rms_obs', 'est_att_rms_coast')


def job(task):
    import sad_py
    from SAD_Project.optimization import pointing_map as pm

    name, start, count = task
    bp = build_pointing_batch('Low-elevation intercept', False, 50., True, True)
    bp.run_offset = start
    if name == 'Primary only':
        bp.est_bank_n = 1
    bp.record_history = name == 'Trace'
    result = sad_py.run_mission_batch(count, SEED, bp)
    if name != 'Trace':
        return name, start, {k: np.asarray(result[k]) for k in FIELDS}

    t = np.asarray(result['hist_t'])
    vis = np.asarray(result['hist_point_vis'], dtype=bool)
    valid = np.asarray(result['hist_est_valid'], dtype=bool)
    err = ARCSEC * np.asarray(result['hist_est_err_deg'])
    hit = np.asarray(result['hist_point_ground_m'])
    frame = np.asarray(result['hist_st_valid'], dtype=bool)
    elevation = np.array([pm.target_elevation_deg(t[i], r) for i, r in enumerate(
        np.asarray(result['hist_r']).reshape(-1, 3))])
    label, _ = pm.passes(t, vis)
    fields = ('pass', 'elevation_bin', 'error_arcsec', 'inside_50m', 'tracker_available')
    valid = vis & valid & np.isfinite(err) & (label >= 0)
    data = zip(label[valid], np.digitize(elevation[valid], [5., 15.]), err[valid],
               np.isfinite(hit[valid]) & (hit[valid] <= 50.), frame[valid])
    return name, start, {k: np.asarray(v) for k, v in zip(fields, zip(*data))}


def main():
    out = PROJECT / 'Python/SAD_Project/results_diagnostics/ground_filter_audit'
    out.mkdir(parents=True, exist_ok=True)
    tasks = [(name, start, 25) for name in ('Current bank', 'Primary only') for start in (0, 25)]
    tasks += [('Trace', i, 1) for i in range(6)]
    with ProcessPoolExecutor(max_workers=8) as pool:
        chunks = list(pool.map(job, tasks))
    data = {name: {key: np.concatenate([r[key] for n, _, r in chunks if n == name])
                   for key in next(r for n, _, r in chunks if n == name)}
            for name in ('Current bank', 'Primary only', 'Trace')}
    summary = dict(seed=SEED, runs_per_arm=50, traced_runs=6, arms={}, visible_track=[])
    rad_to_arcsec = 180. / np.pi * ARCSEC
    for name in ('Current bank', 'Primary only'):
        r = data[name]
        b1, b2, h1, h2 = (r[k].reshape(-1, 3) * rad_to_arcsec for k in (
            'est_st_bias_drawn', 'est_st_bias2_drawn', 'est_st_bias_hat', 'est_st_bias2_hat'))
        summary['arms'][name] = dict(
            reached_track=int(r['reached_track'].sum()), failed=int(r['failed'].sum()),
            mean_coverage_pct=(100*r['ground_pass_coverage'].mean(axis=0)).tolist(),
            bank_publish_pct=(100*r['bank_pub'].reshape(-1, 4).mean(axis=0)).tolist(),
            median_drawn_common_bias_arcsec=float(np.median(np.linalg.norm((b1+b2)/2, axis=1))),
            median_common_residual_arcsec=float(np.median(np.linalg.norm((b1+b2-h1-h2)/2, axis=1))),
            median_differential_residual_arcsec=float(np.median(np.linalg.norm(b1-b2-h1+h2, axis=1))))
    summary['primary_minus_bank'] = paired(data['Primary only'], data['Current bank'])
    r = data['Trace']
    for p in (0, 1):
        for j, label in enumerate(('below 5 deg', '5 to 15 deg', 'above 15 deg')):
            sel = (r['pass'] == p) & (r['elevation_bin'] == j)
            if np.any(sel):
                summary['visible_track'].append(dict(
                    pass_number=p+1, elevation=label, samples=int(sel.sum()),
                    tracker_available_pct=float(100*r['tracker_available'][sel].mean()),
                    error_p50_p95_arcsec=np.percentile(r['error_arcsec'][sel], [50, 95]).tolist(),
                    coverage_pct=float(100*r['inside_50m'][sel].mean())))
    (out / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
