"""Estimate common tracker alignment from one or both slew blocks and replay causally."""
import csv
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.spatial.transform import Rotation

from SAD_Project.diagnostics.compare_original_feedback import (
    PROJECT, SEED, build_pointing_batch, paired, plot,
)

ARCSEC = np.pi / (180 * 3600)
START = 600.
END = 1170.
RUNS = 50


def estimate_common_bias(result, blocks=((START, END),)):
    # History timestamps are recorded after the 0.2 s plant interval.
    # Both the gyro and paired tracker frames were sampled at its start.
    t = np.asarray(result['hist_t']) - .2
    gyro = np.asarray(result['hist_omega_imu']).reshape(-1, 3)
    q1 = np.asarray(result['hist_q1']).reshape(-1, 4)
    q2 = np.asarray(result['hist_q2']).reshape(-1, 4)
    samples = []
    for start, end in blocks:
        keep = (t >= start) & (t <= end)
        samples.append((t[keep], gyro[keep], q1[keep], q2[keep], start, end))
    if any(len(sample[0]) < 2 for sample in samples):
        return None, [0] * len(samples)
    # Integrate each maneuver separately. The tracker offset is shared,
    # while each block has its own constant gyro bias and initial attitude.
    gyro_correction = np.zeros((len(samples), 3))
    for _ in range(3):
        matrices, residuals, counts = [], [], []
        for j, (time, omega, head1, head2, start, end) in enumerate(samples):
            design, residual, count = relative_rotation_system(
                time, omega - gyro_correction[j], head1, head2, start, end)
            counts.append(count)
            if design is not None:
                rows = np.zeros((len(residual), 3 + 3 * len(samples)))
                rows[:, :3] = design[:, :3]
                rows[:, 3 + 3*j:6 + 3*j] = design[:, 3:]
                matrices.append(rows)
                residuals.append(residual)
        if len(matrices) != len(samples):
            return None, counts
        design = np.vstack(matrices)
        scale = np.linalg.norm(design, axis=0)
        if np.min(scale) < 1e-8:
            return None, counts
        fit, _, rank, singular = np.linalg.lstsq(
            design / scale, np.concatenate(residuals), rcond=None)
        if rank != design.shape[1] or singular[-1] < .05:
            return None, counts
        fit /= scale
        gyro_correction += fit[3:].reshape(-1, 3)
    common = fit[:3]
    if np.linalg.norm(common) > 30 * ARCSEC:
        return None, counts
    return common, counts


def relative_rotation_system(t, gyro, q1, q2, start, end):
    increments = Rotation.from_rotvec(.5 * (gyro[:-1] + gyro[1:]) * np.diff(t)[:, None])
    integrated = [Rotation.identity()]
    for step in increments:
        integrated.append(integrated[-1] * step)
    g = Rotation.concatenate(integrated)
    matrices = g.as_matrix()
    integral = np.concatenate((np.zeros((1, 3, 3)), np.cumsum(
        .5 * (matrices[:-1] + matrices[1:]) * np.diff(t)[:, None, None], axis=0)))
    # Average short overlapping windows across the maneuver, including
    # the slews. Undo motion with the gyro before taking the mean so
    # partial tracker availability during a slew still contributes.
    valid = np.isfinite(q1).all(axis=1) & np.isfinite(q2).all(axis=1)
    windows = []
    for center in np.arange(start + 5., end - 4., 10.):
        idx = np.flatnonzero(valid & (np.abs(t - center) <= 4.))
        if len(idx) < 8:
            continue
        i = int(idx[len(idx) // 2])
        qa = Rotation.concatenate([
            Rotation.from_quat(q1[idx]) * (g[idx].inv() * g[i]),
            Rotation.from_quat(q2[idx]) * (g[idx].inv() * g[i]),
        ]).mean()
        windows.append((i, qa))
    blocks, rhs = [], []
    for k, (i, qi) in enumerate(windows):
        for j, qj in windows[k + 1:]:
            b = g[i].inv() * g[j]
            a = qi.inv() * qj
            # A = exp(c) B exp(-c). Fit common alignment c and a constant
            # gyro offset jointly using the linearized relative rotations.
            blocks.append(np.hstack((np.eye(3) - b.as_matrix(),
                                     -matrices[i].T @ (integral[j] - integral[i]))))
            rhs.append((a * b.inv()).as_rotvec())
    if not blocks:
        return None, None, len(windows)
    return np.vstack(blocks), np.concatenate(rhs), len(windows)


def run(seed_offset, two_blocks=False):
    import sad_py

    bp = build_pointing_batch('Low-elevation intercept', False, 50., True, True)
    bp.run_offset = seed_offset
    bp.record_history = True
    baseline = sad_py.run_mission_batch(1, SEED, bp)
    blocks = ((START, END), (6840., 7410.)) if two_blocks else ((START, END),)
    estimate, windows = estimate_common_bias(baseline, blocks)
    # Truth is used only afterwards to score the calibration error.
    truth = .5 * (np.asarray(baseline['est_st_bias_drawn']) +
                  np.asarray(baseline['est_st_bias2_drawn']))
    bp.record_history = False
    bp.ctrl_st_common_bias_epoch_s = blocks[-1][1]
    bp.ctrl_st_common_bias = estimate.tolist() if estimate is not None else [0.] * 3
    corrected = sad_py.run_mission_batch(1, SEED, bp)
    keys = ('failed', 'reached_track', 'ground_pass_r95_m', 'ground_pass_coverage')
    return {k: baseline[k] for k in keys}, {k: corrected[k] for k in keys}, estimate, windows, truth


def main(two_blocks=False):
    out = PROJECT / 'Python/SAD_Project/results_diagnostics/ground_common_bias_calibration_50m'
    if two_blocks:
        out = out.with_name(out.name + '_two_blocks')
    out.mkdir(parents=True, exist_ok=True)
    records = []
    with ProcessPoolExecutor(max_workers=8) as pool:
        for i, record in enumerate(pool.map(run, range(RUNS), [two_blocks] * RUNS), 1):
            records.append(record)
            if i % 10 == 0:
                print(f'Matched seeds completed {i}/{RUNS}', flush=True)
    names = ('Original estimate', 'Maneuver-calibrated estimate')
    results = {name: {k: np.concatenate([r[j][k] for r in records])
                      for k in records[0][j]} for j, name in enumerate(names)}
    if two_blocks:
        np.testing.assert_array_equal(results[names[0]]['ground_pass_coverage'][:, 0],
                                      results[names[1]]['ground_pass_coverage'][:, 0])
    summary = dict(seed=SEED, runs=RUNS,
                   calibration_windows_s=[[START, END], [6840., 7410.]] if two_blocks else [[START, END]],
                   correction_epoch_s=7410. if two_blocks else END,
                   accepted_fits=sum(r[2] is not None for r in records), arms={})
    with (out / 'runs.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['seed', 'windows', 'fit_accepted', 'drawn_common_norm_arcsec',
                         'calibrated_residual_norm_arcsec', 'baseline_pass1_coverage',
                         'baseline_pass2_coverage', 'corrected_pass1_coverage',
                         'corrected_pass2_coverage'])
        for i, (baseline, corrected, estimate, windows, truth) in enumerate(records):
            effective = np.zeros(3) if estimate is None else estimate
            writer.writerow([SEED+i, '/'.join(map(str, windows)), estimate is not None, np.linalg.norm(truth)/ARCSEC,
                             np.linalg.norm(truth-effective)/ARCSEC,
                             *baseline['ground_pass_coverage'][0], *corrected['ground_pass_coverage'][0]])
    for name, result in results.items():
        coverage = result['ground_pass_coverage']
        summary['arms'][name] = dict(
            reached=int(result['reached_track'].sum()), failed=int(result['failed'].sum()),
            mean_coverage_pct=(100*coverage.mean(axis=0)).tolist(),
            meets_both=int(np.all(coverage >= .9, axis=1).sum()))
    summary['median_drawn_bias_arcsec'] = float(np.median([np.linalg.norm(r[4]) for r in records])/ARCSEC)
    summary['median_residual_bias_arcsec'] = float(np.median([
        np.linalg.norm(r[4] - (r[2] if r[2] is not None else np.zeros(3))) for r in records])/ARCSEC)
    summary['paired_coverage'] = paired(results[names[1]], results[names[0]])
    (out / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
    tag = '_two_blocks' if two_blocks else ''
    plot(results, PROJECT / 'Report/Figures' / f'fig_ground_common_bias_calibration_50m{tag}.png',
         runs=RUNS, requirement_m=50, title='Maneuver-based common bias calibration · 50 matched seeds')
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--two-blocks', action='store_true')
    main(parser.parse_args().two_blocks)
