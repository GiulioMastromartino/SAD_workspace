"""Estimate tracker alignment from two maneuvers and audit the 50 m error budget."""
import csv
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu
from scipy.spatial.transform import Rotation

from SAD_Project.diagnostics.calibrate_ground_common_bias import ARCSEC
from SAD_Project.diagnostics.compare_original_feedback import (
    PROJECT, SEED, build_pointing_batch, paired, plot,
)

BLOCKS = ((600., 1170.), (6840., 7410.))
RUNS = 50
NODE_S = 5.
GYRO_ARW = 1.2  # arcsec / sqrt(s), DMU41 model
TRACKER_SIGMA = 15.  # assumed per-frame sigma in the batch fit, arcsec
MOUNT_SIGMA = 10. / np.sqrt(3.)  # uniform per-axis mounting error in the sim
FIELDS = ('failed', 'reached_track', 'ground_pass_r95_m', 'ground_pass_coverage')


def split_blocks(record, windows=BLOCKS):
    # The current 0.2 s mission records sensor samples at the start of
    # the plant interval and timestamps the history row at its end.
    t = np.asarray(record['hist_t']).reshape(-1) - .2
    gyro = np.asarray(record['hist_omega_imu']).reshape(-1, 3)
    heads = np.stack([np.asarray(record[k]).reshape(-1, 4)
                      for k in ('hist_q1', 'hist_q2')])
    blocks = []
    for lo, hi in windows:
        use = (t >= lo) & (t < hi)
        blocks.append((t[use], gyro[use], heads[:, use]))
    return blocks


def integrate_gyro(increments):
    """Accumulate the ordered rotation products using a vectorized prefix scan."""
    rotations = Rotation.from_rotvec(np.vstack((np.zeros(3), increments)))
    size = len(rotations)
    stride = 1
    while stride < size:
        rotations[stride:] = rotations[:-stride] * rotations[stride:]
        stride *= 2
    return rotations


def linearize_block(time, gyro, heads, gyro_offset, *, tracker_sigma=TRACKER_SIGMA,
                    gyro_arw=GYRO_ARW, node_s=NODE_S, adaptive_tracker=False):
    """Integrate one block and form independent node and tracker factors."""
    dt = np.diff(time)
    if len(dt) < 2 or not np.all(np.isfinite(gyro)) or np.any(dt <= 0):
        return None
    corrected = gyro - gyro_offset * ARCSEC
    integrated = integrate_gyro(.5 * (corrected[1:] + corrected[:-1]) * dt[:, None])
    valid = np.isfinite(heads).all(axis=2)
    if not valid.any():
        return None
    head, frame = np.argwhere(valid)[0]
    nominal = (Rotation.from_quat(heads[head, frame]) * integrated[frame].inv()
               * integrated)
    matrices = nominal.as_matrix()
    integral = np.concatenate((np.zeros((1, 3, 3)), np.cumsum(
        .5 * (matrices[1:] + matrices[:-1]) * dt[:, None, None], axis=0)))
    nodes = np.unique(np.r_[0, np.searchsorted(time, np.arange(time[0]+NODE_S, time[-1], node_s)),
                             len(time)-1])
    boundaries = (time[nodes[1:]] + time[nodes[:-1]]) / 2
    assignment = np.searchsorted(boundaries, time)
    observations = []
    for head in range(2):
        for j, node in enumerate(nodes):
            indices = np.flatnonzero(valid[head] & (assignment == j))
            if not len(indices):
                continue
            # Transport each frame to its nearest node. Windows are disjoint.
            aligned = Rotation.from_quat(heads[head, indices]) * (
                integrated[indices].inv() * integrated[node])
            mean = aligned.mean()
            resid = (mean * nominal[node].inv()).as_rotvec() / ARCSEC
            # Include gyro transport uncertainty so many frames in a window
            # cannot make the gyro-assisted mean arbitrarily precise.
            local_sigma = tracker_sigma
            if adaptive_tracker and len(indices) >= 5:
                local = (aligned*mean.inv()).as_rotvec()/ARCSEC
                scatter = 1.4826*np.median(abs(local-np.median(local,axis=0)))
                local_sigma = np.clip(scatter, .35*tracker_sigma, 3.*tracker_sigma)
            variance = local_sigma**2 / len(indices) + gyro_arw**2 * np.mean(
                abs(time[indices] - time[node]))
            observations.append((head, j, matrices[node], resid, np.sqrt(variance)))
    return time[nodes], integral[nodes], observations


def fit_joint(record, windows=BLOCKS, *, diagnostics=None):
    common, sigma, _ = fit_joint_with_gyro(record, windows, diagnostics=diagnostics)
    return common, sigma


def fit_joint_with_gyro(record, windows=BLOCKS, *, diagnostics=None,
                       tracker_sigma=TRACKER_SIGMA, gyro_arw=GYRO_ARW, huber=None,
                       node_s=NODE_S, adaptive_tracker=False):
    """Sparse least squares over attitude knots, both mounts and two gyro offsets."""
    samples = split_blocks(record, windows)
    n_blocks = len(samples)
    gyro_offset = np.zeros((n_blocks, 3))
    eye = np.eye(3)
    weights = {}
    for _ in range(3):
        blocks = [linearize_block(*sample, gyro_offset[i], tracker_sigma=tracker_sigma,
                                 gyro_arw=gyro_arw, node_s=node_s, adaptive_tracker=adaptive_tracker)
                  for i, sample in enumerate(samples)]
        if any(block is None for block in blocks):
            return None, None, None
        ri, ci, coefficients, rhs = [], [], [], []
        state_start = 6 + 3*n_blocks
        node_sizes = [3*len(b[0]) for b in blocks]
        starts = state_start + np.cumsum([0, *node_sizes[:-1]])
        cols = state_start + sum(node_sizes)

        def add(residual, sigma, *terms):
            row = len(rhs)
            rhs.extend(residual / sigma)
            for column, mat in terms:
                for i, j in np.ndindex(3, 3):
                    ri.append(row+i)
                    ci.append(column+j)
                    coefficients.append(mat[i, j] / sigma)

        for h in range(2):
            add(np.zeros(3), MOUNT_SIGMA, (3*h, eye))
        tracker_rows = []
        for b, (time, integral, observations) in enumerate(blocks):
            first = starts[b]
            for j, span in enumerate(np.diff(time)):
                # delta_next - delta_prev = -integral(R) * gyro_offset_error.
                add(np.zeros(3), gyro_arw*np.sqrt(span),
                    (first+3*j, -eye), (first+3*(j+1), eye),
                    (6+3*b, integral[j+1]-integral[j]))
            for head, j, rotation, residual, sigma in observations:
                # log(q_meas * q_nominal^-1) = delta - R * mounting_bias.
                key = (b, head, j)
                tracker_rows.append((key, len(rhs), weights.get(key, 1.)))
                add(residual, sigma/np.sqrt(weights.get(key, 1.)),
                    (first+3*j, eye), (3*head, -rotation))
        design = sparse.csc_matrix((coefficients, (ri, ci)), shape=(len(rhs), cols))
        try:
            factor = splu((design.T @ design).tocsc())
        except RuntimeError:
            return None, None, None
        solution = factor.solve(design.T @ np.asarray(rhs))
        if not np.all(np.isfinite(solution)):
            return None, None, None
        if huber is not None:
            residual = design @ solution - np.asarray(rhs)
            for key, row, weight in tracker_rows:
                norm = np.linalg.norm(residual[row:row+3])/np.sqrt(weight)
                weights[key] = min(1., huber/max(norm, 1.e-12))
        gyro_offset += solution[6:state_start].reshape(n_blocks, 3)
    common = .5 * (solution[:3] + solution[3:6])
    selector = np.zeros((cols, 3))
    selector[:3] = selector[3:6] = .5 * eye
    posterior = selector.T @ factor.solve(selector)
    sigma = float(np.sqrt(max(np.trace(posterior)/3., 0.)))
    magnitude = float(np.linalg.norm(common))
    if diagnostics is not None:
        diagnostics.update(raw_mount_magnitude_arcsec=magnitude,
                           head_mount_biases_rad=(solution[:6].reshape(2,3)*ARCSEC).tolist(),
                           uncertainty_rejected=bool(sigma >= MOUNT_SIGMA/np.sqrt(2.)),
                           magnitude_rejected=bool(magnitude > 30.))
    if sigma >= MOUNT_SIGMA/np.sqrt(2.) or magnitude > 30.:
        return None, sigma, gyro_offset * ARCSEC
    return common * ARCSEC, sigma, gyro_offset * ARCSEC


def budget(record):
    """Linearized tolerance and estimator-induced miss about nominal WGS84 LOS."""
    from SAD_Project.optimization import pointing_map as pm

    t = np.asarray(record['hist_t'])
    vis = np.asarray(record['hist_point_vis'], dtype=bool)
    r = np.asarray(record['hist_r']).reshape(-1, 3)
    q = np.asarray(record['hist_q']).reshape(-1, 4)
    qhat = np.asarray(record['hist_qhat_frame']).reshape(-1, 4)
    earth = Rotation.from_rotvec(np.column_stack((0*t, 0*t, pm.OMEGA_E*t)))
    target = earth.apply(pm.TGT)
    lat, lon = np.deg2rad([pm.C.EARTH_TARGET_LAT_DEG, pm.C.EARTH_TARGET_LON_DEG])
    n = earth.apply([np.cos(lat)*np.cos(lon), np.cos(lat)*np.sin(lon), np.sin(lat)])
    los = target-r
    distance = np.linalg.norm(los, axis=1)
    los /= distance[:, None]
    sine = -np.einsum('ij,ij->i', los, n)
    label, _ = pm.passes(t, vis)
    out = []
    for p in (0, 1):
        mask = vis & (label == p) & (sine > 1e-6)
        pair = mask & np.isfinite(qhat).all(axis=1)
        # Nominal line-of-sight tangent frame. The in-plane singular gain
        # is slant/sin(elevation), and the cross-plane gain is slant.
        cross = np.cross(n[pair], los[pair])
        cross /= np.maximum(np.linalg.norm(cross, axis=1, keepdims=True), 1e-12)
        inplane = np.cross(cross, los[pair])
        bore = Rotation.from_quat(q[pair]).apply([1., 0., 0.])
        estimated = Rotation.from_quat(qhat[pair]).apply([1., 0., 0.])
        db = estimated - bore
        cross_err = np.einsum('ij,ij->i', db, cross)
        in_err = np.einsum('ij,ij->i', db, inplane)
        miss = distance[pair] * np.hypot(cross_err, in_err/sine[pair])
        out.append(dict(tolerance_long=50*sine[mask]/distance[mask]/ARCSEC,
                        tolerance_cross=50/distance[mask]/ARCSEC,
                        long_error=np.abs(in_err)/ARCSEC, predicted_miss=miss,
                        paired_samples=int(pair.sum()), visible_samples=int(mask.sum())))
    return out


def run(offset):
    import sad_py

    bp = build_pointing_batch('Low-elevation intercept', False, 50., True, True)
    bp.run_offset = offset
    bp.record_history = True
    baseline = sad_py.run_mission_batch(1, SEED, bp)
    estimate, sigma = fit_joint(baseline)
    drawn = .5 * (np.asarray(baseline['est_st_bias_drawn']) +
                  np.asarray(baseline['est_st_bias2_drawn']))
    correction = estimate if estimate is not None else np.zeros(3)
    bp.ctrl_st_common_bias_epoch_s = BLOCKS[-1][1]
    bp.ctrl_st_common_bias = correction.tolist()
    bp.record_history = False
    corrected = sad_py.run_mission_batch(1, SEED, bp)
    return ({k: np.asarray(baseline[k]) for k in FIELDS},
            {k: np.asarray(corrected[k]) for k in FIELDS}, estimate is not None,
            sigma, np.linalg.norm(drawn)/ARCSEC, np.linalg.norm(drawn-correction)/ARCSEC,
            budget(baseline))


def main():
    out = PROJECT / 'Python/SAD_Project/results_diagnostics/ground_joint_calibration_50m'
    out.mkdir(parents=True, exist_ok=True)
    records = []
    with ProcessPoolExecutor(max_workers=8) as pool:
        for i, r in enumerate(pool.map(run, range(RUNS)), 1):
            records.append(r)
            if i % 10 == 0:
                print(f'Matched seeds completed {i}/{RUNS}', flush=True)
    arms = {name: {k: np.concatenate([r[j][k] for r in records]) for k in FIELDS}
            for j, name in enumerate(('Original estimate', 'Joint maneuver fit'))}
    before, after = arms.values()
    np.testing.assert_array_equal(before['ground_pass_coverage'][:, 0],
                                  after['ground_pass_coverage'][:, 0])
    summary = dict(seed=SEED, runs=RUNS, windows=BLOCKS,
                   accepted_fits=sum(r[2] for r in records),
                   median_fit_sigma_arcsec=float(np.median([r[3] for r in records if r[3] is not None])),
                   median_drawn_bias_arcsec=float(np.median([r[4] for r in records])),
                   median_residual_bias_arcsec=float(np.median([r[5] for r in records])),
                   arms={}, paired_coverage=paired(after, before), budget=[])
    for name, result in arms.items():
        coverage = result['ground_pass_coverage']
        summary['arms'][name] = dict(reached=int(result['reached_track'].sum()),
                                     failed=int(result['failed'].sum()),
                                     coverage_pct=(100*coverage.mean(axis=0)).tolist(),
                                     meets_both=int(np.all(coverage >= .9, axis=1).sum()))
    for p in (0, 1):
        rows = [r[6][p] for r in records]
        vals = {k: np.concatenate([row[k] for row in rows])
                for k in ('tolerance_long', 'tolerance_cross', 'long_error', 'predicted_miss')}
        summary['budget'].append(dict(
            pass_number=p+1,
            visible_samples=sum(row['visible_samples'] for row in rows),
            paired_samples=sum(row['paired_samples'] for row in rows),
            in_plane_tolerance_p10_p50_arcsec=np.percentile(vals['tolerance_long'], [10, 50]).tolist(),
            cross_plane_tolerance_p10_p50_arcsec=np.percentile(vals['tolerance_cross'], [10, 50]).tolist(),
            in_plane_boresight_error_p50_p90_arcsec=np.percentile(vals['long_error'], [50, 90]).tolist(),
            predicted_miss_p50_p90_m=np.percentile(vals['predicted_miss'], [50, 90]).tolist()))
    (out / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
    with (out / 'runs.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['seed', 'fit_accepted', 'fit_sigma_arcsec', 'original_bias_arcsec',
                         'residual_bias_arcsec', 'off_pass1', 'off_pass2', 'on_pass1', 'on_pass2'])
        for i, r in enumerate(records):
            writer.writerow([SEED+i, *r[2:6], *before['ground_pass_coverage'][i],
                             *after['ground_pass_coverage'][i]])
    plot(arms, PROJECT / 'Report/Figures/fig_ground_joint_calibration_50m.png',
         runs=RUNS, requirement_m=50, title='Joint two-maneuver fit · 50 matched seeds')
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
