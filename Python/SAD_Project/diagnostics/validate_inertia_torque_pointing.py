"""Estimate inertia from uncommanded coasts and torque response from powered arcs."""
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.linalg import null_space
from scipy.optimize import least_squares

from SAD_Project.diagnostics.compare_optical_throughput_bands import PROJECT, SEED, build, period_of
from SAD_Project.diagnostics.joint_ground_calibration import BLOCKS, fit_joint_with_gyro
from SAD_Project.diagnostics.validate_calibrated_torque_pointing import measure
from SAD_Project.diagnostics.validate_calibrated_torque_response import (
    WINDOW_S, fit_gains, nominal_inertia, window_observations,
)

RUNS = 4
EXPERIMENT_OFFSETS = (40., 220., 400.)
SEPARATED_OFFSETS = (-220., -150., -80.)
PULSE_S, COAST_END_S = 2., 12.
# Allow the simulated thruster transient to decay before using gyro data.
COAST_SETTLE_S = 1.
DISTURBANCE_IMPULSE_NMS = 2.4e-6 * WINDOW_S
INERTIA_PRIOR_FRACTION = .10


def inertia_rows(history, starts, gyro_bias, dt):
    time = np.asarray(history['hist_t']) - dt
    rate = np.asarray(history['hist_omega_imu']).reshape(-1, 3) - gyro_bias
    commands = np.asarray(history['hist_tau_cmd']).reshape(-1, 3)
    count = round(WINDOW_S / dt)
    matrices = []
    for start in starts:
        indices = np.flatnonzero((time >= start + PULSE_S + COAST_SETTLE_S) &
                                 (time < start + COAST_END_S))
        indices = indices[:1 + count*((len(indices)-1)//count)]
        if len(indices) <= count or np.any(commands[indices]):
            raise ValueError(f'No uncommanded coast history at {start} s')
        w = rate[indices]
        # Column j is the gyroscopic moment per unit of inertia on axis j.
        basis = np.cross(w[:, None, :], np.eye(3)[None, :, :] * w[:, :, None]).transpose(0,2,1)
        intervals = .5 * (basis[:-1]+basis[1:]) * np.diff(time[indices])[:, None, None]
        c = np.sum(intervals.reshape(-1,count,3,3), axis=1)
        delta = np.diff(w[::count], axis=0)
        matrices.extend(c + np.eye(3)[None,:,:]*delta[:, :, None])
    return np.asarray(matrices)


def fit_inertia(rows, nominal):
    # A constant residual moment per axis is a nuisance. Hold the nominal
    # trace fixed to remove the scale ambiguity of torque-free rotation.
    centered = (rows - rows.mean(axis=0)).reshape(-1, 3)
    basis = null_space(nominal[None, :])
    sensitivity = (centered * nominal) @ basis
    def residual(z):
        return np.r_[(centered @ nominal+sensitivity @ z)/DISTURBANCE_IMPULSE_NMS,
                     z/INERTIA_PRIOR_FRACTION]
    result = least_squares(residual, np.zeros(2), loss='soft_l1')
    inertia = nominal*(1.+basis @ result.x)
    if not result.success or np.any(inertia <= 0.):
        return nominal, np.linalg.svd(sensitivity, compute_uv=False)
    return inertia, np.linalg.svd(sensitivity, compute_uv=False)


def fit_powered(history, block, starts, inertia, gyro, dt):
    command, observed, _, _, samples = window_observations(history, block, inertia, gyro, dt)
    t = np.asarray(history['hist_t']) - dt
    first = t[(t >= block[0]) & (t < block[1])][0]
    start = first + WINDOW_S*np.arange(len(command))
    # Estimate local effectiveness for fine pointing. Large recovery
    # commands can saturate the allocation and have a different slope.
    powered = np.max(np.linalg.norm(samples, axis=2), axis=1) <= 5.e-4
    for coast in starts:
        powered &= (start+WINDOW_S <= coast) | (start >= coast+COAST_END_S+30.)
    return fit_gains(command[powered], observed[powered]), int(powered.sum())


def run_case(offset, enabled, *, dynamic=False, coast_offsets=EXPERIMENT_OFFSETS,
             seed=SEED, audit=False, attitude_window_s=0., attitude_window_rate=False,
             attitude_window_linear=False, mount_blocks=BLOCKS,
             track_gain_scale=(1.,1.), intercept=None, audit_history=None,
             process_noise_scale=1., mount_fit_options=None, transport_tau_s=0.,
             attitude_weight_tau_s=0., mount_axes=None, mount_scale=None,
             mount_fitter=fit_joint_with_gyro, tracker_fit=False, per_head_mount=False,
             tracker_fit_noise=(6.5,0.), controller='Low-elevation intercept'):
    import sad_py
    from SAD_Project.diagnostics.fit_dynamic_torque import (
        fit_dynamic, powered_impulses, predicted_impulse,
    )

    bp = build(controller, True, offset)
    bp.record_torque_diag = audit
    bp.ctrl_attitude_window_s = attitude_window_s
    bp.ctrl_attitude_tracker_fit = tracker_fit
    bp.tracker_fit_pair_sigma_arcsec, bp.tracker_fit_drift_sigma_arcsec_s = tracker_fit_noise
    bp.ctrl_attitude_window_rate = attitude_window_rate
    bp.ctrl_attitude_window_linear = attitude_window_linear
    bp.ctrl_transport_rate_tau_s = transport_tau_s
    bp.ctrl_attitude_weight_tau_s = attitude_weight_tau_s
    if mount_axes is not None:
        bp.maneuver_axes = mount_axes
    bp.qraukf_q_gyro *= process_noise_scale
    for member in (bp.bank1, bp.bank2, bp.bank3):
        member.q_gyro *= process_noise_scale
    bp.track_K *= track_gain_scale[0]
    bp.track_P *= track_gain_scale[1]
    if intercept is not None:
        for name,value in intercept.items():
            setattr(bp,name,float(value))
    nominal = nominal_inertia(bp)
    coasts = [[lo+delta for delta in coast_offsets] for lo, _ in BLOCKS]
    bp.inertia_coast_start_s = [start for episode in coasts for start in episode]
    if mount_blocks != BLOCKS:
        bp.maneuver_t0_s = 0.
        bp.maneuver_t2_s = 0.
        bp.maneuver_starts_s = [lo for lo,_ in mount_blocks]
    fits, mount_fits = [], []

    def calibrate(index, history):
        diagnostics = {}
        block = mount_blocks[index]
        mount, sigma, gyro = mount_fitter(
            history, mount_blocks[:index+1], diagnostics=diagnostics, **(mount_fit_options or {}))
        if mount is not None and mount_scale is not None:
            mount = mount * np.asarray(mount_scale[index])
        mount_fits.append(dict(accepted=mount is not None, sigma_arcsec=sigma,
                               applied_rad=mount.tolist() if mount is not None else None,
                               **diagnostics))
        if not enabled or block not in BLOCKS:
            return mount
        if gyro is None:
            raise RuntimeError(f'Gyro bias fit failed for seed base {seed}, offset {offset}')
        coast_index = BLOCKS.index(block)
        rows = inertia_rows(history, coasts[coast_index], gyro[index], bp.track_dt)
        inertia, singular = fit_inertia(rows, nominal)
        gain, powered = fit_powered(history, block, coasts[coast_index], inertia, gyro[index], bp.track_dt)
        details = dict(inertia_kg_m2=inertia.tolist(), torque_gain=gain.tolist(),
                       inertia_singular_values=singular.tolist(), coast_windows=len(rows),
                       powered_windows=powered)
        model = dict(inertia=inertia, torque_gain=gain, mount_bias=mount)
        if tracker_fit and mount is not None:
            model['head_mount_biases'] = (diagnostics['head_mount_biases_rad']
                                          if per_head_mount else [mount.tolist()]*2)
        if dynamic:
            if fits:
                # Compare both first-pass fits on the same second maneuver
                # before replacing the predictor's parameters.
                prior = fits[-1]
                prior_inertia = np.array(prior['inertia_kg_m2'])
                args = powered_impulses(history, block, coasts[coast_index],
                                        prior_inertia, prior['gyro_bias_rad_s'], bp.track_dt)
                command, first, last, observed = args
                for label, params in (
                    ('static', (prior['static_gain'], [0.]*3, [0.]*3)),
                    ('dynamic', (prior['torque_gain'], prior['lag_s'], prior['deadband_nm'])),
                ):
                    predicted = predicted_impulse(command, first, last, bp.track_dt, *params)
                    error = (predicted-observed)/prior_inertia * (180.*3600./np.pi)
                    details[f'heldout_{label}_rms_arcsec_s'] = float(
                        np.sqrt(np.mean(np.sum(error**2, axis=1))))
            fitted = fit_dynamic(history, block, coasts[coast_index], inertia,
                                 gyro[index], bp.track_dt, gain)
            details.update(static_gain=gain.tolist(), gyro_bias_rad_s=gyro[index].tolist(), **fitted)
            model.update({k: np.asarray(fitted[k]) for k in ('torque_gain','lag_s','deadband_nm')})
        fits.append(details)
        return model

    record = sad_py.run_mission_batch(1, seed, bp, calibration_epochs=[hi for _,hi in mount_blocks],
                                      calibration=calibrate)
    period = period_of(bp)
    if audit_history is not None:
        audit_history(record, period)
    metrics, volume = measure(record, period)
    result = dict(metrics, pass_tb=volume.tolist(), fits=fits, mount_fits=mount_fits,
                  status=[record['failed'][0],record['reached_track'][0]])
    if audit:
        result['truth_inertia_kg_m2'] = record['plant_inertia_diag'].tolist()
        common = .5*(np.asarray(record['est_st_bias_drawn'])+np.asarray(record['est_st_bias2_drawn']))
        applied = np.zeros(3)
        for fit in mount_fits:
            if fit['accepted']:
                applied = np.asarray(fit['applied_rad'])
            fit['residual_arcsec'] = float(np.linalg.norm(common-applied)*180.*3600./np.pi)
    return result


def run(offset):
    return dict(seed=SEED+offset, off=run_case(offset, False), on=run_case(offset, True))


def plot_coverage(records):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.8), sharey=True, layout='constrained')
    seeds = [r['seed'] for r in records]
    x = np.arange(len(seeds))
    for pass_idx, ax in enumerate(axes):
        off, on = ([r[arm]['ground_50m_coverage_pct'][pass_idx] for r in records]
                   for arm in ('off','on'))
        ax.bar(x-.17, off, .34, label='Model corrections off', color='#005A9C')
        ax.bar(x+.17, on, .34, label='Model corrections on', color='#624498', hatch='//')
        ax.set(title=f'Pass {pass_idx+1}', xlabel='Monte Carlo seed', xticks=x, xticklabels=seeds)
        ax.grid(axis='y', alpha=.2)
    axes[0].set_ylabel('Visible time within 50 m [%]')
    axes[1].legend()
    fig.savefig(PROJECT/'Report/Figures/fig_inertia_torque_pointing_4_mc.png', dpi=180)
    plt.close(fig)


def main():
    with ProcessPoolExecutor(max_workers=RUNS) as pool:
        records = list(pool.map(run, range(RUNS)))
    keys = ('angle_median_arcsec', 'ground_r95_m', 'ground_50m_coverage_pct', 'pass_tb')
    summary = {k:{arm:np.mean([r[arm][k] for r in records], axis=0).tolist()
                  for arm in ('off','on')} for k in keys}
    path = PROJECT/'Python/SAD_Project/results_diagnostics/inertia_torque_pointing_4_mc.json'
    path.write_text(json.dumps(dict(summary=summary, per_seed=records),
                               indent=2, allow_nan=False)+'\n')
    plot_coverage(records)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
