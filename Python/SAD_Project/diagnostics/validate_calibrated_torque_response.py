"""Fit effective command-to-torque gains on maneuver one and test on maneuver two."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter

import numpy as np

from SAD_Project.diagnostics.compare_optical_throughput_bands import PROJECT, SEED, build
from SAD_Project.diagnostics.joint_ground_calibration import BLOCKS, fit_joint_with_gyro

WINDOW_S = 2.
ARCSEC = 180. * 3600. / np.pi


def nominal_inertia(bp):
    box = np.array([bp.box_x, bp.box_y, bp.box_z])
    fallback = bp.mass / 12. * (np.sum(box**2) - box**2)
    specified = np.array([bp.inertia_xx, bp.inertia_yy, bp.inertia_zz])
    return np.where(specified > 0., specified, fallback)


def window_observations(history, block, inertia, gyro_bias, dt):
    # A row's gyro sample is taken at the beginning of the interval. Its
    # command acts over that interval and the timestamp marks the end.
    t = np.asarray(history['hist_t']) - dt
    mask = (t >= block[0]) & (t < block[1])
    t = t[mask]
    gyro = np.asarray(history['hist_omega_imu']).reshape(-1, 3)[mask] - gyro_bias
    torque = np.asarray(history['hist_tau_cmd']).reshape(-1, 3)[mask]
    spacing = np.diff(t)
    if not np.allclose(spacing, dt, rtol=0., atol=1e-8):
        raise ValueError('Maneuver samples must use a uniform tracking step')
    steps = round(WINDOW_S / dt)
    start = np.arange(0, len(t) - steps, steps)
    end = start + steps
    coupling = np.cross(gyro, inertia * gyro)
    impulse = np.vstack((np.zeros(3), np.cumsum(torque[:-1] * spacing[:, None], axis=0)))
    cross_impulse = np.vstack((np.zeros(3), np.cumsum(
        .5*(coupling[:-1]+coupling[1:]) * spacing[:, None], axis=0)))
    delta = (gyro[end] - gyro[start]) * inertia
    return (impulse[end]-impulse[start], delta+cross_impulse[end]-cross_impulse[start],
            gyro[start], gyro[end], torque[start[:, None]+np.arange(steps)])


def fit_gains(impulse, observed):
    # Centering the fit absorbs a constant torque residual on the training
    # window. The residual itself is never transferred to the second maneuver.
    x = impulse - impulse.mean(axis=0)
    y = observed - observed.mean(axis=0)
    energy = np.sum(x*x, axis=0)
    if np.any(energy == 0.):
        raise ValueError('Insufficient command excitation to fit all three axes')
    return np.sum(x*y, axis=0) / energy


def forecast_rms(initial, measured, command, inertia, gain, dt):
    """Predict each window from its first gyro sample and subsequent commands."""
    omega = initial.copy()
    for torque in command.transpose(1, 0, 2) * gain:
        def acceleration(rate):
            return (torque - np.cross(rate, inertia * rate)) / inertia

        k1 = acceleration(omega)
        k2 = acceleration(omega + .5*dt*k1)
        k3 = acceleration(omega + .5*dt*k2)
        k4 = acceleration(omega + dt*k3)
        omega += (dt/6.)*(k1 + 2*k2 + 2*k3 + k4)
    return (ARCSEC * np.sqrt(np.mean((omega - measured)**2, axis=0))).tolist()


def run(offset):
    import sad_py

    bp = build('Low-elevation intercept', True, offset)
    inertia = nominal_inertia(bp)
    bp.track_duration_s = BLOCKS[0][1] + .4
    first = sad_py.run_mission_batch(1, SEED, bp)
    mount, _, gyro = fit_joint_with_gyro(first, BLOCKS[:1])
    if gyro is None:
        raise RuntimeError(f'Gyro bias fit failed for seed {SEED + offset}')
    gyro_bias = gyro[0]
    x, y, *_ = window_observations(first, BLOCKS[0], inertia, gyro_bias, bp.track_dt)
    gains = fit_gains(x, y)
    del first
    if mount is not None:
        bp.ctrl_st_common_bias_epoch_s = BLOCKS[0][1]
        bp.ctrl_st_common_bias = mount.tolist()
    bp.track_duration_s = BLOCKS[1][1] + .4
    second = sad_py.run_mission_batch(1, SEED, bp)
    xt, _, initial, measured, commands = window_observations(
        second, BLOCKS[1], inertia, gyro_bias, bp.track_dt)
    def rms(command, truth, gain):
        rate_error = ((command * gain - truth) / inertia) * ARCSEC
        return np.sqrt(np.mean(rate_error**2, axis=0)).tolist()
    return dict(seed=SEED+offset, gains=gains.tolist(), mount_fit=mount is not None,
                inertia_kg_m2=inertia.tolist(), gyro_bias_rad_s=gyro_bias.tolist(),
                training_command_rms_nms=np.sqrt(np.mean((x-x.mean(axis=0))**2, axis=0)).tolist(),
                train_baseline=rms(x,y,1.), train_fitted=rms(x,y,gains),
                test_baseline=forecast_rms(initial, measured, commands, inertia, 1., bp.track_dt),
                test_fitted=forecast_rms(initial, measured, commands, inertia, gains, bp.track_dt),
                windows=[len(x),len(xt)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', type=int, default=24)
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    start = perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        records = list(pool.map(run, range(args.runs)))
    baseline = np.array([r['test_baseline'] for r in records])
    fitted = np.array([r['test_fitted'] for r in records])
    gain = np.array([r['gains'] for r in records])
    summary = dict(runs=args.runs, duration_s=perf_counter()-start, window_s=WINDOW_S,
                   gain_p10_p50_p90=np.percentile(gain,[10,50,90],axis=0).tolist(),
                   baseline_rms_arcsec_s=np.sqrt(np.mean(baseline**2,axis=0)).tolist(),
                   fitted_rms_arcsec_s=np.sqrt(np.mean(fitted**2,axis=0)).tolist(),
                   baseline_vector_rms_arcsec_s=float(np.sqrt(np.mean(np.sum(baseline**2,axis=1)))),
                   fitted_vector_rms_arcsec_s=float(np.sqrt(np.mean(np.sum(fitted**2,axis=1)))),
                   improved_runs=int(np.sum(np.sum(fitted**2,axis=1)<np.sum(baseline**2,axis=1))))
    out = PROJECT / 'Python/SAD_Project/results_diagnostics/calibrated_torque_response_small_mc.json'
    out.write_text(json.dumps(dict(summary=summary, per_seed=records), indent=2, allow_nan=False)+'\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
