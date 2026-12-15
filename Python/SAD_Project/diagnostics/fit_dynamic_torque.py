"""Fit a causal first-order command response with a soft deadband."""
import numpy as np
from scipy.optimize import least_squares
from scipy.signal import lfilter


def mean_torque(command, dt, gain, lag, deadband):
    target = gain * np.sign(command) * np.maximum(np.abs(command)-deadband, 0.)
    if lag == 0.:
        return target
    fraction = -np.expm1(-dt/lag)
    ending = lfilter([fraction], [1., fraction-1.], target)
    previous = np.r_[0., ending[:-1]]
    return target + (previous-target)*(lag/dt)*fraction


def powered_impulses(history, block, coasts, inertia, gyro, dt):
    time = np.asarray(history['hist_t']) - dt
    use = (time >= block[0]) & (time < block[1])
    time = time[use]
    rate = np.asarray(history['hist_omega_imu']).reshape(-1,3)[use] - gyro
    command = np.asarray(history['hist_tau_cmd']).reshape(-1,3)[use]
    steps = round(1./dt)
    first = np.arange(0, len(rate)-steps, steps)
    last = first + steps
    # Stay in the fine-pointing command range and omit the coast experiments
    # and the subsequent recovery slews.
    norm = np.linalg.norm(command, axis=1)
    keep = np.max(norm[first[:,None]+np.arange(steps)], axis=1) <= 5e-4
    for start in coasts:
        keep &= (time[last] <= start) | (time[first] >= start+42.)
    first, last = first[keep], last[keep]
    coupling = np.cross(rate, inertia*rate)
    integral = np.vstack((np.zeros(3), np.cumsum(
        .5*(coupling[:-1]+coupling[1:])*dt, axis=0)))
    observed = (rate[last]-rate[first])*inertia+integral[last]-integral[first]
    return command, first, last, observed


def predicted_impulse(command, first, last, dt, gains, lags, deadbands):
    torque = np.column_stack([mean_torque(x,dt,g,l,d)
                              for x,g,l,d in zip(command.T,gains,lags,deadbands)])
    integral = np.vstack((np.zeros(3), np.cumsum(torque*dt, axis=0)))
    return integral[last]-integral[first]


def fit_dynamic(history, block, coasts, inertia, gyro, dt, static_gain):
    command, first, last, observed = powered_impulses(history, block, coasts, inertia, gyro, dt)
    gains, lags, deadbands = [], [], []
    for axis, guess in enumerate(static_gain):
        x, y = command[:,axis], observed[:,axis]
        def residual(v):
            gain, lag_steps, deadband_units = v
            torque = mean_torque(x, dt, gain, lag_steps*dt, deadband_units*1e-5)
            integral = np.r_[0., np.cumsum(torque*dt)]
            error = integral[last]-integral[first]-y
            return (error-np.median(error))/2.4e-6
        fit = least_squares(residual, [np.clip(guess,.5,1.5),.25,.1],
                            bounds=([.5,0.,0.],[1.5,5.,5.]), loss='soft_l1')
        gain, lag_steps, deadband_units = fit.x
        gains.append(gain)
        lags.append(lag_steps*dt)
        deadbands.append(deadband_units*1e-5)
    return dict(torque_gain=gains, lag_s=lags, deadband_nm=deadbands,
                dynamic_fit_windows=len(first))
