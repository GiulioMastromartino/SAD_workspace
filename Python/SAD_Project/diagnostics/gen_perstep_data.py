"""Generate per-step time-series data for one mission run per variant.

Runs the closed-loop mission batch with history recording for:
  * actuator (run #546, seed 100042, min MAX error)
  * hybrid   (run #437, seed 100042, min MAX error)
  * imu      (run #221, seed 100042, min MAX error)

Each variant is run OFF-LINE (online_tune = False, WP5 optimum held fixed)
so the time series is the baseline filter behaviour.

Writes results_opt/perstep_<variant>_run<run>.npz with columns:
    t, err_deg, nis, innov_x/y/z, bias_x/y/z, q_meas_x/y/z/w,
    omega_meas_x/y/z, torque_cmd_x/y/z, tau_applied_x/y/z, w_true_x/y/z, phase, st_sigma

Notes:
  * innovations/NIS/bias are per-step from the estimator kernel's recorded
    history (run_estimator_kernel) -- they are NOT exposed by the mission
    batch history.  We therefore use the kernel (open-loop, fixed truth
    profile) rather than the closed-loop mission batch.
  * torque_cmd = the commanded torque handed to the filter
    (tau_true * torque_model_scale + torque_model_bias).  The *applied*
    torque after the L1 allocator is NOT recorded by either the kernel or
    the mission batch; leaving the column as NaN with a note.
  * For the actuator variant there is no IMU/gyro measurement: omega_meas is
    zero and bias is the rate-error state (not a gyro bias).
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
PYTHON = os.path.join(ROOT, 'python')
sys.path.insert(0, PYTHON)
sys.path.insert(0, ROOT)

import sad_py  # noqa: E402
from SAD_Project.core import config as C  # noqa: E402
from SAD_Project.optimization.est_kernel_optimizer import (  # noqa: E402
    make_batch_params, make_options)
from SAD_Project.optimization.qraukf_params import space  # noqa: E402
from SAD_Project.optimization.qraukf_optimizer import apply_theta  # noqa: E402

RESULTS = os.path.join(ROOT, 'results_opt')
SEED = 100042

# (variant, run_index) chosen for minimum mission-wide MAX error
RUNS = {
    'actuator': 546,
    'hybrid': 437,
    'imu': 221,
}

# Kernel options matching the mission settings (see make_options defaults)
DURATION = C.T_END
DT = 0.1
T_DETUMBLE = 30.0
T_SLEW = 75.0


def _wp5_theta(variant):
    with open(os.path.join(RESULTS, f'qraukf_result_{variant}_terma_{variant}.json')) as f:
        d = json.load(f)
    names, _, _ = space(variant)
    return np.array([d['params'][n] for n in names], dtype=float), d


def collect(variant, run_index):
    C.STAR_TRACKER_MODEL = 'terma'
    C.IMU_MODEL = 'safran'

    theta, wp5 = _wp5_theta(variant)
    names, _, _ = space(variant)

    bp = make_batch_params(theta, 'qraukf', variant, 'realistic')
    apply_theta(bp, theta, variant)

    opt = make_options(duration=DURATION, dt=DT,
                       t_detumble=T_DETUMBLE, t_slew=T_SLEW,
                       record_history=True)
    opt.history_run = run_index

    # N runs so that run_index is the (run_index)-th run (0-based -> N = run_index+1)
    n_runs = run_index + 1
    res = sad_py.run_estimator_kernel(n_runs, SEED, bp, opt)

    # Extract the recorded history (kernel records for run 0 = history_run)
    t = np.asarray(res['hist_t'], dtype=float)
    q = np.asarray(res['hist_q'], dtype=float).reshape(-1, 4)
    w_true = np.asarray(res['hist_w'], dtype=float).reshape(-1, 3)
    q_meas = np.asarray(res['hist_q_meas'], dtype=float).reshape(-1, 4)
    q_hat = np.asarray(res['hist_q_hat'], dtype=float).reshape(-1, 4)
    omega_meas = np.asarray(res['hist_omega'], dtype=float).reshape(-1, 3)
    torque_cmd = np.asarray(res['hist_tau'], dtype=float).reshape(-1, 3)
    st_sigma = np.asarray(res['hist_sigma'], dtype=float)
    st_valid = np.asarray(res['hist_st_valid'], dtype=int)
    phase = np.asarray(res['hist_phase'], dtype=int)
    err_deg = np.asarray(res['hist_err_deg'], dtype=float)
    nis = np.asarray(res['hist_nis'], dtype=float)

    # Innovations: hist_innov is flat (3 per step)
    innov_flat = np.asarray(res['hist_innov'], dtype=float)
    innov = innov_flat.reshape(-1, 3) if innov_flat.size else np.full((len(t), 3), np.nan)

    # Estimated bias / rate-error: not directly in kernel history output.
    # We can approximate from truth vs estimate: for the slow state, the
    # filter's bias_hat isn't recorded per-step in the kernel.  Leave NaN
    # with a note; NEES/att posterior are available instead.
    bias_hat = np.full((len(t), 3), np.nan)

    # Applied torque (post-allocator) is NOT recorded by kernel or mission batch.
    tau_applied = np.full((len(t), 3), np.nan)

    out = {
        't': t,
        'err_deg': err_deg,
        'nis': nis,
        'innov': innov,
        'bias_hat': bias_hat,
        'q_meas': q_meas,
        'q_hat': q_hat,
        'omega_meas': omega_meas,
        'w_true': w_true,
        'torque_cmd': torque_cmd,
        'tau_applied': tau_applied,
        'st_sigma': st_sigma,
        'st_valid': st_valid,
        'phase': phase,
        'variant': variant,
        'run_index': run_index,
        'seed': SEED,
        'param_names': names,
        'params': {n: float(v) for n, v in zip(names, theta)},
        'notes': (
            'innov/NIS/bias from estimator kernel (open-loop fixed truth profile). '
            'tau_applied (post-allocator) not recorded by kernel or mission batch -> NaN. '
            'bias_hat not recorded per-step by kernel -> NaN. '
            'Actuator variant: no IMU, omega_meas=0, bias=rate-error state.'
        ),
    }
    out_path = os.path.join(RESULTS, f'perstep_{variant}_run{run_index}.npz')
    np.savez(out_path, **out)
    print(f'written: {out_path}  n_steps={len(t)}  t_range=[{t[0]:.1f},{t[-1]:.1f}]')
    return out


def main():
    os.makedirs(RESULTS, exist_ok=True)
    for variant, run_index in RUNS.items():
        print(f'=== {variant} run {run_index} ===')
        collect(variant, run_index)


if __name__ == '__main__':
    main()
