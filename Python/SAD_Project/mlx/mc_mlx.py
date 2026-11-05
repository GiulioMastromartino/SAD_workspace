#!/usr/bin/env python3
"""Monte Carlo driver using model_mlx.py (batched MLX on Metal GPU).

Port of the SAD C++ mission batch (cpp/mission_batch/sad_mission_batch.cpp)
to Apple MLX. Full closed-loop mission per lane:
  detumble -> slew -> track phases, Q-PD controller, thruster allocation,
  RK4 plant dynamics, sun environment, gravity-gradient torque,
  optional QRAUKF estimator.

Optimization: mx.eval() every EVAL_EVERY steps to limit graph size while
keeping GPU-CPU sync overhead low.
"""
import sys, time, os, gc
import numpy as np
import mlx.core as mx
mx.set_default_device(mx.gpu)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from model_mlx import (
    compiled_physics_step,
    _step_arrays,
    qraukf_init,
    dispersion_draw,
    MU_EARTH,
    PHASE_DETUMBLE, PHASE_SLEW, PHASE_TRACK,
    SLEW_QUAT,
    N_THRUSTERS,
    DEFAULT_MASS_KG, DEFAULT_INERTIA_KGM2,
    quat_normalize, quat_mul, quat_conj,
    star_tracker_measure, imu_measure,
    sun_vector_eci, sun_pointing_quaternion_batch,
)


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
N = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
SEED = int(sys.argv[2]) if len(sys.argv) > 2 else 100042
HORIZON = float(sys.argv[3]) if len(sys.argv) > 3 else 1000.0
DT_TRACK = float(sys.argv[4]) if len(sys.argv) > 4 else 1.0
DT_SETTLE = 0.1  # detumble/slew always use 0.1 s
USE_ESTIMATOR = len(sys.argv) > 5 and sys.argv[5] == "estimator"
NOISE = len(sys.argv) <= 6 or sys.argv[6] != "nonoise"
EAGER = len(sys.argv) > 7 and sys.argv[7] == "eager"
EVAL_EVERY = 200  # eval every N steps (limits graph size)
USE_COMPILE = not EAGER

# Controller gains (PREFIRE-like 6U defaults from BatchParams)
K_DET, P_DET, KI_DET = 2.0, 4.0, 0.0
K_SLEW, P_SLEW, KI_SLEW = 0.5, 2.0, 0.0
K_TRACK, P_TRACK, KI_TRACK = 0.5, 2.0, 0.0
IMPLICIT_DT = True
IMPLICIT_TRACK_ONLY = True

# Mission thresholds
DETUMBLE_RATE_TOL = 0.05   # rad/s
DETUMBLE_TIME_MIN = 2.0    # s
SLEW_ANGLE_TOL = 0.1       # rad
SLEW_RATE_TOL = 0.05       # rad/s

# Orbit
R_ORBIT_M = 6978137.0  # 600 km altitude [m]
MU = MU_EARTH  # m^3/s^2

# Estimator params (QRAUKF defaults)
ALPHA, BETA, KAPPA, GAMMA = 0.02, 2.0, 0.0, 30.0
Q_OBS = 1e-8
Q_GYRO, Q_BIAS, Q_RATE, Q_ATT = 1e-8, 1e-10, 1e-6, 1e-8
P0_ATT, P0_BIAS, P0_RATE = 1e-8, 1e-8, 2.5e-3
GATE_SIGMA = 5.0
HUBER_DELTA = 3.0
RHO = 0.1
R_MIN, R_MAX = 1e-10, 1e-4
Q_FACTOR_MIN, Q_FACTOR_MAX = 0.1, 10.0
R_RATE = 1e-6
RATE_SOURCE = 0  # 0=Imu, 1=Actuator, 2=ImuAndActuator
EST_TRACK_ONLY = False

# Star tracker
STAR_TRACKER_MODEL = 1  # Terma T1
ST_SIGMA = 3.5e-6
ST_DROPOUT = 0.0
IMU_SIGMA = 1e-4
IMU_MODEL = 0

# Inertia (diagonal, kg m^2)
INERTIA = DEFAULT_INERTIA_KGM2
INV_INERTIA = 1.0 / INERTIA

# Mass
MASS = DEFAULT_MASS_KG

# Dispersion
DISPERSE = True
DISP_R_M = 1000.0
DISP_V_MPS = 0.5


# ---------------------------------------------------------------------------
# Initial state (per lane)
# ---------------------------------------------------------------------------
def init_state(N, seed, disperse):
    """Initial orbital + attitude state per lane."""
    rng = np.random.default_rng(seed)
    # Nominal circular orbit
    r0 = np.array([R_ORBIT_M, 0.0, 0.0], dtype=np.float32)
    v0 = np.array([0.0, np.sqrt(MU / R_ORBIT_M), 0.0], dtype=np.float32)
    q0 = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
    w0 = np.array([0.017, 0.0087, -0.0087], dtype=np.float32)

    if disperse:
        (d_mass, d_inertia, d_tip, d_q0, d_r0, d_v0,
         d_tmax, d_st_sigma) = dispersion_draw(seed, 0, N, DISP_R_M, DISP_V_MPS)
        mass_arr = mx.array(DEFAULT_MASS_KG * d_mass, dtype=mx.float32)
        inertia_arr = mx.array(DEFAULT_INERTIA_KGM2[None, :] * d_inertia, dtype=mx.float32)
        w0_arr = mx.array(w0[None, :] + d_tip, dtype=mx.float32)
        q0_arr = mx.array(d_q0, dtype=mx.float32)
        r0_arr = mx.array(r0[None, :] + d_r0, dtype=mx.float32)
        v0_arr = mx.array(v0[None, :] + d_v0, dtype=mx.float32)
    else:
        mass_arr = mx.full((N,), DEFAULT_MASS_KG, dtype=mx.float32)
        inertia_arr = mx.broadcast_to(
            mx.array(DEFAULT_INERTIA_KGM2, dtype=mx.float32)[None, :], (N, 3))
        w0_arr = mx.broadcast_to(mx.array(w0, dtype=mx.float32)[None, :], (N, 3))
        q0_arr = mx.broadcast_to(mx.array(q0, dtype=mx.float32)[None, :], (N, 4))
        r0_arr = mx.broadcast_to(mx.array(r0, dtype=mx.float32)[None, :], (N, 3))
        v0_arr = mx.broadcast_to(mx.array(v0, dtype=mx.float32)[None, :], (N, 3))

    return mass_arr, inertia_arr, w0_arr, q0_arr, r0_arr, v0_arr


# ---------------------------------------------------------------------------
# Main Monte Carlo
# ---------------------------------------------------------------------------
def run_mc():
    print(f"MLX GPU Monte Carlo: N={N} seed={SEED} horizon={HORIZON}s "
          f"dt_track={DT_TRACK}s estimator={USE_ESTIMATOR} noise={NOISE}")
    print("Device:", mx.default_device(), flush=True)

    t0 = time.perf_counter()

    # ---- Initialize state ----
    mass, inertia, omega, q, r, v = init_state(N, SEED, DISPERSE)
    inv_inertia = 1.0 / inertia

    # Sun direction (constant for all lanes at t=0)
    sun_vec = sun_vector_eci(2460676.5)  # (3,) numpy
    sun_dir = mx.array(sun_vec / np.linalg.norm(sun_vec), dtype=mx.float32)[None, :]
    sun_dir = mx.broadcast_to(sun_dir, (N, 3))

    # Sun-pointing reference (per lane)
    roll_ref = mx.broadcast_to(mx.array([1.0, 0.0, 0.0], dtype=mx.float32)[None, :], (N, 3))
    q_sun = sun_pointing_quaternion_batch(sun_dir, roll_ref)  # (N,4)

    # Phase: all start in detumble
    phase = mx.full((N,), PHASE_DETUMBLE, dtype=mx.int32)
    phase_time = mx.zeros((N,), dtype=mx.float32)

    # Controller integral
    integral = mx.zeros((N, 3), dtype=mx.float32)

    # Estimator state
    if USE_ESTIMATOR:
        q_hat, b_hat, P_att, P_slow, P_cross = qraukf_init(
            N, [0.0, 0.0, 0.0, 1.0], P0_ATT, P0_BIAS, P0_RATE)
        r_diag = mx.full((N, 3), Q_OBS, dtype=mx.float32)
        q_factor = mx.full((N,), 1.0, dtype=mx.float32)
    else:
        q_hat = mx.zeros((N, 4), dtype=mx.float32)
        q_hat = q_hat.at[:, 3].add(mx.ones((N,), dtype=mx.float32))
        b_hat = mx.zeros((N, 3), dtype=mx.float32)
        P_att = mx.zeros((N, 3, 3), dtype=mx.float32)
        P_slow = mx.zeros((N, 3, 3), dtype=mx.float32)
        P_cross = mx.zeros((N, 3, 3), dtype=mx.float32)
        r_diag = mx.zeros((N, 3), dtype=mx.float32)
        q_factor = mx.zeros((N,), dtype=mx.float32)

    # Torque / force (start zero)
    force_b = mx.zeros((N, 3), dtype=mx.float32)
    torque_b = mx.zeros((N, 3), dtype=mx.float32)

    # ---- KPI accumulators ----
    t_det = mx.full((N,), -1.0, dtype=mx.float32)
    t_slew = mx.full((N,), -1.0, dtype=mx.float32)
    t_track_start = mx.full((N,), -1.0, dtype=mx.float32)
    reached_track = mx.zeros((N,), dtype=mx.int32)
    failed = mx.zeros((N,), dtype=mx.int32)

    # Estimate KPIs (accumulate over track phase)
    est_att_sq_track = mx.zeros((N,), dtype=mx.float32)
    est_att_n_track = mx.zeros((N,), dtype=mx.float32)
    est_att_max_track = mx.zeros((N,), dtype=mx.float32)
    est_att_sq_settle = mx.zeros((N,), dtype=mx.float32)
    est_att_n_settle = mx.zeros((N,), dtype=mx.float32)
    est_att_max_settle = mx.zeros((N,), dtype=mx.float32)
    nis_sum_track = mx.zeros((N,), dtype=mx.float32)
    nis_n_track = mx.zeros((N,), dtype=mx.float32)
    fuel_used = mx.zeros((N,), dtype=mx.float32)

    # ---- Sensor noise ----
    st_sigma = ST_SIGMA if STAR_TRACKER_MODEL == 1 else 1e-4

    t_sim = mx.zeros((N,), dtype=mx.float32)

    # ---- Main loop ----
    # Determine step count
    # Detumble/slew use dt=0.1, track uses dt=DT_TRACK
    # We use a fixed dt=0.1 for all phases for simplicity (track dt handled
    # by skipping steps). Actually we use dt_track for track phase.
    # For the MLX port, use a single dt and count substeps.
    dt = DT_SETTLE  # base step
    n_substeps_track = max(1, int(round(DT_TRACK / DT_SETTLE)))

    step = 0
    while True:
        # Current dt: use track_dt during track phase, settle dt otherwise
        is_track = (phase == PHASE_TRACK)
        dt_cur = mx.where(is_track, mx.full((N,), DT_TRACK, dtype=mx.float32),
                          mx.full((N,), DT_SETTLE, dtype=mx.float32))

        # ---- Sensor measurements ----
        if USE_ESTIMATOR:
            q_meas, st_valid = star_tracker_measure(q, st_sigma, ST_DROPOUT)
            omega_meas = imu_measure(omega, b_hat, IMU_SIGMA)
        else:
            q_meas = q
            omega_meas = omega

        # ---- Physics + control step ----
        step_fn = _step_arrays if USE_COMPILE is False else compiled_physics_step
        (t_sim, r, v, q, omega,
         q_hat, b_hat, P_att, P_slow, P_cross,
         phase, phase_time, integral,
         force_b, torque_b,
         r_diag, q_factor, nis, est_err) = step_fn(
            t_sim, r, v, q, omega, q_hat, b_hat, P_att, P_slow, P_cross,
            phase, phase_time, integral,
            force_b, torque_b,
            inertia, inv_inertia, mass, MU,
            q_meas, omega_meas,
            dt_cur,
            ALPHA, BETA, KAPPA, GAMMA, Q_OBS, Q_GYRO, Q_BIAS,
            GATE_SIGMA, HUBER_DELTA, RHO, R_MIN, R_MAX,
            Q_FACTOR_MIN, Q_FACTOR_MAX, q_factor, r_diag,
            DETUMBLE_RATE_TOL, DETUMBLE_TIME_MIN,
            SLEW_ANGLE_TOL, SLEW_RATE_TOL,
            mx.array(SLEW_QUAT, dtype=mx.float32)[None, :], q_sun,
            K_DET, P_DET, KI_DET, K_SLEW, P_SLEW, KI_SLEW,
            K_TRACK, P_TRACK, KI_TRACK,
            IMPLICIT_DT, IMPLICIT_TRACK_ONLY,
            True, USE_ESTIMATOR,
            RATE_SOURCE, omega, R_RATE,
            EST_TRACK_ONLY)

        # ---- Force eval each step (limits lazy-eval graph size) ----
        mx.eval(t_sim, r, v, q, omega, q_hat, b_hat, P_att, P_slow, P_cross,
                phase, phase_time, integral, force_b, torque_b,
                r_diag, q_factor, nis, est_err)
        gc.collect()

        # ---- Periodic eval (limits graph size) ----
        if step % EVAL_EVERY == 0:
            mx.eval(t_sim, r, v, q, omega, phase, failed)

        # ---- Failure detection ----
        r_finite = mx.all(mx.isfinite(r), axis=1)
        w_finite = mx.all(mx.isfinite(omega), axis=1)
        q_finite = mx.all(mx.isfinite(q), axis=1)
        step_failed = mx.where(~r_finite | ~w_finite | ~q_finite, 1, 0)
        failed = mx.maximum(failed, step_failed)

        # ---- Phase transition tracking ----
        newly_detumble = (t_det < 0) & (phase == PHASE_SLEW)
        t_det = mx.where(newly_detumble, t_sim, t_det)

        newly_slew = (t_slew < 0) & (phase == PHASE_TRACK) & (phase_time < dt_cur + 1e-6)
        t_slew = mx.where(newly_slew, t_sim, t_slew)

        newly_track = (t_track_start < 0) & (phase == PHASE_TRACK) & (phase_time < dt_cur + 1e-6)
        t_track_start = mx.where(newly_track, t_sim, t_track_start)
        reached_track = mx.where(phase == PHASE_TRACK, 1, reached_track)

        # ---- Estimate KPI accumulation ----
        if USE_ESTIMATOR:
            in_track = (phase == PHASE_TRACK)
            in_settle = (phase != PHASE_TRACK)

            est_att_sq_track = mx.where(in_track,
                                        est_att_sq_track + est_err ** 2,
                                        est_att_sq_track)
            est_att_n_track = mx.where(in_track,
                                       est_att_n_track + 1.0,
                                       est_att_n_track)
            est_att_max_track = mx.maximum(
                mx.where(in_track, est_err, mx.zeros((N,), dtype=mx.float32)),
                est_att_max_track)

            est_att_sq_settle = mx.where(in_settle,
                                         est_att_sq_settle + est_err ** 2,
                                         est_att_sq_settle)
            est_att_n_settle = mx.where(in_settle,
                                        est_att_n_settle + 1.0,
                                        est_att_n_settle)
            est_att_max_settle = mx.maximum(
                mx.where(in_settle, est_err, mx.zeros((N,), dtype=mx.float32)),
                est_att_max_settle)

            nis_sum_track = mx.where(in_track, nis_sum_track + nis, nis_sum_track)
            nis_n_track = mx.where(in_track, nis_n_track + 1.0, nis_n_track)

        # ---- Fuel (approximate from torque magnitude) ----
        fuel_used = fuel_used + mx.sum(mx.abs(torque_b), axis=-1) * dt_cur * 1e-5

        # ---- Termination ----
        step += 1
        t_max = mx.full((N,), HORIZON, dtype=mx.float32)
        all_done = mx.all((phase == PHASE_TRACK) & (t_sim >= HORIZON)) | \
                   mx.all(failed == 1) | \
                   (step * DT_SETTLE > HORIZON * 2)
        if mx.all(all_done).item():
            break

        if step % EVAL_EVERY == 0:
            if mx.all(failed == 1).item():
                print(f"  All trials failed at step {step}, stopping.")
                break

    # ---- Final eval ----
    mx.eval(t_sim, r, v, q, omega, phase, reached_track, failed,
            est_att_sq_track, est_att_n_track, est_att_max_track,
            est_att_sq_settle, est_att_n_settle, est_att_max_settle,
            nis_sum_track, nis_n_track, fuel_used)

    wall = time.perf_counter() - t0

    # ---- Convert to numpy ----
    t_sim_np = np.asarray(t_sim)
    r_np = np.asarray(r)
    v_np = np.asarray(v)
    q_np = np.asarray(q)
    omega_np = np.asarray(omega)
    phase_np = np.asarray(phase)
    reached_track_np = np.asarray(reached_track)
    failed_np = np.asarray(failed)

    final_rate = np.sqrt(np.sum(omega_np * omega_np, axis=1))

    if USE_ESTIMATOR:
        est_att_n_track_np = np.asarray(est_att_n_track)
        est_att_sq_track_np = np.asarray(est_att_sq_track)
        est_att_rms_track = np.sqrt(np.where(est_att_n_track_np > 0,
                                             est_att_sq_track_np / np.maximum(est_att_n_track_np, 1),
                                             0))
        est_att_max_track_np = np.asarray(est_att_max_track)
        est_att_n_settle_np = np.asarray(est_att_n_settle)
        est_att_sq_settle_np = np.asarray(est_att_sq_settle)
        est_att_rms_settle = np.sqrt(np.where(est_att_n_settle_np > 0,
                                              est_att_sq_settle_np / np.maximum(est_att_n_settle_np, 1),
                                              0))
        est_att_max_settle_np = np.asarray(est_att_max_settle)
        nis_n_track_np = np.asarray(nis_n_track)
        nis_sum_track_np = np.asarray(nis_sum_track)
        nis_mean_track = np.where(nis_n_track_np > 0,
                                  nis_sum_track_np / np.maximum(nis_n_track_np, 1),
                                  0)
    else:
        est_att_rms_track = np.zeros(N)
        est_att_max_track_np = np.zeros(N)
        est_att_rms_settle = np.zeros(N)
        est_att_max_settle_np = np.zeros(N)
        nis_mean_track = np.zeros(N)

    # ---- Summary ----
    print(f"\n=== MLX GPU Monte Carlo ===")
    print(f"N={N} seed={SEED} wall={wall:.3f}s ({1000*wall/N:.2f} ms/run)")
    print(f"device={mx.default_device()} horizon={HORIZON}s estimator={USE_ESTIMATOR}")
    print(f"failed={int(failed_np.sum())}/{N} reached_track={int(reached_track_np.sum())}/{N}")
    print(f"final_rate median={np.median(final_rate):.6f} rad/s  "
          f"p95={np.percentile(final_rate, 95):.6f} max={np.max(final_rate):.6f}")
    print(f"fuel_used median={np.median(np.asarray(fuel_used)):.6f} kg")
    if USE_ESTIMATOR:
        print(f"est_att_rms_track median={np.median(est_att_rms_track):.6f} rad  "
              f"p90={np.percentile(est_att_rms_track, 90):.6f} max={np.max(est_att_rms_track):.6f}")
        print(f"est_att_rms_settle median={np.median(est_att_rms_settle):.6f} rad  "
              f"max={np.max(est_att_rms_settle):.6f}")
        print(f"est_att_max_track median={np.median(est_att_max_track_np):.6f} rad  "
              f"max={np.max(est_att_max_track_np):.6f}")
        print(f"nis_mean_track median={np.median(nis_mean_track):.3f}")

    # ---- Orbit box (max radius deviation) ----
    r_norm = np.sqrt(np.sum(r_np * r_np, axis=1))
    box_err_m = np.abs(r_norm - R_ORBIT_M)
    box_err_km = box_err_m / 1000.0
    print(f"orbit_box_max median={np.median(box_err_km):.3f} km  "
          f"p90={np.percentile(box_err_km, 90):.3f} km  max={np.max(box_err_km):.3f} km")

    # ---- Track pointing error (body +X to sun) ----
    # Approximate: angle between q and q_sun (computed in numpy)
    q_sun_np = np.asarray(q_sun)  # (N,4)
    # q_err = q * q_sun^{-1} (error quaternion)
    qx, qy, qz, qw = q_np[..., 0], q_np[..., 1], q_np[..., 2], q_np[..., 3]
    swx, swy, swz, sww = q_sun_np[..., 0], q_sun_np[..., 1], q_sun_np[..., 2], q_sun_np[..., 3]
    # q_conj = [-qx, -qy, -qz, qw]
    q_err_x = qw * swx - qx * sww - qy * swz + qz * swy
    q_err_y = qw * swy + qx * swz - qy * sww - qz * swx
    q_err_z = qw * swz - qx * swy + qy * swx - qz * sww
    q_err_w = qw * sww + qx * swx + qy * swy + qz * swz
    q_err_s = q_err_w
    flip = q_err_s < 0
    q_err_x = np.where(flip, -q_err_x, q_err_x)
    q_err_y = np.where(flip, -q_err_y, q_err_y)
    q_err_z = np.where(flip, -q_err_z, q_err_z)
    q_err_vec_norm = np.sqrt(q_err_x**2 + q_err_y**2 + q_err_z**2)
    track_ang = 2.0 * np.arctan2(q_err_vec_norm, np.abs(q_err_s))
    track_ang_deg = track_ang * 180.0 / np.pi
    in_track = (phase_np == PHASE_TRACK)
    track_ang_in_track = np.where(in_track, track_ang_deg, 0.0)
    print(f"track_ang_mean median={np.median(track_ang_in_track):.2f} deg  "
          f"max={np.max(track_ang_in_track):.2f} deg")

    return {
        'wall': wall, 'N': N, 'seed': SEED,
        'failed': int(failed_np.sum()), 'reached_track': int(reached_track_np.sum()),
        'final_rate_median': float(np.median(final_rate)),
        'final_rate_p95': float(np.percentile(final_rate, 95)),
        'final_rate_max': float(np.max(final_rate)),
        'est_att_rms_track_median': float(np.median(est_att_rms_track)) if USE_ESTIMATOR else None,
        'est_att_max_track_median': float(np.median(est_att_max_track_np)) if USE_ESTIMATOR else None,
        'box_max_median': float(np.median(box_err_km)),
        'track_ang_median': float(np.median(track_ang_in_track)),
    }


if __name__ == "__main__":
    run_mc()
