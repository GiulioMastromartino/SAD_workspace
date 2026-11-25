"""Sensors (reference)."""
import numpy as np
from .config import (STAR_SIGMA, STAR_RATE_CAP, STAR_DROPOUT,
                     TERMA_STAR_SIGMA_STATIC, TERMA_STAR_SIGMA_LOW,
                     TERMA_STAR_SIGMA_MID, TERMA_STAR_SIGMA_HIGH,
                     TERMA_STAR_RATE_FULL, TERMA_STAR_RATE_MID,
                     TERMA_STAR_RATE_REDUCED, TERMA_STAR_SUN_EXCL_DEG,
                     TERMA_STAR_DROPOUT)

def star_tracker_measure(q_true, omega_body, sun_dir_b, rng=None):
    if rng is None: rng=np.random.default_rng(0)
    q_true=np.asarray(q_true,float)
    omega_body=np.asarray(omega_body,float)
    if np.linalg.norm(omega_body)>STAR_RATE_CAP:
        return None
    sun_dir_b=np.asarray(sun_dir_b,float)
    if np.linalg.norm(sun_dir_b)>1e-9:
        sd=sun_dir_b/np.linalg.norm(sun_dir_b)
        if sd[0]>0.9:
            return None
    if rng.random()<STAR_DROPOUT:
        return None
    err=rng.normal(0,STAR_SIGMA,3)
    a=np.linalg.norm(err)
    if a<1e-12:
        qerr=np.array([0,0,0,1.0])
    else:
        qerr=np.array([err[0]*np.sin(a/2)/a, err[1]*np.sin(a/2)/a, err[2]*np.sin(a/2)/a, np.cos(a/2)])
    from .dynamics import quat_mul, quat_normalize
    return quat_normalize(quat_mul(qerr,q_true))

def terma_star_tracker_measure(q_true, omega_body, sun_dir_b, rng=None, t_since_init=1e9):
    """Terma T1 star tracker (docs/star_tracker_datasheet.pdf).

    Sun exclusion cone, slew-rate-dependent performance bands, and an
    optional acquisition delay.  Returns None on dropout.
    """
    if rng is None: rng=np.random.default_rng(0)
    q_true=np.asarray(q_true,float)
    omega_body=np.asarray(omega_body,float)
    rate=float(np.linalg.norm(omega_body))
    if rate>TERMA_STAR_RATE_REDUCED:
        return None
    sun_dir_b=np.asarray(sun_dir_b,float)
    if np.linalg.norm(sun_dir_b)>1e-9:
        sd=sun_dir_b/np.linalg.norm(sun_dir_b)
        cos_excl=np.cos(np.deg2rad(TERMA_STAR_SUN_EXCL_DEG))
        if sd[0]>cos_excl:
            return None
    if t_since_init < 0.0:  # acquisition handled by caller via t_since_init
        return None
    if rng.random()<TERMA_STAR_DROPOUT:
        return None
    if rate<=TERMA_STAR_RATE_FULL:
        sigma=TERMA_STAR_SIGMA_LOW
    elif rate<=TERMA_STAR_RATE_MID:
        sigma=TERMA_STAR_SIGMA_MID
    else:
        sigma=TERMA_STAR_SIGMA_HIGH
    # floor by static spatial error
    sigma=max(sigma, TERMA_STAR_SIGMA_STATIC)
    err=rng.normal(0,sigma,3)
    a=np.linalg.norm(err)
    if a<1e-12:
        qerr=np.array([0,0,0,1.0])
    else:
        qerr=np.array([err[0]*np.sin(a/2)/a, err[1]*np.sin(a/2)/a, err[2]*np.sin(a/2)/a, np.cos(a/2)])
    from .dynamics import quat_mul, quat_normalize
    return quat_normalize(quat_mul(qerr,q_true))

def imu_measure(omega_true, bias, rng=None, dt=0.1):
    if rng is None: rng=np.random.default_rng(0)
    omega_true=np.asarray(omega_true,float)
    noise=rng.normal(0,1,3)* (0.01e-3)/np.sqrt(dt)
    return omega_true + np.asarray(bias,float) + noise


def star_tracker_measure_for(model, q_true, omega_body, sun_dir_b, rng=None, **kw):
    """Dispatch to the selected star tracker model ('basilisk' or 'terma')."""
    if model == 'terma':
        return terma_star_tracker_measure(q_true, omega_body, sun_dir_b, rng=rng, **kw)
    return star_tracker_measure(q_true, omega_body, sun_dir_b, rng=rng)


def safran_imu_systematics(rng, bias0_max=None, misalign_max=None, scale_max=None):
    """Draw the per-run systematic errors of the STIM277H gyro, once per run.

    Mirrors safran_imu_init() in cpp/sensors/sad_sensor_safran_imu.cpp:
    b0 ~ U(+-bias0_max), theta ~ U(+-misalign_max), SF ~ U(+-scale_max), and
    GA = (I + diag(SF)) (I - [theta x])   (lab 8 p. 3, lecture 10 p. 63).
    Returns (GA, b0).
    """
    from .config import (SAFRAN_GYRO_BIAS0_MAX, SAFRAN_GYRO_MISALIGN_MAX,
                         SAFRAN_GYRO_SCALE_MAX)
    if bias0_max is None: bias0_max = SAFRAN_GYRO_BIAS0_MAX
    if misalign_max is None: misalign_max = SAFRAN_GYRO_MISALIGN_MAX
    if scale_max is None: scale_max = SAFRAN_GYRO_SCALE_MAX
    b0 = rng.uniform(-1.0, 1.0, 3) * bias0_max
    th = rng.uniform(-1.0, 1.0, 3) * misalign_max
    sf = rng.uniform(-1.0, 1.0, 3) * scale_max
    S = np.array([[0.0, -th[2], th[1]],
                  [th[2], 0.0, -th[0]],
                  [-th[1], th[0], 0.0]])
    GA = np.diag(1.0 + sf) @ (np.eye(3) - S)
    return GA, b0


def safran_imu_measure(omega_true, bias, rng=None, dt=0.1, GA=None, b0=None):
    """Safran STIM277H gyro step, mirror of
    cpp/sensors/sad_sensor_safran_imu.cpp:

        omega_M = Q_lsb( sat_+-FSR( GA * omega_true + b0 + n_ARW + b_RRW ) )

    `bias` is the random-walk part; `b0` and `GA` are the per-run systematics
    from safran_imu_systematics() (None = ideal sensor).  Returns the new
    measurement and the new walk.
    """
    from .config import (SAFRAN_GYRO_ARW, SAFRAN_GYRO_RRW, SAFRAN_GYRO_FSR,
                         SAFRAN_GYRO_LSB)
    if rng is None: rng = np.random.default_rng(0)
    omega_true = np.asarray(omega_true, float)
    bias = np.asarray(bias, float).copy()
    if b0 is None: b0 = np.zeros(3)
    if GA is None: GA = np.eye(3)
    h = dt if dt > 1e-9 else 1e-9
    # ARW then RRW, the same draw order as the C++ step
    noise = rng.normal(0.0, 1.0, 3) * (SAFRAN_GYRO_ARW / np.sqrt(h))
    bias = bias + rng.normal(0.0, 1.0, 3) * (SAFRAN_GYRO_RRW / np.sqrt(h)) * h
    w = GA @ omega_true + np.asarray(b0, float) + bias + noise
    w = np.clip(w, -SAFRAN_GYRO_FSR, SAFRAN_GYRO_FSR)
    w = np.round(w / SAFRAN_GYRO_LSB) * SAFRAN_GYRO_LSB
    return w, bias
