"""The gap-closer for R adaptation: the two-head differential innovation.

The single-head estimator fails because

    z = H (x_true - x_hat) + noise,   var(z) = P_zz + R,

so R is only separable from the attitude error P_zz.  With two heads observing
the same attitude at the same epoch, the *difference*

    z1 - z2 = (e1 - e2) + (b1 - b2)      (the common attitude error cancels)

has covariance 2R up to the (constant, or slowly varying) bias difference, which
a windowed variance about its mean removes.  So

    R = var_window(z1 - z2) / 2

needs no P at all.  This script demonstrates it on the real kernel: two copies
of the same prior state are each given one head's measurement, so both
innovations are formed against the *same* attitude error (that is what a joint
two-measurement update would do in flight).

    python -m SAD_Project.diagnostics.r_adapt_diff
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'python'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'Python'))

import sad_py
from SAD_Project.optimization.qraukf_params import tuned_theta

AS = 3600.0 * 180.0 / np.pi


def q_of(r):
    a = np.linalg.norm(r)
    if a < 1e-14:
        return np.array([0.0, 0.0, 0.0, 1.0])
    s = np.sin(0.5 * a) / a
    return np.array([r[0] * s, r[1] * s, r[2] * s, np.cos(0.5 * a)])


def qmul(a, b):
    return np.array([
        a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
        a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
        a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
        a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2]])


def make_params(sigma, n_heads=2):
    th = tuned_theta('imu')
    # the tuned vector's fields; the exact values do not matter for the
    # identity being tested, only that both copies use the same state.
    p = sad_py.QraUkfParams()
    p.enabled = True
    p.alpha = 0.05
    p.beta = 2.0
    p.kappa = 0.0
    p.gamma = 30.0
    p.q_obs = sigma * sigma
    p.q_gyro = 1e-8
    p.q_bias = 1e-10
    p.p0_att = 1e-8
    p.p0_bias = 1e-8
    p.p0_st = (10.0 / AS) ** 2
    p.n_st_heads = n_heads
    p.gate_sigma = 0.0
    p.gate_bias_sigma = 0.0
    p.huber_delta = 0.0
    p.adapt = False
    p.rate_source = sad_py.QraRateSource.Imu
    return p


def main():
    rng = np.random.default_rng(11)
    sigma = 19.0 / AS                    # 19" per axis frame noise
    p = make_params(sigma)
    n = 4000
    z1 = np.zeros((n, 3))
    z2 = np.zeros((n, 3))
    b1 = np.array([6.0, -3.0, 2.0]) / AS
    b2 = np.array([-4.0, 5.0, -7.0]) / AS
    for k in range(n):
        # the same prior state for both copies; its attitude error is the
        # common-mode error that a single head cannot separate from R
        st0 = sad_py.QraUkfState()
        sad_py.qraukf_init(st0, p)
        q_true = q_of(rng.normal(0.0, 1.0e-4, 3))    # the truth moves per trial
        # The filter's prior carries a SHARED attitude error dq (the common
        # mode a single head cannot separate from R).  Both head copies start
        # from it, which is what a joint two-measurement update sees.
        dq = rng.normal(0.0, 0.6e-3, 3)              # ~123" prior error
        st0.q = qmul(q_true, q_of(dq))
        st0.initialized = True
        P0 = np.array(st0.P, dtype=float)
        P0[:, :] = 0.0
        P0[0:3, 0:3] = 4.0e-7 * np.eye(3)            # sigma_att ~ 126"
        P0[3:6, 3:6] = p.p0_bias * np.eye(3)
        P0[6:9, 6:9] = p.p0_st * np.eye(3)
        P0[9:12, 9:12] = p.p0_st * np.eye(3)
        st0.P = P0
        for head, (bias, z) in enumerate(((b1, z1), (b2, z2))):
            st = sad_py.QraUkfState()
            sad_py.qraukf_init(st, p)
            st.q = np.array(st0.q)
            st.initialized = True
            st.P = np.array(P0)
            q_meas = qmul(q_true, q_of(-bias + rng.normal(0.0, sigma, 3)))
            inp = sad_py.QraUkfInput()
            inp.q_meas = q_meas
            inp.q_valid = True
            inp.meas_sigma = sigma
            inp.st_head = head
            inp.dt = 0.0
            out = sad_py.QraUkfOutput()
            sad_py.qraukf_step(inp, st, out, 0.0)
            z[k] = np.array(out.innov)

    R = sigma * sigma
    var1 = z1.var(axis=0)
    var2 = z2.var(axis=0)
    d = z1 - z2
    var_d = d.var(axis=0)                       # about the mean: bias removed
    Pzz = np.full(3, 4.0e-7)
    print('per-axis [arcsec^2]                 %s' %
          np.array2string(np.round(var1 * AS ** 2, 0)))
    print('var(z1)   = P_zz + R  predicted    %s' %
          np.array2string(np.round((Pzz + R) * AS ** 2, 0)))
    print('var(z1 - z2) = 2R      predicted   %s' %
          np.array2string(np.round(2 * R * AS ** 2, 0)))
    print('var(z1 - z2)           measured    %s' %
          np.array2string(np.round(var_d * AS ** 2, 0)))
    print('R from the difference  measured    %s  (true %s)' %
          (np.array2string(np.round(var_d / 2 * AS ** 2, 0)),
           np.array2string(np.round(R * AS ** 2, 0))))
    print('R from var(z)-P_zz     measured    %s' %
          np.array2string(np.round((var1 - Pzz) * AS ** 2, 0)))
    # what a single head would return: dominated by P_zz, hence unusable
    print('\nratio (var(z1)-P_zz)/R  = %s' %
          np.array2string(np.round((var1 - Pzz) / R, 2)))
    print('ratio var(z1-z2)/(2R)   = %s' %
          np.array2string(np.round(var_d / (2 * R), 3)))


if __name__ == '__main__':
    main()