"""Synthetic tests for the gyro-assisted tracker-bias calibration.

No mission is run.  The tests pin the frame and the estimator:

  * a body-frame additive bias conjugates the body-frame relative rotation
    and moves it by a measurable amount; the inertial-frame relative rotation
    is exactly invariant;
  * with clean star-tracker and gyro data the three-axis slew sequence
    recovers the bias to numerical precision with rank 3.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'python'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from SAD_Project.diagnostics.gyro_bias_calibration import (
    AS, frame_sensitivity, make_holds, simulate_once)


def _q0():
    q = np.array([0.2, -0.1, 0.05, 0.97])
    return q / np.linalg.norm(q)


def test_body_frame_sees_bias_inertial_frame_does_not():
    q_holds, _ = make_holds(_q0(), 1, 90.0)
    b = np.array([10.0, 0.0, 0.0])
    fs = frame_sensitivity(q_holds, b)
    assert fs['body_frame_shift_as'] > 10.0
    assert abs(fs['inertial_frame_shift_as']) < 1e-8


def test_clean_three_axis_sequence_recovers_bias():
    q_holds, slews = make_holds(_q0(), 1, 90.0)
    b = np.array([8.0, -5.0, 12.0])
    rng = np.random.default_rng(2)
    out = simulate_once(q_holds, slews, 90.0, 30.0, 60.0, b,
                        st_sigma_as=0.0, n_frames=1,
                        arw_as_sqrt_s=0.0,
                        gyro_bias_as_s=np.zeros(3), rng=rng)
    assert out['rank'] == 3
    assert np.allclose(out['b_hat_as'], b, atol=1e-6), out['b_hat_as']


def test_angle_scales_the_signal():
    b = np.array([10.0, 0.0, 0.0])
    shifts = []
    for ang in (30.0, 60.0, 90.0):
        q_holds, _ = make_holds(_q0(), 1, ang)
        shifts.append(frame_sensitivity(q_holds, b)['body_frame_shift_as'])
    assert shifts[0] < shifts[1] < shifts[2]
    assert shifts[2] > 1.3 * shifts[1]


if __name__ == '__main__':
    raise SystemExit(__import__('pytest').main([__file__, '-q']))