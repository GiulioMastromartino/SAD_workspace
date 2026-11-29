"""Unit tests for the single rotation-error metric (diagnostics/error_metric)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from SAD_Project.diagnostics import error_metric as EM

ARCSEC = 206264.80624709636


def _axis_angle(axis, arcsec):
    axis = np.asarray(axis, float)
    axis = axis / np.linalg.norm(axis)
    h = 0.5 * arcsec / ARCSEC
    return np.array([axis[0] * np.sin(h), axis[1] * np.sin(h),
                     axis[2] * np.sin(h), np.cos(h)])


def test_known_rotation_reads_its_angle():
    # a known 10" rotation about x must read 10" (not 5", not 5.07")
    q1 = np.array([0.0, 0.0, 0.0, 1.0])
    q2 = _axis_angle([1, 0, 0], 10.0)
    got = EM.rotation_angle(q1, q2) * ARCSEC
    assert abs(got - 10.0) < 1e-9, got


def test_rotation_angle_is_symmetric_and_composes():
    q1 = np.array([0.0, 0.0, 0.0, 1.0])
    q2 = _axis_angle([0, 1, 0], 10.0)
    q3 = _axis_angle([1, 0, 0], 20.0)
    assert abs(EM.rotation_angle(q2, q1) - EM.rotation_angle(q1, q2)) < 1e-15
    assert abs(EM.rotation_angle(q1, q3) * ARCSEC - 20.0) < 1e-9


def test_cross_los_roll_is_invisible():
    # a roll about the boresight x does not move the boresight: 0 cross-LOS
    q1 = np.array([0.0, 0.0, 0.0, 1.0])
    q2 = _axis_angle([1, 0, 0], 10.0)
    los_body = np.array([1.0, 0.0, 0.0])
    assert EM.cross_los_angle(q1, q2, los_body) < 1e-12


def test_cross_los_pitch_reads_the_angle():
    # a 10" pitch moves the boresight by ~10" in the sky plane
    q1 = np.array([0.0, 0.0, 0.0, 1.0])
    q2 = _axis_angle([0, 1, 0], 10.0)
    los_body = np.array([1.0, 0.0, 0.0])
    got = EM.cross_los_angle(q1, q2, los_body) * ARCSEC
    assert abs(got - 10.0) < 1e-6, got