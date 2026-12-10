"""Geodesy consistency: target ECEF -> geodetic round-trip."""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, '..')
sys.path.insert(0, os.path.join(HERE, '..', '..'))

import SAD_Project.optimization.pointing_map as PM


def test_target_geodetic_roundtrip():
    lat = float(PM.C.EARTH_TARGET_LAT_DEG)
    lon = float(PM.C.EARTH_TARGET_LON_DEG)
    p = PM.target_ecef()
    la, lo = PM.geodetic(p)
    assert abs(la - lat) < 1e-9
    assert abs(lo - lon) < 1e-9
    # A target point must have zero distance from itself in ENU.
    e, n = PM.enu_km(lat, lon, la, lo)
    assert np.hypot(e, n) < 1e-9


def test_target_enu_origin_is_zero():
    p = PM.target_ecef()
    la, lo = PM.geodetic(p)
    e, n = PM.enu_km(PM.C.EARTH_TARGET_LAT_DEG, PM.C.EARTH_TARGET_LON_DEG,
                     la, lo)
    assert np.hypot(e, n) * 1e3 < 1e-6