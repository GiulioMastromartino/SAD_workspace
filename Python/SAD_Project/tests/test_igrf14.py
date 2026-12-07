"""IGRF-14 Fortran reference (optional module).

Skipped when the build had no Fortran compiler and ``sad_py.igrf14_*`` is
absent.  The checks pin the wrapper to the same field as the already-validated
IGRF-13 C++ implementation in 2020 (both generations use the definitive 2020
model, so they must agree to well below the non-dipole terms).
"""
import math

import numpy as np
import pytest

import sad_py

pytestmark = pytest.mark.skipif(
    not hasattr(sad_py, "igrf14_syn"),
    reason="sad_py was built without the IGRF-14 Fortran module")


def _ecef(lat_deg, lon_deg, r_m):
    lat = math.radians(lat_deg)
    lon = math.radians(lon_deg)
    return np.array([r_m * math.cos(lat) * math.cos(lon),
                     r_m * math.cos(lat) * math.sin(lon),
                     r_m * math.sin(lat)])


def test_igrf14_agrees_with_igrf13_in_2020():
    r = _ecef(20.0, 10.0, 6378.137e3 + 520e3)
    b14 = np.array(sad_py.igrf14_field_ecef(2020.0, r))
    b13 = np.array(sad_py.igrf13_field_ecef(2020.0, r))
    n14, n13 = np.linalg.norm(b14), np.linalg.norm(b13)
    assert abs(n14 - n13) / n13 < 0.01
    cosang = np.dot(b14, b13) / (n14 * n13)
    assert math.degrees(math.acos(np.clip(cosang, -1.0, 1.0))) < 1.0


def test_igrf14_ned_and_ecef_are_the_same_field():
    lat, lon, alt = 20.0, 10.0, 520.0
    r_m = 6378.137e3 + alt * 1e3
    r = _ecef(lat, lon, r_m)

    n, e, d, f = sad_py.igrf14_syn(0, 2026.0, 2, r_m / 1e3, 90.0 - lat, lon)
    assert 10_000.0 < f < 70_000.0
    assert abs(f - math.sqrt(n * n + e * e + d * d)) < 1e-6

    b = np.array(sad_py.igrf14_field_ecef(2026.0, r))
    assert abs(np.linalg.norm(b) * 1e9 - f) < 1e-6


def test_dipole_map_helper_is_a_dipole():
    from SAD_Project.diagnostics import igrf14_vs_dipole_map as M

    lat = math.radians(M.POLE_LAT_DEG)
    lon = math.radians(M.POLE_LON_DEG)
    north = np.array([math.cos(lat) * math.cos(lon),
                      math.cos(lat) * math.sin(lon),
                      math.sin(lat)])
    r_pole = M.R_EARTH_M * north
    r_eq = np.array([M.R_EARTH_M, 0.0, 0.0])
    # On the geomagnetic axis the field is ~2*B0; near the equator ~B0.
    assert np.linalg.norm(M.dipole_field_ecef(r_pole)) == pytest.approx(
        2.0 * M.B0_T, rel=1e-9)
    assert 0.5 * M.B0_T < np.linalg.norm(M.dipole_field_ecef(r_eq)) < 1.5 * M.B0_T