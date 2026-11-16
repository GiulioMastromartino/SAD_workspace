"""Validation of the native NRLMSISE-00 + IGRF-13 environment.

The two models are compiled into the kernel (``cpp/external_environment``):

  * NRLMSISE-00 is Dominik Brodowski's public-domain C reference
    implementation, the same code that produces the published test suite;
  * IGRF-13 is the IAGA 2020.0 main field plus the 2020-25 secular variation,
    synthesised with the Schmidt semi-normalised spherical harmonics.

These tests pin the numerical output at the published reference points and the
provider contract (density and field reach the plant, with no Python callback).
"""

import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
import sad_py  # noqa: E402

# NRLMSISE-00 reference case: doy=172, 29000 UT, 400 km, 60 N, 70 W,
# local solar time 16 h, F10.7 = F10.7A = 150, Ap = 4.  The upstream test
# program prints 4.074714e-15 g/cm^3 for gtd7; gtd7d (the drag model, which
# adds anomalous oxygen) gives 4.0754219605216218e-12 kg/m^3.
NRL_REF = 4.0754219605216218e-12

# IGRF-13 at 2020.0, geocentric r = 6978.137 km, colatitude 40 deg,
# east longitude 20 deg.  Reference computed with ppigrf / the official
# IAGA coefficient table (Br, Btheta, Bphi in nT).
IGRF_REF = (-34501.0914, -15422.4651, 1153.7384)


def _sphere_to_ecef(r_m, colat_deg, lon_deg):
    t = math.radians(colat_deg)
    p = math.radians(lon_deg)
    return np.array([r_m * math.sin(t) * math.cos(p),
                     r_m * math.sin(t) * math.sin(p),
                     r_m * math.cos(t)])


def _ecef_to_br_bt_bp(b_t, colat_deg, lon_deg):
    b = 1e9 * np.asarray(b_t)
    t = math.radians(colat_deg)
    p = math.radians(lon_deg)
    st, ct = math.sin(t), math.cos(t)
    sp, cp = math.sin(p), math.cos(p)
    rhat = np.array([st * cp, st * sp, ct])
    thhat = np.array([ct * cp, ct * sp, -st])
    phhat = np.array([-sp, cp, 0.0])
    return float(b @ rhat), float(b @ thhat), float(b @ phhat)


# ---------------------------------------------------------------------------
# NRLMSISE-00
# ---------------------------------------------------------------------------
def test_nrlmsise_reference_point():
    rho = sad_py.nrlmsise00_density(400.0, 60.0, -70.0, 16.0, 172,
                                    29000.0, 150.0, 150.0, 4.0)
    assert rho == pytest.approx(NRL_REF, rel=1e-12)


def test_nrlmsise_altitude_profile():
    # Monotone decrease over the 300-700 km band at a fixed epoch.
    alts = [300.0, 400.0, 500.0, 600.0, 700.0]
    rho = [sad_py.nrlmsise00_density(a, 0.0, 0.0, 12.0, 172, 43200.0,
                                     150.0, 150.0, 4.0) for a in alts]
    assert all(r > 0.0 for r in rho)
    assert all(rho[i] > rho[i + 1] for i in range(len(rho) - 1))


def test_nrlmsise_solar_activity():
    # High solar flux inflates the thermosphere.
    lo = sad_py.nrlmsise00_density(520.0, 0.0, 0.0, 12.0, 172, 43200.0,
                                   70.0, 70.0, 4.0)
    hi = sad_py.nrlmsise00_density(520.0, 0.0, 0.0, 12.0, 172, 43200.0,
                                   200.0, 200.0, 4.0)
    assert hi > 3.0 * lo


# ---------------------------------------------------------------------------
# IGRF-13
# ---------------------------------------------------------------------------
def test_igrf13_reference_point():
    r = 6978.137e3
    b = sad_py.igrf13_field_ecef(2020.0, _sphere_to_ecef(r, 40.0, 20.0))
    br, bt, bp = _ecef_to_br_bt_bp(b, 40.0, 20.0)
    assert br == pytest.approx(IGRF_REF[0], abs=0.5)
    assert bt == pytest.approx(IGRF_REF[1], abs=0.5)
    assert bp == pytest.approx(IGRF_REF[2], abs=0.5)


def test_igrf13_surface_magnitude():
    # The field at the surface is 25-65 uT everywhere.
    for lat, lon in [(0.0, 0.0), (45.0, 90.0), (-60.0, -120.0), (80.0, 0.0)]:
        # Geocentric radius at the ellipsoid, close enough for a magnitude band.
        b = sad_py.igrf13_field_ecef(2020.0, _sphere_to_ecef(6371.2e3,
                                                            90.0 - lat, lon))
        assert 2.5e-5 < float(np.linalg.norm(b)) < 6.5e-5


def test_igrf13_inertial_rotation_is_orthogonal():
    r_i = np.array([6978.137e3, 0.0, 0.0])
    gmst = 0.7
    b_i = sad_py.igrf13_field_i(2020.0, gmst, r_i)
    # Same physical point expressed in Earth-fixed axes.
    c, s = math.cos(gmst), math.sin(gmst)
    r_ecef = np.array([c * r_i[0] + s * r_i[1],
                       -s * r_i[0] + c * r_i[1],
                       r_i[2]])
    b_ecef = sad_py.igrf13_field_ecef(2020.0, r_ecef)
    assert float(np.linalg.norm(b_i)) == pytest.approx(
        float(np.linalg.norm(b_ecef)), rel=1e-12)


# ---------------------------------------------------------------------------
# Provider wiring
# ---------------------------------------------------------------------------
def test_provider_samples_live_state():
    p = sad_py.ExternalEnvironmentParams()
    p.enabled = True
    p.epoch_year = 2026
    p.epoch_doy = 100
    p.epoch_sec = 0.0
    p.f107 = 150.0
    p.f107a = 150.0
    p.ap = 4.0
    p.igrf_year = 2026.0

    r = np.array([6378.137e3 + 520e3, 0.0, 0.0])
    rho, b = sad_py.external_environment_sample(p, 0.0, r)
    assert 1e-14 < rho < 1e-11
    assert 2e-5 < float(np.linalg.norm(b)) < 6e-5


def test_batch_uses_native_provider():
    bp = sad_py.complete_batch_params()
    ref = sad_py.run_mission_batch(1, 7, bp, None, None)

    bp.external_environment.enabled = True
    bp.external_environment.epoch_year = 2026
    bp.external_environment.epoch_doy = 100
    bp.external_environment.f107 = 150.0
    bp.external_environment.f107a = 150.0
    bp.external_environment.ap = 4.0
    bp.external_environment.igrf_year = 2026.0
    live = sad_py.run_mission_batch(1, 7, bp, None, None)

    for k in ("fuel_used", "box_max", "orbit_err", "final_rate"):
        assert np.isfinite(live[k]).all(), k
    # The live environment must actually move the plant relative to the
    # fallback atmosphere and tilted dipole.
    assert live["box_max"][0] != pytest.approx(ref["box_max"][0], rel=0)


def test_batch_without_provider_is_unchanged():
    # Enabling the switch with use_msis/use_igrf off must be a no-op.
    bp = sad_py.complete_batch_params()
    base = sad_py.run_mission_batch(1, 11, bp, None, None)
    bp.external_environment.enabled = True
    bp.external_environment.use_msis = False
    bp.external_environment.use_igrf = False
    off = sad_py.run_mission_batch(1, 11, bp, None, None)
    for k in ("fuel_used", "box_max", "orbit_err", "final_rate"):
        assert np.array_equal(np.array(base[k]), np.array(off[k])), k
