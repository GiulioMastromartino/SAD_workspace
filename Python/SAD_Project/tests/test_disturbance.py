"""Contract tests for the five-source disturbance aggregator.

The PREFIRE-like preset is the reference case:
  * gravity gradient: closed-form
  * drag: cannonball with the exponential-atmosphere fallback
  * magnetic: tilted dipole and residual dipole
  * third body: tidal force only, zero torque
  * SRP: cannonball with a conical Earth shadow
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
import sad_py  # noqa: E402

R_ORBIT = 6378.137e3 + 520e3
MU = 3.986004418e14
MASS = 14.0
INERTIA = np.diag([0.218, 0.166, 0.082])


def _input():
    u = sad_py.DisturbanceInput()
    u.r_i = np.array([R_ORBIT, 0.0, 0.0])
    u.v_i = np.array([0.0, 7602.0, 0.0])
    u.q_bi = np.array([0.0, 0.0, 0.0, 1.0])
    u.inertia = INERTIA
    u.mass = MASS
    u.mu = MU
    u.sun_dir_i = np.array([0.0, 1.0, 0.0])
    u.r_sun_i = np.array([0.0, 1.496e11, 0.0])
    u.r_moon_i = sad_py.prefire_moon_position(0.0)
    u.t = 0.0
    return u


def _run(p, u):
    st = sad_py.DisturbanceState()
    sad_py.disturbance_init(st, p)
    out = sad_py.DisturbanceOutput()
    sad_py.disturbance_step(u, st, out, 0.1)
    return out


def test_default_budget_is_gravity_gradient_and_magnetic():
    p = sad_py.DisturbanceParams()
    assert p.gravity_gradient.enabled
    assert p.magnetic.enabled
    assert not p.drag.enabled
    assert not p.third_body.enabled
    assert not p.solar_radiation.enabled


def test_flight_config_build_enables_gg_and_magnetic():
    from SAD_Project.core import config as C
    from SAD_Project.optimization.objective import build_batch_params
    from SAD_Project.optimization.params import DEFAULTS

    assert C.DISTURBANCE_GRAVITY_GRADIENT
    assert C.DISTURBANCE_MAGNETIC
    bp, _ = build_batch_params(DEFAULTS)
    assert bp.disturbance.gravity_gradient.enabled
    assert bp.disturbance.magnetic.enabled
    assert not bp.disturbance.drag.enabled
    assert not bp.disturbance.third_body.enabled
    assert not bp.disturbance.solar_radiation.enabled

    # the default BatchParams carries the same flight budget
    b = sad_py.BatchParams()
    assert b.disturbance.gravity_gradient.enabled
    assert b.disturbance.magnetic.enabled


def test_prefire_preset_enables_all_sources():
    p = sad_py.prefire_disturbance_params()
    assert p.gravity_gradient.enabled
    assert p.magnetic.enabled
    assert p.drag.enabled
    assert p.third_body.enabled
    assert p.solar_radiation.enabled
    assert p.drag.area == 0.05
    assert p.drag.cd == 2.2
    assert p.solar_radiation.cr == 1.6
    expected = np.array([-0.459, -0.024, 0.069])
    expected *= 0.028 / np.linalg.norm(expected)
    assert np.allclose(p.magnetic.dipole_b, expected)


def test_residual_dipole_magnitude_is_0028():
    """The residual dipole is 0.028 A m^2 along the reference direction."""
    ref = np.array([-0.459, -0.024, 0.069])
    ref /= np.linalg.norm(ref)
    m = np.array(sad_py.DisturbanceParams().magnetic.dipole_b)
    assert abs(np.linalg.norm(m) - 0.028) < 1e-12
    assert np.allclose(m / np.linalg.norm(m), ref)

    # the all-five preset carries the same vector with magnetic enabled
    b = sad_py.complete_batch_params()
    assert b.disturbance.magnetic.enabled
    assert np.allclose(b.disturbance.magnetic.dipole_b, m)


def test_solar_activity_selects_drag_density():
    lo = sad_py.prefire_disturbance_params(sad_py.SolarActivity.SolarMin)
    mid = sad_py.prefire_disturbance_params(sad_py.SolarActivity.Moderate)
    hi = sad_py.prefire_disturbance_params(sad_py.SolarActivity.SolarMax)
    assert lo.drag.rho_ref == 6.0e-14
    assert mid.drag.rho_ref == 2.5e-13
    assert hi.drag.rho_ref == 1.2e-12


def test_gravity_gradient_matches_closed_form():
    p = sad_py.prefire_disturbance_params()
    u = _input()
    a = np.deg2rad(45.0)
    # Rotate about body y: r enters the x-z plane, so the moment uses
    # Ixx - Izz = 0.136 kg m^2 and reaches the PREFIRE maximum.
    u.q_bi = np.array([0.0, np.sin(a / 2.0), 0.0, np.cos(a / 2.0)])

    got = sad_py.gravity_gradient_torque_b(u, p.gravity_gradient)

    R = np.array([
        [np.cos(a), 0.0, -np.sin(a)],
        [0.0, 1.0, 0.0],
        [np.sin(a), 0.0, np.cos(a)],
    ])
    rb = R @ u.r_i
    expected = (3.0 * MU / np.linalg.norm(u.r_i) ** 5) * np.cross(
        rb, u.inertia @ rb
    )
    assert np.allclose(got, expected, rtol=1e-12, atol=1e-18)
    assert abs(np.linalg.norm(got) - 2.5e-7) < 1.0e-8


def test_drag_cannonball_and_co_rotation():
    p = sad_py.prefire_disturbance_params()
    u = _input()
    out = _run(p, u)
    tau = out.torque_of(sad_py.DisturbanceKind.Drag)
    force = out.force_of(sad_py.DisturbanceKind.Drag)

    omega = 7.2921150e-5
    v_rel = np.array([0.0, 7602.0 - omega * R_ORBIT, 0.0])
    speed = np.linalg.norm(v_rel)
    rho = 2.5e-13
    expected_force = -0.5 * rho * speed * 2.2 * 0.05 * v_rel
    expected_tau = np.cross(np.array([0.02, 0.0, 0.0]), expected_force)

    assert np.allclose(force, expected_force, rtol=1e-12)
    assert np.allclose(tau, expected_tau, rtol=1e-12)
    assert abs(np.linalg.norm(tau) - 1.6e-8) < 0.3e-8


def test_magnetic_tilted_dipole():
    p = sad_py.prefire_disturbance_params()
    u = _input()
    out = _run(p, u)
    tau = out.torque_of(sad_py.DisturbanceKind.Magnetic)

    # Independent tilted-dipole field at t = 0 (GMST0 = 0).
    lat = np.deg2rad(p.magnetic.pole_lat_deg)
    lon = np.deg2rad(p.magnetic.pole_lon_deg)
    north = np.array([
        np.cos(lat) * np.cos(lon),
        np.cos(lat) * np.sin(lon),
        np.sin(lat),
    ])
    m = -north
    rh = u.r_i / np.linalg.norm(u.r_i)
    b = p.magnetic.b0 * (6378.137e3 / np.linalg.norm(u.r_i)) ** 3 * (
        3.0 * np.dot(m, rh) * rh - m
    )
    expected = np.cross(p.magnetic.dipole_b, b)

    assert np.allclose(tau, expected, rtol=1e-12, atol=1e-15)
    assert 2.0e-6 < np.linalg.norm(b) < 5.0e-5
    # |m| = 0.028 A m^2 -> peak torque is sub-micro-Newton-metre
    assert 1.0e-8 < np.linalg.norm(tau) < 2.0e-6


def test_third_body_is_force_only():
    p = sad_py.prefire_disturbance_params()
    u = _input()
    out = _run(p, u)
    tau = out.torque_of(sad_py.DisturbanceKind.ThirdBody)
    force = out.force_of(sad_py.DisturbanceKind.ThirdBody)

    assert np.allclose(tau, 0.0)

    expected = np.zeros(3)
    for r_body, mu in ((u.r_sun_i, 1.32712440018e20),
                      (u.r_moon_i, 4.9028e12)):
        d = r_body - u.r_i
        expected += mu * (d / np.linalg.norm(d) ** 3 -
                          r_body / np.linalg.norm(r_body) ** 3)
    expected *= MASS
    assert np.allclose(force, expected, rtol=1e-12, atol=1e-15)
    assert 1.0e-6 < np.linalg.norm(expected) < 2.0e-5


def test_srp_cannonball_and_shadow():
    p = sad_py.prefire_disturbance_params()
    u = _input()
    out = _run(p, u)
    tau = out.torque_of(sad_py.DisturbanceKind.SolarRadiation)
    force = out.force_of(sad_py.DisturbanceKind.SolarRadiation)

    pressure = 1367.0 / 299792458.0
    expected_force = pressure * 1.6 * 0.05 * np.array([0.0, 1.0, 0.0])
    expected_tau = np.cross(np.array([0.02, 0.0, 0.0]), expected_force)
    assert np.allclose(force, expected_force, rtol=1e-12)
    assert np.allclose(tau, expected_tau, rtol=1e-12)
    assert 5.0e-9 < np.linalg.norm(tau) < 1.2e-8

    # Put the spacecraft behind the Earth: the conical shadow must zero SRP.
    u.r_i = np.array([-R_ORBIT, 0.0, 0.0])
    u.r_sun_i = np.array([1.496e11, 0.0, 0.0])
    out = _run(p, u)
    assert np.allclose(out.force_of(sad_py.DisturbanceKind.SolarRadiation), 0.0)
    assert np.allclose(out.torque_of(sad_py.DisturbanceKind.SolarRadiation), 0.0)


def test_aggregator_sums_all_sources():
    p = sad_py.prefire_disturbance_params()
    u = _input()
    a = np.deg2rad(30.0)
    u.q_bi = np.array([0.0, np.sin(a / 2.0), 0.0, np.cos(a / 2.0)])
    out = _run(p, u)

    for kind in (
        sad_py.DisturbanceKind.GravityGradient,
        sad_py.DisturbanceKind.Drag,
        sad_py.DisturbanceKind.Magnetic,
        sad_py.DisturbanceKind.ThirdBody,
        sad_py.DisturbanceKind.SolarRadiation,
    ):
        assert out.active(kind)

    tau_sum = sum(out.torque_of(k) for k in (
        sad_py.DisturbanceKind.GravityGradient,
        sad_py.DisturbanceKind.Drag,
        sad_py.DisturbanceKind.Magnetic,
        sad_py.DisturbanceKind.ThirdBody,
        sad_py.DisturbanceKind.SolarRadiation,
    ))
    force_sum = sum(out.force_of(k) for k in (
        sad_py.DisturbanceKind.GravityGradient,
        sad_py.DisturbanceKind.Drag,
        sad_py.DisturbanceKind.Magnetic,
        sad_py.DisturbanceKind.ThirdBody,
        sad_py.DisturbanceKind.SolarRadiation,
    ))
    assert np.allclose(out.torque_b, tau_sum)
    assert np.allclose(out.force_b, force_sum)


def test_external_environment_overrides():
    p = sad_py.prefire_disturbance_params()

    # A caller-supplied density overrides the exponential fallback.
    u = _input()
    base = _run(p, u).force_of(sad_py.DisturbanceKind.Drag)
    u.rho = 1.0e-12
    dense = _run(p, u).force_of(sad_py.DisturbanceKind.Drag)
    assert np.linalg.norm(dense) > np.linalg.norm(base)

    # A caller-supplied inertial B field bypasses the tilted dipole.
    u = _input()
    u.b_field_i = np.array([0.0, 0.0, 1.0e-5])
    tau = _run(p, u).torque_of(sad_py.DisturbanceKind.Magnetic)
    assert np.allclose(tau, np.cross(p.magnetic.dipole_b, u.b_field_i))

    # A caller-supplied solar flux scales the SRP force.
    u = _input()
    tau_ref = _run(p, u).force_of(sad_py.DisturbanceKind.SolarRadiation)
    u.solar_flux = 1361.0
    tau_in = _run(p, u).force_of(sad_py.DisturbanceKind.SolarRadiation)
    assert np.isclose(tau_in[1] / tau_ref[1], 1361.0 / 1367.0)


def test_prefire_batch_params_carry_the_case():
    bp = sad_py.prefire_batch_params()
    assert bp.mass == 14.0
    assert bp.R_ORBIT == R_ORBIT
    assert bp.inclination_deg == 97.5
    assert bp.inertia_xx == 0.218
    assert bp.inertia_yy == 0.166
    assert bp.inertia_zz == 0.082
    assert bp.disturbance.solar_radiation.enabled
    assert bp.disturbance.third_body.enabled
