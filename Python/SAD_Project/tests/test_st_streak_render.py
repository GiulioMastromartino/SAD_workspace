"""Analytic tests for the pixel-level streak renderer (Part B).

These do not need the compiled module: the renderer is pure numpy and is the
ground truth used to validate the parametric streak layer.
"""
import math

import numpy as np
import pytest

import sad_py

from SAD_Project.diagnostics import st_streak_render as R


def _field():
    return R.sidereal_attitude(20.0, 10.0, 0.0)


def test_renderer_and_model_are_the_cpp_modules():
    """Part B and the Part A math must be the compiled modules."""
    assert hasattr(sad_py, "streak_render_frame")
    assert hasattr(sad_py, "streak_solve_attitude")
    assert hasattr(sad_py, "streak_model_eval")
    assert hasattr(sad_py, "streak_length_px")
    q = _field()
    fr = R.render_frame(q, np.array([0.0, 0.0]))
    # the driver simply wraps sad_py.streak_render_frame
    assert set(("L_px", "centroid_uv", "truth_uv", "cat_idx")).issubset(fr)
    p = sad_py.StreakModelParams()
    p.enabled = True
    o = sad_py.streak_model_eval(p, math.radians(1.0), 8)
    assert o.length_px == pytest.approx(
        sad_py.streak_length_px(math.radians(1.0), p.t_exp, p.ifov))


def test_catalogue_is_unit_and_deterministic():
    c = R.catalogue(200, 7)
    assert c.shape == (200, 3)
    assert np.allclose(np.linalg.norm(c, axis=1), 1.0)
    assert np.array_equal(c, R.catalogue(200, 7))


def test_streak_formulae():
    w = math.radians(3.0)
    L = R.streak_length_px(np.array([w, 0.0]), 0.02, 1.705e-4)
    assert L == pytest.approx(0.02 * w / 1.705e-4, rel=1e-12)
    sig = R.streak_sigma_rad(L, 0.6, 1.705e-4)
    assert sig == pytest.approx(math.sqrt(L * L / 12 + 0.36) * 1.705e-4,
                                rel=1e-12)


def test_quaternion_and_wahba_match_dcm():
    q = _field()
    assert R.quat_angle_deg(q, R.dcm_to_quat(R.quat_to_dcm(q))) < 1e-9
    rng = np.random.default_rng(0)
    v = rng.standard_normal((8, 3))
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    s = (R.quat_to_dcm(q) @ v.T).T
    assert R.quat_angle_deg(R.wahba_quat(s, v), q) < 1e-9


@pytest.mark.parametrize("axis", ["x", "y"])
def test_streak_geometry_and_centroid_bias(axis):
    q = _field()
    psf = 0.6
    for rate_deg_s in (0.0, 0.5, 1.0, 3.0):
        w = math.radians(rate_deg_s)
        omega = np.array([w, 0.0]) if axis == "x" else np.array([0.0, w])
        fr = R.render_frame(q, omega)
        g = R._measure_geometry(fr)
        L = R.streak_length_px(omega)
        # analytic length
        assert g["dL_from_sigma_px"] == pytest.approx(L, rel=1e-2, abs=0.1)
        # analytic geometric sigma
        assert g["sigma_along_px"] * R.IFOV == pytest.approx(
            R.streak_sigma_rad(L, psf), rel=2e-2)
        # centroid sits at the mid-exposure position
        assert g["bias_norm_px"] < 0.02
        # attitude of the noiseless frame is exact
        q_est, n = R.solve_attitude(fr)
        assert n >= 3
        assert R.quat_angle_deg(q_est, q) < 1e-3


def test_static_frame_is_a_pure_psf():
    q = _field()
    fr = R.render_frame(q, np.array([0.0, 0.0]))
    g = R._measure_geometry(fr)
    assert g["sigma_along_px"] == pytest.approx(R.PSF_SIGMA_PX, rel=1e-2)
    assert g["sigma_cross_px"] == pytest.approx(R.PSF_SIGMA_PX, rel=1e-2)


def test_noise_is_added_after_the_streak():
    """The noisy centroid is still the mid-exposure position, with a small
    scatter that grows only through the detector noise."""
    q = _field()
    w = math.radians(1.5)
    rng = np.random.default_rng(3)
    biases = []
    for _ in range(40):
        fr = R.render_frame(q, np.array([w, 0.0]), noise=True, rng=rng)
        m = np.isfinite(fr["centroid_uv"][:, 0])
        biases.append(fr["centroid_uv"][m] - fr["truth_uv"][m])
    b = np.concatenate(biases)
    assert abs(np.mean(b, axis=0)).max() < 0.05   # no systematic bias
    assert np.std(b) < 0.05                        # photon-limited scatter


def test_full_image_and_rolling_shutter_flag():
    q = _field()
    fr = R.render_frame(q, np.array([0.0, 0.0]), full_image=True)
    assert fr["image"].shape == (R.N_PIX, R.N_PIX)
    assert fr["image"].sum() > 0
    with pytest.raises(NotImplementedError):
        R.render_frame(q, np.array([0.0, 0.0]), rolling_shutter=True)


def test_star_loss_fraction():
    assert R.star_loss_fraction(0.5, 2.0) == 1.0
    assert R.star_loss_fraction(2.0, 2.0) == 1.0
    assert R.star_loss_fraction(4.0, 2.0) == pytest.approx(0.5)
    assert R.star_loss_fraction(100.0, 2.0) < 0.03


def test_catalogue_noise_reproduces_the_band_sigma():
    """catalogue_noise injects the datasheet band sigma / sqrt(N_avg)."""
    n_avg = R.N_CAT * (1.0 - math.cos(math.radians(R.FOV_HALF_DEG))) / 2.0
    k_n = math.sqrt(n_avg)
    assert R.catalogue_per_star_sigma(0.0) == pytest.approx(
        (R.BAND_SIG3_LOW / 3.0) / k_n, rel=1e-12)
    assert R.catalogue_per_star_sigma(math.radians(1.0)) == pytest.approx(
        (R.BAND_SIG3_MID / 3.0) / k_n, rel=1e-12)
    assert R.catalogue_per_star_sigma(math.radians(2.0)) == pytest.approx(
        (R.BAND_SIG3_HIGH / 3.0) / k_n, rel=1e-12)

    # the injected per-star scatter must match the model
    q = _field()
    w = math.radians(1.0)
    sig_px = R.catalogue_per_star_sigma(w) / R.IFOV
    rng = np.random.default_rng(5)
    cents = []
    for _ in range(200):
        fr = R.render_frame(q, np.array([w, 0.0]), noise=False,
                            catalogue_noise=True, rng=rng)
        m = np.isfinite(fr["centroid_uv"][:, 0])
        cents.append(fr["centroid_uv"][m] - fr["truth_uv"][m])
    c = np.concatenate(cents)
    assert abs(np.std(c) - sig_px) < 0.25 * sig_px

    # the streak term adds sigma_c in quadrature
    L = R.streak_length_px(np.array([w, 0.0]))
    sig_streak = R.catalogue_per_star_sigma(
        w, streak_geom_rad=R.streak_sigma_rad(L)) / R.IFOV
    assert sig_streak > sig_px
    assert sig_streak == pytest.approx(
        math.sqrt(((R.BAND_SIG3_MID / 3.0) ** 2
                   + R.streak_sigma_rad(L) ** 2)) / k_n / R.IFOV, rel=1e-12)