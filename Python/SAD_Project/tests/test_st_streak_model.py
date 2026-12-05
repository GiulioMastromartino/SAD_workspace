"""Tests for the parametric exposure-streak layer (Part A).

The catalogue sensor is exercised in isolation through the pybind API so the
formulas can be checked exactly:

    L         = |omega| t_exp / IFOV                        [px]
    sigma_c   = sqrt((L/sqrt(12))^2 + psf^2) IFOV           [rad]
    sigma_eff = sqrt(band_sigma^2 + sigma_c^2)
    n_st      falls as streak_max_px / L once L > streak_max_px

The default (streak off) must report the band sigma unchanged and zero
streak terms.
"""
import math

import numpy as np
import pytest

import sad_py

IFOV = 1.7044230976507124e-4
T_EXP = 0.02
PSF = 0.6
MAXPX = 2.0
BAND = {
    "low": 8.241839770070359e-06 / 3.0,
    "mid": 2.424164976923453e-05 / 3.0,
    "high": 8.726578269733577e-05 / 3.0,
}


def _params(streak):
    p = sad_py.CatalogueStarTrackerParams()
    p.performance = False
    p.streak = streak
    p.streak_t_exp = T_EXP
    p.streak_ifov = IFOV
    p.streak_psf_sigma_px = PSF
    p.streak_max_px = MAXPX
    # boresight = body +z, no geometry exclusions, one frame per call
    p.mount_cant_deg = 0.0
    p.mount_azim_deg = 0.0
    p.sun_excl_deg = 0.0
    p.earth_excl_deg = 0.0
    p.dropout_prob = 0.0
    p.t_acq = 0.0
    p.sensor_ts = 0.0
    p.w_max = 1e9
    p.seed = 123
    return p


def _frame(params, rate_deg_s, q=(0.0, 0.0, 0.0, 1.0), axis="x"):
    st = sad_py.CatalogueStarTrackerState()
    sad_py.catalogue_startracker_init(st, params)
    w = math.radians(rate_deg_s)
    omega = [w, 0.0, 0.0] if axis == "x" else [0.0, w, 0.0]
    inp = sad_py.CatalogueStarTrackerInput()
    inp.q_true = list(q)
    inp.omega_body = omega
    out = sad_py.CatalogueStarTrackerOutput()
    sad_py.catalogue_startracker_step(inp, st, out, 0.2)
    return out


def _band(rate_deg_s):
    if rate_deg_s <= 0.5:
        return BAND["low"]
    if rate_deg_s <= 1.5:
        return BAND["mid"]
    return BAND["high"]


def test_streak_off_is_the_old_path():
    p = _params(False)
    for rate in (0.0, 0.5, 1.0, 1.5, 2.0, 3.0):
        out = _frame(p, rate)
        assert out.streak_px == 0.0
        assert out.sig_geom == 0.0
        assert out.sigma == pytest.approx(_band(rate), rel=1e-12)
        assert out.n_st > 0


def test_streak_length_is_exact():
    p = _params(True)
    for rate in (0.0, 0.5, 1.0, 1.5, 2.0, 3.0):
        for axis in ("x", "y"):
            out = _frame(p, rate, axis=axis)
            L = math.radians(rate) * T_EXP / IFOV
            assert out.streak_px == pytest.approx(L, rel=1e-12)


def test_streak_sigma_and_reported_sigma():
    p = _params(True)
    for rate in (0.0, 0.5, 1.0, 1.5, 2.0, 3.0):
        out = _frame(p, rate)
        L = math.radians(rate) * T_EXP / IFOV
        sig_geom = math.sqrt(L * L / 12.0 + PSF * PSF) * IFOV
        assert out.sig_geom == pytest.approx(sig_geom, rel=1e-12)
        sigma_eff = math.sqrt(_band(rate) ** 2 + sig_geom ** 2)
        assert out.sigma == pytest.approx(sigma_eff, rel=1e-12)


def test_star_loss_with_rate():
    p = _params(True)
    prev = None
    for rate in (0.0, 1.0, 1.5, 2.0, 3.0):
        out = _frame(p, rate)
        if prev is not None:
            assert out.n_st <= prev
        prev = out.n_st
    # explicit check at a rate where the loss is large
    out = _frame(p, 3.0)
    n0 = _frame(p, 0.0).n_st
    frac = MAXPX / out.streak_px
    assert out.n_st == pytest.approx(n0 * frac, abs=1.0)


def test_attitude_error_grows_with_the_streak():
    """The frame error is drawn from sigma_eff: its RMS must grow with rate."""
    p = _params(True)
    rng = np.random.default_rng(0)

    def rms(rate):
        vals = []
        for _ in range(120):
            out = _frame(p, rate)
            vals.append(out.err_vs_input_deg)
        return float(np.sqrt(np.mean(np.square(vals))))

    e0 = rms(0.0)
    e3 = rms(3.0)
    assert e3 > e0
    # the ratio tracks sigma_eff(3)/sigma_eff(0) to a factor ~2 (finite sample)
    ratio = e3 / max(e0, 1e-12)
    L = math.radians(3.0) * T_EXP / IFOV
    model = math.sqrt(_band(3.0) ** 2
                      + (math.sqrt(L * L / 12 + PSF * PSF) * IFOV) ** 2) \
        / (math.sqrt(PSF * PSF) * IFOV)
    assert 0.5 * model < ratio < 2.0 * model


def test_model4_mission_plumbing():
    bp = sad_py.BatchParams()
    bp.star_tracker_model = 4
    bp.st_streak = False            # model 4 turns it on by itself
    bp.st_streak_t_exp = T_EXP
    bp.st_streak_ifov = IFOV
    bp.st_streak_psf_sigma_px = PSF
    bp.st_streak_max_px = MAXPX
    bp.att_ukf = False
    bp.est_qraukf = False
    r = sad_py.run_mission_batch(1, 42, bp)
    for k in ("st_streak_px", "st_sig_geom", "st_n_st"):
        assert k in r
        assert np.isfinite(r[k][0])
    assert r["st_streak_px"][0] > 0.0
    assert r["st_sig_geom"][0] > 0.0

    # streak off keeps the old catalogue path: zero streak terms
    bp2 = sad_py.BatchParams()
    bp2.star_tracker_model = 2
    bp2.st_streak = False
    bp2.att_ukf = False
    bp2.est_qraukf = False
    r2 = sad_py.run_mission_batch(1, 42, bp2)
    assert r2["st_streak_px"][0] == 0.0
    assert r2["st_sig_geom"][0] == 0.0


def test_flight_config_keeps_the_streak_models_off():
    """The streak layer / renderer must never be enabled by flight config.

    They are opt-in diagnostics only: the flight selector stays 'basilisk',
    the flag stays False, and every C++ default is off.  A future change that
    flips any of these fails here.
    """
    from SAD_Project.core import config as C

    assert getattr(C, "STAR_TRACKER_MODEL", "basilisk") != "catalogue_streak"
    assert getattr(C, "ST_STREAK", False) is False

    bp = sad_py.BatchParams()
    assert bp.st_streak is False
    assert bp.star_tracker_model != 4

    csp = sad_py.CatalogueStarTrackerParams()
    assert csp.streak is False

    rp = sad_py.StreakRenderParams()
    assert rp.catalogue_noise is False
    assert rp.catalogue_streak_noise is False