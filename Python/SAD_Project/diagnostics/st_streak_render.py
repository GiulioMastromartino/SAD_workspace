"""Pixel-level star-tracker streak renderer (Part B) -- Python driver.

The renderer itself is the compiled C++ module ``cpp/sensors/sad_streak_render``
(exposed as ``sad_py.streak_render_frame``); this file is the thin Python
driver used by the diagnostics and the analytic validation.  The C++ module:

  * projects the catalogue stars through the lens (20 deg FOV, 1500 stars,
    ``n_max = 20``);
  * integrates the exposure in ``N`` sub-steps, ``N`` large enough that a star
    moves < 0.5 px per step, and sums the pixel-integrated Gaussian PSF with
    flux ``F/N`` per sub-step;
  * is global shutter (no row offsets; the ``rolling_shutter`` flag is reserved
    for a future model and is not implemented);
  * adds photon, dark, read, fixed-pattern and background noise *after* the
    streak;
  * can inject the catalogue sensor's temporal band noise
    (``catalogue_noise``), so it reproduces "catalogue + noise";
  * extracts the centroids and solves the attitude with the same Davenport /
    Wahba q-method as the catalogue sensor.

Analytic checks (see ``--validate``):

  L                = |omega| * t_exp / IFOV                      [px]
  sigma_geom       = sqrt((L/sqrt(12))^2 + psf^2) * IFOV         [rad]
  centroid         = mid-exposure position (zero bias)

Run the analytic validation from ``Python/``::

    PYTHONPATH=$PWD/SAD_Project/python:$PWD \\
        env/bin/python -m SAD_Project.diagnostics.st_streak_render \\
            --validate --catalogue-noise
"""
from __future__ import annotations

import argparse
import json
import math
import os
from math import ceil, sqrt

import numpy as np

# the compiled renderer / model
import sad_py

# ---------------------------------------------------------------------------
# Defaults, kept in step with StreakRenderParams / StreakModelParams.
# ---------------------------------------------------------------------------
FOV_HALF_DEG = 10.0
N_CAT = 1500
N_MAX = 20
CAT_SEED = 2027
N_PIX = 2048
IFOV = (2.0 * FOV_HALF_DEG * math.pi / 180.0) / N_PIX   # rad / px
PSF_SIGMA_PX = 0.6
T_EXP = 0.02                                             # s
STREAK_MAX_PX = 2.0                                      # star-loss knee

BAND_SIG3_LOW = 8.241839770070359e-06    # 1.7 arcsec (3 sigma) [rad]
BAND_SIG3_MID = 2.424164976923453e-05    # 5   arcsec (3 sigma) [rad]
BAND_SIG3_HIGH = 8.726578269733577e-05   # 18  arcsec (3 sigma) [rad]
RATE_LO = 0.008726646259971648           # 0.5 deg/s [rad/s]
RATE_MID = 0.026179938779914945          # 1.5 deg/s [rad/s]

DEFAULT_NOISE = dict(
    flux_e=2.0e5,
    dark_e=0.5,
    read_e=4.0,
    fixed_pattern_e=0.5,
    background_e=30.0,
    qe=1.0,          # folded into flux_e
)

# ---------------------------------------------------------------------------
# Quaternion helpers (attitude construction / error metrics).  The renderer
# and the Wahba solve are C++; these are only the frame conventions.
# ---------------------------------------------------------------------------


def quat_to_dcm(q):
    """Body-from-inertial DCM, exactly ``sad::quat_to_dcm`` (passive)."""
    q = np.asarray(q, float)
    q = q / np.linalg.norm(q)
    x, y, z, w = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y + z * w), 2 * (x * z - y * w)],
        [2 * (x * y - z * w), 1 - 2 * (x * x + z * z), 2 * (y * z + x * w)],
        [2 * (x * z + y * w), 2 * (y * z - x * w), 1 - 2 * (x * x + y * y)],
    ])


def dcm_to_quat(R):
    """Inverse of :func:`quat_to_dcm` (matches ``sad::dcm_to_quat``)."""
    S = np.asarray(R, float).T
    tr = np.trace(S)
    q = np.zeros(4)
    if tr > 0:
        s = 2.0 * sqrt(tr + 1.0)
        q[3] = 0.25 * s
        q[0] = (S[2, 1] - S[1, 2]) / s
        q[1] = (S[0, 2] - S[2, 0]) / s
        q[2] = (S[1, 0] - S[0, 1]) / s
    elif S[0, 0] > S[1, 1] and S[0, 0] > S[2, 2]:
        s = 2.0 * sqrt(1.0 + S[0, 0] - S[1, 1] - S[2, 2])
        q[0] = 0.25 * s
        q[1] = (S[0, 1] + S[1, 0]) / s
        q[2] = (S[0, 2] + S[2, 0]) / s
        q[3] = (S[2, 1] - S[1, 2]) / s
    elif S[1, 1] > S[2, 2]:
        s = 2.0 * sqrt(1.0 + S[1, 1] - S[0, 0] - S[2, 2])
        q[0] = (S[0, 1] + S[1, 0]) / s
        q[1] = 0.25 * s
        q[2] = (S[1, 2] + S[2, 1]) / s
        q[3] = (S[0, 2] - S[2, 0]) / s
    else:
        s = 2.0 * sqrt(1.0 + S[2, 2] - S[0, 0] - S[1, 1])
        q[0] = (S[0, 2] + S[2, 0]) / s
        q[1] = (S[1, 2] + S[2, 1]) / s
        q[2] = 0.25 * s
        q[3] = (S[1, 0] - S[0, 1]) / s
    q /= np.linalg.norm(q)
    if q[3] < 0:
        q = -q
    return q


def quat_mul(a, b):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    av, aw = a[:3], a[3]
    bv, bw = b[:3], b[3]
    v = aw * bv + bw * av + np.cross(av, bv)
    return np.array([v[0], v[1], v[2], aw * bw - np.dot(av, bv)])


def quat_conj(q):
    q = np.asarray(q, float)
    return np.array([-q[0], -q[1], -q[2], q[3]])


def quat_angle_deg(qa, qb):
    dq = quat_mul(np.asarray(qa, float), quat_conj(np.asarray(qb, float)))
    vn = np.linalg.norm(dq[:3])
    return 2.0 * math.atan2(vn, abs(dq[3])) * 180.0 / math.pi


def wahba_quat(s, v):
    """C++ Davenport/Wahba solve (same one the catalogue sensor uses)."""
    s = np.asarray(s, float)
    v = np.asarray(v, float)
    if s.shape != v.shape or s.ndim != 2 or s.shape[1] != 3:
        raise ValueError("wahba_quat expects two (N,3) arrays")
    return np.asarray(
        sad_py.wahba_quat(s.tolist(), v.tolist()), float)


def sidereal_attitude(ra_deg=0.0, dec_deg=0.0, roll_deg=0.0):
    """Deterministic attitude: boresight (+z) at (RA, Dec), roll about it."""
    ra = math.radians(ra_deg)
    dec = math.radians(dec_deg)
    b = np.array([math.cos(dec) * math.cos(ra),
                  math.cos(dec) * math.sin(ra),
                  math.sin(dec)])
    ref = np.array([0.0, 0.0, 1.0])
    if abs(np.dot(ref, b)) > 0.99:
        ref = np.array([1.0, 0.0, 0.0])
    x = np.cross(ref, b)
    x /= np.linalg.norm(x)
    y = np.cross(b, x)
    c, s = math.cos(math.radians(roll_deg)), math.sin(math.radians(roll_deg))
    x2 = c * x + s * y
    y2 = -s * x + c * y
    return dcm_to_quat(np.vstack([x2, y2, b]))


# ---------------------------------------------------------------------------
# Catalogue
# ---------------------------------------------------------------------------
_CAT_CACHE = {}


def catalogue(n_cat=N_CAT, seed=CAT_SEED):
    """Fixed random sky (unit vectors), from the C++ catalogue generator."""
    key = (int(n_cat), int(seed))
    if key not in _CAT_CACHE:
        _CAT_CACHE[key] = np.asarray(
            sad_py.streak_render_catalogue(int(n_cat), int(seed)), float)
    return _CAT_CACHE[key]


# ---------------------------------------------------------------------------
# Analytic model -- thin wrappers over sad_streak_model (C++)
# ---------------------------------------------------------------------------


def streak_length_px(omega, t_exp=T_EXP, ifov=IFOV):
    """L = |omega| * t_exp / IFOV [px].  ``omega`` is a scalar or 2-vector."""
    return float(sad_py.streak_length_px(
        float(np.linalg.norm(omega)), float(t_exp), float(ifov)))


def streak_sigma_rad(L, psf_sigma_px=PSF_SIGMA_PX, ifov=IFOV):
    """sigma_c = sqrt((L/sqrt(12))^2 + psf^2) * IFOV [rad]."""
    return float(sad_py.streak_sigma_geom_rad(
        float(L), float(psf_sigma_px), float(ifov)))


def star_loss_fraction(L, streak_max_px=STREAK_MAX_PX):
    """Fraction of stars kept by the parametric star-loss model."""
    return float(sad_py.streak_stars_kept_fraction(
        float(L), float(streak_max_px)))


def catalogue_band_sigma(w, sigma_static=0.0):
    """Catalogue 1-sigma frame noise at |w| (datasheet band table)."""
    return float(sad_py.streak_band_sigma(
        float(w), RATE_LO, RATE_MID, BAND_SIG3_LOW, BAND_SIG3_MID,
        BAND_SIG3_HIGH, float(sigma_static)))


def catalogue_per_star_sigma(w, n_cat=N_CAT, fov_half_deg=FOV_HALF_DEG,
                             sigma_static=0.0, streak_geom_rad=0.0):
    """Per-star sigma the catalogue sensor draws, in rad."""
    bands = sad_py.StreakModelParams()
    bands.rate_lo = RATE_LO
    bands.rate_mid = RATE_MID
    bands.sig3_low = BAND_SIG3_LOW
    bands.sig3_mid = BAND_SIG3_MID
    bands.sig3_high = BAND_SIG3_HIGH
    return float(sad_py.streak_catalogue_per_star_sigma(
        float(w), float(n_cat), math.radians(float(fov_half_deg)),
        float(sigma_static), float(streak_geom_rad), bands))


# ---------------------------------------------------------------------------
# Renderer -- thin driver over sad_streak_render (C++)
# ---------------------------------------------------------------------------
_SEED_COUNTER = [12345]


def _noise_seed(rng):
    if rng is None:
        _SEED_COUNTER[0] = (_SEED_COUNTER[0] + 0x9E3779B1) & 0xFFFFFFFF
        return _SEED_COUNTER[0]
    if isinstance(rng, (int, np.integer)):
        return int(rng) & 0xFFFFFFFF
    if hasattr(rng, "integers"):
        return int(rng.integers(0, 2 ** 32 - 1))
    return int(np.random.randint(0, 2 ** 32 - 1))


def render_frame(q_true, omega_fp, t_exp=T_EXP, ifov=IFOV,
                 psf_sigma_px=PSF_SIGMA_PX, n_pix=N_PIX,
                 fov_half_deg=FOV_HALF_DEG, n_max=N_MAX,
                 cat=None, cant_deg=0.0, azim_deg=0.0,
                 noise=False, noise_params=None, rng=None,
                 rolling_shutter=False, full_image=False,
                 extra_centroid_sigma_px=0.0,
                 catalogue_noise=False, catalogue_streak_noise=False,
                 catalogue_sigma_static=0.0):
    """Render one exposure with the C++ module.

    ``omega_fp`` is the focal-plane angular rate [rad/s] as a 2-vector
    (a 3-vector body rate is truncated to its transverse part).
    ``catalogue_noise=True`` injects the catalogue sensor's temporal band
    noise; ``catalogue_streak_noise=True`` adds the geometric sigma_c in
    quadrature, matching the streak-on catalogue.

    ``cat`` is kept for API compatibility; the compiled module owns the fixed
    sky and regenerates it from ``cat_seed``, so ``cat`` must be the array from
    :func:`catalogue` (the validation always passes that one).
    """
    if rolling_shutter:
        raise NotImplementedError(
            "rolling shutter is reserved for a future model; the current "
            "sensor is global shutter")
    if noise_params is None:
        noise_params = dict(DEFAULT_NOISE)

    omega = np.asarray(omega_fp, float).ravel()
    if omega.size == 3:
        omega = omega[:2]
    if omega.size != 2:
        raise ValueError("omega_fp must be a 2-vector (or 3-vector body rate)")

    p = sad_py.StreakRenderParams()
    p.n_cat = int(len(cat)) if cat is not None else int(N_CAT)
    p.n_max = int(n_max)
    p.fov_half = math.radians(float(fov_half_deg))
    p.n_pix = int(n_pix)
    p.psf_sigma_px = float(psf_sigma_px)
    p.t_exp = float(t_exp)
    p.ifov = float(ifov)
    p.cat_seed = int(CAT_SEED)
    p.noise = bool(noise)
    p.flux_e = float(noise_params.get("flux_e", 2.0e5))
    p.dark_e = float(noise_params.get("dark_e", 0.5))
    p.read_e = float(noise_params.get("read_e", 4.0))
    p.fixed_pattern_e = float(noise_params.get("fixed_pattern_e", 0.5))
    p.background_e = float(noise_params.get("background_e", 30.0))
    p.catalogue_noise = bool(catalogue_noise)
    p.catalogue_streak_noise = bool(catalogue_streak_noise)
    p.catalogue_sigma_static = float(catalogue_sigma_static)
    p.extra_centroid_sigma_px = float(extra_centroid_sigma_px)
    p.full_image = bool(full_image)
    p.noise_seed = _noise_seed(rng)

    r = sad_py.streak_render_frame(
        p, np.asarray(q_true, float), float(omega[0]), float(omega[1]),
        float(cant_deg), float(azim_deg))

    return dict(
        q_true=np.asarray(q_true, float),
        omega=omega,
        L_px=float(r["L_px"]),
        n_st=int(r["n_st"]),
        cat=cat if cat is not None else catalogue(p.n_cat, CAT_SEED),
        cat_idx=np.asarray(r["cat_idx"], int),
        star_dir_s=np.asarray(r["star_dir_s"], float),
        truth_uv=np.asarray(r["truth_uv"], float),
        centroid_uv=np.asarray(r["centroid_uv"], float),
        sigma_along_px=np.asarray(r["sigma_along_px"], float),
        sigma_cross_px=np.asarray(r["sigma_cross_px"], float),
        peak=np.asarray(r["peak"], float),
        q_est=np.asarray(r["q_est"], float),
        n_used=int(r["n_used"]),
        err_deg=float(r["err_deg"]),
        image=r["image"],
    )


def solve_attitude(frame, ifov=IFOV, n_pix=N_PIX, mask=None):
    """Wahba/q-method on the rendered centroids (C++).  (q_est, n_used)."""
    cent = np.asarray(frame["centroid_uv"], float)
    idx = np.asarray(frame["cat_idx"], int)
    cat = frame.get("cat")
    if cat is None:
        cat = catalogue()
    m = [] if mask is None else np.asarray(mask, bool).astype(int).tolist()
    q, n = sad_py.streak_solve_attitude(
        cent[:, 0].tolist(), cent[:, 1].tolist(), idx.tolist(),
        np.asarray(cat, float).tolist(), float(ifov), int(n_pix), m)
    return np.asarray(q, float), int(n)


# ---------------------------------------------------------------------------
# Analytic validation
# ---------------------------------------------------------------------------


def _measure_geometry(frame, n_star=None, psf_sigma_px=PSF_SIGMA_PX):
    """Per-star geometric quantities from the noiseless render."""
    m = np.isfinite(frame["centroid_uv"][:, 0])
    if n_star is not None:
        m &= np.arange(len(m)) < n_star
    cent = frame["centroid_uv"][m]
    truth = frame["truth_uv"][m]
    sdir = frame["omega"] / max(np.linalg.norm(frame["omega"]), 1e-30)
    if np.linalg.norm(frame["omega"]) == 0:
        sdir = np.array([1.0, 0.0])
    bias_vec = cent - truth
    bias_along = bias_vec @ sdir
    bias_cross = bias_vec @ np.array([-sdir[1], sdir[0]])
    sa = frame["sigma_along_px"][m]
    sc = frame["sigma_cross_px"][m]
    # remove the detector pixel-integration box variance (1/12 px^2)
    sa_geom = np.sqrt(np.clip(sa * sa - 1.0 / 12.0, 0.0, None))
    sc_geom = np.sqrt(np.clip(sc * sc - 1.0 / 12.0, 0.0, None))
    return dict(
        n=int(m.sum()),
        bias_along_px=float(np.mean(bias_along)),
        bias_cross_px=float(np.mean(bias_cross)),
        bias_norm_px=float(np.mean(np.linalg.norm(bias_vec, axis=1))),
        sigma_along_px=float(np.mean(sa_geom)),
        sigma_cross_px=float(np.mean(sc_geom)),
        dL_from_sigma_px=float(np.mean(np.sqrt(np.clip(
            sa_geom * sa_geom - psf_sigma_px ** 2, 0.0, None)) * sqrt(12.0))),
    )


def validate(rate_sweep_deg_s=(-3.0, -2.0, -1.5, -1.0, -0.5, 0.0,
                               0.5, 1.0, 1.5, 2.0, 3.0),
             axis_tests=("x", "y"),
             n_frames=200, seed=2027, fov_half_deg=FOV_HALF_DEG,
             n_pix=N_PIX, psf_sigma_px=PSF_SIGMA_PX, t_exp=T_EXP,
             streak_max_px=STREAK_MAX_PX, cant_deg=0.0, azim_deg=0.0,
             ra_deg=20.0, dec_deg=10.0, verbose=True,
             catalogue_noise=False):
    """Run the analytic validation and return a JSON-serialisable report."""
    ifov = (2.0 * math.radians(fov_half_deg)) / n_pix
    q_true = sidereal_attitude(ra_deg, dec_deg, 0.0)
    cat = catalogue(seed=CAT_SEED)

    report = dict(
        config=dict(
            fov_half_deg=fov_half_deg, n_pix=n_pix, ifov_rad=ifov,
            psf_sigma_px=psf_sigma_px, t_exp=t_exp,
            streak_max_px=streak_max_px, cant_deg=cant_deg,
            azim_deg=azim_deg, ra_deg=ra_deg, dec_deg=dec_deg,
            n_cat=N_CAT, n_max=N_MAX, cat_seed=CAT_SEED,
            n_frames=n_frames, seed=seed,
            catalogue_noise=bool(catalogue_noise),
        ),
        checks=[],
        sweep=[],
        tolerances=dict(
            L_rel=1e-3,
            sigma_geom_rel=0.02,
            centroid_bias_px=0.02,
            attitude_bias_deg=1e-3,
        ),
    )
    ok_all = True

    def check(name, value, limit, passed, detail=""):
        nonlocal ok_all
        ok_all &= bool(passed)
        report["checks"].append(dict(name=name, value=float(value),
                                     limit=float(limit),
                                     passed=bool(passed), detail=detail))

    # ---- 1. static and constant-rate x/y: exact L and zero centroid bias ---
    for axis in axis_tests:
        for rate_deg_s in (0.0, 0.5, -0.5, 1.0, -1.0):
            w = math.radians(abs(rate_deg_s))
            omega = np.array([w, 0.0]) if axis == "x" else np.array([0.0, w])
            if rate_deg_s < 0:
                omega = -omega
            fr = render_frame(q_true, omega, t_exp=t_exp, ifov=ifov,
                              psf_sigma_px=psf_sigma_px, n_pix=n_pix,
                              fov_half_deg=fov_half_deg, cat=cat,
                              cant_deg=cant_deg, azim_deg=azim_deg,
                              noise=False, rng=np.random.default_rng(seed))
            g = _measure_geometry(fr, psf_sigma_px=psf_sigma_px)
            L = streak_length_px(omega, t_exp, ifov)
            sig_model = streak_sigma_rad(L, psf_sigma_px, ifov)
            sig_meas = g["sigma_along_px"] * ifov
            dL = abs(g["dL_from_sigma_px"] - L) / L if L > 0 else 0.0
            dsig = (abs(sig_meas - sig_model) / sig_model) if sig_model > 0 else 0.0
            pref = f"rate_{axis}_{rate_deg_s:+.1f}"
            check(f"{pref}_L_rel", dL, report["tolerances"]["L_rel"],
                  dL <= report["tolerances"]["L_rel"],
                  f"image {g['dL_from_sigma_px']:.4f} px vs model {L:.4f} px")
            check(f"{pref}_sigma_rel", dsig,
                  report["tolerances"]["sigma_geom_rel"],
                  dsig <= report["tolerances"]["sigma_geom_rel"],
                  f"image {sig_meas:.6e} rad vs model {sig_model:.6e} rad")
            check(f"{pref}_bias_px", g["bias_norm_px"],
                  report["tolerances"]["centroid_bias_px"],
                  g["bias_norm_px"] <= report["tolerances"]["centroid_bias_px"],
                  "centroid vs mid-exposure truth")
            q_est, n_used = solve_attitude(fr, ifov, n_pix)
            att = quat_angle_deg(q_est, q_true)
            check(f"{pref}_att_deg", att,
                  report["tolerances"]["attitude_bias_deg"],
                  att <= report["tolerances"]["attitude_bias_deg"],
                  f"{n_used} stars")

    # ---- 2. rate sweep: L, sigma_c, centroid scatter, star loss ------------
    for rate_deg_s in rate_sweep_deg_s:
        w = math.radians(rate_deg_s)
        omega = np.array([w, 0.0])
        L = streak_length_px(omega, t_exp, ifov)
        sig_model = streak_sigma_rad(L, psf_sigma_px, ifov)
        fr0 = render_frame(q_true, omega, t_exp=t_exp, ifov=ifov,
                           psf_sigma_px=psf_sigma_px, n_pix=n_pix,
                           fov_half_deg=fov_half_deg, cat=cat,
                           cant_deg=cant_deg, azim_deg=azim_deg,
                           noise=False, rng=np.random.default_rng(seed))
        g0 = _measure_geometry(fr0, psf_sigma_px=psf_sigma_px)
        rng = np.random.default_rng(seed + 17)
        n_st_used = []
        biases = []
        scat_along = []
        att_errs = []
        for _ in range(n_frames):
            frn = render_frame(q_true, omega, t_exp=t_exp, ifov=ifov,
                               psf_sigma_px=psf_sigma_px, n_pix=n_pix,
                               fov_half_deg=fov_half_deg, cat=cat,
                               cant_deg=cant_deg, azim_deg=azim_deg,
                               noise=not catalogue_noise, rng=rng,
                               catalogue_noise=catalogue_noise,
                               catalogue_streak_noise=False)
            m = np.isfinite(frn["centroid_uv"][:, 0])
            if m.sum() < 3:
                continue
            sdir = frn["omega"] / max(np.linalg.norm(frn["omega"]), 1e-30) \
                if np.linalg.norm(frn["omega"]) > 0 else np.array([1.0, 0.0])
            dv = frn["centroid_uv"][m] - frn["truth_uv"][m]
            biases.append(dv @ sdir)
            scat_along.append(np.mean(np.abs(dv @ sdir)))
            q_est, n_used = solve_attitude(frn, ifov, n_pix)
            att_errs.append(quat_angle_deg(q_est, q_true))
            n_st_used.append(int(m.sum()))
        biases = np.concatenate(biases) if biases else np.array([])
        keep = star_loss_fraction(L, streak_max_px)
        row = dict(
            rate_deg_s=rate_deg_s,
            omega_norm_rad_s=abs(w),
            L_px=L,
            L_image_px=g0["dL_from_sigma_px"],
            sigma_geom_rad=sig_model,
            sigma_geom_image_rad=g0["sigma_along_px"] * ifov,
            sigma_cross_px=g0["sigma_cross_px"],
            centroid_bias_along_px=g0["bias_along_px"],
            centroid_bias_norm_px=g0["bias_norm_px"],
            n_st_mean=float(np.mean(n_st_used)) if n_st_used else 0.0,
            n_st_loss_frac=keep,
            n_st_loss_model=float(N_MAX * keep),
            centroid_scatter_px=float(np.std(biases)) if biases.size else float("nan"),
            centroid_scatter_mean_abs_px=float(np.mean(scat_along)) if scat_along else float("nan"),
            attitude_err_rms_deg=float(np.sqrt(np.mean(np.square(att_errs))))
            if att_errs else float("nan"),
            attitude_err_max_deg=float(np.max(att_errs)) if att_errs else float("nan"),
        )
        report["sweep"].append(row)
        if verbose:
            print(f"  {rate_deg_s:+5.1f} deg/s  L={L:7.3f}px  "
                  f"sigma={sig_model*206264.806:8.3f}\"  "
                  f"n_st={row['n_st_mean']:5.1f}  "
                  f"bias={g0['bias_norm_px']:.4f}px  "
                  f"scatter={row['centroid_scatter_px']:.4f}px  "
                  f"att={row['attitude_err_rms_deg']*3600:.3f}\"")

    for row in report["sweep"]:
        if abs(row["rate_deg_s"]) > 1e-9 and row["L_px"] > 0:
            dL = abs(row["L_image_px"] - row["L_px"]) / row["L_px"]
            check(f"sweep_L_{row['rate_deg_s']:+.1f}", dL,
                  report["tolerances"]["L_rel"],
                  dL <= report["tolerances"]["L_rel"])
            ds = abs(row["sigma_geom_image_rad"] - row["sigma_geom_rad"]) \
                / row["sigma_geom_rad"]
            check(f"sweep_sigma_{row['rate_deg_s']:+.1f}", ds,
                  report["tolerances"]["sigma_geom_rel"],
                  ds <= report["tolerances"]["sigma_geom_rel"])
            check(f"sweep_bias_{row['rate_deg_s']:+.1f}",
                  row["centroid_bias_norm_px"],
                  report["tolerances"]["centroid_bias_px"],
                  row["centroid_bias_norm_px"]
                  <= report["tolerances"]["centroid_bias_px"])

    report["passed"] = bool(ok_all)
    report["n_checks"] = len(report["checks"])
    report["n_failed"] = sum(1 for c in report["checks"] if not c["passed"])
    return report


def _default_results_dir():
    here = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(os.path.dirname(here), "results_diagnostics")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--validate", action="store_true",
                    help="run the analytic validation and write the JSON report")
    ap.add_argument("--frames", type=int, default=200,
                    help="noisy frames per rate point")
    ap.add_argument("--seed", type=int, default=2027)
    ap.add_argument("--rates", type=float, nargs="*", default=None,
                    help="rate sweep [deg/s] (default: -3..3)")
    ap.add_argument("--out", default=None,
                    help="output JSON (default results_diagnostics/st_streak_render.json)")
    ap.add_argument("--image", default=None,
                    help="optional PNG of a sample streak frame")
    ap.add_argument("--catalogue-noise", action="store_true",
                    help="inject the catalogue band-table temporal noise "
                         "(reproduces catalogue + noise instead of the "
                         "detector-only frame error)")
    args = ap.parse_args(argv)

    out = args.out or os.path.join(_default_results_dir(), "st_streak_render.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)

    sweep = tuple(args.rates) if args.rates else (
        -3.0, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0)
    print("st_streak_render: analytic validation (C++ sad_streak_render)")
    report = validate(rate_sweep_deg_s=sweep, n_frames=args.frames,
                      seed=args.seed, catalogue_noise=args.catalogue_noise)
    with open(out, "w") as f:
        json.dump(report, f, indent=2)
    print(f"  -> {out}")
    print(f"  {'PASS' if report['passed'] else 'FAIL'}: "
          f"{report['n_checks'] - report['n_failed']}/{report['n_checks']} checks")
    if report["n_failed"]:
        for c in report["checks"]:
            if not c["passed"]:
                print(f"    FAIL {c['name']}: {c['value']:.6g} > {c['limit']:.6g} "
                      f"({c['detail']})")

    if args.image:
        q = sidereal_attitude(20.0, 10.0, 0.0)
        fr = render_frame(q, np.array([math.radians(3.0), 0.0]),
                          noise=True, full_image=True,
                          rng=np.random.default_rng(1))
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            img = fr["image"]
            yy, xx = np.nonzero(img > np.percentile(img, 99.99))
            if len(xx):
                c = (int(np.median(xx)), int(np.median(yy)))
                half = 160
                crop = img[max(c[1]-half, 0):c[1]+half,
                           max(c[0]-half, 0):c[0]+half]
            else:
                crop = img
            fig, ax = plt.subplots(figsize=(6, 6))
            ax.imshow(crop, origin="lower", cmap="inferno")
            ax.set_title("rendered streak frame (crop)")
            fig.tight_layout()
            fig.savefig(args.image, dpi=140)
            plt.close(fig)
            print(f"  -> {args.image}")
        except Exception as exc:  # pragma: no cover - optional dependency
            print(f"  (image skipped: {exc})")


if __name__ == "__main__":
    os.environ.setdefault("PYTHONPATH", "")
    main()