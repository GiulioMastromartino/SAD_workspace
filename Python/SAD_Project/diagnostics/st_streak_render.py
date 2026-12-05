"""Pixel-level star-tracker streak renderer (Part B, the ground truth for A).

The catalogue sensor (``star_tracker_model = 2/4``) models the exposure smear
analytically: a star moving at ``omega`` during ``t_exp`` is replaced by an
extra attitude-noise term.  This module renders the same exposure at pixel
level so that model can be checked against a physically-built streak:

  * project the catalogue stars through the lens (same 20 deg FOV, 1500 stars,
    ``n_max = 20`` as :class:`CatalogueStarTrackerParams`);
  * integrate the exposure in ``N`` sub-steps, ``N`` large enough that a star
    moves < 0.5 px per step, and sum the pixel-integrated Gaussian PSF with
    flux ``F/N`` per sub-step (so the peak falls as the streak grows);
  * global shutter: every pixel integrates the same time window (the
    ``rolling_shutter`` flag is reserved for a future model and is not
    implemented);
  * add photon, dark, read, fixed-pattern and background noise *after* the
    streak is built;
  * extract the star centroids and solve the attitude with the same Wahba /
    Davenport q-method as the catalogue sensor.

Analytic checks that must pass (see ``--validate``):

  L                = |omega| * t_exp / IFOV                      [px]
  sigma_geom       = sqrt((L/sqrt(12))^2 + psf^2) * IFOV         [rad]
  centroid         = mid-exposure position (zero bias for a symmetric streak)

The renderer is deliberately *not* part of the 1000-run mission loop: it is
slow and only used to validate the parametric streak layer.

Run the analytic validation from ``Python/``::

    PYTHONPATH=$PWD/SAD_Project/python:$PWD \\
        env/bin/python -m SAD_Project.diagnostics.st_streak_render --validate
"""
from __future__ import annotations

import argparse
import json
import math
import os
from dataclasses import dataclass, field, asdict
from math import ceil, erf, sqrt

import numpy as np

# ---------------------------------------------------------------------------
# Defaults.  They mirror the catalogue sensor's optical model (20 deg full
# FOV, 1500 stars, n_max 20) and add a detector: 2048 px across the 20 deg
# field, a 0.6 px Gaussian PSF and a 20 ms exposure.
#
# The numerical model used by the streak layer is
#     L        = omega * t_exp / ifov            [px]
#     sigma_c  = sqrt((L/sqrt(12))^2 + psf^2) * ifov   [rad]
# so ``ifov`` sets how many pixels a given angular rate traverses while the
# physical angular width of the streak (``omega*t_exp``) does not depend on it.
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

# Noise defaults are in electrons (the detector is assumed to have unity gain
# in e- after conversion).  They are only used when ``noise=True``.
DEFAULT_NOISE = dict(
    flux_e=2.0e5,          # total star flux [e-]
    dark_e=0.5,            # dark current [e-/px]
    read_e=4.0,            # read noise  [e- rms/px]
    fixed_pattern_e=0.5,   # per-pixel fixed pattern [e- rms]
    background_e=30.0,     # sky/background [e-/px]
    qe=1.0,                # quantum efficiency folded into flux
)

# ---------------------------------------------------------------------------
# Small vector / quaternion helpers (numpy, no sad_py dependency: the module
# must run and be testable without the compiled bindings).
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


def rotvec_to_quat(r):
    r = np.asarray(r, float)
    a = np.linalg.norm(r)
    if a < 1e-12:
        return np.array([0.0, 0.0, 0.0, 1.0])
    s = math.sin(0.5 * a) / a
    return np.array([r[0] * s, r[1] * s, r[2] * s, math.cos(0.5 * a)])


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


def sidereal_attitude(ra_deg=0.0, dec_deg=0.0, roll_deg=0.0):
    """A convenient deterministic attitude: boresight (+z) at (RA, Dec), roll
    about the boresight.  Used to pick a sky field for the validation."""
    ra = math.radians(ra_deg)
    dec = math.radians(dec_deg)
    b = np.array([math.cos(dec) * math.cos(ra),
                  math.cos(dec) * math.sin(ra),
                  math.sin(dec)])
    # sensor x/y from the boresight, with an arbitrary but fixed roll
    ref = np.array([0.0, 0.0, 1.0])
    if abs(np.dot(ref, b)) > 0.99:
        ref = np.array([1.0, 0.0, 0.0])
    x = np.cross(ref, b)
    x /= np.linalg.norm(x)
    y = np.cross(b, x)
    c, s = math.cos(math.radians(roll_deg)), math.sin(math.radians(roll_deg))
    x2 = c * x + s * y
    y2 = -s * x + c * y
    # rows of A_BN are the body axes in inertial coordinates
    R = np.vstack([x2, y2, b])
    # convert that body-from-inertial DCM to a quaternion (scalar last)
    return dcm_to_quat(R)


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


def wahba_quat(s, v):
    """Davenport q-method, identical to ``sad::wahba_quat``.

    Returns the scalar-last quaternion that maps the reference vectors ``v``
    onto the measured vectors ``s`` (body-from-inertial when ``s`` is in the
    body frame).
    """
    s = np.asarray(s, float)
    v = np.asarray(v, float)
    if s.shape != v.shape or s.ndim != 2 or s.shape[1] != 3:
        raise ValueError("wahba_quat expects two (N,3) arrays")
    B = s.T @ v
    S = B + B.T
    sig = np.trace(B)
    Z = np.array([B[1, 2] - B[2, 1],
                  B[2, 0] - B[0, 2],
                  B[0, 1] - B[1, 0]])
    K = np.zeros((4, 4))
    K[:3, :3] = S - sig * np.eye(3)
    K[:3, 3] = Z
    K[3, :3] = Z
    K[3, 3] = sig
    vals, vecs = np.linalg.eigh(K)
    q = vecs[:, -1]
    q = q / np.linalg.norm(q)
    if q[3] < 0:
        q = -q
    return q


# ---------------------------------------------------------------------------
# Catalogue and projection
# ---------------------------------------------------------------------------

_CAT_CACHE = {}


def catalogue(n_cat=N_CAT, seed=CAT_SEED):
    """Fixed random sky (unit vectors), cached per (n_cat, seed)."""
    key = (int(n_cat), int(seed))
    if key not in _CAT_CACHE:
        rng = np.random.default_rng(int(seed))
        v = rng.standard_normal((int(n_cat), 3))
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        _CAT_CACHE[key] = v
    return _CAT_CACHE[key]


def sensor_from_body(cant_deg=0.0, azim_deg=0.0):
    """Replica of ``catalogue_ASB_from_angles`` (rows = sensor axes in body)."""
    c = math.radians(cant_deg)
    a = math.radians(azim_deg)
    b = np.array([math.sin(c) * math.cos(a),
                  math.sin(c) * math.sin(a),
                  math.cos(c)])
    x = np.cross(np.array([0.0, 0.0, 1.0]), b)
    if np.linalg.norm(x) < 1e-9:
        x = np.array([1.0, 0.0, 0.0])
    x /= np.linalg.norm(x)
    y = np.cross(b, x)
    return np.vstack([x, y, b])


def project(cat, q_true, cant_deg=0.0, azim_deg=0.0, fov_half_deg=FOV_HALF_DEG,
            n_max=N_MAX, n_pix=N_PIX):
    """Project the catalogue through the lens.

    Returns ``(idx, v_body, uv)``: the catalogue indices in the FOV (in
    catalogue order, truncated at ``n_max``), the star unit vectors expressed
    in the *sensor* frame at mid-exposure, and their pixel coordinates.
    """
    A_BN = quat_to_dcm(q_true)
    A_SB = sensor_from_body(cant_deg, azim_deg)
    A_SN = A_SB @ A_BN                       # sensor-from-inertial
    b_N = A_SN[2, :]                         # boresight in inertial
    cos_fov = math.cos(math.radians(fov_half_deg))
    dots = cat @ b_N
    idx = np.nonzero(dots > cos_fov)[0][:n_max]
    v_s = (A_SN @ cat[idx].T).T              # sensor-frame star directions
    ifov = 2.0 * math.radians(fov_half_deg) / n_pix
    # gnomonic projection about the boresight (+z_S)
    u = n_pix / 2.0 + np.arctan2(v_s[:, 0], v_s[:, 2]) / ifov
    v = n_pix / 2.0 + np.arctan2(v_s[:, 1], v_s[:, 2]) / ifov
    return idx, v_s, np.column_stack([u, v])


def uv_to_dir(uv, ifov=IFOV, n_pix=N_PIX):
    """Pixel coordinate -> unit direction in the sensor frame."""
    tx = (uv[:, 0] - n_pix / 2.0) * ifov
    ty = (uv[:, 1] - n_pix / 2.0) * ifov
    d = np.column_stack([np.tan(tx), np.tan(ty), np.ones(len(uv))])
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    return d


def streak_length_px(omega, t_exp=T_EXP, ifov=IFOV):
    """L = |omega| * t_exp / IFOV [px].  ``omega`` is a scalar or 2-vector."""
    return float(np.linalg.norm(omega)) * t_exp / ifov


def streak_sigma_rad(L, psf_sigma_px=PSF_SIGMA_PX, ifov=IFOV):
    """sigma_c = sqrt((L/sqrt(12))^2 + psf^2) * IFOV [rad]."""
    return sqrt(L * L / 12.0 + psf_sigma_px * psf_sigma_px) * ifov


# ---------------------------------------------------------------------------
# Catalogue temporal noise (the datasheet rate-band table).
#
# The catalogue sensor does not model detector noise: its measurement noise is
# the empirical 1.7 / 5 / 18 arcsec (3-sigma) table, applied per star as
# sigma_att / sqrt(N_avg).  To make the renderer reproduce the catalogue +
# noise result, it can inject exactly that per-star angular sigma after the
# streak is built (``catalogue_noise=True``).  With
# ``catalogue_streak_noise=True`` it adds the geometric sigma_c in quadrature,
# i.e. the same sigma_eff the parametric streak layer uses.
# ---------------------------------------------------------------------------
BAND_SIG3_LOW = 8.241839770070359e-06    # 1.7 arcsec (3 sigma) [rad]
BAND_SIG3_MID = 2.424164976923453e-05    # 5   arcsec (3 sigma) [rad]
BAND_SIG3_HIGH = 8.726578269733577e-05   # 18  arcsec (3 sigma) [rad]
RATE_LO = 0.008726646259971648           # 0.5 deg/s [rad/s]
RATE_MID = 0.026179938779914945          # 1.5 deg/s [rad/s]


def catalogue_band_sigma(w, sigma_static=0.0):
    """Catalogue 1-sigma frame noise at |w| (the datasheet band table)."""
    if w <= RATE_LO:
        s = BAND_SIG3_LOW / 3.0
    elif w <= RATE_MID:
        s = BAND_SIG3_MID / 3.0
    else:
        s = BAND_SIG3_HIGH / 3.0
    return max(s, sigma_static)


def catalogue_per_star_sigma(w, n_cat=N_CAT, fov_half_deg=FOV_HALF_DEG,
                             sigma_static=0.0, streak_geom_rad=0.0):
    """Per-star 1-sigma the catalogue sensor draws, in rad.

    ``sigma_att = max(band_sigma, sigma_static)``; with the streak layer,
    ``sigma_att = sqrt(sigma_att^2 + sigma_c^2)``.  The per-star value is
    ``sigma_att / sqrt(N_avg)`` (the lab's k_N).
    """
    sig_att = catalogue_band_sigma(w, sigma_static)
    if streak_geom_rad > 0.0:
        sig_att = sqrt(sig_att * sig_att + streak_geom_rad * streak_geom_rad)
    n_avg = float(n_cat) * (1.0 - math.cos(math.radians(fov_half_deg))) / 2.0
    return sig_att / sqrt(max(1.0, n_avg))


# ---------------------------------------------------------------------------
# Pixel renderer
# ---------------------------------------------------------------------------

def _gauss_pix_1d(lo, n, mu, sigma):
    """Integral of N(x; mu, sigma) over each unit pixel.

    Pixel ``lo+i`` has its centre at coordinate ``lo+i`` and covers
    ``[lo+i-0.5, lo+i+0.5]``, so the pixel integral adds the detector box
    variance ``1/12 px^2`` to the second moment.  The analytic model uses the
    *optical* PSF only; ``_measure_geometry`` removes the box term before
    comparing.
    """
    if sigma <= 0:
        out = np.zeros(n)
        k = int(round(mu - lo))
        if 0 <= k < n:
            out[k] = 1.0
        return out
    x = lo - 0.5 + np.arange(n + 1, dtype=float)
    cdf = 0.5 * (1.0 + np.vectorize(erf)((x - mu) / (sqrt(2.0) * sigma)))
    return np.diff(cdf)


def render_star_patch(center_uv, streak_dir, L, flux, psf_sigma_px,
                      n_sub=None, pad_px=None):
    """Render one streak on a local patch.

    ``center_uv`` is the mid-exposure pixel position, ``streak_dir`` a unit
    2-vector (pixel axes), ``L`` the streak length [px].  Returns
    ``(patch, (u0, v0))`` with the patch's lower-left integer pixel corner.
    """
    if n_sub is None:
        # < 0.5 px/step, with a floor of 64 so the midpoint quadrature gives
        # the continuous streak variance L^2/12 to better than 0.03 %
        n_sub = 1 if L <= 1e-9 else max(64, int(ceil(L / 0.5)))
    if pad_px is None:
        pad_px = max(6.0, 5.0 * psf_sigma_px + 2.0)
    half = 0.5 * L + pad_px
    u0 = int(math.floor(center_uv[0] - half))
    v0 = int(math.floor(center_uv[1] - half))
    nu = int(math.ceil(center_uv[0] + half)) - u0 + 1
    nv = int(math.ceil(center_uv[1] + half)) - v0 + 1
    patch = np.zeros((nv, nu))
    # sub-step offsets: midpoint rule over [-L/2, +L/2], zero mean
    if L <= 1e-9:
        offs = np.zeros(1)
    else:
        offs = (np.arange(n_sub) + 0.5 - 0.5 * n_sub) * (L / n_sub)
    amp = flux / len(offs)
    for off in offs:
        mu_u = center_uv[0] + off * streak_dir[0]
        mu_v = center_uv[1] + off * streak_dir[1]
        gx = _gauss_pix_1d(u0, nu, mu_u, psf_sigma_px)
        gy = _gauss_pix_1d(v0, nv, mu_v, psf_sigma_px)
        patch += amp * np.outer(gy, gx)
    return patch, (u0, v0)


_FPN_CACHE = {}


def _fixed_pattern(n_pix, rms, seed):
    if rms <= 0:
        return None
    key = (int(n_pix), int(seed))
    if key not in _FPN_CACHE:
        rng = np.random.default_rng(int(seed))
        _FPN_CACHE[key] = rng.normal(0.0, rms, (int(n_pix), int(n_pix)))
    return _FPN_CACHE[key]


def _noise_patch(patch, u0, v0, rng, noise):
    """Add photon/dark/read/fixed-pattern/background noise to a star patch.

    Fixed-pattern and background are *per pixel*: they are drawn for the
    patch's absolute pixel coordinates so overlapping patches are statistically
    consistent (the patches do not overlap in practice).
    """
    nv, nu = patch.shape
    bg = noise["background_e"]
    dark = noise["dark_e"]
    sig = patch
    # photon (Poisson) -- signal + dark + background are collected together
    lam = np.clip(sig + dark + bg, 0.0, None)
    out = rng.poisson(lam).astype(float)
    # read noise
    out += rng.normal(0.0, noise["read_e"], out.shape)
    # fixed pattern
    fp = _fixed_pattern(N_PIX, noise.get("fixed_pattern_e", 0.0),
                        noise.get("fixed_pattern_seed", 12345))
    if fp is not None:
        out += fp[v0:v0 + nv, u0:u0 + nu]
    return out


def render_frame(q_true, omega_fp, t_exp=T_EXP, ifov=IFOV,
                 psf_sigma_px=PSF_SIGMA_PX, n_pix=N_PIX,
                 fov_half_deg=FOV_HALF_DEG, n_max=N_MAX,
                 cat=None, cant_deg=0.0, azim_deg=0.0,
                 noise=False, noise_params=None, rng=None,
                 rolling_shutter=False, full_image=False,
                 extra_centroid_sigma_px=0.0,
                 catalogue_noise=False, catalogue_streak_noise=False,
                 catalogue_sigma_static=0.0):
    """Render one exposure.

    ``omega_fp`` is the *focal-plane angular rate* [rad/s] as a 2-vector
    ``(wx, wy)`` (or a 3-vector body rate, whose transverse part is used).
    The streak is a linear translation in pixel space, which is the model the
    analytic layer uses; the gnomonic projection is used only to place stars.

    ``catalogue_noise=True`` injects the catalogue sensor's temporal noise:
    an independent 2-D position error on every centroid with the datasheet
    band sigma divided by ``sqrt(N_avg)`` (the per-star sigma the catalogue
    model draws).  ``catalogue_streak_noise=True`` adds the geometric
    ``sigma_c`` in quadrature, matching the streak-on catalogue sensor.  This
    is what makes the renderer reproduce "catalogue + noise" rather than the
    detector-only, photon-limited frame error.

    ``extra_centroid_sigma_px`` injects an explicit additional position error
    (kept for A/B diagnostics); it is independent of the catalogue model.

    Returns a dict with the image (if ``full_image``), the per-star patch,
    centroid, truth and second-moment arrays.
    """
    if rolling_shutter:
        raise NotImplementedError(
            "rolling shutter is reserved for a future model; the current "
            "sensor is global shutter")
    if cat is None:
        cat = catalogue()
    if rng is None:
        rng = np.random.default_rng(12345)
    if noise_params is None:
        noise_params = dict(DEFAULT_NOISE)

    omega = np.asarray(omega_fp, float).ravel()
    if omega.size == 3:
        # body rate: keep only the component transverse to the boresight
        # (the boresight component only rolls the field, no smear)
        omega = omega[:2]
    if omega.size != 2:
        raise ValueError("omega_fp must be a 2-vector (or 3-vector body rate)")
    wmag = float(np.linalg.norm(omega))
    L = wmag * t_exp / ifov
    if wmag > 0:
        sdir = omega / wmag
    else:
        sdir = np.array([1.0, 0.0])

    # catalogue temporal noise on the centroids (see the function docstring)
    sig_geom_cat = (streak_sigma_rad(L, psf_sigma_px, ifov)
                    if catalogue_streak_noise else 0.0)
    cat_sigma_px = 0.0
    if catalogue_noise:
        cat_sigma_px = catalogue_per_star_sigma(
            wmag, n_cat=len(cat), fov_half_deg=fov_half_deg,
            sigma_static=catalogue_sigma_static,
            streak_geom_rad=sig_geom_cat) / ifov

    idx, v_s, uv = project(cat, q_true, cant_deg, azim_deg, fov_half_deg,
                           n_max, n_pix)
    n_st = len(idx)
    if full_image:
        img = np.zeros((n_pix, n_pix))
    else:
        img = None

    flux = float(noise_params.get("flux_e", 1.0)) if noise else 1.0
    cent = np.full((n_st, 2), np.nan)
    truth = uv.copy()
    sig_along = np.full(n_st, np.nan)
    sig_cross = np.full(n_st, np.nan)
    peak = np.full(n_st, np.nan)
    for k in range(n_st):
        patch, (u0, v0) = render_star_patch(uv[k], sdir, L,
                                            flux=flux,
                                            psf_sigma_px=psf_sigma_px)
        if noise:
            patch = _noise_patch(patch, u0, v0, rng, noise_params)
        if full_image:
            nv, nu = patch.shape
            vv0, uu0 = max(v0, 0), max(u0, 0)
            vv1 = min(v0 + nv, n_pix)
            uu1 = min(u0 + nu, n_pix)
            if vv1 > vv0 and uu1 > uu0:
                img[vv0:vv1, uu0:uu1] += patch[vv0 - v0:vv1 - v0,
                                               uu0 - u0:uu1 - u0]
        # ---- centroid on the patch -------------------------------------
        yy, xx = np.mgrid[v0:v0 + patch.shape[0], u0:u0 + patch.shape[1]]
        src = patch
        if noise:
            # remove the known background/dark mean and threshold the read
            # noise floor: the star peak is far above it, and this keeps the
            # centroid from being pulled by the patch's Poisson background.
            src = patch - (noise_params["background_e"] + noise_params["dark_e"])
            thr = 3.0 * noise_params.get("read_e", 0.0)
            src = np.where(src > thr, src, 0.0)
        tot = src.sum()
        if tot > 0:
            cu = float((src * xx).sum() / tot)
            cv = float((src * yy).sum() / tot)
            cent[k] = (cu, cv)
            dx = xx - cu
            dy = yy - cv
            along = dx * sdir[0] + dy * sdir[1]
            cross = -dx * sdir[1] + dy * sdir[0]
            sig_along[k] = sqrt(float((src * along * along).sum() / tot))
            sig_cross[k] = sqrt(float((src * cross * cross).sum() / tot))
            peak[k] = float(patch.max())
            if extra_centroid_sigma_px > 0.0:
                cent[k] += rng.normal(0.0, extra_centroid_sigma_px, 2)
            if cat_sigma_px > 0.0:
                cent[k] += rng.normal(0.0, cat_sigma_px, 2)

    out = dict(
        q_true=np.asarray(q_true, float),
        omega=omega,
        L_px=L,
        n_st=n_st,
        cat=cat,
        cat_idx=idx,
        star_dir_s=v_s,
        truth_uv=truth,
        centroid_uv=cent,
        sigma_along_px=sig_along,
        sigma_cross_px=sig_cross,
        peak=peak,
        patch=None,
        image=img,
    )
    return out


# ---------------------------------------------------------------------------
# Attitude solve
# ---------------------------------------------------------------------------

def solve_attitude(frame, ifov=IFOV, n_pix=N_PIX, mask=None):
    """Wahba/q-method on the rendered centroids.  Returns (q_est, n_used)."""
    cent = frame["centroid_uv"]
    idx = frame["cat_idx"]
    cat = frame.get("cat")
    if cat is None:
        cat = catalogue()
    ok = np.isfinite(cent[:, 0])
    if mask is not None:
        ok &= mask
    if ok.sum() < 3:
        return np.array([0.0, 0.0, 0.0, 1.0]), int(ok.sum())
    s = uv_to_dir(cent[ok], ifov, n_pix)
    v = cat[idx[ok]]
    return wahba_quat(s, v), int(ok.sum())


def star_loss_fraction(L, streak_max_px=STREAK_MAX_PX):
    """Fraction of stars kept by the parametric star-loss model."""
    if streak_max_px <= 0 or L <= streak_max_px:
        return 1.0
    return min(1.0, streak_max_px / L)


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
    # remove the detector's pixel-integration box variance (1/12 px^2) so the
    # measured width is the optical PSF convolved with the streak only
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
    """Run the analytic validation and return a JSON-serialisable report.

    The boresight is body +z (``cant=0``) so a body rate about x or y is
    exactly a focal-plane streak of magnitude ``|omega|``; this is what makes
    ``L = |omega| t_exp / IFOV`` exact.  The flight mounting is not used here.
    """
    ifov = (2.0 * math.radians(fov_half_deg)) / n_pix
    q_true = sidereal_attitude(ra_deg, dec_deg, 0.0)
    cat = catalogue()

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
            check(f"{pref}_L_rel", dL, report["tolerances"]["L_rel"], dL <= report["tolerances"]["L_rel"],
                  f"image {g['dL_from_sigma_px']:.4f} px vs model {L:.4f} px")
            check(f"{pref}_sigma_rel", dsig, report["tolerances"]["sigma_geom_rel"],
                  dsig <= report["tolerances"]["sigma_geom_rel"],
                  f"image {sig_meas:.6e} rad vs model {sig_model:.6e} rad")
            check(f"{pref}_bias_px", g["bias_norm_px"],
                  report["tolerances"]["centroid_bias_px"],
                  g["bias_norm_px"] <= report["tolerances"]["centroid_bias_px"],
                  "centroid vs mid-exposure truth")
            # attitude of the noiseless frame is exact
            q_est, n_used = solve_attitude(fr, ifov, n_pix)
            att = quat_angle_deg(q_est, q_true)
            check(f"{pref}_att_deg", att, report["tolerances"]["attitude_bias_deg"],
                  att <= report["tolerances"]["attitude_bias_deg"],
                  f"{n_used} stars")

    # ---- 2. rate sweep: L, sigma_c, centroid scatter, star loss ------------
    for rate_deg_s in rate_sweep_deg_s:
        w = math.radians(rate_deg_s)
        omega = np.array([w, 0.0])
        L = streak_length_px(omega, t_exp, ifov)
        sig_model = streak_sigma_rad(L, psf_sigma_px, ifov)
        # noiseless geometry
        fr0 = render_frame(q_true, omega, t_exp=t_exp, ifov=ifov,
                           psf_sigma_px=psf_sigma_px, n_pix=n_pix,
                           fov_half_deg=fov_half_deg, cat=cat,
                           cant_deg=cant_deg, azim_deg=azim_deg,
                           noise=False, rng=np.random.default_rng(seed))
        g0 = _measure_geometry(fr0, psf_sigma_px=psf_sigma_px)
        # noisy repeats: per-star centroid scatter and frame attitude error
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

    # geometry checks on the sweep (rates inside the star-loss knee)
    for row in report["sweep"]:
        if abs(row["rate_deg_s"]) > 1e-9 and row["L_px"] > 0:
            dL = abs(row["L_image_px"] - row["L_px"]) / row["L_px"]
            check(f"sweep_L_{row['rate_deg_s']:+.1f}", dL,
                  report["tolerances"]["L_rel"], dL <= report["tolerances"]["L_rel"])
            ds = abs(row["sigma_geom_image_rad"] - row["sigma_geom_rad"]) \
                / row["sigma_geom_rad"]
            check(f"sweep_sigma_{row['rate_deg_s']:+.1f}", ds,
                  report["tolerances"]["sigma_geom_rel"],
                  ds <= report["tolerances"]["sigma_geom_rel"])
            check(f"sweep_bias_{row['rate_deg_s']:+.1f}",
                  row["centroid_bias_norm_px"],
                  report["tolerances"]["centroid_bias_px"],
                  row["centroid_bias_norm_px"] <= report["tolerances"]["centroid_bias_px"])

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

    if args.validate or True:
        rates = argparse.Namespace
        sweep = tuple(args.rates) if args.rates else (
            -3.0, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0)
        print("st_streak_render: analytic validation")
        report = validate(rate_sweep_deg_s=sweep, n_frames=args.frames,
                          seed=args.seed,
                          catalogue_noise=args.catalogue_noise)
        with open(out, "w") as f:
            json.dump(report, f, indent=2)
        print(f"  -> {out}")
        print(f"  {'PASS' if report['passed'] else 'FAIL'}: "
              f"{report['n_checks'] - report['n_failed']}/{report['n_checks']} checks")
        if report["n_failed"]:
            for c in report["checks"]:
                if not c["passed"]:
                    print(f"    FAIL {c['name']}: {c['value']:.6g} > {c['limit']:.6g} ({c['detail']})")

    if args.image:
        # a single illustrative frame near the high band
        q = sidereal_attitude(20.0, 10.0, 0.0)
        fr = render_frame(q, np.array([math.radians(3.0), 0.0]),
                          noise=True, full_image=True, rng=np.random.default_rng(1))
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            img = fr["image"]
            # crop around the stars for readability
            yy, xx = np.nonzero(img > np.percentile(img, 99.99))
            if len(xx):
                c = (int(np.median(xx)), int(np.median(yy)))
                half = 160
                crop = img[max(c[1]-half, 0):c[1]+half, max(c[0]-half, 0):c[0]+half]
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