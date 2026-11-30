"""NumPy fp64 port of the catalogue star tracker (``star_tracker_model = 2``).

Reference: ``cpp/sensors/sad_sensor_catalogue_startracker.{h,cpp}``.
The port follows the C++ frame step line by line:

  catalogue   n_cat uniform unit vectors, fixed sky (``cat_seed``)
  frame       b_N = A_SN(3,:)'  with A_SN = A_SB * A_BN
              S_m = { v in catalogue : b_N . v > cos(fov_half) }, first n_max
              ok  = |w| < w_max and ang_sun > sun_excl and
                    ang_lim > earth_excl and n_st >= n_min
              ang_lim = acos(-b_N . r/|r|) - asin(R_E/|r|)
              acquisition: valid after t_acq seconds of consecutive ok frames
  measurement O_id = A_BN v
              O_M  = normalize(A_eps O_id + sigma_star Z), Z ~ N(0,1)^3
              A_eps = A_SB' (I - [theta x]) A_SB, theta ~ U(+-bias_max)^3
              sigma_star = max(sigma_band(|w|), sigma_static) / sqrt(N_avg)
              N_avg = n_cat (1 - cos(fov_half)) / 2
  attitude    Wahba q-method, Davenport K, scalar last, q4 >= 0
  reported    sigma = max(sigma_band(|w|), sigma_static) * sigma_report_scale

Two things that are *not* obvious from the math but are part of the port:

* **Exact RNG.**  The catalogue, the sensor bias and the per-star noise all
  come from the C++ standard library streams.  On this machine sad_py is
  built with libc++ (``/usr/lib/libc++.1.dylib``):
  ``std::mt19937`` + ``generate_canonical<double, 53>`` +
  ``normal_distribution`` (Marsaglia polar, u returned first, v saved).
  ``Rng`` below reproduces that stream bit for bit: 20 000 raw words and
  the uniform/normal sequences match a standalone dump compiled with the
  same compiler exactly.  For the *catalogue* the polar radius also needs
  the C++ FMA (``v*v`` then ``fma(u,u,...)``) — ``exact_s=True`` — which
  makes the 4 500 raw normal draws bit-identical (verified 0/4500) and the
  1 500 unit vectors equal to <= 2.2e-16 (one ulp of Eigen's ``norm()``).
* **Per-frame normal stream.**  C++ constructs a fresh
  ``std::normal_distribution`` inside each frame, so an odd trailing sample
  is discarded at the frame end.  ``NormalStream`` does the same, and
  ``Rng`` must not be shared between frames for the noise (only ``rng``).

What the port does *not* implement: the ``performance`` replica
(``star_tracker_model = 3``), which is a different model, and the C++
mission-level counters that pybind does not expose (see 02_catalogue.md).

API
---
    trk = CatalogueStarTracker()          # target configuration by default
    m = trk.step(q_true, omega, r_i, sun_dir_i, t)
    m.q_meas, m.valid, m.fresh, m.n_st, m.sigma

``t`` is the frame end time [s].  It is only read by the two optional timer
modes (``failure_rate``, ``acq_rate``), both off in the target configuration;
the acquisition counter is frame based, as in C++.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

DEG = math.pi / 180.0
ARCSEC = DEG / 3600.0
_PI = math.pi
_YEAR = 365.25 * 86400.0


# --------------------------------------------------------------------------
# small helpers (same formulas / operation order as sad_types.h)
# --------------------------------------------------------------------------
def quat_to_dcm(q):
    """Body-from-inertial DCM, q = [x, y, z, w] scalar last."""
    x, y, z, w = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y + z * w), 2 * (x * z - y * w)],
        [2 * (x * y - z * w), 1 - 2 * (x * x + z * z), 2 * (y * z + x * w)],
        [2 * (x * z + y * w), 2 * (y * z - x * w), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)


def quat_mul(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return np.array([
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    ], dtype=np.float64)


def quat_conj(q):
    return np.array([-q[0], -q[1], -q[2], q[3]], dtype=np.float64)


def quat_normalize(q):
    n = math.sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3])
    if n < 1e-15:
        return np.array([0.0, 0.0, 0.0, 1.0])
    return np.asarray(q, dtype=np.float64) / n


def quat_from_rotvec(r):
    a = math.sqrt(r[0] * r[0] + r[1] * r[1] + r[2] * r[2])
    if a < 1e-12:
        return np.array([0.0, 0.0, 0.0, 1.0])
    s = math.sin(0.5 * a) / a
    return np.array([r[0] * s, r[1] * s, r[2] * s, math.cos(0.5 * a)])


def asb_from_angles(cant_deg, azim_deg):
    """Sensor-from-body DCM of a boresight given as (cant from +Z, azim from +X).

    Row 2 is the boresight; x_S = z_body x b, exactly
    ``catalogue_ASB_from_angles``.
    """
    c = cant_deg * _PI / 180.0
    a = azim_deg * _PI / 180.0
    b = np.array([math.sin(c) * math.cos(a),
                  math.sin(c) * math.sin(a),
                  math.cos(c)])
    x = np.array([0.0, 0.0, 1.0])
    x = np.array([x[1] * b[2] - x[2] * b[1],
                  x[2] * b[0] - x[0] * b[2],
                  x[0] * b[1] - x[1] * b[0]])
    nx = math.sqrt(x[0] * x[0] + x[1] * x[1] + x[2] * x[2])
    if nx < 1e-9:
        x = np.array([1.0, 0.0, 0.0])
    else:
        x = x / nx
    y = np.array([b[1] * x[2] - b[2] * x[1],
                  b[2] * x[0] - b[0] * x[2],
                  b[0] * x[1] - b[1] * x[0]])
    return np.vstack([x, y, b])


def wahba_quat(s, v):
    """Davenport q-method on measured s_i / reference v_i (both (n,3)).

    Same K matrix as the C++ (and the lab's ``q_method``): B = sum s_i v_i',
    S = B + B', Z = [B12-B21, B20-B02, B01-B10], scalar last, q4 >= 0.
    Eigen's SelfAdjointEigenSolver and numpy's eigh both return ascending
    eigenvalues; the eigenvector of the largest one is the attitude.
    """
    s = np.asarray(s, dtype=np.float64).reshape(-1, 3)
    v = np.asarray(v, dtype=np.float64).reshape(-1, 3)
    if s.shape[0] == 0 or s.shape != v.shape:
        return np.array([0.0, 0.0, 0.0, 1.0])
    B = s.T @ v
    S = B + B.T
    sig = B[0, 0] + B[1, 1] + B[2, 2]
    Z = np.array([B[1, 2] - B[2, 1], B[2, 0] - B[0, 2], B[0, 1] - B[1, 0]])
    K = np.array([
        [S[0, 0] - sig, S[0, 1], S[0, 2], Z[0]],
        [S[1, 0], S[1, 1] - sig, S[1, 2], Z[1]],
        [S[2, 0], S[2, 1], S[2, 2] - sig, Z[2]],
        [Z[0], Z[1], Z[2], sig],
    ])
    w, V = np.linalg.eigh(K)
    q = V[:, 3]
    n = math.sqrt(float(q @ q))
    if n < 1e-15:
        return np.array([0.0, 0.0, 0.0, 1.0])
    q = q / n
    if q[3] < 0.0:
        q = -q
    return q


# --------------------------------------------------------------------------
# std::mt19937 / libc++ distributions, bit exact
# --------------------------------------------------------------------------
_U32 = 0xFFFFFFFF
_MAG = np.uint32(0x9908B0DF)
_UP = np.uint32(0x80000000)
_LO = np.uint32(0x7FFFFFFF)


class Rng:
    """``std::mt19937`` stream with libc++'s ``generate_canonical``.

    The twist/temper is done 624 words at a time with numpy; the word
    *sequence* is identical to the C++ generator.  ``canonical()`` is
    ``generate_canonical<double, 53>``: two 32-bit words, u1 + u2*2^32,
    divided by 2^64 (same rounding order).
    """

    __slots__ = ("_mt", "_buf", "_i")

    def __init__(self, seed):
        self._mt = np.zeros(624, dtype=np.uint32)
        self._buf = None
        self._i = 624
        self.seed(seed)

    def seed(self, seed):
        mt = self._mt
        s = int(seed) & _U32
        mt[0] = s
        for i in range(1, 624):
            prev = int(mt[i - 1])
            mt[i] = (1812433253 * (prev ^ (prev >> 30)) + i) & _U32
        self._i = 624
        self._buf = None

    def _refill(self):
        mt = self._mt
        y = np.empty(624, dtype=np.uint32)
        y[:623] = (mt[:623] & _UP) | (mt[1:] & _LO)
        out = np.empty(624, dtype=np.uint32)
        # k = 0..226 : mt[(k+397) % 624] is still the old word
        y0 = y[:227]
        out[:227] = mt[397:624] ^ (y0 >> np.uint32(1)) ^ np.where(
            (y0 & np.uint32(1)).astype(bool), _MAG, np.uint32(0))
        # k = 623 uses the new word 0
        y[623] = (mt[623] & _UP) | (out[0] & _LO)
        # k = 227..623 : mt[(k+397) % 624] == out[k-227], already new.
        # Two chunks, because for k >= 397 the source out[k-227] (indices
        # 170..396) is itself part of the k = 227..396 update.
        y1 = y[227:397]
        out[227:397] = out[:170] ^ (y1 >> np.uint32(1)) ^ np.where(
            (y1 & np.uint32(1)).astype(bool), _MAG, np.uint32(0))
        y2 = y[397:]
        out[397:] = out[170:397] ^ (y2 >> np.uint32(1)) ^ np.where(
            (y2 & np.uint32(1)).astype(bool), _MAG, np.uint32(0))
        mt[:] = out
        z = out.copy()
        z ^= z >> np.uint32(11)
        z ^= (z << np.uint32(7)) & np.uint32(0x9D2C5680)
        z ^= (z << np.uint32(15)) & np.uint32(0xEFC60000)
        z ^= z >> np.uint32(18)
        self._buf = z
        self._i = 0

    def u32(self):
        if self._i >= 624:
            self._refill()
        v = int(self._buf[self._i])
        self._i += 1
        return v

    def canonical(self):
        """std::generate_canonical<double, 53>(mt19937)."""
        u1 = self.u32()
        u2 = self.u32()
        return (float(u1) + float(u2) * 4294967296.0) / 18446744073709551616.0

    def uniform(self, a, b):
        """std::uniform_real_distribution(a, b)."""
        return (b - a) * self.canonical() + a

    def normal_stream(self, exact_s=False):
        return NormalStream(self, exact_s=exact_s)


def _fma_uu_vv(u, v):
    """Exactly rounded ``fma(u, u, v*v)`` — what clang emits for ``u*u+v*v``.

    libc++'s normal_distribution compiles the rejection radius with the
    second product first: ``p = v*v; s = fma(u, u, p)``.  Reproducing that
    rounding matters only for the fixed catalogue (bit-exact star table);
    for the per-frame noise the difference is ~1e-15 relative and is
    irrelevant.  ``float(Fraction)`` is correctly rounded, so the exact
    Fraction sum rounds exactly once.
    """
    return float(Fraction(u) * Fraction(u) + Fraction(float(Fraction(v) * Fraction(v))))


class NormalStream:
    """std::normal_distribution(0, 1), Marsaglia polar (libc++).

    ``exact_s`` reproduces the C++ FMA in the rejection radius (needed for
    the bit-exact catalogue); the default plain ``u*u+v*v`` differs from it
    by at most one ulp.
    """

    __slots__ = ("_rng", "_saved", "_exact")

    def __init__(self, rng, exact_s=False):
        self._rng = rng
        self._saved = None
        self._exact = exact_s

    def __call__(self):
        s = self._saved
        if s is not None:
            self._saved = None
            return s
        rng = self._rng
        while True:
            u = 2.0 * rng.canonical() - 1.0
            v = 2.0 * rng.canonical() - 1.0
            r2 = _fma_uu_vv(u, v) if self._exact else u * u + v * v
            if 0.0 < r2 < 1.0:
                f = math.sqrt(-2.0 * math.log(r2) / r2)
                self._saved = v * f
                return u * f


# --------------------------------------------------------------------------
# parameters
# --------------------------------------------------------------------------
@dataclass
class CatalogueParams:
    """``CatalogueStarTrackerParams`` with the C++ defaults.

    The target configuration of the Phase 2 study is ``TARGET`` below.
    ``performance`` / ``perf_*`` are intentionally absent (model 3).
    """
    # catalogue and field of view
    n_cat: int = 1500
    n_max: int = 20
    n_min: int = 3
    fov_half: float = 0.17453292519943295       # 10 deg
    r_earth: float = 6378.137e3                 # m
    cat_seed: int = 2027
    # mounting
    mount_cant_deg: float = 45.0
    mount_azim_deg: float = 0.0
    # temporal noise by rate band (3 sigma)
    rate_lo: float = 0.008726646259971648
    rate_mid: float = 0.026179938779914945
    sig3_low: float = 8.241839770070359e-06
    sig3_mid: float = 2.424164976923453e-05
    sig3_high: float = 8.726578269733577e-05
    w_max: float = 0.05235987755982989
    # validity geometry
    sun_excl_deg: float = 30.0
    earth_excl_deg: float = 30.0
    t_acq: float = 10.0
    sensor_ts: float = 0.2
    # bias
    bias_max: float = 4.84813681109536e-05       # 10 arcsec
    # extras
    dropout_prob: float = 0.05
    acq_rate: float = 0.0
    acq_rate_sigma: float = 0.0
    failure_rate: float = 0.0
    reacq_time: float = 0.0
    reacq_time_sigma: float = 0.0
    sigma_static: float = 0.0
    sigma_report_scale: float = 1.0
    noise_scale: float = 1.0
    seed: int = 12345

    def copy(self, **kw):
        d = dict(self.__dict__)
        d.update(kw)
        return CatalogueParams(**d)


#: The Phase 2 target sensor (``target_config.target_bp``: model 2, mount
#: 53.5 deg cant / 145 deg azim, catalogue defaults, 0.05 dropout).
TARGET = CatalogueParams(
    mount_cant_deg=53.5,
    mount_azim_deg=145.0,
    sigma_static=0.0,    # task target; target_bp() sets -1.0, which is
                         # behaviourally identical because the band table
                         # is always positive
)


# --------------------------------------------------------------------------
# the sensor
# --------------------------------------------------------------------------
@dataclass
class Measurement:
    q_meas: np.ndarray
    valid: bool
    fresh: bool
    n_st: int
    sigma: float
    err_vs_input_deg: float = float("nan")   # C++ output, not bound in pybind
    sig_star_rad: float = 0.0                # C++ output, not bound in pybind

    def as_dict(self):
        return {"q_meas": [float(x) for x in self.q_meas], "valid": bool(self.valid),
                "fresh": bool(self.fresh), "n_st": int(self.n_st),
                "sigma": float(self.sigma)}


def _lround(x):
    """``std::llround`` for positive x (round half away from zero)."""
    return int(math.floor(x + 0.5))


def band_sigma(p: CatalogueParams, w: float) -> float:
    """1-sigma attitude noise, flat lookup over |w| (lab's 1-D table)."""
    if w <= p.rate_lo:
        return p.sig3_low / 3.0
    if w <= p.rate_mid:
        return p.sig3_mid / 3.0
    return p.sig3_high / 3.0


class CatalogueStarTracker:
    """Frame-by-frame port of ``catalogue_startracker_*`` (model 2)."""

    def __init__(self, params: CatalogueParams | None = None, **overrides):
        p = (params or TARGET).copy(**overrides) if overrides else (params or TARGET)
        self.p = p
        self.rng = Rng(p.seed)
        self.cat_rng = Rng(p.cat_seed)
        self.A_SB = asb_from_angles(p.mount_cant_deg, p.mount_azim_deg)
        self.cat = self._build_catalogue()
        self._draw_bias()
        self._reset()

    # ---- construction ----------------------------------------------------
    def _build_catalogue(self):
        """``build_catalogue``: mt19937(cat_seed), 3 normals per star.

        Bit-exact vs the C++ table: the exact-FMA radius and the explicit
        ``x/n`` order reproduce libc++'s normal and the C++ normalisation.
        """
        nd = self.cat_rng.normal_stream(exact_s=True)
        n = max(1, int(self.p.n_cat))
        cat = np.empty((n, 3))
        for i in range(n):
            x = nd()
            y = nd()
            z = nd()
            nv = math.sqrt(x * x + y * y + z * z)   # same order as C++
            if nv > 1e-12:
                cat[i] = (x / nv, y / nv, z / nv)
            else:
                cat[i] = (0.0, 0.0, 1.0)
        return cat

    def _draw_bias(self):
        """``draw_bias``: theta ~ U(+-bias_max)^3 on ``rng``."""
        p = self.p
        # C++ constructs Vec3(ud, ud, ud); this build evaluates the arguments
        # left to right, so the first draw lands in theta[0].  Verified
        # against sad_py on the noise-free validation tier (the other five
        # permutations are 1e-5 rad off).
        th = np.array([
            self.rng.uniform(-1.0, 1.0) * p.bias_max,
            self.rng.uniform(-1.0, 1.0) * p.bias_max,
            self.rng.uniform(-1.0, 1.0) * p.bias_max,
        ])
        self.bias_rotvec = th
        S = np.array([[0.0, -th[2], th[1]],
                      [th[2], 0.0, -th[0]],
                      [-th[1], th[0], 0.0]])
        self.A_eps = self.A_SB.T @ (np.eye(3) - S) @ self.A_SB
        self.bias_body = -self.A_SB.T @ th

    def _reset(self):
        self.q_meas = np.array([0.0, 0.0, 0.0, 1.0])
        self.valid = False
        self.n_st = 0
        self.sigma = 0.0
        self.t = 0.0
        self.sub = 0
        self.k_ok = 0
        self.t_next_acq = 0.0
        self.failed = False
        self.t_recover = 0.0
        self.n_frames = 0
        self.n_geom_ok = 0
        self.n_bad_rate = 0
        self.n_bad_stars = 0
        self.n_bad_sun = 0
        self.n_bad_earth = 0
        self.n_unacquired = 0
        self.n_dropout = 0
        self.n_failed = 0
        self.n_valid = 0
        self._last_err_deg = float("nan")
        self._last_sig_star = 0.0

    # ---- one frame -------------------------------------------------------
    def _frame_step(self, u, ts_frame, t_end=None):
        p = self.p
        q_true, omega, r_i, sun_dir_i = u
        # C++ advances s.t only inside frame_step (held calls do not move it)
        self.t = (self.t + ts_frame) if t_end is None else float(t_end)

        A_BN = quat_to_dcm(quat_normalize(q_true))
        A_SN = self.A_SB @ A_BN
        b_N = A_SN[2, :]

        # 1. stars inside the FOV, catalogue order, first n_max
        cos_fov = math.cos(p.fov_half)
        dots = self.cat @ b_N
        idx = np.flatnonzero(dots > cos_fov)[: max(0, p.n_max)]
        sel = self.cat[idx]
        n_st = int(sel.shape[0])

        # 2. validity geometry
        w = math.sqrt(omega[0] ** 2 + omega[1] ** 2 + omega[2] ** 2)
        ang_sun = _PI
        if p.sun_excl_deg > 0.0:
            ns = math.sqrt(sun_dir_i[0] ** 2 + sun_dir_i[1] ** 2 + sun_dir_i[2] ** 2)
            if ns > 1e-9:
                s_hat = np.asarray(sun_dir_i) / ns
                ang_sun = math.acos(min(1.0, max(-1.0, float(b_N @ s_hat))))
        ang_lim = _PI
        rn = math.sqrt(r_i[0] ** 2 + r_i[1] ** 2 + r_i[2] ** 2)
        if p.earth_excl_deg > 0.0 and rn > 1e-9:
            ang_lim = math.acos(min(1.0, max(-1.0, -float(b_N @ r_i) / rn))) - \
                math.asin(min(1.0, max(-1.0, p.r_earth / rn)))
        sun_lim = p.sun_excl_deg * _PI / 180.0
        earth_lim = p.earth_excl_deg * _PI / 180.0

        ok_geom = (w < p.w_max) and (n_st >= p.n_min) and \
                  (p.sun_excl_deg <= 0.0 or ang_sun > sun_lim) and \
                  (p.earth_excl_deg <= 0.0 or ang_lim > earth_lim)

        self.n_frames += 1
        if ok_geom:
            self.n_geom_ok += 1
        else:
            if w >= p.w_max:
                self.n_bad_rate += 1
            if n_st < p.n_min:
                self.n_bad_stars += 1
            if p.sun_excl_deg > 0.0 and ang_sun <= sun_lim:
                self.n_bad_sun += 1
            if p.earth_excl_deg > 0.0 and ang_lim <= earth_lim:
                self.n_bad_earth += 1
        self.k_ok = (self.k_ok + 1) if ok_geom else 0
        k_acq = _lround(p.t_acq / ts_frame) if ts_frame > 0.0 else 1
        acquired = self.k_ok >= max(1, k_acq)

        # 3. failure / periodic acquisition / dropout (same order as C++)
        valid = acquired
        if self.failed:
            if self.t >= self.t_recover:
                self.failed = False
                self.k_ok = 0
                self.t_next_acq = self.t + p.reacq_time
            else:
                valid = False
                self.n_failed += 1
        if not self.failed and p.failure_rate > 0.0:
            p_fail = 1.0 - math.exp(-p.failure_rate * ts_frame)
            if self.rng.uniform(0.0, 1.0) < p_fail:
                self.failed = True
                rec = p.reacq_time
                if p.reacq_time_sigma > 0.0:
                    rec += p.reacq_time_sigma / 3.0 * self.rng.normal_stream()()
                self.t_recover = self.t + max(rec, 0.0)
                valid = False
        if not self.failed and p.acq_rate > 0.0:
            if self.t < self.t_next_acq:
                valid = False
            else:
                interval = 1.0 / p.acq_rate
                if p.acq_rate_sigma > 0.0:
                    interval += p.acq_rate_sigma / 3.0 * self.rng.normal_stream()()
                self.t_next_acq = self.t + max(interval, 0.0)
        if p.dropout_prob > 0.0:
            if self.rng.uniform(0.0, 1.0) < p.dropout_prob:
                valid = False
                self.n_dropout += 1
        if valid:
            self.n_valid += 1
        elif ok_geom and not acquired:
            self.n_unacquired += 1

        # 4. measurement
        sig_att = max(band_sigma(p, w), p.sigma_static)
        n_avg = float(p.n_cat) * (1.0 - math.cos(p.fov_half)) / 2.0
        k_n = math.sqrt(max(1.0, n_avg))
        sig_star = sig_att / k_n * p.noise_scale
        err_deg = float("nan")

        if valid and n_st >= max(1, p.n_min):
            nd = self.rng.normal_stream()
            o_id = sel @ A_BN.T                      # each row A_BN v
            # C++: Vec3(nd, nd, nd), arguments evaluated left to right
            z = np.array([nd() for _ in range(3 * n_st)]).reshape(n_st, 3)
            o_m = (o_id @ self.A_eps.T) + sig_star * z
            o_m /= np.sqrt((o_m * o_m).sum(axis=1))[:, None]
            self.q_meas = wahba_quat(o_m, sel)
            dq = quat_mul(quat_normalize(q_true), quat_conj(self.q_meas))
            vn = math.sqrt(dq[0] ** 2 + dq[1] ** 2 + dq[2] ** 2)
            err_deg = 2.0 * math.atan2(vn, abs(dq[3])) * 180.0 / _PI
        else:
            self.q_meas = quat_normalize(q_true)

        self.valid = valid
        self.n_st = n_st
        self.sigma = sig_att * p.sigma_report_scale
        self._last_err_deg = err_deg
        self._last_sig_star = sig_star

    # ---- public step (C++ ``catalogue_startracker_step``) ----------------
    def step(self, q_true, omega, r_i, sun_dir_i, t=None, dt=None):
        p = self.p
        u = (np.asarray(q_true, dtype=np.float64).reshape(4),
             np.asarray(omega, dtype=np.float64).reshape(3),
             np.asarray(r_i, dtype=np.float64).reshape(3),
             np.asarray(sun_dir_i, dtype=np.float64).reshape(3))
        if dt is None:
            dt = p.sensor_ts
        ts = p.sensor_ts if p.sensor_ts > 0.0 else dt

        fresh = True
        if dt >= 1.5 * ts:
            n = _lround(dt / ts)
            n = 1 if n < 1 else (50 if n > 50 else n)
            dt_frame = dt / float(n)
            for i in range(n):
                te = None if t is None else (float(t) - dt + dt_frame * (i + 1))
                self._frame_step(u, dt_frame, te)
        else:
            nf = _lround(ts / dt) if dt < 0.5 * ts else 1
            nf = max(1, nf)
            fire = (self.sub == 0)
            self.sub = (self.sub + 1) % nf
            if fire:
                te = None if t is None else float(t) - dt + dt * float(nf)
                self._frame_step(u, dt * float(nf), te)
            else:
                fresh = False
        return Measurement(q_meas=self.q_meas.copy(), valid=self.valid, fresh=fresh,
                           n_st=self.n_st, sigma=self.sigma,
                           err_vs_input_deg=getattr(self, "_last_err_deg", float("nan")),
                           sig_star_rad=getattr(self, "_last_sig_star", 0.0))


# --------------------------------------------------------------------------
# helpers for the validation / the mission replay
# --------------------------------------------------------------------------
def sun_dir_i(t, phase0=0.5 * _PI, year=_YEAR):
    """Sun direction used by ``sun_step``: circle in the inertial XY plane."""
    ang = 2.0 * _PI * t / year + phase0
    return np.array([math.cos(ang), math.sin(ang), 0.0])


def star_dirs_in_fov(trk: CatalogueStarTracker, q, n_max=None):
    """Star selection only (for diagnostics): catalogue vectors in the FOV."""
    A_BN = quat_to_dcm(quat_normalize(q))
    b_N = (trk.A_SB @ A_BN)[2, :]
    idx = np.flatnonzero(trk.cat @ b_N > math.cos(trk.p.fov_half))
    if n_max is not None:
        idx = idx[:n_max]
    return trk.cat[idx]


if __name__ == "__main__":
    # tiny self-check: catalogue hash + one frame
    trk = CatalogueStarTracker()
    print("catalogue", trk.cat.shape, "norm err",
          float(np.abs(np.sqrt((trk.cat ** 2).sum(1)) - 1).max()))
    print("A_SB\n", trk.A_SB)
    print("bias_body", trk.bias_body, "|bias| deg",
          float(np.linalg.norm(trk.bias_body) / DEG))
    q = np.array([0.0, 0.0, 0.0, 1.0])
    m = trk.step(q, np.zeros(3), np.array([7.0e6, 0.0, 0.0]),
                 np.array([0.0, 1.0, 0.0]), 0.2)
    print("frame", m.as_dict())