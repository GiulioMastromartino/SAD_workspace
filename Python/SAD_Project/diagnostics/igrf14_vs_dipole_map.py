"""2-D map: tilted-dipole disturbance field vs the IGRF-14 reference.

Our disturbance module uses the tilted-dipole field

    B(r) = B0 (R_E/r)^3 [ 3 (m_hat . r_hat) r_hat - m_hat ]

with the geomagnetic axis at 80.6 N, -72.8 E.  The magnetic disturbance torque
is tau = m_res x B with the residual dipole |m_res| = 0.028 A m^2.

This script evaluates both fields on a geocentric latitude/longitude grid and
writes a 2-D map of

  * |B| from the tilted dipole and from IGRF-14,
  * the |B| difference and relative error,
  * the field-direction (angular) error,
  * the maximum torque magnitude |m_res| |B| (the attitude-independent bound;
    the actual torque is <= this).

IGRF-14 is the validated IAGA/BGS Fortran synthesis routine
(``cpp/environment/IGRF14.f``), exposed through ``sad_py.igrf14_field_ecef``.

Run from ``Python/``::

    PYTHONPATH=$PWD/SAD_Project/python:$PWD \\
        env/bin/python -m SAD_Project.diagnostics.igrf14_vs_dipole_map
"""
from __future__ import annotations

import argparse
import json
import math
import os

import numpy as np

import sad_py
from SAD_Project.core import config as C

# Must match cpp/dynamics/sad_disturbance_config.h.
B0_T = 2.94e-5
POLE_LAT_DEG = 80.6
POLE_LON_DEG = -72.8
R_EARTH_M = 6378.137e3
DIPOLE_M_AM2 = 0.028          # residual dipole magnitude
YEAR = 2026.0                 # IGRF-14 validity 1900-2030


def dipole_field_ecef(r_ecef, b0=B0_T, pole_lat_deg=POLE_LAT_DEG,
                      pole_lon_deg=POLE_LON_DEG):
    """Our tilted-dipole field in Earth-fixed axes [T] (GMST = 0)."""
    r = np.linalg.norm(r_ecef, axis=-1, keepdims=True)
    rh = r_ecef / r
    lat = math.radians(pole_lat_deg)
    lon = math.radians(pole_lon_deg)
    north = np.array([math.cos(lat) * math.cos(lon),
                      math.cos(lat) * math.sin(lon),
                      math.sin(lat)])
    m = -north                              # geomagnetic moment points south
    scale = b0 * (R_EARTH_M / r) ** 3
    return scale * (3.0 * np.sum(m * rh, axis=-1, keepdims=True) * rh - m)


def _grid(step_deg):
    lats = np.arange(-90.0 + 0.5 * step_deg, 90.0, step_deg)
    lons = np.arange(-180.0 + 0.5 * step_deg, 180.0, step_deg)
    lon, lat = np.meshgrid(lons, lats)
    return lat, lon


def _ecef(lat_deg, lon_deg, r_m):
    lat = np.radians(lat_deg)
    lon = np.radians(lon_deg)
    return np.stack([r_m * np.cos(lat) * np.cos(lon),
                     r_m * np.cos(lat) * np.sin(lon),
                     r_m * np.sin(lat)], axis=-1)


def _igrf_field(points, year):
    """IGRF-14 field at an (...,3) array of ECEF points [m] -> [T]."""
    flat = points.reshape(-1, 3)
    out = np.empty_like(flat)
    for i, p in enumerate(flat):
        out[i] = sad_py.igrf14_field_ecef(year, p)
    return out.reshape(points.shape)


def ground_track(n_orbits=2.0, step_s=30.0, gmst0=0.0):
    """Sub-satellite lat/lon for the mission orbit from core/config.py.

    Two-body, Kepler-solved eccentric orbit (e ~ 4e-4), then ECI -> ECEF by
    GMST = gmst0 + omega_E t.  The phase is arbitrary (gmst0=0 starts at the
    ascending node); only the shape of the track matters for the map.
    """
    a = float(C.R_ORBIT)
    e = float(C.ORBIT_ECCENTRICITY)
    inc = math.radians(float(C.ORBIT_INCLINATION_DEG))
    raan = math.radians(float(C.ORBIT_RAAN_DEG))
    mu = float(C.MU_EARTH)
    omega_e = 7.2921150e-5

    n = math.sqrt(mu / a ** 3)
    period = 2.0 * math.pi / n
    t = np.arange(0.0, n_orbits * period, step_s)
    M = n * t
    E = M.copy()
    for _ in range(8):
        E -= (E - e * np.sin(E) - M) / (1.0 - e * np.cos(E))
    nu = np.arctan2(math.sqrt(1.0 - e * e) * np.sin(E), np.cos(E) - e)
    r = a * (1.0 - e * np.cos(E))
    u = nu                                    # argument of perigee = 0

    cu, su = np.cos(u), np.sin(u)
    co, so = math.cos(raan), math.sin(raan)
    ci, si = math.cos(inc), math.sin(inc)
    x = r * (co * cu - so * su * ci)
    y = r * (so * cu + co * su * ci)
    z = r * (su * si)

    g = gmst0 + omega_e * t
    cg, sg = np.cos(g), np.sin(g)
    xe = cg * x + sg * y
    ye = -sg * x + cg * y
    ze = z

    rn = np.sqrt(xe * xe + ye * ye + ze * ze)
    lat = np.degrees(np.arcsin(np.clip(ze / rn, -1.0, 1.0)))
    lon = np.degrees(np.arctan2(ye, xe))
    # split at the +/-180 wrap so the line does not run across the map
    lon = lon.copy()
    jump = np.abs(np.diff(lon)) > 180.0
    lon[1:][jump] = np.nan
    return dict(lat=lat, lon=lon, t=t, period_s=period, a_m=a, e=e,
                inc_deg=math.degrees(inc), raan_deg=math.degrees(raan),
                n_orbits=n_orbits, gmst0=math.degrees(gmst0))


def evaluate(alt_km, step_deg=2.0, year=YEAR):
    lat, lon = _grid(step_deg)
    r_m = R_EARTH_M + alt_km * 1000.0
    pts = _ecef(lat, lon, r_m)

    b_dip = dipole_field_ecef(pts)
    b_igrf = _igrf_field(pts, year)

    n_dip = np.linalg.norm(b_dip, axis=-1)
    n_igrf = np.linalg.norm(b_igrf, axis=-1)
    diff_nT = (n_dip - n_igrf) * 1e9
    rel_pct = 100.0 * (n_dip - n_igrf) / n_igrf

    cosang = np.sum(b_dip * b_igrf, axis=-1) / (n_dip * n_igrf)
    ang_deg = np.degrees(np.arccos(np.clip(cosang, -1.0, 1.0)))

    tau_dip = DIPOLE_M_AM2 * n_dip
    tau_igrf = DIPOLE_M_AM2 * n_igrf
    dtau_nNm = (tau_dip - tau_igrf) * 1e9

    stats = dict(
        alt_km=float(alt_km), year=float(year), step_deg=float(step_deg),
        grid=dict(n_lat=int(lat.shape[0]), n_lon=int(lat.shape[1])),
        dipole_magnitude_am2=DIPOLE_M_AM2,
        field_uT=dict(
            dipole_mean=float(n_dip.mean() * 1e6),
            igrf_mean=float(n_igrf.mean() * 1e6),
            dipole_min=float(n_dip.min() * 1e6),
            dipole_max=float(n_dip.max() * 1e6),
            igrf_min=float(n_igrf.min() * 1e6),
            igrf_max=float(n_igrf.max() * 1e6),
        ),
        rel_error_pct=dict(
            mean=float(rel_pct.mean()),
            rms=float(np.sqrt(np.mean(rel_pct ** 2))),
            max_abs=float(np.max(np.abs(rel_pct))),
            p95_abs=float(np.percentile(np.abs(rel_pct), 95)),
        ),
        field_angle_deg=dict(
            mean=float(ang_deg.mean()),
            max=float(ang_deg.max()),
            p95=float(np.percentile(ang_deg, 95)),
        ),
        abs_diff_nT=dict(mean=float(np.abs(diff_nT).mean()),
                         max=float(np.max(np.abs(diff_nT)))),
        max_torque=dict(
            dipole_mean_nNm=float(tau_dip.mean() * 1e9),
            igrf_mean_nNm=float(tau_igrf.mean() * 1e9),
            diff_mean_nNm=float(np.abs(dtau_nNm).mean()),
            diff_max_nNm=float(np.max(np.abs(dtau_nNm))),
        ),
    )
    arrays = dict(lat=lat, lon=lon, n_dip=n_dip, n_igrf=n_igrf,
                  diff_nT=diff_nT, rel_pct=rel_pct, ang_deg=ang_deg,
                  tau_igrf=tau_igrf, dtau_nNm=dtau_nNm)
    return arrays, stats


def _plot(arrays, stats, out_png, gt=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patheffects as pe

    lat = arrays["lat"]
    lon = arrays["lon"]
    extent = [-180, 180, -90, 90]
    uT = 1e6
    nNm = 1e9

    fig, ax = plt.subplots(2, 3, figsize=(16, 8.6), constrained_layout=True)

    panels = [
        (0, 0, arrays["n_dip"] * uT, "tilted dipole  |B| [µT]", "viridis",
         None, None),
        (0, 1, arrays["n_igrf"] * uT, "IGRF-14  |B| [µT]", "viridis",
         None, None),
        (0, 2, arrays["diff_nT"], "dipole − IGRF-14  [nT]", "RdBu_r",
         None, None),
        (1, 0, arrays["rel_pct"], "relative |B| error  [%]", "RdBu_r",
         None, None),
        (1, 1, arrays["ang_deg"], "field direction error  [deg]", "magma",
         None, None),
        (1, 2, arrays["tau_igrf"] * nNm,
         f"max |τ| = |m||B|,  |m|={DIPOLE_M_AM2} A·m²  [nN·m]", "viridis",
         None, None),
    ]
    vmax_diff = float(np.percentile(np.abs(arrays["diff_nT"]), 99))
    vmax_rel = float(np.percentile(np.abs(arrays["rel_pct"]), 99))
    for i, j, data, title, cmap, lo, hi in panels:
        a = ax[i, j]
        if title.startswith("dipole −"):
            im = a.imshow(data, origin="lower", extent=extent, aspect="auto",
                          cmap=cmap, vmin=-vmax_diff, vmax=vmax_diff)
        elif title.startswith("relative"):
            im = a.imshow(data, origin="lower", extent=extent, aspect="auto",
                          cmap=cmap, vmin=-vmax_rel, vmax=vmax_rel)
        else:
            im = a.imshow(data, origin="lower", extent=extent, aspect="auto",
                          cmap=cmap)
        a.set_title(title, fontsize=10)
        a.set_xlabel("longitude [deg]")
        a.set_ylabel("latitude [deg]")
        a.set_xticks([-180, -120, -60, 0, 60, 120, 180])
        a.set_yticks([-90, -60, -30, 0, 30, 60, 90])
        # mark the model's geomagnetic pole
        a.plot([POLE_LON_DEG], [POLE_LAT_DEG], marker="o", ms=4,
               mfc="none", mec="white", mew=1.0)
        if gt is not None:
            a.plot(gt["lon"], gt["lat"], color="white", lw=1.1,
                   solid_capstyle="round", zorder=5,
                   path_effects=[pe.Stroke(linewidth=2.6,
                                           foreground="black"),
                                 pe.Normal()])
            if i == 0 and j == 0:
                a.plot(gt["lon"][0], gt["lat"][0], marker="o", ms=6,
                       mfc="lime", mec="black", mew=0.8, zorder=6,
                       label="start")
                a.legend(loc="lower left", fontsize=7, framealpha=0.6)
        fig.colorbar(im, ax=a, shrink=0.82)

    orbit_txt = ""
    if gt is not None:
        orbit_txt = (f";  ground track: {gt['n_orbits']:.0f} orbit(s), "
                     f"i={gt['inc_deg']:.1f}°, a={gt['a_m']/1e3:.0f} km, "
                     f"T={gt['period_s']/60:.1f} min")
    fig.suptitle(
        f"tilted dipole vs IGRF-14 @ {stats['alt_km']:.0f} km, "
        f"{stats['year']:.1f}:  mean |ΔB| = "
        f"{stats['abs_diff_nT']['mean']:.0f} nT, "
        f"mean angle = {stats['field_angle_deg']['mean']:.1f}°, "
        f"max |Δτ| = {stats['max_torque']['diff_max_nNm']:.2f} nN·m"
        f"{orbit_txt}",
        fontsize=10.5)
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--alt", type=float, nargs="*", default=[520.0, 0.0],
                    help="geocentric altitude(s) [km] (default 520 and 0)")
    ap.add_argument("--step", type=float, default=2.0,
                    help="grid step [deg]")
    ap.add_argument("--year", type=float, default=YEAR)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--orbits", type=float, default=2.0,
                    help="number of ground-track revolutions to overlay")
    ap.add_argument("--step-s", type=float, default=30.0,
                    help="ground-track time step [s]")
    ap.add_argument("--gmst0-deg", type=float, default=0.0,
                    help="GMST at t=0, degrees (phase of the track)")
    args = ap.parse_args(argv)

    if not hasattr(sad_py, "igrf14_field_ecef"):
        raise SystemExit(
            "sad_py was built without the IGRF-14 Fortran module; install "
            "gfortran and rebuild, or use the IGRF-13 C++ fallback.")

    here = os.path.dirname(os.path.abspath(__file__))
    out_dir = args.out_dir or os.path.join(os.path.dirname(here),
                                           "results_diagnostics")
    os.makedirs(out_dir, exist_ok=True)

    report = dict(model=dict(
        b0_T=B0_T, pole_lat_deg=POLE_LAT_DEG, pole_lon_deg=POLE_LON_DEG,
        earth_radius_m=R_EARTH_M, dipole_m_am2=DIPOLE_M_AM2,
        igrf="IGRF-14 (IAGA/BGS Fortran, cpp/environment/IGRF14.f)"),
        maps=[])
    gt = ground_track(n_orbits=args.orbits, step_s=args.step_s,
                      gmst0=math.radians(args.gmst0_deg))
    report["orbit"] = {k: v for k, v in gt.items()
                       if k not in ("lat", "lon", "t")}
    for alt in args.alt:
        arrays, stats = evaluate(alt, args.step, args.year)
        tag = f"{alt:.0f}km"
        png = os.path.join(out_dir, f"igrf14_vs_dipole_{tag}.png")
        _plot(arrays, stats, png, gt=gt)
        stats["png"] = png
        report["maps"].append(stats)
        print(f"alt {alt:6.0f} km: mean |ΔB| {stats['abs_diff_nT']['mean']:7.0f} nT, "
              f"mean rel {stats['rel_error_pct']['mean']:+6.1f} %, "
              f"mean angle {stats['field_angle_deg']['mean']:5.2f}°, "
              f"max |Δτ| {stats['max_torque']['diff_max_nNm']:6.2f} nN·m "
              f"-> {png}")

    out_json = os.path.join(out_dir, "igrf14_vs_dipole_map.json")
    with open(out_json, "w") as f:
        json.dump(report, f, indent=2)
    print(f"  -> {out_json}")


if __name__ == "__main__":
    main()