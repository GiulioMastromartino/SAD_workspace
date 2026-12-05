"""A-vs-B validation of the parametric exposure-streak layer.

Part A (``star_tracker_model = 4``) replaces the exposure smear with the
analytic terms

    L         = |omega| * t_exp / IFOV
    sigma_c   = sqrt((L/sqrt(12))^2 + psf^2) * IFOV
    sigma_eff = sqrt(band_sigma^2 + sigma_c^2)

Part B (``st_streak_render``) builds the streak at pixel level.  This script
runs both on the *same* catalogue (``sad_py.catalogue_generate``), the same
attitudes and the same rates, and reports where A matches B and where it is
conservative.

The boresight is body +z (``cant = 0``) so a body rate about x or y is exactly
a focal-plane streak of magnitude |omega|; that is what makes the L check
exact.  A's drawn sensor bias is disabled (``bias_max = 0``) so the frame
error compared here is the streak/noise term only.

Run from ``Python/``::

    PYTHONPATH=$PWD/SAD_Project/python:$PWD \\
        env/bin/python -m SAD_Project.diagnostics.validate_st_streak_model
"""
from __future__ import annotations

import argparse
import json
import math
import os

import numpy as np

import sad_py
from SAD_Project.diagnostics import st_streak_render as B

# same optical model as B's defaults / the A defaults
N_CAT = 1500
CAT_SEED = 2027
N_PIX = 2048
IFOV = (2.0 * math.radians(10.0)) / N_PIX
PSF = 0.6
T_EXP = 0.02
STREAK_MAX_PX = 2.0
FOV_HALF = 10.0
N_MIN = 3

RATES = (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 6.0, 8.0)


def _catalogue():
    return np.asarray(sad_py.catalogue_generate(N_CAT, CAT_SEED), float)


def _a_params():
    p = sad_py.CatalogueStarTrackerParams()
    p.performance = False
    p.streak = True
    p.streak_t_exp = T_EXP
    p.streak_ifov = IFOV
    p.streak_psf_sigma_px = PSF
    p.streak_max_px = STREAK_MAX_PX
    p.mount_cant_deg = 0.0
    p.mount_azim_deg = 0.0
    p.sun_excl_deg = 0.0
    p.earth_excl_deg = 0.0
    p.dropout_prob = 0.0
    p.t_acq = 0.0
    p.sensor_ts = 0.0
    p.w_max = 1e9          # isolate the star-loss path from the hard gate
    p.bias_max = 0.0       # pure streak/noise, no per-run bias
    p.seed = CAT_SEED
    return p


def _a_run(params, q, omega, n_frames):
    """Step the catalogue sensor and return per-frame diagnostics.

    One state, many frames: every frame draws a fresh noise vector.  The
    state's acquisition counter is already satisfied (t_acq = 0).
    """
    st = sad_py.CatalogueStarTrackerState()
    sad_py.catalogue_startracker_init(st, params)
    inp = sad_py.CatalogueStarTrackerInput()
    inp.q_true = [float(x) for x in q]
    inp.omega_body = [float(x) for x in omega]
    rows = []
    for _ in range(n_frames):
        out = sad_py.CatalogueStarTrackerOutput()
        out.err_vs_input_deg = float("nan")
        sad_py.catalogue_startracker_step(inp, st, out, 0.2)
        rows.append(dict(
            valid=bool(out.valid),
            n_st=int(out.n_st),
            sigma=float(out.sigma),
            streak_px=float(out.streak_px),
            sig_geom=float(out.sig_geom),
            sig_star_rad=float(out.sig_star_rad),
            err_deg=float(out.err_vs_input_deg),
        ))
    return rows


def _mean(xs):
    xs = [x for x in xs if np.isfinite(x)]
    return float(np.mean(xs)) if xs else float("nan")


def _rms(xs):
    xs = [x for x in xs if np.isfinite(x)]
    return float(np.sqrt(np.mean(np.square(xs)))) if xs else float("nan")


def validate(n_frames=200, seed=CAT_SEED, verbose=True):
    cat = _catalogue()
    q = B.sidereal_attitude(20.0, 10.0, 0.0)
    params = _a_params()
    report = dict(
        config=dict(n_cat=N_CAT, cat_seed=CAT_SEED, n_pix=N_PIX,
                    ifov_rad=IFOV, psf_sigma_px=PSF, t_exp=T_EXP,
                    streak_max_px=STREAK_MAX_PX, n_frames=n_frames,
                    seed=seed, n_min=N_MIN,
                    note="boresight=body+z; A bias_max=0; A w_max=1e9"),
        rows=[],
        checks=[],
        tolerances=dict(L_rel=1e-3, sigma_geom_rel=0.02,
                        centroid_bias_px=0.02,
                        catalogue_ratio=(0.75, 1.35)),
    )
    ok_all = True

    def check(name, value, limit, passed, detail=""):
        nonlocal ok_all
        ok_all &= bool(passed)
        report["checks"].append(dict(name=name, value=float(value),
                                     limit=(list(limit) if isinstance(limit, tuple)
                                            else float(limit)),
                                     passed=bool(passed), detail=detail))

    def _band(rate_deg_s):
        if rate_deg_s <= 0.5:
            return 8.241839770070359e-06 / 3.0
        if rate_deg_s <= 1.5:
            return 2.424164976923453e-05 / 3.0
        return 8.726578269733577e-05 / 3.0

    for rate_deg_s in RATES:
        w = math.radians(rate_deg_s)
        omega = np.array([w, 0.0])

        # ---- A: analytic layer, many noisy frames ------------------------
        a = _a_run(params, q, [w, 0.0, 0.0], n_frames)
        a_err = [r["err_deg"] for r in a if r["valid"] and r["n_st"] >= N_MIN]
        a_nst = _mean([r["n_st"] for r in a])
        a_sigma = _mean([r["sigma"] for r in a if r["valid"]])
        a_L = _mean([r["streak_px"] for r in a])
        a_sg = _mean([r["sig_geom"] for r in a])
        a_sig_star = _mean([r["sig_star_rad"] for r in a if r["n_st"] > 0])
        a_valid_frac = np.mean([r["valid"] for r in a])

        # ---- A baseline: catalogue + rate-band noise only (streak off) ----
        # This is the existing sensor: the band table (1.7/5/18" 3-sigma) is
        # the whole measurement noise, no geometric streak and no star loss.
        params_n = _a_params()
        params_n.streak = False
        an = _a_run(params_n, q, [w, 0.0, 0.0], n_frames)
        an_err = [r["err_deg"] for r in an if r["valid"] and r["n_st"] >= N_MIN]
        an_sigma = _mean([r["sigma"] for r in an if r["valid"]])
        an_nst = _mean([r["n_st"] for r in an])
        an_valid_frac = np.mean([r["valid"] for r in an])
        a_noise_err = _rms(an_err) if an_err else float("nan")

        # ---- B: noiseless geometry + photon noise ------------------------
        fr0 = B.render_frame(q, omega, t_exp=T_EXP, ifov=IFOV,
                             psf_sigma_px=PSF, n_pix=N_PIX,
                             fov_half_deg=FOV_HALF, cat=cat,
                             cant_deg=0.0, azim_deg=0.0, noise=False,
                             rng=np.random.default_rng(seed))
        g = B._measure_geometry(fr0, psf_sigma_px=PSF)
        L_model = rate_deg_s * math.pi / 180.0 * T_EXP / IFOV
        sig_model = math.sqrt(L_model * L_model / 12.0 + PSF * PSF) * IFOV

        # photon-noise renderer
        rng = np.random.default_rng(seed + 1)
        b_cent_scatter = []
        b_att = []
        for _ in range(n_frames):
            fr = B.render_frame(q, omega, t_exp=T_EXP, ifov=IFOV,
                                psf_sigma_px=PSF, n_pix=N_PIX,
                                fov_half_deg=FOV_HALF, cat=cat,
                                cant_deg=0.0, azim_deg=0.0, noise=True, rng=rng)
            m = np.isfinite(fr["centroid_uv"][:, 0])
            if m.sum() < 3:
                continue
            sdir = omega / max(np.linalg.norm(omega), 1e-30) \
                if np.linalg.norm(omega) > 0 else np.array([1.0, 0.0])
            dv = fr["centroid_uv"][m] - fr["truth_uv"][m]
            b_cent_scatter.append(dv @ sdir)
            qe, _ = B.solve_attitude(fr, IFOV, N_PIX)
            b_att.append(B.quat_angle_deg(qe, q))
        b_cent_scatter = (np.concatenate(b_cent_scatter)
                          if b_cent_scatter else np.array([]))

        # ---- B with the catalogue's own temporal noise -------------------
        # B injects the datasheet band sigma / sqrt(N_avg) per star, so it
        # reproduces "catalogue + noise" (streak off).  With the streak term
        # it reproduces the streak-on catalogue.  This is the fix that makes
        # the renderer report the catalogue's frame error, not only the
        # detector-limited one.  Detector noise stays off here: the band
        # table is an empirical frame budget, not detector noise.
        b_cat_att = []
        rng2 = np.random.default_rng(seed + 3)
        for _ in range(n_frames):
            fr = B.render_frame(q, omega, t_exp=T_EXP, ifov=IFOV,
                                psf_sigma_px=PSF, n_pix=N_PIX,
                                fov_half_deg=FOV_HALF, cat=cat,
                                cant_deg=0.0, azim_deg=0.0, noise=False,
                                rng=rng2, catalogue_noise=True,
                                catalogue_streak_noise=False)
            qe, n_used = B.solve_attitude(fr, IFOV, N_PIX)
            if n_used >= 3:
                b_cat_att.append(B.quat_angle_deg(qe, q))

        b_cat_streak_att = []
        n_chain = int(round(a_nst)) if np.isfinite(a_nst) else 0
        rng3 = np.random.default_rng(seed + 4)
        for _ in range(n_frames):
            if n_chain < 3:
                break
            fr = B.render_frame(q, omega, t_exp=T_EXP, ifov=IFOV,
                                psf_sigma_px=PSF, n_pix=N_PIX,
                                fov_half_deg=FOV_HALF, cat=cat,
                                cant_deg=0.0, azim_deg=0.0, noise=False,
                                rng=rng3, catalogue_noise=True,
                                catalogue_streak_noise=True)
            mask = np.zeros(len(fr["cat_idx"]), bool)
            mask[:min(n_chain, len(mask))] = True
            qe, n_used = B.solve_attitude(fr, IFOV, N_PIX, mask=mask)
            if n_used >= 3:
                b_cat_streak_att.append(B.quat_angle_deg(qe, q))

        a_n0 = _a_run(params, q, [0.0, 0.0, 0.0], 1)[0]["n_st"]
        loss_model = (a_n0 * (STREAK_MAX_PX / L_model)
                      if L_model > STREAK_MAX_PX else float(a_n0))
        a_err_rms = _rms(a_err)
        gain = (a_err_rms / a_noise_err
                if np.isfinite(a_err_rms) and np.isfinite(a_noise_err)
                and a_noise_err > 0 else float("nan"))

        row = dict(
            rate_deg_s=rate_deg_s,
            L_A_px=a_L,
            L_B_px=g["dL_from_sigma_px"],
            L_model_px=L_model,
            sigma_geom_A_rad=a_sg,
            sigma_geom_B_rad=g["sigma_along_px"] * IFOV,
            sigma_geom_model_rad=sig_model,
            sigma_eff_A_rad=a_sigma,
            # catalogue + band noise only (streak off)
            sigma_band_A_rad=an_sigma,
            n_st_band_A=an_nst,
            valid_frac_band_A=float(an_valid_frac),
            band_frame_err_rms_deg=a_noise_err,
            streak_over_band_frame=gain,
            centroid_bias_B_px=g["bias_norm_px"],
            n_st_A=a_nst,
            n_st_B_all=float(g["n"]),
            n_st_loss_model=float(loss_model),
            n_st_loss_frac=float(B.star_loss_fraction(L_model, STREAK_MAX_PX)),
            valid_frac_A=float(a_valid_frac),
            a_frame_err_rms_deg=a_err_rms,
            b_photon_frame_err_rms_deg=_rms(b_att),
            b_photon_centroid_scatter_px=float(np.std(b_cent_scatter))
            if b_cent_scatter.size else float("nan"),
            # B with the catalogue temporal noise (the requested match)
            b_cat_frame_err_rms_deg=_rms(b_cat_att),
            b_cat_streak_frame_err_rms_deg=_rms(b_cat_streak_att),
            a_per_star_sigma_px=float(a_sig_star / IFOV)
            if np.isfinite(a_sig_star) else float("nan"),
        )
        report["rows"].append(row)

        # ---- checks ------------------------------------------------------
        # L: A is analytic (rel 1e-3); B adds a ~0.08 px numerical floor at
        # the pixel-variance deconvolution, so allow 0.1 px absolute.
        if L_model > 0:
            dL = abs(row["L_B_px"] - L_model)
            check(f"L_{rate_deg_s:+.1f}", dL,
                  (report["tolerances"]["L_rel"] * L_model + 0.1),
                  dL <= report["tolerances"]["L_rel"] * L_model + 0.1)
            check(f"L_A_{rate_deg_s:+.1f}",
                  abs(row["L_A_px"] - L_model) / L_model,
                  report["tolerances"]["L_rel"],
                  abs(row["L_A_px"] - L_model) / L_model
                  <= report["tolerances"]["L_rel"])
        ds = abs(row["sigma_geom_B_rad"] - sig_model) / sig_model
        check(f"sigma_B_{rate_deg_s:+.1f}", ds,
              report["tolerances"]["sigma_geom_rel"],
              ds <= report["tolerances"]["sigma_geom_rel"])
        dsA = abs(row["sigma_geom_A_rad"] - sig_model) / sig_model
        check(f"sigma_A_{rate_deg_s:+.1f}", dsA,
              report["tolerances"]["sigma_geom_rel"],
              dsA <= report["tolerances"]["sigma_geom_rel"])
        check(f"bias_B_{rate_deg_s:+.1f}", row["centroid_bias_B_px"],
              report["tolerances"]["centroid_bias_px"],
              row["centroid_bias_B_px"]
              <= report["tolerances"]["centroid_bias_px"])
        if np.isfinite(row["b_cat_frame_err_rms_deg"]) and \
                np.isfinite(a_noise_err) and a_noise_err > 0:
            ratio = row["b_cat_frame_err_rms_deg"] / a_noise_err
            lo, hi = report["tolerances"]["catalogue_ratio"]
            check(f"cat_noise_ratio_{rate_deg_s:+.1f}", ratio, (lo, hi),
                  lo <= ratio <= hi,
                  "B(catalogue noise) / A(band only)")
        if np.isfinite(row["b_cat_streak_frame_err_rms_deg"]) and \
                np.isfinite(row["a_frame_err_rms_deg"]) and \
                row["a_frame_err_rms_deg"] > 0:
            ratio = (row["b_cat_streak_frame_err_rms_deg"]
                     / row["a_frame_err_rms_deg"])
            lo, hi = report["tolerances"]["catalogue_ratio"]
            check(f"cat_streak_ratio_{rate_deg_s:+.1f}", ratio, (lo, hi),
                  lo <= ratio <= hi,
                  "B(catalogue noise + streak) / A(streak on)")
        if a_n0 > 0 and L_model > STREAK_MAX_PX:
            check(f"star_loss_{rate_deg_s:+.1f}",
                  abs(row["n_st_A"] - loss_model), 1.5,
                  abs(row["n_st_A"] - loss_model) <= 1.5)
        band = _band(rate_deg_s)
        if np.isfinite(an_sigma):
            check(f"band_sigma_{rate_deg_s:+.1f}",
                  abs(an_sigma - band) / band, 1e-9,
                  abs(an_sigma - band) / band <= 1e-9,
                  "streak-off sigma == band table")
        if np.isfinite(row["streak_over_band_frame"]):
            check(f"streak_ge_band_{rate_deg_s:+.1f}",
                  row["streak_over_band_frame"], 1.0,
                  row["streak_over_band_frame"] >= 0.99,
                  "streak frame error / band-only frame error")

        if verbose:
            print(f"  {rate_deg_s:+5.2f} deg/s  L A/B/model "
                  f"{a_L:6.3f}/{g['dL_from_sigma_px']:6.3f}/{L_model:6.3f}  "
                  f"sig {a_sg*206264.8:7.2f}/{g['sigma_along_px']*IFOV*206264.8:7.2f}\"  "
                  f"band {an_sigma*206264.8 if np.isfinite(an_sigma) else float('nan'):5.2f}\"  "
                  f"n_st A {a_nst:4.1f}/{a_n0}  "
                  f"frame band {a_noise_err*3600:6.2f}\" A {row['a_frame_err_rms_deg']*3600:6.2f}\" "
                  f"(x{gain:5.1f})  "
                  f"Bcat {row['b_cat_frame_err_rms_deg']*3600:6.2f}\" "
                  f"Bcat+st {row['b_cat_streak_frame_err_rms_deg']*3600:6.2f}\" "
                  f"Bph {row['b_photon_frame_err_rms_deg']*3600:5.2f}\"")

    report["passed"] = bool(ok_all)
    report["n_checks"] = len(report["checks"])
    report["n_failed"] = sum(1 for c in report["checks"] if not c["passed"])
    return report


def _default_out():
    here = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(os.path.dirname(here), "results_diagnostics",
                        "st_streak_model_validation.json")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--frames", type=int, default=200)
    ap.add_argument("--seed", type=int, default=CAT_SEED)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    out = args.out or _default_out()
    os.makedirs(os.path.dirname(out), exist_ok=True)

    print("st_streak_model_validation: A vs B on the same catalogue/attitudes")
    report = validate(n_frames=args.frames, seed=args.seed)
    with open(out, "w") as f:
        json.dump(report, f, indent=2)
    print(f"  -> {out}")
    print(f"  {'PASS' if report['passed'] else 'FAIL'}: "
          f"{report['n_checks'] - report['n_failed']}/{report['n_checks']} checks")
    if report["n_failed"]:
        for c in report["checks"]:
            if not c["passed"]:
                print(f"    FAIL {c['name']}: {c['value']:.6g} limit {c['limit']}")


if __name__ == "__main__":
    main()