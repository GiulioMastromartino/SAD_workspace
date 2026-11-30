#!/usr/bin/env python3
"""Phase 1 pilot: 200 fp64 target-config samples with full state/command history.

Each sample is one N=1 run with record_history=True, target_config.target_bp().
Stores a compact npz per sample (t, r, v, q, w, throttle, mass/inertia/tmax)
and a metrics JSON.  Data goes to feasibility/mlx_hybrid/data/ (gitignored).

Usage: env/bin/python feasibility/mlx_hybrid/phase1_pilot.py [N] [SEED0] [workers]
"""
import sys, os, json, time
import numpy as np
from concurrent.futures import ProcessPoolExecutor

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DATA = os.path.join(os.path.dirname(__file__), "data")
N = int(sys.argv[1]) if len(sys.argv) > 1 else 200
SEED0 = int(sys.argv[2]) if len(sys.argv) > 2 else 7100
WORKERS = int(sys.argv[3]) if len(sys.argv) > 3 else 8
METRIC_KEYS = ["final_rate", "fuel_used", "orbit_err", "box_max",
               "point_ang_rms", "point_ang_max", "point_visible_frac",
               "est_att_rms_track", "est_att_max", "est_att_rms_settle",
               "est_nis_mean", "est_nees_att_mean", "track_ang_max",
               "ctrl_jerk_rms_track_deg_s3", "settle_blind_frac",
               "reached_track", "failed"]


def sample(seed):
    sys.path.insert(0, os.path.join(ROOT, "feasibility", "mlx_hybrid"))
    sys.path.insert(0, os.path.join(ROOT, "Python"))
    sys.path.insert(0, os.path.join(ROOT, "Python", "SAD_Project", "python"))
    from target_config import target_bp
    import sad_py

    bp = target_bp(history=True)
    r = sad_py.run_mission_batch(1, seed, bp)
    n = len(r["hist_t"])
    arr = {
        "t": np.asarray(r["hist_t"], float),
        "r": np.asarray(r["hist_r"], float).reshape(n, 3),
        "v": np.asarray(r["hist_v"], float).reshape(n, 3),
        "q": np.asarray(r["hist_q"], float).reshape(n, 4),
        "w": np.asarray(r["hist_w"], float).reshape(n, 3),
        "thr": np.asarray(r["hist_thr"], float).reshape(n, 12),
        "point_raw_dir": np.asarray(r["hist_point_raw_dir"], float).reshape(n, 3),
        "point_vis": np.asarray(r["hist_point_vis"], float).reshape(n),
        "seed": np.array([seed]),
    }
    # dispersion draw (same seed/run as the batch)
    dp = sad_py.DispersionParams()
    dp.disp_r_m = bp.disp_r_m
    dp.disp_v_mps = bp.disp_v_mps
    dp.seed = seed
    dp.flat = bp.disp_flat
    rp = bp.R_ORBIT * (1 - bp.eccentricity)
    vp = np.sqrt(bp.MU * (2 / rp - 1 / bp.R_ORBIT))
    d = sad_py.dispersion_draw(dp, 0, np.array([rp, 0, 0.0]),
                               np.array([0, vp, 0.0]), np.array([0, 0, 0, 1.0]),
                               np.array([0.017, 0.0087, -0.0087]), 12)
    mass_mult = float(np.asarray(d["mass"]).reshape(-1)[0])
    inertia_mult = np.asarray(d["inertia"], float).reshape(3)
    tmax_mult = np.asarray(d["tmax"], float).reshape(12)
    nominal_I = np.array([bp.mass/12*(bp.box_y**2+bp.box_z**2),
                          bp.mass/12*(bp.box_x**2+bp.box_z**2),
                          bp.mass/12*(bp.box_x**2+bp.box_y**2)])
    arr.update({
        "mass": np.array([bp.mass * mass_mult]),
        "inertia": nominal_I * inertia_mult,
        "tmax": 0.5 * tmax_mult,
        "mass_mult": np.array([mass_mult]),
        "inertia_mult": inertia_mult,
        "tmax_mult": tmax_mult,
    })
    np.savez_compressed(os.path.join(DATA, "pilot_%05d.npz" % seed), **arr)
    row = {"seed": seed, "n_steps": n}
    for k in METRIC_KEYS:
        row[k] = float(np.asarray(r[k]).reshape(-1)[0])
    return row


def main():
    os.makedirs(DATA, exist_ok=True)
    t0 = time.perf_counter()
    args = [SEED0 + i for i in range(N)]
    rows = []
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        for k, row in enumerate(pool.map(sample, args), 1):
            rows.append(row)
            if k % 20 == 0:
                print(f"{k}/{N} samples  wall={time.perf_counter()-t0:.1f}s", flush=True)
    out = {
        "config": "target_config.target_bp()",
        "N": N, "seed0": SEED0, "workers": WORKERS,
        "wall_s": time.perf_counter() - t0,
        "rows": rows,
    }
    json.dump(out, open(os.path.join(os.path.dirname(__file__), "phase1_pilot.json"), "w"), indent=2)
    print(f"done: {N} samples in {out['wall_s']:.1f}s, "
          f"{out['wall_s']/N:.2f}s/sample")


if __name__ == "__main__":
    main()