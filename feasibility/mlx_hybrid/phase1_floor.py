#!/usr/bin/env python3
"""Phase 1: fp64 numerical floor.

Reruns the first 20 pilot seeds with halved step (track_dt 0.1, settle
substeps 20) and, on 3 seeds, the Heyoka Taylor backend (tol 1e-12).
Floor = |metric(halved) - metric(baseline)| per metric.  Because halving the
step also changes the number of sensor-noise draws, this is an upper bound
that includes the noise-realisation change; it is reported as such.
"""
import sys, os, json
import numpy as np
from concurrent.futures import ProcessPoolExecutor

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
KEYS = ["final_rate", "fuel_used", "orbit_err", "box_max", "point_ang_rms",
        "point_ang_max", "est_att_rms_track", "est_att_max", "est_nis_mean",
        "est_nees_att_mean", "track_ang_max"]


def run(args):
    seed, mode = args
    sys.path.insert(0, os.path.join(ROOT, "feasibility", "mlx_hybrid"))
    sys.path.insert(0, os.path.join(ROOT, "Python"))
    sys.path.insert(0, os.path.join(ROOT, "Python", "SAD_Project", "python"))
    from target_config import target_bp
    import sad_py
    bp = target_bp()
    if mode == "halved":
        bp.track_dt = 0.1
        bp.settle_substeps = 20
    elif mode == "heyoka":
        bp.use_heyoka = True
        bp.heyoka_tol = 1e-12
    r = sad_py.run_mission_batch(1, seed, bp)
    return {"seed": seed, "mode": mode,
            **{k: float(np.asarray(r[k]).reshape(-1)[0]) for k in KEYS}}


def main():
    pilot = json.load(open(os.path.join(os.path.dirname(__file__), "phase1_pilot.json")))
    base = {row["seed"]: row for row in pilot["rows"]}
    seeds = [row["seed"] for row in pilot["rows"][:20]]
    args = [(s, "halved") for s in seeds] + [(s, "heyoka") for s in seeds[:3]]
    rows = []
    with ProcessPoolExecutor(max_workers=8) as pool:
        for row in pool.map(run, args):
            rows.append(row)
    out = {"n_base": len(seeds), "n_heyoka": 3, "rows": [], "floor": {}}
    for row in rows:
        b = base[row["seed"]]
        diffs = {k: row[k] - b[k] for k in KEYS}
        out["rows"].append({**row, "diffs": diffs})
    for mode in ("halved", "heyoka"):
        sel = [r for r in out["rows"] if r["mode"] == mode]
        out["floor"][mode] = {
            k: {"max_abs": float(max(abs(r["diffs"][k]) for r in sel)),
                "rms": float(np.sqrt(np.mean([r["diffs"][k] ** 2 for r in sel])))}
            for k in KEYS
        }
    json.dump(out, open(os.path.join(os.path.dirname(__file__), "phase1_floor.json"), "w"), indent=2)
    print(json.dumps(out["floor"], indent=2))


if __name__ == "__main__":
    main()