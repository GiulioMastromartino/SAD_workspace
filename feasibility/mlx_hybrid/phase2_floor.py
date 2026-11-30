#!/usr/bin/env python3
"""Phase 2 floor for the port config: C++ direct-torque/Sun/no-estimator,
production step vs halved step (track_dt 0.2->0.1, settle_substeps 10->20).

No estimator is active, and the controller uses truth, so the halved-step
difference is a pure RK4/closed-loop discretization floor (the sensors do not
feed the plant or control).
"""
import sys, os, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from phase2_port import make_bp
import sad_py

KEYS = ["final_rate", "orbit_err", "box_max", "point_ang_rms", "point_ang_max",
        "track_ang_mean", "track_ang_max"]


def run(seed, halved):
    bp = make_bp(False)
    if halved:
        bp.track_dt = 0.1
        bp.settle_substeps = 20
    r = sad_py.run_mission_batch(1, seed, bp)
    return {k: float(np.asarray(r[k]).reshape(-1)[0]) for k in KEYS}


def main():
    seeds = [7100 + i for i in range(5)]
    rows = []
    for s in seeds:
        a = run(s, False); b = run(s, True)
        rows.append({"seed": s, "base": a, "halved": b,
                     "diff": {k: b[k]-a[k] for k in KEYS}})
    floor = {k: {"max_abs": float(max(abs(r["diff"][k]) for r in rows)),
                 "rms": float(np.sqrt(np.mean([r["diff"][k]**2 for r in rows])))}
             for k in KEYS}
    out = {"seeds": seeds, "rows": rows, "floor": floor}
    print(json.dumps(floor, indent=2))
    json.dump(out, open(os.path.join(HERE, "phase2_floor.json"), "w"), indent=2)


if __name__ == "__main__":
    main()