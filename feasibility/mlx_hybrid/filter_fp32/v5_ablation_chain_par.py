#!/usr/bin/env python3
"""Remaining 20000-step cumulative chain sets, in parallel processes."""
import json, os, sys
from concurrent.futures import ProcessPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, ".."),
                os.path.join(HERE, "..", "..", "..", "Python"),
                os.path.join(HERE, "..", "..", "..", "Python", "SAD_Project", "python")]
BASE = {"const", "ppre", "zbar", "center", "S0", "Pxz", "sinvk"}
EXTRA = ("dx", "pupd", "sym", "qbar", "inputs")


def work(extra):
    import numpy as np
    import mlx.core  # noqa
    import v5_ablation as A
    from target_config import target_bp
    from mission_lanes import make_mission_lanes
    from qraukf_port import params_from_bp
    L = make_mission_lanes(8, True); p = params_from_bp(target_bp())
    ref = np.load(os.path.join(HERE, "data", "gate_mx64_20000.npz"))["q"]
    flags = set(BASE) | set(extra)
    q = A.run(flags, 20000, 8, L, p)
    mx, rms, first = A.metric(q, ref, L, 20000, 8)
    return extra, {"f64": sorted(flags), "max_deg": mx, "rms_deg": rms, "first": first}


if __name__ == "__main__":
    sets = [EXTRA[:i + 1] for i in range(len(EXTRA))]
    out = {}
    with ProcessPoolExecutor(max_workers=len(sets)) as ex:
        for extra, res in ex.map(work, sets):
            out["const+ppre+zbar+center+S0+Pxz+sinvk+" + "+".join(extra)] = res
            print("+".join(extra), "max %.3e rms %.3e gate %s"
                  % (res["max_deg"], res["rms_deg"], res["first"].get("0.0002427")),
                  flush=True)
    json.dump(out, open(os.path.join(HERE, "v5_ablation_chain_par.json"), "w"), indent=1)
    print("DONE", flush=True)
