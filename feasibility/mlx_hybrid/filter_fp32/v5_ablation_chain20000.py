#!/usr/bin/env python3
"""Greedy 20000-step chain from ALL32 in the order const, ppre, zbar, center,
S0, Pxz, sinvk, dx, pupd, sym, qbar, inputs; stop at the first passing set."""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, ".."),
                os.path.join(HERE, "..", "..", "..", "Python"),
                os.path.join(HERE, "..", "..", "..", "Python", "SAD_Project", "python")]
import mlx.core  # noqa
from target_config import target_bp
from mission_lanes import make_mission_lanes
from qraukf_port import params_from_bp
import v5_ablation as A
L = make_mission_lanes(8, True); p = params_from_bp(target_bp())
ref = np.load(os.path.join(HERE, "data", "gate_mx64_20000.npz"))["q"]
order = ["const","ppre","zbar","center","S0","Pxz","sinvk","dx","pupd","sym","qbar","inputs"]
out = {}; acc = set()
for s in order:
    acc.add(s)
    name = "+".join(order[:order.index(s)+1])
    q = A.run(acc, 20000, 8, L, p)
    mx, rms, first = A.metric(q, ref, L, 20000, 8)
    out[name] = {"f64": sorted(acc), "max_deg": mx, "rms_deg": rms, "first": first}
    print("%-55s max %.3e rms %.3e gate %s" % (name, mx, rms, first.get("0.0002427")), flush=True)
    json.dump(out, open(os.path.join(HERE, "v5_ablation_chain20000.json"), "w"), indent=1)
    if mx < 1e-4:
        print("PASS at", name, flush=True)
        break
print("DONE", flush=True)
