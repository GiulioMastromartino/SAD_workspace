#!/usr/bin/env python3
"""20000-step extensions of the implicated ablation rows."""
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
HY = {"inputs","const","zbar","center","S0","Pxz","sinvk","dx","pupd","sym","qbar","ppre"}
rows = {
 "chain_const_ppre_20000": {"const","ppre"},
 "a_hybrid_const_f32_20000": HY-{"const"},
 "a_hybrid_ppre_f32_20000": HY-{"ppre"},
 "a_hybrid_const_ppre_f32_20000": HY-{"const","ppre"},
}
out = {}
for name, flags in rows.items():
    q = A.run(flags, 20000, 8, L, p)
    mx, rms, first = A.metric(q, ref, L, 20000, 8)
    out[name] = {"f64": sorted(flags), "max_deg": mx, "rms_deg": rms, "first": first}
    print("%-32s max %.3e rms %.3e gate %s" % (name, mx, rms, first.get("0.0002427")), flush=True)
json.dump(out, open(os.path.join(HERE, "v5_ablation_ext.json"), "w"), indent=1)
print("DONE", flush=True)
