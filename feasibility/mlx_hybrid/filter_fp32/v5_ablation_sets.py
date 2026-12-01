#!/usr/bin/env python3
"""Greedy minimal set from ALL32, and 20000-step extensions of the implicated
ablation rows (const, ppre)."""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "Python"))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "Python", "SAD_Project", "python"))

import mlx.core  # noqa: F401,E402
from target_config import target_bp  # noqa: E402
from mission_lanes import make_mission_lanes  # noqa: E402
from qraukf_port import params_from_bp  # noqa: E402
import v5_ablation as A  # noqa: E402


def main():
    L = make_mission_lanes(8, True)
    p = params_from_bp(target_bp())
    ref = np.load(os.path.join(HERE, "data", "gate_mx64_20000.npz"))["q"]
    F32 = set()
    HY = {"inputs", "const", "zbar", "center", "S0", "Pxz", "sinvk", "dx",
          "pupd", "sym", "qbar", "ppre"}
    chain_order = ["const", "ppre", "zbar", "center", "S0", "Pxz", "sinvk",
                   "dx", "pupd", "sym", "qbar", "inputs"]
    out = {}

    def one(name, flags, span):
        q = A.run(flags, span, 8, L, p)
        mx_, rms, first = A.metric(q, ref, L, span, 8)
        out[name] = {"span": span, "f64": sorted(flags), "max_deg": mx_,
                     "rms_deg": rms, "first": first}
        print("%-34s span %5d max %.3e rms %.3e gate %s"
              % (name, span, mx_, rms, first.get("0.0002427")), flush=True)

    acc = set()
    for s in chain_order:
        acc = acc | {s}
        one("chain_%s" % "+".join(chain_order[:chain_order.index(s) + 1]),
            F32 | acc, 3000)
        if out["chain_%s" % "+".join(chain_order[:chain_order.index(s) + 1])]["max_deg"] < 1e-4:
            break
    # two singleton checks from ALL32
    one("all32_const_f64", F32 | {"const"}, 3000)
    one("all32_ppre_f64", F32 | {"ppre"}, 3000)
    # 20000 extensions
    for name, flags in (("ALL32_20000", F32),
                        ("HYBRID_model_20000", HY),
                        ("a_hybrid_const_f32_20000", HY - {"const"}),
                        ("a_hybrid_ppre_f32_20000", HY - {"ppre"}),
                        ("a_hybrid_const_ppre_f32_20000", HY - {"const", "ppre"})):
        one(name, flags, 20000)
    json.dump(out, open(os.path.join(HERE, "v5_ablation_sets.json"), "w"), indent=1)
    print("DONE v5_ablation_sets.json", flush=True)


if __name__ == "__main__":
    main()