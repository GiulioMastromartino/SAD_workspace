#!/usr/bin/env python3
"""D1a/D1b: sigma-scale and staged-rounding diagnostics at step 147."""
import os, sys, json
import numpy as np
import mlx.core as mx  # before the SAD path
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "Python"))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "Python", "SAD_Project", "python"))
from target_config import target_bp
from mission_lanes import make_mission_lanes
from phase_c_variants import MixedQra, params_from_bp, rel
L = make_mission_lanes(1, True)
params = params_from_bp(target_bp())


def run(scale=1.0, **flags):
    f = MixedQra(params, sigma_scale=scale, **flags)
    for k in range(148):
        f.step(bool(L["st_valid"][0, k]), L["q_meas"][0, k], L["omega"][0, k],
               L["sigma"][0, k], float(L["dt_arr"][0, k]))
    return dict(f.last)


base = run()


def r(Lx, name):
    return round(float(rel(Lx[name], base[name])), 8) if name in Lx and name in base else None


out = {"base": {"P_pre": float(np.linalg.norm(base["P_pre"])),
                "zbar": base["zbar"].tolist(),
                "S0": float(np.linalg.norm(base["S0"]))}}
# D1a: scale x sigma quantization
for s in (1.0, 10.0, 100.0):
    d = run(scale=s, sigma_q32=True)
    out["scale_%g" % s] = {"P_pre_rel": r(d, "P_pre"), "L_rel": r(d, "L"),
                           "zbar_rel": r(d, "zbar"), "S0_rel": r(d, "S0"),
                           "cond_S": float(np.linalg.cond(d["S"]))}
# D1b: staged absolute-quaternion rounding, separate and cumulative
stages = {"sigma": dict(sigma_q32=True), "prop": dict(q_prop32=True),
          "norm": dict(q_norm32=True), "z": dict(z32=True), "sums": dict(sums32=True)}
for name, fl in stages.items():
    d = run(**fl)
    out["stage_" + name] = {"P_pre_rel": r(d, "P_pre"), "L_rel": r(d, "L"),
                            "zbar_rel": r(d, "zbar"), "S0_rel": r(d, "S0")}
cum = dict(sigma_q32=True, q_prop32=True, q_norm32=True, z32=True, sums32=True)
d = run(**cum)
out["cumulative_all"] = {"P_pre_rel": r(d, "P_pre"), "L_rel": r(d, "L"),
                         "zbar_rel": r(d, "zbar"), "S0_rel": r(d, "S0")}
d = run(**dict(cum, p32=True))
out["cumulative_plus_P32"] = {"P_pre_rel": r(d, "P_pre"), "L_rel": r(d, "L"),
                              "zbar_rel": r(d, "zbar"), "S0_rel": r(d, "S0")}
out["mlx_v0_c0c"] = {"P_pre_rel": 3.999, "L_rel": 1.066, "zbar_rel": 14.87,
                     "S0_rel": 41.85}
print(json.dumps(out, indent=1))
json.dump(out, open(os.path.join(HERE, "phase_d_d1ab.json"), "w"), indent=1)