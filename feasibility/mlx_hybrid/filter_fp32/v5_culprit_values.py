#!/usr/bin/env python3
"""Step 3 evidence: the culprit stage's inputs/outputs and the exact factors.

The pre-fix MLX coast stage computed

    P_out = P_in * (blk (x) blk),   blk = [f,f,f,f,f,f,1,1,1],  f = float32(1.05)

elementwise, i.e. diagonal blocks x f^2 and every cross block with at least
one index in 0:6 x f (and f is the float32 representation even in the fp64
run).  The NumPy port / sad_qraukf.cpp scale only the two 3x3 diagonal blocks
by the float64 factor.  This script recomputes both transforms from the
NumPy probe entry state and prints the first differing entries.
"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def block_scale(P, f):
    Q = P.copy()
    Q[0:3, 0:3] *= f
    Q[3:6, 3:6] *= f
    return 0.5 * (Q + Q.T)


def outer_scale(P, f):
    blk = np.array([f] * 6 + [1.0] * 3)
    Q = P * np.outer(blk, blk)
    return 0.5 * (Q + Q.T)


def main():
    z = np.load(os.path.join(HERE, "data", "probe_np64.npz"))
    out = {"cases": {}}
    for lane, step in ((1, 147), (0, 148)):
        Pin = np.asarray(z["c_P_pre"][step, lane], dtype=np.float64)
        Pnp = np.asarray(z["c_P_post"][step, lane], dtype=np.float64)
        f64 = 1.05
        f32 = float(np.float32(1.05))
        Pb = outer_scale(Pin, f32)
        Pn = block_scale(Pin, f64)
        blocks = {"att": (0, 3), "bias": (3, 6), "st": (6, 9)}
        ratios = {}
        for a, (i0, i1) in blocks.items():
            for b, (j0, j1) in blocks.items():
                num = np.linalg.norm(Pnp[i0:i1, j0:j1])
                got = np.linalg.norm(Pb[i0:i1, j0:j1])
                ratios["%s-%s" % (a, b)] = {
                    "numpy_norm": float(num), "buggy_mlx_norm": float(got),
                    "buggy_over_numpy": float(got / num) if num > 0 else None}
        out["cases"]["lane%d_step%d" % (lane, step)] = {
            "coast_in": int(z["s_coast_in"][step, lane]),
            "valid": bool(z["s_valid"][step, lane]),
            "b_hat": np.asarray(z["s_b_in"][step, lane]).tolist(),
            "q_entry": np.asarray(z["s_q_in"][step, lane]).tolist(),
            "phi_bar": np.asarray(z["p_phi_bar"][step, lane]).tolist(),
            "P_in_00": float(Pin[0, 0]),
            "numpy_P_out_00": float(Pnp[0, 0]),
            "buggy_mlx_P_out_00": float(Pb[0, 0]),
            "numpy_factor_00": float(Pnp[0, 0] / Pin[0, 0]),
            "buggy_factor_00": float(Pb[0, 0] / Pin[0, 0]),
            "float64_1.05": f64,
            "float32_1.05": f32,
            "float32_factor_squared": f32 * f32,
            "numpy_reproduced_exactly": bool(np.allclose(Pnp, Pn, rtol=0, atol=1e-30)),
            # the pre-fix MLX probe recorded this exact ratio for P[0,0]
            "observed_pre_fix_ratio_00": 1.102499899864199,
            "reconstruction_matches_observation": bool(
                abs(Pb[0, 0] / Pin[0, 0] - 1.102499899864199) < 1e-15),
            "block_ratios": ratios,
            "P_in_norm": float(np.linalg.norm(Pin)),
            "P_out_norm_numpy": float(np.linalg.norm(Pnp)),
            "P_out_norm_buggy": float(np.linalg.norm(Pb)),
            "P_out_rel_error": float(np.linalg.norm(Pb - Pnp) / np.linalg.norm(Pnp)),
        }
    print(json.dumps(out, indent=1))
    json.dump(out, open(os.path.join(HERE, "v5_culprit_values.json"), "w"), indent=1)


if __name__ == "__main__":
    main()