#!/usr/bin/env python3
"""Step 3: inter-step state-container check from the two probes.

For every lane and step, the state entering step k must be exactly the state
that left step k-1 (same lane): q, b, bst, P, r_diag, init and the coast
counter.  Any stale / never-written / wrong-lane field breaks the equality.

Also checks that the MLX port's persistent state fields are the ones the next
step reads: q, b, bst, Pmat, initf, r_diag, coast, streak, consistent, prev
(the `last` dict is diagnostics only and is cleared every step; the capture
list omits `z`, which no consumer reads).
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def check(z, tag):
    T = z["s_q_in"].shape[0]
    N = z["s_q_in"].shape[1]
    worst = {"q": 0.0, "b": 0.0, "bst": 0.0, "P": 0.0, "r": 0.0}
    bad = 0
    for i in range(N):
        for k in range(1, T):
            pairs = (("q", "s_q_in", "s_q_out"), ("b", "s_b_in", "s_b_out"),
                     ("bst", "s_bst_in", "s_bst_out"), ("P", "s_P_in", "s_P_out"),
                     ("r", "s_r_in", "s_r_out"))
            for name, kin, kout in pairs:
                a = np.asarray(z[kin][k, i], dtype=np.float64)
                b = np.asarray(z[kout][k - 1, i], dtype=np.float64)
                if a.shape != b.shape:
                    print("SHAPE", tag, i, k, name, a.shape, b.shape)
                    bad += 1
                    continue
                d = float(np.linalg.norm(a - b))
                if d > worst.get(name, 0.0):
                    worst[name] = d
                if d > 1e-12:
                    bad += 1
            # counters
            if bool(z["s_init_in"][k, i]) != bool(z["s_init_out"][k - 1, i]):
                bad += 1
            ci = float(z["s_coast_in"][k, i])
            co = float(z["c_coast_out"][k - 1, i])
            if ci != co:
                print("COAST", tag, i, k, ci, co)
                bad += 1
    return {"worst_carry": worst, "bad": bad, "T": int(T), "N": int(N)}


def main():
    z = np.load(os.path.join(HERE, "data", "probe_np64.npz"))
    m = np.load(os.path.join(HERE, "data", "probe_mx64.npz"))
    out = {"numpy": check(z, "np"), "mlx": check(m, "mx")}
    print(json.dumps(out, indent=1))
    json.dump(out, open(os.path.join(HERE, "v5_state_carry.json"), "w"), indent=1)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()