#!/usr/bin/env python3
"""Step 1: predict-vs-update localisation from the two single-port probes.

Loads probe_np64.npz and probe_mx64.npz (each produced in its own process by
v5_step_probe.py), asserts the lane guard and the per-step input hashes, then
reports, at each lane's second update step and the following step:

  A. state entering the step   (output of the previous predict / coast)
  B. after the update, before reset
  C. after reset
  D. after predict (q_bar -> q_out; P_pre -> P_pred), plus the predict mean
     dmean and the innovation quantities zbar/S0/K.

Tolerance: relative Frobenius/2-norm difference > 1e-12 (q also reported as
an absolute component difference; |q| = 1 so the two coincide).
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def rel(a, b):
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    d = a - b
    if not np.all(np.isfinite(a)) or not np.all(np.isfinite(b)):
        return float("nan"), float("nan")
    # a is the NumPy reference, b the MLX test
    return float(np.linalg.norm(d)), float(np.linalg.norm(d) / max(np.linalg.norm(a), 1e-300))


def qabs(a, b):
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    return float(np.max(np.abs(a - b)))


def get(z, k, i, t):
    if k not in z.files:
        return None
    v = z[k][t, i]
    if np.ndim(v) == 0:
        return float(v)
    return v


def compare_point(z, m, k, i, t):
    a = get(z, k, i, t)
    b = get(m, k, i, t)
    if a is None or b is None:
        return None
    if not np.all(np.isfinite(a)) or not np.all(np.isfinite(b)):
        return {"abs": None, "rel": None, "missing": "nan"}
    ab, rl = rel(a, b)
    out = {"abs": ab, "rel": rl}
    if k.startswith("s_q") or k.startswith("u_q"):
        out["q_abs"] = qabs(a, b)
    return out


def update_state(z, i, t, prefix):
    """State after the update before reset: hard steps keep the entry state
    unless a reset fired (then the pre-reset value is not observable; the
    post-reset value is reported at point C)."""
    hard = bool(get(z, "u_hard_%d" % i, t)) if ("u_hard_%d" % i) in z.files else False
    reset = bool(get(z, "u_reset_%d" % i, t)) if ("u_reset_%d" % i) in z.files else False
    if hard:
        return {k: get(z, "s_%s_in_%d" % (prefix, i), t)
                for k in ("q", "b", "bst", "P")}
    return {k: get(z, "u_%s_upd_%d" % (prefix, i), t)
            for k in ("q", "b", "bst", "P")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--np", default=os.path.join(HERE, "data", "probe_np64.npz"))
    ap.add_argument("--mx", default=os.path.join(HERE, "data", "probe_mx64.npz"))
    ap.add_argument("--t0", type=int, default=143)
    ap.add_argument("--t1", type=int, default=156)
    ap.add_argument("--tol", type=float, default=1e-12)
    ap.add_argument("--out", default=os.path.join(HERE, "v5_step1.json"))
    a = ap.parse_args()

    z = np.load(a.np)
    m = np.load(a.mx)
    gn = json.loads(str(z["guard"]))
    gm = json.loads(str(m["guard"]))
    from v5_lane_guard import assert_guard
    assert_guard(gn, gm, "step1")
    for lane in range(gn["N"]):
        hn = [str(x) for x in z["step_hash_%d" % lane]]
        hm = [str(x) for x in m["step_hash_%d" % lane]]
        if hn != hm:
            bad = [k for k in range(len(hn)) if hn[k] != hm[k]]
            raise AssertionError("lane %d step inputs differ at %s" % (lane, bad[:5]))
    print("[guard] per-lane input hashes + init step match; per-step inputs match",
          flush=True)

    out = {"guard": gn, "guard_ok": True, "tol": a.tol, "lanes": {}, "table": []}
    for i in range(gn["N"]):
        valid = [k for k in range(m["s_q_out"].shape[0])
                 if bool(m["s_valid"][k, i])]
        init, u1, u2 = valid[0], valid[1], valid[2]
        out["lanes"][str(i)] = {"init": init, "first_update": u1, "second_update": u2}
        print("lane %d init %d first update %d second update %d"
              % (i, init, u1, u2), flush=True)

    def point(z, i, t, name):
        s = get(z, "s_init_in_%d" % i, t)
        return name

    rows = []
    for i in range(gn["N"]):
        u2 = out["lanes"][str(i)]["second_update"]
        for t in range(a.t0, min(a.t1, m["s_q_out"].shape[0])):
            row = {"lane": i, "step": t,
                   "valid": bool(get(m, "s_valid", i, t)),
                   "coast": bool(get(m, "s_coast", i, t)),
                   "first": bool(get(m, "s_first", i, t)),
                   "update": bool(get(m, "s_update", i, t)),
                   "hard": bool(get(m, "u_hard", i, t))
                   if "u_hard" in m.files else False,
                   "reset": bool(get(m, "u_reset", i, t))
                   if "u_reset" in m.files else False,
                   "pts": {}}
            for k, label in (("s_q", "A_q"), ("s_b", "A_b"), ("s_bst", "A_bst"),
                             ("s_P", "A_P")):
                p = compare_point(z, m, k + "_in", i, t)
                if p:
                    row["pts"][label] = p
            for k, label in (("u_q", "B_q"), ("u_b", "B_b"),
                             ("u_bst", "B_bst"), ("u_P", "B_P")):
                p = compare_point(z, m, k + "_upd", i, t)
                if p:
                    row["pts"][label] = p
            for k, label in (("u_q", "C_q"), ("u_b", "C_b"),
                             ("u_bst", "C_bst"), ("u_P", "C_P")):
                p = compare_point(z, m, k + "_post", i, t)
                if p:
                    row["pts"][label] = p
            for k, label in (("s_q", "D_q"), ("s_b", "D_b"), ("s_bst", "D_bst"),
                             ("s_P", "D_P")):
                p = compare_point(z, m, k + "_out", i, t)
                if p:
                    row["pts"][label] = p
            for k, label in (("p_dmean", "D_dmean"), ("u_zbar", "B_zbar"),
                             ("u_S0", "B_S0"), ("u_K", "B_K"), ("u_S", "B_S")):
                p = compare_point(z, m, k, i, t)
                if p:
                    row["pts"][label] = p
            rows.append(row)
        # explicit second-update and following-step report
        for t in (u2, u2 + 1):
            r = [x for x in rows if x["lane"] == i and x["step"] == t]
            if not r:
                continue
            r = r[0]
            print("lane %d step %d valid=%s coast=%s update=%s hard=%s reset=%s"
                  % (i, t, r["valid"], r["coast"], r["update"], r["hard"],
                     r["reset"]), flush=True)
            for name in sorted(r["pts"]):
                p = r["pts"][name]
                if p and p.get("rel") is not None:
                    print("   %-8s rel %.3e  abs %.3e%s"
                          % (name, p["rel"], p["abs"],
                             "  <== EXCEEDS" if p["rel"] > a.tol else ""),
                          flush=True)

    # first exceedance walk from each lane's init
    first = {}
    for i in range(gn["N"]):
        init = out["lanes"][str(i)]["init"]
        u2 = out["lanes"][str(i)]["second_update"]
        hits = {}
        for r in rows:
            if r["lane"] != i:
                continue
            for name, p in r["pts"].items():
                if p and p.get("rel") is not None and p["rel"] > a.tol:
                    hits.setdefault(name, []).append((r["step"], p["rel"], p["abs"]))
        first[str(i)] = {k: {"step": v[0][0], "rel": v[0][1], "abs": v[0][2],
                             "n": len(v)}
                         for k, v in hits.items()}
        print("lane %d first exceedances:" % i, json.dumps(first[str(i)]), flush=True)
    out["first_exceedance"] = first
    out["table"] = rows
    json.dump(out, open(a.out, "w"), indent=1)
    print("DONE", a.out, flush=True)


if __name__ == "__main__":
    main()