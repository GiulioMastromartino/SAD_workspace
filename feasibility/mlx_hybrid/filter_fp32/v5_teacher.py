#!/usr/bin/env python3
"""Step 3: teacher-forced one-step error, fp64 reference vs fp32 ports.

  --mode ref       run the fp64 NumPy V5 for 0-3000, record the state entering
                   each sampled step and the reference stage outputs
  --mode numpy32s  replay each sampled step once in the strict all-fp32 NumPy
                   port, seeded from the fp64 entry state
  --mode mlx32     same, MLX V5 fp32 CPU
  --mode compare   normalised errors and the first quantity above 10 eps

Sampled steps: 0-3000 stride 10, plus every step 146-160.  The fp32 entry
state is the fp64 state cast to fp32 (the only seeded quantity).
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "Python"))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "Python", "SAD_Project", "python"))

import mlx.core as mx  # noqa: E402  (before project modules)

from target_config import target_bp  # noqa: E402
from mission_lanes import make_mission_lanes  # noqa: E402
from qraukf_port import params_from_bp  # noqa: E402

T = 3000
STEPS = sorted(set(range(0, T, 10)) | set(range(146, 161)))
QK = ("xs", "z", "zbar", "S0", "Pxz", "K", "P_upd")
STATE = ("q", "b", "bst", "P")
EPS32 = float(np.finfo(np.float32).eps)


def _blank(shape):
    return np.full(shape, np.nan, dtype=np.float64)


def entry_fields(f):
    return {"q": np.asarray(f.q, dtype=np.float64),
            "b": np.asarray(f.b, dtype=np.float64),
            "bst": np.asarray(f.bst, dtype=np.float64),
            "P": np.asarray(f.Pmat, dtype=np.float64),
            "r": None if f.r_diag is None else np.asarray(f.r_diag, dtype=np.float64),
            "init": bool(f.init), "coast": int(f.coast),
            "streak": int(f.streak), "consistent": int(f.consistent),
            "prev": np.asarray(f.prev_reject, dtype=np.float64)}


def seed_np32(f, e):
    f.q = np.asarray(e["q"], dtype=np.float32)
    f.b = np.asarray(e["b"], dtype=np.float32)
    f.bst = np.asarray(e["bst"], dtype=np.float32)
    f.Pmat = np.asarray(e["P"], dtype=np.float32)
    f.r_diag = None if e["r"] is None else np.asarray(e["r"], dtype=np.float32)
    f.init = bool(e["init"]); f.coast = int(e["coast"])
    f.streak = int(e["streak"]); f.consistent = int(e["consistent"])
    f.prev_reject = np.asarray(e["prev"], dtype=np.float32)


def stage_np(f):
    out = {"q": np.asarray(f.q), "b": np.asarray(f.b),
           "bst": np.asarray(f.bst), "P": np.asarray(f.Pmat)}
    for k in QK:
        v = None
        if f.rec:
            v = f.rec.get("u_" + k)
        if v is None:
            v = f.last.get(k)
        out[k] = None if v is None else np.asarray(v)
    out["hard"] = bool(f.last.get("hard", False))
    out["bias"] = bool(f.last.get("bias_gated", False))
    out["huber_w"] = float(f.last.get("huber_w", 1.0))
    out["reset"] = bool(f.last.get("reset", False))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True,
                    choices=["ref", "numpy32s", "mlx32", "compare"])
    ap.add_argument("--lanes", type=int, default=8)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    L = make_mission_lanes(a.lanes, True)
    p = params_from_bp(target_bp())
    N = a.lanes
    ref_path = os.path.join(HERE, "data", "teacher_ref.npz")

    if a.mode == "ref":
        from v5_deviation_ukf import DevUKF
        fs = [DevUKF(p) for _ in range(N)]
        for f in fs:
            f.record = True
        store = {}
        for k in range(T):
            if k in STEPS:
                for i in range(N):
                    e = entry_fields(fs[i])
                    for kk, vv in e.items():
                        key = "in_%s" % kk
                        if vv is None:
                            continue
                        store.setdefault(key, {})[(k, i)] = vv
                    store.setdefault("inp_q_meas", {})[(k, i)] = np.asarray(L["q_meas"][i, k], float)
                    store.setdefault("inp_omega", {})[(k, i)] = np.asarray(L["omega"][i, k], float)
                    store.setdefault("inp_sigma", {})[(k, i)] = float(L["sigma"][i, k])
                    store.setdefault("inp_dt", {})[(k, i)] = float(L["dt_arr"][i, k])
                    store.setdefault("inp_valid", {})[(k, i)] = bool(L["st_valid"][i, k])
            for i in range(N):
                fs[i].last = {}
                fs[i].step(bool(L["st_valid"][i, k]), L["q_meas"][i, k],
                           L["omega"][i, k], L["sigma"][i, k],
                           float(L["dt_arr"][i, k]))
            if k in STEPS:
                for i in range(N):
                    st = stage_np(fs[i])
                    for kk in STATE + QK + ("hard", "bias", "huber_w", "reset"):
                        v = st.get(kk)
                        if v is None:
                            continue
                        store.setdefault("ref_%s" % kk, {})[(k, i)] = np.asarray(v)
            if k % 500 == 0:
                print("[hb] ref step %d/%d" % (k, T), flush=True)
        # densify: shape (len(STEPS), N, ...)
        idx = {k: j for j, k in enumerate(STEPS)}
        out = {"steps": np.array(STEPS)}
        for key, d in store.items():
            k0, i0 = next(iter(d))
            sample = d[(k0, i0)]
            shape = np.shape(sample)
            arr = _blank((len(STEPS), N) + shape)
            for (k, i), v in d.items():
                arr[idx[k], i] = v
            out[key] = arr
        np.savez_compressed(ref_path, **out)
        print("DONE ref", ref_path, "keys", len(out), flush=True)
        return

    if a.mode in ("numpy32s", "mlx32"):
        z = np.load(ref_path)
        steps = z["steps"]
        out = {"steps": steps}
        if a.mode == "numpy32s":
            from v5_deviation_ukf32 import DevUKF32
            fs = [DevUKF32(p) for _ in range(N)]
            for j, k in enumerate(steps):
                for i in range(N):
                    e = {kk: z["in_%s" % kk][j, i] for kk in
                         ("q", "b", "bst", "P", "init", "coast", "streak",
                          "consistent", "prev")}
                    e["r"] = z["in_r"][j, i] if "in_r" in z.files else None
                    seed_np32(fs[i], e)
                    fs[i].last = {}
                    fs[i].step(bool(z["inp_valid"][j, i]), z["inp_q_meas"][j, i],
                               z["inp_omega"][j, i], z["inp_sigma"][j, i],
                               float(z["inp_dt"][j, i]))
                    st = stage_np(fs[i])
                    for kk in STATE + QK + ("hard", "bias", "huber_w", "reset"):
                        v = st.get(kk)
                        if v is None:
                            continue
                        out.setdefault("f32_%s" % kk, _blank(
                            (len(steps), N) + np.shape(v)))[j, i] = v
                if j % 50 == 0:
                    print("[hb] numpy32s %d/%d" % (j, len(steps)), flush=True)
        else:
            from v5_mlx import DevMLX
            d = DevMLX(p, mx.float32, mx.cpu)
            d.init(1)
            d.record = True
            for j, k in enumerate(steps):
                for i in range(N):
                    d.q = mx.array(np.asarray(z["in_q"][j, i], np.float32)[None])
                    d.b = mx.array(np.asarray(z["in_b"][j, i], np.float32)[None])
                    d.bst = mx.array(np.asarray(z["in_bst"][j, i], np.float32)[None])
                    d.Pmat = mx.array(np.asarray(z["in_P"][j, i], np.float32)[None])
                    d.initf = mx.array([bool(z["in_init"][j, i])])
                    d.r_diag = mx.array(np.asarray(
                        z["in_r"][j, i] if "in_r" in z.files else np.zeros(3),
                        np.float32)[None])
                    d.coast = mx.array([int(z["in_coast"][j, i])], dtype=mx.int32)
                    d.streak = mx.array([int(z["in_streak"][j, i])], dtype=mx.int32)
                    d.consistent = mx.array([int(z["in_consistent"][j, i])], dtype=mx.int32)
                    d.prev = mx.array(np.asarray(z["in_prev"][j, i], np.float32)[None])
                    d.last = {}
                    d.step(mx.array([bool(z["inp_valid"][j, i])]),
                           mx.array(z["inp_q_meas"][j, i][None], dtype=mx.float32),
                           mx.array(z["inp_omega"][j, i][None], dtype=mx.float32),
                           mx.array(np.array([z["inp_sigma"][j, i]]), dtype=mx.float32),
                           mx.array(np.array([z["inp_dt"][j, i]]), dtype=mx.float32))
                    vals = list(d.rec.values())
                    mx.eval(*vals)
                    rec = {kk: np.asarray(vv)[0] for kk, vv in d.rec.items()}
                    m = {"xs": rec.get("u_xs"), "z": rec.get("u_z"),
                         "zbar": rec.get("u_zbar"), "S0": rec.get("u_S0"),
                         "Pxz": rec.get("u_Pxz"), "K": rec.get("u_K"),
                         "P_upd": rec.get("u_P_post"), "q": np.asarray(d.q)[0],
                         "b": np.asarray(d.b)[0], "bst": np.asarray(d.bst)[0],
                         "P": np.asarray(d.Pmat)[0],
                         "hard": bool(np.asarray(rec.get("u_hard", False)).reshape(-1)[0]),
                         "bias": bool(np.asarray(rec.get("u_bias", False)).reshape(-1)[0]),
                         "huber_w": float(np.asarray(rec.get("u_w", 1.0)).reshape(-1)[0]),
                         "reset": bool(np.asarray(rec.get("u_reset", False)).reshape(-1)[0])}
                    for kk in STATE + QK + ("hard", "bias", "huber_w", "reset"):
                        v = m.get(kk)
                        if v is None:
                            continue
                        out.setdefault("f32_%s" % kk, _blank(
                            (len(steps), N) + np.shape(v)))[j, i] = v
                if j % 50 == 0:
                    print("[hb] mlx32 %d/%d" % (j, len(steps)), flush=True)
        np.savez_compressed(a.out, **out)
        print("DONE", a.mode, a.out, flush=True)
        return

    # ---- compare ----
    z = np.load(ref_path)
    steps = z["steps"]
    sigma_R = 9.542e-5
    # p0_* in the params are VARIANCES; the natural state scale is 1 sigma
    p0_att_s = float(np.sqrt(p["p0_att"]))
    p0_b = float(np.sqrt(p["p0_bias"])); p0_st = float(np.sqrt(p["p0_st"]))
    res = {}
    for tag in ("numpy32s", "mlx32"):
        path = os.path.join(HERE, "data", "teacher_%s.npz" % tag)
        w = np.load(path)
        per_step = []
        for j, k in enumerate(steps):
            rows = {}
            for i in range(N):
                if not bool(z["inp_valid"][j, i]):
                    continue
                if "ref_zbar" not in z.files:
                    continue
                ref = {kk: z["ref_%s" % kk][j, i] for kk in QK + STATE
                       if "ref_%s" % kk in z.files}
                if "zbar" not in ref:
                    continue
                got = {kk: w["f32_%s" % kk][j, i] for kk in QK + STATE
                       if "f32_%s" % kk in w.files}
                if "zbar" not in got:
                    continue
                if not np.all(np.isfinite(ref.get("zbar", [np.nan]))):
                    continue
                if not np.all(np.isfinite(got.get("zbar", [np.nan]))):
                    continue
                r = {}
                r["s3"] = float(np.max(np.linalg.norm(got["z"] - ref["z"], axis=-1))) / sigma_R
                dzr = ref["z"] - ref["z"][0]
                dzg = got["z"] - got["z"][0]
                r["dz"] = float(np.max(np.linalg.norm(dzg - dzr, axis=-1))) / sigma_R
                r["zbar"] = float(np.linalg.norm(got["zbar"] - ref["zbar"])) / sigma_R
                s0s = float(np.linalg.norm(ref["S0"]))
                r["S0"] = float(np.linalg.norm(got["S0"] - ref["S0"])) / max(s0s, 1e-300)
                pxzs = float(np.linalg.norm(ref["Pxz"]))
                r["Pxz"] = float(np.linalg.norm(got["Pxz"] - ref["Pxz"])) / max(pxzs, 1e-300)
                ks = float(np.linalg.norm(ref["K"]))
                r["K"] = float(np.linalg.norm(got["K"] - ref["K"])) / max(ks, 1e-300)
                pps = float(np.max(np.diag(ref["P_upd"])))
                r["P_post"] = float(np.linalg.norm(got["P_upd"] - ref["P_upd"])) / max(pps, 1e-300)
                # attitude error angle between the quaternions, / 1 sigma
                qa = np.asarray(got["q"], np.float64); qb = np.asarray(ref["q"], np.float64)
                qa = qa / np.linalg.norm(qa); qb = qb / np.linalg.norm(qb)
                vv = np.array([qa[3]*qb[0]-qa[0]*qb[3]-qa[1]*qb[2]+qa[2]*qb[1],
                               qa[3]*qb[1]+qa[0]*qb[2]-qa[1]*qb[3]-qa[2]*qb[0],
                               qa[3]*qb[2]-qa[0]*qb[1]+qa[1]*qb[0]-qa[2]*qb[3]])
                ww = abs(float(qa @ qb))
                r["q"] = float(2.0*np.arctan2(np.linalg.norm(vv), ww)) / p0_att_s
                r["b"] = float(np.linalg.norm(got["b"] - ref["b"])) / p0_b
                r["bst"] = float(np.linalg.norm(got["bst"] - ref["bst"])) / p0_st
                rows[i] = r
            if rows:
                per_step.append((int(k), rows))
        order = ("s3", "dz", "zbar", "S0", "Pxz", "K", "P_post", "q", "b", "bst")
        first = {}
        for q in order:
            hit = None
            for k, rows in per_step:
                for i in range(N):
                    if i in rows and rows[i][q] > 10.0 * EPS32:
                        hit = (k, i, rows[i][q])
                        break
                if hit:
                    break
            first[q] = hit
        sample = {}
        for k, rows in per_step:
            if k in (150, 160, 300):
                sample[str(k)] = {q: {i: rows[i][q] for i in rows} for q in order}
        res[tag] = {"first_over_10eps": first, "sample": sample,
                    "eps": EPS32, "sigma_R": sigma_R,
                    "p0_att_sigma": p0_att_s, "p0_bias_sigma": p0_b,
                    "p0_st_sigma": p0_st}
        print("==", tag, "first over 10 eps:", json.dumps(first, indent=1), flush=True)
        if "150" in sample:
            jj = list(steps).index(150)
            for i in (0, 1):
                ref = {kk: z["ref_%s" % kk][jj, i] for kk in QK + STATE
                       if "ref_%s" % kk in z.files}
                got = {kk: w["f32_%s" % kk][jj, i] for kk in QK + STATE
                       if "f32_%s" % kk in w.files}
                if "z" in ref and "z" in got:
                    s3 = float(np.max(np.linalg.norm(got["z"] - ref["z"], axis=-1)))
                    dzr = ref["z"] - ref["z"][0]; dzg = got["z"] - got["z"][0]
                    dz = float(np.max(np.linalg.norm(dzg - dzr, axis=-1)))
                    print("   raw step150 lane%d: max|dz_i|=%.3e (%.2f eps)  max|d(z_i-z_0)|=%.3e (%.2f eps)"
                          % (i, s3, s3 / (EPS32 * sigma_R), dz, dz / (EPS32 * sigma_R)),
                          flush=True)
            print("   at step 150 (lane 0..):",
                  {q: [round(sample["150"][q].get(i, float("nan")), 6) for i in range(N)] for q in order},
                  flush=True)
    json.dump(res, open(os.path.join(HERE, "v5_teacher.json"), "w"), indent=1)
    print("DONE compare v5_teacher.json", flush=True)


if __name__ == "__main__":
    main()