#!/usr/bin/env python3
"""Step 3: early drift, late covariance growth, signed teacher error, injection.

3a  q / gyro-bias / tracker-bias error vs time (ALL32 vs ALL64), 0-3000, and
    the projection of the attitude error on the gyro-bias direction.
3b  per-block trace ratio and PD margin vs time (0-12000), with coast/gate/
    reset event counts.
3c  teacher-forced signed mean vs RMS of the per-step error (P_post blocks,
    K, zbar, dx) over the sampled steps 150-3000.
3d  fp64 injection tests: constant/white zbar 5e-8, +1e-6 P_post, +1e-6 K.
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

import mlx.core  # noqa: F401,E402
from target_config import target_bp  # noqa: E402
from mission_lanes import make_mission_lanes  # noqa: E402
from qraukf_port import params_from_bp  # noqa: E402
import v5_ablation as A  # noqa: E402


def qrot(qa, qb):
    qa = np.asarray(qa, float); qb = np.asarray(qb, float)
    qa = qa / np.linalg.norm(qa); qb = qb / np.linalg.norm(qb)
    # qa (x) conj(qb)
    w = np.array([-qa[3]*qb[0] + qa[0]*qb[3] - qa[1]*qb[2] + qa[2]*qb[1],
                  -qa[3]*qb[1] + qa[0]*qb[2] + qa[1]*qb[3] - qa[2]*qb[0],
                  -qa[3]*qb[2] - qa[0]*qb[1] + qa[1]*qb[0] + qa[2]*qb[3]])
    ww = qa @ qb
    if ww < 0:
        w = -w; ww = -ww
    return 2.0 * np.arctan2(np.linalg.norm(w), ww) * w / max(np.linalg.norm(w), 1e-30)


def run_states(flags, T, L, p, N=8):
    fs = [A.AblUKF(p, flags) for _ in range(N)]
    q = np.zeros((T, N, 4)); b = np.zeros((T, N, 3)); bst = np.zeros((T, N, 3))
    P = np.zeros((T, N, 9, 9))
    flags_ev = np.zeros((T, N, 4), np.int8)  # hard, reset, bias, coast
    for k in range(T):
        for i in range(N):
            f = fs[i]
            h = bool(f.last.get("hard", False)); r = bool(f.last.get("reset", False))
            bi = bool(f.last.get("bias", False))
            f.step(bool(L["st_valid"][i, k]), L["q_meas"][i, k], L["omega"][i, k],
                   L["sigma"][i, k], float(L["dt_arr"][i, k]))
            flags_ev[k, i] = [h, r, bi, 1 if (f.init and not L["st_valid"][i, k]) else 0]
            q[k, i] = f.q; b[k, i] = f.b; bst[k, i] = f.bst; P[k, i] = f.Pmat
        if k % 1000 == 0:
            print("[hb] states %d/%d" % (k, T), flush=True)
    return {"q": q, "b": b, "bst": bst, "P": P, "ev": flags_ev}


def part_3a(L, p):
    T = 3000
    F64 = set(A.STAGES); F32 = set()
    s64 = run_states(F64, T, L, p); s32 = run_states(F32, T, L, p)
    inits = [int(np.flatnonzero(L["st_valid"][i])[0]) for i in range(8)]
    out = {"T": T, "per_lane": {}}
    for i in range(8):
        k0 = inits[i]
        eq = np.array([np.linalg.norm(qrot(s32["q"][k, i], s64["q"][k, i])) for k in range(k0, T)])
        eb = np.linalg.norm(s32["b"][k0:, i] - s64["b"][k0:, i], axis=-1)
        es = np.linalg.norm(s32["bst"][k0:, i] - s64["bst"][k0:, i], axis=-1)
        # projection on the integrated bias error: e_q vs b_err (rad)
        berr = s32["b"][k0:, i] - s64["b"][k0:, i]
        tab = np.einsum("kj,kj->k", np.array([qrot(s32["q"][k, i], s64["q"][k, i])
                                              for k in range(k0, T)]), berr)
        cos = np.abs(tab) / np.maximum(eq * eb, 1e-30)
        def first(arr, th):
            idx = np.flatnonzero(arr > th)
            return int(k0 + idx[0]) if idx.size else -1
        out["per_lane"][str(i)] = {
            "q_max_rad": float(eq.max()), "b_max": float(eb.max()),
            "bst_max": float(es.max()),
            "q_first_1e-8": first(eq, 1e-8), "b_first_1e-9": first(eb, 1e-9),
            "bst_first_1e-9": first(es, 1e-9),
            "q_first_10pct_max": first(eq, 0.1 * eq.max()),
            "b_first_10pct_max": first(eb, 0.1 * eb.max()),
            "bst_first_10pct_max": first(es, 0.1 * es.max()),
            "q_at_init": float(eq[0]), "b_at_init": float(eb[0]),
            "bst_at_init": float(es[0]),
            "cos_q_vs_berr_median": float(np.median(cos)),
            "eq_at_1000": float(np.linalg.norm(qrot(s32["q"][k0 + 1000, i],
                                                    s64["q"][k0 + 1000, i]))),
            "eb_at_1000": float(np.linalg.norm(berr[1000])),
        }
    out["median"] = {k: float(np.median([v[k] for v in out["per_lane"].values()]))
                     for k in ("q_first_10pct_max", "b_first_10pct_max",
                               "bst_first_10pct_max", "cos_q_vs_berr_median",
                               "q_max_rad", "b_max", "bst_max",
                               "q_at_init", "b_at_init", "bst_at_init")}
    json.dump(out, open(os.path.join(HERE, "v5_step3a.json"), "w"), indent=1)
    print("3a median", json.dumps(out["median"]), flush=True)
    return out


def part_3b(L, p):
    T = 12000; stride = 100
    F64 = set(A.STAGES); F32 = set()
    s64 = run_states(F64, T, L, p); s32 = run_states(F32, T, L, p)
    ks = list(range(0, T, stride))
    blocks = {"att": (0, 3), "bias": (3, 6), "st": (6, 9)}
    rows = []
    for k in ks:
        row = {"k": k, "trace_ratio": {}, "pd_margin": {}}
        for name, (a, b_) in blocks.items():
            tr32 = np.array([np.trace(s32["P"][k, i, a:b_, a:b_]) for i in range(8)])
            tr64 = np.array([np.trace(s64["P"][k, i, a:b_, a:b_]) for i in range(8)])
            row["trace_ratio"][name] = (tr32 / tr64).tolist()
        for tag, s in (("f32", s32), ("f64", s64)):
            pm = []
            for i in range(8):
                P = s["P"][k, i]
                ev = np.linalg.eigvalsh(0.5 * (P + P.T))
                pm.append(float(ev.min() / max(np.trace(P), 1e-300)))
            row["pd_margin"][tag] = pm
        # events in the previous stride window
        lo = max(0, k - stride)
        ev = s32["ev"][lo:k + 1].sum(axis=0)
        row["events_f32"] = {"hard": int(ev[:, 0].sum()), "reset": int(ev[:, 1].sum()),
                             "bias": int(ev[:, 2].sum()), "coast": int(ev[:, 3].sum())}
        rows.append(row)
    out = {"T": T, "stride": stride, "rows": rows}
    json.dump(out, open(os.path.join(HERE, "v5_step3b.json"), "w"), indent=1)
    # print the attitude-block trace ratio at a few steps and the PD margins
    for r in rows:
        if r["k"] in (0, 1000, 3000, 4000, 5000, 6000, 7000, 8000, 9000, 10000, 11000):
            print("k %5d att %.3f bias %.3f st %.3f  pd f32 %.2e f64 %.2e  ev %s"
                  % (r["k"], np.median(r["trace_ratio"]["att"]),
                     np.median(r["trace_ratio"]["bias"]),
                     np.median(r["trace_ratio"]["st"]),
                     np.median(r["pd_margin"]["f32"]),
                     np.median(r["pd_margin"]["f64"]),
                     r["events_f32"]), flush=True)
    return out


def part_3c(L, p):
    z = np.load(os.path.join(HERE, "data", "teacher_ref.npz"))
    steps = list(z["steps"]); N = 8
    blocks = {"att": (0, 3), "bias": (3, 6), "st": (6, 9)}
    res = {}
    for tag in ("numpy32s", "mlx32"):
        w = np.load(os.path.join(HERE, "data", "teacher_%s.npz" % tag))
        acc = {"P_%s" % b: [] for b in blocks}
        acc.update({"K": [], "zbar": [], "dx": []})
        for j, k in enumerate(steps):
            if k < 150:
                continue
            for i in range(N):
                if not np.all(np.isfinite(z["ref_zbar"][j, i])):
                    continue
                P = w["f32_P_upd"][j, i] - z["ref_P_upd"][j, i]
                for b, (a0, a1) in blocks.items():
                    acc["P_%s" % b].append(P[a0:a1, a0:a1])
                acc["K"].append(w["f32_K"][j, i] - z["ref_K"][j, i])
                acc["zbar"].append(w["f32_zbar"][j, i] - z["ref_zbar"][j, i])
                dx = -(w["f32_K"][j, i] @ w["f32_zbar"][j, i]) + \
                     (z["ref_K"][j, i] @ z["ref_zbar"][j, i])
                acc["dx"].append(dx)
        row = {}
        for key, vals in acc.items():
            if not vals:
                continue
            arr = np.asarray(vals, float)
            mean = arr.mean(axis=0)
            rms = np.sqrt((arr ** 2).mean(axis=0))
            row[key] = {"mean_norm": float(np.linalg.norm(mean)),
                        "rms_norm": float(np.linalg.norm(rms)),
                        "bias_fraction": float(np.linalg.norm(mean) /
                                               max(np.linalg.norm(rms), 1e-300)),
                        "n": int(arr.shape[0])}
        res[tag] = row
    json.dump(res, open(os.path.join(HERE, "v5_step3c.json"), "w"), indent=1)
    print("3c", json.dumps(res, indent=1), flush=True)
    return res


class InjUKF:
    """fp64 DevUKF with one diagnostic injection in _update."""

    def __init__(self, p, mode, seed):
        from v5_deviation_ukf import DevUKF
        from qraukf_port import N as NN
        self.N = NN
        self.f = DevUKF(p)
        self.mode = mode
        self.rng = np.random.default_rng(seed)

    def step(self, qv, qm, om, sg, dt):
        f = self.f
        if not f.init:
            return f.step(qv, qm, om, sg, dt)
        if not qv:
            return f.step(qv, qm, om, sg, dt)
        N = self.N
        from qraukf_port import (qmul, qconj, qnorm, q_from_rotvec, q_to_rotvec)
        xs, L = f._sigma()
        zs = f._z(qm, xs)
        zbar = (f.wM[:, None] * zs).sum(axis=0)
        S0 = np.zeros((3, 3)); Pxz = np.zeros((N, 3))
        for i in range(2 * N + 1):
            dz = zs[i] - zbar
            S0 += f.wC[i] * np.outer(dz, dz)
            Pxz += f.wC[i] * np.outer(xs[i] - xs[0], dz)
        R0 = np.diag(f.r_diag); S = S0 + R0
        zb = zbar.copy()
        if self.mode == "zbar_const":
            zb = zb + 5e-8
        elif self.mode == "zbar_noise":
            zb = zb + self.rng.normal(0.0, 5e-8, 3)
        nis = float(zb @ np.linalg.solve(S, zb))
        if nis > f.gate * f.gate:
            f.streak += 1; f.n_rejects += 1
            mag = float(np.linalg.norm(zb)); pn = float(np.linalg.norm(f.prev_reject))
            agree_tol = f.reset_c_tol * max(mag, pn)
            agrees = (f.streak > 1) and (float(np.linalg.norm(zb - f.prev_reject)) < agree_tol)
            f.consistent = f.consistent + 1 if agrees else 0
            f.prev_reject = zb.copy(); f.last["hard"] = True
            if (f.streak > f.reset_after or
                    (f.reset_c_after > 0 and f.consistent >= f.reset_c_after)):
                f.q = qnorm(qm); f.b = np.zeros(3); f.bst = np.zeros(3)
                f.Pmat = np.zeros((N, N)); f.Pmat[0:3, 0:3] = f.p0_att * np.eye(3)
                f.Pmat[3:6, 3:6] = f.p0_bias * np.eye(3)
                f.Pmat[6:9, 6:9] = f.p0_st * np.eye(3)
                f.r_diag = np.full(3, sg * sg); f.streak = 0; f.consistent = 0
                f.prev_reject = np.zeros(3); f.n_resets += 1; f.last["reset"] = True
            f._predict(om, dt)
            return f.q
        f.streak = 0; f.consistent = 0; f.prev_reject = np.zeros(3)
        w = 1.0
        if f.huber > 0 and nis > f.huber * f.huber:
            w = max(min(f.huber / np.sqrt(nis), 1.0), 1e-6)
        Seff = S0 + R0 / (w * w)
        K = Pxz @ np.linalg.inv(Seff)
        if self.mode == "k_scale":
            K = K * (1.0 + 1e-6)
        dx = -K @ zb
        bias_gated = bool(f.gate_bias > 0 and nis > f.gate_bias * f.gate_bias)
        if bias_gated:
            dx[3:6] = 0.0
        f.q = qnorm(qmul(f.q, q_from_rotvec(dx[0:3])))
        f.b = f.b + dx[3:6]; f.bst = f.bst + dx[6:9]
        Pn = f.Pmat - K @ Seff @ K.T
        if self.mode == "p_scale":
            Pn = Pn * (1.0 + 1e-6)
        f.Pmat = 0.5 * (Pn + Pn.T)
        f.last = {"K": K.copy(), "zbar": zb.copy(), "hard": False,
                  "bias_gated": bias_gated, "huber_w": w, "reset": False}
        f._predict(om, dt)
        return f.q


def part_3d(L, p):
    from phase2_mlx import dtheta_rel_deg
    T = 3000; N = 8
    F64 = set(A.STAGES)
    q64 = A.run(F64, T, N, L, p)
    out = {}
    for mode in ("zbar_const", "zbar_noise", "p_scale", "k_scale"):
        fs = [InjUKF(p, mode, 1000 + i) for i in range(N)]
        q = np.zeros((T, N, 4))
        for k in range(T):
            for i in range(N):
                fs[i].step(bool(L["st_valid"][i, k]), L["q_meas"][i, k],
                           L["omega"][i, k], L["sigma"][i, k],
                           float(L["dt_arr"][i, k]))
            q[k] = [f.f.q for f in fs]
        d = dtheta_rel_deg(q, q64)
        m = np.zeros((T, N), bool)
        for i in range(N):
            m[int(np.flatnonzero(L["st_valid"][i])[0]):, i] = True
        dv = d[m]
        out[mode] = {"max_deg": float(np.nanmax(dv)),
                     "rms_deg": float(np.sqrt(np.nanmean(dv ** 2))),
                     "q_at_3000_max_deg": float(np.max(d[-1]))}
        print("3d", mode, out[mode], flush=True)
    json.dump(out, open(os.path.join(HERE, "v5_step3d.json"), "w"), indent=1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="all", choices=["3a", "3b", "3c", "3d", "all"])
    a = ap.parse_args()
    L = make_mission_lanes(8, True)
    p = params_from_bp(target_bp())
    if a.part in ("3a", "all"):
        part_3a(L, p)
    if a.part in ("3b", "all"):
        part_3b(L, p)
    if a.part in ("3c", "all"):
        part_3c(L, p)
    if a.part in ("3d", "all"):
        part_3d(L, p)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()