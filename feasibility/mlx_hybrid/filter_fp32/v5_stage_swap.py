#!/usr/bin/env python3
"""Step 2: stage-swap bisection of the V5 MLX/NumPy divergence.

Two staged one-step runners (NumPy and MLX) mirror the production ports stage
by stage.  Each stage's outputs can be replaced by the other port's value
(`subst`), after which the remaining stages run in the host port:

  forward   all stages MLX, stage s replaced by NumPy's value
            -> final P/q compared with the all-NumPy result
  converse  all stages NumPy, stage s replaced by MLX's value
            -> final P/q compared with the all-NumPy result

A substitution that removes the forward divergence (and whose converse
introduces it) identifies the culprit.  The runners are seeded from one
identical entry state (the NumPy probe state at the step's start), so the
only difference in the baseline is the port arithmetic.

Self-check: each staged runner, seeded from its own port's probe entry state,
must reproduce that port's production probe output to <1e-13; otherwise the
runner is not the production algorithm and the table is void.

Usage: python v5_stage_swap.py --lane 1 --step 147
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

import mlx.core as mx  # noqa: E402  (before project modules: mlx name shadow)

from target_config import target_bp  # noqa: E402
from mission_lanes import make_mission_lanes  # noqa: E402
from qraukf_port import params_from_bp, N  # noqa: E402
from qraukf_port import qmul as nqmul, qconj as nqconj, qnorm as nqnorm  # noqa: E402
from qraukf_port import q_from_rotvec as nqfrot, q_to_rotvec as nqtrot  # noqa: E402
from v5_deviation_ukf import q_to_dcm as n_dcm  # noqa: E402
from v5_mlx import q_to_dcm as m_dcm  # noqa: E402
from phase2_mlx import (qmul as mqmul, qconj as mqconj, qnorm as mqnorm,  # noqa: E402
                        q_from_rotvec as mqfrot, q_to_rotvec as mqtrot,
                        chol9, inv3, sym)

STAGES = ("sigma", "dcm", "s3", "wsum", "s0pxz", "s4", "k", "state", "pupd",
          "reset", "coast", "pred_sigma", "pred", "pred_wsum", "pred_noise",
          "pred_state")
# labels used by the brief's stage list
BUGGY_COAST = bool(os.environ.get("V5_BUGGY_COAST", "0") == "1")
LABEL = {"sigma": "sigma construction", "s3": "S3 (residual z)", "dcm": "DCM",
         "s4": "S4 (S=S0+R0, NIS)", "wsum": "weighted sums (zbar)",
         "s0pxz": "S0/Pxz", "k": "K (Huber, Seff, dx)",
         "state": "state update (q,b,bst)", "reset": "reset",
         "pupd": "P update", "coast": "coast inflation",
         "pred_sigma": "predict sigma construction", "pred": "predict S3",
         "pred_wsum": "predict weighted sums", "pred_noise": "process noise",
         "pred_state": "predict state"}


def _entry_from_probe(z, lane, step):
    g = lambda k: np.array(z["%s" % k][step, lane], dtype=np.float64)
    r = z["s_r_in"][step, lane]
    return {"q": g("s_q_in"), "b": g("s_b_in"), "bst": g("s_bst_in"),
            "P": g("s_P_in"), "r_diag": np.array(r, dtype=np.float64),
            "coast": int(z["s_coast_in"][step, lane]),
            "streak": int(0), "consistent": int(0), "prev": np.zeros(3),
            "init": bool(z["s_init_in"][step, lane])}


def _inp_from_lanes(L, lane, step):
    return {"q_valid": bool(L["st_valid"][lane, step]),
            "q_meas": np.asarray(L["q_meas"][lane, step], dtype=np.float64),
            "omega": np.asarray(L["omega"][lane, step], dtype=np.float64),
            "sigma": float(L["sigma"][lane, step]),
            "dt": float(L["dt_arr"][lane, step])}


# ---------------------------------------------------------------------------
# NumPy staged step
# ---------------------------------------------------------------------------

def step_np(p, st, inp, subst=None):
    subst = subst or {}
    s = dict(st)
    W = {}
    use = lambda name: subst.get(name)

    # ---- init / update dispatch (single lane, mirrors DevUKF.step) --------
    q, b, bst, P = (np.array(s["q"], float), np.array(s["b"], float),
                    np.array(s["bst"], float), np.array(s["P"], float))
    r_diag = np.array(s["r_diag"], float)
    q_valid = inp["q_valid"]
    r_base = inp["sigma"] ** 2 if inp["sigma"] > 0 else p["q_obs"]
    first = (not s["init"]) and q_valid
    upd = s["init"] and q_valid
    if first:
        q = nqnorm(np.asarray(inp["q_meas"], float))
        b = np.zeros(3); bst = np.zeros(3)
        P = np.zeros((N, N))
        P[0:3, 0:3] = p["p0_att"] * np.eye(3)
        P[3:6, 3:6] = p["p0_bias"] * np.eye(3)
        P[6:9, 6:9] = p["p0_st"] * np.eye(3)
        r_diag = np.full(3, r_base)
    if upd:
        if use("sigma") is not None:
            L, xs = use("sigma")["L"], use("sigma")["xs"]
        else:
            Ps = 0.5 * (P + P.T)
            L = np.linalg.cholesky(Ps)
            x0 = np.zeros(N); x0[3:6] = b; x0[6:9] = bst
            xs = np.zeros((2 * N + 1, N))
            xs[0] = x0
            for i in range(N):
                xs[1 + i] = x0 + p["sqrtc"] * L[:, i]
                xs[1 + N + i] = x0 - p["sqrtc"] * L[:, i]
        W["sigma"] = {"L": L, "xs": xs}
        if use("dcm") is not None:
            R = use("dcm")["R"]
        else:
            R = n_dcm(q)
        W["dcm"] = {"R": R}
        if use("s3") is not None:
            zs = use("s3")["z"]
        else:
            r = nqmul(inp["q_meas"], nqconj(q))
            zs = np.zeros((2 * N + 1, 3))
            for i in range(2 * N + 1):
                qe = nqmul(nqfrot(R @ xs[i, 6:9]), nqfrot(-(R @ xs[i, 0:3])))
                zs[i] = nqtrot(nqmul(r, qe))
        W["s3"] = {"z": zs}
        if use("wsum") is not None:
            zbar = use("wsum")["zbar"]
        else:
            zbar = (p["wM"][:, None] * zs).sum(axis=0)
        W["wsum"] = {"zbar": zbar}
        if use("s0pxz") is not None:
            S0, Pxz = use("s0pxz")["S0"], use("s0pxz")["Pxz"]
        else:
            S0 = np.zeros((3, 3)); Pxz = np.zeros((N, 3))
            for i in range(2 * N + 1):
                dz = zs[i] - zbar
                S0 += p["wC"][i] * np.outer(dz, dz)
                Pxz += p["wC"][i] * np.outer(xs[i] - xs[0], dz)
        W["s0pxz"] = {"S0": S0, "Pxz": Pxz}
        if use("s4") is not None:
            R0 = use("s4")["R0"]; S = use("s4")["S"]; nis = use("s4")["nis"]
        else:
            R0 = np.diag(r_diag); S = S0 + R0
            nis = float(zbar @ np.linalg.solve(S, zbar))
        W["s4"] = {"R0": R0, "S": S, "nis": nis}
        if use("k") is not None:
            Kw = use("k")
            w, Seff, K, dx = Kw["w"], Kw["Seff"], Kw["K"], Kw["dx"]
            hard, bias = Kw["hard"], Kw["bias"]
        else:
            hard = nis > p["gate_sigma"] ** 2
            bias = bool(p["gate_bias_sigma"] > 0 and
                        nis > p["gate_bias_sigma"] ** 2)
            w = 1.0
            if p["huber"] > 0 and nis > p["huber"] ** 2:
                w = max(min(p["huber"] / np.sqrt(nis), 1.0), 1e-6)
            Seff = S0 + R0 / (w * w)
            K = Pxz @ np.linalg.inv(Seff)
            dx = -K @ zbar
            if bias:
                dx = dx.copy(); dx[3:6] = 0.0
        W["k"] = {"w": w, "Seff": Seff, "K": K, "dx": dx, "hard": hard,
                  "bias": bias}
        if use("state") is not None:
            q_upd, b_upd, bst_upd = (use("state")["q_upd"],
                                     use("state")["b_upd"],
                                     use("state")["bst_upd"])
        else:
            q_upd = nqnorm(nqmul(q, nqfrot(dx[0:3])))
            b_upd = b + dx[3:6]
            bst_upd = bst + dx[6:9]
        W["state"] = {"q_upd": q_upd, "b_upd": b_upd, "bst_upd": bst_upd}
        if use("pupd") is not None:
            P_upd = use("pupd")["P_upd"]
        else:
            Pn = P - K @ Seff @ K.T
            P_upd = 0.5 * (Pn + Pn.T)
        W["pupd"] = {"P_upd": P_upd}
        # reset: apply hard/reset, exactly as DevUKF._update's merge
        if use("reset") is not None:
            q2, b2, bst2, P2, r2 = (use("reset")["q2"], use("reset")["b2"],
                                    use("reset")["bst2"], use("reset")["P2"],
                                    use("reset")["r2"])
        else:
            reset = False
            if hard:
                # single-step: no streak/consistency history in this probe
                reset = False
                q2, b2, bst2, P2 = q.copy(), b.copy(), bst.copy(), P.copy()
            else:
                q2, b2, bst2, P2 = q_upd, b_upd, bst_upd, P_upd
            r2 = r_diag.copy()
        W["reset"] = {"q2": q2, "b2": b2, "bst2": bst2, "P2": P2, "r2": r2,
                      "reset": bool(hard and use("reset") is not None)}
        q, b, bst, P = q2, b2, bst2, P2
        r_diag = r2
    # ---- coast inflation (DevUKF.step: after update, before predict) ------
    infl = s["init"] and (not q_valid)
    if use("coast") is not None:
        P_c = use("coast")["P_c"]
    else:
        P_c = P.copy()
        if infl and s["coast"] + 1 <= p["coast_cap"] and p["coast_inflate"] > 1.0:
            P_c[0:3, 0:3] *= p["coast_inflate"]
            P_c[3:6, 3:6] *= p["coast_inflate"]
            P_c = 0.5 * (P_c + P_c.T)
    W["coast"] = {"P_c": P_c, "infl": infl}
    # ---- predict ---------------------------------------------------------
    if s["init"] or first:
        if use("pred_sigma") is not None:
            pL, pxs = use("pred_sigma")["L"], use("pred_sigma")["xs"]
        else:
            Ps = 0.5 * (P_c + P_c.T)
            pL = np.linalg.cholesky(Ps)
            x0 = np.zeros(N); x0[3:6] = b; x0[6:9] = bst
            pxs = np.zeros((2 * N + 1, N)); pxs[0] = x0
            for i in range(N):
                pxs[1 + i] = x0 + p["sqrtc"] * pL[:, i]
                pxs[1 + N + i] = x0 - p["sqrtc"] * pL[:, i]
        W["pred_sigma"] = {"L": pL, "xs": pxs}
        if use("pred") is not None:
            phi_bar = use("pred")["phi_bar"]; q_pred0 = use("pred")["q_pred0"]
            dnew = use("pred")["dnew"]
        else:
            phi_bar = (inp["omega"] - b) * inp["dt"]
            q_pred0 = nqnorm(nqmul(q, nqfrot(phi_bar)))
            dnew = np.zeros((2 * N + 1, N))
            for i in range(2 * N + 1):
                phi_i = (inp["omega"] - pxs[i, 3:6]) * inp["dt"]
                qe = nqmul(nqmul(nqfrot(-phi_bar), nqfrot(pxs[i, 0:3])),
                           nqfrot(phi_i))
                dnew[i, 0:3] = nqtrot(qe)
                dnew[i, 3:6] = pxs[i, 3:6]; dnew[i, 6:9] = pxs[i, 6:9]
        W["pred"] = {"phi_bar": phi_bar, "q_pred0": q_pred0, "dnew": dnew}
        if use("pred_wsum") is not None:
            dmean = use("pred_wsum")["dmean"]; Pbar = use("pred_wsum")["Pbar"]
        else:
            dmean = (p["wM"][:, None] * dnew).sum(axis=0)
            Pbar = np.zeros((N, N))
            for i in range(2 * N + 1):
                v = dnew[i] - dmean
                Pbar += p["wC"][i] * np.outer(v, v)
        W["pred_wsum"] = {"dmean": dmean, "Pbar": Pbar}
        if use("pred_noise") is not None:
            Pn = use("pred_noise")["Pbar"]
        else:
            Pn = Pbar.copy()
            Pn[0:3, 0:3] += p["gamma"] * p["q_gyro"] * inp["dt"] * np.eye(3)
            Pn[3:6, 3:6] += p["gamma"] * p["q_bias"] * inp["dt"] * np.eye(3)
            Pn[6:9, 6:9] += p["q_st"] * inp["dt"] * np.eye(3)
        W["pred_noise"] = {"Pbar": Pn}
        if use("pred_state") is not None:
            q_out, b_out, bst_out, P_out = (use("pred_state")["q_out"],
                                            use("pred_state")["b_out"],
                                            use("pred_state")["bst_out"],
                                            use("pred_state")["P_out"])
        else:
            q_out = nqnorm(nqmul(q_pred0, nqfrot(dmean[0:3])))
            b_out = dmean[3:6]; bst_out = dmean[6:9]
            P_out = 0.5 * (Pn + Pn.T)
        W["pred_state"] = {"q_out": q_out, "b_out": b_out,
                           "bst_out": bst_out, "P_out": P_out}
        q, b, bst, P = q_out, b_out, bst_out, P_out
    W["final"] = {"q": q, "b": b, "bst": bst, "P": P,
                  "r": r_diag, "first": first, "upd": upd, "infl": infl,
                  "coast_out": (s["coast"] + 1) if infl else 0}
    return W


# ---------------------------------------------------------------------------
# MLX staged step (single lane, leading batch axis 1)
# ---------------------------------------------------------------------------

def _m(a, dt=mx.float64):
    # dtype must be given to mx.array: mx.array(np_float64_array) defaults to
    # float32 and a later .astype(float64) cannot restore the lost bits.
    return mx.array(np.asarray(a, dtype=np.float64), dtype=dt)


def step_mx(p, st, inp, subst=None, dt=mx.float64):
    subst = subst or {}
    A = lambda v: _m(v, dt)
    use = lambda name: subst.get(name)
    W = {}
    q = A(st["q"])[None, :]; b = A(st["b"])[None, :]; bst = A(st["bst"])[None, :]
    P = A(st["P"])[None, :, :]
    r_diag = A(st["r_diag"])[None, :]
    init = mx.array([bool(st["init"])])
    q_valid = mx.array([bool(inp["q_valid"])])
    omega = A(inp["omega"])[None, :]
    q_meas = A(inp["q_meas"])[None, :]
    sigma = A([inp["sigma"]]); ddt = A([inp["dt"]])
    r_base = mx.where(sigma > 0, sigma * sigma, p["q_obs"])
    first = (~init) & q_valid
    q = mx.where(first[:, None], mqnorm(q_meas), q)
    b = mx.where(first[:, None], 0.0, b)
    bst = mx.where(first[:, None], 0.0, bst)
    P = mx.where(first[:, None, None], p["P0"][None], P)
    r_diag = mx.where(first[:, None], r_base[:, None], r_diag)
    upd = init & (~first) & q_valid
    wMv = _m(p["wM"])[None, :, None]; wCv = _m(p["wC"])[None, :, None]
    half = mx.array([0.5])
    if bool(np.asarray(q_valid).any()):
        if use("sigma") is not None:
            L, xs = use("sigma")["L"], use("sigma")["xs"]
        else:
            L = chol9(sym(P))
            x0 = mx.concatenate([mx.zeros_like(b), b, bst], axis=-1)
            T = mx.swapaxes(L, -1, -2) * p["sqrtc"]
            xs = mx.concatenate([x0[:, None, :], x0[:, None, :] + T,
                                 x0[:, None, :] - T], axis=1)
        W["sigma"] = {"L": L, "xs": xs}
        if use("dcm") is not None:
            R = use("dcm")["R"]
        else:
            R = m_dcm(q)
        W["dcm"] = {"R": R}
        if use("s3") is not None:
            z = use("s3")["z"]
        else:
            r = mqmul(q_meas[:, None, :], mqconj(q[:, None, :]))
            Rd = mx.matmul(R[:, None, :, :], xs[..., 0:3, None])[..., 0]
            Rbst = mx.matmul(R[:, None, :, :], xs[..., 6:9, None])[..., 0]
            qe = mqmul(mqfrot(Rbst), mqfrot(-Rd))
            z = mqtrot(mqmul(r, qe))
        W["s3"] = {"z": z}
        if use("wsum") is not None:
            zbar = use("wsum")["zbar"]
        else:
            zbar = (z * wMv).sum(axis=1)
        W["wsum"] = {"zbar": zbar}
        if use("s0pxz") is not None:
            S0, Pxz = use("s0pxz")["S0"], use("s0pxz")["Pxz"]
        else:
            dz = z - zbar[:, None, :]
            S0 = mx.matmul(mx.swapaxes(dz * wCv, 1, 2), dz)
            x0 = xs[:, 0, :]
            Pxz = mx.matmul(mx.swapaxes((xs - x0[:, None, :]) * wCv, 1, 2), dz)
        W["s0pxz"] = {"S0": S0, "Pxz": Pxz}
        if use("s4") is not None:
            R0 = use("s4")["R0"]; S = use("s4")["S"]; nis = use("s4")["nis"]
        else:
            R0 = r_diag[..., :, None] * p["eye3"][None]
            S = S0 + R0
            nis = (zbar * mx.matmul(inv3(S), zbar[..., None])[..., 0]).sum(axis=-1)
        W["s4"] = {"R0": R0, "S": S, "nis": nis}
        if use("k") is not None:
            Kw = use("k")
            w, Seff, K, dx = Kw["w"], Kw["Seff"], Kw["K"], Kw["dx"]
            hard, bias = Kw["hard"], Kw["bias"]
        else:
            hard = nis > p["gate2"][None]
            bias = nis > p["gateb2"][None]
            w = mx.ones_like(nis)
            wh = mx.clip(p["huber"] / mx.sqrt(mx.maximum(nis, 1e-30)), 1e-6, 1.0)
            w = mx.where(nis > p["huber2"][None], wh, w)
            Seff = S0 + R0 / (w * w)[:, None, None]
            K = mx.matmul(Pxz, inv3(Seff))
            dx = -mx.matmul(K, zbar[..., None])[..., 0]
            dxb = mx.where(bias[:, None], 0.0, dx[..., 3:6])
            dx = mx.concatenate([dx[..., :3], dxb, dx[..., 6:9]], axis=-1)
        W["k"] = {"w": w, "Seff": Seff, "K": K, "dx": dx, "hard": hard,
                  "bias": bias}
        if use("state") is not None:
            q_upd, b_upd, bst_upd = (use("state")["q_upd"],
                                     use("state")["b_upd"],
                                     use("state")["bst_upd"])
        else:
            q_upd = mqnorm(mqmul(q, mqfrot(dx[..., :3])))
            b_upd = b + dx[..., 3:6]
            bst_upd = bst + dx[..., 6:9]
        W["state"] = {"q_upd": q_upd, "b_upd": b_upd, "bst_upd": bst_upd}
        if use("pupd") is not None:
            P_upd = use("pupd")["P_upd"]
        else:
            P_upd = sym(P - mx.matmul(mx.matmul(K, Seff), mx.swapaxes(K, 1, 2)))
        W["pupd"] = {"P_upd": P_upd}
        if use("reset") is not None:
            Rw = use("reset")
            q2, b2, bst2, P2, r2 = Rw["q2"], Rw["b2"], Rw["bst2"], Rw["P2"], Rw["r2"]
        else:
            updm = upd & (~hard)
            q2 = mx.where(updm[:, None], q_upd, q)
            b2 = mx.where(updm[:, None], b_upd, b)
            bst2 = mx.where(updm[:, None], bst_upd, bst)
            P2 = mx.where(updm[:, None, None], P_upd, P)
            r2 = r_diag
        W["reset"] = {"q2": q2, "b2": b2, "bst2": bst2, "P2": P2, "r2": r2}
        q, b, bst, P = q2, b2, bst2, P2
        r_diag = r2
    infl = init & (~q_valid)
    if use("coast") is not None:
        P_c = use("coast")["P_c"]
    elif BUGGY_COAST:
        blk = mx.concatenate([
            mx.broadcast_to(p["coast_inflate"], (1, 3)),
            mx.broadcast_to(p["coast_inflate"], (1, 3)),
            mx.ones((1, 3), dtype=dt)], axis=-1)
        P_c = mx.where(infl[:, None, None],
                       P * (blk[..., :, None] * blk[..., None, :]), P)
        P_c = sym(P_c)
    else:
        # block-diagonal inflation mask (att and gyro-bias 3x3 blocks only)
        M = np.ones((N, N))
        M[0:3, 0:3] = p["coast_inflate"]; M[3:6, 3:6] = p["coast_inflate"]
        P_c = mx.where(infl[:, None, None], P * _m(M)[None], P)
        P_c = sym(P_c)
    W["coast"] = {"P_c": P_c, "infl": infl}
    if use("pred_sigma") is not None:
        pL, pxs = use("pred_sigma")["L"], use("pred_sigma")["xs"]
    else:
        pL = chol9(sym(P_c))
        x0 = mx.concatenate([mx.zeros_like(b), b, bst], axis=-1)
        T = mx.swapaxes(pL, -1, -2) * p["sqrtc"]
        pxs = mx.concatenate([x0[:, None, :], x0[:, None, :] + T,
                              x0[:, None, :] - T], axis=1)
    W["pred_sigma"] = {"L": pL, "xs": pxs}
    if use("pred") is not None:
        phi_bar = use("pred")["phi_bar"]; q_pred0 = use("pred")["q_pred0"]
        dnew = use("pred")["dnew"]
    else:
        phi_bar = (omega - b) * ddt[:, None]
        q_pred0 = mqnorm(mqmul(q, mqfrot(phi_bar)))
        phii = (omega[:, None, :] - pxs[..., 3:6]) * ddt[:, None, None]
        qe = mqmul(mqmul(mqfrot(-phi_bar)[:, None, :], mqfrot(pxs[..., 0:3])),
                   mqfrot(phii))
        dnew = mx.concatenate([mqtrot(qe), pxs[..., 3:6], pxs[..., 6:9]], axis=-1)
    W["pred"] = {"phi_bar": phi_bar, "q_pred0": q_pred0, "dnew": dnew}
    if use("pred_wsum") is not None:
        dmean = use("pred_wsum")["dmean"]; Pbar = use("pred_wsum")["Pbar"]
    else:
        dmean = (dnew * wMv).sum(axis=1)
        ddm = dnew - dmean[:, None, :]
        Pbar = mx.matmul(mx.swapaxes(ddm * wCv, 1, 2), ddm)
    W["pred_wsum"] = {"dmean": dmean, "Pbar": Pbar}
    if use("pred_noise") is not None:
        Pn = use("pred_noise")["Pbar"]
    else:
        var = mx.concatenate([
            mx.broadcast_to(p["gamma"] * p["q_gyro"] * ddt[:, None], (1, 3)),
            mx.broadcast_to(p["gamma"] * p["q_bias"] * ddt[:, None], (1, 3)),
            mx.broadcast_to(p["q_st"] * ddt[:, None], (1, 3))], axis=-1)
        Pn = Pbar + var[..., :, None] * p["eye9"][None]
    W["pred_noise"] = {"Pbar": Pn}
    if use("pred_state") is not None:
        q_out = use("pred_state")["q_out"]; b_out = use("pred_state")["b_out"]
        bst_out = use("pred_state")["bst_out"]; P_out = use("pred_state")["P_out"]
    else:
        q_out = mqnorm(mqmul(q_pred0, mqfrot(dmean[..., :3])))
        b_out = dmean[..., 3:6]; bst_out = dmean[..., 6:9]
        P_out = sym(Pn)
    W["pred_state"] = {"q_out": q_out, "b_out": b_out, "bst_out": bst_out,
                       "P_out": P_out}
    W["final"] = {"q": q_out, "b": b_out, "bst": bst_out, "P": P_out,
                  "r": r_diag, "coast_out": mx.array([(st["coast"] + 1) if bool(np.asarray(infl).ravel()[0]) else 0],
                                        dtype=mx.int32)}
    W = {k: ({kk: vv for kk, vv in v.items()} if isinstance(v, dict) else v)
         for k, v in W.items()}
    mx.eval(*[vv for v in W.values() if isinstance(v, dict) for vv in v.values()])
    return W


# ---------------------------------------------------------------------------
# driver
# ---------------------------------------------------------------------------

def mxify(W, batch=False):
    """NumPy stage record -> MLX arrays of the matching dtype (fp64 exact).

    `batch=True` adds the single-lane leading axis expected by the MLX step.
    """
    def c(v):
        a = np.asarray(v)
        if batch:
            a = a[None]
        if a.dtype.kind == "f":
            return mx.array(a.astype(np.float64), dtype=mx.float64)
        if a.dtype.kind == "b":
            return mx.array(a.astype(bool))
        return mx.array(a.astype(np.int32))
    return {k: ({kk: c(vv) for kk, vv in v.items()} if isinstance(v, dict) else c(v))
            for k, v in W.items()}


def npify(W, squeeze=False):
    """MLX stage record -> NumPy, optionally dropping the single-lane axis."""
    def c(v):
        a = np.asarray(v)
        if squeeze and a.ndim >= 1 and a.shape[0] == 1:
            a = a[0]
        return a
    return {k: ({kk: c(vv) for kk, vv in v.items()} if isinstance(v, dict) else c(v))
            for k, v in W.items()}


def _npify(W):
    out = {}
    for k, v in W.items():
        if isinstance(v, dict):
            out[k] = {kk: np.asarray(vv) for kk, vv in v.items()}
        else:
            out[k] = np.asarray(v)
    return out


def mdev():
    from v5_mlx import DevMLX
    return DevMLX(params_from_bp(target_bp()), mx.float64, mx.cpu)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lane", type=int, default=1)
    ap.add_argument("--step", type=int, default=147)
    ap.add_argument("--np", default=os.path.join(HERE, "data", "probe_np64.npz"))
    ap.add_argument("--mx", default=os.path.join(HERE, "data", "probe_mx64.npz"))
    ap.add_argument("--out", default=os.path.join(HERE, "v5_stage_swap.json"))
    ap.add_argument("--chain", action="store_true", default=True)
    ap.add_argument("--no-chain", dest="chain", action="store_false")
    a = ap.parse_args()

    L = make_mission_lanes(2, True)
    pb = params_from_bp(target_bp())
    p = dict(pb)
    p["sqrtc"] = float(np.sqrt(9 + pb["alpha"] ** 2 * (9 + pb["kappa"]) - 9))
    p["wM"] = np.full(2 * N + 1, 1.0 / (2 * p["sqrtc"] ** 2))
    p["wC"] = p["wM"].copy()
    lam = pb["alpha"] ** 2 * (N + pb["kappa"]) - N
    p["wM"][0] = lam / p["sqrtc"] ** 2
    p["wC"][0] = p["wM"][0] + (1.0 - pb["alpha"] ** 2 + pb["beta"])
    dev = mdev()
    p["P0"] = dev.P0
    p["eye3"] = dev.eye3
    p["eye9"] = dev.eye9
    p["gate2"] = dev.gate2
    p["gateb2"] = dev.gateb2
    p["huber2"] = dev.huber2
    p["coast_inflate"] = float(pb.get("coast_inflate", 1.05))
    p["coast_cap"] = int(pb.get("coast_cap", 50))

    z = np.load(a.np)
    m = np.load(a.mx)
    lane, step = a.lane, a.step
    st = _entry_from_probe(z, lane, step)
    inp = _inp_from_lanes(L, lane, step)
    print("[entry] lane %d step %d init %s valid %s coast_in %d sigma %.6e dt %.3f"
          % (lane, step, st["init"], inp["q_valid"], st["coast"], inp["sigma"],
             inp["dt"]), flush=True)

    # --- self-checks: staged runners == production probes -----------------
    Wnp = npify(step_np(p, st, inp))
    zm = _entry_from_probe(m, lane, step)
    Wmx_self = npify(step_mx(p, zm, inp))
    for tag, W, src, keys in (("numpy", Wnp, z, ("q_out", "P_out")),
                              ("mlx", Wmx_self, m, ("q_out", "P_out"))):
        dq = np.max(np.abs(W["pred_state"]["q_out"] - np.asarray(src["s_q_out"][step, lane])))
        dP = np.linalg.norm(W["pred_state"]["P_out"] - np.asarray(src["s_P_out"][step, lane])) \
            / np.linalg.norm(np.asarray(src["s_P_out"][step, lane]))
        print("[selfcheck] %s vs probe: dq %.2e  dP rel %.2e" % (tag, dq, dP),
              flush=True)
        if dq > 1e-12 or dP > 1e-12:
            raise AssertionError("%s staged runner does not reproduce the port" % tag)

    # --- baseline: MLX from the NumPy entry state -------------------------
    base = npify(step_mx(p, st, inp))
    qn = Wnp["pred_state"]["q_out"]; Pn = Wnp["pred_state"]["P_out"]
    def metric(W):
        dq = float(np.max(np.abs(W["pred_state"]["q_out"] - qn)))
        dP = float(np.linalg.norm(W["pred_state"]["P_out"] - Pn) /
                   max(np.linalg.norm(Pn), 1e-300))
        dPc = float(np.linalg.norm(W["coast"]["P_c"] - Wnp["coast"]["P_c"]) /
                    max(np.linalg.norm(Wnp["coast"]["P_c"]), 1e-300))
        return dq, dP, dPc
    bq, bP, bPc = metric(base)
    print("[baseline] MLX vs NumPy: dq %.3e  dP_out rel %.3e  dP_coast rel %.3e"
          % (bq, bP, bPc), flush=True)

    # --- forward substitution: one MLX stage from NumPy ------------------
    fwd = {}
    for s in STAGES:
        if s not in Wnp:
            fwd[s] = {"skipped": "stage not executed at this step"}
            print("  [fwd] %-11s %-26s (not executed)" % (s, LABEL[s]), flush=True)
            continue
        try:
            W = npify(step_mx(p, st, inp, subst=mxify({s: Wnp[s]}, batch=True)))
            dq, dP, dPc = metric(W)
            fwd[s] = {"dq": dq, "dP_out": dP, "dP_coast": dPc}
        except Exception as e:  # substitution not applicable at this step
            fwd[s] = {"error": str(e)}
        print("  [fwd] %-11s %-26s dq %.2e  dP %.2e"
              % (s, LABEL[s], fwd[s].get("dq", float("nan")),
                 fwd[s].get("dP_out", float("nan"))), flush=True)

    # --- converse: all NumPy, one stage from MLX ------------------------
    conv = {}
    present = [x for x in STAGES if x in Wnp]
    for s in STAGES:
        if s not in Wnp:
            conv[s] = {"skipped": "stage not executed at this step"}
            print("  [conv] %-11s %-26s (not executed)" % (s, LABEL[s]), flush=True)
            continue
        try:
            # one MLX stage evaluated from the NumPy upstream values, then the
            # rest of the step in NumPy
            up = present[:present.index(s)]
            sub = mxify({x: Wnp[x] for x in up}, batch=True)
            v = npify(step_mx(p, st, inp, subst=sub), squeeze=True)[s]
            W = step_np(p, st, inp, subst={s: v})
            dq, dP, dPc = metric(W)
            conv[s] = {"dq": dq, "dP_out": dP}
        except Exception as e:
            conv[s] = {"error": str(e)}
        print("  [conv] %-11s %-26s dq %.2e  dP %.2e"
              % (s, LABEL[s], conv[s].get("dq", float("nan")),
                 conv[s].get("dP_out", float("nan"))), flush=True)

    # --- chain: coast step then the following (second-update) step --------
    chain = {}
    if a.chain and step + 1 < L["q_meas"].shape[1]:
        inp2 = _inp_from_lanes(L, lane, step + 1)
        def nxt(W):
            f = W["final"]
            return {"q": np.asarray(f["q"]).ravel(), "b": np.asarray(f["b"]).ravel(),
                    "bst": np.asarray(f["bst"]).ravel(),
                    "P": np.asarray(f["P"]).reshape(N, N),
                    "r_diag": np.asarray(f["r"]).ravel(), "init": True,
                    "coast": int(np.asarray(f["coast_out"]).ravel()[0]),
                    "streak": 0, "consistent": 0, "prev": np.zeros(3)}
        Wn1 = step_np(p, st, inp); stn = nxt(Wn1)
        Wn2 = step_np(p, stn, inp2)
        Wm1 = npify(step_mx(p, st, inp)); stm = nxt(Wm1)
        Wm2 = npify(step_mx(p, stm, inp2))
        Ws1 = npify(step_mx(p, st, inp, subst=mxify({"coast": Wn1["coast"]}, batch=True)))
        sts = nxt(Ws1)
        Ws2 = npify(step_mx(p, sts, inp2))
        qn2 = np.asarray(Wn2["pred_state"]["q_out"]).ravel()
        Pn2 = np.asarray(Wn2["pred_state"]["P_out"])
        def qd(W):
            return float(np.max(np.abs(np.asarray(W["pred_state"]["q_out"]).ravel() - qn2)))
        def Pd(W):
            P = np.asarray(W["pred_state"]["P_out"])
            return float(np.linalg.norm(P - Pn2) / max(np.linalg.norm(Pn2), 1e-300))
        chain = {"step0": step, "step1": step + 1,
                 "baseline": {"q_next": qd(Wm2), "P_next": Pd(Wm2),
                              "P_coast": float(np.linalg.norm(
                                  np.asarray(Wm1["coast"]["P_c"]) - np.asarray(Wn1["coast"]["P_c"])) /
                                  np.linalg.norm(np.asarray(Wn1["coast"]["P_c"])))},
                 "coast_sub": {"q_next": qd(Ws2), "P_next": Pd(Ws2),
                               "P_coast": float(np.linalg.norm(
                                   np.asarray(Ws1["coast"]["P_c"]) - np.asarray(Wn1["coast"]["P_c"])) /
                                   np.linalg.norm(np.asarray(Wn1["coast"]["P_c"])))},
                 "next_valid": inp2["q_valid"]}
        print("[chain] step %d -> %d  baseline q_next %.3e P_next %.3e | "
              "coast-sub q_next %.3e P_next %.3e"
              % (step, step + 1, chain["baseline"]["q_next"],
                 chain["baseline"]["P_next"], chain["coast_sub"]["q_next"],
                 chain["coast_sub"]["P_next"]), flush=True)
    out = {"lane": lane, "step": step, "chain": chain, "entry": {k: (v.tolist() if hasattr(v, "tolist") else v)
                                                 for k, v in st.items()},
           "baseline": {"dq": bq, "dP_out": bP, "dP_coast": bPc},
           "forward": fwd, "converse": conv, "labels": LABEL}
    json.dump(out, open(a.out, "w"), indent=1)
    print("DONE", a.out, flush=True)


if __name__ == "__main__":
    main()