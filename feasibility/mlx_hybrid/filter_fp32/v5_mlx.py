#!/usr/bin/env python3
"""Batched MLX deviation-form V5 (no absolute sigma-point quaternions)."""
import os, sys, time, json, gc
import numpy as np
import mlx.core as mx
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "Python"))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "Python", "SAD_Project", "python"))
from target_config import target_bp
from mission_lanes import make_mission_lanes
from phase2_mlx import (qmul, qconj, qnorm, q_from_rotvec, q_to_rotvec,
                        chol9, inv3, sym, dtheta_rel_deg, N)
from qraukf_port import params_from_bp


def q_to_dcm(q):
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    r0 = mx.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], axis=-1)
    r1 = mx.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], axis=-1)
    r2 = mx.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], axis=-1)
    return mx.stack([r0, r1, r2], axis=-2)


class DevMLX:
    def __init__(self, P, dtype=mx.float64, device=mx.cpu):
        mx.set_default_device(device)
        self.dtype = dtype; self.device = device; self.P = P
        self.alpha = P["alpha"]; self.beta = P["beta"]; self.kappa = P["kappa"]
        self.gamma = P["gamma"]; self.q_obs = P["q_obs"]
        self.q_gyro = P["q_gyro"]; self.q_bias = P["q_bias"]; self.q_st = P["q_st"]
        self.p0_att = P["p0_att"]; self.p0_bias = P["p0_bias"]; self.p0_st = P["p0_st"]
        self.gate = P["gate_sigma"]; self.gate_bias = P["gate_bias_sigma"]
        self.huber = P["huber"]; self.coast_inflate = P.get("coast_inflate", 1.05)
        self.coast_cap = P.get("coast_cap", 50); self.reset_after = P.get("reset_after", 10)
        self.reset_c_after = int(P.get("reset_consistent_after", 3))
        self.reset_c_tol = float(P.get("reset_consistent_tol", 0.25))
        lam = self.alpha * self.alpha * (N + self.kappa) - N
        self.c = N + lam
        wM = np.full(2 * N + 1, 1.0 / (2 * self.c)); wC = wM.copy()
        wM[0] = lam / self.c; wC[0] = wM[0] + (1.0 - self.alpha ** 2 + self.beta)
        self.wM = mx.array(wM, dtype=dtype); self.wC = mx.array(wC, dtype=dtype)
        self.sqrtc = mx.array(np.sqrt(self.c), dtype=dtype)
        self.gate2 = mx.array(self.gate * self.gate, dtype=dtype)
        self.gateb2 = mx.array(self.gate_bias * self.gate_bias, dtype=dtype)
        self.huber2 = mx.array(self.huber * self.huber, dtype=dtype)
        P0 = np.zeros((N, N)); P0[0:3, 0:3] = self.p0_att * np.eye(3)
        P0[3:6, 3:6] = self.p0_bias * np.eye(3); P0[6:9, 6:9] = self.p0_st * np.eye(3)
        self.P0 = mx.array(P0, dtype=dtype)
        # Coast inflation mask: the attitude and gyro-bias 3x3 diagonal blocks
        # are scaled, everything else (including their cross blocks) is not.
        # The NumPy port and sad_qraukf.cpp both do exactly this; a rank-1
        # outer product of a 9-vector instead scales the diagonal blocks by
        # inflate^2 and the cross blocks by inflate.
        M = np.ones((N, N))
        M[0:3, 0:3] = self.coast_inflate
        M[3:6, 3:6] = self.coast_inflate
        self.infl_block = mx.array(M, dtype=dtype)
        self.eye3 = mx.array(np.eye(3), dtype=dtype)
        self.eye9 = mx.array(np.eye(N), dtype=dtype)
        self.zero_i = mx.array(0, dtype=mx.int32)
        self.one_i = mx.array(1, dtype=mx.int32)
        self.last = {}
        self.record = False; self.rec = {}
        self.buggy_coast = False

    def init(self, n):
        z3 = mx.zeros((n, 3), dtype=self.dtype)
        self.q = mx.broadcast_to(mx.array([0., 0., 0., 1.], dtype=self.dtype), (n, 4))
        self.b = z3; self.bst = mx.zeros_like(z3)
        self.Pmat = mx.zeros((n, N, N), dtype=self.dtype)
        self.initf = mx.zeros((n,), dtype=mx.bool_)
        self.r_diag = mx.zeros((n, 3), dtype=self.dtype)
        self.coast = mx.zeros((n,), dtype=mx.int32)
        self.streak = mx.zeros((n,), dtype=mx.int32)
        self.consistent = mx.zeros((n,), dtype=mx.int32)
        self.prev = mx.zeros((n, 3), dtype=self.dtype)

    def _sigma(self):
        L = chol9(sym(self.Pmat))
        x0 = mx.concatenate([mx.zeros_like(self.b), self.b, self.bst], axis=-1)
        T = mx.swapaxes(L, -1, -2) * self.sqrtc
        xs = mx.concatenate([x0[:, None, :], x0[:, None, :] + T,
                             x0[:, None, :] - T], axis=1)
        return xs, L

    def _z(self, q_meas, xs):
        r = qmul(q_meas[:, None, :], qconj(self.q[:, None, :]))
        R = q_to_dcm(self.q)
        mx.eval(R)
        d = xs[..., 0:3]; bst = xs[..., 6:9]
        Rd = mx.matmul(R[:, None, :, :], d[..., None])[..., 0]
        Rbst = mx.matmul(R[:, None, :, :], bst[..., None])[..., 0]
        qe = qmul(q_from_rotvec(Rbst), q_from_rotvec(-Rd))
        return q_to_rotvec(qmul(r, qe))

    def _update(self, q_meas, sigma, upd_path):
        q_pre = self.q; P_pre = self.Pmat
        xs, L = self._sigma()
        mx.eval(xs, L)
        z = self._z(q_meas, xs)
        wM = self.wM[None, :, None]; wC = self.wC[None, :, None]
        zbar = (z * wM).sum(axis=1)
        dz = z - zbar[:, None, :]
        S0 = mx.matmul(mx.swapaxes(dz * wC, 1, 2), dz)
        x0 = xs[:, 0, :]
        Pxz = mx.matmul(mx.swapaxes((xs - x0[:, None, :]) * wC, 1, 2), dz)
        R0 = self.r_diag[..., :, None] * self.eye3
        S = S0 + R0
        nis = (zbar * mx.matmul(inv3(S), zbar[..., None])[..., 0]).sum(axis=-1)
        if self.record:
            self.rec.update({"u_xs": xs, "u_L": L, "u_z": z, "u_zbar": zbar,
                             "u_S0": S0, "u_S": S, "u_Pxz": Pxz, "u_R0": R0,
                             "u_nis": nis, "u_q_pre": q_pre, "u_P_pre": P_pre,
                             "u_q1": self.q, "u_P1": self.Pmat})
        hard = (nis > self.gate2) & upd_path
        streak_new = mx.where(upd_path, mx.where(hard, self.streak + self.one_i,
                                                 self.zero_i), self.streak)
        mag = mx.sqrt((zbar * zbar).sum(axis=-1)); pm = mx.sqrt((self.prev * self.prev).sum(axis=-1))
        dp = mx.sqrt(((zbar - self.prev) ** 2).sum(axis=-1))
        agree = (streak_new > 1) & (dp < self.reset_c_tol * mx.maximum(mag, pm))
        cons_new = mx.where(hard, mx.where(agree, self.consistent + self.one_i, self.zero_i), self.zero_i)
        reset = hard & ((streak_new > self.reset_after) |
                        mx.array(self.reset_c_after > 0) & (cons_new >= self.reset_c_after))
        w = mx.ones_like(nis)
        if self.huber > 0:
            wh = mx.clip(self.huber / mx.sqrt(mx.maximum(nis, 1e-30)), 1e-6, 1.0)
            w = mx.where(nis > self.huber2, wh, w)
        Seff = S0 + R0 / (w * w)[:, None, None]
        K = mx.matmul(Pxz, inv3(Seff))
        dx = -mx.matmul(K, zbar[..., None])[..., 0]
        bias = nis > self.gateb2
        dxb = mx.where(bias[:, None], 0.0, dx[..., 3:6])
        q_upd = qnorm(qmul(self.q, q_from_rotvec(dx[..., :3])))
        b_upd = self.b + dxb; bst_upd = self.bst + dx[..., 6:9]
        P_upd = sym(self.Pmat - mx.matmul(mx.matmul(K, Seff), mx.swapaxes(K, 1, 2)))
        if self.record:
            self.rec.update({"u_w": w, "u_Seff": Seff, "u_K": K, "u_dx": dx,
                             "u_bias": bias, "u_q_upd": q_upd, "u_b_upd": b_upd,
                             "u_bst_upd": bst_upd, "u_P_upd": P_upd,
                             "u_streak": streak_new, "u_cons": cons_new,
                             "u_upd_path": upd_path})
        upd = upd_path & (~hard)
        q2 = mx.where(upd[:, None], q_upd, self.q)
        b2 = mx.where(upd[:, None], b_upd, self.b)
        bst2 = mx.where(upd[:, None], bst_upd, self.bst)
        P2 = mx.where(upd[:, None, None], P_upd, self.Pmat)
        q2 = mx.where(reset[:, None], qnorm(q_meas), q2)
        b2 = mx.where(reset[:, None], 0.0, b2); bst2 = mx.where(reset[:, None], 0.0, bst2)
        P2 = mx.where(reset[:, None, None], self.P0, P2)
        r2 = mx.where(reset[:, None], (sigma * sigma)[:, None], self.r_diag)
        streak2 = mx.where(reset, self.zero_i, streak_new)
        cons2 = mx.where(reset, self.zero_i, cons_new)
        prev2 = mx.where(reset[:, None], mx.zeros_like(self.prev),
                         mx.where(hard[:, None], zbar, mx.zeros_like(zbar)))
        self.q = q2; self.b = b2; self.bst = bst2; self.Pmat = P2
        self.r_diag = r2; self.streak = streak2; self.consistent = cons2; self.prev = prev2
        if self.record:
            self.rec.update({"u_q_post": q2, "u_b_post": b2, "u_bst_post": bst2,
                             "u_P_post": P2, "u_r_post": r2, "u_reset": reset,
                             "u_hard": hard})
        self.last = {"P_pre": P_pre, "L": L, "z": z, "zbar": zbar, "S0": S0, "S": S,
                     "Pxz": Pxz, "K": K, "dx": dx, "P_upd": P2, "q_pre": q_pre,
                     "q_upd": q_upd, "b_upd": b_upd, "bst_upd": bst_upd,
                     "b": b2, "bst": bst2, "nis": nis, "hard": hard, "bias": bias,
                     "huber_w": w, "reset": reset}

    def _predict(self, omega, dt):
        q_old = self.q; b_old = self.b; bst_old = self.bst; P_old = self.Pmat
        xs, L = self._sigma()
        phi_bar = (omega - self.b) * dt[:, None]
        q_pred0 = qnorm(qmul(self.q, q_from_rotvec(phi_bar)))
        if self.record:
            self.rec.update({"p_xs": xs, "p_L": L, "p_phi_bar": phi_bar,
                             "p_q_pred0": q_pred0})
        phii = (omega[:, None, :] - xs[..., 3:6]) * dt[:, None, None]
        qe = qmul(qmul(q_from_rotvec(-phi_bar)[:, None, :], q_from_rotvec(xs[..., 0:3])),
                  q_from_rotvec(phii))
        dnew = mx.concatenate([q_to_rotvec(qe), xs[..., 3:6], xs[..., 6:9]], axis=-1)
        wM = self.wM[None, :, None]; wC = self.wC[None, :, None]
        dmean = (dnew * wM).sum(axis=1)
        ddm = dnew - dmean[:, None, :]
        Pbar = mx.matmul(mx.swapaxes(ddm * wC, 1, 2), ddm)
        var = mx.concatenate([mx.broadcast_to(self.gamma * self.q_gyro * dt[:, None], (self.q.shape[0], 3)),
                              mx.broadcast_to(self.gamma * self.q_bias * dt[:, None], (self.q.shape[0], 3)),
                              mx.broadcast_to(self.q_st * dt[:, None], (self.q.shape[0], 3))], axis=-1)
        Pbar = Pbar + var[..., :, None] * self.eye9
        q_new = qnorm(qmul(q_pred0, q_from_rotvec(dmean[..., :3])))
        q_new = mx.where(self.initf[:, None], q_new, q_old)
        b_new = mx.where(self.initf[:, None], dmean[..., 3:6], b_old)
        bst_new = mx.where(self.initf[:, None], dmean[..., 6:9], bst_old)
        P_new = mx.where(self.initf[:, None, None], sym(Pbar), P_old)
        if self.record:
            self.rec.update({"p_dnew": dnew, "p_dmean": dmean, "p_Pbar": Pbar,
                             "p_P_pred": P_new, "p_q_pred": q_new,
                             "p_b_pred": b_new, "p_bst_pred": bst_new,
                             "p_init_mask": self.initf})
        self.q = q_new; self.b = b_new; self.bst = bst_new; self.Pmat = P_new

    def step(self, q_valid, q_meas, omega, sigma, dt):
        q_valid = mx.array(q_valid)
        if self.record:
            self.rec = {"s_q_in": self.q, "s_b_in": self.b, "s_bst_in": self.bst,
                        "s_P_in": self.Pmat, "s_init_in": self.initf,
                        "s_valid": q_valid, "s_r_in": self.r_diag,
                        "s_coast_in": self.coast}
        r_base = mx.where(sigma > 0, sigma * sigma, self.q_obs)
        first = (~self.initf) & q_valid
        self.q = mx.where(first[:, None], qnorm(q_meas), self.q)
        self.b = mx.where(first[:, None], 0.0, self.b)
        self.bst = mx.where(first[:, None], 0.0, self.bst)
        self.Pmat = mx.where(first[:, None, None], self.P0, self.Pmat)
        self.initf = self.initf | first
        self.r_diag = mx.where(first[:, None], r_base[:, None], self.r_diag)
        self.coast = mx.where(first, self.zero_i, self.coast)
        self.streak = mx.where(first, self.zero_i, self.streak)
        self.consistent = mx.where(first, self.zero_i, self.consistent)
        self.prev = mx.where(first[:, None], 0.0, self.prev)
        old_init = self.initf & (~first)
        upd_path = old_init & q_valid
        if self.record:
            self.rec.update({"s_first": first, "s_update": upd_path})
        if bool(np.asarray(q_valid).any()):
            self._update(q_meas, sigma, upd_path)
        invalid = self.initf & (~q_valid)
        infl = invalid & (self.coast < self.coast_cap)
        if self.record:
            self.rec.update({"s_coast": invalid, "c_P_pre": self.Pmat,
                             "c_infl": infl})
        self.coast = mx.where(q_valid, self.zero_i,
                              mx.where(invalid, mx.minimum(self.coast + self.one_i, self.coast_cap),
                                       self.coast))
        # coast inflation applies before predict (NumPy-port order; sad_qraukf.cpp
        # applies the same block scaling after the time update -- separate
        # port/C++ ordering item, not an MLX-vs-NumPy difference).
        Pn = self.Pmat
        if self.buggy_coast:
            blk = mx.concatenate([
                mx.broadcast_to(self.coast_inflate, (self.q.shape[0], 3)),
                mx.broadcast_to(self.coast_inflate, (self.q.shape[0], 3)),
                mx.ones((self.q.shape[0], 3), dtype=self.dtype)], axis=-1)
            Pn = mx.where(infl[:, None, None],
                          Pn * (blk[..., :, None] * blk[..., None, :]), Pn)
        else:
            Pn = mx.where(infl[:, None, None], Pn * self.infl_block[None], Pn)
        self.Pmat = sym(Pn)
        if self.record:
            self.rec.update({"c_P_post": self.Pmat, "c_coast_out": self.coast})
        self._predict(omega, dt)
        if self.record:
            self.rec.update({"s_q_out": self.q, "s_b_out": self.b,
                             "s_bst_out": self.bst, "s_P_out": self.Pmat,
                             "s_init_out": self.initf, "s_r_out": self.r_diag})


def run(dev, lanes, steps, capture=None):
    n = lanes["q_hat"].shape[0]
    mx.set_cache_limit(0)
    mx.clear_cache()
    dev.init(n)
    qh = np.zeros((steps, n, 4))
    flags = []
    last = None
    for k in range(steps):
        dev.step(lanes["st_valid"][:, k], mx.array(lanes["q_meas"][:, k], dtype=dev.dtype),
                 mx.array(lanes["omega"][:, k], dtype=dev.dtype),
                 mx.array(lanes["sigma"][:, k], dtype=dev.dtype),
                 mx.array(lanes["dt_arr"][:, k], dtype=dev.dtype))
        hard = dev.last.get("hard", mx.zeros((n,), dtype=mx.bool_))
        bias = dev.last.get("bias", mx.zeros((n,), dtype=mx.bool_))
        reset = dev.last.get("reset", mx.zeros((n,), dtype=mx.bool_))
        huber = dev.last.get("huber_w", mx.ones((n,), dtype=dev.dtype))
        if capture is not None and k == capture:
            mx.eval(dev.q, dev.Pmat, hard, bias, reset, huber,
                    dev.last["P_pre"], dev.last["L"], dev.last["zbar"], dev.last["S0"],
                    dev.last["S"], dev.last["K"], dev.last["P_upd"])
            last = {x: np.asarray(dev.last[x]) for x in
                    ("P_pre", "L", "zbar", "S0", "S", "K", "P_upd")}
        else:
            mx.eval(dev.q, dev.Pmat, hard, bias, reset, huber)
        qh[k] = np.asarray(dev.q)
        flags.append((np.asarray(hard), np.asarray(bias), np.asarray(reset),
                      np.asarray(huber)))
        dev.last = {} if k != capture else dev.last
        if k % 50 == 0:
            mx.clear_cache(); gc.collect()
    return qh, flags, last


if __name__ == "__main__":
    # quick N=2 fp64 vs NumPy V5 form check
    L = make_mission_lanes(2, True)
    p = params_from_bp(target_bp())
    d64 = DevMLX(p, mx.float64, mx.cpu)
    q64, f64, last = run(d64, L, 200, capture=147)
    print("v5 mlx fp64 run ok", q64.shape, "last condS", float(np.linalg.cond(last["S"][0])))