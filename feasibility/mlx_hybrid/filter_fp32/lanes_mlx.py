#!/usr/bin/env python3
"""Lane-aware MLX driver for the QRAUKF, and per-lane comparison helpers.

Each lane consumes its own C++ stream and is compared to its own C++ q_hat.
No reference/stream broadcast: the earlier 83 deg figure was a lane/ref
indexing bug.
"""
import os, sys, time, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "Python"))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "Python", "SAD_Project", "python"))
import mlx.core as mx
from phase2_mlx import QraBatch, dtheta_deg


def _mx(a, dtype):
    return mx.array(np.ascontiguousarray(a), dtype=dtype)


def run_lanes(filt, lanes, steps=None, record_q=True):
    q_meas = lanes["q_meas"]; qv = lanes["st_valid"].astype(bool)
    om = lanes["omega"]; sg = lanes["sigma"]
    N, T = q_meas.shape[0], q_meas.shape[1]
    if steps is not None:
        T = min(T, int(steps))
    if "dt_arr" in lanes:
        dt = np.asarray(lanes["dt_arr"][:, :T], dtype=np.float64)
    else:
        dt = np.full((N, T), float(lanes["dt"]), dtype=np.float64)
    qm = _mx(q_meas[:, :T], filt.dtype)
    qvv = _mx(qv[:, :T], mx.bool_)
    omm = _mx(om[:, :T], filt.dtype)
    sgg = _mx(sg[:, :T], filt.dtype)
    dtt = _mx(dt, filt.dtype)
    mx.eval(qm, qvv, omm, sgg, dtt)
    state = filt.init_state(N)
    mx.eval(*state)
    q_hist = np.zeros((T, N, 4), dtype=np.float32 if filt.dtype == mx.float32 else np.float64)
    nonfinite = 0
    t0 = time.perf_counter()
    for k in range(T):
        state, diag = filt._step(*state, qm[:, k, :], qvv[:, k], omm[:, k, :],
                                 sgg[:, k], dtt[:, k])
        mx.eval(*state, *diag)
        qn = np.asarray(state[0])
        if not np.all(np.isfinite(qn)):
            nonfinite += 1
        if record_q:
            q_hist[k] = qn
    wall = time.perf_counter() - t0
    return {"q_hist": q_hist if record_q else None, "wall_s": wall, "steps": T,
            "n": N, "nonfinite_steps": nonfinite,
            "steps_per_s": T / wall if wall > 0 else None,
            "lane_steps_per_s": T * N / wall if wall > 0 else None}


def compare_lanes(q_hist, lanes, steps=None, gate_sigma=0.0103):
    """q_hist (T,N,4) vs each lane's C++ q_hat (N,T,4), per lane."""
    qhat = lanes["q_hat"]
    N, T0 = qhat.shape[0], qhat.shape[1]
    if steps is not None:
        T0 = min(T0, int(steps))
    valid = lanes["st_valid"][:, :T0].astype(bool)
    d = dtheta_deg(q_hist[:T0], np.transpose(qhat[:, :T0], (1, 0, 2)))  # (T,N)
    valid_t = valid.T  # (T,N), matching d
    out = {"n": N, "steps": T0, "valid_steps": int(valid.sum()),
           "median_deg": float(np.nanmedian(d[valid_t])),
           "p99_deg": float(np.nanpercentile(d[valid_t], 99)),
           "max_deg": float(np.nanmax(d[valid_t])),
           "rms_deg": float(np.sqrt(np.nanmean(d[valid_t] ** 2)))}
    lane_max = np.array([np.nanmax(d[valid[i, :], i]) for i in range(N)])
    lane_rms = np.array([np.sqrt(np.nanmean(d[valid[i, :], i] ** 2)) for i in range(N)])
    out["lane_max_deg"] = lane_max.tolist()
    out["lane_rms_deg"] = lane_rms.tolist()
    out["lane_max_p50_deg"] = float(np.median(lane_max))
    out["lane_max_p99_deg"] = float(np.percentile(lane_max, 99))
    gate = 0.05 * gate_sigma
    first_bad = []
    for i in range(N):
        idx = np.flatnonzero(valid[i, :] & (d[:, i] > gate))
        first_bad.append(int(idx[0]) if idx.size else -1)
    out["first_bad_step"] = first_bad
    out["first_bad_t"] = [float(lanes["t"][i, s]) if s >= 0 else None for i, s in enumerate(first_bad)]
    out["n_lanes_bad"] = int(sum(1 for s in first_bad if s >= 0))
    out["gate_deg"] = gate
    return out