#!/usr/bin/env python3
"""Per-lane input guard for every V5 comparison script.

Step 0 of the divergence pass: a comparison between the NumPy V5 port and the
MLX V5 port is only meaningful if both ports were driven by byte-identical
per-lane inputs and both initialised on the same step.  This module makes that
an assertion instead of a convention.

Guard record (JSON-able):
  N, T                  lanes, steps compared
  lanes[i].inputs       sha256 per input field (q_meas, omega, sigma,
                        dt_arr, st_valid) over the lane's T-step slice
  lanes[i].init_step    first valid step (the port's `first` mask)
  lanes[i].first_update second valid step (first measurement update)
  lanes[i].n_valid      number of valid steps in the slice
  per_step              sha256 of every step's five inputs (optional, probes)

`assert_guard(a, b)` raises AssertionError on any difference.  Probes also
check the port's own recorded init mask against the guard's init step, so a
port that initialises on a different step is caught even when the inputs are
the same.
"""
import hashlib

import numpy as np

FIELDS = ("q_meas", "omega", "sigma", "dt_arr", "st_valid")


def _hash_bytes(a):
    h = hashlib.sha256()
    h.update(str(a.shape).encode())
    h.update(str(a.dtype).encode())
    h.update(a.tobytes())
    return h.hexdigest()


def _hash_field(arr):
    """Hash a lane slice of one input field.

    Floats are hashed as float64 (the mission file is float64); bools as
    uint8.  The hash is over values, so an fp32 copy cast up hashes the same,
    which is what "identical inputs" means for the two ports.
    """
    a = np.ascontiguousarray(np.asarray(arr))
    if a.dtype == np.bool_:
        a = a.astype(np.uint8)
    elif a.dtype.kind == "f":
        a = a.astype(np.float64)
    return _hash_bytes(a)


def _steps(valid_lane):
    v = np.asarray(valid_lane, dtype=bool)
    idx = np.flatnonzero(v)
    if idx.size == 0:
        return -1, -1
    return int(idx[0]), int(idx[1]) if idx.size > 1 else -1


def lane_guard(L, T=None):
    N = int(L["q_meas"].shape[0])
    T = int(L["q_meas"].shape[1]) if T is None else int(T)
    g = {"N": N, "T": T, "lanes": {}}
    for i in range(N):
        init, first_upd = _steps(L["st_valid"][i, :T])
        g["lanes"][str(i)] = {
            "inputs": {k: _hash_field(L[k][i, :T]) for k in FIELDS},
            "init_step": init,
            "first_update_step": first_upd,
            "n_valid": int(np.asarray(L["st_valid"][i, :T], dtype=bool).sum()),
        }
    return g


def step_hashes(L, T=None, i=None):
    """sha256 of the five step inputs, one entry per step (and lane)."""
    N = int(L["q_meas"].shape[0])
    T = int(L["q_meas"].shape[1]) if T is None else int(T)
    lanes = range(N) if i is None else [i]
    out = {}
    for j in lanes:
        out[str(j)] = [
            _hash_bytes(np.ascontiguousarray(np.concatenate([
                np.asarray(L["q_meas"][j, k], dtype=np.float64),
                np.asarray(L["omega"][j, k], dtype=np.float64),
                np.asarray([L["sigma"][j, k]], dtype=np.float64),
                np.asarray([L["dt_arr"][j, k]], dtype=np.float64),
                np.asarray([1.0 if L["st_valid"][j, k] else 0.0]),
            ])))
            for k in range(T)]
    return out


def assert_guard(a, b, label=""):
    if int(a["N"]) != int(b["N"]) or int(a["T"]) != int(b["T"]):
        raise AssertionError("%s: guard shape %s/%s vs %s/%s"
                             % (label, a["N"], a["T"], b["N"], b["T"]))
    for lane in a["lanes"]:
        la, lb = a["lanes"][lane], b["lanes"][lane]
        for key in ("inputs", "init_step", "first_update_step", "n_valid"):
            if la[key] != lb[key]:
                raise AssertionError("%s: lane %s %s differs: %r vs %r"
                                     % (label, lane, key, la[key], lb[key]))
    return True


def port_guard_from_masks(L, init_step_per_lane, T, first_seen=None):
    """Guard-side record rebuilt from a port's own init mask.

    `init_step_per_lane[i]` is the first step at which the port set `init`.
    The inputs are taken from the shared mission file; the init step must
    equal the input-derived one (checked by assert_guard).
    """
    g = lane_guard(L, T)
    for i in range(g["N"]):
        got = int(init_step_per_lane[i])
        want = g["lanes"][str(i)]["init_step"]
        if got != want:
            raise AssertionError(
                "port init step lane %d = %d, input valid step = %d"
                % (i, got, want))
    return g