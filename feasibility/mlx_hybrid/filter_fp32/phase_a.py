#!/usr/bin/env python3
"""Phase A: repaired per-lane harness, corrected V0 fp32 baseline.

For each N:
  - generate N distinct C++ estimator-kernel lanes (lane_streams.make_lanes);
  - NumPy fp64 QraFilter vs each lane's C++ q_hat (N<=64);
  - MLX fp64 (CPU) vs C++ q_hat;
  - MLX fp32 (GPU) vs C++ q_hat, and fp32 vs fp64 of the same port;
  - record max/RMS/p99, per-lane quantiles, first gate violation, non-finite.

Usage:
  PYTHONPATH=. timeout 600 env/bin/python phase_a.py --n 2,64
  PYTHONPATH=. timeout 600 env/bin/python phase_a.py --n 1024 --no-numpy
"""
import os, sys, json, time, argparse
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "Python"))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "Python", "SAD_Project", "python"))
import mlx.core as mx
from target_config import target_bp
from lane_streams import make_lanes
from lanes_mlx import run_lanes, compare_lanes
from phase2_mlx import QraBatch, dtheta_deg
from phase2_qraukf import filter_port


def stream_lane(lanes, i):
    return {"t": lanes["t"][i], "q_meas": lanes["q_meas"][i],
            "omega": lanes["omega"][i], "sigma": lanes["sigma"][i],
            "st_valid": lanes["st_valid"][i], "dt": float(lanes["dt"])}


def numpy_lane(lanes, i):
    t0 = time.perf_counter()
    r = filter_port(stream_lane(lanes, i), target_bp())
    return r["q_hat"], time.perf_counter() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", default="2,64")
    ap.add_argument("--steps", type=int, default=0)
    ap.add_argument("--no-numpy", action="store_true")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    Ns = [int(x) for x in a.n.split(",") if x]
    out_path = os.path.join(HERE, "phase_a.json")
    out = json.load(open(out_path)) if os.path.exists(out_path) else {"config": {}}
    out["pins"] = {"mlx": getattr(mx, "__version__", "?"),
                   "python": sys.version.split()[0],
                   "seed0": 7100, "t_end": 600.0, "dt": 0.1,
                   "sigma_track_deg": 0.0103}
    for N in Ns:
        print("=== N=%d ===" % N, flush=True)
        lanes = make_lanes(N, 600.0, force=a.force)
        T = len(lanes["t"][0]) if a.steps <= 0 else min(int(a.steps), lanes["q_meas"].shape[1])
        v = lanes["st_valid"].astype(bool)
        first = np.array([np.flatnonzero(v[i])[0] for i in range(N)])
        q0 = np.array([lanes["q_hat"][i, first[i]] for i in range(N)])
        uniq = np.unique(np.round(q0, 12), axis=0).shape[0]
        disp = {"first_valid_min": int(first.min()), "first_valid_max": int(first.max()),
                "unique_q0": int(uniq), "n": N,
                "q0_ptp": (q0.max(0) - q0.min(0)).tolist()}
        print("dispersion", disp, flush=True)
        entry = {"dispersion": disp, "n": N, "steps": T}
        # NumPy reference
        if not a.no_numpy and N <= 64:
            qn = np.zeros((T, N, 4)); tt = 0.0
            for i in range(N):
                q, dt = numpy_lane(lanes, i)
                qn[:, i] = q[:T]; tt += dt
            d = dtheta_deg(qn, np.transpose(lanes["q_hat"][:, :T], (1, 0, 2)))
            m = v[:, :T].T
            entry["numpy_vs_cpp"] = {"max_deg": float(np.nanmax(d[m])),
                                     "rms_deg": float(np.sqrt(np.nanmean(d[m] ** 2))),
                                     "p99_deg": float(np.nanpercentile(d[m], 99)),
                                     "wall_s": tt, "ms_per_step": 1e3 * tt / (N * T)}
            print("numpy vs cpp", entry["numpy_vs_cpp"], flush=True)
        # MLX fp64 CPU
        bp = target_bp()
        f64 = QraBatch(bp, mx.float64, mx.cpu, compile_step=False)
        r64 = run_lanes(f64, lanes, steps=T)
        c64 = compare_lanes(r64["q_hist"], lanes, steps=T)
        entry["mlx_fp64_cpu"] = c64
        entry["mlx_fp64_cpu"].update(wall_s=r64["wall_s"], steps_per_s=r64["steps_per_s"],
                                     lane_steps_per_s=r64["lane_steps_per_s"],
                                     nonfinite=r64["nonfinite_steps"])
        print("mlx fp64", {k: c64[k] for k in ("max_deg", "rms_deg", "p99_deg")},
              "wall", r64["wall_s"], flush=True)
        # MLX fp32 GPU
        f32 = QraBatch(bp, mx.float32, mx.gpu, compile_step=False)
        r32 = run_lanes(f32, lanes, steps=T)
        c32 = compare_lanes(r32["q_hist"], lanes, steps=T)
        entry["mlx_fp32_gpu"] = c32
        entry["mlx_fp32_gpu"].update(wall_s=r32["wall_s"], steps_per_s=r32["steps_per_s"],
                                     lane_steps_per_s=r32["lane_steps_per_s"],
                                     nonfinite=r32["nonfinite_steps"])
        # fp32 vs fp64, same port and inputs
        d = dtheta_deg(r32["q_hist"], r64["q_hist"])
        m = v[:, :T].T
        entry["fp32_vs_fp64"] = {"max_deg": float(np.nanmax(d[m])),
                                 "rms_deg": float(np.sqrt(np.nanmean(d[m] ** 2))),
                                 "p99_deg": float(np.nanpercentile(d[m], 99))}
        print("V0 fp32 vs cpp", {k: c32[k] for k in ("max_deg", "rms_deg", "p99_deg",
                                                     "n_lanes_bad")},
              "fp32 vs fp64", entry["fp32_vs_fp64"], flush=True)
        out.setdefault("runs", {})[str(N)] = entry
        json.dump(out, open(out_path, "w"), indent=1)
    print("wrote", out_path)


if __name__ == "__main__":
    main()