#!/usr/bin/env python3
"""Phase 0 probe: reproduce the SAD MLX prototype numbers.

The prototype is Python/SAD_Project/mlx (Python + mlx.core, one mx.eval per
step in the original driver).  This script runs it in three configurations:

  orig   : the committed driver, N=1000, horizon 1000 s, GPU and CPU
  nosync : the same driver with the per-step mx.eval/gc.collect removed,
           N=1000, GPU and CPU
  big    : nosync, N=12000, GPU

It imports the driver from a temporary patched copy; the repository file is
never modified.

Usage: env/bin/python feasibility/mlx_hybrid/phase0_mlx_prototype.py [--quick]
"""
import sys, os, io, json, time, argparse, contextlib, importlib.util, tempfile
import mlx.core as mx

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
MLX_DIR = os.path.join(ROOT, "Python", "SAD_Project", "mlx")
sys.path.insert(0, MLX_DIR)

SRC = os.path.join(MLX_DIR, "mc_mlx.py")
PATCH_FROM = """        # ---- Force eval each step (limits lazy-eval graph size) ----
        mx.eval(t_sim, r, v, q, omega, q_hat, b_hat, P_att, P_slow, P_cross,
                phase, phase_time, integral, force_b, torque_b,
                r_diag, q_factor, nis, est_err)
        gc.collect()"""
PATCH_TO = "        # per-step sync removed for the Phase-0 probe"


def load_module(name, source_text, tmpdir):
    path = os.path.join(tmpdir, name + ".py")
    with open(path, "w") as f:
        f.write(source_text)
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    saved = sys.argv
    sys.argv = [path]  # the driver reads N/SEED/HORIZON from argv at import
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.argv = saved
    return mod


def run(mod, dev, N, horizon, seconds=True):
    mx.set_default_device(mx.gpu if dev == "gpu" else mx.cpu)
    mod.N = N
    mod.SEED = 100042
    mod.HORIZON = horizon
    mod.USE_ESTIMATOR = False
    mod.EVAL_EVERY = 200
    buf = io.StringIO()
    t0 = time.perf_counter()
    with contextlib.redirect_stdout(buf):
        r = mod.run_mc()
    wall = time.perf_counter() - t0
    return {"device": dev, "N": N, "horizon_s": horizon,
            "wall_s": round(wall, 3), "ms_per_run": round(1000 * wall / N, 3),
            "reached_track": r["reached_track"], "failed": r["failed"],
            "final_rate_median": r["final_rate_median"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="N=200, horizon 100 s, skip N=12000")
    args = ap.parse_args()
    src = open(SRC).read()
    assert PATCH_FROM in src, "driver changed; update the patch"
    patched = src.replace(PATCH_FROM, PATCH_TO)
    out = {"source": SRC, "python": sys.version.split()[0],
           "mlx": getattr(mx, "__version__", "?"), "runs": []}
    with tempfile.TemporaryDirectory() as td:
        orig = load_module("mc_mlx_orig", src, td)
        nosync = load_module("mc_mlx_nosync", patched, td)
        n_small = 200 if args.quick else 1000
        horizon = 100.0 if args.quick else 1000.0
        for dev in ("gpu", "cpu"):
            out["runs"].append({"mode": "orig", **run(orig, dev, n_small, horizon)})
        for dev in ("gpu", "cpu"):
            out["runs"].append({"mode": "nosync", **run(nosync, dev, n_small, horizon)})
        if not args.quick:
            out["runs"].append({"mode": "nosync", **run(nosync, "gpu", 12000, 1000.0)})
    print(json.dumps(out, indent=2))
    json.dump(out, open(os.path.join(os.path.dirname(__file__), "phase0_mlx_prototype.json"), "w"), indent=2)


if __name__ == "__main__":
    main()