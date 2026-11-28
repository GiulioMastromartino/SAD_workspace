"""Validate the 3 optimized QRAUKF configs (imu, actuator, hybrid) on N=1000 Monte Carlo runs.

Runs both:
  1) All 5 disturbances active (full disturbance budget)
  2) Default disturbance (gravity gradient only)
with seed=42 on N=1000.
"""
import sys, os, json, time
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'python'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import sad_py
from SAD_Project.optimization.objective import build_batch_params
from SAD_Project.optimization.params import DEFAULTS as MISSION_DEFAULTS
from SAD_Project.optimization.qraukf_optimizer import apply_theta
from SAD_Project.optimization.qraukf_params import space

DEG_TO_ARCSEC = 3600.0

def run_mc_validation(variant, config_file, full_disturbance=True, N=1000, seed=42):
    with open(config_file, 'r') as f:
        cfg = json.load(f)

    names, _, _ = space(variant)
    params = cfg['params']
    theta = [float(params[k]) for k in names]

    bp, _ = build_batch_params(np.array(MISSION_DEFAULTS, float),
                               disperse=True, timing=False, estimator=True)
    apply_theta(bp, theta, variant, ctrl_use_est=False)

    if full_disturbance:
        # prefire_disturbance_params() returns the pre-fire configuration,
        # which is gravity gradient only -- using it for "full disturbance"
        # made the two columns identical.  Enable the other four explicitly.
        d = sad_py.prefire_disturbance_params()
        d.drag.enabled = True
        d.magnetic.enabled = True
        d.solar_radiation.enabled = True
        d.third_body.enabled = True
        bp.disturbance = d
        dist_label = 'all_five'
    else:
        dist_label = 'gravity_gradient_only'

    print(f"\n=======================================================")
    print(f"Running N={N}, seed={seed} for {variant.upper()} ({dist_label})")
    print(f"=======================================================")
    t0 = time.perf_counter()
    res = sad_py.run_mission_batch(N, seed, bp)
    elapsed = time.perf_counter() - t0
    print(f"Completed in {elapsed:.2f} s ({elapsed / N * 1000:.2f} ms/run)")

    track = np.array(res['est_att_rms_track'], float)
    settle = np.array(res['est_att_rms_settle'], float)
    detumble = np.array(res['est_att_rms_detumble'], float)
    slew = np.array(res['est_att_rms_slew'], float)
    max_err = np.array(res['est_att_max'], float)
    bias = np.array(res['est_bias_rms'], float)
    final_rate = np.array(res['final_rate'], float)
    fuel = np.array(res['fuel_used'], float)
    reached = np.array(res['reached_track'], int)
    failed = np.array(res['failed'], int)
    jae = np.array(res['jae_faults'], int)
    nis = np.array(res['est_nis_mean'], float)
    nis_track = np.array(res['est_nis_track_mean'], float)
    nees = np.array(res['est_nees_mean'], float)
    nees_att = np.array(res['est_nees_att_mean'], float)

    # A config that diverges is not usable flight hardware: record that in the
    # data instead of leaving the reader to infer it from a 10^5 arcsec rms.
    track_as = track * DEG_TO_ARCSEC
    summary = {
        'variant': variant,
        'disturbances': dist_label,
        'status': ('stable' if np.all(np.isfinite(track_as))
                   and float(np.nanmax(track_as)) < 1.0e4 else 'diverged'),
        'N': N,
        'seed': seed,
        'runtime_s': elapsed,
        'params': {k: float(params[k]) for k in names},
        'track_rms_arcsec': {
            'p50': float(np.percentile(track * DEG_TO_ARCSEC, 50)),
            'p90': float(np.percentile(track * DEG_TO_ARCSEC, 90)),
            'worst': float(np.max(track * DEG_TO_ARCSEC)),
            'mean': float(np.mean(track * DEG_TO_ARCSEC)),
            'std': float(np.std(track * DEG_TO_ARCSEC, ddof=1)) if N > 1 else 0.0,
        },
        'track_rms_deg': {
            'p50': float(np.percentile(track, 50)),
            'p90': float(np.percentile(track, 90)),
            'worst': float(np.max(track)),
            'mean': float(np.mean(track)),
            'std': float(np.std(track, ddof=1)) if N > 1 else 0.0,
        },
        'settle_rms_arcsec': {
            'p50': float(np.percentile(settle * DEG_TO_ARCSEC, 50)),
            'p90': float(np.percentile(settle * DEG_TO_ARCSEC, 90)),
            'mean': float(np.mean(settle * DEG_TO_ARCSEC)),
            'std': float(np.std(settle * DEG_TO_ARCSEC, ddof=1)) if N > 1 else 0.0,
        },
        'settle_rms_deg': {
            'p50': float(np.percentile(settle, 50)),
            'p90': float(np.percentile(settle, 90)),
            'mean': float(np.mean(settle)),
            'std': float(np.std(settle, ddof=1)) if N > 1 else 0.0,
        },
        'max_error_arcsec': {
            'p50': float(np.percentile(max_err * DEG_TO_ARCSEC, 50)),
            'p90': float(np.percentile(max_err * DEG_TO_ARCSEC, 90)),
            'worst': float(np.max(max_err * DEG_TO_ARCSEC)),
            'mean': float(np.mean(max_err * DEG_TO_ARCSEC)),
        },
        'max_error_deg': {
            'p50': float(np.percentile(max_err, 50)),
            'p90': float(np.percentile(max_err, 90)),
            'worst': float(np.max(max_err)),
            'mean': float(np.mean(max_err)),
        },
        'detumble_rms_deg': {
            'mean': float(np.mean(detumble)),
            'p50': float(np.percentile(detumble, 50)),
        },
        'slew_rms_deg': {
            'mean': float(np.mean(slew)),
            'p50': float(np.percentile(slew, 50)),
        },
        'bias_rms_rad_s': {
            'mean': float(np.mean(bias)),
            'p50': float(np.percentile(bias, 50)),
        },
        'final_rate_mean': float(np.mean(final_rate)),
        'final_rate_max': float(np.max(final_rate)),
        'fuel_used_mean': float(np.mean(fuel)),
        'fuel_used_max': float(np.max(fuel)),
        'reached_track': int(np.sum(reached)),
        'failed': int(np.sum(failed)),
        'jae_faults': int(np.sum(jae)),
        'nis_mean': float(np.nanmean(nis)),
        'nis_track_mean': float(np.nanmean(nis_track)),
        'nees_mean': float(np.nanmean(nees)),
        'nees_att_mean': float(np.nanmean(nees_att)),
    }

    print(f"Results for {variant} ({dist_label}):")
    print(f"  Track RMS [arcsec]: p50={summary['track_rms_arcsec']['p50']:.2f}, "
          f"p90={summary['track_rms_arcsec']['p90']:.2f}, "
          f"worst={summary['track_rms_arcsec']['worst']:.2f}, "
          f"mean={summary['track_rms_arcsec']['mean']:.2f}")
    print(f"  Track RMS [deg]:    p50={summary['track_rms_deg']['p50']:.5f}, "
          f"p90={summary['track_rms_deg']['p90']:.5f}, "
          f"worst={summary['track_rms_deg']['worst']:.5f}, "
          f"mean={summary['track_rms_deg']['mean']:.5f}")
    print(f"  Settle RMS [arcsec]: p50={summary['settle_rms_arcsec']['p50']:.2f}, "
          f"p90={summary['settle_rms_arcsec']['p90']:.2f}, "
          f"mean={summary['settle_rms_arcsec']['mean']:.2f}")
    print(f"  Max error [arcsec]:  p50={summary['max_error_arcsec']['p50']:.2f}, "
          f"p90={summary['max_error_arcsec']['p90']:.2f}, "
          f"worst={summary['max_error_arcsec']['worst']:.2f}")
    print(f"  NIS mean: {summary['nis_mean']:.2f}, NEES att mean: {summary['nees_att_mean']:.2f}")
    print(f"  Reached track: {summary['reached_track']}/{N}, Failed: {summary['failed']}/{N}, JAE faults: {summary['jae_faults']}")

    tag = "fulldist_N1000" if full_disturbance else "gg_N1000"
    out_file = os.path.join(os.path.dirname(config_file), f"qraukf_result_{variant}_{tag}.json")
    with open(out_file, 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"Saved summary to {out_file}")

    return summary


def main():
    base_dir = os.path.join(os.path.dirname(__file__), '..', 'results_opt')
    variants = ['imu', 'actuator', 'hybrid']

    results = {}
    for var in variants:
        cfg_path = os.path.join(base_dir, f"qraukf_result_{var}.json")
        if not os.path.exists(cfg_path):
            print(f"Warning: {cfg_path} does not exist, skipping.")
            continue
        # Run with all 5 disturbances active
        res_full = run_mc_validation(var, cfg_path, full_disturbance=True, N=1000, seed=42)
        # Run with default disturbances (gravity gradient only)
        res_gg = run_mc_validation(var, cfg_path, full_disturbance=False, N=1000, seed=42)
        results[f"{var}_fulldist"] = res_full
        results[f"{var}_gg"] = res_gg

    combined_path = os.path.join(base_dir, "qraukf_validation_three_variants_N1000.json")
    with open(combined_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nAll validation complete! Combined results saved to {combined_path}")


if __name__ == '__main__':
    main()
