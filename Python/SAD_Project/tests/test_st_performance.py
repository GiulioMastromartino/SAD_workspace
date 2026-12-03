import numpy as np

from SAD_Project.optimization import st_performance as SP

SOURCE = dict(model=2, catalogue_hz=5.0, rate_gate_deg_s=3.0,
              sigma_rad=1e-4, seeds=[1])

RUN = {
    "hist_st_err1_deg": [10.0, 20.0, np.nan, 30.0, 40.0],
    "hist_st_err2_deg": [12.0, np.nan, 18.0, 32.0, np.nan],
    "hist_st_err_vec": [0.01, 0.0, 0.0,
                        0.02, 0.0, 0.0,
                        np.nan, np.nan, np.nan,
                        0.03, 0.0, 0.0,
                        0.04, 0.0, 0.0],
    "hist_st_valid": [1.0, 1.0, 0.0, 1.0, 1.0],
    "hist_st_diff_err_deg": [5.0, 5.0, 5.0, 5.0, 5.0],
    "est_st_bias_drawn": [0.001, 0.0, 0.0],
    "est_st_bias2_drawn": [0.0, 0.001, 0.0],
    "st_frames_total": [100.0],
    "st_frames_valid": [98.0],
    "st_max_outage_s": [421.0],
    "st_bad_rate": [0.0],
    "st_bad_stars": [0.0],
    "st_bad_sun": [1.0],
    "st_bad_earth": [1.0],
    "st_unacquired": [0.0],
    "st_dropout": [0.0],
    "st_failed": [0.0],
    "st_geom_frac": [0.1],
}


def test_extract_synthetic():
    perf = SP.extract([RUN], SOURCE)
    assert perf["schema"] == SP.SCHEMA
    f1 = perf["evidence"]["frame"]["primary"]
    assert f1["n"] == 4
    assert abs(f1["median"] - 25.0) < 1e-9
    assert np.isfinite(f1["sigma_axis_deg"])
    av = perf["evidence"]["availability"]
    assert abs(av["valid_fraction"] - 0.98) < 1e-12
    assert av["outage_s"]["max"] == 421.0
    m = perf["model"]
    assert m["cadence_hz"] == 5.0
    assert len(m["bias_samples_deg"]["primary"]) == 1
    assert abs(m["bias_samples_deg"]["primary"][0][0]
               - 0.001 * 180.0 / np.pi) < 1e-9
    assert np.isfinite(m["white_sigma_deg"]["primary"])
    # the lag-1 is +1 on the monotone valid sequence
    assert abs(perf["evidence"]["frame"]["lag1_corr"] - 1.0) < 1e-9


def test_save_load_roundtrip(tmp_path):
    perf = SP.extract([RUN], SOURCE)
    p = tmp_path / "st_performance.json"
    SP.save(perf, p)
    q = SP.load(p)
    assert q["schema"] == SP.SCHEMA
    assert q["model"]["cadence_hz"] == 5.0
    assert q["evidence"]["frame"]["primary"]["n"] == 4
    # non-finite values become null in JSON
    assert q["model"]["bias_std_deg"]["primary"][1] is None


def test_fresh_seed_replays_a_whole_calibration_run():
    """Out-of-sample seeds pair the bias with its own white residual.

    The stored ``white_samples_deg`` are the remainder of each calibration
    run's frame error *after that run's own bias*, not zero-mean noise: every
    run carries a residual offset of a few arcseconds.  A fresh seed must
    therefore replay the bias and the residual from the *same* run block.  The
    old fallback pooled all residuals and inflated the frame median by ~3.9"
    (seed 7100: 17.6" pooled vs 12.1" paired).  The threshold is below the
    pooled level and above the paired level so the regression is caught.
    """
    import json
    import os
    import sys

    sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'python'))
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

    import numpy as np
    import sad_py

    import SAD_Project.optimization.bank_optimizer as B
    import SAD_Project.optimization.bank_params as BP

    root = os.path.join(os.path.dirname(__file__), '..')
    vector = os.path.join(root, 'results_opt', 'bank_result_bank4_twohead_v2.json')
    perf_path = os.path.join(root, 'results_opt', 'st_performance_v2.json')
    J = json.load(open(vector))
    names, _, _ = BP.space(4)
    th = np.array([J['params'][n] for n in names], float)
    bp = B._bp(th, 4, True, st_performance=SP.load(perf_path))
    bp.track_dt = 0.2
    bp.record_history = True
    bp.imu_model = 2
    bp.st_secondary = 2
    bp.st2_mount_cant_deg = 100.0
    bp.st2_mount_azim_deg = 180.0
    bp.qraukf_n_st_heads = 2
    r = sad_py.run_mission_batch(1, 7100, bp)
    e = np.asarray(r['hist_st_err1_deg'], float)
    e = e[np.isfinite(e)]
    median_as = float(np.median(e) * 3600.0)
    assert median_as < 15.0, (
        'fresh seed 7100 frame median %.1f": the replica has fallen back to '
        'pooled white samples instead of replaying a whole calibration run'
        % median_as)