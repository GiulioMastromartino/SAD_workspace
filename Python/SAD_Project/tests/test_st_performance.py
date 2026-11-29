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