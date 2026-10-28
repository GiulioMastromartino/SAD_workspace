"""Tests for the estimator-only tuning kernel."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'python'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import sad_py
from SAD_Project.optimization.objective import build_batch_params
from SAD_Project.optimization.params import DEFAULTS
from SAD_Project.optimization.est_params import VARIANT_CODE


def _bp(filter_name, variant, sensor_set='realistic'):
    bp, _ = build_batch_params(np.array(DEFAULTS, float), disperse=False,
                               timing=False, estimator=True)
    bp.att_ukf = True
    bp.est_qraukf = (filter_name == 'qraukf')
    bp.est_variant = VARIANT_CODE[variant]
    if sensor_set == 'realistic':
        bp.star_tracker_model = 1
        bp.imu_model = 1
    else:
        bp.star_tracker_model = 0
        bp.imu_model = 0
    return bp


def _options(record=False):
    opt = sad_py.EstimatorKernelOptions()
    opt.dt = 0.1
    opt.t_end = 30.0
    opt.t_detumble = 5.0
    opt.t_slew = 12.0
    opt.profile_dispersion = 0.05
    opt.record_history = record
    return opt


def test_est_kernel_all_variants_and_filters_are_finite():
    for filter_name in ('ukf', 'qraukf'):
        for variant in ('imu', 'actuator', 'hybrid'):
            res = sad_py.run_estimator_kernel(
                2, 7, _bp(filter_name, variant), _options())
            for key in ('est_att_rms', 'est_att_rms_track',
                        'est_att_rms_settle', 'est_att_post_rms'):
                vals = np.array(res[key], float)
                assert vals.size == 2
                assert np.all(np.isfinite(vals)), (filter_name, variant, key, vals)
            assert np.all(np.array(res['est_nis_mean'], float) >= 0.0)


def test_est_kernel_is_insensitive_to_controller_gains():
    bp_a = _bp('qraukf', 'hybrid')
    bp_b = _bp('qraukf', 'hybrid')
    bp_b.detumble_K *= 3.0
    bp_b.slew_P *= 0.25
    bp_b.track_Ki += 0.5
    bp_b.tau_max *= 0.5
    a = sad_py.run_estimator_kernel(3, 123, bp_a, _options())
    b = sad_py.run_estimator_kernel(3, 123, bp_b, _options())
    for key in ('est_att_rms_track', 'est_att_rms_settle', 'est_nis_mean',
                'est_nees_mean'):
        assert np.allclose(a[key], b[key], equal_nan=True), key


def test_est_kernel_is_reproducible_and_history_is_complete():
    opt = _options(record=True)
    a = sad_py.run_estimator_kernel(1, 99, _bp('ukf', 'imu'), opt)
    b = sad_py.run_estimator_kernel(1, 99, _bp('ukf', 'imu'), opt)
    assert a['has_history'] and b['has_history']
    assert np.allclose(a['hist_err_deg'], b['hist_err_deg'], equal_nan=True)
    n = len(a['hist_t'])
    assert n == int(round(opt.t_end / opt.dt)) + 1
    for key in ('hist_nis', 'hist_nees', 'hist_nees_att', 'hist_q_hat',
                'hist_q_meas', 'hist_st_valid', 'hist_phase'):
        assert len(a[key]) == (4 * n if key == 'hist_q_hat' else
                               4 * n if key == 'hist_q_meas' else n)
    t = np.array(a['hist_t'], float)
    err = np.array(a['hist_err_deg'], float)
    late = t > opt.t_slew + 10.0
    assert np.all(np.isfinite(err[late]))
    assert np.any(np.isfinite(np.array(a['hist_nis'], float)[late]))
    assert np.any(np.isfinite(np.array(a['hist_nees'], float)[late]))
    assert np.any(np.isfinite(np.array(a['hist_nees_att'], float)[late]))
    # The terminal sample is at t_end.
    assert abs(a['hist_t'][-1] - opt.t_end) < 1e-12


def test_est_kernel_track_phase_excludes_the_slew_blend():
    opt = _options(record=True)
    res = sad_py.run_estimator_kernel(1, 5, _bp('ukf', 'imu'), opt)
    t = np.array(res['hist_t'])
    phase = np.array(res['hist_phase'])
    # The 10 s blend after t_slew belongs to the settle score.
    assert np.all(phase[t < opt.t_detumble] == 0)
    assert np.all(phase[(t >= opt.t_detumble) & (t < opt.t_slew + 10.0)] == 1)
    assert np.all(phase[t >= opt.t_slew + 10.0] == 2)


def test_degenerate_zero_length_slew_does_not_break_the_profile():
    # t_slew == t_detumble is clamped internally to a 10 s slew; the filter
    # should still initialize and track instead of seeing a step in the rate.
    opt = _options()
    opt.t_detumble = 5.0
    opt.t_slew = 5.0
    opt.t_end = 40.0
    res = sad_py.run_estimator_kernel(1, 17, _bp('ukf', 'actuator', 'basilisk'), opt)
    assert np.isfinite(res['est_att_rms_track'][0])
    assert res['est_att_rms_track'][0] < 1.0


# ---------------------------------------------------------------------------
# QRAUKF-002 WP1/WP2: segmented runs and the exposed innovation
# ---------------------------------------------------------------------------
def _qra_bp(theta=None):
    from SAD_Project.optimization.qraukf_params import tuned_theta
    from SAD_Project.optimization.est_kernel_optimizer import make_batch_params
    th = tuned_theta('imu') if theta is None else theta
    return make_batch_params(th, 'qraukf', 'imu', 'realistic')


def _seg(bp, n):
    s = sad_py.EstimatorKernelSegment()
    s.bp = bp
    s.n_steps = int(n)
    return s


def test_segmented_matches_single_segment():
    opt = _options(record=True)
    bp = _qra_bp()
    n = int(round(opt.t_end / opt.dt))
    single = sad_py.run_estimator_kernel(1, 11, bp, opt)

    one = sad_py.run_estimator_kernel_segmented(1, 11, [_seg(bp, n)], opt)
    assert single['est_att_rms'] == one['est_att_rms']
    for key in ('hist_t', 'hist_q', 'hist_q_hat', 'hist_nis', 'hist_innov',
                'hist_r_diag', 'hist_S', 'hist_omega'):
        assert np.array_equal(np.array(single[key]), np.array(one[key]),
                              equal_nan=True), key

    # Splitting the same run in two with identical parameters is also
    # bit-identical: nothing is reset at a boundary.
    cut = n // 3
    two = sad_py.run_estimator_kernel_segmented(
        1, 11, [_seg(bp, cut), _seg(bp, n - cut)], opt)
    assert single['est_att_rms'] == two['est_att_rms']
    for key in ('hist_q_hat', 'hist_nis', 'hist_innov'):
        assert np.array_equal(np.array(single[key]), np.array(two[key]),
                              equal_nan=True), key


def test_segment_boundary_keeps_filter_state():
    opt = _options(record=True)
    bp = _qra_bp()
    from SAD_Project.optimization.qraukf_params import tuned_theta
    th = tuned_theta('imu').copy()
    th[2] *= 100.0            # q_obs: 100x larger in the second segment
    bp2 = _qra_bp(th)
    assert bp2.qraukf_q_obs > 50.0 * bp.qraukf_q_obs

    n = int(round(opt.t_end / opt.dt))
    cut = n // 2
    res = sad_py.run_estimator_kernel_segmented(
        1, 13, [_seg(bp, cut), _seg(bp2, n - cut)], opt)
    r = np.array(res['hist_r_diag']).reshape(-1, 3)
    before = r[:cut + 1]
    after = r[cut + 1:]
    b = before[np.isfinite(before[:, 0])][-1]
    a = after[np.isfinite(after[:, 0])][0]
    # A reset at the boundary would set r_diag to the new q_obs (100x the
    # old value).  Carrying the state over keeps it within a few percent.
    assert np.all(a < 10.0 * b), (a, b)


def test_innovation_history_reproduces_nis():
    opt = _options(record=True)
    res = sad_py.run_estimator_kernel(1, 21, _qra_bp(), opt)
    n = len(res['hist_t'])
    assert len(res['hist_innov']) == 3 * n
    assert len(res['hist_r_diag']) == 3 * n
    assert len(res['hist_S']) == 9 * n

    innov = np.array(res['hist_innov']).reshape(-1, 3)
    S = np.array(res['hist_S']).reshape(-1, 3, 3)
    nis = np.array(res['hist_nis'])
    ok = np.isfinite(nis) & np.isfinite(innov[:, 0])
    assert ok.sum() > 10
    rec = np.einsum('ni,nij,nj->n', innov[ok], np.linalg.inv(S[ok]),
                    innov[ok])
    assert np.max(np.abs(rec - nis[ok])) < 1e-9


def test_innovation_history_is_aligned_for_att_ukf():
    # AttUkf does not expose an innovation; the arrays must still be the right
    # length and NaN, so a mixed diagnostics script cannot misalign them.
    opt = _options(record=True)
    res = sad_py.run_estimator_kernel(1, 3, _bp('ukf', 'imu'), opt)
    n = len(res['hist_t'])
    assert len(res['hist_innov']) == 3 * n
    assert np.all(np.isnan(np.array(res['hist_innov'], float)))
    assert np.all(np.isnan(np.array(res['hist_S'], float)))

