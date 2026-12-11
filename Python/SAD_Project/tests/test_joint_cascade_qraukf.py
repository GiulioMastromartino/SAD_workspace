"""The joint filter/controller harness is always closed loop."""
from SAD_Project.optimization.joint_cascade_qraukf_optimizer import (
    BOOL_NAMES, default_flags, load_start, make_bp)


def test_joint_candidate_wires_controller_and_filter():
    control, k, ki, q = load_start()
    bp = make_bp(control, k, ki, q)
    assert bp.point_error_mode == 2
    assert bp.est_qraukf is True
    assert bp.ctrl_use_est is True
    assert bp.lqg_ordering is True
    assert bp.ctrl_predict is False
    assert bp.track_dt == 0.2
    assert bp.st_secondary == 2
    assert bp.qraukf_n_st_heads == 2
    assert bp.point_roll_max_deg == 90.0
    assert bp.maneuver_t0_s == 600.0
    assert abs(bp.cascade_outer_K - 3.0) < 1e-12
    assert bp.cascade_outer_Ki >= 0.0


def test_joint_flags_do_not_disable_closed_loop():
    control, k, ki, q = load_start()
    flags = default_flags()
    # Even with every optional hand-off switch off, the filter/controller
    # remain in the closed loop.
    for name in BOOL_NAMES:
        flags[name] = False
    bp = make_bp(control, k, ki, q, flags)
    assert bp.est_qraukf is True
    assert bp.att_ukf is True
    assert bp.ctrl_use_est is True
    assert bp.ctrl_predict is False
    assert bp.lqg_ordering is False
