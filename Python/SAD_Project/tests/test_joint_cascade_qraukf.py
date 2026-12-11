"""The joint filter/controller harness must build the intended scenario."""
import numpy as np

from SAD_Project.optimization.joint_cascade_qraukf_optimizer import (
    BOOL_NAMES, default_flags, load_start, make_bp)


def test_joint_candidate_wires_controller_and_filter():
    control, k, q = load_start()
    bp = make_bp(control, k, q)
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


def test_joint_boolean_flags_disable_filter():
    control, k, q = load_start()
    flags = default_flags()
    flags['qraukf_enabled'] = False
    bp = make_bp(control, k, q, flags)
    assert bp.est_qraukf is False
    assert bp.att_ukf is False
    assert bp.ctrl_use_est is False
    assert bp.ctrl_predict is False
    assert bp.lqg_ordering is False
