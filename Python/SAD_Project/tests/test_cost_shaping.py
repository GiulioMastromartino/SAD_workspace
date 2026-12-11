"""Tests for the piecewise box/cone optimizer cost and the requirement rule."""
import math

import numpy as np
import pytest

from SAD_Project.core import config as C
from SAD_Project.optimization.objective import (VIOLATION_COST, reduce_costs,
                                                threshold_cost)


def test_threshold_cost_quadratic_inside_exponential_outside():
    # Quadratic branch: (value/limit)^2, so 5 km -> 1 and 2.5 km -> 0.25.
    assert threshold_cost(0.0, 5.0) == pytest.approx(0.0)
    assert threshold_cost(2.5, 5.0) == pytest.approx(0.25)
    assert threshold_cost(5.0, 5.0) == pytest.approx(1.0)

    # Outside: exp(rate * (value/limit - 1)); continuous at the boundary.
    rate = float(C.COST_EXP_RATE)
    assert threshold_cost(7.5, 5.0, 1.0, rate) == pytest.approx(math.exp(rate * 0.5))
    assert threshold_cost(10.0, 5.0, 1.0, rate) == pytest.approx(math.exp(rate))

    # The exponential branch is capped: a grossly violated requirement must
    # not produce a cost of 1e8 and wreck the CMA-ES covariance update.
    assert threshold_cost(1e3, 5.0, 1.0, rate, cap=VIOLATION_COST) == pytest.approx(VIOLATION_COST)


def _res(box, cone, rate=1, reached=1, failed=0, final_rate=0.0):
    return {
        'final_rate': np.array([final_rate]),
        'fuel_used': np.array([0.0]),
        'box_max': np.array([box]),
        'track_ang_max': np.array([cone]),
        'reached_track': np.array([reached]),
        'failed': np.array([failed]),
        'slew_settle': np.array([4.0]),
    }


def test_reduce_costs_scores_the_control_cost_inside_the_requirements(monkeypatch):
    """Inside every requirement the score is the control cost (rate + cone)."""
    monkeypatch.setattr(C, 'POINT_MODE', 0, raising=False)
    rate = float(C.COST_EXP_RATE)
    inside = 0.5 * float(C.SUN_KEEP_IN_CONE_DEG)
    costs, run_data = reduce_costs(_res(box=2.0, cone=inside, final_rate=1e-5))
    expected = 1e-5 + threshold_cost(inside, C.SUN_KEEP_IN_CONE_DEG, rate=rate)
    assert costs[0] == pytest.approx(expected)
    assert run_data[0]['why'] == ''
    # the box term is reported but not charged
    assert run_data[0]['box_cost'] == pytest.approx(threshold_cost(2.0, C.ORBIT_BOX_KM, rate=rate))


@pytest.mark.parametrize("box,cone,reached,failed,why", [
    (10.0, 3.0, 1, 0, 'box'),      # radius box outside the limit (REQ-001)
    (2.0, 20.0, 1, 0, 'cone'),     # sun cone outside the limit
    (2.0, 0.1, 0, 0, 'not_reached'),
    (2.0, 0.1, 1, 1, 'failed'),
])
def test_reduce_costs_charges_a_hard_penalty_for_every_requirement_violation(
        box, cone, reached, failed, why, monkeypatch):
    """Requirements are constraints, not cost terms: each violation costs the same."""
    monkeypatch.setattr(C, 'POINT_MODE', 0, raising=False)
    costs, run_data = reduce_costs(_res(box=box, cone=cone, reached=reached, failed=failed))
    assert costs[0] == pytest.approx(VIOLATION_COST)
    assert run_data[0]['why'] == why


@pytest.mark.parametrize("limit", [C.ORBIT_BOX_KM, C.SUN_KEEP_IN_CONE_DEG])
def test_threshold_cost_is_continuous_at_box_and_cone_edges(limit):
    """Both branches must meet at the 5 km and 15 deg boundaries."""
    rate = float(C.COST_EXP_RATE)
    at_edge = threshold_cost(limit, limit, 1.0, rate)
    assert at_edge == pytest.approx(1.0)
    assert threshold_cost(limit - 1e-9, limit, 1.0, rate) == pytest.approx(1.0, abs=2e-8)
    assert threshold_cost(limit + 1e-9, limit, 1.0, rate) == pytest.approx(1.0, abs=2e-8)


def test_reduce_costs_ground_combines_p50_and_p95(monkeypatch):
    """The ground objective is p50 <= 10 m and p95 <= 120 m."""
    rate = float(C.COST_EXP_RATE)
    res = _res(box=2.0, cone=0.5, final_rate=1e-5)
    res['point_ang_rms'] = np.array([0.5])
    res['point_ground_p50_m'] = np.array([5.0])
    res['point_ground_p95_m'] = np.array([50.0])
    monkeypatch.setattr(C, 'POINT_MODE', 1, raising=False)
    monkeypatch.setattr(C, 'POINT_COST_MODE', 'ground', raising=False)
    monkeypatch.setattr(C, 'EARTH_POINT_GROUND_P50_LIMIT_M', 10.0, raising=False)
    monkeypatch.setattr(C, 'EARTH_POINT_GROUND_LIMIT_M', 120.0, raising=False)

    costs, run_data = reduce_costs(res)
    expected = (1e-5 + threshold_cost(5.0, 10.0, rate=rate)
                + threshold_cost(50.0, 120.0, rate=rate))
    assert costs[0] == pytest.approx(expected)
    assert run_data[0]['point_cost_mode'] == 'ground'
    assert run_data[0]['ground_p50_m'] == pytest.approx(5.0)
    assert run_data[0]['ground_p95_m'] == pytest.approx(50.0)
    assert run_data[0]['point_p50_cost'] == pytest.approx(threshold_cost(5.0, 10.0, rate=rate))
    assert run_data[0]['point_p95_cost'] == pytest.approx(threshold_cost(50.0, 120.0, rate=rate))

    # Both ground limits are hard constraints; p95 alone is enough to fail.
    res['point_ground_p95_m'] = np.array([150.0])
    costs, run_data = reduce_costs(res)
    assert costs[0] == pytest.approx(VIOLATION_COST)
    assert run_data[0]['why'] == 'ground'

    # A p50 violation fails even when p95 is inside its limit.
    res['point_ground_p50_m'] = np.array([15.0])
    res['point_ground_p95_m'] = np.array([50.0])
    costs, run_data = reduce_costs(res)
    assert costs[0] == pytest.approx(VIOLATION_COST)
    assert run_data[0]['why'] == 'ground'

    # Floor exposes the sum of both normalized excesses.
    costs, run_data = reduce_costs(res, floor=True)
    assert costs[0] == pytest.approx(1e-5 + 15.0 / 10.0 + 50.0 / 120.0)
    assert run_data[0]['why'] == 'ground_floor'
