"""Regression tests for the REQ-001 work.

* the production (L1) allocator delivers the *whole* commanded wrench -- the
  legacy pseudo-inverse + clamp path delivered exactly 50% of it;
* the L1 solution is propellant-optimal (never more thrust than the legacy
  path for the same wrench);
* the torque-only allocation still asks for zero net force, so the attitude
  loop does not perturb the orbit by itself;
* the dispersion draws are common random numbers: the same seed gives the
  same runs whatever N is, and the run-to-run draws are independent.
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'python'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import sad_py
from SAD_Project.core import config as C
from SAD_Project.optimization.objective import build_batch_params
from SAD_Project.optimization.params import DEFAULTS


def _params():
    tp = sad_py.ThrusterParams()
    tp.n = len(C.THRUSTER_POS)
    tp.pos = [list(p) for p in C.THRUSTER_POS]
    tp.dir = [list(d) for d in C.THRUSTER_DIR]
    tp.tmax = list(C.THRUSTER_TMAX)
    tp.isp = C.ISP_JET
    tp.g0 = C.G0
    return tp


def _allocator():
    tp = _params()
    al = sad_py.ThrusterAllocator()
    sad_py.thruster_allocator_init(al, tp)
    return al, tp


def _wrench(u):
    pos = np.array(C.THRUSTER_POS)
    dir = np.array(C.THRUSTER_DIR)
    u = np.asarray(u, dtype=float)
    f = (u[:, None] * dir).sum(axis=0)
    t = (u[:, None] * np.cross(pos, dir)).sum(axis=0)
    return f, t


@pytest.mark.parametrize("cmd", [
    [1e-4, 0.0, 0.0],
    [0.0, 1e-4, 0.0],
    [0.0, 0.0, 1e-4],
    [5e-5, -3e-5, 2e-5],
])
def test_l1_allocator_delivers_the_whole_commanded_wrench(cmd):
    al, tp = _allocator()
    u = np.array(sad_py.thruster_allocate_l1(al, tp, [0, 0, 0], list(cmd)))
    _, t = _wrench(u)
    assert np.allclose(t, np.array(cmd), rtol=1e-9, atol=1e-12)
    assert np.all(u >= 0.0), "a jet may never be asked to push backwards"


def test_legacy_allocator_only_delivers_half_the_wrench():
    """The reason the L1 allocator exists: the clamp halves the wrench."""
    al, tp = _allocator()
    cmd = [5e-5, -3e-5, 2e-5]
    u = np.array(sad_py.thruster_allocate_cached(al, tp, [0, 0, 0], list(cmd)))
    _, t = _wrench(u)
    assert np.allclose(t, 0.5 * np.array(cmd), rtol=1e-6, atol=1e-12)


def test_l1_allocator_is_not_more_expensive_per_unit_of_wrench():
    """Same delivered torque must not cost more propellant than the legacy path.

    The legacy path delivers half the wrench *and* spends half the propellant,
    so the comparison has to be made per unit of delivered torque.
    """
    al, tp = _allocator()
    for cmd in ([0.02, 0.01, 0.03], [0.05, -0.02, 0.01], [0.001, 0.001, 0.001]):
        u_l1 = np.array(sad_py.thruster_allocate_l1(al, tp, [0, 0, 0], list(cmd)))
        u_legacy = np.array(sad_py.thruster_allocate_cached(al, tp, [0, 0, 0], list(cmd)))
        _, t_l1 = _wrench(u_l1)
        _, t_legacy = _wrench(u_legacy)
        eff_l1 = u_l1.sum() / max(np.linalg.norm(t_l1), 1e-30)
        eff_legacy = u_legacy.sum() / max(np.linalg.norm(t_legacy), 1e-30)
        assert eff_l1 <= eff_legacy * (1 + 1e-9)


def test_l1_allocator_is_thrust_optimal_for_a_pure_force():
    """A jet's thrust is the force it makes, so |F| is the propellant floor."""
    al, tp = _allocator()
    for f in (0.1, 0.5, 1.0):
        u = np.array(sad_py.thruster_allocate_l1(al, tp, [f, 0.0, 0.0], [0, 0, 0]))
        assert u.sum() == pytest.approx(f, rel=1e-9)


def test_torque_only_allocation_asks_for_no_net_force():
    """The attitude loop must not push the spacecraft along the orbit."""
    al, tp = _allocator()
    for cmd in ([1e-4, 0, 0], [0, 1e-4, 0], [5e-5, -3e-5, 2e-5]):
        u = np.array(sad_py.thruster_allocate_l1(al, tp, [0, 0, 0], list(cmd)))
        f, _ = _wrench(u)
        assert np.allclose(f, 0.0, atol=1e-12)


def test_l1_allocator_can_translate():
    """Option (b) needs translation authority: 1 N along a body axis."""
    al, tp = _allocator()
    u = np.array(sad_py.thruster_allocate_l1(al, tp, [0.5, 0.0, 0.0], [0, 0, 0]))
    f, t = _wrench(u)
    assert np.allclose(f, [0.5, 0.0, 0.0], atol=1e-12)
    assert np.allclose(t, 0.0, atol=1e-12)


def test_l1_allocator_respects_the_thrust_limit():
    al, tp = _allocator()
    u = np.array(sad_py.thruster_allocate_l1(al, tp, [0, 0, 0], [0, 0, 0.2]))
    assert u.max() <= max(C.THRUSTER_TMAX) + 1e-12


def test_dispersion_is_common_random_numbers_and_independent_of_n():
    """Run i must see the same dispersion whatever N is (CRN)."""
    bp, _ = build_batch_params(np.array(DEFAULTS, float))
    bp.track_embedded = False
    r10 = sad_py.run_mission_batch(10, 123, bp)
    r25 = sad_py.run_mission_batch(25, 123, bp)
    assert np.allclose(np.array(r10['box_max']), np.array(r25['box_max'])[:10], rtol=1e-12, atol=1e-9)
    # and the runs are independent of each other
    b = np.array(r25['box_max'])
    assert np.std(b) > 0.0


def test_mission_closes_with_the_production_defaults():
    bp, _ = build_batch_params(np.array(DEFAULTS, float))
    bp.track_embedded = False
    res = sad_py.run_mission_batch(3, 42, bp)
    assert int(np.sum(res['failed'])) == 0
    assert int(np.sum(res['reached_track'])) == 3
    # The pointing requirement depends on the target mode, and so does the KPI
    # that measures it: `track_ang_*` is the Sun-keeping angle (body +X vs Sun),
    # which an Earth-target mission does not constrain at all -- measuring it
    # against the 1 deg Earth cone fails on a mission that points perfectly.
    if int(getattr(C, 'POINT_MODE', 0)) == 1:
        # point_cone_max is already in degrees (the *_rms/mean pointing
        # quantities are in radians -- do not mix them)
        assert float(np.max(res['point_cone_max'])) < C.EARTH_POINT_CONE_DEG
    else:
        assert float(np.max(res['track_ang_max'])) < C.SUN_KEEP_IN_CONE_DEG
    assert float(np.max(res['box_max'])) < C.ORBIT_BOX_KM
