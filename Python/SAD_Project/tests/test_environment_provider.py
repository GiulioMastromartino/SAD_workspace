"""Contract tests for the live environment provider (rho / B injection).

The provider is how a real NRLMSISE-00/JB2008 density and an IGRF-13 field
reach the disturbance aggregator: ``run_mission_batch`` installs it on every
run and the plant calls it once per control interval.  These tests pin the
contract that matters to callers:

  * no provider / a provider that injects nothing is bit-identical to the
    built-in fallbacks (so the feature cannot perturb existing results);
  * the provider sees the live plant state and the clock;
  * an injected density and an injected field actually change the run;
  * malformed returns are rejected, not silently ignored.
"""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
import sad_py  # noqa: E402

R_ORBIT = 6378.137e3 + 520e3
V_CIRC = 7602.0
KEYS = ("fuel_used", "box_max", "orbit_err", "final_rate",
        "track_ang_mean", "track_ang_max")


def _params():
    return sad_py.prefire_batch_params()


def _batch(bp, env=None, n=1, seed=2026):
    return sad_py.run_mission_batch(n, seed, bp, None, env)


def _assert_all_equal(a, b):
    for k in KEYS:
        assert np.array_equal(np.array(a[k]), np.array(b[k])), k


def _assert_any_different(a, b):
    for k in KEYS:
        if not np.array_equal(np.array(a[k]), np.array(b[k])):
            return
    raise AssertionError("provider had no effect on any KPI")


def test_identity_provider_is_bit_identical_to_the_fallback():
    bp = _params()
    base = _batch(bp)
    _assert_all_equal(base, _batch(bp, lambda t, r, v: None))
    _assert_all_equal(base, _batch(bp, lambda t, r, v: (None, None)))


def test_provider_sees_the_live_plant_state():
    seen = []

    def env(t, r, v):
        seen.append((t, float(np.linalg.norm(r)), float(np.linalg.norm(v))))
        return None, None

    _batch(_params(), env)

    # One call per control interval: a few hundred settle steps plus the
    # two-orbit track phase (~11.4e3 s at dt_track = 1 s).
    assert len(seen) > 1000

    ts = [s[0] for s in seen]
    assert ts[0] == 0.0
    assert all(b >= a for a, b in zip(ts, ts[1:]))
    assert ts[-1] > 10_000.0

    radii = np.array([s[1] for s in seen])
    speeds = np.array([s[2] for s in seen])
    assert np.all(np.abs(radii - R_ORBIT) < 10e3)
    assert np.all(np.abs(speeds - V_CIRC) < 200.0)


def test_injected_density_changes_the_run():
    bp = _params()
    base = _batch(bp)

    # Solar-max NRLMSISE-00/JB2008-representative density.  It is ~5x the
    # prefire fallback, so the drag force and the propagated state must move.
    dense = _batch(bp, lambda t, r, v: (1.2e-12, None))
    _assert_any_different(base, dense)


def test_injected_magnetic_field_changes_the_run():
    bp = _params()
    base = _batch(bp)

    # 3e-4 T is an order of magnitude above any real LEO field: the point is
    # that the sample reaches the dipole torque, not that it is realistic.
    strong = _batch(bp, lambda t, r, v: (None, np.array([0.0, 0.0, 3.0e-4])))
    _assert_any_different(base, strong)


def test_injected_solar_flux_changes_the_run():
    bp = _params()
    base = _batch(bp)

    # A 25% flux change moves the SRP force by 25%.
    bright = _batch(bp, lambda t, r, v: (None, None, 1700.0))
    _assert_any_different(base, bright)


def test_provider_may_return_a_disturbance_input():
    bp = _params()

    def as_input(t, r, v):
        u = sad_py.DisturbanceInput()
        u.rho = 5.0e-13
        return u

    def as_tuple(t, r, v):
        return 5.0e-13, None

    _assert_all_equal(_batch(bp, as_input), _batch(bp, as_tuple))


def test_provider_rejects_malformed_returns():
    bp = _params()

    with pytest.raises(TypeError):
        _batch(bp, lambda t, r, v: 1.0)

    with pytest.raises(ValueError):
        _batch(bp, lambda t, r, v: (1.0,))

    with pytest.raises(ValueError):
        _batch(bp, lambda t, r, v: (1.0, None, 1361.0, False, "extra"))
