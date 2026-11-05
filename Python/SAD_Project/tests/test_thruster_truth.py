"""Thruster truth model: per-run misalignment and per-command thrust noise."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import sad_py
from SAD_Project.core import config as C


def _params(truth=False, seed=1234, sigma_thrust=0.0, sigma_bias=0.0,
            sigma_misalign_deg=0.5):
    tp = sad_py.ThrusterParams()
    tp.n = len(C.THRUSTER_POS)
    tp.pos = [np.array(p, dtype=float) for p in C.THRUSTER_POS]
    tp.dir = [np.array(d, dtype=float) for d in C.THRUSTER_DIR]
    tp.tmax = list(C.THRUSTER_TMAX)
    tp.isp = C.ISP_JET
    tp.g0 = C.G0
    tp.truth.enabled = truth
    tp.truth.seed = seed
    tp.truth.sigma_thrust = sigma_thrust
    tp.truth.sigma_thrust_bias = sigma_bias
    tp.truth.sigma_misalign_deg = sigma_misalign_deg
    return tp


def _nominal_force(u, tp):
    dirs = np.array([np.array(d, dtype=float) for d in tp.dir])
    return (np.asarray(u)[:, None] * dirs).sum(axis=0)


def test_truth_default_is_off_and_ideal_step_is_unchanged():
    tp = _params(truth=False)
    st = sad_py.ThrusterState()
    sad_py.thruster_init(st, tp)

    u = np.full(tp.n, 0.2)
    inp = sad_py.ThrusterInput()
    inp.u = u.tolist()
    inp.dt = 0.1
    out = sad_py.ThrusterOutput()
    sad_py.thruster_step(inp, st, out, 0.1)

    expected = _nominal_force(u * np.array(tp.tmax), tp)
    assert np.allclose(out.force_b, expected)
    assert np.allclose(st.params.dir, np.array(tp.dir))


def test_misalignment_is_drawn_once_per_run_and_is_reproducible():
    tp = _params(truth=True, seed=77, sigma_misalign_deg=0.5)
    a = sad_py.ThrusterState()
    b = sad_py.ThrusterState()
    sad_py.thruster_init(a, tp)
    sad_py.thruster_init(b, tp)

    dir_a = np.array([np.array(d, dtype=float) for d in a.params.dir])
    dir_b = np.array([np.array(d, dtype=float) for d in b.params.dir])
    nominal = np.array([np.array(d, dtype=float) for d in tp.dir])
    nominal /= np.linalg.norm(nominal, axis=1, keepdims=True)

    assert np.allclose(dir_a, dir_b)
    # The perturbation is small but definitely not the identity.
    angle_deg = np.degrees(np.arccos(np.clip(
        np.sum(dir_a * nominal, axis=1), -1.0, 1.0)))
    assert np.all(angle_deg < 3.0)
    assert np.max(angle_deg) > 0.05
    assert np.allclose(np.linalg.norm(dir_a, axis=1), 1.0)


def test_a_different_seed_gives_a_different_misalignment():
    tp = _params(truth=True, seed=1, sigma_misalign_deg=0.5)
    a = sad_py.ThrusterState()
    sad_py.thruster_init(a, tp)
    tp.truth.seed = 2
    b = sad_py.ThrusterState()
    sad_py.thruster_init(b, tp)

    dir_a = np.array([np.array(d, dtype=float) for d in a.params.dir])
    dir_b = np.array([np.array(d, dtype=float) for d in b.params.dir])
    assert not np.allclose(dir_a, dir_b)


def test_torque_only_truth_manoeuvre_has_residual_force():
    """The whole point of the misalignment: a pure-torque command is not
    force-neutral on the real thruster block."""
    tp = _params(truth=True, seed=5, sigma_thrust=0.0,
                 sigma_bias=0.0, sigma_misalign_deg=0.5)
    al = sad_py.ThrusterAllocator()
    sad_py.thruster_allocator_init(al, tp)

    torque = [0.05, -0.02, 0.03]
    u = np.array(sad_py.thruster_allocate_l1(al, tp, [0, 0, 0], torque))
    # The nominal block really is force-neutral.
    assert np.allclose(_nominal_force(u, tp), 0.0, atol=1e-12)

    st = sad_py.ThrusterState()
    sad_py.thruster_init(st, tp)
    inp = sad_py.ThrusterInput()
    inp.u = (u / np.array(tp.tmax)).tolist()
    inp.dt = 0.1
    out = sad_py.ThrusterOutput()
    sad_py.thruster_step(inp, st, out, 0.1)

    assert np.linalg.norm(out.force_b) > 1.0e-7
    assert np.linalg.norm(out.torque_b) > 0.0


def test_thrust_noise_varies_between_commands_and_is_seeded():
    def run(seed):
        tp = _params(truth=True, seed=seed, sigma_thrust=0.05,
                     sigma_bias=0.0, sigma_misalign_deg=0.0)
        st = sad_py.ThrusterState()
        sad_py.thruster_init(st, tp)
        inp = sad_py.ThrusterInput()
        inp.u = (np.full(tp.n, 0.5)).tolist()
        inp.dt = 0.1
        out = sad_py.ThrusterOutput()
        sad_py.thruster_step(inp, st, out, 0.1)
        return np.array(out.force_b)

    a = run(11)
    b = run(11)
    c = run(12)
    assert np.allclose(a, b)
    assert not np.allclose(a, c)


def test_prefire_batch_enables_truth_model():
    bp = sad_py.prefire_batch_params()
    assert bp.thruster_truth.enabled
    assert bp.thruster_truth.sigma_thrust > 0.0
    assert bp.thruster_truth.sigma_misalign_deg > 0.0
    assert bp.thruster_truth.seed == 0
