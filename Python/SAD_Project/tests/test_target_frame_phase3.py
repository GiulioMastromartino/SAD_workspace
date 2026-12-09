"""Phase 3 task-space control helper parity tests."""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, '..')
sys.path.insert(0, os.path.join(HERE, '..'))
sys.path.insert(0, os.path.join(HERE, '..', '..'))

import sad_py
import SAD_Project.optimization.pointing_map as PM


def _J():
    # A representative anisotropic Jacobian [m/rad].
    return np.array([[2.0e6, 0.3e6, -0.1e6],
                     [0.2e6, 8.0e6, 0.4e6]])


def test_task_rotation_cpp_python_parity():
    J = _J()
    for e in ((100.0, -250.0), (-30.0, 40.0)):
        py = PM.task_ground_rotation(J, e[0], e[1], 1e-6, 1.0, 1.0)
        cpp = np.asarray(sad_py.task_ground_rotation(
            J, e[0], e[1], 1e-6, 1.0, 1.0))
        assert np.allclose(py, cpp, atol=1e-12, rtol=1e-12)


def test_task_rotation_reduces_ground_error():
    J = _J()
    e = np.array([100.0, -250.0])
    u = PM.task_ground_rotation(J, e[0], e[1], 1e-6, 1.0, 1.0)
    achieved = J @ u
    assert np.linalg.norm(achieved - e) < 1e-3 * max(1.0, np.linalg.norm(e))