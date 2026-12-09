"""Phase 1 parity and geometry tests for the target-frame pointing work."""
import json
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, '..')
sys.path.insert(0, os.path.join(HERE, '..'))
sys.path.insert(0, os.path.join(HERE, '..', '..'))

import sad_py
import SAD_Project.optimization.pointing_map as PM
from SAD_Project.optimization import bank_optimizer as B

LON = float(PM.C.EARTH_TARGET_LON_DEG)
LAT = float(PM.C.EARTH_TARGET_LAT_DEG)
BANK = os.path.join(ROOT, 'results_opt', 'bank_result_bank4_twohead_v2.json')


def _target_frame():
    T = PM.target_ecef()
    n = np.array([np.cos(np.radians(LAT)) * np.cos(np.radians(LON)),
                  np.cos(np.radians(LAT)) * np.sin(np.radians(LON)),
                  np.sin(np.radians(LAT))])
    e1 = np.cross(n, [0.0, 0.0, 1.0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(n, e1)
    return T, n, e1, e2


def _state(offset_m, altitude_m=500e3):
    T, n, e1, _ = _target_frame()
    r = T + altitude_m * n + offset_m * e1
    u = T - r
    u /= np.linalg.norm(u)
    return r, u


def _cpp(r, u, t=0.0, floor=1.0):
    return sad_py.ground_pointing_eci(t, r, u, LON, LAT, floor)


def test_jacobian_cpp_python_parity():
    for off in (0.8e6, 1.5e6, 2.5e6):
        r, u = _state(off)
        p = PM.ground_pointing(0.0, r, u, floor_deg=1.0)
        c = _cpp(r, u)
        assert p['valid'] and c['valid']
        assert abs(p['ground_cross_m'] - c['ground_cross_m']) <= 1e-6
        assert abs(p['ground_inplane_m'] - c['ground_inplane_m']) <= 1e-6
        assert abs(p['range_m'] - c['range_m']) <= 1e-6
        assert np.allclose(p['J'], np.asarray(c['J']), atol=1e-5, rtol=1e-10)


def test_flat_earth_singular_values():
    for off in (0.8e6, 1.5e6, 2.5e6):
        r, u = _state(off)
        p = PM.ground_pointing(0.0, r, u, floor_deg=0.0)
        sv = np.linalg.svd(p['J'], compute_uv=False)
        sin_el = abs(np.dot(u, _target_frame()[1]))
        expected = np.array([p['range_m'] / sin_el, p['range_m']])
        assert np.allclose(np.sort(sv), np.sort(expected), rtol=2e-4)


def test_roll_about_boresight_is_null():
    for off in (0.8e6, 2.5e6):
        r, u = _state(off)
        p = PM.ground_pointing(0.0, r, u, floor_deg=0.0)
        assert np.linalg.norm(p['J'] @ u) <= 1e-6 * max(
            1.0, np.linalg.norm(p['J']))


def test_finite_difference_jacobian():
    r, u = _state(1.5e6)
    p = PM.ground_pointing(0.0, r, u, floor_deg=0.0)
    h = 1e-7
    for axis in range(3):
        e = np.zeros(3); e[axis] = 1.0
        du = np.cross(e, u) * h
        u2 = u + du
        u2 /= np.linalg.norm(u2)
        p2 = PM.ground_pointing(0.0, r, u2, floor_deg=0.0)
        dp = p2['hit_ecef'] - p['hit_ecef']
        obs = np.array([dp @ p['cross_axis_eci'],
                        dp @ p['inplane_axis_eci']])
        pred = p['J'] @ e * h
        assert np.allclose(obs, pred, rtol=2e-4, atol=1e-8)


def _bank_theta():
    d = json.load(open(BANK))
    return np.array([d['params'][n] for n in B.BP.space(4)[0]], float)


def test_axis_kpi_cpp_python_parity():
    bp = B._bp(_bank_theta(), 4, True)
    bp.track_dt = 0.2
    bp.ctrl_use_est = False
    bp.ctrl_predict = False
    bp.imu_model = 2
    bp.star_tracker_model = 2
    bp.st_mount_cant_deg = 53.5
    bp.st_mount_azim_deg = 145.0
    bp.st_secondary = 2
    bp.st2_mount_cant_deg = 100.0
    bp.st2_mount_azim_deg = 180.0
    bp.qraukf_n_st_heads = 2
    bp.est_bank_n = 4
    bp.point_roll_avoid = True
    bp.point_roll_max_deg = 90.0
    bp.point_roll_rate_deg_s = 2.0
    bp.maneuver_t0_s = 600.0
    bp.maneuver_t2_s = 6840.0
    bp.point_ground_cone_deg = 1.0
    bp.point_axis_kpi = True
    bp.point_axis_floor_deg = 1.0
    bp.record_history = True
    r = sad_py.run_mission_batch(1, 990000, bp)
    t = np.array(r['hist_t'])
    rv = np.array(r['hist_r']).reshape(-1, 3)
    q = np.array(r['hist_q']).reshape(-1, 4)
    vis = np.array(r['hist_point_vis']) > 0.5
    ang = np.array(r['hist_point_raw_ang_deg'])
    cc = np.abs(np.array(r['hist_point_axis_cross_m']))
    ci = np.abs(np.array(r['hist_point_axis_inplane_m']))
    sel = vis & (ang <= bp.point_ground_cone_deg) & np.isfinite(cc) & np.isfinite(ci)
    assert sel.sum() > 1000
    for field, hist in (('point_axis_cross_p50_m', cc),
                        ('point_axis_inplane_p50_m', ci)):
        expect = np.percentile(hist[sel], 50)
        assert abs(float(r[field][0]) - expect) <= 1e-6
    for field, hist in (('point_axis_cross_p95_m', cc),
                        ('point_axis_inplane_p95_m', ci)):
        expect = np.percentile(hist[sel], 95.5)
        assert abs(float(r[field][0]) - expect) <= 1e-6