"""Target BatchParams for the Phase 0 precision study.

Derived from the SAD diagnostics that produced the roll / DMU41-02 /
catalogue-tracker results:
  Python/SAD_Project/diagnostics/perf_calibrated_control.py
  Python/SAD_Project/optimization/mission_dashboard.py

Base: B._bp(theta, n_total=4, catalogue=True) from
  results_opt/bank_result_bank4_twohead_v2.json
Overrides: QRAUKF on, control on estimate, 0.2 s track cadence, DMU41-02
(imu_model=2), roll-avoid 90 deg at 2 deg/s, single-head 9-state, adaptation
off.  No truth seeding (baseline, not the calibration oracle).
"""
import json, os, sys
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "Python"))
sys.path.insert(0, os.path.join(ROOT, "Python", "SAD_Project", "python"))

import SAD_Project.optimization.bank_optimizer as B
import SAD_Project.optimization.bank_params as BP

VECTOR = os.path.join(ROOT, "Python", "SAD_Project", "results_opt",
                      "bank_result_bank4_twohead_v2.json")


def theta(path=VECTOR):
    J = json.load(open(path))
    names, _, _ = BP.space(4)
    return np.array([J["params"][n] for n in names], float)


def target_bp(timing=False, history=False, heads=1, imu=2, roll=True):
    th = theta()
    bp = B._bp(th, 4, True)          # catalogue tracker, 4-member bank
    bp.est_qraukf = True
    bp.est_variant = 1
    bp.qraukf_adapt = False
    bp.ctrl_use_est = True
    bp.track_dt = 0.2
    bp.imu_model = int(imu)
    bp.point_roll_avoid = bool(roll)
    bp.point_roll_max_deg = 90.0
    bp.point_roll_rate_deg_s = 2.0
    bp.qraukf_n_st_heads = int(heads)
    bp.st_secondary = 2 if heads == 2 else 0
    bp.qraukf_seed_truth_t_s = 0.0   # baseline, no calibration oracle
    bp.timing = bool(timing)
    bp.record_history = bool(history)
    return bp


if __name__ == "__main__":
    bp = target_bp()
    fields = ["est_qraukf", "est_variant", "qraukf_adapt", "ctrl_use_est",
              "track_dt", "imu_model", "star_tracker_model", "st_secondary",
              "qraukf_n_st_heads", "point_roll_avoid", "point_roll_max_deg",
              "point_roll_rate_deg_s", "est_bank_n", "att_ukf", "est_track_only",
              "ctrl_predict", "point_mode", "point_cone_deg",
              "st_mount_cant_deg", "st_mount_azim_deg"]
    print(json.dumps({f: getattr(bp, f) for f in fields}, indent=2, default=str))