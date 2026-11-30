#!/usr/bin/env python3
"""Phase 0 probe: resolve the production BatchParams and print a compact summary."""
import sys, json, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "Python"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "Python", "SAD_Project", "python"))
import sad_py
from SAD_Project.optimization.objective import build_batch_params
from SAD_Project.optimization.params import DEFAULTS
from SAD_Project.core import config as C

bp, _ = build_batch_params(DEFAULTS, disperse=True, timing=False)
fields = [
 "disperse","disp_r_m","disp_v_mps","disp_flat","R_ORBIT","eccentricity","inclination_deg","raan_deg",
 "mass","track_dt","settle_substeps","settle_ctrl_decim","implicit_pd","implicit_track_only",
 "att_ukf","est_qraukf","est_variant","est_track_only","ctrl_use_est","ctrl_predict",
 "point_mode","point_cone_deg","point_hold_nadir","earth_target_lon_deg","earth_target_lat_deg",
 "star_tracker_model","st_dropout_prob","imu_model","thruster_mode","thruster_preset","tau_max",
 "orbit_hold","orbit_hold_a_deadband_m","orbit_hold_deadband_m",
 "track_embedded","use_heyoka","record_history","timing",
]
out = {f: getattr(bp, f) for f in fields}
print(json.dumps(out, indent=2, default=str))
print("disturbance GG/drag/mag/3b/srp:",
      bp.disturbance.gravity_gradient.enabled, bp.disturbance.drag.enabled,
      bp.disturbance.magnetic.enabled, bp.disturbance.third_body.enabled,
      bp.disturbance.solar_radiation.enabled)