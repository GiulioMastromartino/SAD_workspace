"""Generate a Vizard-compatible ``.bin`` playback of the SAD best optimizer run.

Pipeline
--------
1. Load the best parameter vector from ``results_opt/opt_result.json`` (falling
   back to ``optimization/params.py:DEFAULTS`` if the file is absent).
2. Fly the detumble -> slew -> track mission with the ``sad_py`` C++ modules,
   recording the full ECI state history (position, velocity, quaternion, rate).
3. Resample onto a uniform grid and write a ``DataFileToViz`` CSV:
   ``time, r_CN_N(3), v_CN_N(3), sigma_BN(3), omega_BN_B(3)`` in meters / MRP,
   followed by one thrust-force column per thruster.
4. Build a minimal Basilisk simulation, wire ``dataFileToViz -> vizInterface``
   (states + thruster plumes) and write the ``.bin`` that Vizard plays back.
   The custom 6U OBJ carries a nozzle box at each thruster location.

The dummy Basilisk spacecraft exists only so Vizard has a named body, a planet
and a model to attach; its own dynamics are ignored because the viz reads the
recorded states straight from the ``dataFileToViz`` messages. This is the
``scenarioDataToViz`` pattern from Basilisk.

Run from the ``Python/`` directory (sad_py and Basilisk must be importable)::

    PYTHONPATH=. env/bin/python SAD_Project/backends/basilisk/make_vizard_bin.py

Then open the produced ``.bin`` in Vizard.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[2]  # .../SAD_Project
_PACKAGE_ROOT = _ROOT.parent                 # .../Python
for _p in (str(_ROOT / "python"), str(_ROOT), str(_PACKAGE_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# --- display constants (kept local so config.py stays dynamics-only) ---------
SPACECRAFT_NAME = "6uSpacecraft"
SUN_BODY_NAME = "sun"
SUN_DISTANCE = 1.496e11
SUN_YEAR = 365.25 * 86400.0
SUN_PHASE0 = 0.5 * np.pi
# The SAD sun-pointing reference aligns body +X with the Sun line (see
# core/sun_model.py: the reference x-axis is the sun direction).
SUN_POINTING_AXIS_B = (1.0, 0.0, 0.0)
SUN_CONE_ANGLE_DEG = 15.0
SUN_CONE_HEIGHT = 2.0
SUN_CONE_COLOR = "lime"
SUN_LINE_COLOR = "yellow"
SUN_EST_LINE_COLOR = "purple"
VIZ_EST_OFFSET = 2.5  # lateral cross-track offset [m] for tandem playback
VIZ_DISPLAY_SCALE = 100.0
VIZ_ORBIT_LINE_SEGMENTS = 200
# Solar wings: cells face the +X sun boresight, wings deploy out the ±Y sides.
PANEL_NORMAL_B = (1.0, 0.0, 0.0)
PANEL_DEPLOY_AXIS_B = (0.0, 1.0, 0.0)
PANEL_DEPLOY = 0.4
PANEL_THICKNESS = 0.01

PARAM_TO_CONFIG = {
    "detumble_K": "ACS_K_DETUMBLE",
    "detumble_P": "ACS_P_DETUMBLE",
    "detumble_Ki": "ACS_KI_DETUMBLE",
    "slew_K": "ACS_K_SLEW",
    "slew_P": "ACS_P_SLEW",
    "slew_Ki": "ACS_KI_SLEW",
    "track_K": "ACS_K_TRACK",
    "track_P": "ACS_P_TRACK",
    "track_Ki": "ACS_KI_TRACK",
}


# --------------------------------------------------------------------------- #
# 1. best parameters
# --------------------------------------------------------------------------- #
def load_best_params(result_path: Path) -> tuple[dict, dict | None]:
    """Best control vector from opt_result.json, else the package defaults."""
    if result_path.exists():
        payload = json.loads(result_path.read_text())
        params = {k: float(v) for k, v in payload["params"].items()}
        return params, payload
    from SAD_Project.optimization.params import DEFAULTS, PARAM_NAMES

    return {n: float(v) for n, v in zip(PARAM_NAMES, DEFAULTS)}, None


def apply_params(config, params: dict) -> None:
    """Push the best gains and TS onto the config module (in place)."""
    for key, attr in PARAM_TO_CONFIG.items():
        setattr(config, attr, params[key])
    config.TS = float(params["TS"])
    config.T_END = config.TS + 2.0 * config.T_ORBIT


# --------------------------------------------------------------------------- #
# 2. fly the mission and record the state history
# --------------------------------------------------------------------------- #
def run_mission_history(params: dict, duration: float | None = None, star_tracker: str = "basilisk",
                          imu: str = "basilisk", estimator: str = "qraukf") -> dict[str, np.ndarray]:
    """Run the SAD mission using the C++ batch kernel (sad_mission_batch.cpp)
    directly, so the trajectory matches the validated C++ results.

    Records full state history (t, r, v, q, w, thruster forces) plus the
    QRAUKF estimate (qhat) for the first run, via BatchParams.record_history.
    """
    import sad_py
    from SAD_Project.optimization.objective import build_batch_params
    from SAD_Project.optimization.params import PARAM_NAMES
    from SAD_Project.core import config as C

    # --- select sensor / estimator models ----------------------------------
    C.STAR_TRACKER_MODEL = star_tracker
    C.IMU_MODEL = imu
    C.QRAUKF_ENABLED = (estimator == "qraukf")
    C.TS = float(params["TS"])
    C.T_END = C.TS + 2.0 * C.T_ORBIT

    # --- convert params dict -> theta vector --------------------------------
    theta = np.array([float(params[n]) for n in PARAM_NAMES], dtype=float)

    # --- build BatchParams (same spec as the C++ batch kernel) --------------
    bp, _ = build_batch_params(theta, disperse=False, timing=False, estimator=True)

    # override QRAUKF params from the variant-specific tuned result, if present
    import json as _json
    variant = "actuator" if imu == "none" else "imu"
    _fname = f"qraukf_result_{variant}_terma_{variant}.json"
    _path = _ROOT / "results_opt" / _fname
    try:
        _d = _json.load(open(_path))
        _pp = _d["params"]
        bp.qraukf_alpha = float(_pp["alpha"])
        bp.qraukf_gamma = float(_pp["gamma"])
        bp.qraukf_q_obs = float(_pp["q_obs"])
        bp.qraukf_rho = float(_pp["rho"])
        bp.qraukf_huber_delta = float(_pp["delta"])
        if imu == "none":
            bp.qraukf_q_rate = float(_pp["q_rate"])
            bp.qraukf_q_att = float(_pp["q_att"])
        else:
            bp.qraukf_q_gyro = float(_pp["q_gyro"])
            bp.qraukf_q_bias = float(_pp["q_bias"])
        print(f"[vizard] loaded tuned QRAUKF params from {_fname}")
    except Exception as _e:
        print(f"[vizard] using config-default QRAUKF params ({_e})")

    bp.record_history = True
    bp.track_embedded = False   # closed-loop throughout, no embedded hand-off

    end_time = C.T_END if duration is None else min(float(duration), C.T_END)

    # --- run single mission through the C++ kernel --------------------------
    res = sad_py.run_mission_batch(1, 7, bp)
    if not res.get("has_history", False):
        raise RuntimeError("C++ kernel did not return history; check record_history")

    n_thr = int(res["hist_n_thr"])
    n = len(res["hist_t"])
    t = np.array(res["hist_t"], dtype=float)
    r = np.array(res["hist_r"], dtype=float).reshape(n, 3)
    v = np.array(res["hist_v"], dtype=float).reshape(n, 3)
    q = np.array(res["hist_q"], dtype=float).reshape(n, 4)
    w = np.array(res["hist_w"], dtype=float).reshape(n, 3)
    thr = np.array(res["hist_thr"], dtype=float).reshape(n, n_thr)
    qhat = np.array(res["hist_qhat"], dtype=float).reshape(n, 4)

    # --- optional time cap --------------------------------------------------
    if end_time < C.T_END:
        mask = t <= end_time
        t, r, v, q, w, thr, qhat = t[mask], r[mask], v[mask], q[mask], w[mask], thr[mask], qhat[mask]

    print(f"[vizard] C++ kernel: {n} steps, T_end={t[-1]:.1f}s, "
          f"failed={int(res['failed'][0])}, reached_track={int(res['reached_track'][0])}")

    return {
        "t": t,
        "r": r,
        "v": v,
        "q": q,
        "qhat": qhat,
        "w": w,
        "thr": thr,
    }



# --------------------------------------------------------------------------- #
# 2b. fly the filter-bank design point (two-head bank, best MC seed)
# --------------------------------------------------------------------------- #
BANK_FIELDS = ('kind', 'alpha', 'gamma', 'q_obs', 'q_gyro', 'q_bias', 'rho',
               'delta', 'gate_sigma', 'rate_source')


def run_bank_history(seed: int, n_members: int = 2, skip_zero_predict: bool = True,
                     sensor: str = "v3", vector: str | None = None) -> dict[str, np.ndarray]:
    """Run the two-head bank design point and record the same history fields.

    n_members=2 keeps m0 and substitutes m3 (the coast tuning) for the whole
    standby set; skip_zero_predict removes the redundant dt=0 time update on
    the second-head sequential calls.  Both are the validated MC configuration.
    """
    import json as _json
    import sad_py
    import SAD_Project.optimization.bank_optimizer as B
    import SAD_Project.optimization.bank_params as BP
    import SAD_Project.optimization.st_performance as SP

    vpath = Path(vector) if vector else (_ROOT / "results_opt" /
                                         "bank_result_bank4_twohead_v2.json")
    J = _json.loads(vpath.read_text())
    names, _, _ = BP.space(4)
    theta = np.array([J["params"][n] for n in names], float)
    if sensor == "v3":
        bp = B._bp(theta, 4, True, st_performance=SP.load())
    else:
        bp = B._bp(theta, 4, True)
    bp.track_dt = 0.2
    bp.imu_model = 2
    bp.st_secondary = 2
    bp.st2_mount_cant_deg = 100.0
    bp.st2_mount_azim_deg = 180.0
    bp.qraukf_n_st_heads = 2
    bp.ctrl_use_est = True
    bp.qraukf_skip_zero_predict = bool(skip_zero_predict)
    bp.est_bank_n = int(n_members)
    if int(n_members) == 2:
        for f in BANK_FIELDS:
            setattr(bp.bank1, f, getattr(bp.bank3, f))
    bp.record_history = True
    bp.history_run = 0
    bp.track_embedded = False

    res = sad_py.run_mission_batch(1, int(seed), bp)
    if not res.get("has_history", False):
        raise RuntimeError("C++ kernel did not return history; check record_history")

    n_thr = int(res["hist_n_thr"])
    n = len(res["hist_t"])
    t = np.array(res["hist_t"], dtype=float)
    r = np.array(res["hist_r"], dtype=float).reshape(n, 3)
    v = np.array(res["hist_v"], dtype=float).reshape(n, 3)
    q = np.array(res["hist_q"], dtype=float).reshape(n, 4)
    w = np.array(res["hist_w"], dtype=float).reshape(n, 3)
    thr = np.array(res["hist_thr"], dtype=float).reshape(n, n_thr)
    qhat = np.array(res["hist_qhat"], dtype=float).reshape(n, 4)
    print(f"[vizard] bank: seed {seed}, members {n_members}, skip "
          f"{skip_zero_predict}, {n} steps, T_end={t[-1]:.1f}s, "
          f"failed={int(res['failed'][0])}, reached={int(res['reached_track'][0])}")
    return {"t": t, "r": r, "v": v, "q": q, "qhat": qhat, "w": w, "thr": thr}

# --------------------------------------------------------------------------- #
# 3. resample + CSV for dataFileToViz
# --------------------------------------------------------------------------- #
def quat_to_mrp(quat: np.ndarray) -> np.ndarray:
    """Short-set MRP from a scalar-last quaternion (x, y, z, w)."""
    q = np.asarray(quat, dtype=float)
    q = q / np.linalg.norm(q)
    vector, scalar = q[:3], q[3]
    if scalar < 0.0:
        vector, scalar = -vector, -scalar
    return vector / (1.0 + scalar)


def _slerp(q0: np.ndarray, q1: np.ndarray, u: float) -> np.ndarray:
    q0 = q0 / np.linalg.norm(q0)
    q1 = q1 / np.linalg.norm(q1)
    dot = float(np.dot(q0, q1))
    if dot < 0.0:
        q1 = -q1
        dot = -dot
    if dot > 0.9995:
        out = q0 + u * (q1 - q0)
        return out / np.linalg.norm(out)
    theta0 = np.arccos(np.clip(dot, -1.0, 1.0))
    return (
        np.sin((1.0 - u) * theta0) * q0 + np.sin(u * theta0) * q1
    ) / np.sin(theta0)


def resample_uniform(
    history: dict[str, np.ndarray], dt: float, est_offset: float = VIZ_EST_OFFSET,
    ts: float | None = None, dt_det_slew: float | None = None,
) -> dict[str, np.ndarray]:
    """Interpolate the non-uniform history onto a (possibly phase-aware) grid.

    When ``ts`` and ``dt_det_slew`` are given, the grid uses ``dt_det_slew`` for
    the detumble+slew phase (0..ts) and ``dt`` for the track phase (ts..T_END),
    giving more points during the fast-moving phases without bloating the steady
    track playback. Otherwise a single uniform ``dt`` is used throughout.

    Also generates an orbit-normal offset position ``r_est`` for the estimated
    state so both spacecraft fly side-by-side without mesh clipping.
    """
    t_hist = history["t"]
    duration = float(t_hist[-1])
    ts = float(ts) if ts is not None else duration

    if dt_det_slew is not None and 0.0 < ts < duration:
        # detumble+slew grid (exclusive of ts so track segment starts at ts)
        n_det = max(int(round(ts / dt_det_slew)), 1)
        t_det = np.arange(n_det) * dt_det_slew
        # track grid starting at ts
        n_trk = max(int(round((duration - ts) / dt)), 1)
        t_trk = ts + np.arange(1, n_trk + 1) * dt
        t_grid = np.concatenate([t_det, t_trk])
    else:
        n = max(int(round(duration / dt)), 1)
        t_grid = np.arange(n) * dt
    t_grid = np.clip(t_grid, 0.0, duration)
    t_grid = np.unique(t_grid)

    upper = np.clip(np.searchsorted(t_hist, t_grid, side="right"), 1, len(t_hist) - 1)
    lower = upper - 1
    span = np.where(t_hist[upper] > t_hist[lower], t_hist[upper] - t_hist[lower], 1.0)
    frac = np.clip((t_grid - t_hist[lower]) / span, 0.0, 1.0)

    out: dict[str, np.ndarray] = {"t": t_grid}
    for key in ("r", "v", "w"):
        out[key] = history[key][lower] + (history[key][upper] - history[key][lower]) * frac[:, None]
    # Thruster forces are piecewise constant commands; hold them, don't blend.
    out["thr"] = history["thr"][lower]
    quats = np.empty_like(history["q"][lower])
    for i in range(len(t_grid)):
        quats[i] = _slerp(history["q"][lower[i]], history["q"][upper[i]], float(frac[i]))
    out["mrp"] = np.array([quat_to_mrp(q) for q in quats])
    quats_hat = np.empty_like(history["qhat"][lower])
    for i in range(len(t_grid)):
        quats_hat[i] = _slerp(history["qhat"][lower[i]], history["qhat"][upper[i]], float(frac[i]))
    out["mrp_hat"] = np.array([quat_to_mrp(q) for q in quats_hat])

    # Offset position along the instantaneous orbit normal (cross-track)
    h = np.cross(out["r"], out["v"])
    h_norm = np.linalg.norm(h, axis=1, keepdims=True)
    h_hat = np.where(h_norm > 1e-6, h / h_norm, np.array([0.0, 0.0, 1.0]))
    out["r_est"] = out["r"] + est_offset * h_hat

    return out


def write_data_file(
    csv_path: Path,
    sampled: dict[str, np.ndarray],
    include_thrusters: bool = True,
    mrp_key: str = "mrp",
    r_key: str = "r",
) -> None:
    """Write the comma-delimited DataFileToViz table.

    Columns: ``time, r(3), v(3), sigma_MRP(3), omega(3)`` followed, when
    ``include_thrusters`` is set, by one thrust-force column per thruster in
    ``config.THRUSTER_POS`` order.
    """
    columns = [sampled["t"], sampled[r_key], sampled["v"], sampled[mrp_key], sampled["w"]]
    names = ["time", "rx", "ry", "rz", "vx", "vy", "vz", "m1", "m2", "m3", "wx", "wy", "wz"]
    if include_thrusters and "thr" in sampled:
        columns.append(sampled["thr"])
        names += [f"thr{i + 1}" for i in range(sampled["thr"].shape[1])]
    table = np.column_stack(columns)
    np.savetxt(csv_path, table, delimiter=",", header=",".join(names), comments="", fmt="%.10e")


# --------------------------------------------------------------------------- #
# 4. Basilisk: dataFileToViz -> vizInterface -> .bin
# --------------------------------------------------------------------------- #
def _make_sun_ephemeris(distance: float, phase0: float):
    """Basilisk SysModel publishing a rotating Earth-centred Sun (Spice msg)."""
    from Basilisk.architecture import messaging, sysModel

    class SunEphemeris(sysModel.SysModel):
        def __init__(self) -> None:
            super().__init__()
            self.distance = float(distance)
            self.rate = 2.0 * np.pi / SUN_YEAR
            self.phase0 = float(phase0)
            self.sunOutMsg = messaging.SpicePlanetStateMsg()
            self.payload = messaging.SpicePlanetStateMsgPayload()

        def _write(self, now_nanos: int) -> None:
            theta = self.phase0 + self.rate * now_nanos * 1e-9
            cos_t, sin_t = np.cos(theta), np.sin(theta)
            omega_dist = self.rate * self.distance
            self.payload.PlanetName = SUN_BODY_NAME
            self.payload.PositionVector = [cos_t * self.distance, sin_t * self.distance, 0.0]
            self.payload.VelocityVector = [-sin_t * omega_dist, cos_t * omega_dist, 0.0]
            self.sunOutMsg.write(self.payload, now_nanos, self.moduleID)

        def Reset(self, now_nanos: int) -> None:
            self._write(now_nanos)

        def UpdateState(self, now_nanos: int) -> None:
            self._write(now_nanos)

    return SunEphemeris()


def build_bin(
    sampled: dict[str, np.ndarray],
    csv_path: Path,
    bin_path: Path,
    dt: float,
    name: str,
    model_path: Path | None,
    sun_cone: bool,
    thrusters: bool = True,
    csv_path_est: Path | None = None,
) -> Path:
    """Run the playback sim and write the Vizard ``.bin``."""
    from Basilisk.architecture import messaging
    from Basilisk.simulation import dataFileToViz, spacecraft, vizInterface
    from Basilisk.utilities import (
        SimulationBaseClass,
        macros,
        simHelpers,
        simIncludeGravBody,
        vizSupport,
    )

    from SAD_Project.core import config as C

    if not vizSupport.vizFound:
        raise RuntimeError("Basilisk was built without Vizard vizInterface support")

    sim = SimulationBaseClass.SimBaseClass()
    process = sim.CreateNewProcess("vizProcess")
    task_name = "vizTask"
    process.addTask(sim.CreateNewTask(task_name, macros.sec2nano(dt)))

    # Sun ephemeris first so its message is populated before the gravity reset.
    sun_ephemeris = _make_sun_ephemeris(SUN_DISTANCE, SUN_PHASE0)
    sun_ephemeris.ModelTag = "sunEphemeris"
    sim.AddModelToTask(task_name, sun_ephemeris)

    grav_factory = simIncludeGravBody.gravBodyFactory()
    earth = grav_factory.createEarth()
    earth.isCentralBody = True
    sun_body = grav_factory.createSun()
    sun_body.planetBodyInMsg.subscribeTo(sun_ephemeris.sunOutMsg)

    # Dummy body: gives Vizard a name, a planet and a model. Its dynamics are
    # ignored; the viz state messages are re-pointed at dataFileToViz below.
    sc = spacecraft.Spacecraft()
    sc.ModelTag = name
    sc.hub.mHub = C.MASS
    sc.hub.r_BcB_B = [0.0, 0.0, 0.0]
    sc.hub.IHubPntBc_B = simHelpers.np2EigenMatrix3d(C.INERTIA.flatten())
    sc.hub.r_CN_NInit = sampled["r"][0].tolist()
    sc.hub.v_CN_NInit = sampled["v"][0].tolist()
    sc.hub.sigma_BNInit = sampled["mrp"][0].tolist()
    sc.hub.omega_BN_BInit = sampled["w"][0].tolist()
    grav_factory.addBodiesTo(sc)
    sim.AddModelToTask(task_name, sc)

    data_module = dataFileToViz.DataFileToViz()
    data_module.ModelTag = "stateFile"
    data_module.setNumOfSatellites(1)
    data_module.dataFileName = str(csv_path)
    data_module.delimiter = ","
    data_module.attitudeType = 0  # MRP
    data_module.convertPosToMeters = 1.0  # states already in meters / m/s
    data_module.headerLine = True

    thruster_positions = np.asarray(C.THRUSTER_POS, dtype=float)
    thruster_dirs = np.asarray(C.THRUSTER_DIR, dtype=float)
    thruster_tmax = np.asarray(C.THRUSTER_TMAX, dtype=float)
    n_thrusters = int(thruster_positions.shape[0])
    if thrusters:
        thr_map = dataFileToViz.ThrClusterMap()
        thr_map.thrTag = "thrusters"
        thr_map.color = vizSupport.toRGBA255("orange")
        # Must mirror the cluster/thruster order of the CSV force columns.
        data_module.appendThrClusterMap(
            dataFileToViz.VizThrConfig([thr_map]), dataFileToViz.IntVector([n_thrusters])
        )
        for position, direction, force_max in zip(
            thruster_positions, thruster_dirs, thruster_tmax
        ):
            data_module.appendThrPos(position.tolist())
            data_module.appendThrDir(direction.tolist())
            data_module.appendThrForceMax(float(force_max))

    sim.AddModelToTask(task_name, data_module)

    # Second body: QRAUKF estimate, semi-transparent-ish (smaller) for visual
    # feedback of the estimator error, offset laterally for tandem side-by-side view.
    sc_est = None
    data_module_est = None
    if csv_path_est is not None:
        sc_est = spacecraft.Spacecraft()
        sc_est.ModelTag = name + "_est"
        sc_est.hub.mHub = C.MASS
        sc_est.hub.r_BcB_B = [0.0, 0.0, 0.0]
        sc_est.hub.IHubPntBc_B = simHelpers.np2EigenMatrix3d(C.INERTIA.flatten())
        r_init_est = sampled["r_est"][0] if "r_est" in sampled else sampled["r"][0]
        sc_est.hub.r_CN_NInit = r_init_est.tolist()
        sc_est.hub.v_CN_NInit = sampled["v"][0].tolist()
        sc_est.hub.sigma_BNInit = sampled["mrp_hat"][0].tolist()
        sc_est.hub.omega_BN_BInit = sampled["w"][0].tolist()
        grav_factory.addBodiesTo(sc_est)
        sim.AddModelToTask(task_name, sc_est)

        data_module_est = dataFileToViz.DataFileToViz()
        data_module_est.ModelTag = "stateFileEst"
        data_module_est.setNumOfSatellites(1)
        data_module_est.dataFileName = str(csv_path_est)
        data_module_est.delimiter = ","
        data_module_est.attitudeType = 0
        data_module_est.convertPosToMeters = 1.0
        data_module_est.headerLine = True
        sim.AddModelToTask(task_name, data_module_est)

    sc_list = [sc] if sc_est is None else [sc, sc_est]
    viz = vizSupport.enableUnityVisualization(
        sim, task_name, sc_list, saveFile=str(bin_path)
    )
    # Use the file states, not the dummy spacecraft's, for rendering.
    viz.scData[0].spacecraftName = name
    viz.scData[0].scStateInMsg.subscribeTo(data_module.scStateOutMsgs[0])
    if sc_est is not None:
        viz.scData[1].spacecraftName = name + "_est"
        viz.scData[1].scStateInMsg.subscribeTo(data_module_est.scStateOutMsgs[0])
        if model_path is not None:
            vizSupport.createCustomModel(
                viz,
                modelPath=str(model_path),
                simBodiesToModify=[name + "_est"],
                scale=[1.0, 1.0, 1.0],
                color=[100, 200, 255, 90],
            )

    if thrusters:
        # Route the dataFileToViz thruster messages into Vizard so the plumes
        # fire in sync with the recorded actuation. One cluster, n_thrusters
        # messages, so every message maps back to that single cluster tag.
        thr_list = [msg.addSubscriber() for msg in data_module.thrScOutMsgs[0]]
        clusters = list(data_module.thrMsgDataSC[0])
        thr_info = [clusters[0]] * len(thr_list)
        viz.scData[0].thrInMsgs = messaging.THROutputMsgInMsgsVector(thr_list)
        viz.scData[0].thrInfo = vizInterface.ThrClusterVector(thr_info)
        vizSupport.setActuatorGuiSetting(
            viz,
            viewThrusterPanel=1,
            viewThrusterHUD=1,
            showThrusterLabels=1,
        )

    if model_path is not None:
        vizSupport.createCustomModel(
            viz,
            modelPath=str(model_path),
            simBodiesToModify=[name],
            scale=[1.0, 1.0, 1.0],
        )

    viz.settings.spacecraftSizeMultiplier = VIZ_DISPLAY_SCALE
    viz.settings.showSpacecraftAsSprites = 1
    viz.settings.showCelestialBodiesAsSprites = 1
    viz.settings.showSpacecraftLabels = 1
    viz.settings.orbitLinesOn = 1
    viz.settings.orbitLineSegments = VIZ_ORBIT_LINE_SEGMENTS
    viz.settings.trueTrajectoryLinesOn = 0
    viz.settings.mainCameraTarget = name
    viz.settings.forceStartAtSpacecraftLocalView = 1

    if sun_cone:
        vizSupport.createConeInOut(
            viz,
            toBodyName=SUN_BODY_NAME,
            coneColor=SUN_CONE_COLOR,
            isKeepIn=True,
            normalVector_B=list(SUN_POINTING_AXIS_B),
            incidenceAngle=np.deg2rad(SUN_CONE_ANGLE_DEG),
            coneHeight=SUN_CONE_HEIGHT,
            fromBodyName=name,
            coneName="sunKeepInCone",
        )
        vizSupport.createPointLine(
            viz,
            toBodyName=SUN_BODY_NAME,
            fromBodyName=name,
            lineColor=SUN_LINE_COLOR,
        )
        if sc_est is not None:
            vizSupport.createConeInOut(
                viz,
                toBodyName=SUN_BODY_NAME,
                coneColor=SUN_EST_LINE_COLOR,
                isKeepIn=True,
                normalVector_B=list(SUN_POINTING_AXIS_B),
                incidenceAngle=np.deg2rad(SUN_CONE_ANGLE_DEG),
                coneHeight=SUN_CONE_HEIGHT,
                fromBodyName=name + "_est",
                coneName="sunKeepInConeEst",
            )
            vizSupport.createPointLine(
                viz,
                toBodyName=SUN_BODY_NAME,
                fromBodyName=name + "_est",
                lineColor=SUN_EST_LINE_COLOR,
            )

    duration = float(sampled["t"][-1] + dt)
    sim.InitializeSimulation()
    sim.ConfigureStopTime(macros.sec2nano(duration))
    sim.ExecuteSimulation()
    return bin_path


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--result",
        default=str(_ROOT / "results_opt" / "opt_result.json"),
        help="optimizer result JSON holding the best params",
    )
    parser.add_argument(
        "--out",
        default=str(_ROOT / "results_opt" / "viz_best_config.bin"),
        help="Vizard .bin to write",
    )
    parser.add_argument("--csv", default=None, help="intermediate DataFileToViz CSV")
    parser.add_argument(
        "--viz-dt", type=float, default=0.5, help="uniform playback step [s] (track phase)"
    )
    parser.add_argument(
        "--viz-dt-det-slew", type=float, default=None,
        help="finer playback step [s] for detumble+slew phase (0..TS); default = --viz-dt"
    )
    parser.add_argument(
        "--est-offset",
        type=float,
        default=VIZ_EST_OFFSET,
        help="lateral cross-track offset [m] for the estimator spacecraft ghost in Vizard",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=None,
        help="cap the mission length [s]; default is the full T_END",
    )
    parser.add_argument("--spacecraft-name", default=SPACECRAFT_NAME)
    parser.add_argument("--star-tracker", default="terma", choices=["basilisk", "terma"])
    parser.add_argument("--imu", default="none", choices=["basilisk", "safran", "none"])
    parser.add_argument("--estimator", default="qraukf", choices=["none", "qraukf"])
    parser.add_argument(
        "--no-model", action="store_true", help="skip the custom 6U OBJ model"
    )
    parser.add_argument(
        "--no-sun-cone", action="store_true", help="omit the sun keep-in cone/line"
    )
    parser.add_argument(
        "--no-thrusters",
        action="store_true",
        help="omit thruster plumes/nozzles and the thruster CSV columns",
    )
    parser.add_argument("--bank", action="store_true",
                        help="fly the two-head filter-bank design point instead of opt_result.json")
    parser.add_argument("--seed", type=int, default=700454,
                        help="MC seed for --bank (default 700454, best pass-1+2 r95)")
    parser.add_argument("--bank-members", type=int, default=2, choices=(2, 4))
    parser.add_argument("--bank-vector", default=None,
                        help="bank vector JSON (default bank_result_bank4_twohead_v2.json)")
    parser.add_argument("--sensor", default="v3", choices=("v2", "v3"),
                        help="ST model for --bank (v3 = performance replica, the MC model)")
    parser.add_argument("--no-skip-zero-predict", dest="skip_zero_predict",
                        action="store_false", default=True)
    args = parser.parse_args()

    result_path = Path(args.result)
    bin_path = Path(args.out)
    csv_path = Path(args.csv) if args.csv else bin_path.with_suffix(".csv")
    with_thrusters = not args.no_thrusters

    if args.bank:
        from SAD_Project.optimization.params import DEFAULTS as _MD, PARAM_NAMES as _PN
        from SAD_Project.core import config as _C
        _C.TS = float(_MD[_PN.index("TS")])
        _C.T_END = _C.TS + 2.0 * _C.T_ORBIT
        print(f"[vizard] flying bank: seed {args.seed}, members "
              f"{args.bank_members}, skip {args.skip_zero_predict}, "
              f"sensor {args.sensor}")
        history = run_bank_history(args.seed, args.bank_members,
                                  args.skip_zero_predict, args.sensor,
                                  args.bank_vector)
    else:
        params, payload = load_best_params(result_path)
        if payload is None:
            print(f"[vizard] {result_path} not found; using optimization/params.py DEFAULTS")
        else:
            print(f"[vizard] best config: cost={payload.get('cost')} params={params}")

        print("[vizard] flying mission (sad_py)...")
        history = run_mission_history(params, args.duration, star_tracker=args.star_tracker,
                                     imu=args.imu, estimator=args.estimator)
    print(f"[vizard] recorded {history['t'].size} steps, T_end={history['t'][-1]:.1f}s")

    from SAD_Project.core import config as C

    dt_det_slew = args.viz_dt_det_slew if args.viz_dt_det_slew is not None else args.viz_dt

    sampled = resample_uniform(
        history, args.viz_dt, est_offset=args.est_offset,
        ts=C.TS, dt_det_slew=dt_det_slew,
    )
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    write_data_file(csv_path, sampled, include_thrusters=with_thrusters, r_key="r")
    print(f"[vizard] wrote data file: {csv_path} ({sampled['t'].size} rows)")

    csv_path_est = csv_path.with_name(csv_path.stem + "_est" + csv_path.suffix)
    write_data_file(
        csv_path_est, sampled, include_thrusters=False, mrp_key="mrp_hat", r_key="r_est"
    )
    print(f"[vizard] wrote estimate data file: {csv_path_est} (offset {args.est_offset}m)")

    model_path = None
    if not args.no_model:
        from SAD_Project.backends.basilisk import vizard_model

        model_path = vizard_model.write_panelled_bus(
            bin_path.with_suffix(".obj"),
            lx=C.LX,
            ly=C.LY,
            lz=C.LZ,
            deploy=PANEL_DEPLOY,
            thickness=PANEL_THICKNESS,
            normal_B=PANEL_NORMAL_B,
            deployAxis_B=PANEL_DEPLOY_AXIS_B,
            thruster_positions=C.THRUSTER_POS if with_thrusters else None,
            thruster_dirs=C.THRUSTER_DIR if with_thrusters else None,
        )
        print(f"[vizard] wrote model: {model_path}")

    build_bin(
        sampled,
        csv_path,
        bin_path,
        args.viz_dt,
        args.spacecraft_name,
        model_path,
        sun_cone=not args.no_sun_cone,
        thrusters=with_thrusters,
        csv_path_est=csv_path_est,
    )
    print(f"[vizard] wrote playback file: {bin_path}")
    print("[vizard] open it in Vizard (File > Open Results/Playback).")


if __name__ == "__main__":
    main()
