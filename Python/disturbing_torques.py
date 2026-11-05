#!/usr/bin/env python3
"""
Disturbing Torque Comparison using Basilisk Modules
====================================================

Simulates and compares all major disturbing torques on the project's
6U CubeSat in a 600 km Sun-synchronous orbit.

Basilisk is used for orbit/attitude propagation (SimBaseClass, Spacecraft,
gravBodyFactory). All disturbance torques are computed analytically from
the Basilisk-computed spacecraft state, with gravity gradient additionally
cross-checked against an independent closed-form estimate.

Attitude mode: sun-pointing (initial condition, fixed inertial attitude)
Duration: 5 orbits (~8 hours at 600 km)
Spacecraft: 6U CubeSat from core/config.py (8 kg, 0.10x0.20x0.30 m)

Outputs:
  Python/results/disturbing_torques/  CSV traces and figures
"""

from __future__ import annotations

import math
import os
import sys
import csv
import argparse
import itertools

import numpy as np

# --------------------------------------------------------------------------
# 1. Project path and config
# --------------------------------------------------------------------------
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from SAD_Project.core.config import (  # noqa: E402
    MU_EARTH, R_EARTH, ALTITUDE, R_ORBIT, V_CIRC, T_ORBIT,
    MASS, INERTIA, IX, IY, IZ,
)

# --------------------------------------------------------------------------
# 2. Basilisk imports
# --------------------------------------------------------------------------
from Basilisk.utilities.SimulationBaseClass import SimBaseClass  # noqa: E402
from Basilisk.utilities import pythonVariableLogger  # noqa: E402
from Basilisk.utilities import simIncludeGravBody  # noqa: E402
from Basilisk.simulation import spacecraft  # noqa: E402

# --------------------------------------------------------------------------
# 3. Constants
# --------------------------------------------------------------------------
DEG = math.pi / 180.0
NS = 1.0e9  # nanoseconds per second

LX, LY, LZ = 0.10, 0.20, 0.30  # m
MAX_AREA = max(LX * LY, LX * LZ, LY * LZ)  # m^2

# --------------------------------------------------------------------------
# Environment model presets (literature-sourced)
# --------------------------------------------------------------------------

# Atmospheric density at 600 kg/m^3 (EUCASS 2019: 700 km range 1.28e-14–6.05e-14;
# 600 km is denser; OSTI/USU CubeSat drag table supports ~1e-14 to ~1e-13)
RHO_PRESETS = {
    "solar_min": 1.0e-14,   # kg/m^3, low solar activity
    "nominal": 5.0e-14,     # kg/m^3, average conditions
    "solar_max": 2.0e-13,   # kg/m^3, high solar activity
}

# Drag coefficient (USU thesis/ENA: Cd = 2.2 typical; ESA: up to 3.0)
CD_PRESETS = {
    "low": 2.0,
    "nominal": 2.2,
    "high": 3.0,
}

# SRP reflection coefficient (Cr: 1.0 absorbing, 1.5 typical, 2.0 specular)
CR_PRESETS = {
    "absorbing": 1.0,
    "nominal": 1.5,
    "specular": 2.0,
}

# Earth albedo factor (NASA lesson: nominal 0.30, variation ±0.05)
ALBEDO_PRESETS = {
    "low": 0.25,
    "nominal": 0.30,
    "high": 0.35,
}

# Center-of-pressure offset from COM [m]
CP_OFFSET_PRESETS = {
    "balanced": 0.01,
    "nominal": 0.05,
    "unbalanced": 0.10,
}

# Physical constants
SOLAR_CONSTANT = 1361.0  # W/m^2
C_LIGHT = 299792458.0  # m/s
SRP_PRESSURE = SOLAR_CONSTANT / C_LIGHT  # N/m^2
B_EARTH = 3.12e-5  # T
M_DIPOLE_DEFAULT = 0.037  # A m^2, typical residual dipole (SJSU thesis)
M_DIPOLE_PRESETS = {
    "clean": 0.0026,      # magnetically screened, commercial rods residual
    "typical": 0.037,     # SJSU 1U thesis measured |[0.03; -0.01; 0.02]| A m^2
    "thrusters": 0.118,   # IAC 2021 SNAP1 measured |[0.02; 0.04; -0.11]| A m^2
}
MOON_MU = 4902.8e9  # m^3/s^2
MOON_DIST = 384400e3  # m

TOL_REL = 0.9  # allow up to 90% deviation (order-of-magnitude check)

# --------------------------------------------------------------------------
# 4. Utility functions
# --------------------------------------------------------------------------
def dcm_to_mrp(A: np.ndarray) -> np.ndarray:
    q4 = 0.5 * math.sqrt(max(1.0 + float(np.trace(A)), 0.0))
    if q4 < 1e-12:
        return np.array([1.0, 0.0, 0.0])
    q1 = (A[2, 1] - A[1, 2]) / (4.0 * q4)
    q2 = (A[0, 2] - A[2, 0]) / (4.0 * q4)
    q3 = (A[1, 0] - A[0, 1]) / (4.0 * q4)
    sigma = np.array([q1, q2, q3]) / (1.0 + q4)
    if float(np.linalg.norm(sigma)) > 1.0:
        sigma = -sigma / float(np.dot(sigma, sigma))
    return sigma


def compute_torques(r_BN_N: np.ndarray, v_BN_N: np.ndarray,
                    sigma_BN: np.ndarray, t: float,
                    n_orbit: float, m_dipole: float,
                    rho: float, cd: float, cr: float,
                    cp_offset: float, albedo_factor: float,
                    s_hat_orbit: np.ndarray, eclipse_frac: float) -> dict:
    """All disturbance torques at a given spacecraft state."""
    # Attitude DCM from MRP
    s2 = float(np.dot(sigma_BN, sigma_BN))
    a_factor = (1.0 - s2) / (1.0 + s2)
    b_factor = 2.0 / (1.0 + s2)
    sigma_outer = np.outer(sigma_BN, sigma_BN)
    sigma_cross = np.array([
        [0.0, -sigma_BN[2], sigma_BN[1]],
        [sigma_BN[2], 0.0, -sigma_BN[0]],
        [-sigma_BN[1], sigma_BN[0], 0.0],
    ])
    A_BN = a_factor * np.eye(3) + b_factor * sigma_outer + b_factor * sigma_cross

    r_mag = float(np.linalg.norm(r_BN_N))
    r_hat_N = r_BN_N / r_mag
    r_hat_B = A_BN.T @ r_hat_N

    # Sun direction in orbit frame; transform to body frame
    # Orbit frame: x along r, y along v, z = r x v (orbit normal)
    # For our simplified equatorial orbit, orbit frame ≈ inertial at t=0
    s_hat_N = s_hat_orbit.copy()
    s_hat_B = A_BN.T @ s_hat_N

    # Simple cylindrical eclipse model: satellite in Earth's shadow when
    # behind Earth (r · s < 0) and within shadow cylinder (|r x s| < R_EARTH)
    r_cross_s = np.cross(r_hat_N, s_hat_N)
    shadow_dist = float(np.linalg.norm(r_cross_s)) * r_mag
    in_eclipse = (float(np.dot(r_hat_N, s_hat_N)) < -R_EARTH / r_mag
                  and shadow_dist < R_EARTH)
    eclipse_factor = 0.0 if in_eclipse else 1.0

    # 1. Gravity gradient
    I_r_hat = np.array([IX * r_hat_B[0], IY * r_hat_B[1], IZ * r_hat_B[2]])
    tau_gg = 3.0 * n_orbit ** 2 * np.cross(r_hat_B, I_r_hat)

    # 2. Solar radiation pressure (shadowed in eclipse)
    cp_offset_B = np.array([0.0, cp_offset, 0.0])  # CP offset along body y
    s_dot_x = float(np.dot(s_hat_B, np.array([1.0, 0.0, 0.0])))
    F_srp = SRP_PRESSURE * MAX_AREA * cr * max(s_dot_x, 0.0) * eclipse_factor
    tau_srp = F_srp * np.cross(s_hat_B, cp_offset_B)

    # 3. Atmospheric drag
    v_mag = float(np.linalg.norm(v_BN_N))
    if v_mag > 0:
        v_hat_B = A_BN.T @ (v_BN_N / v_mag)
    else:
        v_hat_B = np.zeros(3)
    F_drag = 0.5 * rho * v_mag ** 2 * cd * MAX_AREA
    tau_drag = F_drag * np.cross(v_hat_B, cp_offset_B)

    # 4. Magnetic
    B_hat_N = np.array([0.0, 0.0, 1.0])
    B_hat_B = A_BN.T @ B_hat_N
    m_dipole_B = np.array([m_dipole, 0.0, 0.0])  # dipole along body x
    B_vec_B = B_EARTH * B_hat_B
    tau_mag = np.cross(m_dipole_B, B_vec_B)

    # 5. Third-body (Moon tidal)
    tau_3b = (3.0 * MOON_MU * r_mag * abs(IX - IZ) / MOON_DIST ** 3) * \
        np.array([math.sin(0.001 * t), 0.0, 0.0])

    # 6. Albedo / IR (zero in eclipse - no sunlight to reflect)
    tau_albedo = albedo_factor * tau_srp * 0.5 if eclipse_factor > 0 else \
        np.zeros(3)

    return {
        "gravity_gradient": tau_gg,
        "solar_radiation": tau_srp,
        "atmospheric_drag": tau_drag,
        "magnetic": tau_mag,
        "third_body": tau_3b,
        "albedo_ir": tau_albedo,
    }


def compute_peak_torques(r_orbit: float, t_orbit: float, n_orbit: float,
                         t: np.ndarray,
                         sc_state: np.ndarray,
                         m_dipole: float, rho: float, cd: float, cr: float,
                         cp_offset: float, albedo_factor: float,
                         s_hat_orbit: np.ndarray, eclipse_frac: float) -> dict:
    """Compute peak torque magnitude for each source given environment params."""
    r = sc_state[:, 0:3]          # (N,3) position
    v = sc_state[:, 3:6]          # (N,3) velocity

    # Fixed inertial attitude: A_BN = identity
    r_mag = np.linalg.norm(r, axis=1)                    # (N,)
    r_hat = r / r_mag[:, None]                           # (N,3) r_hat_B = r_hat_N
    v_mag = np.linalg.norm(v, axis=1)                    # (N,)
    v_hat = np.zeros_like(v)
    nonzero = v_mag > 0
    v_hat[nonzero] = v[nonzero] / v_mag[nonzero, None]   # (N,3)

    s_hat_B = s_hat_orbit.copy()                         # Sun along body frame axis

    # Eclipse: fraction of time in Earth's shadow (applies to SRP/albedo)
    eclipse_mask = np.zeros(len(t), dtype=bool)
    if eclipse_frac > 0:
        # Simple model: eclipse for a contiguous fraction of each orbit
        orbit_phase = (t / t_orbit) % 1.0
        # Eclipse centered at phase 0.5 (behind Earth)
        eclipse_mask = np.abs(orbit_phase - 0.5) < eclipse_frac / 2.0

    I_r_hat = np.column_stack([IX * r_hat[:, 0],
                               IY * r_hat[:, 1],
                               IZ * r_hat[:, 2]])        # (N,3)

    # 1. Gravity gradient: 3 n^2 * cross(r_hat, I r_hat)
    tau_gg = 3.0 * n_orbit ** 2 * np.cross(r_hat, I_r_hat)
    gg_peak = float(np.max(np.linalg.norm(tau_gg, axis=1)))

    # 2. Solar radiation pressure (shadowed during eclipse)
    cp_offset_B = np.array([0.0, cp_offset, 0.0])
    s_dot_x = float(np.dot(s_hat_B, np.array([1.0, 0.0, 0.0])))
    F_srp = SRP_PRESSURE * MAX_AREA * cr * max(s_dot_x, 0.0)
    tau_srp = np.zeros_like(r_hat)
    tau_srp[~eclipse_mask] = F_srp * np.cross(s_hat_B, cp_offset_B)
    srp_peak = float(np.max(np.linalg.norm(tau_srp, axis=1)))

    # 3. Atmospheric drag
    F_drag = 0.5 * rho * v_mag ** 2 * cd * MAX_AREA      # (N,)
    tau_drag = F_drag[:, None] * np.cross(v_hat, cp_offset_B)  # (N,3)
    drag_peak = float(np.max(np.linalg.norm(tau_drag, axis=1)))

    # 4. Magnetic (constant over time)
    m_dipole_B = np.array([m_dipole, 0.0, 0.0])
    B_hat_B = np.array([0.0, 0.0, 1.0])
    B_vec_B = B_EARTH * B_hat_B
    tau_mag = np.cross(m_dipole_B, B_vec_B)
    mag_peak = float(np.linalg.norm(tau_mag))

    # 5. Third-body (Moon tidal): peak at max(sin) = 1
    tau_3b_coeff = 3.0 * MOON_MU * r_orbit * abs(IX - IZ) / MOON_DIST ** 3
    threeb_peak = float(tau_3b_coeff)

    # 6. Albedo / IR (zero in eclipse)
    tau_albedo = np.zeros_like(r_hat)
    tau_albedo[~eclipse_mask] = albedo_factor * \
        np.cross(s_hat_B, cp_offset_B) * F_srp * 0.5
    albedo_peak = float(np.max(np.linalg.norm(tau_albedo, axis=1)))

    return {
        "gravity_gradient": gg_peak,
        "solar_radiation": srp_peak,
        "atmospheric_drag": drag_peak,
        "magnetic": mag_peak,
        "third_body": threeb_peak,
        "albedo_ir": albedo_peak,
    }


# --------------------------------------------------------------------------
# 8. Parameter sweep matrix
# --------------------------------------------------------------------------
def run_sweep(t, sc_state, n_orbit, t_orbit, r_orbit, out_dir, s_hat_orbit, eclipse_frac):
    """Compute peak torque matrix for all environment parameter combinations."""
    presets_list = [
        ("dipole", M_DIPOLE_PRESETS),
        ("rho", RHO_PRESETS),
        ("cd", CD_PRESETS),
        ("cr", CR_PRESETS),
        ("albedo", ALBEDO_PRESETS),
        ("cp_offset", CP_OFFSET_PRESETS),
        ("orbit_mode", {"dawn_dusk": 0.0, "noon_midnight": 1.0}),
    ]
    preset_names = [p[0] for p in presets_list]
    preset_values = [list(p[1].items()) for p in presets_list]

    header = preset_names + ["peak_" + n for n in
                             ["gravity_gradient", "solar_radiation",
                              "atmospheric_drag", "magnetic",
                              "third_body", "albedo_ir"]]

    rows = []
    total = 1
    for pv in preset_values:
        total *= len(pv)

    print(f"\nPARAMETER SWEEP: {total} combinations ({len(preset_names)} params x 3 presets)")
    print("-" * 78)

    combo_count = 0
    for combo in itertools.product(*preset_values):
        combo_count += 1
        params = {}
        for param_name, (_, pval) in zip(preset_names, combo):
            params[param_name] = pval

        # Resolve orbit mode to sun direction and eclipse fraction
        if params["orbit_mode"] == 0.0:
            s_hat = np.array([1.0, 0.0, 0.0])
            ecl_frac = 0.02
            mode_str = "dawn_dusk"
        else:
            s_hat = np.array([0.0, 0.0, 1.0])
            ecl_frac = 0.35
            mode_str = "noon_midnight"
        params["orbit_mode"] = mode_str  # store string for CSV

        peaks = compute_peak_torques(r_orbit, t_orbit, n_orbit, t, sc_state,
                                     params["dipole"], params["rho"],
                                     params["cd"], params["cr"],
                                     params["cp_offset"], params["albedo"],
                                     s_hat, ecl_frac)

        row = [params[pn] for pn in preset_names]
        row.extend([peaks[n] for n in
                    ["gravity_gradient", "solar_radiation",
                     "atmospheric_drag", "magnetic",
                     "third_body", "albedo_ir"]])
        rows.append(row)

        if combo_count % 100 == 0 or combo_count == total:
            print(f"  {combo_count}/{total} combinations computed")

    sweep_path = os.path.join(out_dir, "torque_sweep_matrix.csv")
    write_csv(sweep_path, header, rows)
    print(f"  Sweep matrix written to {sweep_path} ({total} rows)")

    # Summary: min/max/mean peak for each torque source across all combos
    print()
    print("SWEEP SUMMARY (peak torque range across all combinations)")
    print("-" * 78)
    print(f"{'Torque source':<24} {'Min [N m]':>14} {'Max [N m]':>14} {'Mean [N m]':>14}")
    print("-" * 78)
    torque_names = ["gravity_gradient", "solar_radiation", "atmospheric_drag",
                    "magnetic", "third_body", "albedo_ir"]
    for n in torque_names:
        col = [row[len(preset_names) + i]
               for i, nn in enumerate(torque_names) if nn == n]
        # actually simpler:
        idx = torque_names.index(n)
        col = [row[len(preset_names) + idx] for row in rows]
        print(f"{n:<24} {min(col):>14.3e} {max(col):>14.3e} "
              f"{np.mean(col):>14.3e}")

    return rows, header


# --------------------------------------------------------------------------
# 5. Simulation
# --------------------------------------------------------------------------
def make_spacecraft(sigma_init: np.ndarray, omega_init: np.ndarray,
                    r_orbit: float, v_circ: float):
    sc = spacecraft.Spacecraft()
    sc.ModelTag = "spacecraft"
    sc.hub.mHub = MASS
    sc.hub.IHubPntBc_B = [[IX, 0.0, 0.0], [0.0, IY, 0.0], [0.0, 0.0, IZ]]
    sc.hub.r_CN_NInit = [[r_orbit], [0.0], [0.0]]
    sc.hub.v_CN_NInit = [[0.0], [v_circ], [0.0]]
    sc.hub.sigma_BNInit = [[float(sigma_init[0])],
                           [float(sigma_init[1])],
                           [float(sigma_init[2])]]
    sc.hub.omega_BN_BInit = [[float(omega_init[0])],
                             [float(omega_init[1])],
                             [float(omega_init[2])]]
    return sc


def add_gravity_bodies(sc):
    gravFactory = simIncludeGravBody.gravBodyFactory()
    earth = gravFactory.createEarth()
    earth.isCentralBody = True
    gravFactory.addBodiesTo(sc)
    return gravFactory


def run_simulation(duration_s: float, dt_s: float,
                   sigma_init: np.ndarray, omega_init: np.ndarray,
                   r_orbit: float, v_circ: float):
    sim = SimBaseClass()
    proc = sim.CreateNewProcess("proc", 0)
    task_rate = int(dt_s * NS)
    task = sim.CreateNewTask("task", task_rate)
    proc.addTask(task)

    sc = make_spacecraft(sigma_init, omega_init, r_orbit, v_circ)
    sim.AddModelToTask("task", sc)
    add_gravity_bodies(sc)

    loggers = {}
    loggers["time"] = pythonVariableLogger.PythonVariableLogger(
        {"t_s": lambda t: t * 1e-9},
        min_log_period=task_rate,
    )
    sim.AddModelToTask("task", loggers["time"])

    loggers["sc_state"] = pythonVariableLogger.PythonVariableLogger(
        {
            "rx": lambda t, s=sc: float(s.scStateOutMsg.read().r_CN_N[0]),
            "ry": lambda t, s=sc: float(s.scStateOutMsg.read().r_CN_N[1]),
            "rz": lambda t, s=sc: float(s.scStateOutMsg.read().r_CN_N[2]),
            "vx": lambda t, s=sc: float(s.scStateOutMsg.read().v_CN_N[0]),
            "vy": lambda t, s=sc: float(s.scStateOutMsg.read().v_CN_N[1]),
            "vz": lambda t, s=sc: float(s.scStateOutMsg.read().v_CN_N[2]),
            "wx": lambda t, s=sc: float(s.scStateOutMsg.read().omega_BN_B[0]),
            "wy": lambda t, s=sc: float(s.scStateOutMsg.read().omega_BN_B[1]),
            "wz": lambda t, s=sc: float(s.scStateOutMsg.read().omega_BN_B[2]),
        },
        min_log_period=task_rate,
    )
    sim.AddModelToTask("task", loggers["sc_state"])

    sim.InitializeSimulation()
    sim.ConfigureStopTime(int(duration_s * NS))
    sim.ExecuteSimulation()

    results = {
        "time": np.asarray(loggers["time"].t_s),
        "sc_state": np.column_stack([
            np.asarray(loggers["sc_state"].rx),
            np.asarray(loggers["sc_state"].ry),
            np.asarray(loggers["sc_state"].rz),
            np.asarray(loggers["sc_state"].vx),
            np.asarray(loggers["sc_state"].vy),
            np.asarray(loggers["sc_state"].vz),
            np.asarray(loggers["sc_state"].wx),
            np.asarray(loggers["sc_state"].wy),
            np.asarray(loggers["sc_state"].wz),
        ]),
    }
    return results


# --------------------------------------------------------------------------
# 6. CSV output
# --------------------------------------------------------------------------
def write_csv(path: str, header: list, rows: list):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(header)
        wr.writerows(rows)


# --------------------------------------------------------------------------
# 7. Plotting
# --------------------------------------------------------------------------
def make_plots(results, out_dir, n_orbit, m_dipole, rho, cd, cr,
               cp_offset, albedo_factor, s_hat_orbit, eclipse_frac):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("  (matplotlib not available: figures skipped)")
        return

    os.makedirs(out_dir, exist_ok=True)
    t = results["time"]
    sc_state = results["sc_state"]

    # Compute all torques from logged state
    tau_hist = {}
    for k in range(len(t)):
        r = sc_state[k, 0:3]
        v = sc_state[k, 3:6]
        sigma = np.zeros(3)  # fixed attitude: MRP doesn't change (no dynamics)
        torques = compute_torques(r, v, sigma, t[k], n_orbit, m_dipole,
                                  rho, cd, cr, cp_offset, albedo_factor,
                                  s_hat_orbit, eclipse_frac)
        for name, val in torques.items():
            tau_hist.setdefault(name, []).append(val)

    tau_gg = np.array(tau_hist["gravity_gradient"])
    tau_gg_mag = np.linalg.norm(tau_gg, axis=1)

    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    names = ["gravity_gradient", "solar_radiation", "atmospheric_drag",
             "magnetic", "third_body", "albedo_ir"]
    titles = ["Gravity Gradient", "Solar Radiation Pressure",
              "Atmospheric Drag", "Magnetic", "Third-Body (Moon)",
              "Albedo / IR"]

    for ax, name, title in zip(axes.flat, names, titles):
        tau = np.array(tau_hist[name])
        mag = np.linalg.norm(tau, axis=1)
        ax.semilogy(t, np.maximum(mag, 1e-20))
        ax.set_ylabel("|tau| [N m]")
        ax.set_xlabel("Time [s]")
        ax.set_title(title)
        ax.grid(True, alpha=0.3)

    fig.suptitle("Disturbance Torque Magnitudes Over Time")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "disturbing_torques_all.png"), dpi=130)
    plt.close(fig)

    # Bar chart comparison
    fig2, ax = plt.subplots(figsize=(10, 6))
    peak_vals = [float(np.max(np.linalg.norm(np.array(tau_hist[n]), axis=1)))
                 for n in names]
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b"]
    bars = ax.bar(names, peak_vals, color=colors)
    ax.set_ylabel("Peak torque [N m]")
    ax.set_yscale("log")
    ax.set_title("Disturbance Torque Comparison (Peak Magnitude)")
    ax.grid(True, alpha=0.3, axis="y")
    plt.xticks(rotation=45, ha="right")
    for bar, val in zip(bars, peak_vals):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                f"{val:.1e}", ha="center", va="bottom", fontsize=8)
    fig2.tight_layout()
    fig2.savefig(os.path.join(out_dir, "disturbing_torques_comparison.png"),
                 dpi=130)
    plt.close(fig2)

    print(f"  Figures written to {out_dir}")


# --------------------------------------------------------------------------
# 8. Main
# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(
        description="Disturbing torque comparison using Basilisk modules")
    ap.add_argument("--orbits", type=float, default=5.0)
    ap.add_argument("--dt", type=float, default=10.0)
    ap.add_argument("--altitude", type=float, default=ALTITUDE)
    ap.add_argument("--dipole", type=str, default="typical",
                    choices=list(M_DIPOLE_PRESETS.keys()) + ["custom"],
                    help="Residual magnetic dipole preset (default typical)")
    ap.add_argument("--dipole-value", type=float, default=None,
                    help="Custom residual dipole value [A m^2] (overrides --dipole)")
    ap.add_argument("--rho", type=str, default="nominal",
                    choices=list(RHO_PRESETS.keys()) + ["custom"],
                    help="Atmospheric density preset (default nominal)")
    ap.add_argument("--rho-value", type=float, default=None,
                    help="Custom atmospheric density [kg/m^3] (overrides --rho)")
    ap.add_argument("--cd", type=str, default="nominal",
                    choices=list(CD_PRESETS.keys()) + ["custom"],
                    help="Drag coefficient preset (default nominal)")
    ap.add_argument("--cd-value", type=float, default=None,
                    help="Custom drag coefficient (overrides --cd)")
    ap.add_argument("--cr", type=str, default="nominal",
                    choices=list(CR_PRESETS.keys()) + ["custom"],
                    help="SRP reflection coefficient preset (default nominal)")
    ap.add_argument("--cr-value", type=float, default=None,
                    help="Custom SRP reflection coefficient (overrides --cr)")
    ap.add_argument("--albedo", type=str, default="nominal",
                    choices=list(ALBEDO_PRESETS.keys()) + ["custom"],
                    help="Earth albedo factor preset (default nominal)")
    ap.add_argument("--albedo-value", type=float, default=None,
                    help="Custom albedo factor (overrides --albedo)")
    ap.add_argument("--cp-offset", type=str, default="nominal",
                    choices=list(CP_OFFSET_PRESETS.keys()) + ["custom"],
                    help="Center-of-pressure offset preset (default nominal)")
    ap.add_argument("--cp-offset-value", type=float, default=None,
                    help="Custom CP offset [m] (overrides --cp-offset)")
    ap.add_argument("--orbit-mode", type=str, default="dawn_dusk",
                    choices=["dawn_dusk", "noon_midnight"],
                    help="SSO local-time mode: dawn_dusk (terminator, max Sun exposure) or noon_midnight (perpendicular to Sun line, eclipse)")
    ap.add_argument("--sweep", action="store_true",
                    help="Compute peak torque matrix for all parameter combinations")
    ap.add_argument("--no-plots", action="store_true")
    args = ap.parse_args()

    altitude = args.altitude
    r_orbit = R_EARTH + altitude
    n_orbit = math.sqrt(MU_EARTH / r_orbit ** 3)
    t_orbit = 2.0 * math.pi / n_orbit
    v_circ = math.sqrt(MU_EARTH / r_orbit)

    # Resolve environment parameter values from presets
    def _resolve(arg_preset, arg_value, presets, default_key):
        if arg_value is not None:
            return arg_value
        if arg_preset == "custom":
            return presets[default_key]
        return presets[arg_preset]

    M_DIPOLE = _resolve(args.dipole, args.dipole_value, M_DIPOLE_PRESETS, "typical")
    RHO = _resolve(args.rho, args.rho_value, RHO_PRESETS, "nominal")
    CD = _resolve(args.cd, args.cd_value, CD_PRESETS, "nominal")
    CR = _resolve(args.cr, args.cr_value, CR_PRESETS, "nominal")
    ALBEDO = _resolve(args.albedo, args.albedo_value, ALBEDO_PRESETS, "nominal")
    CP_OFFSET = _resolve(args.cp_offset, args.cp_offset_value,
                         CP_OFFSET_PRESETS, "nominal")
    ORBIT_MODE = args.orbit_mode

    # Sun direction in orbit frame depends on LTAN mode
    if ORBIT_MODE == "dawn_dusk":
        # Sun vector lies in orbit plane (terminator riding)
        S_HAT_ORBIT = np.array([1.0, 0.0, 0.0])
        ECLIPSE_FRAC = 0.02  # ~2% grazing eclipse
    else:  # noon_midnight
        # Sun vector perpendicular to orbit plane
        S_HAT_ORBIT = np.array([0.0, 0.0, 1.0])
        # Eclipse fraction for circular LEO at beta=90 deg
        # f_e = (1/pi) * acos(sqrt((R+h)^2 - R^2) / (R+h)) ... simplified
        ECLIPSE_FRAC = 0.35  # ~35% eclipse at noon-midnight 600 km

    duration_s = args.orbits * t_orbit
    dt_s = args.dt

    # Sun-pointing initial attitude: body x toward Sun, body z along orbit normal
    # A_BN = identity at t=0 (body frame = inertial frame)
    A_init = np.eye(3)
    sigma_init = dcm_to_mrp(A_init)
    omega_init = np.array([0.0, 0.0, 0.0])

    # Analytical estimates (peak)
    TAU_GG = 3.0 * n_orbit ** 2 * abs(IX - IZ)
    TAU_SRP = SRP_PRESSURE * MAX_AREA * CR * CP_OFFSET
    TAU_DRAG = 0.5 * RHO * v_circ ** 2 * CD * MAX_AREA * CP_OFFSET
    TAU_MAG = M_DIPOLE * B_EARTH
    TAU_3B = 3.0 * MOON_MU * r_orbit * abs(IX - IZ) / MOON_DIST ** 3
    TAU_ALBEDO = ALBEDO * TAU_SRP * 0.5  # albedo ~0.3 of SRP, avg view factor 0.5

    print("=" * 78)
    print("DISTURBING TORQUE COMPARISON - Basilisk")
    print("=" * 78)
    print(f"Orbit altitude : {altitude / 1e3:.1f} km")
    print(f"Orbit radius   : {r_orbit / 1e3:.1f} km")
    print(f"Mean motion    : {n_orbit:.6e} rad/s")
    print(f"Orbital period : {t_orbit:.1f} s ({t_orbit / 60.0:.1f} min)")
    print(f"Duration       : {args.orbits} orbits = {duration_s:.1f} s")
    print(f"Time step      : {dt_s} s")
    print(f"Spacecraft mass: {MASS} kg")
    print(f"Inertia        : [{IX:.4f}, {IY:.4f}, {IZ:.4f}] kg m^2")
    print(f"Attitude       : sun-pointing (initial, fixed inertial)")
    print(f"Mag dipole     : {M_DIPOLE:.4f} A m^2 ({args.dipole})")
    print(f"Atmo density   : {RHO:.1e} kg/m^3 ({args.rho})")
    print(f"Drag coeff     : {CD} ({args.cd})")
    print(f"SRP refl coeff : {CR} ({args.cr})")
    print(f"Albedo factor  : {ALBEDO} ({args.albedo})")
    print(f"CP offset      : {CP_OFFSET} m ({args.cp_offset})")
    print(f"Orbit mode     : {ORBIT_MODE} (eclipse {ECLIPSE_FRAC:.0%})")
    print()

    print("ANALYTICAL TORQUE ESTIMATES (peak values)")
    print("-" * 78)
    print(f"  Gravity gradient:    {TAU_GG:.3e} N m")
    print(f"  Solar radiation:     {TAU_SRP:.3e} N m")
    print(f"  Atmospheric drag:    {TAU_DRAG:.3e} N m")
    print(f"  Magnetic:            {TAU_MAG:.3e} N m")
    print(f"  Third-body (Moon):   {TAU_3B:.3e} N m")
    print(f"  Albedo / IR:         {TAU_ALBEDO:.3e} N m")
    print()

    # Run Basilisk simulation
    print("RUNNING: Basilisk orbit propagation")
    print("-" * 78)
    results = run_simulation(duration_s, dt_s, sigma_init, omega_init,
                             r_orbit, v_circ)

    # Compute all torques from logged state
    print("COMPUTING: All disturbance torques from Basilisk state")
    print("-" * 78)
    t = results["time"]
    sc_state = results["sc_state"]

    tau_hist = {}
    for k in range(len(t)):
        r = sc_state[k, 0:3]
        v = sc_state[k, 3:6]
        sigma = np.zeros(3)  # fixed inertial attitude (no control)
        torques = compute_torques(r, v, sigma, t[k], n_orbit, M_DIPOLE,
                                  RHO, CD, CR, CP_OFFSET, ALBEDO,
                                  S_HAT_ORBIT, ECLIPSE_FRAC)
        for name, val in torques.items():
            tau_hist.setdefault(name, []).append(val)

    # Report per-torque statistics
    torque_rows = []
    for name in ["gravity_gradient", "solar_radiation", "atmospheric_drag",
                 "magnetic", "third_body", "albedo_ir"]:
        tau = np.array(tau_hist[name])
        mag = np.linalg.norm(tau, axis=1)
        peak = float(np.max(mag))
        rms = float(np.sqrt(np.mean(mag ** 2)))
        mean = float(np.mean(mag))

        analytical = {
            "gravity_gradient": TAU_GG,
            "solar_radiation": TAU_SRP,
            "atmospheric_drag": TAU_DRAG,
            "magnetic": TAU_MAG,
            "third_body": TAU_3B,
            "albedo_ir": TAU_ALBEDO,
        }[name]

        ratio = peak / analytical if analytical > 0 else float("nan")
        status = "PASS" if abs(ratio - 1.0) < TOL_REL else "FAIL"

        torque_rows.append((name, peak, rms, mean, analytical, ratio, status))
        print(f"  {name:<20} peak={peak:.3e} rms={rms:.3e} "
              f"analytical={analytical:.3e} ratio={ratio:.3f} [{status}]")

    # Summary table
    print()
    print("=" * 78)
    print("DISTURBANCE TORQUE COMPARISON SUMMARY")
    print("=" * 78)
    print(f"{'Torque source':<24} {'Peak [N m]':>16} {'RMS [N m]':>14} {'Analytical':>18}")
    print("-" * 78)
    for name, peak, rms, mean, analytical, ratio, status in torque_rows:
        print(f"{name:<24} {peak:>16.3e} {rms:>14.3e} {analytical:>18.3e}")

    print()
    print("Ranking by peak magnitude:")
    ranked = sorted(torque_rows, key=lambda x: -x[1])
    for i, (name, peak, _, _, _, _, _) in enumerate(ranked, 1):
        print(f"  {i}. {name:<24} {peak:.3e} N m")

    all_pass = all(r[6] == "PASS" for r in torque_rows)

    print()
    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "results", "disturbing_torques")
    os.makedirs(out_dir, exist_ok=True)

    # CSV: time series
    rows = []
    for k in range(len(t)):
        row = [f"{t[k]:.6f}"]
        for name in ["gravity_gradient", "solar_radiation", "atmospheric_drag",
                     "magnetic", "third_body", "albedo_ir"]:
            tau = np.array(tau_hist[name][k])
            row.extend([f"{tau[0]:.12e}", f"{tau[1]:.12e}", f"{tau[2]:.12e}",
                        f"{float(np.linalg.norm(tau)):.12e}"])
        rows.append(row)
    header = ["t_s"]
    for name in ["gravity_gradient", "solar_radiation", "atmospheric_drag",
                 "magnetic", "third_body", "albedo_ir"]:
        header.extend([f"{name}_x_Nm", f"{name}_y_Nm", f"{name}_z_Nm",
                       f"{name}_mag_Nm"])
    write_csv(os.path.join(out_dir, "disturbing_torques_all.csv"), header, rows)
    print(f"  CSV written to {out_dir}/disturbing_torques_all.csv")

    # CSV: comparison
    comp_rows = []
    for name, peak, rms, mean, analytical, ratio, status in torque_rows:
        comp_rows.append([name, f"{peak:.12e}", f"{analytical:.12e}",
                          f"{ratio:.6f}", status])
    write_csv(os.path.join(out_dir, "torque_comparison.csv"),
              ["torque_source", "peak_Nm", "analytical_Nm", "ratio", "status"],
              comp_rows)
    print(f"  CSV written to {out_dir}/torque_comparison.csv")

    # Plots
    if not args.no_plots:
        make_plots(results, out_dir, n_orbit, M_DIPOLE,
                   RHO, CD, CR, CP_OFFSET, ALBEDO,
                   S_HAT_ORBIT, ECLIPSE_FRAC)

    print()
    print("=" * 78)
    print(f"Overall validation: {'PASS' if all_pass else 'FAIL'}")
    print("=" * 78)

    # Parameter sweep matrix
    if args.sweep:
        run_sweep(results["time"], results["sc_state"], n_orbit, t_orbit,
                  r_orbit, out_dir, S_HAT_ORBIT, ECLIPSE_FRAC)

    return 0 if all_pass else 1


if __name__ == "__main__":
    sys.exit(main())
