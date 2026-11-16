"""6U CubeSat parameters."""
import numpy as np

MU_EARTH = 3.986004418e14
R_EARTH = 6378.137e3
# 600 km Sun-synchronous LEO (6U mission orbit)
ALTITUDE = 600e3
R_ORBIT = R_EARTH + ALTITUDE
V_CIRC = float(np.sqrt(MU_EARTH / R_ORBIT))
T_ORBIT = float(2.0 * np.pi * np.sqrt(R_ORBIT**3 / MU_EARTH))
MASS = 8.0
LX, LY, LZ = 0.10, 0.20, 0.30
IX = MASS/12.0*(LY**2+LZ**2)
IY = MASS/12.0*(LX**2+LZ**2)
IZ = MASS/12.0*(LX**2+LY**2)
INERTIA = np.diag([IX,IY,IZ])
INV_INERTIA = np.linalg.inv(INERTIA)

# Standard 12-thruster 6-DOF set (ported from cubesat_12u_sim):
# 4 on the +/-X faces, 4 on the +/-Z faces, 4 on the +/-Y faces, mounted at the
# face edges so every thruster pair produces a moment arm.  Rank 6, full +/-
# authority on Fx/Fy/Fz/Tx/Ty/Tz.
_hx,_hy,_hz = LX/2, LY/2, LZ/2
THRUSTER_POS = np.array([
    [ _hx,  _hy, 0.0], [ _hx, -_hy, 0.0],   # +X face, push -X
    [-_hx,  _hy, 0.0], [-_hx, -_hy, 0.0],   # -X face, push +X
    [ _hx, 0.0,  _hz], [-_hx, 0.0,  _hz],   # +Z face, push -Z
    [ _hx, 0.0, -_hz], [-_hx, 0.0, -_hz],   # -Z face, push +Z
    [0.0,  _hy,  _hz], [0.0,  _hy, -_hz],   # +Y face, push -Y
    [0.0, -_hy,  _hz], [0.0, -_hy, -_hz],   # -Y face, push +Y
], dtype=float)
THRUSTER_DIR = np.array([
    [-1,0,0],[-1,0,0],
    [ 1,0,0],[ 1,0,0],
    [0,0,-1],[0,0,-1],
    [0,0, 1],[0,0, 1],
    [0,-1,0],[0,-1,0],
    [0, 1,0],[0, 1,0],
], dtype=float)
THRUSTER_TMAX = np.full(12, 0.5)  # 0.5 N for the 8 kg 6U bus (12U reference uses 1.0 N)
ISP_JET = 220.0
G0 = 9.80665

GYRO_BIAS0 = np.array([0.05,-0.03,0.02])*1e-3  # rad/s (scaled)
GYRO_ARW = np.array([0.01,0.01,0.01])*1e-3

# ---- Safran STIM277H IMU (Report/References/safran-...-stim277h-datasheet.pdf) ----
# Bias run-run ~4 deg/h -> turn-on bias; ARW 0.15 deg/sqrt(hr); bias instability 0.3 deg/h.
SAFRAN_GYRO_BIAS0 = np.array([1.94e-5, -1.46e-5, 9.7e-6])   # rad/s
SAFRAN_GYRO_ARW = np.array([4.36e-5, 4.36e-5, 4.36e-5])      # rad/sqrt(s)
SAFRAN_GYRO_BIAS_WALK = np.array([4.0e-6, 4.0e-6, 4.0e-6])   # rad/s/sqrt(s)
SAFRAN_BIAS_TAU = 300.0
STAR_SIGMA = 1e-4
STAR_RATE_CAP = 0.1
STAR_DROPOUT = 0.05

# Selectable star tracker model: 'basilisk' (default) or 'terma' (Terma T1).
STAR_TRACKER_MODEL = 'basilisk'

# Selectable IMU model: 'basilisk' (default) or 'safran' (Safran STIM277H).
IMU_MODEL = 'basilisk'

# ---- Terma T1 star tracker (docs/star_tracker_datasheet.pdf) ----
# Cross-boresight spatial error 3-sigma ~2.2 arcsec -> 1-sigma.
TERMA_STAR_SIGMA_STATIC = 3.5e-6
# Temporal noise per slew-rate band, 1-sigma [rad] (datasheet, +30 C).
TERMA_STAR_SIGMA_LOW = 2.8e-6    # |w| <= 0.5 deg/s   (1.7 arcsec 3-sigma)
TERMA_STAR_SIGMA_MID = 8.1e-6    # 0.5 < |w| <= 1.5 deg/s (5 arcsec 3-sigma)
TERMA_STAR_SIGMA_HIGH = 2.9e-5   # 1.5 < |w| <= 3.0 deg/s (18 arcsec 3-sigma)
TERMA_STAR_RATE_FULL = np.deg2rad(0.5)
TERMA_STAR_RATE_MID = np.deg2rad(1.5)
TERMA_STAR_RATE_REDUCED = np.deg2rad(3.0)
TERMA_STAR_SUN_EXCL_DEG = 26.0
TERMA_STAR_DROPOUT = 0.0
TERMA_STAR_ACQUISITION = 0.0

# The production gains: the CMA-ES optimum of the P3 re-tune on the 100 Hz
# settle plant (results_opt/opt_result.json, held-out validation
# 0.000099 +/- 0.000022, 16/16 paired wins against the pre-P3 reference).
ACS_K_DETUMBLE = 2.1217161824093567
ACS_P_DETUMBLE = 0.5141029108252019
ACS_KI_DETUMBLE = 0.0073269124935009654
ACS_K_SLEW = 2.8043225295862086
ACS_P_SLEW = 0.833109326666984
ACS_KI_SLEW = 0.05673288244630313
ACS_K_TRACK = 5.307858357166902
ACS_P_TRACK = 46.84842683990454
ACS_KI_TRACK = 1.3419646575931495e-06

# Step-aware PD: scale gains so the explicit update is backward-Euler equivalent
# at the current dt. Keeps the track loop stable at dt=1.0. See
# diagnostics/IMPLICIT_PD_PROPOSAL.md.
IMPLICIT_PD = True
# The L1 allocator (thruster_mode 3) gives the plant its full authority, and
# at that authority the raw explicit PD in the detumble/slew phase (dt=0.1)
# limit-cycles: the mission never settles.  The step-aware scaling is
# therefore applied to every phase.
IMPLICIT_TRACK_ONLY = False

SUN_KEEP_IN_CONE_DEG = 100.0 / 3600.0  # 100 arcsec half-angle cone (feedforward makes it reachable)
PD_INTEGRAL_LIMIT = 0.5
# Reaction wheel (behind a flag).
USE_RW = False
RW_TAU_MAX = 0.1
RW_MOMENTUM_MAX = 0.1
FEEDFORWARD_MAG = False
# Track-KPI entry gate (diagnostic): do not start accumulating the pointing
# cone until the sun angle has stayed inside this cone for the hold time.
# 0 disables the gate and restores the legacy "whole track phase" KPI.
TRACK_ENTRY_GATE_DEG = 0.0
TRACK_ENTRY_HOLD_S = 0.0
TRACK_ENTRY_RATE_TOL = 0.0  # rad/s; 0 ignores the rate condition

# ---- attitude estimator (star tracker + IMU, scaled UKF) ------------------
# EST-001: the filter follows Basilisk's sunlineUKF parameterisation
# (alpha/beta/kappa/gamma/q_obs).  The values below are the CMA-ES optimum
# (optimization/est_optimizer.py, 60 generations, pop 10, N=50, common random
# numbers) on the 100 Hz settle plant, tuned against the *whole mission*:
# the score is the mean of the track-phase and the settle-phase RMS error, so
# it sees the regime where the star tracker goes blind (43 % of the settle
# phase).  Held-out validation: 0.0145 deg in the track phase and 0.1703 deg
# in the settle phase (8/8 paired wins against the starting point).
# The track-only tuning is kept in results_opt/est_result_imu_track.json.
EST_ENABLED = True
UKF_GAMMA = 7.890065287076296           # process-noise scale of the time update
UKF_ALPHA = 0.041754865296506245          # sigma-point spread
UKF_BETA = 2.0                # Basilisk's recommended value
UKF_KAPPA = 0.0               # Basilisk's recommended value
UKF_Q_OBS = 9.999999936387264e-07       # measurement noise variance [rad^2]
UKF_Q_GYRO = 1.3484409821475885e-09      # attitude random walk
UKF_Q_BIAS = 1.9369063625900956e-09      # gyro bias random walk
UKF_P0_ATT = 1e-8            # initial attitude variance
UKF_P0_BIAS = 1e-8           # initial bias variance
UKF_GATE_SIGMA = 5.0         # innovation gate [sigma]
UKF_GATE_BIAS_SIGMA = 3.0    # separate gate for the bias update
UKF_TRACK_ONLY = False       # run the filter in every phase (the settle phase
                              # is integrated at 100 Hz, so the filter is
                              # sensor-limited there too)

# ---- QRAUKF (QRAUKF-001) --------------------------------------------------
# A separate quaternion robust adaptive UKF, disabled by default: it is
# selected with BatchParams.est_qraukf (or by enabling the block in Simulink).
# The values below are the CMA-ES optimum of
# optimization/qraukf_optimizer.py (variant 'imu', mission-wide score, 60
# generations, pop 10, N = 20, held out); the artifact is
# results_opt/qraukf_result_imu.json and the paired validation is
# results_opt/qraukf_validation.json.  The three per-variant optima are kept
# in optimization/qraukf_params.py (TUNED) and in results_opt/.
#
# The AttUkf above stays the production filter: the campaign ties it on the
# IMU variant and is only a clear win on the variants without an IMU (see
# docs/QRAUKF_PROPOSAL.tex, section 7).
QRAUKF_ENABLED = False
QRAUKF_ALPHA = 0.005654771079971104
QRAUKF_BETA = 2.0
QRAUKF_KAPPA = 0.0
QRAUKF_GAMMA = 37.28870631160345
QRAUKF_Q_OBS = 1.1586328595315525e-08
QRAUKF_Q_GYRO = 1.90096e-09      # STIM277H ARW^2 = (4.36e-5)^2 rad^2/s (Farrenkopf form)
QRAUKF_Q_BIAS = 1.6e-11          # STIM277H bias_walk^2 = (4.0e-6)^2 rad^2/s^3
QRAUKF_P0_ATT = 1e-8
QRAUKF_P0_BIAS = 1e-8
QRAUKF_GATE_SIGMA = 5.0
QRAUKF_GATE_BIAS_SIGMA = 3.0
QRAUKF_HUBER_DELTA = 1.0006600069038458
QRAUKF_RHO = 0.1684777281285375
QRAUKF_ADAPT = True
QRAUKF_P0_RATE = 2.5e-3
QRAUKF_Q_RATE = 1e-6
QRAUKF_Q_ATT = 1e-8
QRAUKF_R_RATE = 1e-6
# QRAUKF-002: on-line tuning.  Off by default; the flight filter behaves
# exactly as QRAUKF-001 until QRAUKF_ONLINE_OPT is enabled.  See
# optimization/online_qraukf.py and docs/ONLINE_QRAUKF_PLAN.md (WP4).
QRAUKF_ONLINE_OPT = False
QRAUKF_ONLINE_HORIZON = 10_000     # fused updates between relaunches
QRAUKF_ONLINE_NIS_GATE = 16.27     # chi2(3, 0.999)
QRAUKF_ONLINE_NIS_WINDOW = 50      # consecutive violations that trip the gate
QRAUKF_ONLINE_SIGMA0 = 0.15        # CMA-ES sigma after the first launch
QRAUKF_ONLINE_SIGMA0_FIRST = 0.4   # CMA-ES sigma on the first launch
QRAUKF_ONLINE_TRUST_REGION = 2.0   # theta in [TUNED/kappa, TUNED*kappa]
QRAUKF_ONLINE_POPSIZE = 6
# Objective scored by the on-line CMA-ES.  'nll' = innovation
# negative log-likelihood (no degenerate direction); 'S' = mean
# z'(P_zz+R0)^-1 z; 'R' = mean z'R_hat^-1 z.  See
# docs/ONLINE_QRAUKF_PLAN.md section 10 for the D1 table that
# motivates the choice.
QRAUKF_ONLINE_J_NORM = 'nll'
QRAUKF_ONLINE_LAMBDA = 0.1         # trust-region penalty weight (log space)
# The settle phase (detumble + slew) is integrated and sensed at 100 Hz while
# the controller keeps its 10 Hz interval.  The attitude loop runs at 8-13
# rad/s, which at dt=0.1 s is 0.8-1.3 rad of phase advance per sample: RK4
# barely resolved it, and the star tracker could not be sampled fast enough
# for the attitude filter to be sensor-limited.
SETTLE_SUBSTEPS = 10         # plant sub-steps per control interval
SETTLE_CTRL_DECIM = 10       # plant sub-steps between control updates

# REQ-001 option (b): in-flight orbit radius hold.  "Residual keeper" setting:
# the energy servo only fires when the semi-major-axis error already exceeds
# the deadband, so the nominal case is nearly free and a launcher that misses
# the dispersion spec is corrected rather than lost.
ORBIT_HOLD = True
ORBIT_HOLD_A_DEADBAND_M = 1000.0   # energy deadband [m]
ORBIT_HOLD_DEADBAND_M = 0.0        # radial deadband [m] (radial servo off)
ORBIT_HOLD_K_A = 1e-4              # energy servo gain [1/s^2]
ORBIT_HOLD_K_X = 0.0               # radial position gain [1/s^2]
ORBIT_HOLD_K_XD = 0.0              # radial rate gain [1/s]
ORBIT_HOLD_MAX_ACCEL = 0.125       # acceleration limit [m/s^2] (1 N on 8 kg)

# Optimizer cost shaping.  Errors inside the box/cone are quadratic; outside
# they grow exponentially so the optimizer strongly avoids violations.
ORBIT_BOX_KM = 5.0
COST_BOX_WEIGHT = 1.0
COST_CONE_WEIGHT = 1.0
COST_EXP_RATE = 1.0
ACS_SLEW_QUAT = np.array([0,0,np.sin(np.pi/4),np.cos(np.pi/4)])  # 90 deg about Z
ACS_TAU_MAX = 0.1  # body torque command limit (Nm); avoids allocator saturation limit cycles
# Orbit injection dispersion used by the Monte Carlo campaigns.
# REQ-001 (c): the +/-1 km / +/-0.5 m/s spec violated the 5 km radius box
# (P(violation) = 3.3e-4 over 6000 runs).  Tightened to +/-0.7 km / +/-0.35 m/s,
# which restores the requirement with ~1.3 km of margin.  See
# docs/REQ-001_ORBIT_BOX.md and diagnostics/_check_box_spec.py.
#
# The numbers are the launcher's **3-sigma envelope**: the draw is a white
# Gaussian with sigma = envelope/3, truncated at 3 sigma, so no draw ever
# leaves the stated envelope.  The law lives in
# cpp/simulation/sad_dispersion.{h,cpp} -- one implementation, shared by the
# batch, the diagnostics and the Simulink Monte-Carlo model.
DISP_R_KM = 0.7       # 3-sigma envelope, km, on each ECI position axis
DISP_V_MPS = 0.35     # 3-sigma envelope, m/s, on each ECI velocity axis
R0_ECI = np.array([R_ORBIT,0.0,0.0])
V0_ECI = np.array([0.0,V_CIRC,0.0])
EULER0 = np.radians(np.array([10.0,5.0,0.0]))
OMEGA0_BODY = np.radians(np.array([1.0,0.5,-0.5]))
HEYOKA_TOL = 1e-12
DT = 0.1
TRACK_DT = 1.0  # integration step during the track phase (s); implicit PD keeps it stable
# Pointing target mode: 0 = sun (default), 1 = Earth (nadir/zenith).
POINT_MODE = 1
EARTH_POINTING_ZENITH = False
EARTH_TARGET_LON_DEG = 50.19364744483815
EARTH_TARGET_LAT_DEG = -56.998709373279965
TS = 278.2200065567522  # time budget for detumble+slew (seconds)
T_END = TS + 2.0 * T_ORBIT  # total mission: detumble+slew+2 orbits track
