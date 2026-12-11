"""6U CubeSat parameters."""
import numpy as np

MU_EARTH = 3.986004418e14
R_EARTH = 6378.137e3
# Elliptical LEO: apogee 531 km, perigee 525 km, i=97.5 deg, RAAN=83.9 deg.
ORBIT_APOGEE_ALT_KM = 531.0
ORBIT_PERIGEE_ALT_KM = 525.0
ORBIT_INCLINATION_DEG = 97.5
ORBIT_RAAN_DEG = 83.9
ORBIT_SEMI_MAJOR_AXIS_M = R_EARTH + (ORBIT_APOGEE_ALT_KM + ORBIT_PERIGEE_ALT_KM) / 2.0 * 1000.0
ORBIT_PERIGEE_R_M = R_EARTH + ORBIT_PERIGEE_ALT_KM * 1000.0
ORBIT_APOGEE_R_M = R_EARTH + ORBIT_APOGEE_ALT_KM * 1000.0
ORBIT_ECCENTRICITY = (ORBIT_APOGEE_R_M - ORBIT_PERIGEE_R_M) / (ORBIT_APOGEE_R_M + ORBIT_PERIGEE_R_M)
R_ORBIT = ORBIT_SEMI_MAJOR_AXIS_M  # semi-major axis (used for period / orbit-hold ref)
V_CIRC = float(np.sqrt(MU_EARTH / R_ORBIT))
T_ORBIT = float(2.0 * np.pi * np.sqrt(R_ORBIT**3 / MU_EARTH))
MASS = 8.0
LX, LY, LZ = 0.10, 0.20, 0.30
IX = MASS/12.0*(LY**2+LZ**2)
IY = MASS/12.0*(LX**2+LZ**2)
IZ = MASS/12.0*(LX**2+LY**2)
INERTIA = np.diag([IX,IY,IZ])
INV_INERTIA = np.linalg.inv(INERTIA)

# ---- flight disturbance budget -------------------------------------------
# From 2026-12 the flight configuration carries both gravity gradient and the
# magnetic dipole torque (residual dipole |m| = 0.028 A m^2, see
# cpp/dynamics/sad_disturbance_config.h).  Drag, third body and SRP remain off
# unless a full-disturbance preset is requested.
DISTURBANCE_GRAVITY_GRADIENT = True
DISTURBANCE_MAGNETIC = True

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
# Thruster set: 0 = the 0.5 N block above (detumble-sized), 1 = 50 mN,
# 2 = 20 mN.  Same 12-jet geometry, allocator and block structure; only the
# impulse bit and the authority change.  The track-phase torque demand is
# 3-8 mN m at p99.9 and 3-8 uN m at the median, so the 0.5 N pulsing is coarse
# against the control resolution -- the micro sets trade detumble speed for
# resolution and must be flown with a matching ACS_TAU_MAX (Ty authority:
# 0.050 / 0.005 / 0.002 N m).
THRUSTER_PRESET = 0
ISP_JET = 220.0
G0 = 9.80665

GYRO_BIAS0 = np.array([0.05,-0.03,0.02])*1e-3  # rad/s (scaled)
GYRO_ARW = np.array([0.01,0.01,0.01])*1e-3

# ---- Safran STIM277H gyro, modelled like the course Simulink gyro ----
# (Matlab/collegues_slx/codes/Sensors (Task_1): caller_G72_sensors.m, lecture 8 p. 3,
#  lecture 10 p. 63; datasheet Report/References/safran-...-stim277h-datasheet.pdf)
SAFRAN_GYRO_ARW = 4.3633e-5          # 0.15 deg/sqrt(h)   [rad/sqrt(s)]
SAFRAN_GYRO_RRW = 2.4241e-7          # 0.3 deg/h/sqrt(h)  [rad/s/sqrt(s)]
SAFRAN_GYRO_BIAS0_MAX = 4.8481e-5    # 10 deg/h           [rad/s]  uniform
SAFRAN_GYRO_MISALIGN_MAX = 1.0e-3    # 1 mrad             [rad]    uniform
SAFRAN_GYRO_SCALE_MAX = 500.0e-6     # 500 ppm            [-]      uniform
SAFRAN_GYRO_FSR = 6.981317           # 400 deg/s          [rad/s]
SAFRAN_GYRO_LSB = 1.0665e-6          # 0.22 deg/h         [rad/s]
STAR_SIGMA = 1e-4
STAR_RATE_CAP = 0.1
STAR_DROPOUT = 0.05

# Selectable star tracker model: 'basilisk' (default) or 'terma' (Terma T1).
# 'basilisk' (0), 'terma' (1) or 'catalogue' (2, the pseudo-realistic sensor)
STAR_TRACKER_MODEL = 'basilisk'
# Exposure-streak layer (opt-in; default OFF: the flight path is unchanged).
# 'catalogue_streak' (model 4) selects the catalogue sensor with the layer on;
# the flags below also enable it on 'catalogue' (2) / the performance replica
# (3).  L = |omega| t_exp / IFOV; sigma_c = sqrt((L/sqrt12)^2 + psf^2) IFOV;
# sigma_eff = sqrt(band^2 + sigma_c^2).  Stars are lost for L > ST_STREAK_MAX_PX.
ST_STREAK = False
ST_STREAK_T_EXP = 0.02                 # exposure [s]
ST_STREAK_IFOV = 1.7044230976507124e-4 # 20 deg / 2048 px [rad/px]
ST_STREAK_PSF_SIGMA_PX = 0.6           # optical PSF sigma [px]
ST_STREAK_MAX_PX = 2.0                 # star-loss knee (smear budget) [px]
# Catalogue sensor mounting, the knobs the estimator optimiser tunes
# (optimization/st_mounting.py): boresight cant from body +Z and azimuth about
# +Z, degrees.  (45, 0) is the lab mounting z_S = [1 0 1]/sqrt(2).
# Star-tracker mounting for the canonical mission: the cost sweep optimum
# (duty knee at cant 53.5 deg, azimuth plateau 135-157 deg), see
# optimization/mount_floor_sweep.py and results_opt/mount_floor_sweep.json.
# 45/0 is the lab mounting and stays the kernel/ABI default.
ST_MOUNT_CANT_DEG = 53.5
ST_MOUNT_AZIM_DEG = 145.0
# TESTING ONLY (not the flight configuration): a second, independently mounted
# catalogue tracker, fused by selection.  See ScenarioSpec::st_secondary.
# 0 = off, 1 = selection (one frame per epoch), 2 = fusion (both frames as two
# sequential updates -> the effective measurement noise, and therefore the
# filter floor, drops by ~sqrt(2)).
ST_SECONDARY_MODE = 0
# The two-head design point from the roll-aware placement CMA scored on the
# report KPIs (results_opt/st_pair_result_track.json): primary 76.3/103.7
# (bank_optimizer two_head block) plus this second head.
ST2_MOUNT_CANT_DEG = 63.5800
ST2_MOUNT_AZIM_DEG = 207.9008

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
# Retuned 2026-11 against the smoothness-augmented cost: chatter down 4.3x for
# 2.3 s more settle time (budget is 278 s) and 0.036 deg more pointing error
# (requirement 1 deg).  See optimization/params.py DEFAULTS, kept identical.
ACS_K_DETUMBLE = 1.841568586
ACS_P_DETUMBLE = 0.2381602312
ACS_KI_DETUMBLE = 0.0009045354123
ACS_K_SLEW = 0.06659400242
ACS_P_SLEW = 0.05810896373
ACS_KI_SLEW = 0.007073240643
ACS_K_TRACK = 9.138817887
ACS_P_TRACK = 7.229520795
ACS_KI_TRACK = 6.002511933e-07

# Step-aware PD: scale gains so the explicit update is backward-Euler equivalent
# at the current dt. Keeps the track loop stable at dt=1.0. See
# diagnostics/IMPLICIT_PD_PROPOSAL.md.
IMPLICIT_PD = True
# The L1 allocator (thruster_mode 3) gives the plant its full authority, and
# at that authority the raw explicit PD in the detumble/slew phase (dt=0.1)
# limit-cycles: the mission never settles.  The step-aware scaling is
# therefore applied to every phase.
IMPLICIT_TRACK_ONLY = False

SUN_KEEP_IN_CONE_DEG = 0.2  # 0.2 deg half-angle cone
PD_INTEGRAL_LIMIT = 0.5
# Reaction wheel (behind a flag).
USE_RW = False
RW_TAU_MAX = 0.1
RW_MOMENTUM_MAX = 0.1
FEEDFORWARD_MAG = True
# Analytic feedforward: tau_ff = I*alpha_ref + omega_ref x I*omega_ref computed
# from the analytically known target LOS trajectory.  Cancels the nominal tracking
# torque so the feedback loop only sees residuals.  Disables the
# legacy magnetic-torque feedforward when both are on.
FEEDFORWARD_ANALYTIC = True
# Track-KPI entry gate (diagnostic): do not start accumulating the pointing
# cone until the sun angle has stayed inside this cone for the hold time.
# 0 disables the gate and restores the legacy "whole track phase" KPI.
TRACK_ENTRY_GATE_DEG = 2500.0 / 3600.0  # 2500 arcsec gate cone (~0.694 deg)
TRACK_ENTRY_HOLD_S = 30.0  # wait 30 s inside gate before measuring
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
QRAUKF_Q_BIAS = 5.876e-14        # Safran model RRW^2 = (2.4241e-7)^2 rad^2/s^3
QRAUKF_P0_ATT = 1e-8
QRAUKF_P0_BIAS = 1e-8
QRAUKF_GATE_SIGMA = 5.0
QRAUKF_GATE_BIAS_SIGMA = 3.0
QRAUKF_HUBER_DELTA = 1.0006600069038458
QRAUKF_RHO = 0.1684777281285375
# Decided by the four-case matrix in docs/R_ADAPT_PROPOSAL.md: with R = meas_sigma^2
# (the sensor's own, verified 19"), a fixed R is both the best performer and the only
# consistent one.  Adaptation cannot recover a wrong R because R and P are not
# jointly identifiable from the innovation: the biased old form inflated R (NIS
# 0.2), the unbiased windowed form collapses it (NIS 34), and both inherit P's
# over-estimation.  Fixed R: 15.6" quiet / 27" track, NIS ~1 (ideal ~3 raw).
QRAUKF_ADAPT = False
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
# ---- manoeuvre smoothness (PD optimiser, soft preference) ----------------
# Quadratic excess over these design targets.  A manoeuvre that changes the
# body rate by more than SMOOTH_ACCEL_* inside one control interval is what the
# attitude filter cannot follow (it samples the gyro once per interval) and what
# shakes the structure, so the controller tuning is steered towards gentler
# slews.  Raise the targets if a mission needs faster repointing.
# Smooth = chatter-free, not slow (see objective.smooth_cost): jerk plus the
# settle duration and the tracker-blind fraction, so the optimiser cannot buy
# smoothness with a slower manoeuvre or a longer dead-reckoning window.
SMOOTH_JERK_SETTLE_DEG_S3 = 100.0   # production is ~406
SMOOTH_JERK_TRACK_DEG_S3 = 8.0      # production is ~7.6
SMOOTH_SETTLE_TIME_S = 6.0          # production is ~4.7 s
SMOOTH_BLIND_FRAC = 0.55            # production is ~0.51
SMOOTH_SWITCH_PER_S = 1.0
SMOOTH_W_JERK_SETTLE = 0.30
SMOOTH_W_JERK_TRACK = 0.20
SMOOTH_W_SETTLE_TIME = 0.25
SMOOTH_W_BLIND = 0.15
SMOOTH_W_SWITCH = 0.10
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
# Pointing requirement for an Earth-target mission (POINT_MODE 1): the RMS
# error to the commanded ground/nadir target.  The Sun cone below applies only
# in Sun-pointing mode, so the two must not share a limit.
EARTH_POINT_CONE_DEG = 1.0
# Optimizer pointing-cost metric.  'angle' uses EARTH_POINT_CONE_DEG; 'ground'
# replaces it with the C++ WGS84 ground-distance p50 and p95.  The ground
# objective is p50 <= 10 m and p95 <= 120 m.
POINT_COST_MODE = 'angle'
EARTH_POINT_GROUND_P50_LIMIT_M = 10.0
EARTH_POINT_GROUND_LIMIT_M = 120.0  # p95
# Cascade controller (point_error_mode == 2): outer angle PID -> ground
# distance setpoint, inner distance loop -> track quat-PD torque.
CASCADE_OUTER_K = 3.0
CASCADE_OUTER_P = 0.0
CASCADE_OUTER_KI = 0.0

# ---- mounting: longest blind gap -----------------------------------------
# A duty cycle hides a long outage: through it the filter dead-reckons and the
# attitude drifts at its residual bias rate.  Score that drift, in degrees.
MOUNT_DRIFT_DEG_S = 0.004       # measured coast drift of the tuned bank
MOUNT_OUTAGE_ALLOW_S = 150.0    # gap allowed for free (a re-acquisition)
MOUNT_W_OUTAGE = 0.25           # relative to the duty penalty
EARTH_POINTING_ZENITH = False
EARTH_TARGET_LON_DEG = -117.68204783452153
EARTH_TARGET_LAT_DEG = 34.381835815142125
TS = 278.2200065567522  # time budget for detumble+slew (seconds)
# Reference rate limit in track [deg/s] (0 disables).  See
# ScenarioSpec::track_ref_rate_max.
TRACK_REF_RATE_LIMIT_DEG_S = 8.0
# Look-ahead sub-stepping in track: if the commanded torque will change the body
# rate above this threshold inside one control interval, the plant, sensors and
# filter run at SETTLE_DT for that interval (the controller keeps 1 s).  This is
# what lets the filter follow a retarget's rate ramp instead of lagging it.
TRACK_FINE_RATE_DEG_S = 3.0
# Guidance blend of the commanded target [deg/s]: the target direction steps
# when the ground point is occluded and the command falls back to nadir, and
# that step is the pointing jump.  Blend over ~2-3 s instead.  0 disables.
POINT_BLEND_RATE_DEG_S = 1.0   # 12 deg hand-over spread over ~12 s (see note)
# 1 deg/s was chosen over 2: with 3 seeds and the fused pair the truth-based
# estimator metrics are markedly better (est transient 3.27 -> 1.33 deg, rms
# 0.154 -> 0.095) and the pointing jump falls 2.64 -> 1.27 deg.  Slower than
# ~0.75 deg/s no longer improves the estimator (hand-over only lengthens), so
# the jump keeps falling only "by construction" (it is measured against the
# commanded reference).
# Hold the last valid ground LOS through an occultation instead of falling back
# to nadir: removes the command step at occlusion entry (it only steps when the
# target reappears, which the blend above smooths).
POINT_HOLD_LOS = False
# ---- guidance: the hand-over into a pass --------------------------------
# The ground point is visible only inside a pass, ~64 deg off nadir at the
# limb.  Holding nadir through the occultation and stepping to the target at
# the rise costs the *first minute of every pass*: with the blend alone the
# command needs 64 s for that step, and the pointing KPI never showed it
# because samples outside the cone are not accumulated (audit: 56 % of the
# in-pass samples were off target, median re-acquisition 68 s, 4394 deg*s of
# off-target error per run).
#   * POINT_LEAD_S starts the slew *before* the rise (straight-line orbit
#     propagation, the Earth rotates a fraction of a degree in 20 s), so the
#     spacecraft is already pointed when the target becomes visible;
#   * POINT_BLEND_SETTLE_S bounds the hand-over duration: for large steps the
#     blend rate rises to angle / settle, so the *command* arrives within 5 s
#     instead of 64 s.  The reference rate limiter (above) still caps the
#     attitude slew, so the lead does the real work.
# Measured (3 seeds, guidance_audit.py): re-acquisition 68 s -> 0 s, in-pass
# rms 12.0 -> 0.24 deg, max 67 -> 0.5 deg, off-target 4394 -> 268 deg*s (the
# floor, identical to commanding the ground LOS continuously).
# The *rate* of the hand-over is a propellant decision, not a pointing one:
# settling a 64 deg step in 5 s (13 deg/s of command) needs 0.205 mg of
# track-phase propellant against 0.050 mg for the old crawl, i.e. 4x, for the
# same end state.  Settling in 30 s (2.1 deg/s, still well inside the 8 deg/s
# reference limit and under the star tracker's 3 deg/s gate, so no frames are
# rejected) costs 0.059 mg -- 2 % more than the old guidance in total, with the
# same 0.24 deg / 0.5 deg in-pass error and the best estimate error of the
# variants.  The 60 s lead then covers the 30 s slew with a 30 s margin.
# The two passes need different leads: pass 1 rises without a large hand-over
# (a shorter lead is better; 1000-run r68 367.6 -> 335.1 m at 20 s, r95
# 2727 -> 2528 m), pass 2 follows the long nadir hold with a 64 deg hand-over
# (the 60 s lead is needed).  20 s is the compromise: 10 s gives a slightly
# better r68 (327.9) but a worse r95 (2613) and p90 (3684); 20 s keeps the
# pass-1 tails closer to the base.
POINT_LEAD_S = 20.0
POINT_LEAD2_S = 60.0
POINT_BLEND_SETTLE_S = 30.0
# ---- roll about the target line of sight (TESTING, default off) ----------
# The payload constrains only where +X points; the roll is free, and rolling
# about +X sweeps the canted tracker boresight on a cone of half-angle
# `st_mount_cant_deg`.  That is enough to hold the primary head out of the
# Earth-limb keep-out during the pass-2 outage (measured: 421 s baseline,
# 326 s at 40 deg of roll, 275 s at 60 deg, 58 s at 90 deg; estimate error
# 1636" -> 1346" / 1128" / 976").  It is off by default because a large roll
# bias rotates the payload image: the 90 deg setting that nearly closes the
# gap would turn the image by a quarter turn.  The residual below 60 deg is
# geometric, not a tuning failure: at the deepest point +X is only ~44 deg off
# nadir, so the best roll leaves the boresight 33 deg above the limb against a
# 30 deg keep-out.
POINT_ROLL_AVOID = False
POINT_ROLL_MAX_DEG = 60.0
POINT_ROLL_RATE_DEG_S = 1.0
POINT_ROLL_MARGIN_DEG = 5.0
# Unwinding is deliberately slow: a 90 deg release at 2 deg/s costs a ~1 s
# estimator lag, i.e. 2 deg of error, which is larger than the whole fused
# floor.  Engaging is fast (the keep-out is arriving), releasing has the coast.
POINT_ROLL_RELEASE_DEG_S = 0.25
# Manoeuvre budget for the roll-avoid law: how many bias engagements it may
# make and the dwell between them.  0 / 0 keeps the old continuous greedy law
# (unlimited, no dwell).  The placement optimiser scores these against fuel.
POINT_ROLL_N = 0
POINT_ROLL_DWELL_S = 0.0
T_END = TS + 2.0 * T_ORBIT  # total mission: detumble+slew+2 orbits track
