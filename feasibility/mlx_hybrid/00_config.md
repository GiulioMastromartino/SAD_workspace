# Phase 0 — Configuration discovery and feasibility pre-check

**Status: STOP for confirmation (end of Phase 0).**
No existing simulation code has been modified. All probes live in
`feasibility/mlx_hybrid/` and are listed in §0.4.

**Scope:** the SAD mission Monte Carlo, i.e. `sad_py.run_mission_batch` →
`cpp/mission_batch/sad_mission_batch.cpp` → `cpp/simulation/sad_single_run.cpp`.
Prior MLX prototyping outside `Python/SAD_Project` is **out of scope** (per
instruction). The intended production vehicle for the fp32 path is an
**MLX kernel invoked from C++**, not the Python `mlx` driver.

---

## 0. Pins and reproducibility

| item | value |
|---|---|
| Parent repo commit | `40fe45c92eb86ebc8f280a6e95fbd141177e07ab` |
| Working branch | `feasibility/mlx-hybrid` (created for this study) |
| SAD C++ build | Release, `-O3 -DNDEBUG`, Heyoka ON but `use_heyoka=false` |
| `sad_py` binary | `Python/SAD_Project/python/sad_py.cpython-311-darwin.so` (built 2026-11-30 08:34) |
| Python | 3.11.16 (`Python/env`), 3.12.7 (system) |
| NumPy / cma | 2.4.6 / 4.5.0 |
| MLX | 0.32.3 (env), 0.32.0 (system) |
| macOS | 27.2 (build 26B5112a), arm64 |
| CPU | Apple M2, 8 logical cores (4 performance + 4 efficiency), 24 GB unified |
| Seeds used | 42 (metrics/timing/opt-gen); 1000+100·rep (waves); `build_batch_params(DEFAULTS, disperse=True, timing=False)` |
| MLX fp64 check | CPU stream is true IEEE double (`1+2^-52` differs; 64×64 matmul matches NumPy exactly). GPU raises `ValueError: float64 is not supported on the GPU`. |

The machine is **not** 4 cores: it is 8 logical cores. The 4 performance cores
are the relevant "4-core" machine; §7 reports both W=4 and W=8.

### 0.4 Reproducer scripts

| script | output | command |
|---|---|---|
| `phase0_params.py` | resolved `BatchParams` | `PYTHONPATH=.:Python/SAD_Project ./Python/env/bin/python feasibility/mlx_hybrid/phase0_params.py` |
| `phase0_wave.py` | `phase0_wave.json` | `OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 PYTHONPATH=. ./Python/env/bin/python feasibility/mlx_hybrid/phase0_wave.py 20` |
| `phase0_metrics.py` | `phase0_metrics.json` | `OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 PYTHONPATH=. ./Python/env/bin/python feasibility/mlx_hybrid/phase0_metrics.py 500 42` |
| `phase0_optgen.py` | `phase0_optgen.json` | `OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 PYTHONPATH=. ./Python/env/bin/python feasibility/mlx_hybrid/phase0_optgen.py` |
| `phase0_mlx_prototype.py` | `phase0_mlx_prototype.json` | `PYTHONPATH=. ./Python/env/bin/python feasibility/mlx_hybrid/phase0_mlx_prototype.py` |
| `run_phase0.sh` | runs all of the above | `bash feasibility/mlx_hybrid/run_phase0.sh` |

All numbers below come from these five runs on 2026-11-30 unless a file is
cited. The MLX prototype numbers (§8.3) come from the fifth script and are
labelled as such.

---

## 1. Dynamics

### 1.1 Orbit, epoch, duration

Resolved production configuration from `build_batch_params(DEFAULTS)`:

| quantity | value | source |
|---|---|---|
| semi-major axis `R_ORBIT` | **6 906 137 m** (520 km, not the 6 978 137 m header default) | `core/config.py` → `objective.py:65` |
| eccentricity | 4.343 96e-4 | `core/config.py` |
| inclination / RAAN | 97.5° / 83.9° | `core/config.py` |
| mass | 8.0 kg | `BatchParams` |
| nominal rate | `(0.017, 0.0087, -0.0087)` rad/s | `sad_mission_batch.cpp:293` |
| epoch | **none** — `t_` starts at 0; no JD/MJD in the kernel | `sad_single_run.cpp:766` |
| orbital period | 5 711.7 s (`T = 2π√(a³/μ)`); track = 2 T = 11 423.4 s | `SingleRun::orbital_period()` |
| mission length | settle 6.9 s + track 11 424 s = **11 431 s**; per-run control steps **11 493**, per-run RK4 steps **12 177** (the extra 63 over 69·10+11 424 are retarget-window substeps) | measured, `phase0_metrics.json` |
| control cadence | settle 10 Hz (0.1 s), track 1 Hz (`track_dt=1.0`) | `sad_single_run.cpp:1294-1304` |
| plant cadence | settle 100 Hz (10 × 0.01 s per control interval), track 1 Hz | same |
| output cadence | one KPI/history sample per control interval (10 Hz settle, 1 Hz track) | `sad_single_run.cpp:2176-2368` |

The initial state is on the +X axis at perigee, then rotated by inclination and
RAAN (`sad_mission_batch.cpp:281-353`). There is no ephemeris epoch; the Sun is
a circular sweep with `year = 365.25·86400 s`, `phase0 = π/2`, and the Moon is a
circular 5.145°-inclined orbit with a 27.321661 d period
(`sad_env_sun.cpp:33-38`, `sad_disturbance_config.h:105-108`). The Earth
rotation for the ground target uses `ω_e = 7.2921159e-5 rad/s`
(`sad_single_run.cpp:1355,2210`); the magnetic model uses `7.2921150e-5`
(`sad_disturbance.cpp:155`) — a 1.2e-12 relative inconsistency, immaterial here.

### 1.2 State layout

Integrated plant state, **13 doubles**, row order
`[r(3), v(3), q(4), ω(3)]` (`sad_dynamics.cpp:18-24,51-64`):

| block | meaning | units |
|---|---|---|
| `r[0:3]` | inertial position | m |
| `v[0:3]` | inertial velocity | m/s |
| `q[0:4]` | body-from-inertial unit quaternion, **scalar-last** `[x,y,z,w]` | – |
| `ω[0:3]` | body angular rate | rad/s |

Not in the RK4 vector (advanced separately):

| block | contents | advance | source |
|---|---|---|---|
| thruster state | 12 on-time accumulators, fuel | explicit Euler per control interval | `sad_actuator_thruster.cpp:449-455` |
| PD integral | 3 states, clamped ±0.5 | explicit Euler at control rate | `sad_controller_quat_pd.cpp:51-55` |
| mission state | phase, phase_time | Euler | `sad_mission_sequencer.cpp:22` |
| reaction wheels (optional) | 3 momenta | Euler | `sad_single_run.cpp:1854` |
| estimator | AttUkf 6-state / QRAUKF 9-state (12 with two heads), covariance 6×6 / 9×9 / 12×12 | separate filtered update | `sad_att_ukf.h:173-207`, `sad_qraukf.h:187-290` |

The plant RHS is **autonomous**: `rhs(p, x, u, dx)` has no time argument
(`sad_dynamics.cpp:16`). All time dependence enters through the held wrench
and the environment sample. The quaternion is re-normalised inside every RHS
call and after every step (`sad_dynamics.cpp:22,78`), so the step map is RK4 +
projection, not a pure polynomial.

### 1.3 Integrator

- **Fixed-step classical RK4**, hard-coded in `dynamics_step`
  (`sad_dynamics.cpp:57-81`): `k1=f(x)`, `k2=f(x+h/2 k1)`, `k3=f(x+h/2 k2)`,
  `k4=f(x+h k3)`, `x += h/6(k1+2k2+2k3+k4)`.
- The body wrench `u` is **held constant across all four stages**
  (`sad_dynamics.cpp:61-62`). Nominal stage times are `t, t+h/2, t+h/2, t+h`,
  but they are not passed to the RHS.
- `cpp/core/sad_integrator.h` defines a generic `rk4_step` with explicit stage
  times; it is **dead code** (no caller). Do not model the plant from it.
- Optional Heyoka Taylor backend exists (`use_heyoka`, tol 1e-12) but is off in
  production (`BatchParams::use_heyoka=false`).
- No dense output and no stage-time table export. One control-interval sample
  per KPI step.

**Consequence for the hybrid:** because the wrench is ZOH and the RHS is
autonomous, the reference state at every RK4 stage can be reconstructed in
fp64 from (control-interval state, held wrench) with the same RK4. A stage-time
export is not strictly required; a control-interval table plus the held wrench
is sufficient. This is the minimal-export path proposed in §6.3.

### 1.4 Force and torque terms

Only gravity and gravity gradient are inside the RK4 RHS. Everything else is a
wrench held over the substep (`sad_single_run.cpp:1948-1950`).

| term | function / file:line | depends on | smooth? | default |
|---|---|---|---|---|
| Two-body gravity | `rhs`, `sad_dynamics.cpp:26-28`, `−μ r/‖r‖³`, `‖r‖` floored at 1e3 m | absolute `r` | yes | **on** |
| Gravity gradient | inside RHS, `sad_dynamics.cpp:35-43`, `3μ/‖r‖⁵ (r_b × I r_b)` | `r`, `q` | yes | **on** |
| Drag | `drag_wrench_b`, `sad_disturbance.cpp:73-101`; cannonball, exponential atmosphere fallback | `r`, `v`, `q` | smooth + branch on `rho≤0` | off |
| Magnetic residual dipole | `magnetic_torque_b`, `sad_disturbance.cpp:186-196`; tilted dipole fallback | `t` (GMST), `r`, `q` | smooth | off |
| Third body (Sun+Moon) | `third_body_wrench_b`, `sad_disturbance.cpp:228-250`; force only, zero torque | ephemeris, `r` | smooth | off |
| SRP | `solar_radiation_wrench_b`, `sad_disturbance.cpp:309-347`; conical shadow | `r`, Sun/Moon, `q` | C⁰ piecewise (4 branches) | off |
| Albedo | **not implemented** — `environment/albedo.cpp` is a 21-line stub | – | – | off |
| Spherical harmonics / J2 | **not implemented** — `dynamics/spherical_harmonics.cpp` is a stub | – | – | – |
| Thrusters | `thruster_step`, `sad_actuator_thruster.cpp:429-451`; `F=Σ u_i t_max,i d_i`, `T=Σ p_i×F_i` | commanded throttle, geometry | **discontinuous** (L1 allocator) | **on** |
| Reaction wheels | `sad_single_run.cpp:1843-1858`, clip ±`rw_tau_max`, stop at `h_max` | command, momentum | discontinuous | off |
| Orbit hold | `orbit_hold_step`, `sad_orbit_hold.cpp:41-61`; energy deadband 1000 m, `a≤0.125 m/s²` | `r`, `v` | discontinuous onset | **on** |
| External input | `ext_.force_b`, `ext_.torque_b` | caller | – | off |

The production disturbance set is **gravity gradient only**
(`disturbance.gravity_gradient=true`, drag/magnetic/third-body/SRP false;
verified in `phase0_params.py`). The "complete" preset (`complete_batch_params`)
enables all five, but is not the default.

Hot-path cost per run (timing registry, 5 runs, `timing=true`, so ~40 % overhead):

| slot | ms/run | share |
|---|---:|---:|
| `loop_iteration_total` | 37.0 | 100 % |
| `att_ukf_step` | 9.67 | 26 % |
| `dynamics_step` (12 177 calls) | 8.45 | 23 % |
| `rhs_total` (48 708 calls) | 7.06 | 19 % |
| `alloc_l1_blocks` | 2.09 | 6 % |
| `sun_step` | 1.84 | 5 % |
| `startracker_step` | 1.38 | 4 % |
| `thruster_step` | 1.19 | 3 % |
| `quatpd_step` | 0.32 | <1 % |
| `per_run_setup` | 0.032 | <1 % |

With `timing=false`, the measured cost is **27.0 ms/run** (estimator on) and
**12.5 ms/run** (estimator off) single-threaded.

---

## 2. GNC

| element | implementation | portability |
|---|---|---|
| Loop | closed loop, control on **truth** by default (`ctrl_use_est=false`); AttUkf runs as an observer (telemetry only) | portable |
| Estimator | AttUkf 6-state (attitude error 3 + gyro bias 3), 13 sigma points, 5σ gate, reset after 10 rejects. QRAUKF 9-state (attitude 3 + gyro bias 3 + tracker bias 3), 19 sigma points, Huber + adaptive R, 5σ gate | portable with masks; covariance conditioning is an fp32 risk |
| Attitude control | `QuatPD`: `τ = −K_e e − P_e(ω−ω_ref) − K_i,e∫e`; three gain sets (detumble/slew/track); step-aware gain scaling `D=1+ΔtP/I+½Δt²K/I`; integral clamp ±0.5; `τ_max=0.1 N·m` | portable; quaternion shortest-path error is discontinuous at 180° |
| Guidance | Earth ground target (`point_mode=1`, lon −117.682°, lat 34.382°), nadir hold while occluded, blend 1°/s, reference-rate limit 8°/s, fine rate 3°/s, lead 60 s, settle blend 30 s | portable with masks |
| Actuators | 12 monoprop jets, 0.5 N, Isp 220 s, **L1 block allocator** (union-find blocks, exact 2-jet L1, active-set t_max fix-up, 30-iteration bisection on infeasibility) | **not portable as-is**; branchy combinatorial |
| Saturation | per-axis torque clip ±0.1 N·m, per-jet throttle [0,1] and `t_max` | portable with masks |
| Mode switches | detumble→slew at `|ω|<0.05 rad/s` and `t>2 s`; slew→track at `angle_err<0.1 rad` and `|ω|<0.05 rad/s`; settle timeout at `TS=278.22 s` | portable with masks |
| Sensors | star tracker model 0 (σ=1e-4 rad, rate cap 0.1 rad/s, 5 % dropout, Sun/Earth keep-out); IMU model 0 (ARW 1e-4 rad/s/√Hz, bias OU τ=300 s) | portable if noise is keyed/tabulated; dropout is a mask |
| Burns | none — the 12 jets are attitude/\(\Delta v\) actuators; thruster pulses every control step | – |
| Eclipse / visibility | no plant eclipse switch (`dist_in_.eclipse` forced false, `sad_single_run.cpp:1228`); ground-target visibility is a boolean LOS test | portable with masks; C⁰ |
| Filter bank | optional up to 4 members, scheduled on rate and coast age | portable with masks |

The GNC chain is evaluated once per control interval; the sensor + filter chain
runs **once per plant substep** by default (12 177 calls/run), or once per
control interval with `lqg_ordering`. This matters for precision: changing
`settle_substeps` changes the number of noise draws per second, so trajectories
differ for *two* reasons (integration and noise realisation).

---

## 3. Monte Carlo setup

### 3.1 Dispersion

`cpp/simulation/sad_dispersion.{h,cpp}`. Every quantity is a **3-sigma
envelope**, drawn from `N(0,(E/3)²)` truncated at `±E` (or uniform on `[-E,E]`
if `flat=true`). One independent `mt19937_64` stream per run, seeded by
`splitmix64(seed·φ + run)`; draw order is part of the contract.

| quantity | envelope (3σ) | source |
|---|---:|---|
| injection position, per ECI axis | 700 m | `config.py` `DISP_R_KM=0.7` |
| injection velocity, per ECI axis | 0.35 m/s | `config.py` `DISP_V_MPS=0.35` |
| mass, relative | 5 % | `sad_dispersion.h:44` |
| inertia, per axis relative | 5 % | `:45` |
| thruster `t_max`, per jet relative | 5 % | `:46` |
| star-tracker noise scale | 20 % | `:47` |
| attitude error, per component | 0.08 rad (4.58°) | `:48` |
| tip-off rate, per axis | 1.5° | `:49` |

The nominal state is built from `R_ORBIT`, `eccentricity`, `inclination_deg`,
`raan_deg`; there is **no API to pass explicit per-run r0/v0/q0/w0 or explicit
dispersion vectors**. `sad_py.dispersion_draw` exists but its output cannot be
fed back into `run_mission_batch`.

### 3.2 Noise

| source | draws | seed | replayable today? |
|---|---|---|---|
| star tracker model 0/1/2 | 1 uniform (dropout) + 3 normals per frame, per **plant substep** | `seed+run` | no table; RNG state only |
| star tracker model 3 | keyed by `(seed, frame)`; calibrated tables | `perf_seed` | **yes** (model 3 only) |
| IMU model 0/1 | 6 normals per call (ARW + bias walk) per plant substep | `seed+run` | no table |
| thruster truth | 1 normal per jet per control step (only if enabled) | `seed^0x85EBCA6B` | no table; **off** in production |
| QRAUKF/AttUkf | deterministic; noise enters only as covariance | – | n/a |
| controller diagnostics | 3+3 normals per control step (off by default) | derived seeds | no |

All simulation dtypes are `double` (fp64). The batch call is single-threaded;
parallelism is external: `ProcessPoolExecutor` in `diagnostics/mc8_workers.py`,
`ThreadPoolExecutor` in `optimization/optimizer.py` (the pybind call releases
the GIL when no live `env` provider is passed).

### 3.3 Current wall times

| configuration | wall | per run |
|---|---:|---:|
| 1 run, estimator on (cold process 0.12 s incl. import) | 27.7 ms | **27.0 ms** |
| 1 run, estimator off | 12.5 ms | **12.5 ms** |
| 1 000 runs, 8 processes, estimator on | 5.63 s | 5.6 ms aggregate |
| 1 000 runs, 8 processes, estimator off | 2.61 s | 2.6 ms aggregate |
| 10 000 runs, 8 processes, estimator on | ~56 s (extrapolated from 5.63 s/1k) | 5.6 ms |
| 10 000 runs, 8 processes, estimator off | ~26 s | 2.6 ms |
| optimizer generation, P=15, N=20, W=8, estimator off | 0.75–0.86 s | 2.5–2.9 ms |
| optimizer generation, P=15, N=20, W=8, estimator on | 1.70–1.73 s | 5.7 ms |

---

## 4. Metrics, requirements, measured variability

### 4.1 Metrics returned

`run_mission_batch` returns ~137 keys (`pybind_module.cpp:1058-1206`). The
mission/control arrays are the relevant ones:

- `final_rate` [rad/s], `fuel_used` [kg], `detumble_settle` [s],
  `slew_settle` [s], `orbit_err` [km], `box_max` [km];
- `track_ang_mean`, `track_ang_max` [deg] — body +X to **Sun** (diagnostic in
  Earth-point mode);
- `point_ang_rms/mean/max`, `point_raw_rms/max`, `point_cone_rms/max/frac`,
  `point_visible_frac` [deg] — error to the **commanded Earth target**;
- `est_att_rms/max`, `est_att_rms_track/settle/detumble/slew`, `est_att_rms_obs/quiet/coast`,
  `est_bias_rms`, `est_st_bias_*`, `est_nis_*`, `est_nees_*`, `jae_faults`;
- `st_*` sensor diagnostics, `ctrl_*` smoothness metrics, `thr_*` firing metrics;
- `reached_track`, `failed`, `track_gate_open/count/ang_max`;
- optional `hist_*` for **one** run (`history_run`, default 0) at control cadence.

### 4.2 Requirements

| metric | requirement | source |
|---|---|---|
| orbit radius box | `abs(|r|−R_orbit) ≤ 5 km`, `P ≥ 1−1e-4`, 0 violations in ≥30 000 runs | `docs/REQ-001_ORBIT_BOX.md:1-20,86,124`; `config.py:263` |
| Earth pointing cone | **1.0°** hard in the optimizer (`point_mode=1`) | `config.py:313`; `objective.py:305-308` |
| Sun keep-in cone | 0.2° in config; 15° in the older REQ-002 docs | `config.py:140`; `docs/Control_and_Attitude_Design_Spec.tex:281-284` |
| settle budget | reach track before `TS=278.22 s` | `config.py:324`; `single_run.cpp:1315` |
| fuel | nominal ~0.59 g, worst ~2.02 g, tank 2.2 cm³ | `ControlSpec.tex:285-287,1877` |
| estimator RMS | <0.05° track (soft) | `ControlSpec.tex:288-289` |

**Three different cone numbers coexist:** 15° (KPI accumulation gate,
`BatchParams::point_cone_deg`), 1.0° (Earth requirement / optimizer cost), 0.2°
(Sun config). They are not interchangeable.

### 4.3 Measured distribution (N=500, seed 42, production config)

`phase0_metrics.json`; 0 failed, 500/500 reached track, 13.79 s, 27.6 ms/run.

| metric | mean | σ | CV | p50 | p99 | max |
|---|---:|---:|---:|---:|---:|---:|
| `final_rate` [rad/s] | 1.1010e-3 | 4.28e-8 | 3.9e-5 | 1.1010e-3 | 1.1011e-3 | 1.1011e-3 |
| `fuel_used` [kg] | 1.3153e-3 | 9.27e-5 | 7.0 % | 1.2959e-3 | 1.8079e-3 | 2.0134e-3 |
| `detumble_settle` [s] | 2.0 | ~0 | 0 | 2.0 | 2.0 | 2.0 |
| `slew_settle` [s] | 6.9 | ~0 | 0 | 6.9 | 6.9 | 6.9 |
| `orbit_err` [km] | 1.937 | 0.188 | 9.7 % | 1.912 | 2.400 | 2.468 |
| `box_max` [km] | 3.399 | 0.424 | 12.5 % | 3.249 | 4.603 | 4.739 |
| `point_ang_rms` [deg] | 0.24169 | 1.88e-4 | 0.08 % | 0.24171 | 0.24207 | 0.24212 |
| `point_ang_max` [deg] | 0.53196 | 5.33e-4 | 0.10 % | 0.53198 | 0.53310 | 0.53330 |
| `point_cone_frac` | 1.0 | 0 | 0 | 1.0 | 1.0 | 1.0 |
| `point_visible_frac` | 0.11092 | 1.13e-4 | 0.10 % | 0.11090 | 0.11116 | 0.11125 |
| `est_att_rms_track` [deg] | 0.21369 | 8.28e-4 | 0.39 % | 0.21367 | 0.21579 | 0.21644 |
| `est_att_rms_settle` [deg] | 0.09120 | 4.74e-3 | 5.2 % | 0.09091 | 0.10233 | 0.10476 |
| `est_att_max` [deg] | 2.4179 | 0.0484 | 2.0 % | 2.4151 | 2.5354 | 2.5656 |
| `est_nis_mean` | 0.50494 | 0.0228 | 4.5 % | 0.50684 | 0.54765 | 0.56300 |
| `est_nees_att_mean` | 0.03016 | 2.39e-3 | 7.9 % | 0.03010 | 0.03630 | 0.03777 |
| `ctrl_jerk_rms_track` [deg/s³] | 9.3895 | 0.1715 | 1.8 % | 9.3895 | 9.7749 | 10.1535 |

The current batch default's `est_att_rms_track` is **0.214°**, about 4× the
0.05° soft requirement and 15× the README's 0.0346°; the latter belongs to the
QRAUKF estimator-driven config, not this one. This is another reason the
target configuration must be fixed before Phase 1.

**Critical observation:** several headline metrics are almost deterministic
across runs. `final_rate` varies by 3.9e-5 relative, `point_ang_rms` by 8e-4
relative, and the settle times are exactly 2.0/6.9 s for every run. The 5 %
mass/inertia and 0.08 rad attitude dispersions do not move them; they are set
by the thruster limit cycle and the fixed phase logic. For these metrics a
paired fp32 error almost any size makes `r = σ_d/σ > 1`, so the bias gate
cannot certify a large N. The orbit metrics (`box_max` 12.5 %, `orbit_err`
9.7 %) and `fuel_used` (7 %) are the ones with usable MC variability.

### 4.4 Rare events and censoring

- **Box violation:** old ±1 km/±0.5 m/s spec gave `P=3.3e-4` (2/6000, max
  5.233 km, `REQ-001.md:46,118`). The current tighter spec + orbit hold gave
  **0/30 000**, max 2.068 km (`REQ-001.md:118-124`). The *current* production
  config measured here has `box_max` mean 3.40 km and max 4.74 km — much closer
  to the 5 km limit than the 30 k artifact (max 2.07 km). This config drift is
  a real risk: a `1e-4` box claim is not supportable from N=500.
- **Pointing > 1°:** **not directly measurable.** The KPI accumulator only
  counts samples with `point_angle ≤ point_cone_deg = 15°`
  (`sad_single_run.cpp:2288-2295,2573-2582`). A run that points worse than 15°
  everywhere returns `point_ang_rms = NaN`, and `reduce_costs` treats NaN as
  zero cost (`objective.py:195-196,320-321`). Thus the 1° requirement is inside
  the censoring gate, and `P(>1°)` cannot be estimated from the stored metrics.
  For the study, `point_cone_deg` must be widened to 180° (it is already a
  `BatchParams` field, no code change) and/or raw per-step pointing must be
  recorded.
- **Failure:** 0/1000 in the reference QRAUKF artifact, 0/500 here. Treat as
  a rare event not measurable at N=500.
- **Tracker dropout:** 5 % per frame; `st_max_outage_s`, `st_failed`,
  `st_unacquired` are exported. `settle_blind_frac` ~0.51.

---

## 5. Optimizer

- Algorithm: **CMA-ES** via `cma.CMAEvolutionStrategy` (`optimization/optimizer.py:38,113-122`),
  cma 4.5.0. Log-space parameterisation, bounds from `params.py:34-46`.
- **Three conflicting campaign definitions exist:**

| source | generations | P | σ0 | N per candidate | workers | seed/CRN |
|---|---:|---:|---:|---:|---:|---|
| CLI defaults (`optimizer.py:450-455`) | 8 | 12 | 0.6 | 5 | 1 | 42 |
| documented P3 (`params.py:70-72`, `REQ-001.md:179`) | **250** | **15** | 0.2 | **20** | n/s | 42 / CRN |
| retained `results_opt/opt_result.json` | **80** | **16** | 0.6 | **8** | 4 | 42 / 42 |

  The documented 250-gen P3 artifact is **not present**; `opt_result.json` is
  80 gens, P=16, N=8, 51.7 s wall.
- Objective: **arithmetic mean of per-run costs** (`objective.py:371-372`).
  Per-run `c = final_rate + cone_cost + smooth_cost`, or flat 50 on
  failure/non-finite/box/cone/track-not-reached. `threshold_cost` is quadratic
  inside the limit, exponential outside, capped at 50 (`objective.py:187-203`).
  Box is reported but **not charged** when inside the limit
  (`tests/test_cost_shaping.py:41-46`); fuel is not a cost term; estimator
  RMS/NIS/NEES are not cost terms.
- Smoothness terms (`objective.py:206-265`, `config.py:276-285`): settle jerk
  ／100 deg/s³ (w 0.30), track jerk /8 deg/s³ (w 0.20), settle time /6 s
  (w 0.25), blind fraction /0.55 (w 0.15), thruster switching /1 s⁻¹ (w 0.10).
- Common random numbers: yes by default (`crn = seed`, `optimizer.py:221`).
  Because the C++ dispersion is deterministic in `(seed, run)`, candidates are
  paired. `sigma_e=0` by default, so the objective is deterministic.
- Tuning evaluation **forces `estimator=False`** (`optimizer.py:79-88`); the
  estimator is a telemetry observer and costs ~2.5× the plant runtime.
- Parallelism: `ThreadPoolExecutor(workers)` around whole candidate evaluations
  (`optimizer.py:231`). A candidate's N runs are **not** split across workers;
  the pybind call is one serial batch. This contradicts the `ceil(N/W)*T`
  wave model in the brief: to get a wave, N must be sharded across processes,
  which the optimizer does not do today.

---

## 6. Pybind interface and additive changes

### 6.1 Current surface

`run_mission_batch(N: int, seed: int, bp: BatchParams, hook=None, env=None) -> dict`
(`pybind_module.cpp:976-1246`; C++ overloads `sad_mission_batch.h:552-571`).

- `hook` is the QRAUKF-002 online tuning callback (requires `online_tune`);
  `env` is a live environment provider and serialises the batch (GIL kept,
  `pybind_module.cpp:1050-1057`). Without `env`, the GIL is released.
- `BatchParams` has 185 `def_readwrite` fields. `BatchResult` is converted to a
  137-key dict; per-run arrays are length N; `history` is flat and only for
  `history_run`.
- `record_history` gives `t, r, v, q, w, omega_imu, thr, qhat, tau_cmd,
  bias_hat, st_bias_hat, est_valid, est_err, st_* , point_* , kpi_q, cons_t,
  nis, nees` at **control cadence** (`sad_single_run.cpp:2311-2368`). It does
  **not** give `q_ref`, `omega_ref`, feedforward torque, the applied (allocated)
  torque, or any RK4 stage state.

### 6.2 Can it do what Phase 1 needs?

| requirement | today | verdict |
|---|---|---|
| explicit per-run dispersion / initial state | no; only `(seed, run)` and four scalar knobs | **blocked** |
| explicit/shared noise tables | only star-tracker model 3; IMU/thruster/dropout are internal RNG | **blocked** |
| per-run reference tables at integrator stages | no; only one run, control cadence | **blocked** (but reconstructible, §1.3) |
| per-run command history | yes for one run (`hist_thr`, `hist_tau_cmd`) | partial |
| widen pointing gate to 180° | `point_cone_deg` is a field | **yes, config only** |
| disable internal noise | no (only `thruster_truth.enabled`, model 3 scales) | **blocked** |

### 6.3 Minimal additive changes (to approve at this checkpoint)

1. **`BatchParams::dispersion_fixed`** — per-run arrays of
   `[mass, inertia(3), tip(3), att(3), r0(3), v0(3), tmax(12), st_sigma]`
   (or the 13+32 uniform draws), used verbatim when non-empty. Mirrors what
   `sad_py.dispersion_draw` already returns. *Needed for paired inputs.*
2. **Noise replay.** Preferred: a **counter-based normal** keyed by
   `(noise_seed, run, step, stream, component)` plus `noise_seed_override`,
   implemented once and used by both the fp64 reference and the MLX kernel.
   Fallback: per-run tables for tracker (4/frame), IMU (6/call), thruster
   (12/control step). Counter-based is smaller and avoids 0.5 GB of tables.
   *Needed for paired fp32/fp64.*
3. **`record_history_all_runs`** (or run each sample as `N=1` with
   `record_history=True`, 200 calls ≈ 5.4 s — no code change). Keep the per-run
   binary at control cadence. *Needed for the 200-sample pilot.*
4. **`hist_tau_applied` / `hist_force_applied`** — optional; the applied wrench
   is derivable from `hist_thr` + thruster geometry. Add only if the derivation
   fails validation. *Likely unnecessary.*
5. **MLX C++ entry point** — a new `run_hybrid_mlx(...)` that takes the
   reference table, dispersion, noise key, and N, builds the MLX graph in C++,
   and returns deviations/metrics. No Python in the hot loop. *This is the
   agreed implementation vehicle.*
6. **Stage tables** — **not needed** if change 3 is accepted: RK4 stages are
   reconstructible in fp64 from (control state, held wrench) because the RHS is
   autonomous and the wrench is ZOH. Validate this reconstruction against
   `record_history` before Phase 2.

No other existing-code changes are proposed. All are behind flags or new
fields; the production path is bit-identical when they are unset.

---

## 7. Wave scaling (measured, real pybind path)

`phase0_wave.py`: each of W worker processes runs K=20 missions in one
`run_mission_batch` call; best of 3; production config (estimator on).

| W | runs | wall | aggregate ms/run | runs/s | per-worker ms/run | speedup |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 20 | 0.649 s | 32.5 | 30.8 | 27.0 | 1.00× |
| 2 | 40 | 0.673 s | 16.8 | 59.4 | 27.8 | 1.93× |
| 4 | 80 | 0.709 s | 8.86 | 112.8 | 29.0 | 3.66× |
| 8 | 160 | 1.097 s | 6.86 | 145.8 | 43.3 | 4.73× |
| 16 | 320 | 2.126 s | 6.65 | 150.5 | 84.3 | 4.88× |
| 32 | 640 | 4.226 s | 6.60 | 151.5 | 168.2 | 4.92× |

- **Knee W = 8** (all logical cores). Beyond 8 there is no throughput gain:
  16 and 32 only increase latency (per-worker 84/168 ms).
- Ideal scaling would be 8×; measured 4.7× at W=8 (59 % efficiency), 3.7× at
  W=4 (92 %). The loss is E-core stragglers plus shared memory bandwidth; the
  M2 has no SMT. The limit is **not** latency-bound (a single call is 27 ms)
  and not memory-capacity-bound; it is heterogeneous-core + bandwidth.
- Cold process (interpreter + import + one mission): **0.116–0.122 s**;
  mission call 27.7 ms. Python startup is 4× the mission; irrelevant for
  batches, relevant for one-reference-per-candidate if launched per process.
- Estimator-off wave throughput is ~2× higher (2.6 ms/run aggregate at W=8
  from the 1000-run bench); the optimizer uses that path.

**Wave cost model:** the brief's `ceil(N/W)·T` is an idealisation. The real
single call is `N·T` (serial loop); a wave requires external sharding. The
measured aggregate at W=8 is 5.6 ms/run (est on) / 2.6 ms/run (est off), which
is the correct break-even number. A wave of W=8 costs ~1.6·T in latency, not T,
and 8 sims take ~43 ms, not 27 ms.

---

## 8. Break-even and speed pre-check

### 8.1 Model

- C++ validation: `N · c_cpp`, with `c_cpp = 5.6 ms` (est on, W=8 aggregate)
  or `2.6 ms` (est off).
- Hybrid: `T_ref + t_gpu(N) + transfer`, `T_ref = 27 ms` (est on) or `12.5 ms`
  (est off) for K=1 validation. For P references in tuning:
  `ceil(P/W)·T_ref` (2 waves at P=15, W=8).
- For `N ≤ W`, C++ wins (one wave).
- At large N the reference is amortised; the break-even is essentially
  **`t_gpu,run < c_cpp`**.

### 8.2 Numbers

| case | C++ baseline | break-even `t_gpu`/run | 3× gate needs |
|---|---:|---:|---:|
| validation, N=10 000, est on | 56 s | 5.6 ms | ≤1.9 ms |
| validation, N=10 000, est off | 26 s | 2.6 ms | ≤0.87 ms |
| tuning, P·M=300, est off | 0.78 s (measured 0.75–0.86 s) | 2.6 ms | ≤0.87 ms |
| tuning, P·M=3 000, est off | 7.8 s | 2.6 ms | ≤0.87 ms |

### 8.3 What the existing GPU prototype achieves

The only measured SAD MLX path is `Python/SAD_Project/mlx/` (Python, not the
intended C++-hosted kernel):

- N=1000 / 1000 s: **91.8 s GPU / 83.9 s CPU** with per-step `mx.eval` +
  `gc.collect`; **63.6 s / 52.8 s** with the per-step sync removed.
- N=12 000: **82.3 s** for 20 000 steps = **6.86 ms/run**; scaled to the
  production 12 177 RK4 steps ≈ **4.18 ms/run** (extrapolation).
- That prototype **never leaves detumble** (final rate 0.15 rad/s vs 0.05
  tolerance; `reached_track=0`), so the 4.18 ms/run is an optimistic lower bound
  on a kernel that also has to get the GNC right.
- Per-lane-step cost: 82.3 s / (12 000 × 20 000) ≈ **0.34 µs**. C++ per-lane-step
  at W=8: 5.6 ms / 12 177 ≈ **0.46 µs** (est on), 2.6 ms → **0.21 µs** (est off).
  The GPU is ~1.4× faster than 8 CPU cores with the estimator, and ~1.5×
  *slower* without it.

**Speed pre-check verdict: the 3× gate is not supported by the measured data.**
Validation mode is 1.4× at best; tuning mode is negative. A C++-hosted MLX
kernel removes the Python per-step overhead, but the measured per-step compute
(0.34 µs/lane-step) is already near the model's arithmetic limit; removing
Python sync cannot buy the 2–4.5× still needed. The only credible levers are
(a) a cheaper per-step model (no estimator in tuning, no L1 allocator, fewer
terms), (b) a much larger batch with a single fused graph, or (c) relaxing the
3× gate. This is the **top risk** and should be resolved before Phase 6.

---

## 9. Proposed thresholds (to confirm)

### 9.1 Precision

- Figure of merit `r_m = σ_d,m/σ_m` per metric, per time block (settle/track)
  and per decile of the metric; bootstrap 95 % CI.
- Validation bias gate: paired `bias(fp32−fp64)` within
  `±0.25·σ_m/√N_use`, TOST at 90 % confidence, power ≥80 %.
- `N_cert = n/(100 r²)`, `N_useful = n/r²`, per metric.
- Stratified difference estimator with known `π_i`; bootstrap within strata;
  report correction vs `SE_MC(N)=σ/√N`.
- Estimator sweep: subsample n downward until the CI stops shrinking; coverage
  by repeated subsampling (≥200 replicates).

### 9.2 Tuning

- Kendall τ ≥ **0.90** over all candidates, ≥ **0.80** over the top quartile.
- Pairwise-difference RMS ≤ `0.25·σ/√M`.
- Discrete-event mismatch rate ≤ **1 %** of candidate pairs.
- Audit every generation (or every k): `n_audit = max(10, 100 r² M)` paired
  fp64 samples of the elites; fallback if the gap exceeds
  `0.25·σ/√M·c`.

### 9.3 Speed

- End-to-end hybrid ≤ **1/3** of the C++ baseline at production P, M, N.
- Report W=4 (P-cores) and W=8 (all cores) separately; the 8-core baseline is
  the one measured in §7.
- Baseline configurations: validation = estimator on; tuning = estimator off.

### 9.4 Port / precision gates

- fp64 MLX/NumPy port error ≤ **fp64 floor** on every core metric. Floor =
  max |Δ| between two fp64 runs with settle substeps 20 and `track_dt=0.5`,
  same seed/inputs, per metric.
- fp32 hybrid: `r < 1` for a metric to be usable; `r ≤ 0.1` for large
  `N_cert`. For near-deterministic metrics (`final_rate`, `point_ang_rms`),
  expect `r ≫ 1` and zero certifiable N; report them, do not force a gate.
- Event discordance: report absolute counts and rates; gate at ≤1 % only for
  events with `p > 0.01`. For `p ~ 1e-4`, report the audit-stratum counts, no
  pass/fail.

---

## 10. Questions that cannot be derived from the code (batched)

Please answer these at the checkpoint. Recommended defaults are first.

1. **Target configuration.** The batch default is AttUkf observer
   (`att_ukf=true`, `ctrl_use_est=false`), Earth point mode 1, GG-only
   disturbance. The README's "validated production" is QRAUKF estimator-driven
   (`est_qraukf=true`, `ctrl_use_est=true`, `ctrl_predict=true`). The 30 k
   box evidence was produced by a different config. Which is the study target?
   *Recommend: batch default, with the README config as a second strata if time
   permits.*
2. **Metrics that gate the study.** All 137 keys, or the subset
   `{final_rate, fuel_used, orbit_err, box_max, point_ang_rms, point_ang_max,
   est_att_rms_track, est_att_max, reached_track, failed}` plus the event
   probabilities `P(box>5 km)`, `P(point>1°)`?
   *Recommend: the subset above.*
3. **Planned `N_use` (validation).** 1 000 / 10 000 / 30 000?
   *Recommend: 10 000, with 30 000 only if `r ≤ 0.008`.*
4. **Planned tuning `P`, `M`, generations.** The P3 doc says P=15, N=20,
   250 gen; the retained artifact says P=16, N=8, 80 gen; the CLI default is
   P=12, N=5. Which should the tuning gate use?
   *Recommend: P=15, M=20, 250 gen (documented P3).*
5. **Speed baseline `W`.** The machine has 8 logical cores (4P+4E), not 4.
   Should the 3× gate be measured against W=4 or W=8?
   *Recommend: W=8, and report W=4 as a secondary.*
6. **Bias gate / TOST.** Confirm `0.25·σ/√N_use`, 90 % confidence, power ≥80 %,
   and `N_cert=n/(100 r²)`, `N_useful=n/r²`.
   *Recommend: yes.*
7. **Tuning acceptance.** Kendall τ ≥0.90 all / ≥0.80 top quartile, pairwise
   RMS ≤0.25σ/√M, event mismatch ≤1 %.
   *Recommend: yes.*
8. **Additive changes.** Approve §6.3 items 1–3 (explicit dispersion,
   counter-based noise + seed override, per-run history). Item 4 (applied
   wrench) and item 6 (stage tables) are not needed if reconstruction is
   accepted.
   *Recommend: approve 1–3; skip 4 and 6.*
9. **Pointing censoring.** Approve setting `point_cone_deg=180°` for the study
   and recording raw per-step pointing for the pilot. Without it, `P(>1°)` is
   unmeasurable.
   *Recommend: yes.*
10. **fp64 floor.** Define it as the max |Δ| between two fp64 runs with
    `settle_substeps=20`, `track_dt=0.5`, same seed/inputs, per metric.
    *Recommend: yes.*
11. **Storage / pilot size.** 200 samples × 11 493 control steps × ~28 doubles
    ≈ 0.5 GB. Acceptable? Alternatively record a decimated history (every 10th
    control step) and full metrics.
    *Recommend: full control-cadence history for 200 runs, stored outside git.*
12. **Speed fallback.** If Phase 1/2 shows `t_gpu > c_cpp` (likely per §8),
    do you want (a) stop and report NO-GO on speed, (b) continue the precision
    study with the speed gate marked failed, or (c) relax the gate to ≥1.5×?
    *Recommend: (b) for the precision result, with a hard NO-GO on production
    speed unless Phase 6 finds a cheaper kernel.*

**STOP — end of Phase 0.** No Phase 1 work has started.