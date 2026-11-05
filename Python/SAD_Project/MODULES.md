# SAD_Project module registry

Status legend: **FULL** = typed, functional, parity-tested. **SKEL** = skeleton (init/step/reset, passthrough), refine physics. **INFRA** = typed contract wired into the plant, physics intentionally partial.

## core
- sad_core (FULL) - math, quaternions, DCM, integrator

## dynamics (cpp/dynamics)
- sad_dynamics (FULL) - 6U rigid body, quaternion EOM, orbital gravity, GG torque
- sad_disturbance (FULL, first-order models) - the five-source attitude disturbance budget: gravity gradient, aerodynamic drag (exponential-atmosphere fallback), magnetic dipole (tilted-dipole fallback), third body (tidal force; zero torque by definition), solar radiation (cannonball, conical Earth/Moon shadow). One `init/step/reset` contract, per-source force/torque breakdown, wired into `SingleRun` after the actuators and before the plant. GG enters through this module (`DynamicsParams::gravity_gradient` stays for standalone plant use); `ScenarioSpec::disturbance` and `BatchParams::disturbance` are the configuration point. All PREFIRE-like reference numbers live in `cpp/dynamics/sad_disturbance_config.h`.
- sad_dynamics_heyoka (FULL, optional) - same 13-state plant as an adaptive Heyoka Taylor integrator; build with `SAD_WITH_HEYOKA`
- nbody_gravity, spherical_harmonics, polyhedral_gravity, drag, srp, facet_drag, facet_srp, fuel_slosh, hinged_rigid_body, spinning_body, linear_translation, constraint_effector, ext_force, orbital_elements (SKEL)

## actuators (cpp/actuators)
- sad_thruster (FULL) - 12-jet variable thrust, fuel; allocators: L1 block (production: exact, propellant-optimal), pseudo-inverse + clamp (legacy: delivers half the wrench), direct torque
- sad_rw (FULL) - 3 RWs, saturation, first-order
- mtq, vscmg, stepper, ext_forcetorque, constraint, prescribed_motion, fuel_tank, saturation, array_motor, scalar_joint, motor_thermal, motor_voltage (SKEL)

## sensors (cpp/sensors)
- sad_startracker (FULL) - noisy quat + dropout (Basilisk reference model)
- sad_safran_imu (FULL) - Safran STIM277H: 0.3 deg/h bias instability, 0.15 deg/sqrt(hr) ARW
- sad_terma_startracker (FULL) - Terma T1 model: sun-exclusion cone, slew-rate bands (docs/star_tracker_datasheet.pdf)
- sad_imu (FULL) - 9-axis gyro
- magnetometer, css, camera, temp, thermal, encoder, simple_nav, planet_nav (SKEL)

## environment (cpp/environment)
- sad_sun (FULL) - sun ephemeris + sun-pointing quat
- mag_field, atmosphere, eclipse, albedo, planet_ephem, sc_location, ground, space_weather, solar_flux (SKEL)

## estimation (cpp/estimation)
- sad_att_ukf (FULL) - star-tracker + IMU attitude estimator: a scaled unscented Kalman filter in Basilisk's sunlineUKF parameterisation (alpha/beta/kappa/gamma/q_obs), 6 states (attitude in modified-Rodrigues parameters + gyro bias), 13 sigma points.  See docs/EST-001_ATTITUDE_ESTIMATOR.md
- sad_qraukf (FULL) - opt-in quaternion robust adaptive UKF: 6 states in tangent space (unit quaternion + gyro bias / rate error), Huber innovation weighting, NIS gates, on-line R and process-noise adaptation, dropout coast.  Same alpha/beta/kappa/gamma parameterisation; three rate sources (IMU, actuator, hybrid).  See docs/QRAUKF_PROPOSAL.tex and docs/QRAUKF_RESULTS.md
- nav_aggregate, sensor_comm, sunline_est, inertial_est, heading_est, opnav, fdir, ephem_nav, small_body_nav (SKEL)

## control (cpp/control)
- sad_quat_pd (FULL) - quaternion PD detumble/slew/track
- mrp_pd, mrp_feedback, mrp_steering, rate_servo, sun_safe, inertial_3d, pointing, solar_array_point, constrained_maneuver, waypoint, celestial_point (SKEL)

## guidance (cpp/guidance)
- sad_orbit_hold (FULL) - in-flight orbit radius hold (REQ-001 option b): turns the radius error into a commanded inertial acceleration
- lambert, dv_guidance, orb_elem, hill, thr_force_mapping, thr_firing, thr_momentum, mtb_momentum, torque2dipole, dipole_mapping, rw_allocation, joint_thr_alloc, vscmg_steering, thrust_cm, torque_filter, formation, hinged_motor, att_ref, deadband (SKEL)

## mission (cpp/mission)
- sad_mission_sequencer (FULL) - detumble->slew->track state machine

## simulink (cpp/simulink)
- sad_dynamics_sfun.c (example Level-2 MEX S-function)
