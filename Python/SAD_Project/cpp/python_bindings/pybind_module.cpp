#include <pybind11/pybind11.h>
#include <pybind11/eigen.h>
#include <pybind11/stl.h>
#include <cstring>
#include <cmath>
#include <limits>
#include <chrono>
#include "sad_dynamics.h"
#include "sad_disturbance.h"
#include "sad_disturbance_config.h"
#include "sad_actuator_thruster.h"
#include "sad_actuator_rw.h"
#include "sad_sensor_startracker.h"
#include "sad_sensor_terma_startracker.h"
#include "sad_sensor_imu.h"
#include "sad_sensor_safran_imu.h"
#include "sad_sensor_catalogue_startracker.h"
#include "sad_streak_model.h"
#include "sad_streak_render.h"
#include "sad_env_sun.h"
#include "igrf14.h"
#include "sad_controller_quat_pd.h"
#include "sad_mission_sequencer.h"
#include "sad_mission_batch.h"
#include "sad_att_ukf.h"
#include "sad_qraukf.h"
#include "sad_dispersion.h"
#include "sad_single_run.h"
#include "sad_est_kernel.h"
#include "external_environment/sad_external_environment.h"

namespace py = pybind11;
using namespace sad;

PYBIND11_MODULE(sad_py, m) {
    m.doc() = "SAD_Project C++ modules";

    // Dynamics
    py::class_<DynamicsParams>(m, "DynamicsParams")
        .def(py::init<>())
        .def_readwrite("mass", &DynamicsParams::mass)
        .def_readwrite("mu", &DynamicsParams::mu)
        .def_readwrite("gravity_gradient", &DynamicsParams::gravity_gradient)
        .def_readwrite("r0", &DynamicsParams::r0)
        .def_readwrite("v0", &DynamicsParams::v0)
        .def_readwrite("q0", &DynamicsParams::q0)
        .def_readwrite("w0", &DynamicsParams::w0)
        .def_readwrite("inertia", &DynamicsParams::inertia)
        .def_readwrite("inv_inertia", &DynamicsParams::inv_inertia);

    py::class_<DynamicsState>(m, "DynamicsState")
        .def(py::init<>())
        .def_readwrite("params", &DynamicsState::params)
        .def_readwrite("r", &DynamicsState::r)
        .def_readwrite("v", &DynamicsState::v)
        .def_readwrite("q", &DynamicsState::q)
        .def_readwrite("w", &DynamicsState::w)
        .def_readwrite("t", &DynamicsState::t);

    py::class_<DynamicsInput>(m, "DynamicsInput")
        .def(py::init<>())
        .def_readwrite("force_b", &DynamicsInput::force_b)
        .def_readwrite("torque_b", &DynamicsInput::torque_b);

    py::class_<DynamicsOutput>(m, "DynamicsOutput")
        .def(py::init<>())
        .def_readwrite("r", &DynamicsOutput::r)
        .def_readwrite("v", &DynamicsOutput::v)
        .def_readwrite("q", &DynamicsOutput::q)
        .def_readwrite("w", &DynamicsOutput::w);

    m.def("dynamics_init", &dynamics_init);
    m.def("dynamics_step", &dynamics_step);
    m.def("dynamics_reset", &dynamics_reset);

    m.def("ground_pointing_eci",
          [](double t, py::array_t<double, py::array::c_style |
                                            py::array::forcecast> r,
             py::array_t<double, py::array::c_style |
                                 py::array::forcecast> d,
             double lon_deg, double lat_deg, double floor_deg) {
              auto rb = r.unchecked<1>();
              auto db = d.unchecked<1>();
              const sad::GroundPointing gp = sad::ground_pointing_eci(
                  t, sad::Vec3(rb(0), rb(1), rb(2)),
                  sad::Vec3(db(0), db(1), db(2)), lon_deg, lat_deg,
                  floor_deg);
              py::dict out;
              out["valid"] = gp.valid;
              out["hit_ecef"] = py::make_tuple(gp.hit_ecef[0],
                                               gp.hit_ecef[1],
                                               gp.hit_ecef[2]);
              out["cross_axis_eci"] = py::make_tuple(gp.cross_axis_eci[0],
                                                     gp.cross_axis_eci[1],
                                                     gp.cross_axis_eci[2]);
              out["inplane_axis_eci"] = py::make_tuple(
                  gp.inplane_axis_eci[0], gp.inplane_axis_eci[1],
                  gp.inplane_axis_eci[2]);
              out["range_m"] = gp.range_m;
              out["angle_rad"] = gp.angle_rad;
              out["ground_cross_m"] = gp.ground_cross_m;
              out["ground_inplane_m"] = gp.ground_inplane_m;
              out["ground_distance_m"] = gp.ground_distance_m;
              out["J"] = py::make_tuple(
                  py::make_tuple(gp.J[0][0], gp.J[0][1], gp.J[0][2]),
                  py::make_tuple(gp.J[1][0], gp.J[1][1], gp.J[1][2]));
              return out;
          },
          py::arg("t"), py::arg("r_eci"), py::arg("dir_eci"),
          py::arg("lon_deg"), py::arg("lat_deg"),
          py::arg("floor_deg") = 1.0);

    m.def("task_ground_rotation",
          [](py::array_t<double, py::array::c_style |
                                            py::array::forcecast> J,
             double e_cross_m, double e_inplane_m, double lambda_rel,
             double k_cross, double k_inplane) {
              auto jb = J.unchecked<2>();
              double jm[2][3];
              for (int r = 0; r < 2; ++r)
                  for (int c = 0; c < 3; ++c) jm[r][c] = jb(r, c);
              const sad::Vec3 v = sad::task_ground_rotation(
                  jm, e_cross_m, e_inplane_m, lambda_rel, k_cross, k_inplane);
              return py::make_tuple(v[0], v[1], v[2]);
          },
          py::arg("J"), py::arg("e_cross_m"), py::arg("e_inplane_m"),
          py::arg("lambda_rel"), py::arg("k_cross"), py::arg("k_inplane"));

    // Thruster
    py::class_<ThrusterTruthParams>(m, "ThrusterTruthParams")
        .def(py::init<>())
        .def_readwrite("enabled", &ThrusterTruthParams::enabled)
        .def_readwrite("sigma_thrust", &ThrusterTruthParams::sigma_thrust)
        .def_readwrite("sigma_thrust_bias", &ThrusterTruthParams::sigma_thrust_bias)
        .def_readwrite("sigma_misalign_deg", &ThrusterTruthParams::sigma_misalign_deg)
        .def_readwrite("seed", &ThrusterTruthParams::seed);
    py::class_<ThrusterParams>(m, "ThrusterParams").def(py::init<>())
        .def_readwrite("n", &ThrusterParams::n)
        .def_readwrite("pos", &ThrusterParams::pos)
        .def_readwrite("dir", &ThrusterParams::dir)
        .def_readwrite("tmax", &ThrusterParams::tmax)
        .def_readwrite("isp", &ThrusterParams::isp)
        .def_readwrite("g0", &ThrusterParams::g0)
        .def_readwrite("truth", &ThrusterParams::truth);
    py::class_<ThrusterState>(m, "ThrusterState").def(py::init<>())
        .def_readwrite("params", &ThrusterState::params)
        .def_readwrite("on_time_accum", &ThrusterState::on_time_accum)
        .def_readwrite("fuel_used", &ThrusterState::fuel_used);
    py::class_<ThrusterInput>(m, "ThrusterInput").def(py::init<>())
        .def_readwrite("u", &ThrusterInput::u)
        .def_readwrite("is_on_time", &ThrusterInput::is_on_time)
        .def_readwrite("dt", &ThrusterInput::dt);
    py::class_<ThrusterOutput>(m, "ThrusterOutput").def(py::init<>())
        .def_readwrite("force_b", &ThrusterOutput::force_b)
        .def_readwrite("torque_b", &ThrusterOutput::torque_b)
        .def_readwrite("fuel_rate", &ThrusterOutput::fuel_rate);
    m.def("thruster_init", &thruster_init);
    m.def("thruster_step", &thruster_step);
    m.def("thruster_reset", &thruster_reset);
    m.def("thruster_allocate", &thruster_allocate);
    py::class_<ThrusterAllocator>(m, "ThrusterAllocator")
        .def(py::init<>())
        .def_readonly("n", &ThrusterAllocator::n)
        .def_readonly("pinv", &ThrusterAllocator::pinv);
    m.def("thruster_allocator_init", &thruster_allocator_init);
    m.def("thruster_allocate_cached", &thruster_allocate_cached);
    m.def("thruster_allocate_l1", &thruster_allocate_l1);

    // RW
    py::class_<RWParams>(m, "RWParams").def(py::init<>())
        .def_readwrite("n", &RWParams::n)
        .def_readwrite("axes", &RWParams::axes)
        .def_readwrite("max_torque", &RWParams::max_torque)
        .def_readwrite("max_momentum", &RWParams::max_momentum)
        .def_readwrite("tau", &RWParams::tau);
    py::class_<RWState>(m, "RWState").def(py::init<>())
        .def_readwrite("params", &RWState::params)
        .def_readwrite("h", &RWState::h)
        .def_readwrite("omega", &RWState::omega);
    py::class_<RWInput>(m, "RWInput").def(py::init<>())
        .def_readwrite("torque_cmd_b", &RWInput::torque_cmd_b);
    py::class_<RWOutput>(m, "RWOutput").def(py::init<>())
        .def_readwrite("torque_b", &RWOutput::torque_b);
    m.def("rw_init", &rw_init);
    m.def("rw_step", &rw_step);
    m.def("rw_reset", &rw_reset);

    // Star tracker
    py::class_<StarTrackerParams>(m, "StarTrackerParams").def(py::init<>())
        .def_readwrite("sigma", &StarTrackerParams::sigma)
        .def_readwrite("rate_cap", &StarTrackerParams::rate_cap)
        .def_readwrite("dropout_prob", &StarTrackerParams::dropout_prob)
        .def_readwrite("seed", &StarTrackerParams::seed);
    py::class_<StarTrackerState>(m, "StarTrackerState").def(py::init<>())
        .def_readwrite("params", &StarTrackerState::params)
        .def_readwrite("valid", &StarTrackerState::valid);
    py::class_<StarTrackerInput>(m, "StarTrackerInput").def(py::init<>())
        .def_readwrite("q_true", &StarTrackerInput::q_true)
        .def_readwrite("omega_body", &StarTrackerInput::omega_body)
        .def_readwrite("sun_dir_b", &StarTrackerInput::sun_dir_b);
    py::class_<StarTrackerOutput>(m, "StarTrackerOutput").def(py::init<>())
        .def_readwrite("valid", &StarTrackerOutput::valid)
        .def_readwrite("q_meas", &StarTrackerOutput::q_meas)
        .def_readwrite("sigma", &StarTrackerOutput::sigma);
    m.def("startracker_init", &startracker_init);
    m.def("startracker_step", &startracker_step);
    m.def("startracker_reset", &startracker_reset);

    // Terma T1 star tracker
    py::class_<TermaStarTrackerParams>(m, "TermaStarTrackerParams").def(py::init<>())
        .def_readwrite("sigma_static", &TermaStarTrackerParams::sigma_static)
        .def_readwrite("sigma_low", &TermaStarTrackerParams::sigma_low)
        .def_readwrite("sigma_mid", &TermaStarTrackerParams::sigma_mid)
        .def_readwrite("sigma_high", &TermaStarTrackerParams::sigma_high)
        .def_readwrite("rate_full", &TermaStarTrackerParams::rate_full)
        .def_readwrite("rate_mid", &TermaStarTrackerParams::rate_mid)
        .def_readwrite("rate_reduced", &TermaStarTrackerParams::rate_reduced)
        .def_readwrite("sun_exclusion_deg", &TermaStarTrackerParams::sun_exclusion_deg)
        .def_readwrite("dropout_prob", &TermaStarTrackerParams::dropout_prob)
        .def_readwrite("acquisition_time", &TermaStarTrackerParams::acquisition_time)
        .def_readwrite("acquisition_rate", &TermaStarTrackerParams::acquisition_rate)
        .def_readwrite("acquisition_rate_sigma", &TermaStarTrackerParams::acquisition_rate_sigma)
        .def_readwrite("failure_rate", &TermaStarTrackerParams::failure_rate)
        .def_readwrite("reacquisition_time", &TermaStarTrackerParams::reacquisition_time)
        .def_readwrite("reacquisition_time_sigma", &TermaStarTrackerParams::reacquisition_time_sigma)
        .def_readwrite("seed", &TermaStarTrackerParams::seed);
    py::class_<TermaStarTrackerState>(m, "TermaStarTrackerState").def(py::init<>())
        .def_readwrite("params", &TermaStarTrackerState::params)
        .def_readwrite("valid", &TermaStarTrackerState::valid)
        .def_readwrite("t_since_init", &TermaStarTrackerState::t_since_init)
        .def_readwrite("t_next_acq", &TermaStarTrackerState::t_next_acq)
        .def_readwrite("failed", &TermaStarTrackerState::failed)
        .def_readwrite("t_recover", &TermaStarTrackerState::t_recover);
    py::class_<TermaStarTrackerInput>(m, "TermaStarTrackerInput").def(py::init<>())
        .def_readwrite("q_true", &TermaStarTrackerInput::q_true)
        .def_readwrite("omega_body", &TermaStarTrackerInput::omega_body)
        .def_readwrite("sun_dir_b", &TermaStarTrackerInput::sun_dir_b);
    py::class_<TermaStarTrackerOutput>(m, "TermaStarTrackerOutput").def(py::init<>())
        .def_readwrite("valid", &TermaStarTrackerOutput::valid)
        .def_readwrite("q_meas", &TermaStarTrackerOutput::q_meas)
        .def_readwrite("sigma", &TermaStarTrackerOutput::sigma);
    m.def("terma_startracker_init", &terma_startracker_init);
    m.def("terma_startracker_step", &terma_startracker_step);
    m.def("terma_startracker_reset", &terma_startracker_reset);

    // IMU
    py::class_<IMUParams>(m, "IMUParams").def(py::init<>())
        .def_readwrite("bias_tau", &IMUParams::bias_tau)
        .def_readwrite("seed", &IMUParams::seed);
    py::class_<IMUState>(m, "IMUState").def(py::init<>())
        .def_readwrite("params", &IMUState::params)
        .def_readwrite("bias", &IMUState::bias);
    py::class_<IMUInput>(m, "IMUInput").def(py::init<>())
        .def_readwrite("omega_true", &IMUInput::omega_true);
    py::class_<IMUOutput>(m, "IMUOutput").def(py::init<>())
        .def_readwrite("omega_meas", &IMUOutput::omega_meas);
    m.def("imu_init", &imu_init);
    m.def("imu_step", &imu_step);
    m.def("imu_reset", &imu_reset);

    // Safran STIM277H IMU
    py::class_<SafranIMUParams>(m, "SafranIMUParams").def(py::init<>())
        .def_readwrite("arw", &SafranIMUParams::arw)
        .def_readwrite("rrw", &SafranIMUParams::rrw)
        .def_readwrite("bias0_max", &SafranIMUParams::bias0_max)
        .def_readwrite("misalign_max", &SafranIMUParams::misalign_max)
        .def_readwrite("scale_max", &SafranIMUParams::scale_max)
        .def_readwrite("full_scale", &SafranIMUParams::full_scale)
        .def_readwrite("lsb", &SafranIMUParams::lsb)
        .def_readwrite("seed", &SafranIMUParams::seed);
    py::class_<SafranIMUState>(m, "SafranIMUState").def(py::init<>())
        .def_readwrite("params", &SafranIMUState::params)
        .def_readwrite("bias", &SafranIMUState::bias)
        .def_readwrite("b0", &SafranIMUState::b0)
        .def_readwrite("GA", &SafranIMUState::GA);
    py::class_<SafranIMUInput>(m, "SafranIMUInput").def(py::init<>())
        .def_readwrite("omega_true", &SafranIMUInput::omega_true);
    py::class_<SafranIMUOutput>(m, "SafranIMUOutput").def(py::init<>())
        .def_readwrite("omega_meas", &SafranIMUOutput::omega_meas);
    m.def("safran_imu_init", &safran_imu_init);
    m.def("safran_imu_step", &safran_imu_step);
    m.def("safran_imu_reset", &safran_imu_reset);
    m.def("safran_imu_true_bias", &safran_imu_true_bias);

    // Star tracker, pseudo-realistic catalogue model (star_tracker_model = 2)
    py::class_<CatalogueStarTrackerParams>(m, "CatalogueStarTrackerParams").def(py::init<>())
        .def_readwrite("n_cat", &CatalogueStarTrackerParams::n_cat)
        .def_readwrite("n_max", &CatalogueStarTrackerParams::n_max)
        .def_readwrite("n_min", &CatalogueStarTrackerParams::n_min)
        .def_readwrite("fov_half", &CatalogueStarTrackerParams::fov_half)
        .def_readwrite("r_earth", &CatalogueStarTrackerParams::r_earth)
        .def_readwrite("cat_seed", &CatalogueStarTrackerParams::cat_seed)
        .def_readwrite("mount_cant_deg", &CatalogueStarTrackerParams::mount_cant_deg)
        .def_readwrite("mount_azim_deg", &CatalogueStarTrackerParams::mount_azim_deg)
        .def_readwrite("rate_lo", &CatalogueStarTrackerParams::rate_lo)
        .def_readwrite("rate_mid", &CatalogueStarTrackerParams::rate_mid)
        .def_readwrite("sig3_low", &CatalogueStarTrackerParams::sig3_low)
        .def_readwrite("sig3_mid", &CatalogueStarTrackerParams::sig3_mid)
        .def_readwrite("sig3_high", &CatalogueStarTrackerParams::sig3_high)
        .def_readwrite("w_max", &CatalogueStarTrackerParams::w_max)
        .def_readwrite("sun_excl_deg", &CatalogueStarTrackerParams::sun_excl_deg)
        .def_readwrite("earth_excl_deg", &CatalogueStarTrackerParams::earth_excl_deg)
        .def_readwrite("t_acq", &CatalogueStarTrackerParams::t_acq)
        .def_readwrite("sensor_ts", &CatalogueStarTrackerParams::sensor_ts)
        .def_readwrite("bias_max", &CatalogueStarTrackerParams::bias_max)
        .def_readwrite("dropout_prob", &CatalogueStarTrackerParams::dropout_prob)
        .def_readwrite("acq_rate", &CatalogueStarTrackerParams::acq_rate)
        .def_readwrite("acq_rate_sigma", &CatalogueStarTrackerParams::acq_rate_sigma)
        .def_readwrite("failure_rate", &CatalogueStarTrackerParams::failure_rate)
        .def_readwrite("reacq_time", &CatalogueStarTrackerParams::reacq_time)
        .def_readwrite("reacq_time_sigma", &CatalogueStarTrackerParams::reacq_time_sigma)
        .def_readwrite("sigma_static", &CatalogueStarTrackerParams::sigma_static)
        .def_readwrite("performance", &CatalogueStarTrackerParams::performance)
        .def_readwrite("streak", &CatalogueStarTrackerParams::streak)
        .def_readwrite("streak_t_exp", &CatalogueStarTrackerParams::streak_t_exp)
        .def_readwrite("streak_ifov", &CatalogueStarTrackerParams::streak_ifov)
        .def_readwrite("streak_psf_sigma_px",
                       &CatalogueStarTrackerParams::streak_psf_sigma_px)
        .def_readwrite("streak_max_px", &CatalogueStarTrackerParams::streak_max_px)
        .def_readwrite("seed", &CatalogueStarTrackerParams::seed);
    py::class_<CatalogueStarTrackerState>(m, "CatalogueStarTrackerState").def(py::init<>())
        .def_readwrite("params", &CatalogueStarTrackerState::params)
        .def_readwrite("q_meas", &CatalogueStarTrackerState::q_meas)
        .def_readwrite("valid", &CatalogueStarTrackerState::valid)
        .def_readwrite("n_st", &CatalogueStarTrackerState::n_st)
        .def_readwrite("sigma", &CatalogueStarTrackerState::sigma)
        .def_readwrite("t", &CatalogueStarTrackerState::t)
        .def_readwrite("k_ok", &CatalogueStarTrackerState::k_ok);
    py::class_<CatalogueStarTrackerInput>(m, "CatalogueStarTrackerInput").def(py::init<>())
        .def_readwrite("q_true", &CatalogueStarTrackerInput::q_true)
        .def_readwrite("omega_body", &CatalogueStarTrackerInput::omega_body)
        .def_readwrite("r_i", &CatalogueStarTrackerInput::r_i)
        .def_readwrite("sun_dir_i", &CatalogueStarTrackerInput::sun_dir_i);
    py::class_<CatalogueStarTrackerOutput>(m, "CatalogueStarTrackerOutput").def(py::init<>())
        .def_readwrite("valid", &CatalogueStarTrackerOutput::valid)
        .def_readwrite("q_meas", &CatalogueStarTrackerOutput::q_meas)
        .def_readwrite("sigma", &CatalogueStarTrackerOutput::sigma)
        .def_readwrite("n_st", &CatalogueStarTrackerOutput::n_st)
        .def_readwrite("streak_px", &CatalogueStarTrackerOutput::streak_px)
        .def_readwrite("sig_geom", &CatalogueStarTrackerOutput::sig_geom)
        .def_readwrite("err_vs_input_deg",
                       &CatalogueStarTrackerOutput::err_vs_input_deg)
        .def_readwrite("sig_star_rad", &CatalogueStarTrackerOutput::sig_star_rad)
        .def_readwrite("fresh", &CatalogueStarTrackerOutput::fresh);
    m.def("catalogue_startracker_init", &catalogue_startracker_init);
    m.def("catalogue_startracker_step", &catalogue_startracker_step);
    m.def("catalogue_startracker_reset", &catalogue_startracker_reset);
    m.def("wahba_quat", &wahba_quat);
    m.def("catalogue_ASB_from_angles", &catalogue_ASB_from_angles);
    m.def("catalogue_generate", &catalogue_generate);

    // ---- exposure-streak model (Part A) and renderer (Part B) -----------
    py::class_<StreakModelParams>(m, "StreakModelParams").def(py::init<>())
        .def_readwrite("enabled", &StreakModelParams::enabled)
        .def_readwrite("t_exp", &StreakModelParams::t_exp)
        .def_readwrite("ifov", &StreakModelParams::ifov)
        .def_readwrite("psf_sigma_px", &StreakModelParams::psf_sigma_px)
        .def_readwrite("streak_max_px", &StreakModelParams::streak_max_px)
        .def_readwrite("sigma_static", &StreakModelParams::sigma_static)
        .def_readwrite("rate_lo", &StreakModelParams::rate_lo)
        .def_readwrite("rate_mid", &StreakModelParams::rate_mid)
        .def_readwrite("sig3_low", &StreakModelParams::sig3_low)
        .def_readwrite("sig3_mid", &StreakModelParams::sig3_mid)
        .def_readwrite("sig3_high", &StreakModelParams::sig3_high);
    py::class_<StreakModelOutput>(m, "StreakModelOutput").def(py::init<>())
        .def_readwrite("length_px", &StreakModelOutput::length_px)
        .def_readwrite("sigma_geom_rad", &StreakModelOutput::sigma_geom_rad)
        .def_readwrite("band_sigma_rad", &StreakModelOutput::band_sigma_rad)
        .def_readwrite("sigma_eff_rad", &StreakModelOutput::sigma_eff_rad)
        .def_readwrite("loss_fraction", &StreakModelOutput::loss_fraction)
        .def_readwrite("n_st", &StreakModelOutput::n_st);
    m.def("streak_band_sigma", &streak_band_sigma,
          py::arg("w"),
          py::arg("rate_lo") = 0.008726646259971648,
          py::arg("rate_mid") = 0.026179938779914945,
          py::arg("sig3_low") = 8.241839770070359e-06,
          py::arg("sig3_mid") = 2.424164976923453e-05,
          py::arg("sig3_high") = 8.726578269733577e-05,
          py::arg("sigma_static") = 0.0);
    m.def("streak_length_px", &streak_length_px);
    m.def("streak_sigma_geom_rad", &streak_sigma_geom_rad);
    m.def("streak_stars_kept_fraction", &streak_stars_kept_fraction);
    m.def("streak_stars_kept", &streak_stars_kept);
    m.def("streak_model_eval", &streak_model_eval);
    m.def("streak_catalogue_per_star_sigma",
          &streak_catalogue_per_star_sigma);

    py::class_<StreakRenderParams>(m, "StreakRenderParams").def(py::init<>())
        .def_readwrite("n_cat", &StreakRenderParams::n_cat)
        .def_readwrite("n_max", &StreakRenderParams::n_max)
        .def_readwrite("fov_half", &StreakRenderParams::fov_half)
        .def_readwrite("n_pix", &StreakRenderParams::n_pix)
        .def_readwrite("psf_sigma_px", &StreakRenderParams::psf_sigma_px)
        .def_readwrite("t_exp", &StreakRenderParams::t_exp)
        .def_readwrite("ifov", &StreakRenderParams::ifov)
        .def_readwrite("cat_seed", &StreakRenderParams::cat_seed)
        .def_readwrite("n_sub_min", &StreakRenderParams::n_sub_min)
        .def_readwrite("noise", &StreakRenderParams::noise)
        .def_readwrite("flux_e", &StreakRenderParams::flux_e)
        .def_readwrite("dark_e", &StreakRenderParams::dark_e)
        .def_readwrite("read_e", &StreakRenderParams::read_e)
        .def_readwrite("fixed_pattern_e", &StreakRenderParams::fixed_pattern_e)
        .def_readwrite("background_e", &StreakRenderParams::background_e)
        .def_readwrite("catalogue_noise", &StreakRenderParams::catalogue_noise)
        .def_readwrite("catalogue_streak_noise",
                       &StreakRenderParams::catalogue_streak_noise)
        .def_readwrite("catalogue_sigma_static",
                       &StreakRenderParams::catalogue_sigma_static)
        .def_readwrite("extra_centroid_sigma_px",
                       &StreakRenderParams::extra_centroid_sigma_px)
        .def_readwrite("full_image", &StreakRenderParams::full_image)
        .def_readwrite("noise_seed", &StreakRenderParams::noise_seed);
    m.def("streak_render_catalogue", &catalogue_generate);
    m.def("streak_render_frame",
          [](const StreakRenderParams& p, const Vec4& q_true,
             double omega_x, double omega_y, double cant_deg, double azim_deg) {
        const StreakRenderResult r = streak_render_frame(
            p, q_true, omega_x, omega_y, cant_deg, azim_deg);
        const int n = r.n_st;
        py::dict d;
        d["L_px"] = r.L_px;
        d["n_st"] = n;
        d["q_est"] = r.q_est;
        d["n_used"] = r.n_used;
        d["err_deg"] = r.err_deg;
        py::array_t<double> truth({static_cast<py::ssize_t>(n), static_cast<py::ssize_t>(2)});
        py::array_t<double> cent({static_cast<py::ssize_t>(n), static_cast<py::ssize_t>(2)});
        py::array_t<double> dirs({static_cast<py::ssize_t>(n), static_cast<py::ssize_t>(3)});
        py::array_t<double> sa(n), sc(n), pk(n);
        auto T = truth.mutable_unchecked<2>();
        auto C = cent.mutable_unchecked<2>();
        auto D = dirs.mutable_unchecked<2>();
        auto SA = sa.mutable_unchecked<1>();
        auto SC = sc.mutable_unchecked<1>();
        auto PK = pk.mutable_unchecked<1>();
        std::vector<int> cat_idx(static_cast<std::size_t>(n));
        for (int i = 0; i < n; ++i) {
            const StreakStarOut& s = r.stars[static_cast<std::size_t>(i)];
            T(i, 0) = s.truth_u;
            T(i, 1) = s.truth_v;
            C(i, 0) = s.valid ? s.cent_u : std::nan("");
            C(i, 1) = s.valid ? s.cent_v : std::nan("");
            const Vec3& v = r.star_dir_s[static_cast<std::size_t>(i)];
            D(i, 0) = v[0]; D(i, 1) = v[1]; D(i, 2) = v[2];
            SA(i) = s.sigma_along_px;
            SC(i) = s.sigma_cross_px;
            PK(i) = s.peak;
            cat_idx[static_cast<std::size_t>(i)] =
                r.cat_idx[static_cast<std::size_t>(i)];
        }
        d["truth_uv"] = truth;
        d["centroid_uv"] = cent;
        d["star_dir_s"] = dirs;
        d["sigma_along_px"] = sa;
        d["sigma_cross_px"] = sc;
        d["peak"] = pk;
        d["cat_idx"] = cat_idx;
        if (r.has_image) {
            py::array_t<double> img({static_cast<py::ssize_t>(r.image_h),
                                     static_cast<py::ssize_t>(r.image_w)});
            std::memcpy(img.mutable_data(), r.image.data(),
                        sizeof(double) * r.image.size());
            d["image"] = img;
        } else {
            d["image"] = py::none();
        }
        return d;
    },
          py::arg("p"), py::arg("q_true"),
          py::arg("omega_x"), py::arg("omega_y"),
          py::arg("cant_deg") = 0.0, py::arg("azim_deg") = 0.0);
    m.def("streak_solve_attitude",
          [](const std::vector<double>& cent_u,
             const std::vector<double>& cent_v,
             const std::vector<int>& cat_idx,
             const std::vector<Vec3>& cat,
             double ifov, int n_pix,
             const std::vector<int>& mask) {
        int n_used = 0;
        const Vec4 q = streak_solve_attitude(
            cent_u, cent_v, cat_idx, cat, ifov, n_pix, mask, &n_used);
        return py::make_tuple(q, n_used);
    },
          py::arg("cent_u"), py::arg("cent_v"), py::arg("cat_idx"),
          py::arg("cat"), py::arg("ifov"), py::arg("n_pix"),
          py::arg("mask") = std::vector<int>{});

    // Sun
    py::class_<SunParams>(m, "SunParams").def(py::init<>())
        .def_readwrite("distance", &SunParams::distance)
        .def_readwrite("year", &SunParams::year)
        .def_readwrite("phase0", &SunParams::phase0)
        .def_readwrite("roll_ref", &SunParams::roll_ref);
    py::class_<SunState>(m, "SunState").def(py::init<>())
        .def_readwrite("params", &SunState::params)
        .def_readwrite("t", &SunState::t);
    py::class_<SunInput>(m, "SunInput").def(py::init<>())
        .def_readwrite("t", &SunInput::t);
    py::class_<SunOutput>(m, "SunOutput").def(py::init<>())
        .def_readwrite("sun_n", &SunOutput::sun_n)
        .def_readwrite("q_sun_pointing", &SunOutput::q_sun_pointing);
    m.def("sun_init", &sun_init);
    m.def("sun_step", &sun_step);
    m.def("sun_reset", &sun_reset);
    m.def("sun_pointing_quaternion", &sun_pointing_quaternion);

    // QuatPD
    py::enum_<CtrlMode>(m, "CtrlMode")
        .value("Detumble", CtrlMode::Detumble)
        .value("Slew", CtrlMode::Slew)
        .value("Track", CtrlMode::Track);
    py::class_<QuatPDParams>(m, "QuatPDParams").def(py::init<>())
        .def_readwrite("detumble_K", &QuatPDParams::detumble_K)
        .def_readwrite("detumble_P", &QuatPDParams::detumble_P)
        .def_readwrite("detumble_Ki", &QuatPDParams::detumble_Ki)
        .def_readwrite("slew_K", &QuatPDParams::slew_K)
        .def_readwrite("slew_P", &QuatPDParams::slew_P)
        .def_readwrite("slew_Ki", &QuatPDParams::slew_Ki)
        .def_readwrite("track_K", &QuatPDParams::track_K)
        .def_readwrite("track_P", &QuatPDParams::track_P)
        .def_readwrite("track_Ki", &QuatPDParams::track_Ki)
        .def_readwrite("q_slew_target", &QuatPDParams::q_slew_target)
        .def_readwrite("inertia", &QuatPDParams::inertia)
        .def_readwrite("implicit_dt", &QuatPDParams::implicit_dt)
        .def_readwrite("implicit_track_only", &QuatPDParams::implicit_track_only)
        .def_readwrite("error_form", &QuatPDParams::error_form)
        .def_readwrite("integral_limit", &QuatPDParams::integral_limit);
    py::class_<QuatPDState>(m, "QuatPDState").def(py::init<>())
        .def_readwrite("params", &QuatPDState::params)
        .def_readwrite("mode", &QuatPDState::mode);
    py::class_<QuatPDInput>(m, "QuatPDInput").def(py::init<>())
        .def_readwrite("q_current", &QuatPDInput::q_current)
        .def_readwrite("omega", &QuatPDInput::omega)
        .def_readwrite("q_desired", &QuatPDInput::q_desired)
        .def_readwrite("mode", &QuatPDInput::mode);
    py::class_<QuatPDOutput>(m, "QuatPDOutput").def(py::init<>())
        .def_readwrite("torque_b", &QuatPDOutput::torque_b);
    m.def("quatpd_init", &quatpd_init);
    m.def("quatpd_step", &quatpd_step);
    m.def("quatpd_reset", &quatpd_reset);

    // Mission
    py::enum_<MissionPhase>(m, "MissionPhase")
        .value("Detumble", MissionPhase::Detumble)
        .value("Slew", MissionPhase::Slew)
        .value("Track", MissionPhase::Track);
    py::class_<MissionParams>(m, "MissionParams").def(py::init<>())
        .def_readwrite("detumble_rate_tol", &MissionParams::detumble_rate_tol)
        .def_readwrite("detumble_time_min", &MissionParams::detumble_time_min)
        .def_readwrite("slew_angle_tol", &MissionParams::slew_angle_tol)
        .def_readwrite("slew_rate_tol", &MissionParams::slew_rate_tol);
    py::class_<MissionState>(m, "MissionState").def(py::init<>())
        .def_readwrite("params", &MissionState::params)
        .def_readwrite("phase", &MissionState::phase)
        .def_readwrite("phase_time", &MissionState::phase_time)
        .def_readwrite("q_slew", &MissionState::q_slew);
    py::class_<MissionInput>(m, "MissionInput").def(py::init<>())
        .def_readwrite("q", &MissionInput::q)
        .def_readwrite("omega", &MissionInput::omega)
        .def_readwrite("q_sun", &MissionInput::q_sun)
        .def_readwrite("t", &MissionInput::t);
    py::class_<MissionOutput>(m, "MissionOutput").def(py::init<>())
        .def_readwrite("phase", &MissionOutput::phase)
        .def_readwrite("q_desired", &MissionOutput::q_desired)
        .def_readwrite("ctrl_mode", &MissionOutput::ctrl_mode);
    m.def("mission_init", &mission_init);
    m.def("mission_step", &mission_step);
    m.def("mission_reset", &mission_reset);

    // ---- attitude estimator (scaled UKF) ----
    py::class_<AttUkfParams>(m, "AttUkfParams").def(py::init<>())
        .def_readwrite("alpha", &AttUkfParams::alpha)
        .def_readwrite("beta", &AttUkfParams::beta)
        .def_readwrite("kappa", &AttUkfParams::kappa)
        .def_readwrite("gamma", &AttUkfParams::gamma)
        .def_readwrite("q_obs", &AttUkfParams::q_obs)
        .def_readwrite("q_gyro", &AttUkfParams::q_gyro)
        .def_readwrite("q_bias", &AttUkfParams::q_bias)
        .def_readwrite("p0_att", &AttUkfParams::p0_att)
        .def_readwrite("p0_bias", &AttUkfParams::p0_bias)
        .def_readwrite("gate_sigma", &AttUkfParams::gate_sigma)
        .def_readwrite("gate_bias_sigma", &AttUkfParams::gate_bias_sigma)
        .def_readwrite("ca_model", &AttUkfParams::ca_model)
        .def_readwrite("q0", &AttUkfParams::q0)
        .def_readwrite("enabled", &AttUkfParams::enabled);
    py::class_<AttUkfState>(m, "AttUkfState").def(py::init<>());
    py::class_<AttUkfInput>(m, "AttUkfInput").def(py::init<>())
        .def_readwrite("omega_meas", &AttUkfInput::omega_meas)
        .def_readwrite("q_meas", &AttUkfInput::q_meas)
        .def_readwrite("q_valid", &AttUkfInput::q_valid)
        .def_readwrite("dt", &AttUkfInput::dt);
    py::class_<AttUkfOutput>(m, "AttUkfOutput").def(py::init<>())
        .def_readwrite("q_hat", &AttUkfOutput::q_hat)
        .def_readwrite("bias_hat", &AttUkfOutput::bias_hat)
        .def_readwrite("omega_hat", &AttUkfOutput::omega_hat)
        .def_readwrite("updated", &AttUkfOutput::updated)
        .def_readwrite("rejected", &AttUkfOutput::rejected);
    m.def("att_ukf_init", &att_ukf_init);
    m.def("att_ukf_reset", &att_ukf_reset);
    m.def("att_ukf_step", &att_ukf_step);
    m.def("gibbs_to_quat", &gibbs_to_quat);
    m.def("quat_to_gibbs", &quat_to_gibbs);
    m.def("quat_to_rotvec", &quat_to_rotvec);

    // ---- QRAUKF (QRAUKF-001) ----
    py::enum_<QraUkfParams::RateSource>(m, "QraRateSource")
        .value("Imu", QraUkfParams::RateSource::Imu)
        .value("Actuator", QraUkfParams::RateSource::Actuator)
        .value("ImuAndActuator", QraUkfParams::RateSource::ImuAndActuator)
        .export_values();
    py::class_<QraUkfParams>(m, "QraUkfParams").def(py::init<>())
        .def_readwrite("alpha", &QraUkfParams::alpha)
        .def_readwrite("beta", &QraUkfParams::beta)
        .def_readwrite("kappa", &QraUkfParams::kappa)
        .def_readwrite("gamma", &QraUkfParams::gamma)
        .def_readwrite("q_obs", &QraUkfParams::q_obs)
        .def_readwrite("q_gyro", &QraUkfParams::q_gyro)
        .def_readwrite("q_bias", &QraUkfParams::q_bias)
        .def_readwrite("q_rate", &QraUkfParams::q_rate)
        .def_readwrite("q_att", &QraUkfParams::q_att)
        .def_readwrite("q_st", &QraUkfParams::q_st)
        .def_readwrite("p0_att", &QraUkfParams::p0_att)
        .def_readwrite("p0_bias", &QraUkfParams::p0_bias)
        .def_readwrite("p0_rate", &QraUkfParams::p0_rate)
        .def_readwrite("p0_st", &QraUkfParams::p0_st)
        .def_readwrite("n_st_heads", &QraUkfParams::n_st_heads)
        .def_readwrite("q0", &QraUkfParams::q0)
        .def_readwrite("inertia", &QraUkfParams::inertia)
        .def_readwrite("r_rate", &QraUkfParams::r_rate)
        .def_readwrite("gate_rate_sigma", &QraUkfParams::gate_rate_sigma)
        .def_readwrite("rate_source", &QraUkfParams::rate_source)
        .def_readwrite("gate_sigma", &QraUkfParams::gate_sigma)
        .def_readwrite("gate_bias_sigma", &QraUkfParams::gate_bias_sigma)
        .def_readwrite("huber_delta", &QraUkfParams::huber_delta)
        .def_readwrite("adapt", &QraUkfParams::adapt)
        .def_readwrite("disable_gauge", &QraUkfParams::disable_gauge)
        .def_readwrite("rho", &QraUkfParams::rho)
        .def_readwrite("r_min", &QraUkfParams::r_min)
        .def_readwrite("r_max", &QraUkfParams::r_max)
        .def_readwrite("q_factor_min", &QraUkfParams::q_factor_min)
        .def_readwrite("q_factor_max", &QraUkfParams::q_factor_max)
        .def_readwrite("coast_inflate", &QraUkfParams::coast_inflate)
        .def_readwrite("coast_cap", &QraUkfParams::coast_cap)
        .def_readwrite("ca_model", &QraUkfParams::ca_model)
        .def_readwrite("tangent_predict", &QraUkfParams::tangent_predict)
        .def_readwrite("skip_zero_predict", &QraUkfParams::skip_zero_predict)
        .def_readwrite("enabled", &QraUkfParams::enabled)
        .def_readwrite("disturbance_feedforward", &QraUkfParams::disturbance_feedforward)
        .def_readwrite("inertia_error_pct", &QraUkfParams::inertia_error_pct);
    py::class_<QraUkfState>(m, "QraUkfState").def(py::init<>())
        .def_readwrite("q", &QraUkfState::q)
        .def_readwrite("bias", &QraUkfState::bias)
        .def_property("st_bias",
        [](const QraUkfState& s) { return s.st_bias[0]; },
        [](QraUkfState& s, const Vec3& v) { s.st_bias[0] = v; })
        .def_property("st_bias_all",
        [](const QraUkfState& s) {
            Eigen::Matrix<double, kMaxStHeads, 3> M;
            for (int j = 0; j < kMaxStHeads; ++j)
                M.row(j) = s.st_bias[j].transpose();
            return M;
        },
        [](QraUkfState& s, const Eigen::Matrix<double, kMaxStHeads, 3>& M) {
            for (int j = 0; j < kMaxStHeads; ++j)
                s.st_bias[j] = M.row(j).transpose();
        })
        .def_readwrite("P", &QraUkfState::P)
        .def_readwrite("initialized", &QraUkfState::initialized)
        .def_readwrite("r_diag", &QraUkfState::r_diag)
        .def_readwrite("q_factor", &QraUkfState::q_factor)
        .def_readwrite("coast_steps", &QraUkfState::coast_steps)
        .def_readwrite("last_nis", &QraUkfState::last_nis)
        .def_readwrite("last_nis_valid", &QraUkfState::last_nis_valid)
        .def_readwrite("last_downweighted", &QraUkfState::last_downweighted)
        .def_readwrite("last_innov", &QraUkfState::last_innov)
        .def_readwrite("last_innov2", &QraUkfState::last_innov2)
        .def_readwrite("last_r_diag", &QraUkfState::last_r_diag)
        .def_readwrite("last_r_diag2", &QraUkfState::last_r_diag2)
        .def_readwrite("last_S", &QraUkfState::last_S)
        .def_readwrite("last_S_full", &QraUkfState::last_S_full)
        .def_readwrite("last_nz", &QraUkfState::last_nz)
        .def_readwrite("last_heads", &QraUkfState::last_heads)
        .def_readwrite("measurements_used", &QraUkfState::measurements_used)
        .def_readwrite("measurements_initialized", &QraUkfState::measurements_initialized)
        .def_readwrite("measurements_st_used", &QraUkfState::measurements_st_used)
        .def_readwrite("measurements_rate_used", &QraUkfState::measurements_rate_used)
        .def_readwrite("measurements_rejected", &QraUkfState::measurements_rejected)
        .def_readwrite("measurements_hard_reject", &QraUkfState::measurements_hard_reject)
        .def_readwrite("measurements_bias_gated", &QraUkfState::measurements_bias_gated)
        .def_readwrite("measurements_jae_fault", &QraUkfState::measurements_jae_fault)
        .def_readwrite("measurements_rate_rejected", &QraUkfState::measurements_rate_rejected)
        .def_readwrite("reset_after", &QraUkfState::reset_after);
    py::class_<QraUkfInput>(m, "QraUkfInput").def(py::init<>())
        .def_readwrite("omega_meas", &QraUkfInput::omega_meas)
        .def_readwrite("q_meas", &QraUkfInput::q_meas)
        .def_readwrite("q_valid", &QraUkfInput::q_valid)
        .def_readwrite("st_head", &QraUkfInput::st_head)
        .def_readwrite("q_meas2", &QraUkfInput::q_meas2)
        .def_readwrite("q_valid2", &QraUkfInput::q_valid2)
        .def_readwrite("meas_sigma2", &QraUkfInput::meas_sigma2)
        .def_readwrite("st_head2", &QraUkfInput::st_head2)
        .def_readwrite("torque_cmd", &QraUkfInput::torque_cmd)
        .def_readwrite("dt", &QraUkfInput::dt)
        .def_readwrite("st_rate", &QraUkfInput::st_rate)
        .def_readwrite("st_rate2", &QraUkfInput::st_rate2)
        .def_readwrite("sun_dir_b", &QraUkfInput::sun_dir_b)
        .def_readwrite("sun_exclusion_deg", &QraUkfInput::sun_exclusion_deg)
        .def_readwrite("sun_dir_b2", &QraUkfInput::sun_dir_b2)
        .def_readwrite("sun_exclusion_deg2", &QraUkfInput::sun_exclusion_deg2)
        .def_readwrite("meas_sigma", &QraUkfInput::meas_sigma)
        .def_readwrite("r_orbit_i", &QraUkfInput::r_orbit_i)
        .def_readwrite("disturbance_enabled", &QraUkfInput::disturbance_enabled);
    py::class_<QraUkfOutput>(m, "QraUkfOutput").def(py::init<>())
        .def_readwrite("q_post", &QraUkfOutput::q_post)
        .def_readwrite("bias_post", &QraUkfOutput::bias_post)
        .def_property_readonly("st_bias_post",
        [](const QraUkfOutput& o) { return o.st_bias_post[0]; })
        .def_property_readonly("st_bias_post_all",
        [](const QraUkfOutput& o) {
            Eigen::Matrix<double, kMaxStHeads, 3> M;
            for (int j = 0; j < kMaxStHeads; ++j)
                M.row(j) = o.st_bias_post[j].transpose();
            return M;
        })
        .def_readwrite("post_valid", &QraUkfOutput::post_valid)
        .def_readwrite("q_hat", &QraUkfOutput::q_hat)
        .def_readwrite("bias_hat", &QraUkfOutput::bias_hat)
        .def_property_readonly("st_bias_hat",
        [](const QraUkfOutput& o) { return o.st_bias_hat[0]; })
        .def_property_readonly("st_bias_hat_all",
        [](const QraUkfOutput& o) {
            Eigen::Matrix<double, kMaxStHeads, 3> M;
            for (int j = 0; j < kMaxStHeads; ++j)
                M.row(j) = o.st_bias_hat[j].transpose();
            return M;
        })
        .def_readwrite("omega_hat", &QraUkfOutput::omega_hat)
        .def_readwrite("updated", &QraUkfOutput::updated)
        .def_readwrite("rejected", &QraUkfOutput::rejected)
        .def_readwrite("downweighted", &QraUkfOutput::downweighted)
        .def_readwrite("coasting", &QraUkfOutput::coasting)
        .def_readwrite("coast_steps", &QraUkfOutput::coast_steps)
        .def_readwrite("jae_fault", &QraUkfOutput::jae_fault)
        .def_readwrite("jae_beta", &QraUkfOutput::jae_beta)
        .def_readwrite("innov_valid", &QraUkfOutput::innov_valid)
        .def_readwrite("innov", &QraUkfOutput::innov)
        .def_readwrite("innov2", &QraUkfOutput::innov2)
        .def_readwrite("innov2_valid", &QraUkfOutput::innov2_valid)
        .def_readwrite("r_diag", &QraUkfOutput::r_diag)
        .def_readwrite("r_diag2", &QraUkfOutput::r_diag2)
        .def_readwrite("S", &QraUkfOutput::S)
        .def_readwrite("nis", &QraUkfOutput::nis);
    m.attr("kQraUkfN") = kQraUkfN;
    m.attr("kMaxStHeads") = kMaxStHeads;
    m.def("qraukf_init", &qraukf_init);
    m.def("qraukf_reset", &qraukf_reset);
    m.def("qraukf_step", &qraukf_step);
    // Bare fixed-size Cholesky benchmark: separates the factor from the
    // symmetric copy and the matrixL() copy used by build_sigma.
    m.def("bench_llt", [](int reps) {
        Eigen::Matrix<double, 12, 12> A12 =
            Eigen::Matrix<double, 12, 12>::Random();
        Eigen::Matrix<double, 12, 12> P12 =
            A12 * A12.transpose() +
            12.0 * Eigen::Matrix<double, 12, 12>::Identity();
        Eigen::Matrix<double, 9, 9> A9 = Eigen::Matrix<double, 9, 9>::Random();
        Eigen::Matrix<double, 9, 9> P9 =
            A9 * A9.transpose() + 9.0 * Eigen::Matrix<double, 9, 9>::Identity();
        auto time_it = [&](auto&& fn) -> double {
            const auto t0 = std::chrono::steady_clock::now();
            double acc = 0.0;
            for (int r = 0; r < reps; ++r) acc += fn();
            const auto t1 = std::chrono::steady_clock::now();
            volatile double sink = acc; (void)sink;
            return std::chrono::duration<double, std::nano>(t1 - t0).count()
                   / reps;
        };
        const double llt12 = time_it([&] {
            Eigen::LLT<decltype(P12)> llt(P12);
            return llt.matrixL()(0, 0);
        });
        const double llt12_copy = time_it([&] {
            Eigen::LLT<decltype(P12)> llt(P12);
            const auto L = llt.matrixL().toDenseMatrix();
            return L(0, 0);
        });
        const double sym12 = time_it([&] {
            decltype(P12) Ps = 0.5 * (P12 + P12.transpose());
            Eigen::LLT<decltype(P12)> llt(Ps);
            return llt.matrixL()(0, 0);
        });
        const double llt9 = time_it([&] {
            Eigen::LLT<decltype(P9)> llt(P9);
            return llt.matrixL()(0, 0);
        });
        const double llt9_copy = time_it([&] {
            Eigen::LLT<decltype(P9)> llt(P9);
            const auto L = llt.matrixL().toDenseMatrix();
            return L(0, 0);
        });
        const double sym9 = time_it([&] {
            decltype(P9) Ps = 0.5 * (P9 + P9.transpose());
            Eigen::LLT<decltype(P9)> llt(Ps);
            return llt.matrixL()(0, 0);
        });
        py::dict d;
        d["reps"] = reps;
        d["llt12_ns"] = llt12;
        d["llt12_plus_matrixL_copy_ns"] = llt12_copy;
        d["sym_plus_llt12_ns"] = sym12;
        d["llt9_ns"] = llt9;
        d["llt9_plus_matrixL_copy_ns"] = llt9_copy;
        d["sym_plus_llt9_ns"] = sym9;
        return d;
    }, py::arg("reps") = 200000);

    // Batch mission runner (C++ kernel)
    // Disturbance torque budget (five sources)
    py::enum_<DisturbanceKind>(m, "DisturbanceKind")
        .value("GravityGradient", DisturbanceKind::GravityGradient)
        .value("Drag", DisturbanceKind::Drag)
        .value("Magnetic", DisturbanceKind::Magnetic)
        .value("ThirdBody", DisturbanceKind::ThirdBody)
        .value("SolarRadiation", DisturbanceKind::SolarRadiation);
    m.def("disturbance_name", &disturbance_name);

    py::class_<GravityGradientDisturbanceParams>(m, "GravityGradientDisturbanceParams")
        .def(py::init<>())
        .def_readwrite("enabled", &GravityGradientDisturbanceParams::enabled);
    py::class_<DragDisturbanceParams>(m, "DragDisturbanceParams")
        .def(py::init<>())
        .def_readwrite("enabled", &DragDisturbanceParams::enabled)
        .def_readwrite("area", &DragDisturbanceParams::area)
        .def_readwrite("cd", &DragDisturbanceParams::cd)
        .def_readwrite("cp_offset_b", &DragDisturbanceParams::cp_offset_b)
        .def_readwrite("rho_ref", &DragDisturbanceParams::rho_ref)
        .def_readwrite("h_ref", &DragDisturbanceParams::h_ref)
        .def_readwrite("scale_height", &DragDisturbanceParams::scale_height);
    py::class_<MagneticDisturbanceParams>(m, "MagneticDisturbanceParams")
        .def(py::init<>())
        .def_readwrite("enabled", &MagneticDisturbanceParams::enabled)
        .def_readwrite("dipole_b", &MagneticDisturbanceParams::dipole_b)
        .def_readwrite("b0", &MagneticDisturbanceParams::b0)
        .def_readwrite("pole_lat_deg", &MagneticDisturbanceParams::pole_lat_deg)
        .def_readwrite("pole_lon_deg", &MagneticDisturbanceParams::pole_lon_deg)
        .def_readwrite("gmst0", &MagneticDisturbanceParams::gmst0);
    py::class_<ThirdBodyDisturbanceParams>(m, "ThirdBodyDisturbanceParams")
        .def(py::init<>())
        .def_readwrite("enabled", &ThirdBodyDisturbanceParams::enabled)
        .def_readwrite("sun", &ThirdBodyDisturbanceParams::sun)
        .def_readwrite("moon", &ThirdBodyDisturbanceParams::moon);
    py::class_<SolarRadiationDisturbanceParams>(m, "SolarRadiationDisturbanceParams")
        .def(py::init<>())
        .def_readwrite("enabled", &SolarRadiationDisturbanceParams::enabled)
        .def_readwrite("area", &SolarRadiationDisturbanceParams::area)
        .def_readwrite("cr", &SolarRadiationDisturbanceParams::cr)
        .def_readwrite("cp_offset_b", &SolarRadiationDisturbanceParams::cp_offset_b)
        .def_readwrite("solar_flux", &SolarRadiationDisturbanceParams::solar_flux)
        .def_readwrite("c_light", &SolarRadiationDisturbanceParams::c_light)
        .def_readwrite("shadow_earth", &SolarRadiationDisturbanceParams::shadow_earth)
        .def_readwrite("shadow_moon", &SolarRadiationDisturbanceParams::shadow_moon);

    py::class_<DisturbanceParams>(m, "DisturbanceParams")
        .def(py::init<>())
        .def_readwrite("gravity_gradient", &DisturbanceParams::gravity_gradient)
        .def_readwrite("drag", &DisturbanceParams::drag)
        .def_readwrite("magnetic", &DisturbanceParams::magnetic)
        .def_readwrite("third_body", &DisturbanceParams::third_body)
        .def_readwrite("solar_radiation", &DisturbanceParams::solar_radiation);

    py::class_<DisturbanceState>(m, "DisturbanceState")
        .def(py::init<>())
        .def_readwrite("params", &DisturbanceState::params)
        .def_readwrite("t", &DisturbanceState::t);

    py::class_<DisturbanceInput>(m, "DisturbanceInput")
        .def(py::init<>())
        .def_readwrite("t", &DisturbanceInput::t)
        .def_readwrite("r_i", &DisturbanceInput::r_i)
        .def_readwrite("v_i", &DisturbanceInput::v_i)
        .def_readwrite("q_bi", &DisturbanceInput::q_bi)
        .def_readwrite("w_b", &DisturbanceInput::w_b)
        .def_readwrite("inertia", &DisturbanceInput::inertia)
        .def_readwrite("mass", &DisturbanceInput::mass)
        .def_readwrite("mu", &DisturbanceInput::mu)
        .def_readwrite("sun_dir_i", &DisturbanceInput::sun_dir_i)
        .def_readwrite("solar_flux", &DisturbanceInput::solar_flux)
        .def_readwrite("eclipse", &DisturbanceInput::eclipse)
        .def_readwrite("rho", &DisturbanceInput::rho)
        .def_readwrite("v_rel_i", &DisturbanceInput::v_rel_i)
        .def_readwrite("b_field_i", &DisturbanceInput::b_field_i)
        .def_readwrite("r_sun_i", &DisturbanceInput::r_sun_i)
        .def_readwrite("r_moon_i", &DisturbanceInput::r_moon_i)
        .def_readwrite("mu_sun", &DisturbanceInput::mu_sun)
        .def_readwrite("mu_moon", &DisturbanceInput::mu_moon)
        .def_readwrite("earth_radius", &DisturbanceInput::earth_radius)
        .def_readwrite("earth_rotation_rate", &DisturbanceInput::earth_rotation_rate)
        .def_readwrite("sun_radius", &DisturbanceInput::sun_radius)
        .def_readwrite("moon_radius", &DisturbanceInput::moon_radius);

    py::class_<DisturbanceOutput>(m, "DisturbanceOutput")
        .def(py::init<>())
        .def_readwrite("force_b", &DisturbanceOutput::force_b)
        .def_readwrite("torque_b", &DisturbanceOutput::torque_b)
        .def("force_of", &DisturbanceOutput::force_of, py::arg("kind"))
        .def("torque_of", &DisturbanceOutput::torque_of, py::arg("kind"))
        .def("active", &DisturbanceOutput::active, py::arg("kind"));

    m.def("disturbance_init", &disturbance_init);
    m.def("disturbance_step", &disturbance_step);
    m.def("disturbance_reset", &disturbance_reset);
    m.def("gravity_gradient_torque_b", &gravity_gradient_torque_b);
    m.def("gravity_gradient_torque_b_onboard", &gravity_gradient_torque_b_onboard);
    m.def("drag_wrench_b", &drag_wrench_b);
    m.def("drag_wrench_b_onboard", &drag_wrench_b_onboard);
    m.def("magnetic_torque_b", &magnetic_torque_b);
    m.def("magnetic_torque_b_onboard", &magnetic_torque_b_onboard);
    m.def("third_body_wrench_b", &third_body_wrench_b);
    m.def("third_body_wrench_b_onboard", &third_body_wrench_b_onboard);
    m.def("solar_radiation_wrench_b", &solar_radiation_wrench_b);
    m.def("solar_radiation_wrench_b_onboard", &solar_radiation_wrench_b_onboard);
    py::enum_<prefire::SolarActivity>(m, "SolarActivity")
        .value("SolarMin", prefire::SolarActivity::SolarMin)
        .value("Moderate", prefire::SolarActivity::Moderate)
        .value("SolarMax", prefire::SolarActivity::SolarMax);
    m.def("prefire_disturbance_params",
          [](prefire::SolarActivity activity) {
              return prefire::disturbance_params(activity);
          },
          py::arg("activity") = prefire::SolarActivity::Moderate,
          "PREFIRE-like 6U five-source budget (sad_disturbance_config.h)");
    m.def("prefire_moon_position", &prefire::moon_position_i, py::arg("t"));

    // Native NRLMSISE-00 / IGRF-13 environment models.
    py::class_<ExternalEnvironmentParams>(m, "ExternalEnvironmentParams")
        .def(py::init<>())
        .def_readwrite("enabled", &ExternalEnvironmentParams::enabled)
        .def_readwrite("epoch_year", &ExternalEnvironmentParams::epoch_year)
        .def_readwrite("epoch_doy", &ExternalEnvironmentParams::epoch_doy)
        .def_readwrite("epoch_sec", &ExternalEnvironmentParams::epoch_sec)
        .def_readwrite("gmst0", &ExternalEnvironmentParams::gmst0)
        .def_readwrite("use_msis", &ExternalEnvironmentParams::use_msis)
        .def_readwrite("f107", &ExternalEnvironmentParams::f107)
        .def_readwrite("f107a", &ExternalEnvironmentParams::f107a)
        .def_readwrite("ap", &ExternalEnvironmentParams::ap)
        .def_readwrite("use_igrf", &ExternalEnvironmentParams::use_igrf)
        .def_readwrite("igrf_year", &ExternalEnvironmentParams::igrf_year)
        .def_readwrite("earth_flattening", &ExternalEnvironmentParams::earth_flattening);
    m.def("nrlmsise00_density", &nrlmsise00_density,
          py::arg("alt_km"), py::arg("g_lat_deg"), py::arg("g_lon_deg"),
          py::arg("lst_hours"), py::arg("doy"), py::arg("sec"),
          py::arg("f107a"), py::arg("f107"), py::arg("ap"),
          "NRLMSISE-00 total mass density [kg/m^3]");
    m.def("igrf13_field_ecef", &igrf13_field_ecef,
          py::arg("year"), py::arg("r_ecef"),
          "IGRF-13 field in Earth-fixed axes [T]");
    m.def("igrf13_field_i", &igrf13_field_i,
          py::arg("year"), py::arg("gmst"), py::arg("r_i"),
          "IGRF-13 field in inertial axes [T]");

#ifdef SAD_WITH_IGRF14
    // IGRF-14 reference (Fortran).  igrf14_syn returns NED + total [nT].
    py::class_<Igrf14Ned>(m, "Igrf14Ned").def(py::init<>())
        .def_readwrite("north_nt", &Igrf14Ned::north_nt)
        .def_readwrite("east_nt", &Igrf14Ned::east_nt)
        .def_readwrite("down_nt", &Igrf14Ned::down_nt)
        .def_readwrite("total_nt", &Igrf14Ned::total_nt);
    m.def("igrf14_syn",
          [](int isv, double year, int itype, double alt, double colat,
             double elong) {
              const Igrf14Ned o = igrf14_syn(isv, year, itype, alt, colat,
                                             elong);
              return py::make_tuple(o.north_nt, o.east_nt, o.down_nt,
                                    o.total_nt);
          },
          py::arg("isv") = 0, py::arg("year") = 2026.0,
          py::arg("itype") = 1, py::arg("alt") = 0.0,
          py::arg("colat") = 90.0, py::arg("elong") = 0.0,
          "IGRF-14 synthesis: NED components + total [nT]");
    m.def("igrf14_field_ecef", &igrf14_field_ecef,
          py::arg("year"), py::arg("r_ecef"),
          "IGRF-14 field in Earth-fixed axes [T]");
#endif
    m.def("external_environment_sample",
          [](const ExternalEnvironmentParams& p, double t, const Vec3& r_i) {
              DisturbanceInput u;
              u.t = t;
              u.r_i = r_i;
              const EnvironmentProvider provider =
                  make_nrlmsise_igrf_environment(p);
              provider(u);
              return py::make_tuple(u.rho, u.b_field_i);
          },
          py::arg("params"), py::arg("t"), py::arg("r_i"),
          "Evaluate the native provider once: returns (rho [kg/m^3], B [T])");

    py::class_<BankMemberBatch>(m, "BankMemberBatch").def(py::init<>())
        .def_readwrite("kind", &BankMemberBatch::kind)
        .def_readwrite("alpha", &BankMemberBatch::alpha)
        .def_readwrite("gamma", &BankMemberBatch::gamma)
        .def_readwrite("q_obs", &BankMemberBatch::q_obs)
        .def_readwrite("q_gyro", &BankMemberBatch::q_gyro)
        .def_readwrite("q_bias", &BankMemberBatch::q_bias)
        .def_readwrite("rho", &BankMemberBatch::rho)
        .def_readwrite("delta", &BankMemberBatch::delta)
        .def_readwrite("gate_sigma", &BankMemberBatch::gate_sigma)
        .def_readwrite("rate_source", &BankMemberBatch::rate_source);
    py::class_<BatchParams>(m, "BatchParams")
        .def(py::init<>())
        .def_readwrite("detumble_K", &BatchParams::detumble_K)
        .def_readwrite("detumble_P", &BatchParams::detumble_P)
        .def_readwrite("detumble_Ki", &BatchParams::detumble_Ki)
        .def_readwrite("slew_K", &BatchParams::slew_K)
        .def_readwrite("slew_P", &BatchParams::slew_P)
        .def_readwrite("slew_Ki", &BatchParams::slew_Ki)
        .def_readwrite("track_K", &BatchParams::track_K)
        .def_readwrite("track_P", &BatchParams::track_P)
        .def_readwrite("track_Ki", &BatchParams::track_Ki)
        .def_readwrite("TS", &BatchParams::TS)
        .def_readwrite("R_ORBIT", &BatchParams::R_ORBIT)
        .def_readwrite("MU", &BatchParams::MU)
        .def_readwrite("mass", &BatchParams::mass)
        .def_readwrite("inclination_deg", &BatchParams::inclination_deg)
        .def_readwrite("eccentricity", &BatchParams::eccentricity)
        .def_readwrite("raan_deg", &BatchParams::raan_deg)
        .def_readwrite("box_x", &BatchParams::box_x)
        .def_readwrite("box_y", &BatchParams::box_y)
        .def_readwrite("box_z", &BatchParams::box_z)
        .def_readwrite("inertia_xx", &BatchParams::inertia_xx)
        .def_readwrite("inertia_yy", &BatchParams::inertia_yy)
        .def_readwrite("inertia_zz", &BatchParams::inertia_zz)
        .def_readwrite("disperse", &BatchParams::disperse)
        .def_readwrite("thruster_truth", &BatchParams::thruster_truth)
        .def_readwrite("disturbance", &BatchParams::disturbance)
        .def_readwrite("cached_alloc", &BatchParams::cached_alloc)
        .def_readwrite("track_dt", &BatchParams::track_dt)
        .def_readwrite("track_duration_s", &BatchParams::track_duration_s)
        .def_readwrite("settle_substeps", &BatchParams::settle_substeps)
        .def_readwrite("track_ref_rate_max", &BatchParams::track_ref_rate_max)
        .def_readwrite("point_blend_rate", &BatchParams::point_blend_rate)
        .def_readwrite("point_hold_los", &BatchParams::point_hold_los)
        .def_readwrite("track_fine_rate", &BatchParams::track_fine_rate)
        .def_readwrite("est_torque_midpoint_rate", &BatchParams::est_torque_midpoint_rate)
        .def_readwrite("est_update_then_predict", &BatchParams::est_update_then_predict)
        .def_readwrite("st_secondary", &BatchParams::st_secondary)
        .def_readwrite("st_dropout_prob", &BatchParams::st_dropout_prob)
        .def_readwrite("st2_mount_cant_deg", &BatchParams::st2_mount_cant_deg)
        .def_readwrite("st2_mount_azim_deg", &BatchParams::st2_mount_azim_deg)
        .def_readwrite("thruster_preset", &BatchParams::thruster_preset)
        .def_readwrite("qraukf_torque_midpoint", &BatchParams::qraukf_torque_midpoint)
        .def_readwrite("qraukf_torque_scale", &BatchParams::qraukf_torque_scale)
        .def_readwrite("qraukf_torque_lead", &BatchParams::qraukf_torque_lead)
        .def_readwrite("qraukf_reset_consistent", &BatchParams::qraukf_reset_consistent)
        .def_readwrite("settle_ctrl_decim", &BatchParams::settle_ctrl_decim)
        .def_readwrite("implicit_pd", &BatchParams::implicit_pd)
        .def_readwrite("att_error_form", &BatchParams::att_error_form)
        .def_readwrite("pd_integral_limit", &BatchParams::pd_integral_limit)
        .def_readwrite("use_rw", &BatchParams::use_rw)
        .def_readwrite("rw_tau_max", &BatchParams::rw_tau_max)
        .def_readwrite("rw_momentum_max", &BatchParams::rw_momentum_max)
        .def_readwrite("feedforward_mag", &BatchParams::feedforward_mag)
        .def_readwrite("feedforward_analytic", &BatchParams::feedforward_analytic)
        .def_readwrite("track_entry_gate_deg", &BatchParams::track_entry_gate_deg)
        .def_readwrite("track_entry_hold_s", &BatchParams::track_entry_hold_s)
        .def_readwrite("track_entry_rate_tol", &BatchParams::track_entry_rate_tol)
        .def_readwrite("implicit_track_only", &BatchParams::implicit_track_only)
        .def_readwrite("tau_max", &BatchParams::tau_max)
        .def_readwrite("disp_r_m", &BatchParams::disp_r_m)
        .def_readwrite("disp_v_mps", &BatchParams::disp_v_mps)
        .def_readwrite("disp_flat", &BatchParams::disp_flat)
        .def_readwrite("use_heyoka", &BatchParams::use_heyoka)
        .def_readwrite("heyoka_tol", &BatchParams::heyoka_tol)
        .def_readwrite("heyoka_compact", &BatchParams::heyoka_compact)
        .def_readwrite("est_bank_n", &BatchParams::est_bank_n)
        .def_readwrite("bank_w_lo", &BatchParams::bank_w_lo)
        .def_readwrite("bank_w_hi", &BatchParams::bank_w_hi)
        .def_readwrite("bank_coast_enter", &BatchParams::bank_coast_enter)
        .def_readwrite("bank_coast_exit", &BatchParams::bank_coast_exit)
        .def_readwrite("bank_handover", &BatchParams::bank_handover)
        .def_readwrite("bank1", &BatchParams::bank1)
        .def_readwrite("bank2", &BatchParams::bank2)
        .def_readwrite("bank3", &BatchParams::bank3)
        .def_readwrite("star_tracker_model", &BatchParams::star_tracker_model)
        .def_readwrite("st_n_cat", &BatchParams::st_n_cat)
  .def_readwrite("st_sigma_static", &BatchParams::st_sigma_static)
  .def_readwrite("st_noise_scale", &BatchParams::st_noise_scale)
  .def_readwrite("st_perf_bias_deg", &BatchParams::st_perf_bias_deg)
  .def_readwrite("st_perf_bias2_deg", &BatchParams::st_perf_bias2_deg)
  .def_readwrite("st_perf_sigma_deg", &BatchParams::st_perf_sigma_deg)
  .def_readwrite("st_perf_bad_stars", &BatchParams::st_perf_bad_stars)
  .def_readwrite("st_perf_sigma_report", &BatchParams::st_perf_sigma_report)
  .def_readwrite("st_perf_seeds", &BatchParams::st_perf_seeds)
  .def_readwrite("st_perf_white_deg", &BatchParams::st_perf_white_deg)
  .def_readwrite("st_perf_white2_deg", &BatchParams::st_perf_white2_deg)
  .def_readwrite("st_perf_white_run_len", &BatchParams::st_perf_white_run_len)
  .def_readwrite("st_sigma_report_scale", &BatchParams::st_sigma_report_scale)
  .def_readwrite("st_streak", &BatchParams::st_streak)
  .def_readwrite("st_streak_t_exp", &BatchParams::st_streak_t_exp)
  .def_readwrite("st_streak_ifov", &BatchParams::st_streak_ifov)
  .def_readwrite("st_streak_psf_sigma_px",
                 &BatchParams::st_streak_psf_sigma_px)
  .def_readwrite("st_streak_max_px", &BatchParams::st_streak_max_px)
  .def_readwrite("ctrl_noise_sigma_deg", &BatchParams::ctrl_noise_sigma_deg)
  .def_readwrite("ctrl_rate_noise_sigma_deg_s", &BatchParams::ctrl_rate_noise_sigma_deg_s)
  .def_readwrite("ctrl_rate_delay_steps", &BatchParams::ctrl_rate_delay_steps)
  .def_readwrite("ctrl_rate_extrap_steps", &BatchParams::ctrl_rate_extrap_steps)
  .def_readwrite("ctrl_lead_ref_steps", &BatchParams::ctrl_lead_ref_steps)
  .def_readwrite("ctrl_st_common_bias", &BatchParams::ctrl_st_common_bias)
  .def_readwrite("ctrl_st_common_bias_epoch_s", &BatchParams::ctrl_st_common_bias_epoch_s)
  .def_readwrite("ctrl_st_common_bias_second", &BatchParams::ctrl_st_common_bias_second)
  .def_readwrite("ctrl_st_common_bias_second_epoch_s", &BatchParams::ctrl_st_common_bias_second_epoch_s)
  .def_readwrite("ctrl_est_shift_steps", &BatchParams::ctrl_est_shift_steps)
  .def_readwrite("st_bias_max", &BatchParams::st_bias_max)
  .def_readwrite("st_mount_cant_deg", &BatchParams::st_mount_cant_deg)
        .def_readwrite("st_mount_azim_deg", &BatchParams::st_mount_azim_deg)
        .def_readwrite("imu_model", &BatchParams::imu_model)
  .def_readwrite("imu_noise_scale", &BatchParams::imu_noise_scale)
  .def_readwrite("point_mode", &BatchParams::point_mode)
  .def_readwrite("earth_pointing_zenith", &BatchParams::earth_pointing_zenith)
  .def_readwrite("earth_target_lon_deg", &BatchParams::earth_target_lon_deg)
  .def_readwrite("earth_target_lat_deg", &BatchParams::earth_target_lat_deg)
  .def_readwrite("point_cone_deg", &BatchParams::point_cone_deg)
  .def_readwrite("point_ground_cone_deg", &BatchParams::point_ground_cone_deg)
        .def_readwrite("point_error_mode", &BatchParams::point_error_mode)
        .def_readwrite("ground_outer_gain", &BatchParams::ground_outer_gain)
        .def_readwrite("ground_prediction_s", &BatchParams::ground_prediction_s)
        .def_readwrite("ground_pass2_weight", &BatchParams::ground_pass2_weight)
        .def_readwrite("ground_requirement_m", &BatchParams::ground_requirement_m)
  .def_readwrite("cascade_outer_K", &BatchParams::cascade_outer_K)
  .def_readwrite("cascade_outer_P", &BatchParams::cascade_outer_P)
  .def_readwrite("cascade_outer_Ki", &BatchParams::cascade_outer_Ki)
  .def_readwrite("point_axis_kpi", &BatchParams::point_axis_kpi)
  .def_readwrite("point_axis_floor_deg", &BatchParams::point_axis_floor_deg)
        .def_readwrite("initial_body_rate", &BatchParams::initial_body_rate)
        .def_readwrite("intercept_horizon_s", &BatchParams::intercept_horizon_s)
        .def_readwrite("intercept_capture_m", &BatchParams::intercept_capture_m)
        .def_readwrite("intercept_low_horizon_s", &BatchParams::intercept_low_horizon_s)
        .def_readwrite("intercept_low_capture_m", &BatchParams::intercept_low_capture_m)
        .def_readwrite("intercept_torque_fraction", &BatchParams::intercept_torque_fraction)
        .def_readwrite("lab10_detumble", &BatchParams::lab10_detumble)
        .def_readwrite("lab10_pointing", &BatchParams::lab10_pointing)
  .def_readwrite("point_controller", &BatchParams::point_controller)
  .def_readwrite("point_task_lambda", &BatchParams::point_task_lambda)
  .def_readwrite("point_task_floor_deg", &BatchParams::point_task_floor_deg)
  .def_readwrite("point_task_kp_cross", &BatchParams::point_task_kp_cross)
  .def_readwrite("point_task_kp_inplane", &BatchParams::point_task_kp_inplane)
  .def_readwrite("point_task_kd_cross", &BatchParams::point_task_kd_cross)
  .def_readwrite("point_task_kd_inplane", &BatchParams::point_task_kd_inplane)
  .def_readwrite("point_task_ki_cross", &BatchParams::point_task_ki_cross)
  .def_readwrite("point_task_ki_inplane", &BatchParams::point_task_ki_inplane)
  .def_readwrite("point_controller_v2", &BatchParams::point_controller_v2)
  .def_readwrite("point_los_gain_cross", &BatchParams::point_los_gain_cross)
  .def_readwrite("point_los_gain_inplane", &BatchParams::point_los_gain_inplane)
  .def_readwrite("identity_attitude", &BatchParams::identity_attitude)
  .def_readwrite("point_hold_nadir", &BatchParams::point_hold_nadir)
  .def_readwrite("point_lead_s", &BatchParams::point_lead_s)
  .def_readwrite("point_lead2_s", &BatchParams::point_lead2_s)
  .def_readwrite("point_blend_settle_s", &BatchParams::point_blend_settle_s)
  .def_readwrite("point_roll_avoid", &BatchParams::point_roll_avoid)
  .def_readwrite("est_reset_t_s", &BatchParams::est_reset_t_s)
  .def_readwrite("point_roll_max_deg", &BatchParams::point_roll_max_deg)
  .def_readwrite("point_roll_rate_deg_s", &BatchParams::point_roll_rate_deg_s)
  .def_readwrite("point_roll_margin_deg", &BatchParams::point_roll_margin_deg)
  .def_readwrite("point_roll_release_deg_s", &BatchParams::point_roll_release_deg_s)
  .def_readwrite("point_roll_n", &BatchParams::point_roll_n)
  .def_readwrite("point_roll_dwell_s", &BatchParams::point_roll_dwell_s)
        .def_readwrite("record_history", &BatchParams::record_history)
        .def_readwrite("record_torque_diag", &BatchParams::record_torque_diag)
        .def_readwrite("record_filter_diag", &BatchParams::record_filter_diag)
        .def_readwrite("external_environment", &BatchParams::external_environment)
        .def_readwrite("history_run", &BatchParams::history_run)
        .def_readwrite("run_offset", &BatchParams::run_offset)
        .def_readwrite("thruster_mode", &BatchParams::thruster_mode)
  .def_readwrite("phase_semimajor_offset_m", &BatchParams::phase_semimajor_offset_m)
  .def_readwrite("phase_start_s", &BatchParams::phase_start_s)
  .def_readwrite("phase_end_s", &BatchParams::phase_end_s)
        .def_readwrite("orbit_hold", &BatchParams::orbit_hold)
        .def_readwrite("orbit_hold_deadband_m", &BatchParams::orbit_hold_deadband_m)
        .def_readwrite("orbit_hold_a_deadband_m", &BatchParams::orbit_hold_a_deadband_m)
        .def_readwrite("orbit_hold_k_a", &BatchParams::orbit_hold_k_a)
        .def_readwrite("orbit_hold_k_x", &BatchParams::orbit_hold_k_x)
        .def_readwrite("orbit_hold_k_xd", &BatchParams::orbit_hold_k_xd)
        .def_readwrite("orbit_hold_max_accel", &BatchParams::orbit_hold_max_accel)
        .def_readwrite("att_ukf", &BatchParams::att_ukf)
        .def_readwrite("est_track_only", &BatchParams::est_track_only)
        .def_readwrite("ctrl_use_est", &BatchParams::ctrl_use_est)
        .def_readwrite("ctrl_predict", &BatchParams::ctrl_predict)
        .def_readwrite("ctrl_predict_true_rate", &BatchParams::ctrl_predict_true_rate)
        .def_readwrite("ctrl_predict_truth", &BatchParams::ctrl_predict_truth)
  .def_readwrite("est_primary_sigma_scale", &BatchParams::est_primary_sigma_scale)
  .def_readwrite("est_command_midpoint", &BatchParams::est_command_midpoint)
        .def_readwrite("inertia_coast_start_s", &BatchParams::inertia_coast_start_s)
        .def_readwrite("est_command_torque_gain", &BatchParams::est_command_torque_gain)
        .def_readwrite("est_command_torque_gain_epoch_s", &BatchParams::est_command_torque_gain_epoch_s)
        .def_readwrite("est_disturbance_observer_tau_s", &BatchParams::est_disturbance_observer_tau_s)
        .def_readwrite("est_disturbance_observer_epoch_s", &BatchParams::est_disturbance_observer_epoch_s)
        .def_readwrite("est_disturbance_observer_rate", &BatchParams::est_disturbance_observer_rate)
        .def_readwrite("est_disturbance_observer_attitude", &BatchParams::est_disturbance_observer_attitude)
        .def_readwrite("est_rigid_body_midpoint", &BatchParams::est_rigid_body_midpoint)
        .def_readwrite("ctrl_disturbance_rejection", &BatchParams::ctrl_disturbance_rejection)
        .def_readwrite("diagnostic_truth_net_torque", &BatchParams::diagnostic_truth_net_torque)
        .def_readwrite("ctrl_disturbance_rejection_gain", &BatchParams::ctrl_disturbance_rejection_gain)
        .def_readwrite("ctrl_use_est_rate", &BatchParams::ctrl_use_est_rate)
        .def_readwrite("ctrl_attitude_window_s", &BatchParams::ctrl_attitude_window_s)
        .def_readwrite("ctrl_attitude_tracker_fit", &BatchParams::ctrl_attitude_tracker_fit)
        .def_readwrite("tracker_fit_pair_sigma_arcsec", &BatchParams::tracker_fit_pair_sigma_arcsec)
        .def_readwrite("tracker_fit_drift_sigma_arcsec_s", &BatchParams::tracker_fit_drift_sigma_arcsec_s)
        .def_readwrite("ctrl_attitude_window_rate", &BatchParams::ctrl_attitude_window_rate)
        .def_readwrite("ctrl_attitude_window_linear", &BatchParams::ctrl_attitude_window_linear)
        .def_readwrite("ctrl_transport_rate_tau_s", &BatchParams::ctrl_transport_rate_tau_s)
        .def_readwrite("ctrl_attitude_weight_tau_s", &BatchParams::ctrl_attitude_weight_tau_s)
        .def_readwrite("ctrl_use_imu_rate", &BatchParams::ctrl_use_imu_rate)
        .def_readwrite("ctrl_delay", &BatchParams::ctrl_delay)
        .def_readwrite("lqg_ordering", &BatchParams::lqg_ordering)
        .def_readwrite("est_decimate", &BatchParams::est_decimate)
        .def_readwrite("est_ideal_rate", &BatchParams::est_ideal_rate)
        .def_readwrite("est_variant", &BatchParams::est_variant)
        .def_readwrite("est_qraukf", &BatchParams::est_qraukf)
        .def_readwrite("online_tune", &BatchParams::online_tune)
        .def_readwrite("online_horizon", &BatchParams::online_horizon)
        .def_readwrite("online_min_updates", &BatchParams::online_min_updates)
        .def_readwrite("online_nis_window", &BatchParams::online_nis_window)
        .def_readwrite("online_nis_gate", &BatchParams::online_nis_gate)
        .def_readwrite("qraukf_alpha", &BatchParams::qraukf_alpha)
        .def_readwrite("qraukf_beta", &BatchParams::qraukf_beta)
        .def_readwrite("qraukf_kappa", &BatchParams::qraukf_kappa)
        .def_readwrite("qraukf_gamma", &BatchParams::qraukf_gamma)
        .def_readwrite("qraukf_q_obs", &BatchParams::qraukf_q_obs)
        .def_readwrite("qraukf_q_gyro", &BatchParams::qraukf_q_gyro)
        .def_readwrite("qraukf_q_bias", &BatchParams::qraukf_q_bias)
        .def_readwrite("qraukf_q_st", &BatchParams::qraukf_q_st)
        .def_readwrite("qraukf_p0_att", &BatchParams::qraukf_p0_att)
        .def_readwrite("qraukf_p0_st", &BatchParams::qraukf_p0_st)
        .def_readwrite("qraukf_n_st_heads", &BatchParams::qraukf_n_st_heads)
        .def_readwrite("qraukf_p0_bias", &BatchParams::qraukf_p0_bias)
        .def_readwrite("qraukf_gate_sigma", &BatchParams::qraukf_gate_sigma)
        .def_readwrite("qraukf_gate_bias_sigma", &BatchParams::qraukf_gate_bias_sigma)
        .def_readwrite("qraukf_huber_delta", &BatchParams::qraukf_huber_delta)
        .def_readwrite("qraukf_rho", &BatchParams::qraukf_rho)
        .def_readwrite("qraukf_tangent_predict", &BatchParams::qraukf_tangent_predict)
        .def_readwrite("qraukf_skip_zero_predict", &BatchParams::qraukf_skip_zero_predict)
        .def_readwrite("qraukf_adapt", &BatchParams::qraukf_adapt)
        .def_readwrite("qraukf_adapt_freeze", &BatchParams::qraukf_adapt_freeze)
        .def_readwrite("qraukf_seed_truth_t_s", &BatchParams::qraukf_seed_truth_t_s)
  .def_readwrite("qraukf_seed_truth_t2_s", &BatchParams::qraukf_seed_truth_t2_s)
        .def_readwrite("qraukf_disable_gauge", &BatchParams::qraukf_disable_gauge)
        .def_readwrite("maneuver_t0_s", &BatchParams::maneuver_t0_s)
        .def_readwrite("maneuver_t2_s", &BatchParams::maneuver_t2_s)
  .def_readwrite("maneuver_starts_s", &BatchParams::maneuver_starts_s)
  .def_readwrite("common_bias_update_epochs_s", &BatchParams::common_bias_update_epochs_s)
  .def_readwrite("common_bias_updates", &BatchParams::common_bias_updates)
        .def_readwrite("maneuver_hold_s", &BatchParams::maneuver_hold_s)
        .def_readwrite("maneuver_slew_s", &BatchParams::maneuver_slew_s)
  .def_readwrite("maneuver_axes", &BatchParams::maneuver_axes)
        .def_readwrite("maneuver_angle_deg", &BatchParams::maneuver_angle_deg)
        .def_readwrite("qraukf_jae_fault_detect", &BatchParams::qraukf_jae_fault_detect)
        .def_readwrite("qraukf_jae_chi2_threshold", &BatchParams::qraukf_jae_chi2_threshold)
        .def_readwrite("qraukf_p0_rate", &BatchParams::qraukf_p0_rate)
        .def_readwrite("qraukf_q_rate", &BatchParams::qraukf_q_rate)
        .def_readwrite("qraukf_q_att", &BatchParams::qraukf_q_att)
        .def_readwrite("qraukf_r_rate", &BatchParams::qraukf_r_rate)
        .def_readwrite("qraukf_disturbance_feedforward", &BatchParams::qraukf_disturbance_feedforward)
        .def_readwrite("qraukf_inertia_error_pct", &BatchParams::qraukf_inertia_error_pct)
        .def_readwrite("ukf_alpha", &BatchParams::ukf_alpha)
        .def_readwrite("ukf_beta", &BatchParams::ukf_beta)
        .def_readwrite("ukf_kappa", &BatchParams::ukf_kappa)
        .def_readwrite("ukf_gamma", &BatchParams::ukf_gamma)
        .def_readwrite("ukf_q_obs", &BatchParams::ukf_q_obs)
        .def_readwrite("ukf_q_gyro", &BatchParams::ukf_q_gyro)
        .def_readwrite("ukf_q_bias", &BatchParams::ukf_q_bias)
        .def_readwrite("ukf_p0_att", &BatchParams::ukf_p0_att)
        .def_readwrite("ukf_p0_bias", &BatchParams::ukf_p0_bias)
        .def_readwrite("ukf_gate_sigma", &BatchParams::ukf_gate_sigma)
        .def_readwrite("ukf_p0_rate", &BatchParams::ukf_p0_rate)
        .def_readwrite("ukf_q_rate", &BatchParams::ukf_q_rate)
        .def_readwrite("ukf_q_att", &BatchParams::ukf_q_att)
        .def_readwrite("ukf_r_rate", &BatchParams::ukf_r_rate)
        .def_readwrite("track_embedded", &BatchParams::track_embedded)
        .def_readwrite("track_sample_dt", &BatchParams::track_sample_dt)
        .def_readwrite("timing", &BatchParams::timing);
    m.def("prefire_batch_params", &prefire_batch_params,
          "PREFIRE-like 6U batch preset; parameters live in sad_disturbance_config.h");
    m.def("complete_batch_params", &complete_batch_params,
          "Complete 6U batch preset: all five disturbances active, NRLMSISE-00/JB2008 "
          "density reference and IGRF-13 magnetic-field reference.");
    m.def("heyoka_available", &heyoka_available);

    // The Monte-Carlo dispersion ensemble.  Exposed so that every Monte Carlo
    // in the project (the batch, the diagnostics, the Simulink MC driver)
    // draws the same ensemble from the same implementation.
    py::class_<DispersionParams>(m, "DispersionParams")
        .def(py::init<>())
        .def_readwrite("disp_r_m", &DispersionParams::disp_r_m)
        .def_readwrite("disp_v_mps", &DispersionParams::disp_v_mps)
        .def_readwrite("mass_sigma", &DispersionParams::mass_sigma)
        .def_readwrite("inertia_sigma", &DispersionParams::inertia_sigma)
        .def_readwrite("tmax_sigma", &DispersionParams::tmax_sigma)
        .def_readwrite("st_sigma", &DispersionParams::st_sigma)
        .def_readwrite("att_sigma", &DispersionParams::att_sigma)
        .def_readwrite("tip_sigma", &DispersionParams::tip_sigma)
        .def_readwrite("flat", &DispersionParams::flat)
        .def_readwrite("seed", &DispersionParams::seed);

    m.def("dispersion_draw", [](const DispersionParams &p, int run,
                                const Eigen::Vector3d &nominal_r0,
                                const Eigen::Vector3d &nominal_v0,
                                const Eigen::Vector4d &nominal_q0,
                                const Eigen::Vector3d &nominal_w0,
                                int n_thr) {
        DispersionDraw d;
        dispersion_draw(p, run, nominal_r0.data(), nominal_v0.data(),
                        nominal_q0.data(), nominal_w0.data(), n_thr, d);
        py::dict out;
        out["mass"] = d.mass;
        out["st_sigma_mult"] = d.st_sigma_mult;
        out["inertia"] = std::vector<double>(d.inertia, d.inertia + 3);
        out["tmax"] = std::vector<double>(d.tmax, d.tmax + 12);
        out["att_err"] = std::vector<double>(d.att_err, d.att_err + 3);
        out["tip"] = std::vector<double>(d.tip, d.tip + 3);
        out["r0"] = std::vector<double>(d.r0, d.r0 + 3);
        out["v0"] = std::vector<double>(d.v0, d.v0 + 3);
        out["q0"] = std::vector<double>(d.q0, d.q0 + 4);
        out["w0"] = std::vector<double>(d.w0, d.w0 + 3);
        return out;
    }, py::arg("params"), py::arg("run"), py::arg("nominal_r0"),
       py::arg("nominal_v0"), py::arg("nominal_q0"), py::arg("nominal_w0"),
       py::arg("n_thr") = 12);

    // The production preset: the star-tracker + IMU filter as compiled into the
    // kernel, the Simulink blocks and core/config.py.  Exposed so a test can
    // pin all three to results_opt/est_result_imu.json (EST-001 section 8.1a).
    m.def("default_ukf_params", []() {
        const ScenarioSpec s = default_scenario();
        py::dict d;
        d["enabled"]  = s.att_ukf.enabled;
        d["alpha"]    = s.att_ukf.alpha;
        d["beta"]     = s.att_ukf.beta;
        d["kappa"]    = s.att_ukf.kappa;
        d["gamma"]    = s.att_ukf.gamma;
        d["q_obs"]    = s.att_ukf.q_obs;
        d["q_gyro"]   = s.att_ukf.q_gyro;
        d["q_bias"]   = s.att_ukf.q_bias;
        d["p0_att"]   = s.att_ukf.p0_att;
        d["p0_bias"]  = s.att_ukf.p0_bias;
        d["gate_sigma"]      = s.att_ukf.gate_sigma;
        d["gate_bias_sigma"] = s.att_ukf.gate_bias_sigma;
        d["rate_source"]     = static_cast<int>(s.att_ukf.rate_source);
        return d;
    });

    m.def("default_qraukf_params", []() {
        const ScenarioSpec s = default_scenario();
        py::dict d;
        d["enabled"]  = s.qraukf.enabled;
        d["alpha"]    = s.qraukf.alpha;
        d["beta"]     = s.qraukf.beta;
        d["kappa"]    = s.qraukf.kappa;
        d["gamma"]    = s.qraukf.gamma;
        d["q_obs"]    = s.qraukf.q_obs;
        d["q_gyro"]   = s.qraukf.q_gyro;
        d["q_bias"]   = s.qraukf.q_bias;
        d["q_st"]     = s.qraukf.q_st;
        d["p0_att"]   = s.qraukf.p0_att;
        d["p0_bias"]  = s.qraukf.p0_bias;
        d["p0_st"]    = s.qraukf.p0_st;
        d["gate_sigma"]      = s.qraukf.gate_sigma;
        d["gate_bias_sigma"] = s.qraukf.gate_bias_sigma;
        d["huber_delta"]     = s.qraukf.huber_delta;
        d["rho"]             = s.qraukf.rho;
        d["adapt"]           = s.qraukf.adapt;
        d["rate_source"]     = static_cast<int>(s.qraukf.rate_source);
        d["disturbance_feedforward"] = s.qraukf.disturbance_feedforward;
        d["inertia_error_pct"]       = s.qraukf.inertia_error_pct;
        return d;
    });

    m.def("run_mission_batch",
          [](int N, unsigned seed, const BatchParams &bp, py::object hook_obj,
             py::object env_obj, const std::vector<double>& calibration_epochs,
             py::object calibration_obj, bool optical_history_only) {
        BatchResult out;
        const auto array_copy = [](const std::vector<double>& values) {
            py::array_t<double> array(values.size());
            if (!values.empty())
                std::memcpy(array.mutable_data(), values.data(), values.size() * sizeof(double));
            return array;
        };
        CalibrationHook calibration;
        if (!calibration_obj.is_none()) {
            if (!bp.record_history || !env_obj.is_none())
                throw py::value_error("calibration requires recorded history and the native environment");
            double previous = 0.0;
            for (double epoch : calibration_epochs) {
                if (!std::isfinite(epoch) || epoch <= previous)
                    throw py::value_error("calibration epochs must be finite, positive and increasing");
                previous = epoch;
            }
            calibration = [&](std::size_t index, SingleRun& sim) {
                py::gil_scoped_acquire gil;
                py::dict history;
                history["hist_t"] = array_copy(sim.hist_t());
                history["hist_omega_imu"] = array_copy(sim.hist_omega_imu());
                history["hist_q1"] = array_copy(sim.hist_q1());
                history["hist_q2"] = array_copy(sim.hist_q2());
                history["hist_tau_cmd"] = array_copy(sim.hist_tau_cmd());
                history["hist_nis"] = array_copy(sim.hist_nis());
                py::object bias = calibration_obj(index, history);
                if (py::isinstance<py::dict>(bias)) {
                    const auto model = bias.cast<py::dict>();
                    const auto inertia = model["inertia"].cast<Vec3>();
                    const auto gain = model["torque_gain"].cast<Vec3>();
                    if (!inertia.allFinite() || inertia.minCoeff() <= 0.0 ||
                        !gain.allFinite() || gain.minCoeff() <= 0.0)
                        throw py::value_error("calibrated inertia and torque gain must be finite and positive");
                    Vec3 lag = Vec3::Zero(), deadband = Vec3::Zero();
                    if (model.contains("lag_s")) lag = model["lag_s"].cast<Vec3>();
                    if (model.contains("deadband_nm")) deadband = model["deadband_nm"].cast<Vec3>();
                    if (!lag.allFinite() || lag.minCoeff() < 0.0 ||
                        !deadband.allFinite() || deadband.minCoeff() < 0.0)
                        throw py::value_error("command model lag and deadband must be finite and nonnegative");
                    sim.apply_command_model_calibration(inertia, gain, lag, deadband);
                    if (model.contains("head_mount_biases")) {
                        const auto heads = model["head_mount_biases"].cast<std::array<Vec3,2>>();
                        if (!heads[0].allFinite() || !heads[1].allFinite())
                            throw py::value_error("head mounting corrections must be finite");
                        sim.apply_head_mount_calibration(heads[0], heads[1]);
                    }
                    bias = model["mount_bias"];
                }
                if (!bias.is_none()) {
                    auto value = bias.cast<Vec3>();
                    if (!value.allFinite()) throw py::value_error("calibration bias must be finite");
                    sim.apply_common_bias_calibration(value);
                }
            };
        }

        // QRAUKF-002: the on-line tuning hook.  The GIL is released for the
        // bulk of the batch and re-acquired only at the horizon boundaries,
        // which are a handful per mission.
        py::function hook;
        TunerHook cpp_hook;
        if (!hook_obj.is_none()) {
            hook = hook_obj.cast<py::function>();
            cpp_hook = [&hook](int run, double t,
                               const std::vector<double> &rows,
                               const QraUkfParams &cur) {
                py::gil_scoped_acquire gil;
                const py::ssize_t n = static_cast<py::ssize_t>(rows.size() / 13);
                py::array_t<double> arr({n, static_cast<py::ssize_t>(13)});
                if (rows.size()) std::memcpy(arr.mutable_data(), rows.data(),
                                             rows.size() * sizeof(double));
                py::object pobj = py::cast(cur);
                py::object res = hook(run, t, arr, pobj);
                return res.cast<QraUkfParams>();
            };
        }

        // Live environment provider:
        //     env(t, r_i, v_i) -> (rho, b_field_i[, solar_flux[, eclipse]])
        // Any entry may be None to keep the built-in fallback, and the
        // callable may instead return a DisturbanceInput.  Intended for
        // model-fidelity runs (NRLMSISE-00/JB2008 density, IGRF-13 field),
        // not for 1000-case sweeps: the Python callable is invoked once per
        // control interval.
        EnvironmentProvider env;
        if (!env_obj.is_none()) {
            py::function env_fn = env_obj.cast<py::function>();
            env = [env_fn](DisturbanceInput &io) {
                py::gil_scoped_acquire gil;
                py::object res = env_fn(io.t, io.r_i, io.v_i);
                if (res.is_none()) return;
                if (py::isinstance<DisturbanceInput>(res)) {
                    const DisturbanceInput u = res.cast<DisturbanceInput>();
                    if (u.rho > 0.0) io.rho = u.rho;
                    if (!u.b_field_i.isZero()) io.b_field_i = u.b_field_i;
                    if (u.solar_flux > 0.0) io.solar_flux = u.solar_flux;
                    io.eclipse = u.eclipse;
                    return;
                }
                if (!py::isinstance<py::tuple>(res) &&
                    !py::isinstance<py::list>(res)) {
                    throw py::type_error(
                        "environment provider must return None, a 2..4-tuple "
                        "(rho, b_field_i[, solar_flux[, eclipse]]) or a "
                        "DisturbanceInput");
                }
                const py::sequence seq = res.cast<py::sequence>();
                const py::ssize_t n = static_cast<py::ssize_t>(seq.size());
                if (n < 2 || n > 4) {
                    throw py::value_error(
                        "environment provider tuple must have 2 to 4 entries");
                }
                if (!seq[0].is_none()) io.rho = seq[0].cast<double>();
                if (!seq[1].is_none()) io.b_field_i = seq[1].cast<Vec3>();
                if (n > 2 && !seq[2].is_none())
                    io.solar_flux = seq[2].cast<double>();
                if (n > 3 && !seq[3].is_none())
                    io.eclipse = seq[3].cast<bool>();
            };
        }

        if (env_obj.is_none()) {
            py::gil_scoped_release release;
            run_mission_batch(N, seed, bp, out, cpp_hook, EnvironmentProvider{},
                              calibration_epochs, calibration);
        } else {
            // Keep the GIL: the provider is copied into every SingleRun and
            // destroyed inside the batch, and destroying a py::function
            // without the GIL is unsafe.  The callback needs it at every step
            // anyway, so a Python provider serialises the batch.
            if (cpp_hook) run_mission_batch(N, seed, bp, out, cpp_hook, env);
            else          run_mission_batch(N, seed, bp, out, env);
        }
        py::dict d;
        if (optical_history_only) {
            d["failed"] = out.failed;
            d["reached_track"] = out.reached_track;
            d["hist_t"] = array_copy(out.hist_t);
            d["hist_r"] = array_copy(out.hist_r);
            d["hist_q"] = array_copy(out.hist_q);
            d["hist_point_vis"] = array_copy(out.hist_point_vis);
            return d;
        }
        d["final_rate"] = out.final_rate;
        d["fuel_used"] = out.fuel_used;
        d["detumble_settle"] = out.detumble_settle;
        d["slew_settle"] = out.slew_settle;
        d["orbit_err"] = out.orbit_err;
        d["box_max"] = out.box_max;
        d["track_ang_mean"] = out.track_ang_mean;
        d["track_ang_max"] = out.track_ang_max;
        d["point_ang_rms"] = out.point_ang_rms;
        d["point_raw_rms_deg"] = out.point_raw_rms_deg;
        d["point_raw_max_deg"] = out.point_raw_max_deg;
        d["point_ground_rms_m"] = out.point_ground_rms_m;
        d["point_ground_mean_m"] = out.point_ground_mean_m;
        d["point_ground_max_m"] = out.point_ground_max_m;
        d["point_ground_p50_m"] = out.point_ground_p50_m;
        d["point_ground_p68_m"] = out.point_ground_p68_m;
        d["point_ground_p95_m"] = out.point_ground_p95_m;
        d["ground_pass_r95_m"] = out.ground_pass_r95_m;
        d["ground_pass_coverage"] = out.ground_pass_coverage;
        d["ground_pass_visible"] = out.ground_pass_visible;
        d["point_axis_cross_p50_m"] = out.point_axis_cross_p50_m;
        d["point_axis_cross_p95_m"] = out.point_axis_cross_p95_m;
        d["point_axis_inplane_p50_m"] = out.point_axis_inplane_p50_m;
        d["point_axis_inplane_p95_m"] = out.point_axis_inplane_p95_m;

        d["point_ang_mean"] = out.point_ang_mean;
        d["point_ang_max"] = out.point_ang_max;
        d["point_cone_rms"] = out.point_cone_rms;
        d["point_cone_max"] = out.point_cone_max;
        d["point_cone_frac"] = out.point_cone_frac;
        d["point_visible_frac"] = out.point_visible_frac;
        d["track_gate_open"] = out.track_gate_open;
        d["track_gate_count"] = out.track_gate_count;
        d["track_gate_ang_max"] = out.track_gate_ang_max;
        d["est_att_rms"] = out.est_att_rms;
        d["est_att_max"] = out.est_att_max;
        d["est_att_rms_track"] = out.est_att_rms_track;
        d["est_att_rms_settle"] = out.est_att_rms_settle;
        d["est_att_rms_detumble"] = out.est_att_rms_detumble;
        d["est_att_rms_slew"] = out.est_att_rms_slew;
        d["est_att_rms_obs"] = out.est_att_rms_obs;
        d["est_att_rms_quiet"] = out.est_att_rms_quiet;

        d["est_att_rms_coast"] = out.est_att_rms_coast;
        d["est_t_first_fix"] = out.est_t_first_fix;
        d["est_t_max"] = out.est_t_max;
        d["st_meas_rms"] = out.st_meas_rms;
        d["st_meas_max"] = out.st_meas_max;
        d["st_meas_rms_band"] = out.st_meas_rms_band;
        d["st_meas_max_band"] = out.st_meas_max_band;
        d["ctrl_accel_rms_settle_deg_s2"] = out.ctrl_accel_rms_settle_deg_s2;
        d["ctrl_accel_rms_track_deg_s2"] = out.ctrl_accel_rms_track_deg_s2;
        d["ctrl_accel_max_settle_deg_s2"] = out.ctrl_accel_max_settle_deg_s2;
        d["ctrl_accel_max_track_deg_s2"] = out.ctrl_accel_max_track_deg_s2;
        d["ctrl_rate_max_settle_deg_s"] = out.ctrl_rate_max_settle_deg_s;
        d["ctrl_rate_max_track_deg_s"] = out.ctrl_rate_max_track_deg_s;
        d["thr_fire_frac_settle"] = out.thr_fire_frac_settle;
        d["thr_fire_frac_track"] = out.thr_fire_frac_track;
        d["thr_switch_per_s_settle"] = out.thr_switch_per_s_settle;
        d["thr_switch_per_s_track"] = out.thr_switch_per_s_track;
        d["ctrl_jerk_rms_settle_deg_s3"] = out.ctrl_jerk_rms_settle_deg_s3;
        d["ctrl_jerk_rms_track_deg_s3"] = out.ctrl_jerk_rms_track_deg_s3;
        d["settle_blind_frac"] = out.settle_blind_frac;
        d["st_max_outage_s"] = out.st_max_outage_s;
        d["st_frames_total"] = out.st_frames_total;
        d["st_frames_valid"] = out.st_frames_valid;
        d["st_bad_rate"] = out.st_bad_rate;
        d["st_bad_stars"] = out.st_bad_stars;
        d["st_bad_sun"] = out.st_bad_sun;
        d["st_bad_earth"] = out.st_bad_earth;
        d["st_unacquired"] = out.st_unacquired;
        d["st_dropout"] = out.st_dropout;
        d["st_failed"] = out.st_failed;



        d["est_att_max_detumble"] = out.est_att_max_detumble;
        d["est_att_max_slew"] = out.est_att_max_slew;
        d["est_att_max_track"] = out.est_att_max_track;
        d["est_bias_rms"] = out.est_bias_rms;
        d["est_st_bias_hat"] = out.est_st_bias_hat;
        d["est_st_bias2_hat"] = out.est_st_bias2_hat;
        d["est_st_bias_drawn"] = out.est_st_bias_drawn;
        d["est_st_bias2_drawn"] = out.est_st_bias2_drawn;
        d["est_st_bias_err_rms"] = out.est_st_bias_err_rms;
        d["est_st_bias2_err_rms"] = out.est_st_bias2_err_rms;
        d["est_st_bias_diff_err_rms"] = out.est_st_bias_diff_err_rms;
        d["est_nis_diff_per_dof"] = out.est_nis_diff_per_dof;
        d["est_nis_common_per_dof"] = out.est_nis_common_per_dof;
        d["st_geom_frac"] = out.st_geom_frac;
        d["st_streak_px"] = out.st_streak_px;
        d["st_sig_geom"] = out.st_sig_geom;
        d["st_n_st"] = out.st_n_st;
        d["bank_rms"] = out.bank_rms;
        d["bank_max"] = out.bank_max;
        d["bank_pub"] = out.bank_pub;
        d["est_nis_mean"] = out.est_nis_mean;
        d["est_nis_track_mean"] = out.est_nis_track_mean;
        d["est_nis_cover95"] = out.est_nis_cover95;
        d["est_nees_mean"] = out.est_nees_mean;
        d["est_nees_track_mean"] = out.est_nees_track_mean;
        d["est_nees_cover95"] = out.est_nees_cover95;
        d["est_nees_att_mean"] = out.est_nees_att_mean;
        d["est_nees_att_track_mean"] = out.est_nees_att_track_mean;
        d["est_nees_att_cover95"] = out.est_nees_att_cover95;
        d["jae_faults"] = out.jae_faults;
        d["reached_track"] = out.reached_track;
        d["failed"] = out.failed;
        // optional full trajectory history (first run)
        if (out.has_history) {
            d["has_history"] = true;
            d["hist_t"] = out.hist_t;
            d["hist_r"] = out.hist_r;
            d["hist_v"] = out.hist_v;
            d["hist_q"] = out.hist_q;
            d["hist_w"] = out.hist_w;
            d["hist_omega_imu"] = out.hist_omega_imu;
            d["hist_thr"] = out.hist_thr;
            d["hist_n_thr"] = out.hist_n_thr;
            d["hist_qhat"] = out.hist_qhat;
            d["hist_tau_cmd"] = out.hist_tau_cmd;
            if (bp.record_torque_diag) {
                d["hist_actuator_tau"] = array_copy(out.hist_actuator_tau);
                d["hist_model_tau"] = array_copy(out.hist_model_tau);
                d["hist_net_tau"] = array_copy(out.hist_net_tau);
                d["hist_feedback_rate"] = array_copy(out.hist_feedback_rate);
                d["hist_feedback_q"] = array_copy(out.hist_feedback_q);
                d["hist_window_raw_q"] = array_copy(out.hist_window_raw_q);
                d["hist_window_samples"] = array_copy(out.hist_window_samples);
                d["hist_window_gyro_q"] = array_copy(out.hist_window_gyro_q);
                d["plant_inertia_diag"] = out.plant_inertia_diag;
            }
            d["hist_bias_hat"] = out.hist_bias_hat;
            d["hist_st_bias_hat"] = out.hist_st_bias_hat;
            if (bp.record_filter_diag) {
                d["hist_filt_t"] = out.hist_filt_t;
                d["hist_filt_innov"] = out.hist_filt_innov;
                d["hist_filt_innov2"] = out.hist_filt_innov2;
                d["hist_filt_r"] = out.hist_filt_r;
                d["hist_filt_S"] = out.hist_filt_S;
                d["hist_filt_S_full"] = out.hist_filt_S_full;
                d["hist_filt_nz"] = out.hist_filt_nz;
                d["hist_filt_heads"] = out.hist_filt_heads;
                d["hist_filt_st_bias"] = out.hist_filt_st_bias;
                d["hist_filt_qpred"] = out.hist_filt_qpred;
            }
            d["hist_est_valid"] = out.hist_est_valid;
            d["hist_est_err_deg"] = out.hist_est_err_deg;
            d["hist_st_err_deg"] = out.hist_st_err_deg;
            d["hist_st_diff_err_deg"] = out.hist_st_diff_err_deg;
            d["hist_st_err1_deg"] = out.hist_st_err1_deg;
            d["hist_st_err2_deg"] = out.hist_st_err2_deg;
            d["hist_q1"] = out.hist_q1;
            d["hist_q2"] = out.hist_q2;
            d["hist_q_frame"] = out.hist_q_frame;
            d["hist_qhat_frame"] = out.hist_qhat_frame;
            d["hist_st_avg_err_deg"] = out.hist_st_avg_err_deg;
            d["hist_st_valid"] = out.hist_st_valid;
            d["hist_st_err_vec"] = out.hist_st_err_vec;
            d["hist_st_frame_err"] = out.hist_st_frame_err;
            d["hist_st_n_st"] = out.hist_st_n_st;
            d["hist_point_ang_deg"] = out.hist_point_ang_deg;
            d["hist_point_vis"] = out.hist_point_vis;
            d["hist_point_raw_ang_deg"] = out.hist_point_raw_ang_deg;
            d["hist_point_ground_m"] = out.hist_point_ground_m;
            d["hist_point_axis_cross_m"] = out.hist_point_axis_cross_m;
            d["hist_point_axis_inplane_m"] = out.hist_point_axis_inplane_m;
            d["hist_point_alt_ang_deg"] = out.hist_point_alt_ang_deg;
            d["hist_point_raw_dir"] = out.hist_point_raw_dir;
            d["hist_kpi_q"] = out.hist_kpi_q;
            d["hist_point_roll_deg"] = out.hist_point_roll_deg;
            d["hist_cons_t"] = out.hist_cons_t;
            d["hist_nis"] = out.hist_nis;
            d["hist_nees"] = out.hist_nees;
            d["hist_nees_att"] = out.hist_nees_att;
        } else {
            d["has_history"] = false;
        }
            // ---- timing payload ----
        const BatchTiming &T = out.timing;
        py::dict t;
        t["enabled"] = T.enabled;
        t["batch_ms"] = T.batch_ms;
        t["steps"] = T.steps;
        t["phase_steps"] = T.phase_steps;      // [detumble, slew, track]
        t["heyoka_track_steps"] = T.heyoka_track_steps;
        t["heyoka_track_min_step"] = T.heyoka_track_min_step;
        t["heyoka_track_max_step"] = T.heyoka_track_max_step;
        t["failed_runs"] = T.failed_runs;
        t["reached_runs"] = T.reached_runs;
        t["run_ms"] = T.run_ms;
        t["run_steps"] = T.run_steps;
        // per-run phase steps -> list of 3-lists
        py::list rps;
        for (const auto &a : T.run_phase_steps) rps.append(py::cast(a));
        t["run_phase_steps"] = rps;
        // flat slot tables: name -> ns / calls, plus per-phase
        py::dict ns_map, calls_map, phase_ns_map, phase_calls_map;
        for (int s = 0; s < TCount; ++s) {
            std::string name = timing_slot_name(s);
            ns_map[py::str(name)] = T.ns[s];
            calls_map[py::str(name)] = T.calls[s];
            py::list pn, pc;
            for (int p = 0; p < 3; ++p) {
                pn.append(T.phase_ns[s * 3 + p]);
                pc.append(T.phase_calls[s * 3 + p]);
            }
            phase_ns_map[py::str(name)] = pn;
            phase_calls_map[py::str(name)] = pc;
        }
        t["ns"] = ns_map;
        t["calls"] = calls_map;
        t["phase_ns"] = phase_ns_map;      // name -> [detumble, slew, track] ns
        t["phase_calls"] = phase_calls_map;
        d["timing"] = t;
        return d;
    }, py::arg("N"), py::arg("seed"), py::arg("bp"), py::arg("hook") = py::none(),
       py::arg("env") = py::none(), py::arg("calibration_epochs") = std::vector<double>{},
       py::arg("calibration") = py::none(), py::arg("optical_history_only") = false);

    // ---- QRAUKF-002: fast replay scorer --------------------------------
    // Replays a recorded track-phase stream through the *flight* filter and
    // returns the mean innovation objective.  This is the same filter the
    // mission runs, so the on-line search scores candidates exactly; the
    // numpy port is only a cross-check.  `rows` is (n, 13) as delivered to
    // the on-line hook: q_meas(4), omega(3), tau(3), valid, dt, meas_sigma.
    // j_norm: 0 = NLL (log det S + z'S^-1 z), 1 = NIS, 2 = R-normalised.
    m.def("replay_qraukf", [](py::array_t<double, py::array::c_style |
                                               py::array::forcecast> rows,
                              const QraUkfParams &p, int warmup, int j_norm) {
        auto r = rows.unchecked<2>();
        QraUkfState s;
        qraukf_init(s, p);
        double total = 0.0;
        long long n = 0;
        for (py::ssize_t i = 0; i < r.shape(0); ++i) {
            QraUkfInput u;
            u.q_meas     = Vec4(r(i, 0), r(i, 1), r(i, 2), r(i, 3));
            u.omega_meas = Vec3(r(i, 4), r(i, 5), r(i, 6));
            u.torque_cmd = Vec3(r(i, 7), r(i, 8), r(i, 9));
            u.q_valid    = r(i, 10) > 0.5;
            u.dt         = r(i, 11);
            u.meas_sigma = r(i, 12);
            QraUkfOutput y;
            qraukf_step(u, s, y, u.dt);
            if (!y.innov_valid) continue;
            if (n >= warmup) {
                if (j_norm == 0) {
                    total += std::log(y.S.determinant()) + y.nis;
                } else if (j_norm == 1) {
                    total += y.nis;
                } else {
                    for (int k = 0; k < 3; ++k)
                        total += y.innov[k] * y.innov[k] /
                                 std::max(y.r_diag[k], 1e-30);
                }
            }
            ++n;
        }
        const long long scored = n - warmup;
        return scored > 0 ? total / static_cast<double>(scored)
                          : std::numeric_limits<double>::infinity();
    }, py::arg("rows"), py::arg("params"), py::arg("warmup") = 20,
       py::arg("j_norm") = 0);

    // ---- estimator-only tuning kernel ----------------------------------
    py::class_<EstimatorKernelOptions>(m, "EstimatorKernelOptions")
        .def(py::init<>())
        .def_readwrite("dt", &EstimatorKernelOptions::dt)
        .def_readwrite("t_detumble", &EstimatorKernelOptions::t_detumble)
        .def_readwrite("t_slew", &EstimatorKernelOptions::t_slew)
        .def_readwrite("t_end", &EstimatorKernelOptions::t_end)
        .def_readwrite("w0", &EstimatorKernelOptions::w0)
        .def_readwrite("w_slew", &EstimatorKernelOptions::w_slew)
        .def_readwrite("w_track", &EstimatorKernelOptions::w_track)
        .def_readwrite("track_jitter", &EstimatorKernelOptions::track_jitter)
        .def_readwrite("profile_dispersion", &EstimatorKernelOptions::profile_dispersion)
        .def_readwrite("torque_model_scale", &EstimatorKernelOptions::torque_model_scale)
        .def_readwrite("torque_model_bias", &EstimatorKernelOptions::torque_model_bias)
        .def_readwrite("record_history", &EstimatorKernelOptions::record_history)
        .def_readwrite("history_run", &EstimatorKernelOptions::history_run)
        .def_readwrite("st_sigma_drift", &EstimatorKernelOptions::st_sigma_drift)
        .def_readwrite("anomaly_at_t", &EstimatorKernelOptions::anomaly_at_t)
        .def_readwrite("anomaly_duration", &EstimatorKernelOptions::anomaly_duration)
        .def_readwrite("anomaly_scale", &EstimatorKernelOptions::anomaly_scale)
        .def_readwrite("anomaly_axis", &EstimatorKernelOptions::anomaly_axis);

    py::class_<EstimatorKernelSegment>(m, "EstimatorKernelSegment")
        .def(py::init<>())
        .def_readwrite("bp", &EstimatorKernelSegment::bp)
        .def_readwrite("n_steps", &EstimatorKernelSegment::n_steps);

    // One shared serialiser for both entry points.
    auto kernel_dict = [](const EstimatorKernelResult &out) {
        py::dict d;
        std::vector<double> err_rms, err_max, err_track, err_settle;
        std::vector<double> err_det, err_slew, post_rms, post_max, bias_rms;
        std::vector<double> nis_mean, nis_track_mean, nis_cover;
        std::vector<double> nees_mean, nees_track_mean, nees_cover;
        std::vector<double> nees_att_mean, nees_att_track_mean, nees_att_cover;
        std::vector<long long> n_att, n_nis, n_nees, n_nees_att;
        for (const auto &r : out.runs) {
            err_rms.push_back(r.err_rms_deg);
            err_max.push_back(r.err_max_deg);
            err_track.push_back(r.err_track_deg);
            err_settle.push_back(r.err_settle_deg);
            err_det.push_back(r.err_detumble_deg);
            err_slew.push_back(r.err_slew_deg);
            post_rms.push_back(r.post_rms_deg);
            post_max.push_back(r.post_max_deg);
            bias_rms.push_back(r.bias_rms);
            nis_mean.push_back(r.nis_mean);
            nis_track_mean.push_back(r.nis_track_mean);
            nis_cover.push_back(r.nis_cover95);
            nees_mean.push_back(r.nees_mean);
            nees_track_mean.push_back(r.nees_track_mean);
            nees_cover.push_back(r.nees_cover95);
            nees_att_mean.push_back(r.nees_att_mean);
            nees_att_track_mean.push_back(r.nees_att_track_mean);
            nees_att_cover.push_back(r.nees_att_cover95);
            n_att.push_back(r.n_att);
            n_nis.push_back(r.n_nis);
            n_nees.push_back(r.n_nees);
            n_nees_att.push_back(r.n_nees_att);
        }
        d["est_att_rms"] = err_rms;
        d["est_att_max"] = err_max;
        d["est_att_rms_track"] = err_track;
        d["est_att_rms_settle"] = err_settle;
        d["est_att_rms_detumble"] = err_det;
        d["est_att_rms_slew"] = err_slew;
        d["est_att_post_rms"] = post_rms;
        d["est_att_post_max"] = post_max;
        d["est_bias_rms"] = bias_rms;
        d["est_nis_mean"] = nis_mean;
        d["est_nis_track_mean"] = nis_track_mean;
        d["est_nis_cover95"] = nis_cover;
        d["est_nees_mean"] = nees_mean;
        d["est_nees_track_mean"] = nees_track_mean;
        d["est_nees_cover95"] = nees_cover;
        d["est_nees_att_mean"] = nees_att_mean;
        d["est_nees_att_track_mean"] = nees_att_track_mean;
        d["est_nees_att_cover95"] = nees_att_cover;
        d["n_att"] = n_att;
        d["n_nis"] = n_nis;
        d["n_nees"] = n_nees;
        d["n_nees_att"] = n_nees_att;
        d["has_history"] = out.has_history;
        if (out.has_history) {
            d["hist_t"] = out.hist_t;
            d["hist_q"] = out.hist_q;
            d["hist_w"] = out.hist_w;
            d["hist_q_meas"] = out.hist_q_meas;
            d["hist_q_hat"] = out.hist_q_hat;
            d["hist_omega"] = out.hist_omega;
            d["hist_tau"] = out.hist_tau;
            d["hist_sigma"] = out.hist_sigma;
            d["hist_st_valid"] = out.hist_st_valid;
            d["hist_phase"] = out.hist_phase;
            d["hist_err_deg"] = out.hist_err_deg;
            d["hist_post_err_deg"] = out.hist_post_err_deg;
            d["hist_nis"] = out.hist_nis;
            d["hist_nees"] = out.hist_nees;
            d["hist_nees_att"] = out.hist_nees_att;
            d["hist_innov"] = out.hist_innov;
            d["hist_r_diag"] = out.hist_r_diag;
            d["hist_S"] = out.hist_S;
        }
        return d;
    };

    m.def("run_estimator_kernel",
          [kernel_dict](int N, unsigned seed, const BatchParams &bp,
                        const EstimatorKernelOptions &opt) {
        EstimatorKernelResult out;
        {
            py::gil_scoped_release release;
            run_estimator_kernel(N, seed, bp, opt, out);
        }
        return kernel_dict(out);
    });

    m.def("run_estimator_kernel_segmented",
          [kernel_dict](int N, unsigned seed,
                        const std::vector<EstimatorKernelSegment> &segments,
                        const EstimatorKernelOptions &opt) {
        EstimatorKernelResult out;
        {
            py::gil_scoped_release release;
            run_estimator_kernel_segmented(N, seed, segments, opt, out);
        }
        return kernel_dict(out);
    });

    // math helpers
    m.def("quat_normalize", &quat_normalize);
    m.def("quat_mul", &quat_mul);
    m.def("quat_error_vec", &quat_error_vec);
    m.def("quat_to_dcm", &quat_to_dcm);
}
