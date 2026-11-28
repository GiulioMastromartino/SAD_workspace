function [p_out, s_out, u_out, y_out] = part0_bus(p_in, s_in, u_in, y_in)
%#codegen
% Part 0 — Bus scaffolding for the QRAUKF Simulink port (base blocks only).
%
% Packs/unpacks the four C++ structs as bus-compatible MATLAB structs.  Each
% output bus is rebuilt field-by-field from its matching input bus (an unpack
% followed by a pack), preserving every field name, field count, and field
% type exactly as the golden header.
%
% C++ type  -> MATLAB (bus) type
% Vec3      -> double(3,1)      Vec4 -> double(4,1)     (columns, like Eigen)
% Mat6      -> double(6,6)      Mat3 -> double(3,3)
% bool      -> logical          double -> double
% long long -> double           int    -> double
% RateSource-> double (0=Imu,1=Actuator,2=ImuAndActuator)
%
% The two integer types become double on purpose.  They are storage choices in
% the C++ header, not values: every counter and coast_steps is exact in a double
% far below 2^53, and keeping the bus integer-free lets the MATLAB Function
% block assign the results of double arithmetic to those fields without a cast.
% The bus therefore matches sad_qraukf.h field-for-field in name and value, not
% in C++ storage class.
%
% Trace to golden C++ header sad_qraukf.h:
%   QraUkfParams     :46-112
%   QraUkfState      :114-160
%   QraUkfInput      :162-191
%   QraUkfOutput     :193-211
%
% With nargin == 0 the function returns buses initialised to the C++ in-class
% defaults (the same values qraukf_init writes into a fresh state).  With four
% inputs it unpacks each bus and repacks it field for field.
%
% Inputs (optional): p_in, s_in, u_in, y_in - the four buses.
% Outputs: p_out, s_out, u_out, y_out - the four buses.

if nargin == 0
    p_out = busParamsDefault();
    s_out = busStateDefault();
    u_out = busInputDefault();
    y_out = busOutputDefault();
    return;
end

% --- unpack then pack, one field at a time --------------------------------
p_out = busParamsPack(busParamsUnpack(p_in));
s_out = busStatePack(busStateUnpack(s_in));
u_out = busInputPack(busInputUnpack(u_in));
y_out = busOutputPack(busOutputUnpack(y_in));
end

%% ---------------- QraUkfParams (sad_qraukf.h:46-112) --------------------
function pb = busParamsPack(pu)
%#codegen
pb.alpha                 = pu.alpha;
pb.beta                  = pu.beta;
pb.kappa                 = pu.kappa;
pb.gamma                 = pu.gamma;
pb.q_obs                 = pu.q_obs;
pb.q_gyro                = pu.q_gyro;
pb.q_bias                = pu.q_bias;
pb.q_st                  = pu.q_st;
pb.q_rate                = pu.q_rate;
pb.q_att                 = pu.q_att;
pb.p0_att                = pu.p0_att;
pb.p0_bias               = pu.p0_bias;
pb.p0_st                 = pu.p0_st;
pb.p0_rate               = pu.p0_rate;
pb.q0                    = pu.q0;
pb.rate_source           = pu.rate_source;
pb.inertia               = pu.inertia;
pb.r_rate                = pu.r_rate;
pb.gate_rate_sigma       = pu.gate_rate_sigma;
pb.gate_sigma            = pu.gate_sigma;
pb.gate_bias_sigma       = pu.gate_bias_sigma;
pb.huber_delta           = pu.huber_delta;
pb.reset_consistent_after = pu.reset_consistent_after;
pb.reset_consistent_tol  = pu.reset_consistent_tol;
pb.adapt                 = pu.adapt;
pb.rho                   = pu.rho;
pb.r_min                 = pu.r_min;
pb.r_max                 = pu.r_max;
pb.q_factor_min          = pu.q_factor_min;
pb.q_factor_max          = pu.q_factor_max;
pb.coast_inflate         = pu.coast_inflate;
pb.coast_cap             = pu.coast_cap;
pb.jae_fault_detect      = pu.jae_fault_detect;
pb.jae_chi2_threshold    = pu.jae_chi2_threshold;
pb.ca_model              = pu.ca_model;
pb.enabled               = pu.enabled;
pb.disturbance_feedforward = pu.disturbance_feedforward;
pb.inertia_error_pct     = pu.inertia_error_pct;
end

function pu = busParamsUnpack(pb)
%#codegen
pu.alpha                 = pb.alpha;
pu.beta                  = pb.beta;
pu.kappa                 = pb.kappa;
pu.gamma                 = pb.gamma;
pu.q_obs                 = pb.q_obs;
pu.q_gyro                = pb.q_gyro;
pu.q_bias                = pb.q_bias;
pu.q_st                  = pb.q_st;
pu.q_rate                = pb.q_rate;
pu.q_att                 = pb.q_att;
pu.p0_att                = pb.p0_att;
pu.p0_bias               = pb.p0_bias;
pu.p0_st                 = pb.p0_st;
pu.p0_rate               = pb.p0_rate;
pu.q0                    = pb.q0;
pu.rate_source           = pb.rate_source;
pu.inertia               = pb.inertia;
pu.r_rate                = pb.r_rate;
pu.gate_rate_sigma       = pb.gate_rate_sigma;
pu.gate_sigma            = pb.gate_sigma;
pu.gate_bias_sigma       = pb.gate_bias_sigma;
pu.huber_delta           = pb.huber_delta;
pu.reset_consistent_after = pb.reset_consistent_after;
pu.reset_consistent_tol  = pb.reset_consistent_tol;
pu.adapt                 = pb.adapt;
pu.rho                   = pb.rho;
pu.r_min                 = pb.r_min;
pu.r_max                 = pb.r_max;
pu.q_factor_min          = pb.q_factor_min;
pu.q_factor_max          = pb.q_factor_max;
pu.coast_inflate         = pb.coast_inflate;
pu.coast_cap             = pb.coast_cap;
pu.jae_fault_detect      = pb.jae_fault_detect;
pu.jae_chi2_threshold    = pb.jae_chi2_threshold;
pu.ca_model              = pb.ca_model;
pu.enabled               = pb.enabled;
pu.disturbance_feedforward = pb.disturbance_feedforward;
pu.inertia_error_pct     = pb.inertia_error_pct;
end

function p = busParamsDefault()
%#codegen
p.alpha                 = 0.02;
p.beta                  = 2.0;
p.kappa                 = 0.0;
p.gamma                 = 30.0;
p.q_obs                 = 1e-8;
p.q_gyro                = 1e-8;
p.q_bias                = 1e-10;
p.q_st                  = 1.63e-15;
p.q_rate                = 1e-6;
p.q_att                 = 1e-8;
p.p0_att                = 1e-8;
p.p0_bias               = 1e-8;
p.p0_st                 = 2.35044305390979e-9;
p.p0_rate               = 2.5e-3;
p.q0                    = [0; 0; 0; 1];
p.rate_source           = 0;          % RateSource::Imu
p.inertia               = [1; 1; 1];
p.r_rate                = 1e-6;
p.gate_rate_sigma       = 0.0;
p.gate_sigma            = 5.0;
p.gate_bias_sigma       = 3.0;
p.huber_delta           = 3.0;
p.reset_consistent_after = 3.0;
p.reset_consistent_tol  = 0.25;
p.adapt                 = true;
p.rho                   = 0.1;
p.r_min                 = 1e-12;
p.r_max                 = 1e-9;
p.q_factor_min          = 0.1;
p.q_factor_max          = 10.0;
p.coast_inflate         = 1.05;
p.coast_cap             = 50.0;
p.jae_fault_detect      = false;
p.jae_chi2_threshold    = 11.34;
p.ca_model              = false;
p.enabled               = false;
p.disturbance_feedforward = false;
p.inertia_error_pct     = 0.07;
end

%% ---------------- QraUkfState (sad_qraukf.h:114-160) --------------------
function sb = busStatePack(su)
%#codegen
sb.params           = busParamsPack(su.params);
sb.q                = su.q;
sb.bias             = su.bias;
sb.st_bias          = su.st_bias;
sb.P                = su.P;
sb.initialized      = su.initialized;
sb.omega_prev       = su.omega_prev;
sb.have_prev        = su.have_prev;
sb.omega_nom        = su.omega_nom;
sb.r_diag           = su.r_diag;
sb.q_factor         = su.q_factor;
sb.coast_steps      = su.coast_steps;
sb.last_nis         = su.last_nis;
sb.last_nis_valid   = su.last_nis_valid;
sb.last_downweighted= su.last_downweighted;
sb.last_innov       = su.last_innov;
sb.last_r_diag      = su.last_r_diag;
sb.last_S           = su.last_S;
sb.nees_q           = su.nees_q;
sb.nees_slow        = su.nees_slow;
sb.nees_omega_nom   = su.nees_omega_nom;
sb.nees_P           = su.nees_P;
sb.nees_valid       = su.nees_valid;
sb.measurements_used  = su.measurements_used;
sb.measurements_rejected = su.measurements_rejected;
sb.reject_streak    = su.reject_streak;
sb.reset_after      = su.reset_after;
sb.prev_reject_innov = su.prev_reject_innov;
sb.consistent_rejects = su.consistent_rejects;
end

function su = busStateUnpack(sb)
%#codegen
su.params           = busParamsUnpack(sb.params);
su.q                = sb.q;
su.bias             = sb.bias;
su.st_bias          = sb.st_bias;
su.P                = sb.P;
su.initialized      = sb.initialized;
su.omega_prev       = sb.omega_prev;
su.have_prev        = sb.have_prev;
su.omega_nom        = sb.omega_nom;
su.r_diag           = sb.r_diag;
su.q_factor         = sb.q_factor;
su.coast_steps      = sb.coast_steps;
su.last_nis         = sb.last_nis;
su.last_nis_valid   = sb.last_nis_valid;
su.last_downweighted= sb.last_downweighted;
su.last_innov       = sb.last_innov;
su.last_r_diag      = sb.last_r_diag;
su.last_S           = sb.last_S;
su.nees_q           = sb.nees_q;
su.nees_slow        = sb.nees_slow;
su.nees_omega_nom   = sb.nees_omega_nom;
su.nees_P           = sb.nees_P;
su.nees_valid       = sb.nees_valid;
su.measurements_used  = sb.measurements_used;
su.measurements_rejected = sb.measurements_rejected;
su.reject_streak    = sb.reject_streak;
su.reset_after      = sb.reset_after;
su.prev_reject_innov = sb.prev_reject_innov;
su.consistent_rejects = sb.consistent_rejects;
end

function s = busStateDefault()
%#codegen
s.params           = busParamsDefault();
s.q                = [0; 0; 0; 1];
s.bias             = [0; 0; 0];
s.st_bias          = [0; 0; 0];
s.P                = eye(9);
s.initialized      = false;
s.omega_prev       = [0; 0; 0];
s.have_prev        = false;
s.omega_nom        = [0; 0; 0];
s.r_diag           = [1e-8; 1e-8; 1e-8];
s.q_factor         = 1.0;
s.coast_steps      = 0.0;
s.last_nis         = 0.0;
s.last_nis_valid   = false;
s.last_downweighted= false;
s.last_innov       = [0; 0; 0];
s.last_r_diag      = [0; 0; 0];
s.last_S           = zeros(3);
s.nees_q           = [0; 0; 0; 1];
s.nees_slow        = [0; 0; 0];
s.nees_omega_nom   = [0; 0; 0];
s.nees_P           = zeros(9);
s.nees_valid       = false;
s.measurements_used  = 0.0;
s.measurements_rejected = 0.0;
s.reject_streak    = 0.0;
s.reset_after      = 10.0;
s.prev_reject_innov = [0; 0; 0];
s.consistent_rejects = 0.0;
end

%% ---------------- QraUkfInput (sad_qraukf.h:162-191) --------------------
function ub = busInputPack(uu)
%#codegen
ub.omega_meas          = uu.omega_meas;
ub.q_meas              = uu.q_meas;
ub.q_valid             = uu.q_valid;
ub.torque_cmd          = uu.torque_cmd;
ub.dt                  = uu.dt;
ub.st_rate             = uu.st_rate;
ub.sun_dir_b           = uu.sun_dir_b;
ub.sun_exclusion_deg   = uu.sun_exclusion_deg;
ub.meas_sigma          = uu.meas_sigma;
ub.r_orbit_i           = uu.r_orbit_i;
ub.disturbance_enabled = uu.disturbance_enabled;
end

function uu = busInputUnpack(ub)
%#codegen
uu.omega_meas          = ub.omega_meas;
uu.q_meas              = ub.q_meas;
uu.q_valid             = ub.q_valid;
uu.torque_cmd          = ub.torque_cmd;
uu.dt                  = ub.dt;
uu.st_rate             = ub.st_rate;
uu.sun_dir_b           = ub.sun_dir_b;
uu.sun_exclusion_deg   = ub.sun_exclusion_deg;
uu.meas_sigma          = ub.meas_sigma;
uu.r_orbit_i           = ub.r_orbit_i;
uu.disturbance_enabled = ub.disturbance_enabled;
end

function u = busInputDefault()
%#codegen
u.omega_meas          = [0; 0; 0];
u.q_meas              = [0; 0; 0; 1];
u.q_valid             = false;
u.torque_cmd          = [0; 0; 0];
u.dt                  = 0.1;
u.st_rate             = 0.0;
u.sun_dir_b           = [0; 0; 0];
u.sun_exclusion_deg   = 26.0;
u.meas_sigma          = 0.0;
u.r_orbit_i           = [0; 0; 0];
u.disturbance_enabled = false;
end

%% ---------------- QraUkfOutput (sad_qraukf.h:193-211) -------------------
function yb = busOutputPack(yu)
%#codegen
yb.q_hat           = yu.q_hat;
yb.bias_hat        = yu.bias_hat;
yb.st_bias_hat     = yu.st_bias_hat;
yb.omega_hat       = yu.omega_hat;
yb.updated         = yu.updated;
yb.rejected        = yu.rejected;
yb.downweighted    = yu.downweighted;
yb.coasting        = yu.coasting;
yb.coast_steps     = yu.coast_steps;
yb.jae_fault       = yu.jae_fault;
yb.jae_beta        = yu.jae_beta;
yb.innov_valid     = yu.innov_valid;
yb.innov           = yu.innov;
yb.r_diag          = yu.r_diag;
yb.S               = yu.S;
yb.nis             = yu.nis;
end

function yu = busOutputUnpack(yb)
%#codegen
yu.q_hat           = yb.q_hat;
yu.bias_hat        = yb.bias_hat;
yu.st_bias_hat     = yb.st_bias_hat;
yu.omega_hat       = yb.omega_hat;
yu.updated         = yb.updated;
yu.rejected        = yb.rejected;
yu.downweighted    = yb.downweighted;
yu.coasting        = yb.coasting;
yu.coast_steps     = yb.coast_steps;
yu.jae_fault       = yb.jae_fault;
yu.jae_beta        = yb.jae_beta;
yu.innov_valid     = yb.innov_valid;
yu.innov           = yb.innov;
yu.r_diag          = yb.r_diag;
yu.S               = yb.S;
yu.nis             = yb.nis;
end

function y = busOutputDefault()
%#codegen
y.q_hat           = [0; 0; 0; 1];
y.bias_hat        = [0; 0; 0];
y.st_bias_hat     = [0; 0; 0];
y.omega_hat       = [0; 0; 0];
y.updated         = false;
y.rejected        = false;
y.downweighted    = false;
y.coasting        = false;
y.coast_steps     = 0.0;
y.jae_fault       = false;
y.jae_beta        = 0.0;
y.innov_valid     = false;
y.innov           = [0; 0; 0];
y.r_diag          = [0; 0; 0];
y.S               = zeros(3);
y.nis             = 0.0;
end
