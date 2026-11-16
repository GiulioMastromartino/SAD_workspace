function s0 = qraukf_initial_state(par, dt)
%QRAUKF_INITIAL_STATE  The Unit Delay initial condition for qraukf_port.slx.
%
%   s0 = qraukf_initial_state(par, dt)
%
% It is exactly what part 10 (qraukf_init) writes for a zero first sample: the
% state the C++ kernel holds before the first call to qraukf_step.  Keeping the
% construction here means the model's initial condition cannot drift from the
% filter -- build_qraukf_model saves it as qraukf_s0, and qraukf_model_parity
% re-creates it per scenario so one built model can be replayed against every
% golden trace.
%
% dt is carried for parity with the block interface; qraukf_init does not use it.

    if ~isfield(par, 'rate_source'), par.rate_source = 0; end

    u0.omega_meas          = zeros(3, 1);
    u0.q_meas              = [0; 0; 0; 1];
    u0.q_valid             = false;
    u0.torque_cmd          = zeros(3, 1);
    u0.dt                  = dt;
    u0.st_rate             = 0.0;
    u0.sun_dir_b           = zeros(3, 1);
    u0.sun_exclusion_deg   = 26.0;
    u0.meas_sigma          = 0.0;
    u0.r_orbit_i           = zeros(3, 1);
    u0.disturbance_enabled = false;

    [s0, ~] = part10_init(u0, struct(), par, 'init');
end
