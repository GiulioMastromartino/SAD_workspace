% Part 12 — Rate source switch test (cpp:161-163, 368-394)
% Run in MATLAB: run part12_ratesrc_test
clear; clc;
addpath(genpath('.'));

[p, s, u, y] = part0_bus();
s = part10_qraukf_init(s, p);
u.q_valid = true; u.q_meas = [0 0 0 1];
u.omega_meas = [0.01 0.02 0.03];
u.torque_cmd = [0 0 0]; u.dt = 0.1;

% Imu: omega_hat = omega_meas - bias
p.rate_source = 0;
s.params = p;
[oh, s2, y2] = part12_ratesrc(u, s, y);
assert(max(abs(oh - (u.omega_meas - s.bias))) < 1e-15, 'Imu omega_hat mismatch');

% Actuator: omega_hat = omega_nom + bias
p.rate_source = 1;
s.omega_nom = [0.1 0.2 0.3];
s.params = p;
[oh, s2, y2] = part12_ratesrc(u, s2, y);
assert(max(abs(oh - (s2.omega_nom + s2.bias))) < 1e-15, 'Actuator omega_hat mismatch');

fprintf('part12_ratesrc_test: PASS\n');
