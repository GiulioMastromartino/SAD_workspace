% Part 9 — qraukf_step orchestrator test (sad_qraukf.cpp:155-539)
% Constructs buses via part0_bus, runs part9_orch, checks outputs are finite
% and fields are populated. Run in MATLAB: run part9_orch_test
clear; clc;
addpath(genpath('.'));

[p, s, u, y] = part0_bus();          % defaults from C++ in-class values
s = part10_qraukf_init(s, p);        % init state
u.q_valid = true;
u.q_meas = [0 0 0 1];
u.omega_meas = [0.01 0.02 0.03];
u.torque_cmd = [0 0 0];
u.dt = 0.1;
u.params = p;                        % part13_terma / part14_dist read params

% First step should initialise
[y2, s2] = part9_orch(u, s);
assert(isfield(y2,'q_hat') && isfield(y2,'bias_hat') && isfield(y2,'omega_hat'), 'missing outputs');
assert(s2.initialized == true, 'should be initialized after first valid meas');
assert(y2.updated == true, 'first valid meas should update');
assert(all(isfinite(y2.q_hat)) && all(isfinite(y2.bias_hat)), 'non-finite output');

% Second step: predict + update
[y3, s3] = part9_orch(u, s2);
assert(all(isfinite(y3.q_hat)), 'non-finite after second step');

fprintf('part9_orch_test: PASS\n');
