% Part 13 — Terma T1 failure modes test (cpp:173-193)
% Run in MATLAB: run part13_terma_test
clear; clc;
addpath(genpath('.'));

[u, p] = deal(struct(), struct());
u.sun_dir_b = [1 0 0]; u.sun_exclusion_deg = 26.0;
u.meas_sigma = 0.0; u.st_rate = 0.0;
p.q_obs = 1e-8;

% valid, no exclusion
[qve, rb] = part13_terma(u, true, p.q_obs);
assert(qve == true, 'should be valid');
assert(abs(rb - 1e-8) < 1e-16, 'r_base should = q_obs');

% sun inside exclusion cone -> invalid
u.sun_dir_b = [cos(10*pi/180) sin(10*pi/180) 0]; % 10 deg < 26 deg
[qve, rb] = part13_terma(u, true, p.q_obs);
assert(qve == false, 'should be invalid (sun in cone)');

% meas_sigma override
u.meas_sigma = 0.001;
u.sun_dir_b = [0 0 0];
[qve, rb] = part13_terma(u, true, p.q_obs);
assert(abs(rb - 1e-6) < 1e-16, 'r_base should = meas_sigma^2');

% rate band: st_rate = 0.02 -> 8.1e-6^2
u.meas_sigma = 0.0; u.st_rate = 0.02;
[qve, rb] = part13_terma(u, true, p.q_obs);
assert(abs(rb - (8.1e-6)^2) < 1e-16, 'rate band mismatch');

fprintf('part13_terma_test: PASS\n');
