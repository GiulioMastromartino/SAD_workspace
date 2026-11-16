% Part 10 — Init / Reset test (sad_qraukf.cpp:122-153)
% Run in MATLAB: run part10_init_test
clear; clc;
addpath(genpath('.'));

[p, s, u, y] = part0_bus();

% init
[s2, y2] = part10_init(u, s, p, 'init');
assert(s2.initialized == false, 'init should leave initialized=false');
assert(all(isfinite(s2.P)), 'P should be finite');
assert(abs(s2.r_diag(1) - p.q_obs) < 1e-15, 'r_diag should = q_obs');
assert(s2.q_factor == 1.0, 'q_factor should be 1');
assert(s2.coast_steps == 0, 'coast_steps should be 0');

% reset (re-init)
[s2, y2] = part10_init(u, s2, p, 'reset');
assert(s2.initialized == false, 'reset should re-init');

fprintf('part10_init_test: PASS\n');
