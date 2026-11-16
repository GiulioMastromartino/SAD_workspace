% Part 14 — Disturbance feedforward test (cpp:405-450)
% Run in MATLAB: run part14_dist_test
clear; clc;
addpath(genpath('.'));

[p, s, u, y] = part0_bus();

% disabled -> zeros
[td, iiw, ad] = part14_dist(u, s);
assert(all(td == 0) && all(iiw == 0) && all(ad == 0), 'disabled should be zeros');

% enabled
p.disturbance_feedforward = true;
s.params = p;
u.disturbance_enabled = true;
u.r_orbit_i = [7000e3 0 0];
u.dt = 0.1;
[td, iiw, ad] = part14_dist(u, s);
assert(any(td ~= 0), 'tau_dist should be nonzero when enabled');
assert(all(iiw > 0), 'inv_I_wrong should be positive');
assert(any(ad ~= 0), 'alpha_dist should be nonzero');

% wrong inertia applied
I_wrong = p.inertia .* (1 + p.inertia_error_pct);
assert(max(abs(iiw - 1./I_wrong')) < 1e-15, 'inv_I_wrong mismatch');

fprintf('part14_dist_test: PASS\n');
