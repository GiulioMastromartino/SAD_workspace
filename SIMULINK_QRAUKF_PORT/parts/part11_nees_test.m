% Part 11 — NEES diagnostics test (sad_qraukf.cpp:541-566)
% Run in MATLAB: run part11_nees_test
clear; clc;
addpath(genpath('.'));

[p, s, u, y] = part0_bus();

% no posterior -> NaN
[n1, n1a] = part11_nees(s, [0 0 0 1]', [0 0 0]');
assert(isnan(n1) && isnan(n1a), 'should be NaN without posterior');

% set a posterior manually
s.nees_valid = true;
s.nees_q = [0 0 0 1]';
s.nees_slow = [0 0 0]';
s.nees_P = eye(6);
q_true = [0 0 0 1]';
slow_true = [0 0 0]';
[n2, n2a] = part11_nees(s, q_true, slow_true);
assert(abs(n2 - 0) < 1e-12, 'NEES should be 0 for exact match');
assert(abs(n2a - 0) < 1e-12, 'NEES_att should be 0');

% known error: e = [0.1;0;0; 0;0;0], P=I -> NEES = 0.01
s.nees_q = [0 0 0 1]';
s.nees_slow = [0 0 0]';
s.nees_P = eye(6);
q_true = part11_quat_from_rotvec([0.1;0;0]');  % small rotation
[n3, n3a] = part11_nees(s, q_true, slow_true);
assert(abs(n3 - 0.01) < 1e-6, 'NEES should approx 0.01');

fprintf('part11_nees_test: PASS\n');

function q = part11_quat_from_rotvec(r)
a = norm(r);
if a < 1e-14
    q = [0;0;0;1];
else
    s = sin(0.5*a)/a;
    q = [r(1)*s; r(2)*s; r(3)*s; cos(0.5*a)];
end
end
