% Part 3 — Scaled-UKF weights test (sad_qraukf.cpp:196-206)
% Verifies wM/wC match C++ formula; sum-to-1 check.
% Run in MATLAB: run part3_weights_test

clear; clc;
addpath(genpath('.'));
kN = 6; kSP = 13;

[lambda, c, wM, wC] = part3_weights(0.02, 2.0, 0.0, kN);

% expected
lambda_expected = 0.02^2 * (kN + 0) - kN;  % = 0.0004*6 - 6 = -5.9976
c_expected = kN + lambda_expected;          % = 0.0024
assert(abs(lambda - lambda_expected) < 1e-15, 'lambda mismatch');
assert(abs(c - c_expected) < 1e-15, 'c mismatch');

% wM[0] = lambda/c
assert(abs(wM(1) - lambda/c) < 1e-15, 'wM0 mismatch');
% wC[0] = wM[0] + (1 - alpha^2 + beta)
assert(abs(wC(1) - (wM(1) + (1 - 0.02^2 + 2.0))) < 1e-15, 'wC0 mismatch');
% wM[1:] = wC[1:] = 1/(2c)
for i = 2:kSP
    assert(abs(wM(i) - 1/(2*c)) < 1e-15, 'wM i mismatch');
    assert(abs(wC(i) - 1/(2*c)) < 1e-15, 'wC i mismatch');
end

% sum-to-1
assert(abs(sum(wM) - 1) < 1e-12, 'wM not sum 1');
assert(abs(sum(wC) - 1) < 1e-12, 'wC not sum 1');

fprintf('part3_weights_test: PASS\n');
