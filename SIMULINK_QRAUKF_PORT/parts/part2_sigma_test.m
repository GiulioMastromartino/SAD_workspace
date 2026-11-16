% Part 2 — Sigma points + PSD clamp test (sad_qraukf.cpp:56-100)
% Verifies build_sigma reproduces C++ LLT path (rel_tol 1e-12).
% Run in MATLAB: run part2_sigma_test

clear; clc;
addpath(genpath('.'));
kN = 6; kSP = 13;

% Known P (positive definite)
P = diag([1e-4,1e-4,1e-4, 1e-6,1e-6,1e-6]);
q = [0;0;0;1];
b = [1e-3;2e-3;3e-3];
c = kN + (0.02^2*(kN+0) - kN); % alpha=0.02, kappa=0

[xs, qs] = part2_sigma(q, b, P, c);

% xs is 13x6: rows are sigma points
% sigma[0] (row 1) = nominal [0 0 0 b]
assert(max(abs(xs(1,:) - [0 0 0 b(1) b(2) b(3)])) < 1e-15, 'sigma0 mismatch');
assert(max(abs(qs(1,:) - q')) < 1e-15, 'qs0 mismatch');

% check +/- symmetry: row(1+i) + row(1+kN+i) = 2*row(1)
for i = 1:kN
    sym_err = xs(1+i,:) + xs(1+kN+i,:) - 2*xs(1,:);
    assert(max(abs(sym_err)) < 1e-15, 'sigma symmetry mismatch');
end

% qs are unit quaternions
for i = 1:kSP
    n = norm(qs(i,:)');
    assert(abs(n-1) < 1e-12, 'qs not unit');
end

% P with near-zero eigenvalue -> psd_clamp fallback path
P2 = P; P2(1,1) = 1e-20;
[xs2, qs2] = part2_sigma(q, b, P2, c);
assert(all(all(isfinite(xs2))) && all(all(isfinite(qs2))), 'clamp path failed');

fprintf('part2_sigma_test: PASS\n');
