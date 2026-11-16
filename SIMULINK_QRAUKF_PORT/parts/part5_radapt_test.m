function part5_radapt_test()
% Part 5 parity test vs C++ golden (sad_qraukf.cpp:353-363).
% Verifies the R adaptation EWMA trace matches C++ over a short sequence,
% and that adaptation is OFF when adapt=false (offline/fixed mode).

fprintf('\n=== Part 5: R adaptation EWMA parity tests ===\n');

rho = 0.1; r_min = 1e-12; r_max = 1e-5;
r = [1e-8; 1e-8; 1e-8];
innov_seq = {[0.01; 0; 0], [0; 0.02; 0], [0.005; -0.005; 0.01]};
s0_seq    = {[1e-6; 1e-6; 1e-6], [2e-6; 2e-6; 2e-6], [3e-6; 3e-6; 3e-6]};

fails = 0;

% ---- EWMA trace over a short sequence (adapt ON) ----
r_exp = r;
for k = 1:3
    target = innov_seq{k} .* innov_seq{k} + s0_seq{k};
    r_exp = (1.0 - rho) * r_exp + rho * target;
    r_exp = min(max(r_exp, r_min), r_max);
    [r_out, qf] = part5_radapt(r, innov_seq{k}, s0_seq{k}, ...
        true, false, 1.0, rho, r_min, r_max);
    r = r_out;
    ok = (qf == 1.0) && ...
        norm(r_out - r_exp) <= 1e-12 * max(1.0, norm(r_exp));
    fprintf('  Step %d: r=[%.6e %.6e %.6e] %s\n', k, r_out(1), r_out(2), r_out(3), ...
        ternary(ok, 'PASSED', 'FAILED'));
    fails = fails + (~ok);
end

% ---- adapt = false (offline / fixed mode): R untouched ----
r_out = part5_radapt(r, innov_seq{1}, s0_seq{1}, ...
    false, false, 1.0, rho, r_min, r_max);
ok = isequal(r_out, r);
fprintf('  adapt=off: %s\n', ternary(ok, 'PASSED', 'FAILED'));
fails = fails + (~ok);

% ---- bias_gated: R untouched ----
r_out = part5_radapt(r, innov_seq{1}, s0_seq{1}, ...
    true, true, 1.0, rho, r_min, r_max);
ok = isequal(r_out, r);
fprintf('  bias_gated: %s\n', ternary(ok, 'PASSED', 'FAILED'));
fails = fails + (~ok);

% ---- w <= 0.999 (down-weighted): R untouched ----
r_out = part5_radapt(r, innov_seq{1}, s0_seq{1}, ...
    true, false, 0.5, rho, r_min, r_max);
ok = isequal(r_out, r);
fprintf('  w=0.5 (<0.999): %s\n', ternary(ok, 'PASSED', 'FAILED'));
fails = fails + (~ok);

% ---- clamp to [r_min, r_max] ----
r_out = part5_radapt([1e-8; 1e-8; 1e-8], [1e-2; 0; 0], ...
    [1e-6; 1e-6; 1e-6], true, false, 1.0, rho, r_min, r_max);
target = [1e-2; 0; 0] .* [1e-2; 0; 0] + [1e-6; 1e-6; 1e-6];
r_clamp_exp = min(max((1.0 - rho) * 1e-8 + rho * target, r_min), r_max);
ok = norm(r_out - r_clamp_exp) <= 1e-12 * max(1.0, norm(r_clamp_exp));
fprintf('  clamp: %s\n', ternary(ok, 'PASSED', 'FAILED'));
fails = fails + (~ok);

if fails == 0
    fprintf('=== Part 5: all tests PASSED ===\n\n');
else
    fprintf('=== Part 5: %d test(s) FAILED ===\n\n', fails);
    error('Part 5 parity test failed');
end
end

function y = ternary(cond, a, b)
if cond
    y = a;
else
    y = b;
end
end
