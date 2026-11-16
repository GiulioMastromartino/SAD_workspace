% part7_coast_test.m — verify Part 7 dropout coast matches C++
% Traces: sad_qraukf.cpp:491-502
% Checks: coasting flag, coast_steps, P inflation

pass_count = 0; fail_count = 0;

% ---- test case 1: valid measurement, no coasting ----
P = diag([1e-8, 1e-8, 1e-8, 1e-10, 1e-10, 1e-10]);
P0 = P;
[coasting, steps, P_out] = part7_coast(true, true, 0, 50, 1.05, P);
ok1 = ~coasting && steps == 0 && isequal(P_out, P0);
fprintf('Part 7 test 1 (valid, no coast): coasting=%s steps=%d P_unchanged=%s\n', ...
    string(coasting), steps, string(isequal(P_out, P0)));
if ok1, pass_count = pass_count + 1; else, fail_count = fail_count + 1; end

% ---- test case 2: invalid, first coast step ----
P = diag([1e-8, 1e-8, 1e-8, 1e-10, 1e-10, 1e-10]);
P0 = P;
[coasting, steps, P_out] = part7_coast(false, true, 0, 50, 1.05, P);
ok2 = coasting && steps == 1;
ok2b = max(abs(P_out(1:3,1:3) - P0(1:3,1:3)*1.05)) < 1e-15 && max(abs(P_out(4:6,4:6) - P0(4:6,4:6)*1.05)) < 1e-15;
fprintf('Part 7 test 2 (invalid step 1): coasting=%s steps=%d P_inflated=%s\n', ...
    string(coasting), steps, string(ok2b));
if ok2 && ok2b, pass_count = pass_count + 1; else, fail_count = fail_count + 1; end

% ---- test case 3: continue coasting within cap ----
P = diag([1e-8, 1e-8, 1e-8, 1e-10, 1e-10, 1e-10]);
P0 = P;
[coasting, steps, P_out] = part7_coast(false, true, 49, 50, 1.05, P);
ok3 = coasting && steps == 50;
ok3b = max(abs(P_out(1:3,1:3) - P0(1:3,1:3)*1.05^2)) < 1e-12;
fprintf('Part 7 test 3 (coast step 50): coasting=%s steps=%d P_inflated2=%s\n', ...
    string(coasting), steps, string(ok3b));
if ok3 && ok3b, pass_count = pass_count + 1; else, fail_count = fail_count + 1; end

% ---- test case 4: beyond cap, no inflation, reset ----
P = diag([1e-8, 1e-8, 1e-8, 1e-10, 1e-10, 1e-10]);
P0 = P;
[coasting, steps, P_out] = part7_coast(false, true, 50, 50, 1.05, P);
ok4 = ~coasting && steps == 0 && isequal(P_out, P0);
fprintf('Part 7 test 4 (beyond cap): coasting=%s steps=%d P_unchanged=%s\n', ...
    string(coasting), steps, string(isequal(P_out, P0)));
if ok4, pass_count = pass_count + 1; else, fail_count = fail_count + 1; end

% ---- test case 5: coast_inflate = 1, no inflation ----
P = diag([1e-8, 1e-8, 1e-8, 1e-10, 1e-10, 1e-10]);
P0 = P;
[coasting, steps, P_out] = part7_coast(false, true, 0, 50, 1.0, P);
ok5 = coasting && steps == 1 && isequal(P_out, P0);
fprintf('Part 7 test 5 (inflate=1): coasting=%s steps=%d P_unchanged=%s\n', ...
    string(coasting), steps, string(isequal(P_out, P0)));
if ok5, pass_count = pass_count + 1; else, fail_count = fail_count + 1; end

% ---- test case 6: uninitialized, no coast ----
P = diag([1e-8, 1e-8, 1e-8, 1e-10, 1e-10, 1e-10]);
P0 = P;
[coasting, steps, P_out] = part7_coast(false, false, 0, 50, 1.05, P);
ok6 = ~coasting && steps == 0 && isequal(P_out, P0);
fprintf('Part 7 test 6 (uninitialized): coasting=%s steps=%d P_unchanged=%s\n', ...
    string(coasting), steps, string(isequal(P_out, P0)));
if ok6, pass_count = pass_count + 1; else, fail_count = fail_count + 1; end

fprintf('RESULT: %d passed, %d failed\n', pass_count, fail_count);
if fail_count > 0, error('Part 7 coast parity check failed'); end
