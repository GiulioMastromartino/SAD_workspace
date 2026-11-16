function part4_meas_test()
% Part 4 parity test vs C++ golden (sad_qraukf.cpp:227-364).
% Builds sigma-pass outputs so zbar = innov and S = m*I are known exactly,
% then checks innov, NIS, downweighted/rejected flags against the C++ logic.

fprintf('\n=== Part 4: measurement update parity tests ===\n');

n = 6; kSP = 13;
alpha = 0.02; beta = 2.0; kappa = 0.0;
lam = alpha*alpha*(n + kappa) - n;
c = n + lam;
wM = zeros(kSP, 1); wC = zeros(kSP, 1);
wM(1) = lam / c;
wC(1) = wM(1) + (1.0 - alpha^2 + beta);
for i = 2:kSP
    wM(i) = 1.0 / (2.0 * c);
    wC(i) = wM(i);
end

% sigma points with P = I -> L = I: nominal column 1, +/-sqrt(c)*e_i (attitude)
xs = zeros(6, kSP);
srt = sqrt(c);
xs(1, 2) = srt; xs(1, 8) = -srt;
xs(2, 3) = srt; xs(2, 9) = -srt;
xs(3, 4) = srt; xs(3, 10) = -srt;

m = 0.01;                      % S0 = m*I  (per-axis: 2*wC*s_eff^2 = s_eff^2/c = m)
s_eff = sqrt(m * c);

function zs = make_zs(zbar)    % weighted mean of perturbations is exactly zero
    zs = repmat(zbar, 1, kSP);
    zs(1, 2) = zbar(1) + s_eff; zs(1, 3) = zbar(1) - s_eff;
    zs(2, 4) = zbar(2) + s_eff; zs(2, 5) = zbar(2) - s_eff;
    zs(3, 6) = zbar(3) + s_eff; zs(3, 7) = zbar(3) - s_eff;
end

% fixed inputs
q = [0.1; 0.2; 0.3; 0.95];
bias = [0.01; -0.02; 0.005];
P = diag([1e-4; 1e-4; 1e-4; 1e-6; 1e-6; 1e-6]);
r_diag = [1e-8; 1e-8; 1e-8];
q_meas = [0; 0; 0; 1];
gate_sigma = 5.0; huber_delta = 3.0; gate_bias_sigma = 0.0;
reset_after = 10; p0_att = 1e-8; p0_slow = 1e-8; r_base = 1e-8;
jae_fault_detect = false; jae_chi2_threshold = 11.34;
adapt = true; rho = 0.1; r_min = 1e-12; r_max = 1e-9;

fails = 0;

% ---------------- Case 1: clean sample ----------------
innov = [0.01; -0.02; 0.005];
zs = make_zs(innov);
[upd, rej, dw, innov_o, nis_o, S_o, rdo, jb, jf, qo, bo, Po, wv, bg, rs] = ...
    run_meas(xs, zs, wM, wC, q, bias, P, r_diag, q_meas, gate_sigma, ...
    huber_delta, gate_bias_sigma, reset_after, p0_att, p0_slow, r_base, ...
    jae_fault_detect, jae_chi2_threshold, adapt, rho, r_min, r_max, 0);
S_exp = (m + r_diag(1)) * eye(3);
nis_exp = innov.' * (inv(S_exp) * innov);
ok = upd && (~rej) && (~dw) && (~bg) && ...
    norm(innov_o - innov) < 1e-14 && ...
    abs(nis_o - nis_exp) <= 1e-12 * max(1.0, abs(nis_exp)) && ...
    norm(S_o - S_exp) < 1e-13;
fprintf('  Case 1 (clean, nis=%.6e): %s\n', nis_o, ternary(ok, 'PASSED', 'FAILED'));
fails = fails + (~ok);

% ---------------- Case 2: Huber down-weighted ----------------
innov = [0.2; -0.4; 0.0894427190999916];   % nis ~ 20.8 in (huber^2, gate^2)
zs = make_zs(innov);
[upd, rej, dw, innov_o, nis_o, S_o, rdo, jb, jf, qo, bo, Po, wv, bg, rs] = ...
    run_meas(xs, zs, wM, wC, q, bias, P, r_diag, q_meas, gate_sigma, ...
    huber_delta, gate_bias_sigma, reset_after, p0_att, p0_slow, r_base, ...
    jae_fault_detect, jae_chi2_threshold, adapt, rho, r_min, r_max, 0);
S_exp = (m + r_diag(1)) * eye(3);
nis_raw = innov.' * (inv(S_exp) * innov);
w_exp = 3.0 / sqrt(nis_raw);
nis_eff = innov.' * (inv(S_exp + diag(r_diag ./ (w_exp^2))) * innov);
ok = upd && (~rej) && dw && (~bg) && ...
    norm(innov_o - innov) < 1e-14 && ...
    abs(nis_o - nis_raw) <= 1e-12 * max(1.0, abs(nis_raw)) && ...
    abs(wv - w_exp) <= 1e-12 * max(1.0, abs(w_exp)) && ...
    abs(jb - nis_eff) <= 1e-12 * max(1.0, abs(nis_eff));
fprintf('  Case 2 (Huber, nis=%.6e, w=%.6f): %s\n', nis_o, wv, ternary(ok, 'PASSED', 'FAILED'));
fails = fails + (~ok);

% ---------------- Case 3: hard rejection ----------------
innov = [0.25; -0.5; 0.1];                    % nis ~ 32.25 > gate^2
zs = make_zs(innov);
[upd, rej, dw, innov_o, nis_o, S_o, rdo, jb, jf, qo, bo, Po, wv, bg, rs] = ...
    run_meas(xs, zs, wM, wC, q, bias, P, r_diag, q_meas, gate_sigma, ...
    huber_delta, gate_bias_sigma, reset_after, p0_att, p0_slow, r_base, ...
    jae_fault_detect, jae_chi2_threshold, adapt, rho, r_min, r_max, 0);
S_exp = (m + r_diag(1)) * eye(3);
nis_raw = innov.' * (inv(S_exp) * innov);
ok = (~upd) && rej && (~dw) && ...
    norm(innov_o - innov) < 1e-14 && ...
    abs(nis_o - nis_raw) <= 1e-12 * max(1.0, abs(nis_raw)) && ...
    abs(jb - nis_raw) <= 1e-12 * max(1.0, abs(nis_raw)) && ...
    isequal(rdo, r_diag) && rs == 1;
fprintf('  Case 3 (hard reject, nis=%.6e): %s\n', nis_o, ternary(ok, 'PASSED', 'FAILED'));
fails = fails + (~ok);

% ---------------- Case 4: bias gate ----------------
gate_bias_sigma = 3.0;
innov = [sqrt(0.12); 0; 0];                   % nis = 12 > bias gate, < hard gate
zs = make_zs(innov);
[upd, rej, dw, innov_o, nis_o, S_o, rdo, jb, jf, qo, bo, Po, wv, bg, rs] = ...
    run_meas(xs, zs, wM, wC, q, bias, P, r_diag, q_meas, gate_sigma, ...
    huber_delta, gate_bias_sigma, reset_after, p0_att, p0_slow, r_base, ...
    jae_fault_detect, jae_chi2_threshold, adapt, rho, r_min, r_max, 0);
ok = upd && rej && dw && bg && ...
    norm(innov_o - innov) < 1e-14 && ...
    abs(nis_o - 12.0) <= 1e-12 * 12.0 && ...
    isequal(bo, bias);                        % dx.tail zeroed
fprintf('  Case 4 (bias gate, nis=%.6e): %s\n', nis_o, ternary(ok, 'PASSED', 'FAILED'));
fails = fails + (~ok);
gate_bias_sigma = 0.0;

% ---------------- Case 5: reset after reject streak ----------------
reject_streak_in = reset_after + 1;           % 11 > 10 -> reset
innov = [0.25; -0.5; 0.1];                    % hard reject
zs = make_zs(innov);
[upd, rej, dw, innov_o, nis_o, S_o, rdo, jb, jf, qo, bo, Po, wv, bg, rs] = ...
    run_meas(xs, zs, wM, wC, q, bias, P, r_diag, q_meas, gate_sigma, ...
    huber_delta, gate_bias_sigma, reset_after, p0_att, p0_slow, r_base, ...
    jae_fault_detect, jae_chi2_threshold, adapt, rho, r_min, r_max, reject_streak_in);
ok = (~upd) && rej && (~dw) && rs == 0 && ...
    norm(qo - q_meas) < 1e-14 && ...
    isequal(rdo, r_base * ones(3, 1)) && ...
    norm(Po - 1e-8 * eye(6)) < 1e-18;
fprintf('  Case 5 (reset_after, streak %d->%d): %s\n', ...
    reject_streak_in, rs, ternary(ok, 'PASSED', 'FAILED'));
fails = fails + (~ok);

if fails == 0
    fprintf('=== Part 4: all tests PASSED ===\n\n');
else
    fprintf('=== Part 4: %d test(s) FAILED ===\n\n', fails);
    error('Part 4 parity test failed');
end
end

function [upd, rej, dw, innov_o, nis_o, S_o, rdo, jb, jf, qo, bo, Po, wv, bg, rs] = ...
        run_meas(xs, zs, wM, wC, q, bias, P, r_diag, q_meas, gate_sigma, ...
        huber_delta, gate_bias_sigma, reset_after, p0_att, p0_slow, r_base, ...
        jae_fault_detect, jae_chi2_threshold, adapt, rho, r_min, r_max, reject_streak)
[upd, rej, dw, innov_o, nis_o, S_o, rdo, jb, jf, qo, bo, Po, wv, bg, rs] = ...
    part4_meas(xs, zs, wM, wC, q, bias, P, r_diag, q_meas, gate_sigma, ...
    huber_delta, gate_bias_sigma, reset_after, p0_att, p0_slow, r_base, ...
    jae_fault_detect, jae_chi2_threshold, adapt, rho, r_min, r_max, reject_streak);
end

function y = ternary(cond, a, b)
if cond
    y = a;
else
    y = b;
end
end
