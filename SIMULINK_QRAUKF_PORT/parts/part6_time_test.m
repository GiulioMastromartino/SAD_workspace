% part6_time_test.m — verify Part 6 time update matches C++ reference
% Traces: sad_qraukf.cpp:396-489
% Checks: bit-exact quaternion; rel_tol 1e-12 for P

function [qs, xs] = build_sigma_ref(q, b, P, c)
    kN = 6; kSP = 13;
    Ps = 0.5 * (P + P.');
    L = chol(Ps, 'lower');
    xs = zeros(kSP, 6);
    xs(1, :) = [0, 0, 0, b'];
    for i = 1:kN
        d = sqrt(c) * L(:, i);
        xs(1 + i, :) = xs(1, :) + d.';
        xs(1 + kN + i, :) = xs(1, :) - d.';
    end
    qs = zeros(kSP, 4);
    for i = 1:kSP
        dtheta = xs(i, 1:3).';
        qs(i, :) = quat_normalize_ref(quat_mul_ref(q, quat_from_rotvec_ref(dtheta)));
    end
end

function c = quat_mul_ref(a, b)
    c = zeros(4, 1);
    c(1) = a(4)*b(1) + a(1)*b(4) + a(2)*b(3) - a(3)*b(2);
    c(2) = a(4)*b(2) - a(1)*b(3) + a(2)*b(4) + a(3)*b(1);
    c(3) = a(4)*b(3) + a(1)*b(2) - a(2)*b(1) + a(3)*b(4);
    c(4) = a(4)*b(4) - a(1)*b(1) - a(2)*b(2) - a(3)*b(3);
end

function c = quat_conj_ref(a)
    c = [-a(1); -a(2); -a(3); a(4)];
end

function c = quat_normalize_ref(a)
    n = norm(a);
    if n > 0
        c = a / n;
    else
        c = [0.0; 0.0; 0.0; 1.0];
    end
end

function c = quat_from_rotvec_ref(r)
    a = norm(r);
    if a < 1e-14
        c = [0.0; 0.0; 0.0; 1.0];
    else
        s = sin(0.5 * a) / a;
        c = [r(1)*s; r(2)*s; r(3)*s; cos(0.5 * a)];
    end
end

function r = quat_to_rotvec_ref(q)
    v = q(1:3);
    n = norm(v);
    if n < 1e-14
        r = zeros(3, 1);
        return;
    end
    w = q(4);
    if w < 0.0
        v = -v;
        w = -w;
    end
    ang = 2.0 * atan2(n, w);
    r = v * (ang / n);
end

% ---- test case 1: IMU rate source ----
q = [0.0; 0.0; 0.0; 1.0];
bias = [0.01; -0.02; 0.005];
P = diag([1e-8, 1e-8, 1e-8, 1e-10, 1e-10, 1e-10]);
alpha = 0.02; beta = 2.0; kappa = 0.0; kN = 6;
lambda = alpha^2 * (kN + kappa) - kN;
c = kN + lambda;
wM = zeros(13, 1); wC = zeros(13, 1);
wM(1) = lambda / c; wC(1) = wM(1) + (1 - alpha^2 + beta);
for i = 2:13
    wM(i) = 1 / (2 * c); wC(i) = wM(i);
end
[qs, xs] = build_sigma_ref(q, bias, P, c);

omega_meas = [0.1; -0.05; 0.2];
omega_nom = zeros(3, 1);
dt = 0.1;
rate_source = 0;
gamma = 30.0;
q_gyro = 1e-8; q_bias = 1e-10; q_rate = 1e-6; q_att = 1e-8; q_factor = 1.0;

[q_pred, bias_pred, P_pred] = part6_time(q, bias, P, qs, xs, wM, wC, omega_meas, omega_nom, dt, rate_source, gamma, q_gyro, q_bias, q_rate, q_att, q_factor);

% Reference: direct C++ mirror
qpred_ref = zeros(13, 4); xpred_ref = zeros(13, 6);
for i = 1:13
    b_i = xs(i, 4:6).';
    w = omega_meas - b_i;
    qpred_ref(i, :) = quat_normalize_ref(quat_mul_ref(qs(i, :).', quat_from_rotvec_ref(w * dt)));
    xpred_ref(i, :) = [0.0, 0.0, 0.0, b_i.'];
end
d_ref = zeros(13, 6); dmean_ref = zeros(6, 1);
for i = 1:13
    drel = quat_to_rotvec_ref(quat_mul_ref(quat_conj_ref(qpred_ref(1, :).'), qpred_ref(i, :).'));
    d_ref(i, 1:3) = drel.';
    d_ref(i, 4:6) = xpred_ref(i, 4:6).';
    dmean_ref = dmean_ref + wM(i) * d_ref(i, :).';
end
dbar_ref = dmean_ref(1:3); bbar_ref = dmean_ref(4:6);
Pbar_ref = zeros(6);
for i = 1:13
    dd = d_ref(i, :).' - dmean_ref;
    Pbar_ref = Pbar_ref + wC(i) * (dd * dd.');
end
var_att = gamma * q_gyro * dt * q_factor;
var_slow = gamma * q_bias * dt * q_factor;
for i = 1:3, Pbar_ref(i, i) = Pbar_ref(i, i) + var_att; end
for i = 4:6, Pbar_ref(i, i) = Pbar_ref(i, i) + var_slow; end
q_ref = quat_normalize_ref(quat_mul_ref(qpred_ref(1, :).', quat_from_rotvec_ref(dbar_ref)));
bias_ref = bbar_ref;
P_ref = 0.5 * (Pbar_ref + Pbar_ref.');

q_match = isequal(q_pred, q_ref);
bias_match = isequal(bias_pred, bias_ref);
P_rel_err = norm(P_pred(:) - P_ref(:)) / norm(P_ref(:));
P_match = P_rel_err < 1e-12;
fprintf('Part 6 test 1 (IMU): q_match=%s bias_match=%s P_match=%s rel_err=%.3e\n', ...
    string(q_match), string(bias_match), string(P_match), P_rel_err);

% ---- test case 2: Actuator rate source ----
rate_source = 1;
[q_pred2, bias_pred2, P_pred2] = part6_time(q, bias, P, qs, xs, wM, wC, omega_meas, omega_nom, dt, rate_source, gamma, q_gyro, q_bias, q_rate, q_att, q_factor);

qpred_ref2 = zeros(13, 4); xpred_ref2 = zeros(13, 6);
for i = 1:13
    b_i = xs(i, 4:6).';
    w = omega_nom + b_i;
    qpred_ref2(i, :) = quat_normalize_ref(quat_mul_ref(qs(i, :).', quat_from_rotvec_ref(w * dt)));
    xpred_ref2(i, :) = [0.0, 0.0, 0.0, b_i.'];
end
d_ref2 = zeros(13, 6); dmean_ref2 = zeros(6, 1);
for i = 1:13
    drel = quat_to_rotvec_ref(quat_mul_ref(quat_conj_ref(qpred_ref2(1, :).'), qpred_ref2(i, :).'));
    d_ref2(i, 1:3) = drel.';
    d_ref2(i, 4:6) = xpred_ref2(i, 4:6).';
    dmean_ref2 = dmean_ref2 + wM(i) * d_ref2(i, :).';
end
dbar_ref2 = dmean_ref2(1:3); bbar_ref2 = dmean_ref2(4:6);
Pbar_ref2 = zeros(6);
for i = 1:13
    dd = d_ref2(i, :).' - dmean_ref2;
    Pbar_ref2 = Pbar_ref2 + wC(i) * (dd * dd.');
end
var_att2 = gamma * q_att * dt * q_factor;
var_slow2 = gamma * q_rate * dt * q_factor;
for i = 1:3, Pbar_ref2(i, i) = Pbar_ref2(i, i) + var_att2; end
for i = 4:6, Pbar_ref2(i, i) = Pbar_ref2(i, i) + var_slow2; end
q_ref2 = quat_normalize_ref(quat_mul_ref(qpred_ref2(1, :).', quat_from_rotvec_ref(dbar_ref2)));
bias_ref2 = bbar_ref2;
P_ref2 = 0.5 * (Pbar_ref2 + Pbar_ref2.');

q_match2 = isequal(q_pred2, q_ref2);
bias_match2 = isequal(bias_pred2, bias_ref2);
P_rel_err2 = norm(P_pred2(:) - P_ref2(:)) / norm(P_ref2(:));
P_match2 = P_rel_err2 < 1e-12;
fprintf('Part 6 test 2 (Actuator): q_match=%s bias_match=%s P_match=%s rel_err=%.3e\n', ...
    string(q_match2), string(bias_match2), string(P_match2), P_rel_err2);

all_pass = q_match && bias_match && P_match && q_match2 && bias_match2 && P_match2;
fprintf('RESULT: %s\n', string(all_pass));
if ~all_pass, error('Part 6 time parity check failed'); end
