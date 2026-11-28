function [updated, rejected, downweighted, innov, nis, S, r_diag_out, ...
          jae_beta, jae_fault, q_out, bias_out, st_bias_out, P_out, w, ...
          bias_gated, reject_streak_out] = part4_meas(xs, zs, wM, wC, q, bias, ...
          st_bias, P, r_diag, q_meas, gate_sigma, huber_delta, ...
          gate_bias_sigma, reset_after, p0_att, p0_slow, p0_st, r_base, ...
          jae_fault_detect, jae_chi2_threshold, adapt, rho, r_min, r_max, ...
          reject_streak)
% Part 4 — Measurement update with hard gate + Huber weight + bias gate.
% Traces C++ golden: sad_qraukf.cpp:227-364 (measurement update in
% qraukf_step), assuming xs (Part 2), zs/wM/wC (Part 3) are built upstream.
%
%   227-243  sigma pass: zbar = wM*zs; S0 = wC*dz*dz'; Pxz = wC*(xs-xs0)*dz'
%   244-246  R0 = diag(r_diag); S = S0 + R0
%   250-271  innov = zbar; nis = innov*S\innov (pre-Huber); publish S/r_diag/nis
%   272-292  hard gate (gate_sigma): reject, jae_beta/jae_fault, reject_streak,
%            reset_after -> re-init q/P/r_diag from q_meas/r_base/p0_*
%   294-305  Huber weight w = huber_delta/sqrt(nis), clamped [1e-6, 1],
%            downweighted flag
%   310-312  Reff = R/w^2; Seff = S0 + Reff; nis_eff = innov*Seff\innov
%   323-325  Si = Seff\I; K = Pxz*Si; dx = -K*innov
%   329-336  bias gate (gate_bias_sigma): zero dx.tail, bias_gated, rejected
%   338-342  q = q (x) exp(dtheta); bias += dx.tail; P = P - K*Seff*K'
%   347-363  R adaptation EWMA (adapt && !bias_gated && w>0.999),
%            clamp [r_min, r_max] (same kernel as part5_radapt.m)
%
% Doubles only. innov/NIS bit-exact vs C++; matrix inverse via inv() matches
% C++ LLT inverse within rel_tol 1e-12.
%#codegen

nSP = size(zs, 2);

% ---- sigma pass (cpp:235-243) ----
zbar = zeros(3, 1);
S0 = zeros(3, 3);
Pxz = zeros(9, 3);
xs0 = xs(:, 1);
zbar = zs * wM;
for i = 1:nSP
    dz = zs(:, i) - zbar;
    S0 = S0 + wC(i) * (dz * dz.');
    Pxz = Pxz + wC(i) * ((xs(:, i) - xs0) * dz.');
end

% ---- innovation covariance (cpp:244-246) ----
R0 = diag(r_diag);
S = S0 + R0;

innov = zbar;

% ---- default outputs (cpp:164-166 defaults, carried through update) ----
updated = false;
rejected = false;
downweighted = false;
bias_gated = false;
w = 1.0;
nis = 0.0;
jae_beta = 0.0;
jae_fault = false;

q_out = q;
bias_out = bias;
st_bias_out = st_bias;
P_out = P;
r_diag_out = r_diag;
reject_streak_out = reject_streak;

% ---- finite guard + hard gate + Huber update (cpp:251-364) ----
if (all(all(isfinite(S))) && all(all(isfinite(Pxz))) && all(isfinite(innov)))

    Si = inv(S);
    nis = innov.' * (Si * innov);             % pre-Huber NIS (cpp:257)

    hard_reject = (gate_sigma > 0.0) && (nis > gate_sigma * gate_sigma); % cpp:273

    if hard_reject
        % ---- hard reject (cpp:274-292) ----
        rejected = true;
        reject_streak_out = reject_streak + 1;
        jae_beta = nis;
        jae_fault = jae_fault_detect && (nis > jae_chi2_threshold); % cpp:280
        if reject_streak_out > reset_after      % cpp:281-291 reset
            q_out = quat_normalize(q_meas);
            bias_out = zeros(3, 1);
            st_bias_out = zeros(3, 1);
            P_out = zeros(9, 9);
            P_out(1:3, 1:3) = p0_att * eye(3);
            P_out(4:6, 4:6) = p0_slow * eye(3);
            P_out(7:9, 7:9) = p0_st * eye(3);
            r_diag_out = r_base * ones(3, 1);
            reject_streak_out = 0;
        end
        % state unchanged: q_out/bias_out/P_out/r_diag_out keep defaults
    else
        % ---- accepted sample (cpp:294-364) ----
        reject_streak_out = 0;

        % Huber weight (cpp:297-305)
        if (huber_delta > 0.0) && (nis > huber_delta * huber_delta)
            w = huber_delta / sqrt(nis);
            if w < 1e-6
                w = 1e-6;
            elseif w > 1.0
                w = 1.0;
            end
            downweighted = true;
        end

        % Effective covariance and post-Huber NIS (cpp:310-312)
        Reff = diag(r_diag ./ (w * w));
        Seff = S0 + Reff;
        Si_eff = inv(Seff);
        nis_eff = innov.' * (Si_eff * innov);

        % JAE chi-square on the effective NIS (cpp:316-321)
        jae_beta = nis_eff;
        jae_fault = false;
        if jae_fault_detect && (nis_eff > jae_chi2_threshold)
            jae_fault = true;
        end

        % Kalman gain and correction (cpp:323-325)
        K = Pxz * Si_eff;
        dx = -K * innov;

        % bias gate on the slow state (cpp:329-336)
        if (gate_bias_sigma > 0.0) && (nis_eff > gate_bias_sigma * gate_bias_sigma)
            dx(4:6) = 0.0;
            bias_gated = true;
            rejected = true;
        end

        % state covariance update (cpp:338-342)
        dtheta = dx(1:3);
        q_out = quat_normalize(quat_mul(q, quat_from_rotvec(dtheta)));
        bias_out = bias + dx(4:6);
        st_bias_out = st_bias + dx(7:9);
        P_out = P - K * Seff * K.';
        P_out = 0.5 * (P_out + P_out.');

        updated = true;

        % on-line R adaptation EWMA (cpp:347-363)
        if adapt && (~bias_gated) && (w > 0.999)
            hp = [S0(1, 1); S0(2, 2); S0(3, 3)];
            target = innov .* innov + hp;
            r_diag_out = (1.0 - rho) * r_diag + rho * target;
            r_diag_out = min(max(r_diag_out, r_min), r_max);
        end
    end
else
    % non-finite guard (cpp:251-256): reject, keep state
    rejected = true;
    reject_streak_out = reject_streak + 1;
end

end

    function r = quat_mul(a, b)
    %#codegen
    r = zeros(4, 1);
    r(1) = a(4)*b(1) + a(1)*b(4) + a(2)*b(3) - a(3)*b(2);
    r(2) = a(4)*b(2) - a(1)*b(3) + a(2)*b(4) + a(3)*b(1);
    r(3) = a(4)*b(3) + a(1)*b(2) - a(2)*b(1) + a(3)*b(4);
    r(4) = a(4)*b(4) - a(1)*b(1) - a(2)*b(2) - a(3)*b(3);
end

function q = quat_from_rotvec(r)
%#codegen
a = norm(r);
if a < 1e-14
    q = [0; 0; 0; 1];
else
    s = sin(0.5 * a) / a;
    q = [r * s; cos(0.5 * a)];
end
end

function qn = quat_normalize(q)
%#codegen
n = norm(q);
if n < 1e-15
    qn = [0; 0; 0; 1];
else
    qn = q / n;
end
end
