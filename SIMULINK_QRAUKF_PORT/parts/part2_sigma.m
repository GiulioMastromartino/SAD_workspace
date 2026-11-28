% ===========================================================================
% part2_sigma.m — Simulink MATLAB Function (Part 2: sigma points + PSD clamp)
% Traces: sad_qraukf.cpp:56-100   (psd_clamp + build_sigma)
%         sad_qraukf.cpp:26-31    (quat_from_rotvec)
%         sad_types.h:23-34       (quat_mul, quat_normalize)
%
% Inputs:
%   q  - 4x1 nominal quaternion [x y z w], scalar-last, Hamilton product
%   b  - 3x1 gyro bias / rate error (slow state)
%   P  - 6x6 covariance in the local tangent at (q, b)
%   c  - scaled-UKF scaling, c = kN + lambda (scalar, c > 0)
% Outputs:
%   xs - 13x6 tangent sigma points
%        row 1  : nominal [0 0 0 b(1:3)]
%        rows 2:7 : nominal + sqrt(c) * L(:, i),  i = 1:6
%        rows 8:13: nominal - sqrt(c) * L(:, i),  i = 1:6
%   qs - 13x4 unit quaternion of each sigma point:
%        qs(i,:) = normalize( q (x) exp(0.5 * dtheta_i) ),
%        dtheta_i = xs(i, 1:3)
%
% Cholesky path mirrors Eigen LLT::matrixL() (lower factor, P = L*L'):
%   chol(P,'lower') -> on failure, psd_clamp eigendecomposition fallback
%   (cpp:77-88) -> final fallback 1e-12 * I (cpp:84-87).
%
% Double precision only. #codegen for Simulink Coder / Embedded Coder.
% ===========================================================================
%#codegen

function [xs, qs] = part2_sigma(q, b, bst, P, c)
%#codegen
    % Part 2 traces sad_qraukf.cpp:56-100 (psd_clamp + build_sigma)
    kN = 9;
    kSP = 2 * kN + 1;   % 19 sigma points

    % Symmetrise input covariance, exactly as C++: Ps = 0.5 * (P + P')
    Ps = 0.5 * (P + P.');

    % Lower Cholesky factor with LLT fallback path (cpp:77-88)
    L = chol_llt(Ps);

    sqrtc = sqrt(c);

    % Column 0: nominal sigma point [0 0 0 b]
    xs = zeros(kSP, 9);
    xs(1, 4) = b(1);
    xs(1, 5) = b(2);
    xs(1, 6) = b(3);
    xs(1, 7) = bst(1);
    xs(1, 8) = bst(2);
    xs(1, 9) = bst(3);

    % Columns 1:kN and kN+1:2*kN: +/- sqrt(c) * L(:, i)
    for i = 1:kN
        d = sqrtc * L(:, i);
        xs(1 + i, :)      = xs(1, :) + d.';
        xs(1 + kN + i, :) = xs(1, :) - d.';
    end

    % Quaternion of each sigma point: q_i = normalize(q (x) exp(0.5 dtheta_i))
    for i = 1:kSP
        dtheta = xs(i, 1:3).';
        qs(i, :) = quat_normalize_m(quat_mul_m(q, quat_from_rotvec_m(dtheta)));
    end
end

% ---------------------------------------------------------------------------
% psd_clamp — symmetric PSD clamp via eigendecomposition
% Traces: sad_qraukf.cpp:56-72
%   S = 0.5 * (P + P'); eigen-decompose; clamp eigenvalues below floor
%   (or non-finite) to floor; rebuild V * diag(ev) * V'.
%   Non-finite input or solver failure -> floor * I.
% ---------------------------------------------------------------------------
function S = psd_clamp(P, floor)
%#codegen
    if nargin < 2 || isempty(floor)
        floor = 1e-18;
    end

    S = 0.5 * (P + P.');

    if ~all(all(isfinite(S)))
        S = floor * eye(9);
        return;
    end

    [V, D] = eig(S);
    ev = diag(D);
    changed = false;
    for i = 1:9
        if (~isfinite(ev(i))) || (ev(i) < floor)
            ev(i) = floor;
            changed = true;
        end
    end

    if changed
        S = V * diag(ev) * V.';
    end
end

% ---------------------------------------------------------------------------
% chol_llt — lower Cholesky factor mirroring Eigen LLT
%   chol(P,'lower'); on failure psd_clamp then chol again;
%   final fallback 1e-12 * I (cpp:77-88).
% ---------------------------------------------------------------------------
function L = chol_llt(P)
%#codegen
    try
        L = chol(P, 'lower');
    catch
        Pc = psd_clamp(P, 1e-18);
        try
            L = chol(Pc, 'lower');
        catch
            L = chol(1e-12 * eye(9), 'lower');
        end
    end
end

% ---------------------------------------------------------------------------
% Local quaternion helpers mirroring sad_types.h:23-34 and
% sad_qraukf.cpp:26-31 (quat_from_rotvec). Scalar-last Hamilton convention.
% ---------------------------------------------------------------------------
function r = quat_mul_m(a, b)
%#codegen
    r = zeros(4, 1);
    r(1) = a(4) * b(1) + a(1) * b(4) + a(2) * b(3) - a(3) * b(2);
    r(2) = a(4) * b(2) - a(1) * b(3) + a(2) * b(4) + a(3) * b(1);
    r(3) = a(4) * b(3) + a(1) * b(2) - a(2) * b(1) + a(3) * b(4);
    r(4) = a(4) * b(4) - a(1) * b(1) - a(2) * b(2) - a(3) * b(3);
end

function r = quat_from_rotvec_m(v)
%#codegen
    a = norm(v);
    if a < 1e-14
        r = [0; 0; 0; 1];
        return;
    end
    s = sin(0.5 * a) / a;
    r = [v(1) * s; v(2) * s; v(3) * s; cos(0.5 * a)];
end

function qn = quat_normalize_m(q)
%#codegen
    n = norm(q);
    if n < 1e-15
        qn = [0; 0; 0; 1];
        return;
    end
    qn = q / n;
end
