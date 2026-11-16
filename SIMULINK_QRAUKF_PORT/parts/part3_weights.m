% ===========================================================================
% part3_weights.m — Simulink MATLAB Function (Part 3: scaled-UKF weights)
% Traces: sad_qraukf.cpp:196-206
%
% [lambda, c, wM, wC] = part3_weights(alpha, beta, kappa, kN)
%
%   lambda = alpha^2 * (kN + kappa) - kN          (cpp:197)
%   c      = kN + lambda                          (cpp:198)
%   wM(1)  = lambda / c                           (cpp:201, index 0)
%   wC(1)  = wM(1) + (1 - alpha^2 + beta)         (cpp:202, index 0)
%   wM(i)  = 1 / (2 * c)                          (cpp:204, indices 1:12)
%   wC(i)  = wM(i)                                (cpp:205, indices 1:12)
%
% Basilisk / sunlineUKF convention.  sum(wM) == 1; wM(2:end) == wC(2:end).
% Outputs wM, wC are (2*kN+1)-by-1 column vectors (MATLAB 1-based indexing
% of the C++ wM[0..12] / wC[0..12] arrays).
%
% Double precision only. #codegen for Simulink Coder / Embedded Coder.
% ===========================================================================
%#codegen

function [lambda, c, wM, wC] = part3_weights(alpha, beta, kappa, kN)
%#codegen
    % Part 3 traces sad_qraukf.cpp:196-206 (scaled-UKF weights)
    kSP = 2 * kN + 1;   % 13 sigma points for kN = 6

    lambda = alpha * alpha * (kN + kappa) - kN;
    c      = kN + lambda;

    wM = zeros(kSP, 1);
    wC = zeros(kSP, 1);

    wM(1) = lambda / c;
    wC(1) = wM(1) + (1.0 - alpha * alpha + beta);

    for i = 2:kSP
        wM(i) = 1.0 / (2.0 * c);
        wC(i) = wM(i);
    end
end
