function [r_diag_out, q_factor_out] = part5_radapt(r_diag_in, innov, s0_diag, ...
          adapt, bias_gated, w, rho, r_min, r_max)
% Part 5 — On-line R adaptation EWMA.
% Traces C++ golden: sad_qraukf.cpp:353-363.
%
%   r_diag = (1-rho)*r_diag + rho*(innov.^2 + diag(S0)), clamped [r_min, r_max],
%   only when adapt && !bias_gated && w > 0.999.
%   q_factor held at 1.0 (Q fixed from gyro spec, decoupled from R).
%
% Doubles only; bit-exact vs C++ EWMA.
%#codegen

r_diag_out = r_diag_in;
q_factor_out = 1.0;

if adapt && (~bias_gated) && (w > 0.999)
    target = innov .* innov + s0_diag;
    r_diag_out = (1.0 - rho) * r_diag_in + rho * target;
    r_diag_out = min(max(r_diag_out, r_min), r_max);  % clamp_vec (cpp:22-24)
end
end
