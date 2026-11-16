% Part 13 — Terma T1 failure modes (sad_qraukf.cpp:173-193)
% Sun exclusion cone, rate-dependent measurement-noise band, meas_sigma override.
% MATLAB Function block with #codegen.

function [q_valid_eff, r_base] = part13_terma(u, q_valid_in, q_obs)
%PART13_TERMA Terma T1 star-tracker failure modes (cpp:173-193).
%   [q_valid_eff, r_base] = part13_terma(u, q_valid_in, q_obs)
%
%   q_valid_eff - effective validity after sun-exclusion check
%   r_base      - base measurement-noise variance:
%                   meas_sigma^2 if meas_sigma > 0
%                 else rate-band value if st_rate > 0
%                 else q_obs
%
% Inputs:
%   u         - QraUkfInput (st_rate, sun_dir_b, sun_exclusion_deg, meas_sigma)
%   q_valid_in - raw q_valid flag (boolean)
%   q_obs     - default measurement-noise variance (double)
% Outputs:
%   q_valid_eff - boolean
%   r_base      - double (variance)
%
% Traces: sad_qraukf.cpp:173-193

% --- sun exclusion cone (cpp:173-179) ---
%#codegen
q_valid_eff = q_valid_in;
if norm(u.sun_dir_b) > 1e-9
    _sd = u.sun_dir_b / norm(u.sun_dir_b);
    _ce = cos(u.sun_exclusion_deg * pi / 180.0);
    if _sd(1) > _ce
        q_valid_eff = false;
    end
end

% --- rate-dependent measurement-noise base (cpp:180-191) ---
r_base = q_obs;
if u.meas_sigma > 0
    r_base = u.meas_sigma^2;
elseif u.st_rate > 0
    if u.st_rate <= 0.00872665        % 0.5 deg/s
        sig = 2.8e-6;
    elseif u.st_rate <= 0.0261799     % 1.5 deg/s
        sig = 8.1e-6;
    else
        sig = 2.9e-5;
    end
    sig = max(sig, 3.5e-6);
    r_base = sig^2;
end
end
