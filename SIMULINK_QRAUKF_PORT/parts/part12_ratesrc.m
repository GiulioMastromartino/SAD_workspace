% Part 12 — Rate source switch (sad_qraukf.h:67-68, cpp:161-163, 368-394)
% omega_hat per rate source + IMU rate measurement update.
% MATLAB Function block with #codegen.

function [omega_hat, s, y] = part12_ratesrc(u, s, y)
%PART12_RATESRC rate-source selection and IMU rate measurement.
%   [omega_hat, s, y] = part12_ratesrc(u, s, y)
%
% omega_hat (cpp:161-163):
%   Imu      -> omega_meas - bias
%   Actuator -> omega_nom + bias
%   Hybrid   -> omega_nom + bias
%
% IMU rate measurement update (cpp:368-394) when rate_source == ImuAndActuator
%   z = omega_meas - omega_nom
%   S = P.bottomRight(3,3) + r_rate*I
%   innov = z - bias
%   gate_rate_sigma check; if accept: K = Pbb * S^-1, bias += dx.tail, P -= K*S*K'
%
% Inputs:
%   u   - QraUkfInput
%   s   - QraUkfState
%   y   - QraUkfOutput (pass-through, updated in place)
% Outputs:
%   omega_hat - estimated body rate (3x1)
%   s         - updated QraUkfState
%   y         - updated QraUkfOutput

%#codegen
isImu = s.params.rate_source == 0;
isAct = s.params.rate_source == 1;
isHyb = s.params.rate_source == 2;

% omega_hat (cpp:161-163)
if isImu
    omega_hat = u.omega_meas - s.bias;
else
    omega_hat = s.omega_nom + s.bias;
end

% IMU rate measurement against model (cpp:368-394) — hybrid only
if isHyb && s.initialized
    z = u.omega_meas - s.omega_nom;
    S = s.P(4:6,4:6) + s.params.r_rate * eye(3);
    Pbb = s.P(:,4:6);
    innov = (z - s.bias)';

    accept = true;
    if s.params.gate_rate_sigma > 0
        nis = innov * (S \ innov');
        accept = (nis <= s.params.gate_rate_sigma^2);
    end

    if accept
        Si = S \ eye(3);
        K = Pbb * Si;
        dx = K * innov';
        s.bias = s.bias + dx(4:6);
        s.P = s.P - K * S * K';
        s.P = 0.5 * (s.P + s.P');
        s.measurements_used = s.measurements_used + 1;
        y.updated = true;
        s = part12_store_nees(s);
    else
        s.measurements_rejected = s.measurements_rejected + 1;
        y.rejected = true;
    end
end
end

function s = part12_store_nees(s)
s.nees_q = s.q;
s.nees_slow = s.bias;
s.nees_omega_nom = s.omega_nom;
s.nees_P = s.P;
s.nees_valid = true;
end
