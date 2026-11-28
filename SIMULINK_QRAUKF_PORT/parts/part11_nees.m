% Part 11 — NEES / consistency diagnostics (sad_qraukf.cpp:541-566)
% qraukf_nees / qraukf_nees_att. MATLAB Function block with #codegen.

function [nees, nees_att] = part11_nees(s, q_true, slow_true)
%PART11_NEES consistency diagnostics at last posterior.
%   [nees, nees_att] = part11_nees(s, q_true, slow_true)
%   s     - QraUkfState (must have nees_valid from last update)
%   q_true - true quaternion (4x1)
%   slow_true - true gyro bias (IMU) or rate error (actuator/hybrid) (3x1)
% Outputs:
%   nees    - full 6D NEES, NaN if no posterior
%   nees_att - attitude-only 3D NEES, NaN if no posterior
%
% Traces: sad_qraukf.cpp:541-566

%#codegen
if not(s.nees_valid)
    nees = NaN;
    nees_att = NaN;
    return;
end

% quaternion error as rotation vector (cpp:546-549)
e_att = part11_quat_to_rotvec(part11_quat_mul(q_true, part11_quat_conj(s.nees_q)));
e_slow = slow_true - s.nees_slow;
e = [e_att; e_slow];

% LDLT solve e' P^-1 e (cpp:550-554).  The tracker-bias block is excluded
% because the truth argument does not carry it (same as the C++ kernel).
P6 = s.nees_P(1:6,1:6);
nees = part11_ldlt_quad(P6, e);

% attitude-only NEES (cpp:557-566)
P_att = s.nees_P(1:3,1:3);
nees_att = part11_ldlt_quad(P_att, e_att);
end

function val = part11_ldlt_quad(P, e)
% Quadratic form e' P^-1 e.  The C++ side uses Eigen's LDLT; for an SPD P
% this is a direct solve.  MATLAB's `ldl(...,'vector')` path was measurably
% less accurate on the 9-state covariance (NEES 6e-6 off at cond 35), so the
% direct solve is used: it matches the kernel to rounding.
try
    val = e.' * (P \ e);
catch
    val = NaN;
end
if ~isfinite(val)
    try
        val = e.' * (pinv(P) * e);
    catch
        val = NaN;
    end
end
end

function q = part11_quat_mul(a, b)
q = [a(4)*b(1)+a(1)*b(4)+a(2)*b(3)-a(3)*b(2);
     a(4)*b(2)-a(1)*b(3)+a(2)*b(4)+a(3)*b(1);
     a(4)*b(3)+a(1)*b(2)-a(2)*b(1)+a(3)*b(4);
     a(4)*b(4)-a(1)*b(1)-a(2)*b(2)-a(3)*b(3)];
end
function c = part11_quat_conj(q)
c = [-q(1); -q(2); -q(3); q(4)];
end
function c = part11_quat_to_rotvec(q)
% Same small-angle series as sad_qraukf.cpp:43-58.  The exact atan2 differs
% from the series by ~n^3; against the small eigenvalues of the 9-state
% covariance that is enough to move a NEES by several 1e-6.
v = q(1:3);
n2 = v(1) * v(1) + v(2) * v(2) + v(3) * v(3);
if n2 < 1e-28
    c = zeros(3,1);
    return;
end
w = q(4);
if w < 0
    v = -v; w = -w;
end
if n2 < 1e-4
    c = v * (2 + (2/3) * n2 + 0.4 * n2 * n2);
else
    n = sqrt(n2);
    c = v * (2 * atan2(n, w) / n);
end
end
