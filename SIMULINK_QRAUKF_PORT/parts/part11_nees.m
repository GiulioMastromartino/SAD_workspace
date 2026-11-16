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

% LDLT solve e' P^-1 e (cpp:550-554)
nees = part11_ldlt_quad(s.nees_P, e);

% attitude-only NEES (cpp:557-566)
P_att = s.nees_P(1:3,1:3);
nees_att = part11_ldlt_quad(P_att, e_att);
end

function val = part11_ldlt_quad(P, e)
% Symmetric LDLT solve, returning e' P^-1 e (cpp:550-554).
%
% MATLAB's ldl returns the *permuted* factorisation  P(p,p) = L*D*L', so the
% right-hand side has to be permuted as well:  e' P^-1 e = ep' (L D L')^-1 ep.
% (Ignoring p here was the bug that made NEES explode on well-conditioned P.)
try
    [L, D, p] = ldl(P, 'vector');
catch
    val = NaN;
    return;
end
if any(~isfinite(L(:))) || any(~isfinite(D(:)))
    val = NaN;
    return;
end
ep = e(p);
z  = L \ ep;      % forward:  L z = ep
y  = D \ z;       % diagonal: D y = z
w  = L.' \ y;     % backward: L' w = y
val = ep.' * w;
if ~isfinite(val)
    % Singular / indefinite factor: fall back to a direct solve.
    try
        val = e.' * (P \ e);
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
v = q(1:3);
n = norm(v);
if n < 1e-14
    c = zeros(3,1);
    return;
end
w = q(4);
if w < 0
    v = -v; w = -w;
end
ang = 2*atan2(n, w);
c = v * (ang/n);
end
