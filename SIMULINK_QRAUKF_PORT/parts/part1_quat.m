function y = part1_quat(op, a, b)
%#codegen
% Part 1 — Quaternion helpers for the QRAUKF Simulink port (base blocks only).
%
% Implements qmul(a,b), qconj(q), qnormalize(q), quat_from_rotvec(r),
% quat_to_rotvec(q).  Quaternions are scalar-last [x,y,z,w], Hamilton product.
%
% Bit-exact with the golden C++:
%   sad_qraukf.cpp:26-41   quat_from_rotvec, quat_to_rotvec_impl
%   sad_types.h:23-34      quat_mul, quat_conj, quat_normalize
%   sad_qraukf.cpp:109-111 usage (quat_mul, quat_conj, quat_normalize)
%
% Norms are computed as a manual sequential sum of squares plus sqrt (matching
% Eigen's fixed-size Vector norm) rather than MATLAB's scaled norm(), so the
% results stay bit-exact with the C++ libm calls.
%
% Inputs:
%   op  - 'qmul' | 'qconj' | 'qnormalize' | 'quat_from_rotvec' | 'quat_to_rotvec'
%   a   - first quaternion/rotvec (1x4 double or 1x3 double)
%   b   - second quaternion for qmul (1x4 double); unused otherwise
% Output:
%   y   - result quaternion (1x4 double) or rotvec (1x3 double)

switch op
    case 'qmul'
        y = quat_mul(a, b);
    case 'qconj'
        y = quat_conj(a);
    case 'qnormalize'
        y = quat_normalize(a);
    case 'quat_from_rotvec'
        y = quat_from_rotvec(a);
    case 'quat_to_rotvec'
        y = quat_to_rotvec(a);
    otherwise
        error('part1_quat: unknown op %s', op);
end
end

%% ---------------- quat_mul (sad_types.h:23-31) --------------------------
function r = quat_mul(a, b)
%#codegen
% a * b, scalar-last [x,y,z,w].  Bit-exact with sad_types.h:23-31.
r = zeros(1, 4);
r(1) = a(4)*b(1) + a(1)*b(4) + a(2)*b(3) - a(3)*b(2);
r(2) = a(4)*b(2) - a(1)*b(3) + a(2)*b(4) + a(3)*b(1);
r(3) = a(4)*b(3) + a(1)*b(2) - a(2)*b(1) + a(3)*b(4);
r(4) = a(4)*b(4) - a(1)*b(1) - a(2)*b(2) - a(3)*b(3);
end

%% ---------------- quat_conj (sad_types.h:32) ----------------------------
function r = quat_conj(q)
%#codegen
% Bit-exact with sad_types.h:32.
r = zeros(1, 4);
r(1) = -q(1);
r(2) = -q(2);
r(3) = -q(3);
r(4) =  q(4);
end

%% ---------------- quat_normalize (sad_types.h:34) -----------------------
function r = quat_normalize(q)
%#codegen
% Bit-exact with sad_types.h:34 (threshold n < 1e-15 -> identity).
n = quat_norm(q);
if n < 1e-15
    r = [0 0 0 1];
else
    r = q ./ n;
end
end

function n = quat_norm(q)
%#codegen
% Manual sequential sum of squares + sqrt (Eigen fixed-size Vector norm).
n = sqrt(q(1)*q(1) + q(2)*q(2) + q(3)*q(3) + q(4)*q(4));
end

%% ---------------- quat_from_rotvec (sad_qraukf.cpp:26-31) ---------------
function r = quat_from_rotvec(v)
%#codegen
% Bit-exact with sad_qraukf.cpp:26-31 (threshold a < 1e-14 -> identity).
a = vec3norm(v);
if a < 1e-14
    r = [0 0 0 1];
else
    s = sin(0.5 * a) / a;
    r = zeros(1, 4);
    r(1) = v(1) * s;
    r(2) = v(2) * s;
    r(3) = v(3) * s;
    r(4) = cos(0.5 * a);
end
end

%% ---------------- quat_to_rotvec (sad_qraukf.cpp:33-41) -----------------
function r = quat_to_rotvec(q)
%#codegen
% Bit-exact with sad_qraukf.cpp:33-41 (shortest path, threshold n < 1e-14).
r = zeros(1, 3);
vx = q(1); vy = q(2); vz = q(3);
n = vec3norm([vx vy vz]);
if n < 1e-14
    r = [0 0 0];
    return;
end
w = q(4);
if w < 0.0
    vx = -vx; vy = -vy; vz = -vz;
    w = -w;
end
ang = 2.0 * atan2(n, w);
k = ang / n;
r(1) = vx * k;
r(2) = vy * k;
r(3) = vz * k;
end

function n = vec3norm(v)
%#codegen
% Manual sequential sum of squares + sqrt (Eigen fixed-size Vector norm).
n = sqrt(v(1)*v(1) + v(2)*v(2) + v(3)*v(3));
end
