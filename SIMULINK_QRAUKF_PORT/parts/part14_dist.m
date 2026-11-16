% Part 14 — Disturbance feedforward (sad_qraukf.cpp:405-450, dynamics/sad_disturbance.h)
% Onboard gravity-gradient torque with wrong nominal inertia.
% MATLAB Function block with #codegen.

function [tau_dist, inv_I_wrong, alpha_dist] = part14_dist(u, s)
%PART14_DIST disturbance-torque feedforward (cpp:405-450).
%   [tau_dist, inv_I_wrong, alpha_dist] = part14_dist(u, s)
%
%   If disturbance_feedforward && disturbance_enabled && rate_source == Imu
%     && |r_orbit_i| > 0:
%       I_wrong = I * (1 + inertia_error_pct)
%       inv_I_wrong = 1 ./ I_wrong
%       tau_dist = gravity_gradient_torque(q_hat, r_orbit_i, I_wrong,
%                                          mu, earth_radius)
%       alpha_dist = inv_I_wrong .* tau_dist * dt / 2   (added to rate w)
%   Else:
%       tau_dist = 0, inv_I_wrong = 0, alpha_dist = 0
%
% Inputs:
%   u   - QraUkfInput (r_orbit_i, disturbance_enabled, dt)
%   s   - QraUkfState (params: inertia, disturbance_feedforward,
%                       inertia_error_pct; q = estimated attitude)
% Outputs:
%   tau_dist      - disturbance torque [N m] (3x1)
%   inv_I_wrong   - 1 ./ I_wrong (3x1)
%   alpha_dist    - angular acceleration contribution [rad/s] (3x1)
%
% Traces: sad_qraukf.cpp:405-450

%#codegen
mu = 3.986004418e14;        % Earth [m^3/s^2]
earth_radius = 6378.137e3;  % [m]

tau_dist = zeros(3,1);
inv_I_wrong = zeros(3,1);
alpha_dist = zeros(3,1);

do_ff = s.params.disturbance_feedforward && u.disturbance_enabled ...
    && (s.params.rate_source == 0) ...
    && norm(u.r_orbit_i) > 0.0;

if do_ff
    % deliberately wrong nominal inertia (cpp:413-416)
    I_wrong_vec = s.params.inertia .* (1.0 + s.params.inertia_error_pct);
    inv_I_wrong = [1/I_wrong_vec(1); 1/I_wrong_vec(2); 1/I_wrong_vec(3)];

    % gravity-gradient torque in body frame (cpp:424-433)
    % q_bi = s.q (estimated attitude, never truth)
    % r_i = u.r_orbit_i
    tau_dist = part14_gravity_gradient(s.q, u.r_orbit_i, I_wrong_vec, mu, earth_radius);

    % alpha = I^-1 * tau, applied as average over [t, t+dt] (cpp:448-449)
    alpha_dist = inv_I_wrong .* tau_dist * u.dt * 0.5;
end
end

function tau = part14_gravity_gradient(q_bi, r_i, I_wrong, mu, earth_radius)
% Gravity-gradient torque on a rigid body, in the body frame.
%   tau = 3 * mu / |r|^5 * (r_b x (I * r_b)),  r_b = quat_to_dcm(q_bi) * r_i
% Mirrors dynamics/sad_disturbance.cpp:51-62 exactly, including the 1e3 m
% floor on |r| (the unclamped r_i still feeds r_b).

r_norm = norm(r_i);
if r_norm < 1e3
    r_norm = 1e3;
end

% r_b = C_bi * r_i  (passive rotation, inertial -> body)
r_b = part14_quat_to_dcm(q_bi) * r_i;

% I * r_b (diagonal inertia)
Ir = [I_wrong(1)*r_b(1); I_wrong(2)*r_b(2); I_wrong(3)*r_b(3)];

% r_b x (I * r_b)
cross_term = [r_b(2)*Ir(3) - r_b(3)*Ir(2);
              r_b(3)*Ir(1) - r_b(1)*Ir(3);
              r_b(1)*Ir(2) - r_b(2)*Ir(1)];

% torque in body frame
tau = (3.0 * mu / (r_norm^5)) * cross_term;
end

function R = part14_quat_to_dcm(q)
% sad_types.h quat_to_dcm: body-from-inertial (passive) rotation matrix.
x = q(1); y = q(2); z = q(3); w = q(4);
R = [1 - 2*(y*y + z*z), 2*(x*y + z*w),     2*(x*z - y*w);
     2*(x*y - z*w),     1 - 2*(x*x + z*z), 2*(y*z + x*w);
     2*(x*z + y*w),     2*(y*z - x*w),     1 - 2*(x*x + y*y)];
end
