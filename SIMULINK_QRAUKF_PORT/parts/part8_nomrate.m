function omega_nom_out = part8_nomrate(omega_nom, torque_cmd, inertia, dt)
%#codegen
%
% Part 8 — Nominal rate torque model
% Traces: sad_qraukf.cpp:504-528
%
% Sub-stepped Euler integration of the nominal rate:
%   nsub = max(1, ceil(dt / 0.02))
%   h = dt / nsub
%   loop nsub times:
%     Iw = I .* omega_nom
%     tq = torque_cmd - cross(omega_nom, Iw)
%     wdot = tq ./ I
%     omega_nom += wdot * h
%     bound |omega_nom| <= 10
%     NaN guard
%
% Inputs: omega_nom(3x1), torque_cmd(3x1), inertia(3x1), dt
% Outputs: omega_nom_out(3x1)

    nsub = max(1, ceil(dt / 0.02));
    h = dt / nsub;

    for k = 1:nsub
        Iw = inertia .* omega_nom;
        tq = torque_cmd - cross(omega_nom, Iw);
        wdot = tq ./ inertia;
        omega_nom = omega_nom + wdot * h;
        n = norm(omega_nom);
        if ~isfinite(n)
            omega_nom = zeros(3, 1);
            break;
        end
        if n > 10.0
            omega_nom = omega_nom * (10.0 / n);
        end
    end

    omega_nom_out = omega_nom;
end
