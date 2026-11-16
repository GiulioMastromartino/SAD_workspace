% part8_nomrate_test.m — verify Part 8 nominal rate torque model matches C++
% Traces: sad_qraukf.cpp:504-528
% Checks: omega_nom matches C++ including sub-steps and rate bound

function omega_ref = nomrate_ref(omega_nom, torque_cmd, inertia, dt)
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
    omega_ref = omega_nom;
end

% ---- test case 1: normal operation, sub-stepping ----
omega_nom = [0.1; 0.2; 0.3];
torque_cmd = [0.5; -0.3; 0.1];
inertia = [10.0; 20.0; 30.0];
dt = 0.1;
omega_out = part8_nomrate(omega_nom, torque_cmd, inertia, dt);
omega_ref = nomrate_ref(omega_nom, torque_cmd, inertia, dt);
pass1 = isequal(omega_out, omega_ref);
fprintf('Part 8 test 1 (sub-steps): omega_match=%s\n', string(pass1));
fprintf('  omega_out = [% .6f, % .6f, % .6f]\n', omega_out(1), omega_out(2), omega_out(3));

% ---- test case 2: large dt, many sub-steps ----
dt = 1.0;
omega_out = part8_nomrate([0.0; 0.0; 0.0], [1.0; 0.0; 0.0], [1.0; 1.0; 1.0], dt);
omega_ref = nomrate_ref([0.0; 0.0; 0.0], [1.0; 0.0; 0.0], [1.0; 1.0; 1.0], dt);
pass2 = isequal(omega_out, omega_ref);
fprintf('Part 8 test 2 (dt=1s, 50 sub-steps): omega_match=%s\n', string(pass2));

% ---- test case 3: rate bound at 10 rad/s ----
omega_out = part8_nomrate([0.0; 0.0; 0.0], [1000.0; 0.0; 0.0], [1.0; 1.0; 1.0], 1.0);
omega_ref = nomrate_ref([0.0; 0.0; 0.0], [1000.0; 0.0; 0.0], [1.0; 1.0; 1.0], 1.0);
pass3 = isequal(omega_out, omega_ref) && norm(omega_out) <= 10.0;
fprintf('Part 8 test 3 (rate bound): omega_match=%s norm=%.6f <=10\n', string(pass3), norm(omega_out));

% ---- test case 4: NaN guard ----
omega_out = part8_nomrate([inf; 0.0; 0.0], [0.0; 0.0; 0.0], [1.0; 1.0; 1.0], 0.1);
omega_ref = nomrate_ref([inf; 0.0; 0.0], [0.0; 0.0; 0.0], [1.0; 1.0; 1.0], 0.1);
pass4 = isequal(omega_out, omega_ref);
fprintf('Part 8 test 4 (NaN guard): omega_match=%s\n', string(pass4));

all_pass = pass1 && pass2 && pass3 && pass4;
fprintf('RESULT: %s\n', string(all_pass));
if ~all_pass, error('Part 8 nomrate parity check failed'); end
