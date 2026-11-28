% Part 9 — qraukf_step orchestrator (sad_qraukf.cpp:155-539)
% Update-then-predict order per C++ step.  Ties parts 1-8 + 12-14 together.
% MATLAB Function block: [y, s] = part9_orch(u, s)
%
% Self-contained on purpose: a MATLAB Function block cannot rely on sibling
% files being on the codegen path, so the quaternion primitives, the sigma
% builder and the PSD clamp are inlined at the bottom of this file.  They are
% character-for-character the same expressions as part1_quat.m / part2_sigma.m
% / part14_dist.m; the parity harness (matlab/qraukf_parity.m) checks that
% this composition reproduces the C++ kernel step for step.
%
% rate_source is the numeric enum of the C++ header (sad_qraukf.h:67):
%   0 = Imu, 1 = Actuator, 2 = ImuAndActuator

function [y, s] = part9_orch(u, s)
%#codegen
kN = 9;
kSP = 2 * kN + 1;

% ---- output defaults (cpp:159-171) --------------------------------------
y.q_hat = s.q;
y.bias_hat = s.bias;
y.st_bias_hat = s.st_bias;
if s.params.rate_source == 0
    y.omega_hat = u.omega_meas - s.bias;
else
    y.omega_hat = s.omega_nom + s.bias;
end
y.updated = false;
y.rejected = false;
y.downweighted = false;
y.coasting = false;
y.coast_steps = s.coast_steps;
% Assigned in QraUkfOutput element order: a MATLAB Function block requires the
% struct fields to be created in the same order the bus declares them (the
% code generator reports "not preceded by an assignment to ..." otherwise).
y.jae_fault = false;
y.jae_beta = 0.0;
y.innov_valid = false;
y.innov = zeros(3, 1);
y.r_diag = zeros(3, 1);   % C++ default: only filled when a measurement enters
y.S = zeros(3);
y.nis = 0.0;
s.last_nis_valid = false;
s.nees_valid = false;

% ---- Terma T1: effective validity (cpp:173-179) -------------------------
q_valid_eff = u.q_valid;
sn = sqrt(u.sun_dir_b(1) * u.sun_dir_b(1) + u.sun_dir_b(2) * u.sun_dir_b(2) + ...
             u.sun_dir_b(3) * u.sun_dir_b(3));
if sn > 1e-9
    sd = u.sun_dir_b / sn;
    ce = cos(u.sun_exclusion_deg * 3.14159265358979323846 / 180.0);
    if sd(1) > ce
        q_valid_eff = false;
    end
end

% ---- Terma T1: rate-dependent measurement-noise base (cpp:180-191) ------
r_base = s.params.q_obs;
if u.meas_sigma > 0.0
    r_base = u.meas_sigma * u.meas_sigma;
elseif u.st_rate > 0.0
    if u.st_rate <= 0.00872665
        sig = 2.8e-6;
    elseif u.st_rate <= 0.0261799
        sig = 8.1e-6;
    else
        sig = 2.9e-5;
    end
    if sig < 3.5e-6
        sig = 3.5e-6;
    end
    r_base = sig * sig;
end

if ~s.params.enabled
    return;
end

% ---- scaled-UKF weights (cpp:196-206) -----------------------------------
lambda = s.params.alpha * s.params.alpha * (kN + s.params.kappa) - kN;
c = kN + lambda;
if ~(c > 1e-12)
    return;
end
wM = zeros(kSP, 1);
wC = zeros(kSP, 1);
wM(1) = lambda / c;
wC(1) = wM(1) + (1.0 - s.params.alpha * s.params.alpha + s.params.beta);
for i = 2:kSP
    wM(i) = 1.0 / (2.0 * c);
    wC(i) = wM(i);
end

% ---- first measurement: initialise the attitude (cpp:208-224) -----------
if ~s.initialized
    if q_valid_eff
        s.q = qnorm9(u.q_meas);
        s.bias = zeros(3, 1);
        s.st_bias = zeros(3, 1);
        s.P = zeros(9);
        s.P(1:3, 1:3) = s.params.p0_att * eye(3);
        if s.params.rate_source == 1
            p0_slow = s.params.p0_rate;
        else
            p0_slow = s.params.p0_bias;
        end
        s.P(4:6, 4:6) = p0_slow * eye(3);
        s.P(7:9, 7:9) = s.params.p0_st * eye(3);
        s.r_diag = [r_base; r_base; r_base];
        s.q_factor = 1.0;
        s.initialized = true;
        s.measurements_used = s.measurements_used + 1;
        y.updated = true;
        s = store_nees(s);
    end
elseif q_valid_eff
    % ---- measurement update (cpp:225-364) -------------------------------
    [xs, qs] = build_sigma(s.q, s.bias, s.st_bias, s.P, c, kN, kSP);

    zs = zeros(3, kSP);
    for i = 1:kSP
        bst_i = xs(7:9, i);
        q_meas_i = qmul(u.q_meas, qconj(from_rotvec(-bst_i)));
        zs(:, i) = q_to_rotvec(qmul(q_meas_i, qconj(qs(:, i))));
    end
    zbar = zeros(3, 1);
    for i = 1:kSP
        zbar = zbar + wM(i) * zs(:, i);
    end
    S0 = zeros(3);
    Pxz = zeros(9, 3);
    for i = 1:kSP
        dz = zs(:, i) - zbar;
        S0 = S0 + wC(i) * (dz * dz.');
        Pxz = Pxz + wC(i) * ((xs(:, i) - xs(:, 1)) * dz.');
    end
    S = S0;
    R0 = diag(s.r_diag);
    S = S + R0;

    innov = zbar;

    if ~all(isfinite(S(:))) || ~all(isfinite(Pxz(:))) || ~all(isfinite(innov))
        s.measurements_rejected = s.measurements_rejected + 1;
        s.reject_streak = s.reject_streak + 1;
        y.rejected = true;
        return;
    end

    nis_raw = innov.' * (S \ innov);
    s.last_nis = nis_raw;
    s.last_nis_valid = true;
    s.last_innov = innov;
    s.last_r_diag = s.r_diag;
    s.last_S = S;
    y.innov_valid = true;
    y.innov = innov;
    y.r_diag = s.r_diag;
    y.S = S;
    y.nis = nis_raw;

    hard_reject = false;
    if s.params.gate_sigma > 0.0 && nis_raw > s.params.gate_sigma * s.params.gate_sigma
        hard_reject = true;
        s.measurements_rejected = s.measurements_rejected + 1;
        s.reject_streak = s.reject_streak + 1;
        y.rejected = true;
        y.jae_beta = nis_raw;
        y.jae_fault = s.params.jae_fault_detect && ...
            (nis_raw > s.params.jae_chi2_threshold);
        mag = sqrt(innov(1) * innov(1) + innov(2) * innov(2) + innov(3) * innov(3));
        pmag = sqrt(s.prev_reject_innov(1) * s.prev_reject_innov(1) + ...
                    s.prev_reject_innov(2) * s.prev_reject_innov(2) + ...
                    s.prev_reject_innov(3) * s.prev_reject_innov(3));
        agree_tol = s.params.reset_consistent_tol * max(mag, pmag);
        diff = innov - s.prev_reject_innov;
        agrees = (s.reject_streak > 1) && ...
                 (sqrt(diff(1) * diff(1) + diff(2) * diff(2) + diff(3) * diff(3)) < agree_tol);
        if agrees
            s.consistent_rejects = s.consistent_rejects + 1;
        else
            s.consistent_rejects = 0;
        end
        s.prev_reject_innov = innov;
        reset_now = (s.reject_streak > s.reset_after) || ...
                    (s.params.reset_consistent_after > 0 && ...
                     s.consistent_rejects >= s.params.reset_consistent_after);
        if reset_now
            s.q = qnorm9(u.q_meas);
            s.bias = zeros(3, 1);
            s.st_bias = zeros(3, 1);
            s.P = zeros(9);
            s.P(1:3, 1:3) = s.params.p0_att * eye(3);
            if s.params.rate_source == 1
                p0_slow = s.params.p0_rate;
            else
                p0_slow = s.params.p0_bias;
            end
            s.P(4:6, 4:6) = p0_slow * eye(3);
            s.P(7:9, 7:9) = s.params.p0_st * eye(3);
            s.r_diag = [r_base; r_base; r_base];
            s.q_factor = 1.0;
            s.reject_streak = 0;
            s.consistent_rejects = 0;
            s.prev_reject_innov = zeros(3, 1);
        end
    end

    if ~hard_reject
        s.reject_streak = 0;
        s.consistent_rejects = 0;
        s.prev_reject_innov = zeros(3, 1);
        % Huber information weight (cpp:296-305)
        w = 1.0;
        if s.params.huber_delta > 0.0 && nis_raw > s.params.huber_delta * s.params.huber_delta
            w = s.params.huber_delta / sqrt(nis_raw);
            if w < 1e-6
                w = 1e-6;
            elseif w > 1.0
                w = 1.0;
            end
            y.downweighted = true;
            s.last_downweighted = true;
        else
            s.last_downweighted = false;
        end

        Reff = diag(s.r_diag ./ (w * w));
        Seff = S0 + Reff;
        nis = innov.' * (Seff \ innov);
        y.jae_beta = nis;
        y.jae_fault = false;
        if s.params.jae_fault_detect && nis > s.params.jae_chi2_threshold
            y.jae_fault = true;
            s.measurements_rejected = s.measurements_rejected + 1;
        end

        K = Pxz * (Seff \ eye(3));
        dx = -K * innov;

        bias_gated = false;
        dx_all = -K * innov;
        if s.params.gate_bias_sigma > 0.0 && ...
                nis > s.params.gate_bias_sigma * s.params.gate_bias_sigma
            % complete assignment, not a partial write: codegen rejects
            % creating an array through subscripted assignment
            dx = [dx_all(1:3); 0.0; 0.0; 0.0; dx_all(7:9)];
            bias_gated = true;
            s.measurements_rejected = s.measurements_rejected + 1;
            y.rejected = true;
        else
            dx = dx_all;
        end

        s.q = qnorm9(qmul(s.q, from_rotvec(dx(1:3))));
        s.bias = s.bias + dx(4:6);
        s.st_bias = s.st_bias + dx(7:9);
        s.P = s.P - K * Seff * K.';
        s.P = 0.5 * (s.P + s.P.');
        s.measurements_used = s.measurements_used + 1;
        y.updated = true;
        s = store_nees(s);

        % on-line adaptation (cpp:347-363): R only, Q is fixed from the spec
        if s.params.adapt && ~bias_gated && w > 0.999
            hp = [S0(1, 1); S0(2, 2); S0(3, 3)];
            target = innov .* innov + hp;
            s.r_diag = (1.0 - s.params.rho) * s.r_diag + s.params.rho * target;
            s.r_diag = min(max(s.r_diag, s.params.r_min), s.params.r_max);
        end
    end
end

% ---- the rate measurement (IMU against the model) (cpp:368-394) ---------
if s.params.rate_source == 2 && s.initialized
    z = u.omega_meas - s.omega_nom;
    Sr = s.P(4:6, 4:6) + s.params.r_rate * eye(3);
    Pbb = s.P(:, 4:6);
    innovr = z - s.bias;
    accept = true;
    if s.params.gate_rate_sigma > 0.0
        nisr = innovr.' * (Sr \ innovr);
        accept = (nisr <= s.params.gate_rate_sigma * s.params.gate_rate_sigma);
    end
    if accept
        K = Pbb * (Sr \ eye(3));
        dx = K * innovr;
        s.bias = s.bias + dx(4:6);
        s.P = s.P - K * Sr * K.';
        s.P = 0.5 * (s.P + s.P.');
        s.measurements_used = s.measurements_used + 1;
        y.updated = true;
        s = store_nees(s);
    else
        s.measurements_rejected = s.measurements_rejected + 1;
        y.rejected = true;
    end
end

% ---- time update (predict) (cpp:396-489) -------------------------------
[xs, qs] = build_sigma(s.q, s.bias, s.st_bias, s.P, c, kN, kSP);

% disturbance-torque feedforward (cpp:405-434)
[tau_dist, inv_I_wrong] = dist_feedforward(u, s);

xpred = zeros(9, kSP);
qpred = zeros(4, kSP);
for i = 1:kSP
    b_i = xs(4:6, i);
    if s.params.rate_source == 0
        om = u.omega_meas - b_i;
        if s.params.ca_model && s.have_prev
            alpha = (u.omega_meas - s.omega_prev) / u.dt;
            om = om + 0.5 * alpha * u.dt;
        end
        if (inv_I_wrong(1) * inv_I_wrong(1) + inv_I_wrong(2) * inv_I_wrong(2) + ...
                inv_I_wrong(3) * inv_I_wrong(3)) > 0.0
            om = om + inv_I_wrong .* tau_dist * u.dt * 0.5;
        end
    else
        om = s.omega_nom + b_i;
    end
    qpred(:, i) = qnorm9(qmul(qs(:, i), from_rotvec(om * u.dt)));
    xpred(:, i) = [0.0; 0.0; 0.0; b_i; xs(7:9, i)];
end

% tangent mean relative to the propagated central point (cpp:458-462)
d = zeros(9, kSP);
dmean = zeros(9, 1);
for i = 1:kSP
    d(:, i) = [q_to_rotvec(qmul(qconj(qpred(:, 1)), qpred(:, i))); ...
               xpred(4:6, i); xpred(7:9, i)];
    dmean = dmean + wM(i) * d(:, i);
end
dbar = dmean(1:3);
bbar = dmean(4:6);
stbar = dmean(7:9);

Pbar = zeros(9);
for i = 1:kSP
    dd = d(:, i) - dmean;
    Pbar = Pbar + wC(i) * (dd * dd.');
end

% process noise (cpp:470-478)
if s.params.rate_source == 0
    var_att = s.params.gamma * s.params.q_gyro * u.dt * s.q_factor;
    var_slow = s.params.gamma * s.params.q_bias * u.dt * s.q_factor;
else
    var_att = s.params.gamma * s.params.q_att * u.dt * s.q_factor;
    var_slow = s.params.gamma * s.params.q_rate * u.dt * s.q_factor;
end
for i = 1:3
    Pbar(i, i) = Pbar(i, i) + var_att;
end
for i = 4:6
    Pbar(i, i) = Pbar(i, i) + var_slow;
end
var_st = s.params.q_st * u.dt * s.q_factor;
for i = 7:9
    Pbar(i, i) = Pbar(i, i) + var_st;
end

s.q = qnorm9(qmul(qpred(:, 1), from_rotvec(dbar)));
s.bias = bbar;
s.st_bias = stbar;
Pnew = 0.5 * (Pbar + Pbar.');
if ~all(isfinite(Pnew(:))) || ~all(isfinite(s.q)) || ~all(isfinite(s.bias)) || ...
        ~all(isfinite(s.st_bias))
    Pnew = psd_clamp(Pnew, 1e-18);
    if ~all(isfinite(s.q))
        s.q = [0.0; 0.0; 0.0; 1.0];
    end
    if ~all(isfinite(s.bias))
        s.bias = zeros(3, 1);
    end
    if ~all(isfinite(s.st_bias))
        s.st_bias = zeros(3, 1);
    end
end
s.P = Pnew;

% ---- dropout coast (cpp:491-502) ---------------------------------------
cap = max(double(s.params.coast_cap), 1.0);
if ~q_valid_eff && s.initialized
    s.coast_steps = min(s.coast_steps + 1, cap);
    if double(s.coast_steps) <= cap && s.params.coast_inflate > 1.0
        s.P(1:3, 1:3) = s.P(1:3, 1:3) * s.params.coast_inflate;
        s.P(4:6, 4:6) = s.P(4:6, 4:6) * s.params.coast_inflate;
        s.P = 0.5 * (s.P + s.P.');
    end
    y.coasting = true;
elseif q_valid_eff
    s.coast_steps = 0;
end

% ---- nominal rate (torque model) (cpp:504-528) -------------------------
if s.params.rate_source ~= 0
    I = s.params.inertia;
    nsub = max(1, ceil(u.dt / 0.02));
    h = u.dt / double(nsub);
    for k = 1:nsub
        Iw = [I(1) * s.omega_nom(1); I(2) * s.omega_nom(2); I(3) * s.omega_nom(3)];
        tq = u.torque_cmd - cross3(s.omega_nom, Iw);
        wdot = [tq(1) / I(1); tq(2) / I(2); tq(3) / I(3)];
        s.omega_nom = s.omega_nom + wdot * h;
        n = sqrt(s.omega_nom(1) * s.omega_nom(1) + s.omega_nom(2) * s.omega_nom(2) + ...
                 s.omega_nom(3) * s.omega_nom(3));
        if ~isfinite(n)
            s.omega_nom = zeros(3, 1);
            break;
        end
        if n > 10.0
            s.omega_nom = s.omega_nom * (10.0 / n);
        end
    end
end

s.omega_prev = u.omega_meas;
s.have_prev = true;

y.q_hat = s.q;
y.bias_hat = s.bias;
y.st_bias_hat = s.st_bias;
if s.params.rate_source == 0
    y.omega_hat = u.omega_meas - s.bias;
else
    y.omega_hat = s.omega_nom + s.bias;
end
y.coast_steps = s.coast_steps;
end

%% ======================= local helpers ===================================

function [xs, qs] = build_sigma(q, b, bst, P, c, kN, kSP)
% Sigma points in the tangent at (q, b).  cpp:74-100.
Ps = 0.5 * (P + P.');
L = chol_llt(Ps);
xs = zeros(9, kSP);
xs(4:6, 1) = b;
xs(7:9, 1) = bst;
sc = sqrt(c);
for i = 1:kN
    di = sc * L(:, i);
    xs(:, 1 + i) = xs(:, 1) + di;
    xs(:, 1 + kN + i) = xs(:, 1) - di;
end
qs = zeros(4, kSP);
for i = 1:kSP
    qs(:, i) = qnorm9(qmul(q, from_rotvec(xs(1:3, i))));
end
end

function L = chol_llt(P)
% Eigen LLT with the psd_clamp / 1e-12 I fallbacks of cpp:76-88.
%
% No try/catch: code generation does not support it, so the factorisation
% reports failure through a flag and the fallback chain is written as a
% sequence of calls.  chol_llt_once is the same right-looking Cholesky that
% Eigen::LLT runs (and that LAPACK dpotrf upper-left path runs for n = 6),
% including its "pivot must be strictly positive" test.
[L, ok] = chol_llt_once(P);
if ok
    return;
end
[L, ok] = chol_llt_once(psd_clamp(P, 1e-18));
if ok
    return;
end
[L, ok] = chol_llt_once(1e-12 * eye(9));
if ~ok
    L = 1e-6 * eye(9);   % unreachable: 1e-12 * I is positive definite
end
end

function [L, ok] = chol_llt_once(P)
% Lower-triangular Cholesky factor of P, or ok = false at the first
% non-positive pivot.  Scalar loops only, so every array keeps a fixed size.
n = size(P, 1);
L = zeros(n, n);
ok = true;
for j = 1:n
    s = P(j, j);
    for k = 1:j - 1
        s = s - L(j, k) * L(j, k);
    end
    if ~(s > 0.0) || ~isfinite(s)
        ok = false;
        return;
    end
    ljj = sqrt(s);
    L(j, j) = ljj;
    for i = j + 1:n
        t = P(i, j);
        for k = 1:j - 1
            t = t - L(i, k) * L(j, k);
        end
        L(i, j) = t / ljj;
    end
end
end

function Pc = psd_clamp(P, floorv)
% cpp:56-72
S = 0.5 * (P + P.');
if ~all(isfinite(S(:)))
    Pc = floorv * eye(9);
    return;
end
[E, D] = eig(S);
ev = diag(D);
changed = false;
for i = 1:9
    if ~isfinite(ev(i)) || ev(i) < floorv
        ev(i) = floorv;
        changed = true;
    end
end
if ~changed
    Pc = S;
    return;
end
% eig() is complex-typed for code generation even on a symmetric matrix, so
% take the real part: S is symmetric by construction above.
Pc = real(E * diag(ev) * E.');
Pc = 0.5 * (Pc + Pc.');
end

function [tau_dist, inv_I_wrong] = dist_feedforward(u, s)
% cpp:405-434 + dynamics/sad_disturbance.h gravity_gradient_torque_b_onboard
tau_dist = zeros(3, 1);
inv_I_wrong = zeros(3, 1);
rn = u.r_orbit_i(1) * u.r_orbit_i(1) + u.r_orbit_i(2) * u.r_orbit_i(2) + ...
     u.r_orbit_i(3) * u.r_orbit_i(3);
if ~(s.params.disturbance_feedforward && u.disturbance_enabled && ...
        s.params.rate_source == 0 && rn > 0.0)
    return;
end
e = 1.0 + s.params.inertia_error_pct;
I_wrong = [s.params.inertia(1) * e; s.params.inertia(2) * e; ...
           s.params.inertia(3) * e];
inv_I_wrong = [1.0 / I_wrong(1); 1.0 / I_wrong(2); 1.0 / I_wrong(3)];
tau_dist = gg_torque(s.q, u.r_orbit_i, I_wrong, 3.986004418e14, 6378.137e3);
end

function tau = gg_torque(q_bi, r_i, I_wrong, mu, earth_radius)
% Gravity-gradient torque in the body frame from the *estimated* attitude.
% Mirrors sad_disturbance.cpp:51-62:
%   rb   = quat_to_dcm(q_bi) * r_i          (passive, inertial -> body)
%   tau  = 3 mu / |r|^5 * (rb x (I rb))
% |r| is floored at 1e3 m, exactly as the kernel does, while rb keeps the
% unclamped r_i.
r2 = r_i(1) * r_i(1) + r_i(2) * r_i(2) + r_i(3) * r_i(3);
rn = sqrt(r2);
if rn < 1e3
    rn = 1e3;
end
R = dcm_bi(q_bi);
rb = R * r_i;
Ir = [I_wrong(1) * rb(1); I_wrong(2) * rb(2); I_wrong(3) * rb(3)];
inv_r5 = 1.0 / (rn * rn * rn * rn * rn);
tau = (3.0 * mu * inv_r5) * cross3(rb, Ir);
end

function R = dcm_bi(q)
% Body-from-inertial DCM, sad_types.h quat_to_dcm (passive rotation).
x = q(1); y = q(2); z = q(3); w = q(4);
R = [1 - 2*(y*y + z*z), 2*(x*y + z*w),     2*(x*z - y*w);
     2*(x*y - z*w),     1 - 2*(x*x + z*z), 2*(y*z + x*w);
     2*(x*z + y*w),     2*(y*z - x*w),     1 - 2*(x*x + y*y)];
end

function s = store_nees(s)
% cpp:43-49
s.nees_q = s.q;
s.nees_slow = s.bias;
s.nees_omega_nom = s.omega_nom;
s.nees_P = s.P;
s.nees_valid = true;
end

%% ---- quaternion primitives (sad_types.h:23-34, sad_qraukf.cpp:26-41) ----
function r = qmul(a, b)
r = zeros(4, 1);
r(1) = a(4) * b(1) + a(1) * b(4) + a(2) * b(3) - a(3) * b(2);
r(2) = a(4) * b(2) - a(1) * b(3) + a(2) * b(4) + a(3) * b(1);
r(3) = a(4) * b(3) + a(1) * b(2) - a(2) * b(1) + a(3) * b(4);
r(4) = a(4) * b(4) - a(1) * b(1) - a(2) * b(2) - a(3) * b(3);
end

function r = qconj(q)
r = [-q(1); -q(2); -q(3); q(4)];
end

function r = qnorm9(q)
% Sequential sum of squares + sqrt: Eigen's fixed-size Vector norm, not
% MATLAB's scaled norm(), so the result stays bit-comparable with C++.
n = sqrt(q(1) * q(1) + q(2) * q(2) + q(3) * q(3) + q(4) * q(4));
if n < 1e-15
    r = [0.0; 0.0; 0.0; 1.0];
else
    r = [q(1) / n; q(2) / n; q(3) / n; q(4) / n];
end
end

function r = from_rotvec(v)
% Small-angle series for |v|^2 < 2.5e-3, exactly as sad_qraukf.cpp:26-41.
a2 = v(1) * v(1) + v(2) * v(2) + v(3) * v(3);
if a2 < 2.5e-3
    s = 0.5 - a2 / 48.0 + a2 * a2 / 3840.0;
    c = 1.0 - a2 / 8.0 + a2 * a2 / 384.0;
    r = [v(1) * s; v(2) * s; v(3) * s; c];
else
    a = sqrt(a2);
    s = sin(0.5 * a) / a;
    r = [v(1) * s; v(2) * s; v(3) * s; cos(0.5 * a)];
end
end

function r = q_to_rotvec(q)
% Small-angle series for n^2 < 1e-4, exactly as sad_qraukf.cpp:43-58.
v = [q(1); q(2); q(3)];
n2 = v(1) * v(1) + v(2) * v(2) + v(3) * v(3);
r = zeros(3, 1);
if n2 < 1e-28
    return;
end
w = q(4);
if w < 0.0
    v = -v;
    w = -w;
end
if n2 < 1e-4
    r = v * (2.0 + (2.0 / 3.0) * n2 + 0.4 * n2 * n2);
else
    n = sqrt(n2);
    ang = 2.0 * atan2(n, w);
    r = v * (ang / n);
end
end

function c = cross3(a, b)
c = [a(2) * b(3) - a(3) * b(2);
     a(3) * b(1) - a(1) * b(3);
     a(1) * b(2) - a(2) * b(1)];
end
