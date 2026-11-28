function [q_pred, bias_pred, st_bias_pred, P_pred] = part6_time(q, bias, bst, P, qs, xs, wM, wC, omega_meas, omega_nom, dt, rate_source, gamma, q_gyro, q_bias, q_st, q_rate, q_att, q_factor)
%#codegen
%
% Part 6 — Time update / predict
% Traces: sad_qraukf.cpp:396-489
%
% Sigma propagation: qpred[i] = normalize(qs[i] (x) exp(w_i * dt))
% Tangent mean: dmean via quat_to_rotvec(quat_mul(conj(qpred[0]), qpred[i]))
% Pbar = sum_i wC[i] * dd * dd'
% Process noise: var_att = gamma * (q_gyro|q_att) * dt * q_factor
%                var_slow = gamma * (q_bias|q_rate) * dt * q_factor
% Reassemble q, bias, P with PSD clamp fallback
%
% Inputs: q(4x1), bias(3x1), P(6x6), qs(13x4), xs(13x6), wM(13x1), wC(13x1),
%         omega_meas(3x1), omega_nom(3x1), dt, rate_source(0=Imu,1=Act,2=Hybrid),
%         gamma, q_gyro, q_bias, q_rate, q_att, q_factor
% Outputs: q_pred(4x1), bias_pred(3x1), P_pred(6x6)

    kSP = 19;

    qpred = zeros(19, 4);
    xpred = zeros(19, 9);

    for i = 1:19
        b_i = xs(i, 4:6)';
        bst_i = xs(i, 7:9)';
        if rate_source == 0
            w = omega_meas - b_i;
        else
            w = omega_nom + b_i;
        end
        qpred(i, :) = quat_normalize_l(quat_mul_l(qs(i, :)', quat_from_rotvec_l(w * dt)));
        xpred(i, :) = [0.0, 0.0, 0.0, b_i', bst_i'];
    end

    d = zeros(19, 9);
    dmean = zeros(9, 1);
    for i = 1:19
        drel = quat_to_rotvec_l(quat_mul_l(quat_conj_l(qpred(1, :)'), qpred(i, :)'));
        d(i, 1:3) = drel';
        d(i, 4:6) = xpred(i, 4:6)';
        d(i, 7:9) = xpred(i, 7:9)';
        dmean = dmean + wM(i) * d(i, :)';
    end

    dbar = dmean(1:3);
    bbar = dmean(4:6);
    stbar = dmean(7:9);

    Pbar = zeros(9);
    for i = 1:19
        dd = d(i, :)' - dmean;
        Pbar = Pbar + wC(i) * (dd * dd');
    end

    if rate_source == 0
        var_att = gamma * q_gyro * dt * q_factor;
        var_slow = gamma * q_bias * dt * q_factor;
    else
        var_att = gamma * q_att * dt * q_factor;
        var_slow = gamma * q_rate * dt * q_factor;
    end
    var_st = q_st * dt * q_factor;
    for i = 1:3
        Pbar(i, i) = Pbar(i, i) + var_att;
    end
    for i = 4:6
        Pbar(i, i) = Pbar(i, i) + var_slow;
    end
    for i = 7:9
        Pbar(i, i) = Pbar(i, i) + var_st;
    end

    q_pred = quat_normalize_l(quat_mul_l(qpred(1, :)', quat_from_rotvec_l(dbar)));
    bias_pred = bbar;
    st_bias_pred = stbar;
    Pnew = 0.5 * (Pbar + Pbar.');

    q_ok = all(isfinite(q_pred));
    b_ok = all(isfinite(bias_pred));
    st_ok = all(isfinite(st_bias_pred));
    p_ok = all(isfinite(Pnew(:)));

    if ~p_ok || ~q_ok || ~b_ok || ~st_ok
        Pnew = psd_clamp_l(Pnew);
        if ~q_ok
            q_pred = [0.0; 0.0; 0.0; 1.0];
        end
        if ~b_ok
            bias_pred = zeros(3, 1);
        end
        if ~st_ok
            st_bias_pred = zeros(3, 1);
        end
    end

    P_pred = Pnew;
end

function c = quat_mul_l(a, b)
%#codegen
    c = zeros(4, 1);
    c(1) = a(4)*b(1) + a(1)*b(4) + a(2)*b(3) - a(3)*b(2);
    c(2) = a(4)*b(2) - a(1)*b(3) + a(2)*b(4) + a(3)*b(1);
    c(3) = a(4)*b(3) + a(1)*b(2) - a(2)*b(1) + a(3)*b(4);
    c(4) = a(4)*b(4) - a(1)*b(1) - a(2)*b(2) - a(3)*b(3);
end

function c = quat_conj_l(a)
%#codegen
    c = [-a(1); -a(2); -a(3); a(4)];
end

function c = quat_normalize_l(a)
%#codegen
    n = norm(a);
    if n > 0
        c = a / n;
    else
        c = [0.0; 0.0; 0.0; 1.0];
    end
end

function c = quat_from_rotvec_l(r)
%#codegen
    a = norm(r);
    if a < 1e-14
        c = [0.0; 0.0; 0.0; 1.0];
    else
        s = sin(0.5 * a) / a;
        c = [r(1)*s; r(2)*s; r(3)*s; cos(0.5 * a)];
    end
end

function r = quat_to_rotvec_l(q)
%#codegen
    v = q(1:3);
    n = norm(v);
    if n < 1e-14
        r = zeros(3, 1);
        return;
    end
    w = q(4);
    if w < 0.0
        v = -v;
        w = -w;
    end
    ang = 2.0 * atan2(n, w);
    r = v * (ang / n);
end

function Pc = psd_clamp_l(P)
%#codegen
    floor = 1e-18;
    S = 0.5 * (P + P.');
    [V, D] = eig(S);
    ev = diag(D);
    changed = false;
    for i = 1:9
        if ~isfinite(ev(i)) || ev(i) < floor
            ev(i) = floor;
            changed = true;
        end
    end
    if ~changed
        Pc = S;
    else
        Pc = V * diag(ev) * V.';
    end
end
