% Part 10 — Init / Reset (sad_qraukf.cpp:122-153)
% qraukf_init / qraukf_reset. MATLAB Function block with #codegen.

function [s, y] = part10_init(u, s, p, mode)
%PART10_INIT qraukf_init / qraukf_reset.
%   [s, y] = part10_init(u, s, p, mode)
%   mode = 'init'   : one-time init from params p
%   mode = 'reset'  : reset state to init (calls init)
%
% Inputs:
%   u   - QraUkfInput struct (see part0_bus)
%   s   - QraUkfState struct (see part0_bus)
%   p   - QraUkfParams struct (see part0_bus)
%   mode - 'init' or 'reset'
% Outputs:
%   s   - updated QraUkfState
%   y   - QraUkfOutput (initial guess: q_hat=q, bias_hat=bias, omega_hat)

%#codegen
switch lower(mode)
    case 'init'
        s = part10_qraukf_init(s, p);
    case 'reset'
        s = part10_qraukf_init(s, s.params); % reset uses current params
    otherwise
        error('part10_init: mode must be ''init'' or ''reset''');
end

% initial output guess (cpp:159-163)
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
y.innov_valid = false;
end

function s = part10_qraukf_init(s, p)
%PART10_QRAUKF_INIT one-time init (cpp:122-149).
s.params = p;
s.q = part10_qnormalize(p.q0);
s.bias = zeros(3,1);
s.st_bias = zeros(3,1);
s.P = zeros(9);
s.P(1:3,1:3) = p.p0_att * eye(3);
if p.rate_source == 1
    p0_slow = p.p0_rate;
else
    p0_slow = p.p0_bias;
end
s.P(4:6,4:6) = p0_slow * eye(3);
s.P(7:9,7:9) = p.p0_st * eye(3);
s.initialized = false;
s.omega_prev = zeros(3,1);
s.have_prev = false;
s.omega_nom = zeros(3,1);
s.r_diag = p.q_obs * ones(3,1);
s.q_factor = 1.0;
s.coast_steps = 0;
s.last_nis = 0.0;
s.last_nis_valid = false;
s.last_downweighted = false;
% QRAUKF-002 diagnostics keep their in-class zero defaults until a measurement
% reaches the update (sad_qraukf.h:143-145).
s.last_innov = zeros(3,1);
s.last_r_diag = zeros(3,1);
s.last_S = zeros(3);
s.nees_q = s.q;
s.nees_slow = s.bias;
s.nees_omega_nom = s.omega_nom;
s.nees_P = s.P;
s.nees_valid = false;
s.measurements_used = 0;
s.measurements_rejected = 0;
s.reject_streak = 0;
s.reset_after = 10;
s.prev_reject_innov = zeros(3,1);
s.consistent_rejects = 0;
end

function q = part10_qnormalize(v)
n = norm(v);
if n < 1e-15
    q = [0;0;0;1];
else
    q = v / n;
end
end
