%% diag_playback_noise.m
%  Is the filter reducing the measurement noise, or adding error?
%  Splits the error into its mean (the sensor's fixed bias) and its spread
%  (the noise the filter is supposed to average), on the steady valid window,
%  and scans the time alignment so a sub-sample offset cannot be mistaken for
%  filter error.

root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
addpath(fullfile(root, 'Matlab')); addpath(fullfile(root, 'Matlab', 'bin'));
addpath(fullfile(root, 'Matlab', 'lib')); addpath(fullfile(root, 'Matlab', 'examples'));
sad_setup('Quiet', true);
mdl = 'G72_determination_kernelplayback';

S = load(fullfile(root, 'Matlab', 'examples', 'kernel_log.mat'));
t_log = S.t_log(:); q_log = S.q_log; w_log = S.w_log; sun_log = S.sun_log; r_log = S.r_log;
T = floor(t_log(end));
pb_omega = struct('time', t_log, 'signals', struct('values', w_log));
pb_q     = struct('time', t_log, 'signals', struct('values', q_log));
pb_sun   = struct('time', t_log, 'signals', struct('values', sun_log));
pb_r     = struct('time', t_log, 'signals', struct('values', r_log));

load_system(fullfile(root, 'Matlab', 'examples', [mdl '.slx']));
out = sim(mdl, 'StopTime', num2str(T));
as = 3600*180/pi;

[t_f, q_qm]   = get_ts(out, 'q_qm', 4);
[t_s, ok_qm]  = get_ts(out, 'ok_qm', 1);  ok_qm = ok_qm > 0.5;
[t_e, q_est]  = get_ts(out, 'q_est', 4);
[t_u, q_ukf]  = get_ts(out, 'q_ukf', 4);
[t_v, valid]  = get_ts(out, 'st_valid', 1);

% ---- steady window: measurements present, away from the start and the gap --
win = @(t) (t >= 3000) & (t <= 7000);
fprintf('steady window 3000..7000 s\n\n');

% ---- 1. which time shift minimises the error (a timing check) -------------
fprintf('angle error [arcsec] vs the shift applied to the truth [samples of 0.1 s]\n');
fprintf('  %-28s %8s %8s %8s %8s %8s\n', '', '-2', '-1', '0', '+1', '+2');
for c = {{'q-method (per valid frame)', t_f, q_qm, ok_qm}, ...
         {'estimator (q-method + gyro)', t_e, q_est, ones(size(t_e))}, ...
         {'QRAUKF', t_u, q_ukf, ones(size(t_u))}}
    lbl = c{1}{1}; tt = c{1}{2}; qq = c{1}{3}; ok = c{1}{4} > 0.5;
    sel = win(tt) & ok;
    row = zeros(1,5);
    for s = -2:2
        i = truth_rows(tt(sel), t_log) + s;
        i = max(1, min(numel(t_log), i));
        e = angle_err(qq(sel,:), q_log(i,:)) * as;
        row(s+3) = mean(e);
    end
    fprintf('  %-28s %8.2f %8.2f %8.2f %8.2f %8.2f\n', lbl, row);
end

% ---- 2. mean (bias) vs std (noise), per body axis, at zero shift ----------
fprintf('\nerror in the body frame over the steady window (zero shift) [arcsec]\n');
fprintf('  %-28s %-22s %-22s %8s\n', '', 'mean = sensor bias', 'std = noise', 'angle rms');
for c = {{'q-method (per valid frame)', t_f, q_qm, ok_qm}, ...
         {'estimator (q-method + gyro)', t_e, q_est, ones(size(t_e))}, ...
         {'QRAUKF', t_u, q_ukf, ones(size(t_u))}}
    lbl = c{1}{1}; tt = c{1}{2}; qq = c{1}{3}; ok = c{1}{4} > 0.5;
    sel = win(tt) & ok;
    i = truth_rows(tt(sel), t_log);
    [e, dB] = angle_err(qq(sel,:), q_log(i,:), true);
    fprintf('  %-28s [%6.2f %6.2f %6.2f] [%6.2f %6.2f %6.2f] %8.2f\n', lbl, ...
            mean(dB)*as, std(dB)*as, rms_ang(e)*as);
end

% ---- 3. how much white noise is in the measurement itself ----------------
sel = win(t_f) & ok_qm;
dB = diff(q_qm(sel,:), 1, 1);            % frame-to-frame change of the measurement
fprintf('\nframe-to-frame measurement change (3 columns, norm): %.2f arcsec\n', ...
        mean(vecnorm(dB, 2, 2))*as);
close_system(mdl, 0);

% -------------------------------------------------------------------------
function [t, X] = get_ts(out, name, width)
    ts = out.(name); t = ts.Time(:); X = squeeze(ts.Data);
    if size(X,1) == width && size(X,2) ~= width, X = X.'; end
    if width == 1, X = X(:); end
end
function rows = truth_rows(t, t_log)
    [tf, rows] = ismember(round(t/0.1), round(t_log/0.1));
    assert(all(tf), 'a log instant is missing from the kernel truth');
end
function [d, dB] = angle_err(a, b, want_vec)
    a = a ./ vecnorm(a, 2, 2);  b = b ./ vecnorm(b, 2, 2);
    w = a(:,4).*b(:,4) + sum(a(:,1:3).*b(:,1:3), 2);
    v = -a(:,4).*b(:,1:3) + b(:,4).*a(:,1:3) - cross(a(:,1:3), b(:,1:3), 2);
    if w < 0, v = -v; w = -w; end
    d = 2*atan2(vecnorm(v, 2, 2), abs(w));
    % body-frame rotation vector (small angle): 2*v/|w| * atan2(|v|,w)/|v|
    dB = 2*v;
    if nargin < 3, dB = []; end
end
function r = rms_ang(e)
    r = sqrt(mean(e.^2));
end