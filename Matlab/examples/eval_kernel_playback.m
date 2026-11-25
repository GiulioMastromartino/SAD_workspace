%% eval_kernel_playback.m
%  Both filters on the colleagues' Simulink sensor log, driven by the C++
%  kernel mission (see build_kernel_playback.m).
%
%  Truth      : kernel_log.mat  (q(t) of examples/sad_loop == SAD Plant + ACS)
%  Sensors    : G72_sensors.slx only (STIM277H gyro + catalogue star sensor),
%               mounting = the star-tracker optimum (cant 53.8, azim 135.9)
%  Filters    : q_method -> Estimator (course)   and   QRAUKF (SAD block)
%  Metric     : attitude error of each estimate against the kernel truth

root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
addpath(fullfile(root, 'Matlab'));
addpath(fullfile(root, 'Matlab', 'bin'));
addpath(fullfile(root, 'Matlab', 'lib'));
addpath(fullfile(root, 'Matlab', 'examples'));
sad_setup('Quiet', true);

mdl  = 'G72_determination_kernelplayback';
file = fullfile(root, 'Matlab', 'examples', [mdl '.slx']);

% ---- the kernel truth and the playback sources ---------------------------
S = load(fullfile(root, 'Matlab', 'examples', 'kernel_log.mat'));
t_log = S.t_log(:);  q_log = S.q_log;  w_log = S.w_log;
r_log = S.r_log;     sun_log = S.sun_log;
T = floor(t_log(end));

pb_omega = struct('time', t_log, 'signals', struct('values', w_log));
pb_q     = struct('time', t_log, 'signals', struct('values', q_log));
pb_sun   = struct('time', t_log, 'signals', struct('values', sun_log));
pb_r     = struct('time', t_log, 'signals', struct('values', r_log));

% ---- run ----------------------------------------------------------------
load_system(file);
tic; out = sim(mdl, 'StopTime', num2str(T)); t_wall = toc;
as = 3600*180/pi;

[t_f, q_qm]  = get_ts(out, 'q_qm', 4);       % q-method,   st.Ts   (5 Hz)
[t_s, q_pi]  = get_ts(out, 'q_pi', 4);
[t_s2, ok_qm] = get_ts(out, 'ok_qm', 1);  ok_qm = ok_qm > 0.5;
[t_e, q_est] = get_ts(out, 'q_est', 4);      % course estimator, gyro.Ts
[t_e2, src]  = get_ts(out, 'est_src', 1);
[t_u, q_ukf] = get_ts(out, 'q_ukf', 4);      % QRAUKF
[t_u2, ok_uk] = get_ts(out, 'ok_ukf', 1);  ok_uk = ok_uk > 0.5;
[t_b, b_uk]  = get_ts(out, 'b_ukf', 3);
% the sensor's own frame log (st.Ts): validity, stars, Sun and limb angles
[t_v, valid] = get_ts(out, 'st_valid', 1);  valid = valid > 0.5;
[t_n, n_st]  = get_ts(out, 'n_st', 1);
[t_w, w_fr]  = get_ts(out, 'st_w', 1);
[t_a, ang]   = get_ts(out, 'st_ang', 2);
fprintf('run: %d estimate samples, %.1f s wall\n', numel(t_e), t_wall);

% ---- errors against the kernel truth ------------------------------------
i_f = truth_rows(t_f, t_log);   e_qm  = angle_err(q_qm,  q_log(i_f,:)) * as;
i_s = truth_rows(t_s, t_log);   e_pi  = angle_err(q_pi,  q_log(i_s,:)) * as;
i_e = truth_rows(t_e, t_log);   e_lab = angle_err(q_est, q_log(i_e,:)) * as;
i_u = truth_rows(t_u, t_log);   e_ukf = angle_err(q_ukf, q_log(i_u,:)) * as;
init_lab = (src > 0.5);
e_lab(~init_lab) = NaN;
e_ukf(~ok_uk)    = NaN;
e_qm(~ok_qm)     = NaN;

% ---- report -------------------------------------------------------------
fprintf('\nsensor: colleagues Simulink model, mounting cant 53.8 / azim 135.9\n');
fprintf('  frames %d, valid %.2f%%, mean stars/frame %.1f, median stars %.0f\n', ...
        numel(valid), 100*mean(valid), mean(n_st), median(n_st));
fprintf('  frames fused: q-method %.2f%%, QRAUKF %.2f%%\n', ...
        100*mean(ok_qm), 100*mean(ok_uk));
% why the frames are rejected: the Sun cone and the Earth limb, in degrees
fprintf('  boresight-Sun  min %.1f deg (cone 30),  boresight-limb min %.1f deg (cone 30)\n', ...
        min(ang(:,1)), min(ang(:,2)));
fprintf('  |w| max %.2f deg/s (limit 3), frames with n_st < 3: %d\n', ...
        max(w_fr), sum(n_st < 3));
fprintf('\nattitude error vs the kernel truth [arcsec]    median      rms      max      p99\n');
rep('q-method (per valid frame)',    e_qm);
rep('pseudo-inverse + orthonorm.',   e_pi);
rep('estimator (q-method + gyro)',   e_lab);
rep('QRAUKF',                        e_ukf);

% the two regimes: the long blind start (acquisition never completes) and
% afterwards, when the sensor actually delivers
t_first = min(t_f(find(ok_qm, 1)), t_e(find(~isnan(e_lab), 1)));
fprintf('\nfirst usable measurement at t = %.1f s', t_first);
ss = t_e > t_first + 10;
fprintf('  -> post-acquisition window: t > %.0f s (%.1f%% of the run)\n', ...
        t_first + 10, 100*mean(ss));
lbls = {'estimator (q-method + gyro)', 'QRAUKF'};
arrs = {e_lab, e_ukf};
for i = 1:numel(arrs)
    e = arrs{i}(ss); e = e(~isnan(e));
    if isempty(e), continue; end
    fprintf('  %-30s median %7.2f  rms %7.2f  max %8.2f arcsec\n', lbls{i}, ...
            median(e), rms(e), max(e));
end

both = ~isnan(e_lab) & ~isnan(e_ukf);
if any(both)
    d = angle_err(q_est, q_ukf) * as;
    fprintf('\nangle between the two estimates [arcsec]: median %.2f, rms %.2f, max %.2f\n', ...
            median(d(both)), rms(d(both)), max(d(both)));
    fprintf('QRAUKF closer to the truth on %.1f%% of the samples (%.1f%% after acquisition)\n', ...
            100*mean(e_ukf(both) < e_lab(both)), ...
            100*mean(e_ukf(both & ss) < e_lab(both & ss)));
end
fprintf('QRAUKF bias estimate (final) [arcsec/s]: %s\n', mat2str(b_uk(end,:)*as, 3));

% ---- figure -------------------------------------------------------------
% one panel per filter: overlaying them on one log axis was unreadable
fig = figure('Name', 'Kernel truth + Simulink sensors', 'Color', 'w', ...
             'Position', [40 30 1320 1020]);
ax1 = subplot(4,1,1);
semilogy(t_f, max(e_qm, 1e-2), '.', 'MarkerSize', 2, 'Color', [.78 .78 .78]); hold on; grid on;
semilogy(t_e, max(e_lab, 1e-2), 'LineWidth', 1.2, 'Color', [0.85 0.33 0.10]);
ylabel('err [arcsec]');
title(sprintf('q-method + gyro propagation   (median %.2f\", rms %.1f\", p99 %.0f\")', ...
      median(e_lab(~isnan(e_lab))), rms(e_lab(~isnan(e_lab))), prctile(e_lab(~isnan(e_lab)), 99)));
legend({'q-method (per frame)', 'q-method + gyro'}, 'Location', 'best');
ax2 = subplot(4,1,2);
semilogy(t_f, max(e_qm, 1e-2), '.', 'MarkerSize', 2, 'Color', [.78 .78 .78]); hold on; grid on;
semilogy(t_u, max(e_ukf, 1e-2), 'LineWidth', 1.2, 'Color', [0.93 0.69 0.13]);
ylabel('err [arcsec]');
title(sprintf('QRAUKF, tuned   (median %.2f\", rms %.1f\", p99 %.0f\")', ...
      median(e_ukf(~isnan(e_ukf))), rms(e_ukf(~isnan(e_ukf))), prctile(e_ukf(~isnan(e_ukf)), 99)));
legend({'q-method (per frame)', 'QRAUKF'}, 'Location', 'best');
linkaxes([ax1 ax2], 'y');
ylim([0.1 3e4]);
subplot(4,1,3);
semilogy(t_e, max(angle_err(q_est, q_ukf)*as, 1e-2), 'LineWidth', 1.1); grid on;
ylabel('diff [arcsec]');
title('Angle between the two estimates');
subplot(4,1,4);
stairs(t_v, double(valid), 'LineWidth', 1.0); hold on; grid on;
plot(t_n, n_st, '.', 'MarkerSize', 2);
ylabel('valid / stars');  xlabel('Time [s]');
legend({'sensor valid', 'stars in FOV'}, 'Location', 'best');
title('Sensor frame validity and catalogue stars');

exportgraphics(fig, fullfile(root, 'Matlab', 'examples', ...
               'kernel_playback_comparison.png'), 'Resolution', 130);
fprintf('\nfigure: Matlab/examples/kernel_playback_comparison.png\n');
close_system(mdl, 0);

% -------------------------------------------------------------------------
function [t, X] = get_ts(out, name, width)
    ts = out.(name);
    t  = ts.Time(:);
    X  = squeeze(ts.Data);
    if size(X,1) == width && size(X,2) ~= width, X = X.'; end
    if width == 1, X = X(:); end
end
function rows = truth_rows(t, t_log)
    [tf, rows] = ismember(round(t/0.1), round(t_log/0.1));
    assert(all(tf), 'a log instant is missing from the kernel truth');
end
function d = angle_err(a, b)
    a = a ./ vecnorm(a, 2, 2);  b = b ./ vecnorm(b, 2, 2);
    w = a(:,4).*b(:,4) + sum(a(:,1:3).*b(:,1:3), 2);
    v = -a(:,4).*b(:,1:3) + b(:,4).*a(:,1:3) - cross(a(:,1:3), b(:,1:3), 2);
    d = 2*atan2(vecnorm(v, 2, 2), abs(w));
end
function rep(lbl, e)
    e = e(~isnan(e));
    if isempty(e), fprintf('  %-30s (no samples)\n', lbl); return; end
    fprintf('  %-30s %8.2f %8.2f %8.2f %8.2f\n', lbl, median(e), rms(e), max(e), prctile(e,99));
end
function r = rms(x)
    r = sqrt(mean(x.^2));
end