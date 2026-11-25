%% eval_loop_filters.m  -  the two filters in the real mission loop
%  Runs examples/sad_loop_filters.slx (the canonical loop + QRAUKF block +
%  the G72 Estimator), compares both estimates with the true attitude, and
%  checks the QRAUKF block against the kernel's own QRAUKF.

root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
addpath(fullfile(root, 'Matlab', 'bin'));
addpath(fullfile(root, 'Matlab', 'lib'));
addpath(fullfile(root, 'Matlab', 'tests'));
addpath(fullfile(root, 'Matlab', 'examples'));
addpath(fullfile(root, 'Matlab', 'collegues_slx', 'codes', 'Determination (Task_2)'));

T = 11600;                        % the two-orbit mission (make_loop's full run)
fprintf('=== two filters in the real loop, StopTime = %g s ===\n', T);

% ---------------------------------------------------------------- the loop
tic; out = sim('sad_loop_filters', 'StopTime', num2str(T)); t_loop = toc;
L = get_signals(out);
t = out.yout.time;
fprintf('loop   : %d samples, %.1f s wall\n', numel(t), t_loop);

% ------------------------------------------------- closed loop unchanged?
tic; outc = sim('sad_loop', 'StopTime', num2str(T)); t_can = toc;
C = get_signals(outc);
fprintf('canon. : %d samples, %.1f s wall\n', numel(outc.yout.time), t_can);
fprintf('closed loop vs examples/sad_loop.slx (should be 0):\n');
fprintf('  |dr| %.3g m   |dv| %.3g m/s   |dq| %.3g rad   |dw| %.3g rad/s\n', ...
        max(vecnorm(L.r - C.r, 2, 2)), max(vecnorm(L.v - C.v, 2, 2)), ...
        max(qangle(L.q, C.q)), max(vecnorm(L.w - C.w, 2, 2)));

% ------------------------------------------------------- the two estimates
as = 3600*180/pi;
q  = L.q;
e_qr  = qangle(L.q_hat_qr, q) * as;      % QRAUKF
e_lab = qangle(L.q_lab,    q) * as;      % lab estimator (q-method + gyro)
e_ukf = qangle(L.q_hat,    q) * as;      % the loop's own scaled-UKF block
e_meas= qangle(L.q_meas,   q) * as;      % the raw measurement (no filter)
ok_qr  = L.est_valid_qr > 0.5;
ok_lab = L.src_lab > 0.5;
fprintf('\nboth filters initialised from t = %.1f s (QRAUKF) / %.1f s (lab)\n', ...
        t(find(ok_qr,1)), t(find(ok_lab,1)));

% ------------------------------------------------------------------ phases
ph = L.phase;
ph_lbl = {'detumble', 'slew', 'track'};
fprintf('\nattitude error vs truth [arcsec]  (raw measurement as the baseline)\n');
fprintf('  %-9s %-9s %10s %10s %10s %10s\n', 'phase', 'samples', 'q_meas', 'QRAUKF', 'lab', 'scaled UKF');
fprintf('  %-9s %-9s %10s %10s %10s %10s\n', '', '', 'rms', 'rms / max', 'rms / max', 'rms');
for p = 0:2
    m = (ph == p) & ok_qr & ok_lab;
    if ~any(m), continue; end
    fprintf('  %-9s %9d %10.2f %6.2f /%6.1f %6.2f /%6.1f %10.2f\n', ph_lbl{p+1}, nnz(m), ...
            rmsv(e_meas(m)), rmsv(e_qr(m)), max(e_qr(m)), rmsv(e_lab(m)), max(e_lab(m)), rmsv(e_ukf(m)));
end
m = ok_qr & ok_lab;
fprintf('  %-9s %9d %10.2f %6.2f /%6.1f %6.2f /%6.1f %10.2f\n', 'all', nnz(m), ...
        rmsv(e_meas(m)), rmsv(e_qr(m)), max(e_qr(m)), rmsv(e_lab(m)), max(e_lab(m)), rmsv(e_ukf(m)));

% star tracker outages: the lab estimator just propagates, the QRAUKF filters
d = diff([0; L.valid(:) > 0.5; 0]); i1 = find(d == 1); i2 = find(d == -1) - 1;
fprintf('\nstar tracker: valid %.1f%% of the samples, %d valid intervals, longest %.1f s\n', ...
        100*mean(L.valid > 0.5), numel(i1), max(t(i2) - t(i1)));
gapm = ~(L.valid > 0.5) & ok_qr & ok_lab;
if any(gapm)
    fprintf('  while invalid: rms QRAUKF %.2f arcsec, lab %.2f arcsec (max %.2f / %.2f)\n', ...
            rmsv(e_qr(gapm)), rmsv(e_lab(gapm)), max(e_qr(gapm)), max(e_lab(gapm)));
end

% difference between the two estimates
e_diff = qangle(L.q_hat_qr, L.q_lab) * as;
fprintf('\nangle between the two estimates [arcsec]: rms %.2f, max %.2f\n', rmsv(e_diff(m)), max(e_diff(m)));
fprintf('  QRAUKF closer to truth on %.1f%% of the samples\n', 100*mean(e_qr(m) < e_lab(m)));

% QRAUKF bias vs the bias the IMU actually injected
fprintf('\ngyro bias [arcsec/s]            x        y        z\n');
fprintf('  injected                    %7.2f %8.2f %8.2f\n', L.gyro_bias(1,:)*as);
fprintf('  QRAUKF estimate (final)     %7.2f %8.2f %8.2f\n', L.bias_hat_qr(end,:)*as);
fprintf('  rms error over the run      %7.2f %8.2f %8.2f\n', ...
        sqrt(mean((L.bias_hat_qr(m,:) - L.gyro_bias(m,:)).^2, 1))*as);

% ------------------------------------------ the QRAUKF block vs the kernel
% The ACS block publishes its estimate one row later (contract/BLOCKS.md 6.2).
[~, Ya] = sad_run_lib('eval_acs_qr', 'Block', 'acs', 'StopTime', T, ...
                      'Params', struct('settle_substeps', '1', ...
                                       'settle_ctrl_decim', '1', 'qraukf', 'on'));
[~, Yu] = sad_run_lib('eval_acs_ukf', 'Block', 'acs', 'StopTime', T, ...
                      'Params', struct('settle_substeps', '1', ...
                                       'settle_ctrl_decim', '1'));
est_qr  = Ya(:, 35:38);
est_ukf = Yu(:, 35:38);
fprintf('\nblock vs kernel (one row late, as in tests/test_loop.m) [rad]:\n');
fprintf('  QRAUKF block     vs kernel QRAUKF : %.3g\n', qdiff(L.q_hat_qr(1:end-1,:), est_qr(2:end,:)));
fprintf('  scaled UKF block vs kernel UKF    : %.3g\n', qdiff(L.q_hat(1:end-1,:),    est_ukf(2:end,:)));
fprintf('  kernel QRAUKF vs kernel UKF (same run, estimate) [arcsec]: rms %.2f max %.2f\n', ...
        rmsv(qangle(est_qr, est_ukf)*as), max(qangle(est_qr, est_ukf)*as));

% ------------------------------------------------------------------- figure
fig_cmp = figure('Name', 'Two filters in the real loop', 'Color', 'w', 'Position', [80 80 1250 820]);
subplot(3,1,1);
semilogy(t, max(e_meas, 1e-3), 'Color', [0.75 0.75 0.75], 'LineWidth', 0.8); hold on; grid on;
semilogy(t, max(e_ukf, 1e-3),  'LineWidth', 1.0);
semilogy(t, max(e_qr, 1e-3),   'LineWidth', 1.4);
semilogy(t, max(e_lab, 1e-3),  'LineWidth', 1.4);
shade_invalid(t, ~(L.valid > 0.5));
ylabel('|attitude error| [arcsec]');
title('Closed-loop attitude error vs truth (grey = star tracker invalid)');
legend({'star tracker output', 'SAD scaled UKF', 'SAD QRAUKF', 'G72 q-method + gyro'}, ...
       'Location', 'best');
subplot(3,1,2);
semilogy(t, max(e_diff, 1e-3), 'LineWidth', 1.2); grid on; hold on;
shade_invalid(t, ~(L.valid > 0.5));
ylabel('|difference| [arcsec]');
title('Angle between the QRAUKF and the G72 estimate');
subplot(3,1,3);
plot(t, L.bias_hat_qr*as, 'LineWidth', 1.0); hold on; grid on;
plot(t([1 end]), L.gyro_bias([1 1],:)*as, '--k', 'LineWidth', 1.0);
ylabel('gyro bias [arcsec/s]');
xlabel('Time [s]');
title('QRAUKF estimated gyro bias (solid) vs the bias injected by the IMU (dashed)');
sgtitle(sprintf('sad\\_loop\_filters: QRAUKF vs G72 estimator, %.0f s mission', T));

% the comparison figure, next to the model that produced it
exportgraphics(fig_cmp, fullfile(root, 'Matlab', 'examples', ...
               'sad_loop_filters_comparison.png'), 'Resolution', 130);
fprintf('\nfigure: Matlab/examples/sad_loop_filters_comparison.png\n');

% ------------------------------------------------------------------ helpers
function S = get_signals(out)
    S = struct();
    for k = 1:numel(out.yout.signals)
        [~, nm] = strtok(out.yout.signals(k).blockName, '/');
        S.(nm(2:end)) = out.yout.signals(k).values;
    end
end
function d = qangle(a, b)
% angle of the relative rotation a * conj(b), row-wise (quaternions, scalar last)
    a = a ./ vecnorm(a, 2, 2);  b = b ./ vecnorm(b, 2, 2);
    w = a(:,4).*b(:,4) + sum(a(:,1:3).*b(:,1:3), 2);
    v = -a(:,4).*b(:,1:3) + b(:,4).*a(:,1:3) - cross(a(:,1:3), b(:,1:3), 2);
    d = 2*atan2(vecnorm(v, 2, 2), abs(w));
end
function d = qdiff(a, b)
% vector part of the relative quaternion (test_loop's metric)
    q = [a(:,4).*b(:,1:3) - b(:,4).*a(:,1:3) - cross(a(:,1:3), b(:,1:3)), ...
         a(:,4).*b(:,4) + sum(a(:,1:3).*b(:,1:3), 2)];
    d = max(vecnorm(q(:,1:3), 2, 2));
end
function r = rmsv(x)
    r = sqrt(mean(x(:).^2));
end
function shade_invalid(tn, mask)
    d = diff([0; mask(:); 0]); i1 = find(d == 1); i2 = find(d == -1) - 1;
    yl = ylim;
    for j = 1:numel(i1)
        hp = patch([tn(i1(j)) tn(i2(j)) tn(i2(j)) tn(i1(j))], ...
                   [yl(1) yl(1) yl(2) yl(2)], [0.88 0.88 0.88], ...
                   'EdgeColor', 'none', 'HandleVisibility', 'off');
        uistack(hp, 'bottom');
    end
    ylim(yl);
end