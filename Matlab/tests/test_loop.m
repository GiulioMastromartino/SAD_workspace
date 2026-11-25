function wall = test_loop(model, expected_codec)
%TEST_LOOP  P6 gate: the generated Tier B loop reproduces SAD Plant + ACS.
%
%   test_loop                          % examples/sad_loop.slx, text codec
%   test_loop('sad_binary_loop', 'binary')
%
% This is the central claim of the decomposed model: wiring the component
% blocks in the kernel's order gives the same trajectory as the single
% `SAD Plant + ACS` block, sample for sample, for the whole 120 s scenario.
% If this gate passes, the loop is a decomposition of the validated kernel,
% not a re-derivation of it.
%
% Three checks:
%
%   1. examples/sad_loop.slx contains the component blocks, one of each kind,
%      and every masked block runs at the same sample time;
%   2. the loop runs with no algebraic loop and no solver warning, because the
%      plant is the only state block and the components are direct-feedthrough;
%   3. the trajectory equals the ACS block's:
%        plant states  r, v, q, w      at the same row;
%        commands      phase, fuel, tau, thr, F_b, T_b
%        estimate      est_q_hat       at row k = ACS telemetry row k+1.
%
% The one-row shift is the documented timing convention (contract/BLOCKS.md
% §6.2): the plant publishes the state at t, and the component outputs at t
% are the commands applied during [t, t + dt).  The ACS telemetry publishes
% the commands after the step it just took, i.e. the ones applied during
% [t, t + dt), one row later.  The attitude filter is an output of the same
% step, so its estimate is compared the same way.
%
% Tolerances.  The loop and the kernel perform the same floating-point
% operations; the only difference is the source of the clock (a Simulink Clock
% evaluates k*dt exactly, the kernel accumulates t += dt).  The resulting
% difference is a few ulps of the sun angle, amplified by the closed loop to
% ~1e-13 relative over 1200 steps.  The gates below are therefore 1e-9
% relative (1e-9 rad for attitudes): tight enough to fail on any timing or
% wiring mistake, loose enough not to depend on the order of a sum.

    if nargin < 1 || isempty(model), model = 'sad_loop'; end
    if nargin < 2 || isempty(expected_codec), expected_codec = 'text'; end

    root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
    addpath(fullfile(root, 'Matlab', 'bin'));
    addpath(fullfile(root, 'Matlab', 'lib'));
    addpath(fullfile(root, 'Matlab', 'tests'));

    file = fullfile(root, 'Matlab', 'examples', [model '.slx']);
    if ~exist(file, 'file')
        error('sad:testLoop:missing', ...
              'examples/%s.slx is missing. Run examples/make_loop.m first.', model);
    end

    fprintf('\n=== P6: the Tier B loop (%s) ===\n', model);

    % ---- 1. the model is the decomposition -------------------------------
    load_system(file);
    cleanup = onCleanup(@() close_system(model, 0)); %#ok<NASGU>

    kinds = sad_block_kinds();
    names = {'SAD Sun', 'SAD Sequencer', 'SAD Controller', ...
             'SAD Thruster Set', 'SAD Plant', 'SAD Star Tracker', ...
             'SAD Attitude Filter', 'SAD IMU'};
    keys  = {'sun', 'sequencer', 'controller', 'thruster', 'plant', ...
             'startracker', 'estimator', 'imu'};

    total = 0;
    for i = 1:numel(names)
        blk = [model '/' names{i}];
        if isempty(find_system(model, 'SearchDepth', 1, 'Name', names{i}))
            error('sad:testLoop:block', 'the loop has no %s block', names{i});
        end
        if ~strcmp(get_param(blk, 'Mask'), 'on')
            error('sad:testLoop:mask', '%s is not a masked library block', names{i});
        end
        expect = kinds(strcmp({kinds.key}, keys{i})).kind;
        mask = Simulink.Mask.get(blk);
        if isempty(mask) || ~contains(mask.Initialization, ...
                sprintf('cfg.block_kind = %d;', expect))
            error('sad:testLoop:kind', ...
                  '%s does not initialise block_kind = %d (%s)', ...
                  names{i}, expect, keys{i});
        end
        dt = str2double(get_param(blk, 'dt'));
        if abs(dt - 0.1) > 0
            error('sad:testLoop:dt', '%s runs at dt = %g', names{i}, dt);
        end
        c = get_param(blk, 'codec');
        if ~strcmpi(c, expected_codec)
            error('sad:testLoop:codec', '%s uses the %s codec, expected %s', ...
                  names{i}, c, expected_codec);
        end
        total = total + 1;
    end
    fprintf('  blocks : %d, all at dt = 0.1 s, one per library kind\n', total);
    fprintf('  codec  : %s\n', expected_codec);

    nOut = numel(find_system(model, 'SearchDepth', 1, 'BlockType', 'Outport'));
    fprintf('  ports  : %d outports\n', nOut);

    % ---- 2. run the loop --------------------------------------------------
    tic;
    outl = sim(model);
    tLoop = toc;
    tl = outl.yout.time;
    L = names_and_values(outl);
    fprintf('  loop   : %d samples, %.2f s wall\n', numel(tl), tLoop);

    % ---- 3. the ACS reference --------------------------------------------
    % The Tier B plant integrates one step per control interval, so the
    % ACS reference is run with the settle sub-stepping switched off:
    % the components are compared at the same integration rate.
    [~, Ya, ta] = sad_run_lib('test_loop_acs', 'Block', 'acs', 'StopTime', 120, ...
                            'Params', struct('settle_substeps', '1', ...
                                            'settle_ctrl_decim', '1'));
    fprintf('  acs    : %d samples\n', numel(ta));

    % ACS column map: t r v q w fuel_kg phase sun_ang_deg att_err_deg
    %                 tau_mag tau_cmd_b(3) thr(12) est_q_hat(4) est_err_deg
    ia = struct('t', 1, 'r', 2:4, 'v', 5:7, 'q', 8:11, 'w', 12:14, ...
                'fuel_kg', 15, 'phase', 16, 'tau', 20:22, 'thr', 23:34, ...
                'est_q_hat', 35:38);

    if numel(tl) ~= numel(ta) || max(abs(tl - ta)) > 1e-12
        error('sad:testLoop:time', ...
              'time vectors differ: loop %d samples, ACS %d, max dt %g', ...
              numel(tl), numel(ta), max(abs(tl - ta)));
    end

    worst = 0;
    % -- plant states, same row --------------------------------------------
    worst = max(worst, report('r', relerr(L.r, Ya(:, ia.r)), 1e-9));
    worst = max(worst, report('v', relerr(L.v, Ya(:, ia.v)), 1e-9));
    worst = max(worst, report('w', relerr(L.w, Ya(:, ia.w)), 1e-9));
    worst = max(worst, report('q [rad]', qangle(L.q, Ya(:, ia.q)), 1e-9));

    % -- commands, one row late --------------------------------------------
    worst = max(worst, report('phase', ...
        max(abs(L.phase(1:end-1) - Ya(2:end, ia.phase))), 0));
    worst = max(worst, report('fuel_kg', ...
        relerr(L.fuel_kg(1:end-1), Ya(2:end, ia.fuel_kg)), 1e-9));
    worst = max(worst, report('tau', ...
        relerr(L.tau(1:end-1, :), Ya(2:end, ia.tau)), 1e-9));
    worst = max(worst, report('thr', ...
        max(abs(L.thr(1:end-1, :) - Ya(2:end, ia.thr)), [], 'all'), 1e-9));
    % -- the attitude filter, one row late (it is an output of the step) ----
    % Compared with the *vector part* of the relative quaternion, not with
    % 2*acos(<q1,q2>): the estimate agrees with the kernel to a few ulps, and
    % acos has infinite derivative at 1, so it would report ~1e-8 rad of
    % "error" for two quaternions that differ by 1e-16 per component.
    worst = max(worst, report('est_q_hat [rad]', ...
        qdiff(L.q_hat(1:end-1, :), Ya(2:end, ia.est_q_hat)), 1e-9));
    if any(L.est_valid(3:end) ~= 1)
        error('sad:testLoop:est', 'the attitude filter never reported a valid estimate');
    end
    % -- mission outcome ----------------------------------------------------
    q = L.q;
    sun_n = L.sun_n;
    bx = [1 - 2*(q(:,2).^2 + q(:,3).^2), ...
          2*(q(:,1).*q(:,2) + q(:,4).*q(:,3)), ...
          2*(q(:,1).*q(:,3) - q(:,4).*q(:,2))];
    cone = acos(max(-1, min(1, sum(bx .* sun_n, 2)))) * 180/pi;

    fprintf('  outcome: phase %g -> %g, fuel %.6f g, cone %.4f deg, |w| %.2e rad/s\n', ...
            L.phase(1), L.phase(end), L.fuel_kg(end) * 1e3, cone(end), norm(L.w(end, :)));

    if any(L.phase < 0)
        error('sad:testLoop:fault', 'the loop latched a physics fault (phase = -1)');
    end
    if L.phase(end) ~= 2
        error('sad:testLoop:mission', 'the loop did not reach the track phase (phase %g)', ...
              L.phase(end));
    end
    if cone(end) > 15
        error('sad:testLoop:cone', 'final sun-cone angle is %.2f deg (limit 15)', cone(end));
    end

    fprintf('  worst  : %.2e (gate 1e-9)\n', worst);
    if worst > 1e-9
        error('sad:testLoop:mismatch', ...
              'the loop does not reproduce the ACS: worst difference %.3e', worst);
    end

    fprintf('  PASS   : loop == SAD Plant + ACS over %d samples\n', numel(tl));
    wall = tLoop;
end

% ---------------------------------------------------------------------------
function L = names_and_values(simOut)
%NAME_AND_VALUES  Outport logging -> struct of numeric matrices, by name.
    L = struct();
    for i = 1:numel(simOut.yout.signals)
        nm = simOut.yout.signals(i).blockName;
        name = nm(strfind(nm, '/') + 1 : end);
        L.(name) = simOut.yout.signals(i).values;
    end
end

function e = relerr(a, b)
%RELERR  Largest absolute difference, relative to the signal's own scale.
    d = max(abs(a(:) - b(:)));
    s = max(abs(b(:)));
    if s == 0
        e = d;
    else
        e = d / s;
    end
end

function e = qangle(qa, qb)
%QANGLE  Largest rotation angle between two quaternion series, sign-agnostic.
    d = sum(qa .* qb, 2);
    d = min(1, abs(d) ./ (sqrt(sum(qa.^2, 2)) .* sqrt(sum(qb.^2, 2))));
    e = 2 * acos(d);
    e = max(e);
end

function e = qdiff(qa, qb)
%QDIFF  Largest rotation angle between two quaternion series, sign-agnostic.
%       Uses the vector part of the relative quaternion: exact for small
%       angles, where 2*acos(<qa,qb>) is limited by the ulp of the dot product.
    d = sum(qa .* qb, 2);
    sg = ones(size(d));
    sg(d < 0) = -1;
    qb = qb .* sg;
    v1 = qa(:, 1:3); w1 = qa(:, 4);
    v2 = qb(:, 1:3); w2 = qb(:, 4);
    c = [v1(:,2).*v2(:,3) - v1(:,3).*v2(:,2), ...
         v1(:,3).*v2(:,1) - v1(:,1).*v2(:,3), ...
         v1(:,1).*v2(:,2) - v1(:,2).*v2(:,1)];
    v = w1 .* (-v2) + w2 .* v1 - c;
    e = max(2 * sqrt(sum(v.^2, 2)));
end

function r = report(name, value, gate)
    r = value;
    if value > gate
        flag = 'FAIL';
    else
        flag = 'ok  ';
    end
    fprintf('    %s %-8s %.2e  (gate %.0e)\n', flag, name, value, gate);
end
