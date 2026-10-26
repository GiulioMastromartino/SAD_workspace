function test_simstate(varargin)
%TEST_SIMSTATE  P4 gate: stop at t = 5, save the state, resume to t = 10.
%
%   test_simstate
%
% The SAD state lives in the S-function's handle, so only
% mdlGetSimState/mdlSetSimState can carry it across a stop.  The test asserts
% that:
%
%   - the resumed run covers Simulink time 5..10 (StopTime is absolute when a
%     ModelOperatingPoint is loaded: it must be greater than the snapshot),
%   - the kernel's own clock continues at 5 s instead of restarting,
%   - every output of the resumed half is bit-identical to the same window of
%     an uninterrupted 0..15 s run.
%
% Both runs are the same binary on the same machine, so equality is exact.

    root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
    addpath(fullfile(root, 'Matlab', 'bin'));
    addpath(fullfile(root, 'Matlab', 'lib'));
    addpath(fullfile(root, 'Matlab', 'tests'));

    fprintf('\n=== P4: SimState round trip ===\n');

    % 1. first half, saving the complete final state (custom state included)
    outA = sad_run_lib('ss_first', 'StopTime', 5, 'SaveFinalState', true);
    if ~isprop(outA, 'xFinal')
        error('sad:testSimState:noFinal', ...
              'SaveFinalState produced no xFinal; the model option did not stick');
    end
    assignin('base', 'sad_saved_state', outA.xFinal);

    % 2. resume and run to t = 10
    [~, YB, tB] = sad_run_lib('ss_second', 'StopTime', 10, ...
                              'LoadState', 'sad_saved_state');

    % 3. an uninterrupted 0..15 run: rows 51..101 are the same window
    [~, YC, tC] = sad_run_lib('ss_whole', 'StopTime', 15);

    if abs(tB(1) - 5) > 1e-12 || abs(tB(end) - 10) > 1e-12
        error('sad:testSimState:window', ...
              'the resumed run covers Simulink time %g..%g, expected 5..10', ...
              tB(1), tB(end));
    end
    if abs(YB(1, 1) - 5) > 1e-12 || abs(YB(end, 1) - 10) > 1e-12
        error('sad:testSimState:clock', ...
              'the kernel clock covers %g..%g, expected 5..10', ...
              YB(1, 1), YB(end, 1));
    end
    if numel(tC) ~= 151
        error('sad:testSimState:whole', ...
              'the reference run has %d samples, expected 151', numel(tC));
    end
    if size(YB, 1) ~= 51
        error('sad:testSimState:samples', ...
              'the resumed run has %d samples, expected 51', size(YB, 1));
    end

    k0 = find(abs(YC(:, 1) - 5) < 1e-12, 1);
    ref = YC(k0:k0 + size(YB, 1) - 1, :);
    if ~isequal(YB, ref)
        d = abs(YB - ref);
        [~, col] = max(max(d, [], 1));
        error('sad:testSimState:mismatch', ...
              'the resumed half differs from the uninterrupted run: %g in column %d', ...
              max(d(:)), col);
    end

    fprintf('    saved at t = 5.0 s (ModelOperatingPoint, complete state)\n');
    fprintf('    resumed : Simulink 5..10 s, kernel clock 5..10 s, 51 samples\n');
    fprintf('    compared: 34 signals, bit-identical to an uninterrupted 0..15 s run\n\n');
    fprintf('PASS: save/resume is exact.\n\n');
end
