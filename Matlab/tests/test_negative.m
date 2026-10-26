function test_negative(varargin)
%TEST_NEGATIVE  P4 gate: the failures, which are the part users hit first.
%
%   test_negative
%
% Four checks:
%
%   1. a bad field in the mask stops the build with a message naming the field
%      (not "S-function error" and not a silent zero);
%   2. a sample time of zero is rejected the same way;
%   3. a non-finite perturbation does not take MATLAB down: the run completes
%      with the fault latched as phase = -1, which is what a scope shows;
%   4. two blocks in one model have independent state, and each matches the
%      same block alone, bit for bit.

    root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
    addpath(fullfile(root, 'Matlab', 'bin'));
    addpath(fullfile(root, 'Matlab', 'lib'));
    addpath(fullfile(root, 'Matlab', 'tests'));

    fprintf('\n=== P4: failure modes ===\n');

    check_bad_config();
    check_bad_dt();
    check_nan_input();
    check_two_instances();

    fprintf('\nPASS: every documented failure fails the documented way.\n\n');
end

% ---------------------------------------------------------------------------
function check_bad_config()
    msg = '';
    try
        sad_run_lib('neg_mass', 'StopTime', 0.2, 'Params', struct('mass', '-1'));
    catch err
        msg = all_text(err);
    end
    require(matches(msg, 'mass'), 'negative mass', 'mass', msg);

    fprintf('[1] invalid configuration\n');
    fprintf('    mass = -1 -> %s\n', first_line(msg));
end

function check_bad_dt()
    msg = '';
    try
        sad_run_lib('neg_dt', 'StopTime', 0.2, 'Params', struct('dt', '0'));
    catch err
        msg = all_text(err);
    end
    require(matches(msg, 'dt'), 'zero sample time', 'dt', msg);

    fprintf('[2] invalid sample time\n');
    fprintf('    dt = 0 -> %s\n', first_line(msg));
end

function check_nan_input()
    % NaN force: the plant goes non-finite, the kernel latches phase = -1 and
    % keeps stepping.  The contract says a physics fault is visible in the
    % telemetry, not an s-function abort (BLOCKS.md §3).
    u = zeros(1, 11);
    u(1) = NaN;
    [~, Y, t] = sad_run_lib('neg_nan', 'StopTime', 1.0, 'Inputs', u);

    phase = Y(:, 16);
    if any(phase < 0)
        ok = true;
        latched = find(phase < 0, 1);
    else
        ok = false;
        latched = [];
    end
    if ~ok
        error('sad:testNeg:nan', ...
              'a NaN input did not latch a fault; final phase = %g', phase(end));
    end
    if numel(t) ~= 11
        error('sad:testNeg:nanSteps', ...
              'the run stopped early at %d of 11 samples after the fault', numel(t));
    end
    if ~any(isnan(Y(latched:end, 2)))
        error('sad:testNeg:nanState', 'phase is -1 but the position is still finite');
    end

    fprintf('[3] non-finite input\n');
    fprintf('    NaN force -> phase = -1 at t = %.1f s, run completes (%d samples)\n', ...
            t(latched), numel(t));
end

function check_two_instances()
    % Two blocks with different initial rates, in one model.
    [~, singleA] = sad_run_lib('neg_single_a', 'StopTime', 1.0);
    [~, singleB] = sad_run_lib('neg_single_b', 'StopTime', 1.0, ...
                               'Params', struct('w0', '[0 0 0]'));

    mdl = 'neg_two';
    if bdIsLoaded(mdl); close_system(mdl, 0); end
    new_system(mdl);
    cleanup = onCleanup(@() close_system(mdl, 0)); %#ok<NASGU>

    add_block('sad_lib/SAD Plant + ACS', [mdl '/A'], 'Position', [300 60 400 300]);
    add_block('sad_lib/SAD Plant + ACS', [mdl '/B'], 'Position', [300 340 400 580]);
    set_param([mdl '/B'], 'w0', '[0 0 0]');

    [ins, outs] = sad_block_ports(root());
    for k = 1:size(ins, 1)
        for nm = {'A', 'B'}
            add_block('simulink/Sources/Constant', sprintf('%s/%s_u%d', mdl, nm{1}, k), ...
                      'Value', sprintf('zeros(%d,1)', ins{k, 2}));
            add_line(mdl, sprintf('%s_u%d/1', nm{1}, k), ...
                     sprintf('%s/%d', nm{1}, k), 'autorouting', 'on');
        end
    end
    nOut = size(outs, 1);
    for k = 1:nOut
        for nm = {'A', 'B'}          % ports 1..12 = A, 13..24 = B
            p = k + (nOut * strcmp(nm{1}, 'B'));
            add_block('simulink/Sinks/Out1', sprintf('%s/%s_y%d', mdl, nm{1}, k), ...
                      'Port', num2str(p));
            add_line(mdl, sprintf('%s/%d', nm{1}, k), ...
                     sprintf('%s_y%d/1', nm{1}, k), 'autorouting', 'on');
        end
    end
    set_param(mdl, 'SolverType', 'Fixed-step', 'Solver', 'FixedStepDiscrete', ...
                   'FixedStep', '0.1', 'StopTime', '1', ...
                   'SaveOutput', 'on', 'SaveFormat', 'StructureWithTime', ...
                   'ReturnWorkspaceOutputs', 'on');

    out = sim(mdl);
    w = cell2mat(outs(:, 2))';
    W = [w w];                       % 24 ports: A then B, in port order
    Yall = zeros(numel(out.yout.time), sum(W));
    off = 0;
    for k = 1:numel(W)
        Yall(:, off + (1:W(k))) = out.yout.signals(k).values;
        off = off + W(k);
    end
    A = Yall(:, 1:sum(w));
    B = Yall(:, sum(w) + 1:end);
    n = sum(w);

    if max(abs(A(:) - singleA(:))) ~= 0
        error('sad:testNeg:instanceA', ...
              'block A in a two-block model differs from block A alone');
    end
    if max(abs(B(:) - singleB(:))) ~= 0
        error('sad:testNeg:instanceB', ...
              'block B in a two-block model differs from block B alone');
    end
    if isequal(A, B)
        error('sad:testNeg:independent', ...
              'the two blocks produced identical output despite different w0');
    end

    fprintf('[4] two instances in one model\n');
    fprintf('    A (default w0) and B (w0 = 0): each bit-identical to its solo run\n');
    fprintf('    first-sample rate differs: |w_A| = %.6g, |w_B| = %.6g rad/s\n', ...
            norm(A(2, 12:14)), norm(B(2, 12:14)));
end

% ---------------------------------------------------------------------------
function require(ok, what, field, msg)
    if ~ok
        error('sad:testNeg:missing', ...
              '%s did not mention ''%s''.  MATLAB said:\n%s', what, field, msg);
    end
end

function tf = matches(msg, field)
    tf = ~isempty(strfind(msg, field)); %#ok<STREMP>
end

function s = all_text(err)
    s = err.message;
    for k = 1:numel(err.cause)
        s = [s newline all_text(err.cause{k})]; %#ok<AGROW>
    end
end

function s = first_line(msg)
    parts = strsplit(strtrim(msg), newline);
    s = strtrim(parts{end});
    if isempty(s) && numel(parts) > 1
        s = strtrim(parts{end - 1});
    end
end

function r = root()
    r = fileparts(fileparts(fileparts(mfilename('fullpath'))));
end
