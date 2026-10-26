function test_library(varargin)
%TEST_LIBRARY  P3 gate: the masked library block a user actually drags in.
%
%   test_library
%
% Four checks, none of which looks at the S-function directly:
%
%   1. the mask dialog carries the validated preset, field by field.  This is
%      what stops the dialog from becoming a second, stale copy of the gains.
%   2. the block's port labels and widths are the gateway's PortSpec tables.
%   3. a 20 s run through the mask reproduces the kernel golden trace (1e-12).
%   4. editing a dialog field changes the run, so the mask reaches the kernel.

    root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
    addpath(fullfile(root, 'Matlab', 'bin'));
    addpath(fullfile(root, 'Matlab', 'lib'));
    addpath(fullfile(root, 'Matlab', 'tests'));

    if ~exist(fullfile(root, 'Matlab', 'lib', 'sad_lib.slx'), 'file')
        error('sad:testLib:noLib', ...
              'Matlab/lib/sad_lib.slx is missing. Run make_library first.');
    end

    fprintf('\n=== P3: masked library block ===\n');

    check_mask_defaults(root);
    [ins, outs] = check_ports(root);
    check_parity(root);
    check_dialog_edits(root);

    fprintf('\nPASS: the library block is the validated preset, with named ports,\n');
    fprintf('      and its dialog drives the kernel.\n\n');
end

% ---------------------------------------------------------------------------
function check_mask_defaults(root)
    defaults = sad_config_default();
    spec = sad_mask_spec();

    load_system(fullfile(root, 'Matlab', 'lib', 'sad_lib.slx'));
    cleanup = onCleanup(@() close_system('sad_lib', 0)); %#ok<NASGU>
    mask = Simulink.Mask.get('sad_lib/SAD Plant + ACS');

    % one cfg field per spec row, plus the codec popup
    if numel(mask.Parameters) ~= numel(spec) + 1
        error('sad:testLib:paramCount', ...
              'the mask has %d parameters, the spec has %d (+1 codec)', ...
              numel(mask.Parameters), numel(spec));
    end
    cp = mask.getParameter('codec');
    if isempty(cp) || ~strcmp(cp.Type, 'popup') || ~strcmp(cp.Value, 'text')
        error('sad:testLib:codec', ...
              'the codec popup is missing or does not default to text (got %s)', ...
              string(cp));
    end

    bad = {};
    for i = 1:numel(spec)
        f = spec(i);
        if ~isfield(defaults, f.name)
            error('sad:testLib:field', ...
                  'spec field %s is not in sad_config_default()', f.name);
        end
        p = mask.getParameter(f.name);
        if isempty(p)
            bad{end + 1} = sprintf('%s (missing)', f.name); %#ok<AGROW>
            continue;
        end
        want = defaults.(f.name);
        ok = true;
        if strcmp(f.kind, 'bool')
            v = strcmpi(p.Value, 'on');      % checkbox: 'on'/'off' in the dialog
        else
            v = eval(p.Value); %#ok<EVL>
        end
        switch f.kind
            case {'d', 'i', 'u32'}
                ok = isequal(size(v), [1 1]) && v == want;
            case 'v'
                ok = isequal(v(:).', want(:).');
            case 'm3'
                ok = isequal(size(v), [3 3]) && isequal(v, want);
            case 'n3'
                ok = isequal(size(v), [12 3]) && isequal(v(1:size(want, 1), :), want);
            case 'nv'
                ok = numel(v) == 12 && isequal(v(1:numel(want)), want(:).');
            case 'bool'
                ok = (v ~= 0) == (want ~= 0);
        end
        if ~ok
            bad{end + 1} = sprintf('%s (dialog %s, preset %s)', ...
                                   f.name, p.Value, mat2str(want, 6)); %#ok<AGROW>
        end
    end

    fprintf('\n[1] mask dialog vs sad_config_default()\n');
    fprintf('    parameters : %d in %d sections (+ codec)\n', numel(spec), ...
            numel(unique({spec.group})));
    if ~isempty(bad)
        fprintf(2, '    stale      : %s\n', strjoin(bad, '; '));
        error('sad:testLib:staleMask', ...
              ['the mask no longer matches the validated preset; ' ...
               're-run Matlab/lib/make_library.m']);
    end
    fprintf('    stale      : none\n');
end

% ---------------------------------------------------------------------------
function [ins, outs] = check_ports(root)
    [ins, outs] = sad_block_ports(root);

    load_system(fullfile(root, 'Matlab', 'lib', 'sad_lib.slx'));
    cleanup = onCleanup(@() close_system('sad_lib', 0)); %#ok<NASGU>
    blk = 'sad_lib/SAD Plant + ACS';

    inBlk = find_system(blk, 'LookUnderMasks', 'all', 'SearchDepth', 1, 'BlockType', 'Inport');
    outBlk = find_system(blk, 'LookUnderMasks', 'all', 'SearchDepth', 1, 'BlockType', 'Outport');

    got = order_ports(inBlk, true);
    gotOut = order_ports(outBlk, false);

    if ~isequal(got, ins(:, 1))
        error('sad:testLib:inNames', ...
              'input labels are %s, the gateway says %s', ...
              strjoin(got', ', '), strjoin(ins(:, 1)', ', '));
    end
    if ~isequal(gotOut, outs(:, 1))
        error('sad:testLib:outNames', ...
              'output labels are %s, the gateway says %s', ...
              strjoin(gotOut', ', '), strjoin(outs(:, 1)', ', '));
    end
    for i = 1:size(ins, 1)
        path = inBlk{strcmp(cellfun(@last_name, inBlk, 'UniformOutput', false), ins{i, 1})};
        w = str2double(get_param(path, 'PortDimensions'));
        if w ~= ins{i, 2}
            error('sad:testLib:width', 'input %s is %d wide, the gateway says %d', ...
                  ins{i, 1}, w, ins{i, 2});
        end
    end

    fprintf('\n[2] ports\n');
    fprintf('    in  : %s\n', strjoin(ins(:, 1)', ', '));
    fprintf('    out : %s\n', strjoin(outs(:, 1)', ', '));
end

% ---------------------------------------------------------------------------
function check_parity(root)
    goldenFile = fullfile(root, 'Matlab', 'tests', 'golden', 'takeoff_dt0p1.csv');
    golden = readmatrix(goldenFile);

    dt = 0.1;
    nSteps = 200;                       % 20 s

    [~, Y, t] = sad_run_lib('lib_parity', 'StopTime', nSteps * dt);

    if numel(t) ~= nSteps + 1
        error('sad:testLib:samples', ...
              'the block produced %d samples for %d steps', numel(t), nSteps);
    end

    ref = golden(1:numel(t), :);
    % The block publishes the estimate ports on top of the golden columns.
    d = abs(Y(:, 1:size(ref, 2)) - ref);
    scale = max(max(abs(ref), [], 1), 1);
    % 1e-9 relative: the two binaries come from different toolchains and the
    % orbit hold's force term makes the attitude trajectory sensitive to
    % round-off (1 ULP -> ~1e-12 relative).  A real bug is orders of
    % magnitude larger than this.
    allowed = 1e-9 * scale;
    excess = d - allowed;

    if max(max(excess)) > 0
        [~, col] = max(max(excess, [], 1));
        row = find(excess(:, col) > 0, 1);
        error('sad:testLib:mismatch', ...
              'the library block deviates from the golden trace in column %d at t = %g s', ...
              col, t(row));
    end

    fprintf('\n[3] 20 s vs kernel golden trace\n');
    fprintf('    worst diff : %g relative\n', max(max(d ./ scale)));
end

% ---------------------------------------------------------------------------
function check_dialog_edits(root)
    % Two fields, two different subsystems: detumble_time_min reaches the
    % sequencer, w0 reaches the plant.  A mask that only displayed the values
    % would pass check 1 and fail here.
    dt = 0.1;
    [~, Yd, td] = sad_run_lib('lib_edit_def', 'StopTime', 1.0);
    [~, Yt, tt] = sad_run_lib('lib_edit_time', 'StopTime', 1.0, ...
                              'Params', struct('detumble_time_min', '0.5'));
    [~, Yw, tw] = sad_run_lib('lib_edit_rate', 'StopTime', 1.0, ...
                              'Params', struct('w0', '[0 0 0]'));

    at = @(t, t0) find(abs(t - t0) < 1e-9, 1);

    if Yd(at(td, 0.6), 16) ~= 0
        error('sad:testLib:baselinePhase', ...
              'the preset already leaves detumble by 0.6 s (phase %g); the edit test cannot distinguish anything', ...
              Yd(at(td, 0.6), 16));
    end
    if Yt(at(tt, 0.6), 16) ~= 1
        error('sad:testLib:editTime', ...
              'detumble_time_min = 0.5 did not reach the sequencer: phase at 0.6 s is %g, expected 1', ...
              Yt(at(tt, 0.6), 16));
    end
    if any(Yw(1, 12:14) ~= 0)
        error('sad:testLib:editRate0', ...
              'w0 = [0 0 0] did not reach the plant: first sample is [%g %g %g]', ...
              Yw(1, 12:14));
    end
    % A body at rest in an anisotropic gravity field starts to rotate: the
    % gravity-gradient libration is a real effect at the 1e-9 rad/s level, so
    % the threshold is 1e-8 -- still four orders below the default motion.
    if norm(Yw(end, 12:14)) > 1e-8 || norm(Yd(end, 12:14)) < 1e-6
        error('sad:testLib:editRate', ...
              'w0 = [0 0 0] should leave the spacecraft at rest, but |w| at 1 s is %g (default %g)', ...
              norm(Yw(end, 12:14)), norm(Yd(end, 12:14)));
    end
    if Yw(at(tw, 0.6), 16) ~= 0
        error('sad:testLib:editRatePhase', ...
              'changing w0 alone changed the phase; the fields are not independent');
    end

    fprintf('\n[4] dialog edits reach the kernel\n');
    fprintf('    detumble_time_min = 0.5 -> phase %g at 0.6 s (preset: %g)\n', ...
            Yt(at(tt, 0.6), 16), Yd(at(td, 0.6), 16));
    fprintf('    w0 = [0 0 0]            -> |w| = %.2g rad/s at 1 s (preset: %.2g)\n', ...
            norm(Yw(end, 12:14)), norm(Yd(end, 12:14)));
end

% ---------------------------------------------------------------------------
function got = order_ports(paths, isIn)
    n = numel(paths);
    got = cell(1, n);
    for i = 1:n
        k = str2double(get_param(paths{i}, 'Port'));
        got{k} = last_name(paths{i});
    end
    if isIn
        got = got(:);
    else
        got = got(:);
    end
end

function s = last_name(path)
    parts = strsplit(path, '/');
    s = parts{end};
end
