function test_tierb(varargin)
%TEST_TIERB  P5 gate: the Tier B component blocks.
%
%   test_tierb
%
% The Tier B blocks are published alongside the Tier A scenario runner:
%
%   SAD Sun, SAD Star Tracker, SAD Attitude Filter, SAD Sequencer,
%   SAD Controller (quat PD), SAD Thruster Set, SAD Orbit Hold, SAD Plant
%
% Three checks, all through the masked library block (never the S-function):
%
%   1. the library contains exactly the blocks lib/sad_block_kinds.m lists;
%   2. every dialog carries exactly the fields `sad_mask_spec.m` assigns to
%      that block, and every default equals the validated preset;
%   3. each block, driven by the input columns of its golden CSV, reproduces
%      the module's output columns to 1e-12 relative.
%
% The golden CSVs come from tests/make_tierb_golden.cpp, which calls the
% library modules directly; see tests/run_tierb_golden.sh.

    root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
    addpath(fullfile(root, 'Matlab', 'bin'));
    addpath(fullfile(root, 'Matlab', 'lib'));
    addpath(fullfile(root, 'Matlab', 'tests'));

    libFile = fullfile(root, 'Matlab', 'lib', 'sad_lib.slx');
    if ~exist(libFile, 'file')
        error('sad:testTierB:noLib', ...
              'Matlab/lib/sad_lib.slx is missing. Run make_library first.');
    end

    fprintf('\n=== P5: Tier B component blocks ===\n');

    K = sad_block_kinds();
    check_block_set(root, K);
    check_masks(root, K);
    replay_all(root, K);
end

% ---------------------------------------------------------------------------
function check_block_set(root, K)
    load_system(fullfile(root, 'Matlab', 'lib', 'sad_lib.slx'));
    cleanup = onCleanup(@() close_system('sad_lib', 0)); %#ok<NASGU>

    got = find_system('sad_lib', 'SearchDepth', 1, 'BlockType', 'SubSystem');
    got = setdiff(got, {'sad_lib'});
    names = cellfun(@(p) regexprep(p, '^sad_lib/', ''), got, ...
                    'UniformOutput', false);

    want = {K.name};
    missing = setdiff(want, names);
    extra = setdiff(names, want);
    if ~isempty(missing) || ~isempty(extra)
        error('sad:testTierB:blocks', ...
              'library has %d blocks; missing: %s; unexpected: %s', ...
              numel(names), strjoin(missing, ', '), strjoin(extra, ', '));
    end

    fprintf('\n[1] library block set\n');
    fprintf('    blocks : %d (%s)\n', numel(names), strjoin(want, ', '));
end

% ---------------------------------------------------------------------------
function check_masks(root, K)
    defaults = sad_config_default();
    spec = sad_mask_spec();

    load_system(fullfile(root, 'Matlab', 'lib', 'sad_lib.slx'));
    cleanup = onCleanup(@() close_system('sad_lib', 0)); %#ok<NASGU>

    total = 0;
    for k = 1:numel(K)
        blk = ['sad_lib/' K(k).name];
        mask = Simulink.Mask.get(blk);
        if isempty(mask)
            error('sad:testTierB:noMask', '%s has no mask', K(k).name);
        end

        fields = spec(arrayfun(@(r) any(strcmp(K(k).key, r.kinds)), spec));
        % one cfg field per spec row, plus the codec popup
        if numel(mask.Parameters) ~= numel(fields) + 1
            error('sad:testTierB:paramCount', ...
                  '%s has %d parameters, sad_mask_spec says %d (+1 codec)', ...
                  K(k).name, numel(mask.Parameters), numel(fields));
        end
        cp = mask.getParameter('codec');
        if isempty(cp) || ~strcmp(cp.Type, 'popup')
            error('sad:testTierB:codec', '%s has no codec popup', K(k).name);
        end

        for i = 1:numel(fields)
            f = fields(i);
            p = mask.getParameter(f.name);
            if isempty(p)
                error('sad:testTierB:missing', ...
                      '%s has no parameter %s', K(k).name, f.name);
            end
            check_default(K(k).name, f, p, defaults.(f.name));
            total = total + 1;
        end

        % the block kind is not a dialog field: the generator writes it
        if ~contains(mask.Initialization, sprintf('cfg.block_kind = %d;', K(k).kind))
            error('sad:testTierB:kind', ...
                  '%s does not set block_kind = %d in its initialisation', ...
                  K(k).name, K(k).kind);
        end
        if ~contains(mask.Initialization, 'sad_config_default()')
            error('sad:testTierB:preset', ...
                  '%s does not start from sad_config_default()', K(k).name);
        end
    end

    fprintf('\n[2] mask dialogs\n');
    fprintf('    parameters : %d across %d blocks, all equal to the preset\n', ...
            total, numel(K));
end

% ---------------------------------------------------------------------------
function check_default(block, f, p, want)
    if strcmp(f.kind, 'bool')
        v = strcmpi(p.Value, 'on');
        ok = (v ~= 0) == (want ~= 0);
    else
        v = eval(p.Value); %#ok<EVL>
        switch f.kind
            case {'d', 'i', 'u32'}
                ok = isequal(size(v), [1 1]) && v == want;
            case 'v'
                ok = isequal(v(:).', want(:).');
            case 'm3'
                ok = isequal(size(v), [3 3]) && isequal(v, want);
            case 'n3'
                ok = isequal(size(v), [12 3]) && ...
                     isequal(v(1:size(want, 1), :), want);
            case 'nv'
                ok = numel(v) == 12 && isequal(v(1:numel(want)), want(:).');
            otherwise
                ok = false;
        end
    end
    if ~ok
        error('sad:testTierB:stale', ...
              '%s: dialog %s is %s, the preset is %s', ...
              block, f.name, p.Value, mat2str(want, 6));
    end
end

% ---------------------------------------------------------------------------
function replay_all(root, K)
    % key, golden file, mask overrides.  The sequencer reference shortens
    % detumble so the trace crosses both phase boundaries; the block is given
    % the same value, and the default is checked separately in [2].
    cases = { ...
        'sun',         'tierb_sun.csv',         struct(); ...
        'startracker', 'tierb_startracker.csv', struct(); ...
        'sequencer',   'tierb_sequencer.csv',   struct('detumble_time_min', '0'); ...
        'controller',  'tierb_controller.csv',  struct(); ...
        'thruster',    'tierb_thruster.csv',    struct(); ...
        'imu',         'tierb_imu.csv',         struct(); ...
        'estimator',   'tierb_estimator.csv',   struct()};

    fprintf('\n[3] golden replay (module reference -> masked block)\n');
    worst = 0.0;
    for c = 1:size(cases, 1)
        key = cases{c, 1};
        file = fullfile(root, 'Matlab', 'tests', 'golden', cases{c, 2});
        if ~exist(file, 'file')
            error('sad:testTierB:golden', ...
                  '%s is missing. Run tests/run_tierb_golden.sh.', file);
        end

        data = readmatrix(file);
        t = data(:, 1);
        [ins, outs] = sad_block_ports(root, key);
        inW  = cell2mat(ins(:, 2))';
        outW = cell2mat(outs(:, 2))';

        nu = sum(inW);
        ny = sum(outW);
        if size(data, 2) ~= 1 + nu + ny
            error('sad:testTierB:golden', ...
                  '%s has %d columns, %d inputs + %d outputs need %d', ...
                  cases{c, 2}, size(data, 2), nu, ny, 1 + nu + ny);
        end

        % one time series per input port, in port order
        series = cell(1, numel(inW));
        off = 0;
        for i = 1:numel(inW)
            w = inW(i);
            series{i} = data(:, 1 + off + (1:w));
            off = off + w;
        end

        [~, Y, tt] = sad_run_lib(['tierb_' key], ...
                                 'Block', key, ...
                                 'Params', cases{c, 3}, ...
                                 'InputSeries', {t, series}, ...
                                 'StopTime', t(end));

        ref = data(:, 1 + nu + (1:ny));
        if size(Y, 1) ~= size(ref, 1)
            error('sad:testTierB:samples', ...
                  '%s produced %d samples, the golden has %d', ...
                  key, size(Y, 1), size(ref, 1));
        end
        if any(abs(tt(:) - t(:)) > 1e-9)
            error('sad:testTierB:time', ...
                  '%s sample times differ from the golden', key);
        end

        d = abs(Y - ref);
        scale = max(max(abs(ref), [], 1), 1);
        rel = max(max(d ./ scale));
        worst = max(worst, rel);
        if rel > 1e-12
            [~, col] = max(max(d ./ scale, [], 1));
            row = find(d(:, col) ./ scale(col) > 1e-12, 1);
            error('sad:testTierB:mismatch', ...
                  '%s deviates in output column %d at t = %g s (relative %g)', ...
                  key, col, tt(row), rel);
        end

        fprintf('    %-12s %2d in / %2d out, %3d samples   worst %g\n', ...
                key, numel(inW), numel(outW), size(Y, 1), rel);
    end
    fprintf('    all blocks : worst %g relative\n', worst);
end
