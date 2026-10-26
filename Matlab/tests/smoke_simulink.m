function smoke_simulink(varargin)
%SMOKE_SIMULINK  P2 gate: the block must behave like the kernel it wraps.
%
%   smoke_simulink                  % 20 s of the validated default scenario
%   smoke_simulink('StopTime', 5)   % shorter run
%   smoke_simulink('Config', 'cfg') % use the struct variable `cfg` as parameter
%   smoke_simulink('RelTol', 0)     % demand bit-identity (same compiler only)
%
% Two independent checks:
%
%   1. PLANT_ACS, default configuration: Simulink's discrete loop must reproduce
%      tests/golden/takeoff_dt0p1.csv, which the offline kernel wrote.  Two
%      different binaries (MATLAB's driver builds the MEX, make_golden.sh builds
%      the reference) land within a few ULP, so the gate is 1e-9 relative per
%      signal.  A real bug is orders of magnitude larger than that.
%
%   2. PLANT (Tier B): feed a known body torque into the wrench ports and check
%      that the plant accelerates by tau*dt/Ix.  This proves the input ports are
%      wired, the struct override reaches the ABI, and block_kind switches the
%      port geometry.

    root = fileparts(fileparts(fileparts(mfilename('fullpath'))));

    p = inputParser;
    p.addParameter('StopTime', 20, @(x) isnumeric(x) && isscalar(x) && x > 0);
    p.addParameter('Config', '', @(x) ischar(x) || isstring(x));
    % 1e-9 relative: the MEX and the reference are separate binaries and the
    % orbit hold's force term amplifies 1-ULP differences to ~1e-12 relative.
    p.addParameter('RelTol', 1e-9, @(x) isnumeric(x) && isscalar(x));
    p.addParameter('AbsTol', 0, @(x) isnumeric(x) && isscalar(x));
    p.addParameter('KeepModel', false, @islogical);
    p.parse(varargin{:});
    opt = p.Results;

    bin = fullfile(root, 'Matlab', 'bin');
    if ~exist(fullfile(bin, ['sfun_sad_block.' mexext]), 'file')
        error('sad:smoke:notBuilt', ...
              'sfun_sad_block.%s is missing. Run sad_build first.', mexext);
    end
    addpath(bin);
    addpath(fullfile(root, 'Matlab', 'tests'));

    if ~isempty(opt.Config) && ...
            evalin('base', sprintf('exist(''%s'',''var'')', opt.Config)) == 0
        error('sad:smoke:noConfig', ...
              'Variable ''%s'' does not exist in the base workspace.', opt.Config);
    end

    fprintf('\n=== SAD Simulink smoke test ===\n');

    check_acs_parity(root, opt);
    check_plant_torque(root);

    fprintf('\nPASS: the block matches the kernel and its ports do what they say.\n\n');
end

% ---------------------------------------------------------------------------
function check_acs_parity(root, opt)
    goldenFile = fullfile(root, 'Matlab', 'tests', 'golden', 'takeoff_dt0p1.csv');
    raw = strsplit(fileread(goldenFile), newline);
    names = string(strsplit(raw{1}, ','));
    golden = readmatrix(goldenFile);

    dt = 0.1;
    nSteps = round(opt.StopTime / dt);

    [Y, t, elapsed] = sad_run_block('sad_smoke_acs', char(opt.Config), ...
                                [3 3 4 1], [1 3 3 4 3 1 1 1 1 1 3 12], ...
                                nSteps * dt, dt, opt.KeepModel);

    if numel(t) ~= nSteps + 1
        error('sad:smoke:samples', ...
              'Simulink produced %d samples for %.1f s at dt = %g', ...
              numel(t), opt.StopTime, dt);
    end

    ref = golden(1:numel(t), :);
    d = abs(Y - ref);

    % The signals differ by nine orders of magnitude (1e7 m for r, 1e-6 rad/s
    % for w): one absolute tolerance would be meaningless for the orbit and
    % blind for the rates.
    scale = max(max(abs(ref), [], 1), 1);
    allowed = max(opt.AbsTol, opt.RelTol * scale);
    excess = d - allowed;
    [~, worstCol] = max(max(excess, [], 1));
    [worstDiff, rowAll] = max(max(d, [], 1));

    fprintf('\n[1] PLANT_ACS vs golden trace\n');
    fprintf('    run        : %d steps of %g s, %.2f s wall\n', nSteps, dt, elapsed);
    fprintf('    samples    : %d x %d doubles\n', size(Y, 1), size(Y, 2));
    fprintf('    worst diff : %s (col %d), %g absolute = %g relative\n', ...
            names(rowAll), rowAll, worstDiff, worstDiff / scale(rowAll));
    fprintf('    bit-exact  : %d of %d samples identical in every column\n', ...
            sum(all(d == 0, 2)), size(Y, 1));
    if abs(Y(end, 1) - nSteps * dt) > 1e-9
        fprintf('    note       : t drift at the end = %g s\n', ...
                Y(end, 1) - nSteps * dt);
    end

    if max(max(excess)) > 0
        row = find(excess(:, worstCol) > 0, 1);
        fprintf(2, '\nMISMATCH in %s at row %d (t = %g s)\n  block  %.17g\n  golden %.17g\n', ...
                names(worstCol), row, t(row), Y(row, worstCol), ref(row, worstCol));
        error('sad:smoke:mismatch', ...
              'block deviates from the golden trace by more than %g relative', ...
              opt.RelTol);
    end

    phase = Y(:, 16);
    if any(phase < 0)
        error('sad:smoke:fault', 'the default scenario latched a fault (phase = -1)');
    end
end

% ---------------------------------------------------------------------------
function check_plant_torque(root)
% Tier B: one step of a pure torque, checked against tau*dt/Ix.

    cfg = sad_config_default();
    cfg.block_kind = 2;                 % SAD_SL_BLOCK_PLANT
    cfg.gravity_gradient = 0;           % isolate the torque
    cfg.w0 = [0 0 0];
    cfg.inertia = diag([0.10 0.12 0.14]);
    assignin('base', 'sad_plant_cfg', cfg);

    dt = 0.1;
    tau = [0.05 0 0];
    nSteps = 1;

    [Y, ~, ~] = sad_run_block('sad_smoke_plant', 'sad_plant_cfg', [3 3], [3 3 4 3], ...
                          nSteps * dt, dt, false, [0 0 0 tau]);

    wAfter = Y(end, 11:13);
    expected = tau * dt / 0.10;         % w0 = 0, no cross coupling
    err = max(abs(wAfter - expected));

    fprintf('\n[2] PLANT (Tier B) torque response\n');
    fprintf('    ports      : %d in, %d out\n', 2, 4);
    fprintf('    tau        : [%g %g %g] N m for %g s\n', tau, dt);
    fprintf('    w after    : [%.12g %.12g %.12g]\n', wAfter);
    fprintf('    expected   : [%.12g %.12g %.12g]\n', expected);
    fprintf('    error      : %g\n', err);

    if err > 1e-9
        error('sad:smoke:plant', ...
              'PLANT block torque response is wrong by %g rad/s', err);
    end
end
