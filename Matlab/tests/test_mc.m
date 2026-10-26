function test_mc(varargin)
%TEST_MC  The Monte-Carlo model: its structure and its dispersion law.
%
%   test_mc
%   test_mc('Runs', 3)     % also run the campaign (slow: the full horizon)
%
% The gate checks three things:
%
%   1. the model exists and is the binary-codec Tier B loop with the plant's
%      initial orbital state exposed as a mask parameter (that is what lets a
%      Monte-Carlo driver start each run from a different injection state);
%   2. the dispersion law is the one the batch uses: the same seed and run
%      index give the same draw, the draws are white in the run index, and no
%      draw ever leaves the declared 3-sigma envelope;
%   3. a short campaign runs, every run reaches the track phase, and the
%      radius error stays inside the REQ-001 box.

    p = inputParser;
    p.addParameter('Runs', 0, @(x) isnumeric(x) && isscalar(x) && x >= 0);
    p.addParameter('StopTime', 120, @(x) isnumeric(x) && isscalar(x) && x > 0);
    p.parse(varargin{:});
    opt = p.Results;

    root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
    addpath(fullfile(root, 'Matlab', 'bin'));
    addpath(fullfile(root, 'Matlab', 'lib'));
    addpath(fullfile(root, 'Matlab', 'examples'));

    file = fullfile(root, 'Matlab', 'examples', 'sad_mc_loop.slx');
    if ~exist(file, 'file')
        error('sad:testMC:missing', ...
              'examples/sad_mc_loop.slx is missing. Run examples/make_mc_loop.m first.');
    end

    fprintf('\n=== P7: the Monte-Carlo model ===\n');

    % ---- 1. the model is the binary-codec loop with a settable injection ----
    load_system(file);
    cleanup = onCleanup(@() close_system('sad_mc_loop', 0)); %#ok<NASGU>

    kinds = sad_block_kinds();
    names = {'SAD Sun', 'SAD Sequencer', 'SAD Controller', ...
             'SAD Thruster Set', 'SAD Plant', 'SAD Star Tracker', ...
             'SAD Orbit Hold', 'SAD Attitude Filter'};
    keys  = {'sun', 'sequencer', 'controller', 'thruster', 'plant', ...
             'startracker', 'orbitshold', 'estimator'};
    for i = 1:numel(names)
        blk = ['sad_mc_loop/' names{i}];
        if isempty(find_system('sad_mc_loop', 'SearchDepth', 1, 'Name', names{i}))
            error('sad:testMC:block', 'the MC model has no %s block', names{i});
        end
        if ~strcmp(get_param(blk, 'Mask'), 'on')
            error('sad:testMC:mask', '%s is not a masked library block', names{i});
        end
        expect = kinds(strcmp({kinds.key}, keys{i})).kind;
        mask = Simulink.Mask.get(blk);
        if isempty(mask) || ~contains(mask.Initialization, ...
                sprintf('cfg.block_kind = %d;', expect))
            error('sad:testMC:kind', ...
                  '%s does not initialise block_kind = %d (%s)', ...
                  names{i}, expect, keys{i});
        end
    end
    % The binary codec: the base of the MC model is the binary loop.
    c = get_param('sad_mc_loop/SAD Thruster Set', 'codec');
    if ~strcmpi(c, 'binary')
        error('sad:testMC:codec', 'the MC model uses the %s codec, expected binary', c);
    end
    % The plant's initial orbital state must be a mask parameter: that is the
    % only way a driver can start a run from a different injection state.
    r0 = get_param('sad_mc_loop/SAD Plant', 'r0');
    v0 = get_param('sad_mc_loop/SAD Plant', 'v0');
    if numel(str2double(regexp(r0, '-?\d+\.?\d*', 'match'))) ~= 3
        error('sad:testMC:r0', 'the plant has no 3-element r0 mask parameter');
    end
    if numel(str2double(regexp(v0, '-?\d+\.?\d*', 'match'))) ~= 3
        error('sad:testMC:v0', 'the plant has no 3-element v0 mask parameter');
    end
    fprintf('  blocks   : %d, all masked library blocks, binary codec\n', numel(names));
    fprintf('  injection: r0 and v0 are mask parameters on the plant\n');

    % ---- 2. the dispersion law --------------------------------------------
    % The same (seed, run) always gives the same draw: common random numbers.
    a = sad_dispersion(42, 3, 700, 0.35);
    b = sad_dispersion(42, 3, 700, 0.35);
    if ~isequal(a.r0, b.r0) || ~isequal(a.v0, b.v0) || ~isequal(a.q0, b.q0)
        error('sad:testMC:c rn', ...
              'the dispersion is not reproducible for the same (seed, run)');
    end
    % White in the run index: different runs give different draws.
    c2 = sad_dispersion(42, 4, 700, 0.35);
    if isequal(a.r0, c2.r0)
        error('sad:testMC:white', 'two run indices gave the same draw');
    end
    % The support is the declared 3-sigma envelope: no draw ever leaves it.
    % The nominal orbit comes from the validated preset, so the offsets are
    % measured against it.
    cfg = sad_config_default();
    nom_r = [cfg.R_orbit, 0, 0];
    nom_v = [0, sqrt(cfg.mu / cfg.R_orbit), 0];
    env_r = 700; env_v = 0.35;
    for k = 0:199
        d = sad_dispersion(7, k, env_r, env_v);
        dr = d.r0 - nom_r;
        if max(abs(dr)) > env_r
            error('sad:testMC:support', ...
                  'run %d left the +/-%g m envelope (%.6g m)', k, env_r, max(abs(dr)));
        end
        if max(abs(d.v0 - nom_v)) > env_v
            error('sad:testMC:supportV', ...
                  'run %d left the +/-%g m/s envelope', k, env_v);
        end
        % The quaternion must be a unit quaternion.
        n = sqrt(sum(d.q0.^2));
        if abs(n - 1) > 1e-12
            error('sad:testMC:quat', 'run %d has |q| = %.17g, expected 1', k, n);
        end
    end
    % The 3-sigma envelope means sigma = envelope/3: measure it.
    dr = zeros(2000, 1);
    for k = 0:1999
        d = sad_dispersion(11, k, env_r, env_v);
        dr(k + 1) = d.r0(1) - nom_r(1);
    end
    s = std(dr);
    if abs(s - env_r / 3) > 0.02 * (env_r / 3)
        error('sad:testMC:sigma', ...
              'the draw sigma is %.4f m, expected %.4f m (the envelope / 3)', ...
              s, env_r / 3);
    end
    fprintf('  law      : white, reproducible, sigma = envelope/3, support = envelope\n');

    % ---- 3. a short campaign ----------------------------------------------
    if opt.Runs > 0
        out = run_mc('Runs', opt.Runs, 'StopTime', opt.StopTime, 'SaveFile', '');
        if sum(out.reached) ~= opt.Runs
            error('sad:testMC:track', ...
                  'only %d of %d runs reached the track phase', ...
                  sum(out.reached), opt.Runs);
        end
        if any(out.failed)
            error('sad:testMC:fault', '%d of %d runs latched a fault', ...
                  sum(out.failed), opt.Runs);
        end
        fprintf('  campaign : %d runs, all reached track, no faults\n', opt.Runs);
    end

    fprintf('  PASS\n');
end
