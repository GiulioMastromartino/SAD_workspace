function make_mc_loop(varargin)
%MAKE_MC_LOOP  Generate examples/sad_mc_loop.slx: the Monte-Carlo model.
%
%   make_mc_loop
%
% The model is the binary-codec Tier B loop (examples/sad_binary_loop.slx) with
% one addition: the plant's initial orbital state (r0, v0) is a mask
% parameter, so a Monte-Carlo driver can start every run from a different
% point of the dispersion ensemble.
%
% The ensemble itself is *not* in the model: the contract keeps dispersion out
% of the block ("the block takes explicit initial conditions").  The driver
% (examples/run_mc.m) asks the sad_dispersion helper -- the same law the batch
% uses (a bounded white Gaussian truncated at 3 sigma) -- for the initial
% condition of each run and sets it here.
%
% Run Matlab/build/sad_build.m and Matlab/lib/make_library.m first.

    root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
    p = inputParser;
    p.addParameter('FileName', fullfile(root, 'Matlab', 'examples', 'sad_mc_loop.slx'), ...
                   @(x) ischar(x) || isstring(x));
    p.addParameter('Base', fullfile(root, 'Matlab', 'examples', 'sad_binary_loop.slx'), ...
                   @(x) ischar(x) || isstring(x));
    p.parse(varargin{:});
    opt = p.Results;

    if ~exist(opt.Base, 'file')
        error('sad:mc:noBase', ...
              'The base model %s is missing. Run examples/make_binary_loop.m first.', ...
              opt.Base);
    end

    % The base is the binary loop: same blocks, same wiring, binary codec.
    copyfile(opt.Base, opt.FileName, 'f');

    [~, mdl] = fileparts(opt.FileName);
    load_system(opt.FileName);
    cleanup = onCleanup(@() close_system(mdl, 0)); %#ok<NASGU>
    % The plant's initial state is what the Monte-Carlo driver sets per run.
    set_param([mdl '/SAD Plant'], 'r0', '[6978137 0 0]');
    set_param([mdl '/SAD Plant'], 'v0', '[0 7557.865 0]');
    save_system(mdl, opt.FileName);

    fprintf('wrote %s\n', opt.FileName);
    fprintf(['  blocks   : SAD Sun, SAD Sequencer, SAD Controller, ' ...
             'SAD Thruster Set, SAD Plant, SAD Star Tracker, SAD Orbit Hold, ' ...
             'SAD Attitude Filter\n']);
    fprintf('  codec    : binary\n');
    fprintf('  MC       : 50 runs, initial condition from sad_dispersion (the batch law)\n');
    fprintf('\nRun it with examples/run_mc.m\n');
end
