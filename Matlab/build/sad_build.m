function sad_build(varargin)
%SAD_BUILD  Build the SAD Simulink block MEX files from source.
%
%   sad_build                 % build everything that is not up to date
%   sad_build('Force',true)   % rebuild unconditionally
%   sad_build('Verbose',true) % show the full mex command lines
%
% Design rule (see contract/BLOCKS.md): the MEX is compiled **from source by
% MATLAB's own toolchain**.  No CMake objects, no prebuilt static libraries, no
% mixed runtimes.  That is what prevents the classic "invalid MEX-file" class of
% failure when somebody moves the package to another machine or MATLAB release.
%
% The gateway is plain C (`sfun_sad_block.c`): the ABI in contract/ is C99, so
% the S-function never includes a C++ header and never needs `extern "C"` around
% `simulink.c`.  Only the library sources are C++.

    p = inputParser;
    p.addParameter('Force',   false, @islogical);
    p.addParameter('Verbose', false, @islogical);
    p.parse(varargin{:});
    force   = p.Results.Force;
    verbose = p.Results.Verbose;

    root = sad_root();
    cpp  = fullfile(root, 'Python', 'SAD_Project', 'cpp');
    out  = fullfile(root, 'Matlab', 'bin');

    if ~exist(out, 'dir'); mkdir(out); end

    fprintf('SAD build\n');
    fprintf('  MATLAB  : %s (%s)\n', version('-release'), computer('arch'));
    fprintf('  root    : %s\n', root);
    fprintf('  output  : %s\n', out);

    % ---- toolchain -------------------------------------------------------
    cc = mex.getCompilerConfigurations('C++', 'Selected');
    if isempty(cc)
        error('sad:build:noCompiler', ...
            ['No C++ compiler is configured for MEX.\n' ...
             'Run  mex -setup C++  once and select a supported compiler.']);
    end
    fprintf('  compiler: %s %s\n', cc.Name, cc.Version);

    % ---- include paths ---------------------------------------------------
    inc = { ...
        fullfile(root, 'Matlab', 'contract'), ...
        cpp, ...
        fullfile(cpp, 'core'), ...
        fullfile(cpp, 'simulation'), ...
        fullfile(cpp, 'dynamics'), ...
        fullfile(cpp, 'actuators'), ...
        fullfile(cpp, 'sensors'), ...
        fullfile(cpp, 'environment'), ...
        fullfile(cpp, 'control'), ...
        fullfile(cpp, 'guidance'), ...
        fullfile(cpp, 'estimation'), ...
        fullfile(cpp, 'mission') };

    eigen = sad_find_eigen(root);
    inc{end+1} = eigen;
    fprintf('  eigen   : %s\n', eigen);

    % ---- library sources (C++) ------------------------------------------
    % Only what the validated flight loop needs.  No Heyoka, no Boost, no
    % pybind11, no Basilisk SDK: the MEX must depend on the C++ runtime only.
    lib = { ...
        fullfile(cpp, 'simulation',  'sad_single_run.cpp'), ...
        fullfile(cpp, 'dynamics',    'sad_dynamics.cpp'), ...
        fullfile(cpp, 'dynamics',    'sad_disturbance.cpp'), ...
        fullfile(cpp, 'actuators',   'sad_actuator_thruster.cpp'), ...
        fullfile(cpp, 'sensors',     'sad_sensor_startracker.cpp'), ...
        fullfile(cpp, 'sensors',     'sad_sensor_terma_startracker.cpp'), ...
        fullfile(cpp, 'sensors',     'sad_sensor_catalogue_startracker.cpp'), ...
        fullfile(cpp, 'sensors',     'sad_streak_model.cpp'), ...
        fullfile(cpp, 'sensors',     'sad_sensor_safran_imu.cpp'), ...
        fullfile(cpp, 'sensors',     'sad_sensor_imu.cpp'), ...
        fullfile(cpp, 'environment', 'sad_env_sun.cpp'), ...
        fullfile(cpp, 'control',     'sad_controller_quat_pd.cpp'), ...
        fullfile(cpp, 'control',     'sad_controller_lab_detumble.cpp'), ...
        fullfile(cpp, 'control',     'sad_controller_lab_pointing.cpp'), ...
        fullfile(cpp, 'core',        'sad_timing.cpp'), ...
        fullfile(cpp, 'guidance',    'sad_orbit_hold.cpp'), ...
        fullfile(cpp, 'estimation',  'sad_att_ukf.cpp'), ...
        fullfile(cpp, 'estimation',  'sad_qraukf.cpp'), ...
        fullfile(cpp, 'estimation',  'sad_filter_bank.cpp'), ...
        fullfile(cpp, 'mission',     'sad_mission_sequencer.cpp'), ...
        fullfile(cpp, 'external_environment', 'sad_external_environment.cpp') };

    missing = lib(~cellfun(@exist, lib));
    if ~isempty(missing)
        error('sad:build:missingSource', ...
            'Missing library source(s):\n  %s', strjoin(missing, '\n  '));
    end

    % ---- targets ---------------------------------------------------------
    % The MEX file name is decided by S_FUNCTION_NAME in the gateway (Simulink
    % resolves the block by that name), not by -outdir.  Keep them in sync.
    %   mex name, gateway (C), extra C++ sources
    % One gateway serves all block kinds (contract/BLOCKS.md §7).
    targets = { ...
        'sfun_sad_block', fullfile(root, 'Matlab', 'simulink', 'blocks', 'sfun_sad_block.c'), ...
            {fullfile(root, 'Matlab', 'simulink', 'abi', 'sad_simulink_core.cpp')} };

    defines = {'-DSAD_TIMING_DISABLE=1', '-DSAD_SIMULINK=1'};
    cflags  = 'CFLAGS=$CFLAGS -std=c99 -O3 -DNDEBUG';
    cxxflags = 'CXXFLAGS=$CXXFLAGS -std=c++17 -O3 -DNDEBUG';

    objdir = fullfile(root, 'Matlab', 'build', 'obj');
    if ~exist(objdir, 'dir'); mkdir(objdir); end

    % ---- nrlmsise-00 (C, compiled separately so it stays C89) -------
    % sad_external_environment.cpp pulls in the public-domain C reference;
    % it must not be compiled as C++.
    nrl_c = { fullfile(cpp, 'external_environment', 'nrlmsise00', 'nrlmsise-00.c'), ...
              fullfile(cpp, 'external_environment', 'nrlmsise00', 'nrlmsise-00_data.c') };
    c_lib = {};
    for ci = 1:numel(nrl_c)
        [~, bname, ~] = fileparts(nrl_c{ci});
        cname = [bname '.o'];
        cexist = fullfile(objdir, cname);
        if force || ~exist(cexist, 'file') || sad_needs_rebuild(cexist, {nrl_c{ci}}, inc)
            cargs = {'-c', '-O', cflags};
            for i = 1:numel(inc); cargs{end+1} = ['-I' inc{i}]; end %#ok<AGROW>
            cargs{end+1} = ['-I' fullfile(cpp, 'external_environment')];
            cargs{end+1} = ['-I' fullfile(cpp, 'external_environment', 'nrlmsise00')];
            fprintf('  cc      : nrlmsise-00 (C89)\n');
            here = cd(objdir);
            restore = onCleanup(@() cd(here));
            mex(cargs{:}, nrl_c{ci});
            clear restore;
            if ~exist(cexist, 'file')
                error('sad:build:noObject', 'mex -c did not produce %s', cexist);
            end
        end
        c_lib{end+1} = cexist; %#ok<AGROW>
    end

    for k = 1:size(targets, 1)
        name    = targets{k, 1};
        gateway = targets{k, 2};
        extra   = targets{k, 3};

        if ~exist(gateway, 'file')
            fprintf('  skip    : %s (gateway not present yet)\n', name);
            continue;
        end

        gwname  = [name '.o'];
        gwexist = fullfile(objdir, gwname);
        sources = [lib, extra, c_lib];
        sources = sources(cellfun(@exist, sources) > 0);

        % The gateway is compiled on its own, in C mode.  Compiling it as C++
        % inside one mex call would require `extern "C" { #include "simulink.c" }`
        % and would lose the C compiler's diagnostics; keeping the two
        % compilations separate is what makes the gateway genuinely C.
        if force || ~exist(gwexist, 'file') || sad_needs_rebuild(gwexist, {gateway}, inc)
            cargs = [{'-c', '-O', cflags}, defines];
            for i = 1:numel(inc); cargs{end+1} = ['-I' inc{i}]; end %#ok<AGROW>
            fprintf('  cc      : %s (C99)\n', name);
            if verbose; fprintf('            %s\n', strjoin([cargs, {gateway}], ' ')); end
            here = cd(objdir);
            restore = onCleanup(@() cd(here));
            mex(cargs{:}, gateway);
            clear restore;
            if ~exist(gwexist, 'file')
                error('sad:build:noObject', 'mex -c did not produce %s', gwexist);
            end
        end

        stamp = fullfile(out, [name '.' mexext]);
        if ~force && exist(stamp, 'file') && ...
                ~sad_needs_rebuild(stamp, [sources, {gwexist}], inc)
            fprintf('  up to date: %s\n', stamp);
            continue;
        end

        % -output is mandatory: mex otherwise names the MEX after the first
        % source on the command line, which is a library file, not the block.
        args = [{'-output', name, '-outdir', out, '-O', cxxflags}, defines];
        for i = 1:numel(inc); args{end+1} = ['-I' inc{i}]; end %#ok<AGROW>
        args = [args, sources, {gwexist}]; %#ok<AGROW>

        fprintf('  mex     : %s\n', name);
        if verbose
            fprintf('            %s\n', strjoin(args, ' '));
        end
        mex(args{:});
        fprintf('  built   : %s\n', fullfile(out, [name '.' mexext]));
    end

    % ---- helper MEX ------------------------------------------------------
    % sad_config_default() -> the validated preset as a struct, so that a user
    % can override one field instead of retyping forty.
    helper = fullfile(root, 'Matlab', 'simulink', 'abi', 'sad_config_default.cpp');
    core   = fullfile(root, 'Matlab', 'simulink', 'abi', 'sad_simulink_core.cpp');
    if exist(helper, 'file')
        hname  = 'sad_config_default';
        hstamp = fullfile(out, [hname '.' mexext]);
        hsrc   = [{helper, core}, lib, c_lib];
        if force || ~exist(hstamp, 'file') || sad_needs_rebuild(hstamp, hsrc, inc)
            hargs = [{'-output', hname, '-outdir', out, '-O', cxxflags}, defines];
            for i = 1:numel(inc); hargs{end+1} = ['-I' inc{i}]; end %#ok<AGROW>
            hargs = [hargs, hsrc]; %#ok<AGROW>
            fprintf('  mex     : %s\n', hname);
            if verbose; fprintf('            %s\n', strjoin(hargs, ' ')); end
            mex(hargs{:});
            fprintf('  built   : %s\n', hstamp);
        end
    end

    % ---- dispersion helper MEX -------------------------------------------
    % The Monte-Carlo model asks this for the dispersed initial condition of
    % each run; the law is the one the batch uses.
    disp_mex = fullfile(root, 'Matlab', 'simulink', 'abi', 'sad_dispersion_mex.cpp');
    if exist(disp_mex, 'file')
        dname  = 'sad_dispersion';
        dstamp = fullfile(out, [dname '.' mexext]);
        dsrc   = [{disp_mex, core}, fullfile(cpp, 'simulation', 'sad_dispersion.cpp'), lib, c_lib];
        if force || ~exist(dstamp, 'file') || sad_needs_rebuild(dstamp, dsrc, inc)
            dargs = [{'-output', dname, '-outdir', out, '-O', cxxflags}, defines];
            for i = 1:numel(inc); dargs{end+1} = ['-I' inc{i}]; end %#ok<AGROW>
            dargs = [dargs, dsrc]; %#ok<AGROW>
            fprintf('  mex     : %s\n', dname);
            mex(dargs{:});
            fprintf('  built   : %s\n', dstamp);
        end
    end
    fprintf('done.\n');
end

% ---------------------------------------------------------------------------
function root = sad_root()
% Repository root: Matlab/build -> Matlab -> root
    here = fileparts(mfilename('fullpath'));
    root = fileparts(fileparts(here));
end

% ---------------------------------------------------------------------------
function eigen = sad_find_eigen(root)
% Prefer the vendored copy (shipped in the release ZIP), fall back to the
% Basilisk SDK that the Python environment already provides (development).
    candidates = { ...
        fullfile(root, 'third_party', 'eigen'), ...
        fullfile(root, 'Python', 'env', 'lib', 'python3.11', 'site-packages', ...
                 'bsk_sdk', 'include', 'eigen3'), ...
        fullfile(root, 'Python', 'env', 'include', 'eigen3') };

    for i = 1:numel(candidates)
        if exist(fullfile(candidates{i}, 'Eigen', 'Dense'), 'file')
            eigen = candidates{i};
            return;
        end
    end
    error('sad:build:noEigen', ...
        ['Eigen 3.4 headers not found.\n' ...
         'Expected third_party/eigen/Eigen/Dense (shipped with the release ZIP).\n' ...
         'Searched:\n  %s'], strjoin(candidates, '\n  '));
end

% ---------------------------------------------------------------------------
function tf = sad_needs_rebuild(stamp, sources, inc)
% Cheap mtime check: rebuild if any source or any header in the include tree
% is newer than the existing MEX.
    d = dir(stamp);
    if isempty(d); tf = true; return; end
    t = d.datenum;

    for i = 1:numel(sources)
        s = dir(sources{i});
        if ~isempty(s) && s.datenum > t; tf = true; return; end
    end
    for i = 1:numel(inc)
        h = dir(fullfile(inc{i}, '**', '*.h'));
        if ~isempty(h) && any([h.datenum] > t); tf = true; return; end
    end
    tf = false;
end
