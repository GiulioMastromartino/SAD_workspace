function make_library(varargin)
%MAKE_LIBRARY  Generate lib/sad_lib.slx: one masked subsystem per block kind.
%
%   make_library                  % rebuild the library
%   make_library('Verbose', true) % print every mask parameter
%
% The library contains the blocks listed by `lib/sad_block_kinds.m`:
%
%   SAD Plant + ACS           the whole flight loop (Tier A, scenario runner)
%   SAD Sun                   sun direction / pointing quaternion
%   SAD Star Tracker          truth attitude -> noisy measurement
%   SAD Attitude Filter       tracker + gyro -> attitude estimate (EST-001)
%   SAD Sequencer             detumble -> slew -> track phase logic
%   SAD Controller (quat PD)  quaternion PD, three gain sets
%   SAD Thruster Set          wrench -> jet throttles + fuel
%   SAD Plant                 body wrench -> orbital state
%   SAD Quaternion Error      two quaternions -> ZYX Euler difference [arcsec]
%   SAD IMU                   truth rate -> gyro measurement + bias
%   SAD Lab 10 Detumbling      rate error and proportional torque command
%   SAD Lab 10 Pointing        tracking errors and Lyapunov torque command
%
% Every block is built the same way:
%
%   - inside it, one S-function (sfun_sad_block) plus one Inport and one
%     Outport per signal.  The Inport/Outport block names are what give the
%     library block its port labels; an S-function cannot label its ports.
%   - the port geometry comes from the gateway's PortSpec tables
%     (`lib/sad_block_ports.m`), never from a list retyped here.
%   - the mask dialog is generated from two sources: the field list from
%     `lib/sad_mask_spec.m` (filtered to the fields this block consumes), the
%     default values from `sad_config_default()` (the MEX reading the preset).
%   - the mask Initialization builds a `sad_sl_config` overlay from the dialog
%     fields, sets `block_kind`, and leaves it in the mask workspace as `cfg`,
%     which is exactly what the S-function's `Parameters` field names.
%
% Everything is generated, so this file is the unit of truth: after changing
% the preset or the spec, re-run it.  `tests/test_library.m` fails if the ACS
% mask no longer matches `sad_config_default()`, and `tests/test_tierb.m` does
% the same for every component mask and replays its module reference trace.
%
% Run Matlab/build/sad_build.m first: the mask calls sad_config_default() and
% the block calls sfun_sad_block at compile time.

    p = inputParser;
    p.addParameter('Verbose', false, @islogical);
    p.parse(varargin{:});
    verbose = p.Results.Verbose;

    root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
    bin  = fullfile(root, 'Matlab', 'bin');
    lib  = fullfile(root, 'Matlab', 'lib');

    addpath(bin);
    addpath(lib);
    for m = {'sfun_sad_block', 'sad_config_default'}
        if ~exist(fullfile(bin, [m{1} '.' mexext]), 'file')
            error('sad:lib:notBuilt', ...
                  '%s.%s is missing. Run sad_build first (cd Matlab/build).', ...
                  m{1}, mexext);
        end
    end

    spec     = sad_mask_spec();
    defaults = sad_config_default();
    kinds    = sad_block_kinds();

    % Build under a scratch name: `sad_lib` is on the path (we just added it),
    % and creating a model with the name of a file on the path warns about
    % shadowing.  save_system renames the model to the file's base name.
    mdl = 'sad_lib_build';
    if bdIsLoaded(mdl); close_system(mdl, 0); end
    new_system(mdl, 'Library');

    y = 40;
    for i = 1:numel(kinds)
        [ins, outs] = sad_block_ports(root, kinds(i).key);
        fields = spec(arrayfun(@(r) any(strcmp(kinds(i).key, r.kinds)), spec));

        h = build_block(mdl, kinds(i), fields, defaults, ins, outs, y, verbose);

        fprintf('  %-26s kind %d  %2d in / %2d out  %2d params, %d sections\n', ...
                kinds(i).name, kinds(i).kind, size(ins, 1), size(outs, 1), ...
                numel(fields), numel(unique({fields.group})));
        y = y + h + 80;
    end

    file = fullfile(lib, 'sad_lib.slx');
    save_system(mdl, file);      % renames the model to sad_lib
    close_system('sad_lib', 0);

    fprintf('wrote %s\n', file);
    fprintf('  blocks  : %s\n', strjoin({kinds.name}, ', '));
end

% ---------------------------------------------------------------------------
function h = build_block(mdl, kind, fields, defaults, ins, outs, y, verbose)
% One masked subsystem: S-function + named ports + generated mask.
    name = kind.name;
    blk  = [mdl '/' name];

    n_in  = size(ins, 1);
    n_out = size(outs, 1);
    inner = max(160, 34 * max(n_in, n_out) + 40);
    h     = inner + 20;

    add_block('simulink/Ports & Subsystems/Subsystem', blk, ...
              'Position', [60 y 340 y + h]);
    delete_block([blk '/In1']);
    delete_block([blk '/Out1']);

    % Use a literal kind while wiring, before the mask workspace exists.
    % This exposes the correct port count during add_line.
    sf = [blk '/S-Function'];
    add_block('simulink/User-Defined Functions/S-Function', sf, ...
              'FunctionName', 'sfun_sad_block', ...
              'Parameters', sprintf('struct(''block_kind'', %d)', kind.kind), ...
              'Position', [140 10 250 inner - 10]);

    for i = 1:n_in
        yy = 20 + (i - 1) * 34;
        add_block('simulink/Sources/In1', [blk '/' ins{i, 1}], ...
                  'Port', num2str(i), ...
                  'PortDimensions', num2str(ins{i, 2}), ...
                  'Position', [40 yy 70 yy + 14]);
        add_line(blk, [ins{i, 1} '/1'], sprintf('S-Function/%d', i), ...
                 'autorouting', 'on');
    end

    for i = 1:n_out
        yy = 20 + (i - 1) * 34;
        add_block('simulink/Sinks/Out1', [blk '/' outs{i, 1}], ...
                  'Port', num2str(i), ...
                  'Position', [300 yy 330 yy + 14]);
        add_line(blk, sprintf('S-Function/%d', i), [outs{i, 1} '/1'], ...
                 'autorouting', 'on');
    end

    % ---- the mask --------------------------------------------------------
    mask = Simulink.Mask.create(blk);
    mask.Type = name;

    % Icon text.  `disp` draws every call at the icon centre, so several
    % `disp` calls overlap into illegible text on a small block; place the
    % lines explicitly instead.  The block name is the first line, so the icon
    % stays readable when the instance name is something else.
    mask.IconUnits = 'normalized';
    % The icon may only name fields the block actually has: a mask display
    % that references a missing parameter is a warning on every open, and it
    % is the kind of thing that hides a real error.
    hasDt = any(strcmp({fields.name}, 'dt'));
    abi = abi_version(fileparts(fileparts(fileparts(mfilename('fullpath')))));
    hasQuat = ~strcmp(kind.key, 'thruster');   % only the thruster has no attitude
    if strcmp(kind.key, 'quaterr')
        % A converter, not a physics model: say what it takes and gives.
        midLine = 'text(0.5, 0.40, ''q_ref, q in'', ''horizontalAlignment'', ''center'');\n';
        lowLine = 'text(0.5, 0.14, ''ZYX Euler diff [arcsec]'', ''horizontalAlignment'', ''center'');';
    elseif strcmp(kind.key, 'imu')
        midLine = 'text(0.5, 0.40, ''gyro model'', ''horizontalAlignment'', ''center'');\n';
        lowLine = 'text(0.5, 0.14, ''w -> omega_meas, bias'', ''horizontalAlignment'', ''center'');';
    elseif strcmp(kind.key, 'lab_detumble')
        midLine = sprintf('text(0.5, 0.40, sprintf(''dt = %%g s'', dt), ''horizontalAlignment'', ''center'');\n');
        lowLine = 'text(0.5, 0.14, ''rate damping'', ''horizontalAlignment'', ''center'');';
    elseif hasDt
        midLine = sprintf('text(0.5, 0.40, sprintf(''ABI %d, dt = %%g s'', dt), ''horizontalAlignment'', ''center'');\n', abi);
    else
        midLine = sprintf('text(0.5, 0.40, ''ABI %d'', ''horizontalAlignment'', ''center'');\n', abi);
    end
    if ~any(strcmp(kind.key, {'quaterr', 'imu', 'lab_detumble'}))
        if hasQuat
            lowLine = 'text(0.5, 0.14, ''q: b<-i, scalar last'', ''horizontalAlignment'', ''center'');';
        else
            lowLine = 'text(0.5, 0.14, ''wrench in, wrench out'', ''horizontalAlignment'', ''center'');';
        end
    end
    mask.Display = sprintf([ ...
        'text(0.5, 0.66, ''%s'', ''horizontalAlignment'', ''center'');\n' ...
        '%s' ...
        '%s'], name, midLine, lowLine);

    % Consolidated help text: one section per block, with a short "how to use"
    % and the input/output port tables.  The port lists come from sad_block_ports
    % (the same source as the mask), so they cannot drift.
    inLines = cell(size(ins, 1), 1);
    for i = 1:size(ins, 1)
        inLines{i} = sprintf('  %-14s  width %d', ins{i, 1}, ins{i, 2});
    end
    outLines = cell(size(outs, 1), 1);
    for i = 1:size(outs, 1)
        outLines{i} = sprintf('  %-14s  width %d', outs{i, 1}, outs{i, 2});
    end
    inHelp = strjoin(inLines, newline);
    outHelp = strjoin(outLines, newline);

    % The converter needs its convention spelled out; the physics blocks below
    % already state theirs in the shared block.
    if strcmp(kind.key, 'quaterr')
        special = [ ...
            'q_err = q (x) conj(q_ref): the rotation that takes q_ref to q,\n' ...
            'shortest path (qw >= 0).  The three outputs are its ZYX Euler\n' ...
            'angles yaw, pitch and roll, wrapped to (-180, 180] deg and\n' ...
            'scaled to arcseconds (1 arcsec = 4.8481e-6 rad), i.e. q - q_ref.\n' ...
            'Equivalent to the columns of\n' ...
            'quat2eul(quatmultiply(q, quatconj(q_ref)), ''ZYX'') * 180/pi * 3600.\n\n'];
    else
        special = '';
    end

    mask.Help = sprintf([ ...
        '%s (SAD, ABI %d)\n\n%s\n\n%s' ...
        'How to use\n' ...
        '  1. Drag the block from lib/sad_lib.slx (or add_block(''sad_lib/%s'', ...)).\n' ...
        '  2. Double-click to edit; defaults are the validated preset.\n' ...
        '  3. Use a fixed-step discrete solver at cfg.dt (default 0.1 s).\n' ...
        '  4. Feed the inputs below; leave unused ones at zero.\n' ...
        '  5. Log t and phase first; phase = -1 means a latched fault.\n\n' ...
        'Inputs (%d)\n%s\n\n' ...
        'Outputs (%d)\n%s\n\n' ...
        'Conventions\n' ...
        '  quaternions  scalar last [qx qy qz qw], body-from-inertial\n' ...
        '  angles       rad, except the outputs suffixed _deg and _arcsec\n' ...
        '  sample time  cfg.dt, default 0.1 s; the block is discrete\n\n' ...
        'Outputs are a function of the input at this sample and of the state\n' ...
        'left by the previous one (direct feedthrough since ABI 3), so a closed\n' ...
        'loop has no sample of latency and the first output is y(t = 0).\n\n' ...
        'A configuration error stops the simulation with a message naming the\n' ...
        'field.  The ACS block latches a physics fault as phase = -1 and keeps\n' ...
        'running; the component blocks have no phase port and stop instead.\n\n' ...
        'Parameter values are the validated preset unless you edit them.\n' ...
        'The codec popup selects how a component rolls back its state during\n' ...
        'the Simulink output pass: text (default, the SimState blob) or binary\n' ...
        '(fixed-size snapshot, same numbers, much faster in a wired loop).\n' ...
        'Run Matlab/sad_setup.m once per MATLAB session before using the block.\n'], ...
        name, abi, kind.tag, special, name, numel(ins), inHelp, numel(outs), outHelp);

    % header + parameters, in spec order, grouped
    group = '';
    hdr = 0;
    for i = 1:numel(fields)
        f = fields(i);
        if ~strcmp(f.group, group)
            group = f.group;
            hdr = hdr + 1;
            mask.addDialogControl('Type', 'text', 'Name', sprintf('hdr%d', hdr), ...
                                  'Prompt', upper(group));
        end
        switch f.kind
            case 'bool'
                % A checkbox, not a popup: a popup hands the mask workspace the
                % selected index, not the string, and the kernel needs 0/1.
                mask.addParameter('Type', 'checkbox', 'Name', f.name, ...
                                  'Prompt', f.prompt, ...
                                  'Value', default_value(defaults, f), ...
                                  'Description', f.tip, 'ShowTooltip', 'on', ...
                                  'Tunable', 'off');
            otherwise
                mask.addParameter('Type', 'edit', 'Name', f.name, ...
                                  'Prompt', f.prompt, ...
                                  'Value', default_value(defaults, f), ...
                                  'Description', f.tip, 'ShowTooltip', 'on', ...
                                  'Tunable', 'off');
        end
        if verbose
            fprintf('    %-24s %s = %s\n', name, f.name, ...
                    default_value(defaults, f));
        end
    end

    % ---- codec selector --------------------------------------------------
    % Every block gains one extra dialog field after its cfg fields.  The
    % default is the shipped text codec, so an existing model is unchanged;
    % 'binary' selects the fixed-size snapshot used by the example
    % examples/sad_binary_loop.slx.
    mask.addDialogControl('Type', 'text', 'Name', 'hdrCodec', ...
                          'Prompt', 'STATE CODEC');
    mask.addParameter('Type', 'popup', 'Name', 'codec', ...
                      'Prompt', 'Eval/commit codec', ...
                      'TypeOptions', {'text', 'binary'}, ...
                      'Value', 'text', ...
                      'Description', ['text = shipped codec (self-describing, ' ...
                                      'used by SimState); binary = fixed-size ' ...
                                      'snapshot, same numbers, faster loop'], ...
                      'ShowTooltip', 'on', 'Tunable', 'off');

    % The codec travels inside the cfg struct as one extra field: the S-function
    % reads it by name, so the C struct and the ABI stay untouched.
    % A popup hands the mask workspace the selected *index*, not the string
    % (1 = text, 2 = binary), so the mapping is written out here.
    mask.Initialization = [init_code(fields, kind) newline ...
                           'if codec ~= 1 && codec ~= 2' newline ...
                           '    error(''SAD block: codec must be 1 (text) or 2 (binary), got %g.'', codec);' newline ...
                           'end' newline ...
                           'cfg.codec_mode = double(codec == 2);'];

    % Only now point the S-function at the mask workspace variable.
    set_param(sf, 'Parameters', 'cfg');
end

% ---------------------------------------------------------------------------
function s = default_value(defaults, f)
% The dialog text for this field, taken from the validated preset.
    v = defaults.(f.name);
    switch f.kind
        case {'d', 'i', 'u32'}
            s = mat2str(double(v), 17);
        case 'v'
            s = mat2str(double(v(:).'), 17);
        case 'm3'
            s = mat2str(double(v), 17);
        case 'n3'
            m = double(v);
            m(end + 1:12, :) = 0;           % dialog is always 12 rows
            s = mat2str(m, 17);
        case 'nv'
            a = double(v(:).');
            a(end + 1:12) = 0;              % dialog is always 12 elements
            s = mat2str(a, 17);
        case 'bool'
            if v ~= 0; s = 'on'; else; s = 'off'; end
        otherwise
            error('sad:lib:kind', 'unknown kind ''%s'' for %s', f.kind, f.name);
    end
end

% ---------------------------------------------------------------------------
function code = init_code(fields, kind)
% The mask Initialization: the preset, the block kind, then every dialog field
% this block exposes.  n_thr is assigned before the thruster matrices because
% it sizes them.
    has_nthr = any(strcmp({fields.name}, 'n_thr'));

    lines = { ...
        '% Generated by Matlab/lib/make_library.m -- do not edit by hand.'; ...
        sprintf('%% Block: %s (sad_sl_block_kind = %d).', kind.name, kind.kind); ...
        '% Fields come from lib/sad_mask_spec.m, defaults from sad_config_default().'; ...
        'cfg = sad_config_default();'; ...
        sprintf('cfg.block_kind = %d;', kind.kind); ...
        ''};

    if has_nthr
        lines = [lines; { ...
            'if n_thr ~= round(n_thr) || n_thr < 1 || n_thr > 12'; ...
            '    error(''SAD block: n_thr must be an integer in 1..12, got %g.'', n_thr);'; ...
            'end'; ...
            'cfg.n_thr = n_thr;'; ...
            ''}]; %#ok<AGROW>
    end

    group = '';
    for i = 1:numel(fields)
        f = fields(i);
        if ~strcmp(f.group, group)
            group = f.group;
            lines{end + 1, 1} = sprintf('%% ---- %s', group); %#ok<AGROW>
        end
        if strcmp(f.name, 'n_thr')
            continue;                       % already assigned above
        end
        switch f.kind
            case {'d', 'i', 'u32', 'm3'}
                rhs = f.name;
            case 'v'
                rhs = sprintf('%s(:).''', f.name);
            case 'n3'
                rhs = sprintf('%s(1:n_thr, :)', f.name);
            case 'nv'
                rhs = sprintf('%s(1:n_thr)', f.name);
            case 'bool'
                rhs = sprintf('double(%s ~= 0)', f.name);
        end
        lines{end + 1, 1} = sprintf('cfg.%s = %s;', f.name, rhs); %#ok<AGROW>
    end

    % The QRAUKF block is the estimator with qraukf forced on: the mask
    % exposes qraukf (default 0) but this block must always run QRAUKF.
    if strcmp(kind.key, 'qraukf')
        lines{end + 1, 1} = 'cfg.qraukf = 1;'; %#ok<AGROW>
    end

    code = strjoin(lines', newline);
end

% ---------------------------------------------------------------------------
function abi = abi_version(root)
% The ABI number the library is built against, read from the frozen header so
% the block icon and the help text cannot drift from the C contract.
    hdr  = fileread(fullfile(root, 'Matlab', 'contract', 'sad_simulink_api.h'));
    tok  = regexp(hdr, '#define\s+SAD_SL_ABI_VERSION\s+(\d+)', 'tokens', 'once');
    if isempty(tok)
        error('sad:lib:abi', 'SAD_SL_ABI_VERSION not found in sad_simulink_api.h');
    end
    abi = str2double(tok{1});
end
