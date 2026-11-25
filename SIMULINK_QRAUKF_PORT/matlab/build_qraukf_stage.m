function build_qraukf_stage(stage, varargin)
%BUILD_QRAUKF_STAGE  Incremental base-block decomposition of qraukf_port.slx.
%
%   build_qraukf_stage(1)   % weights (lambda, c, wM, wC) from base blocks
%
% Each stage adds one externalised group.  The MATLAB Function block keeps the
% core UKF recursion (sigma points, Huber, gates, time update) and receives the
% externalised values through one numeric vector inport, so wiring stays at a
% single line per stage.
%
% Port semantics used throughout (this is the part that was wrong before):
%   for a MATLAB Function block, add_line numbers a SOURCE by its outport and a
%   DESTINATION by its inport.  With 2 outputs there is no /15 or /16.

    p = inputParser;
    p.addRequired('stage', @(x) isscalar(x) && x >= 1);
    p.addParameter('Dt', 0.1, @(x) isscalar(x) && x > 0);
    p.addParameter('Params', [], @(x) isstruct(x) || isempty(x));
    p.addParameter('Name', 'qraukf_port_stage1', @(x) ischar(x) || isstring(x));
    p.parse(stage, varargin{:});
    opt = p.Results;

    here  = fileparts(mfilename('fullpath'));
    port  = fileparts(here);
    parts = fullfile(port, 'parts');
    mdl   = char(opt.Name);

    addpath(parts);
    qraukf_buses();

    if isempty(opt.Params)
        [par, ~, ~, ~] = part0_bus();
    else
        par = opt.Params;
    end
    assignin('base', 'qraukf_par', par);

    s0 = qraukf_initial_state(par, opt.Dt);
    s0p = Simulink.Parameter(s0);
    s0p.DataType = 'Bus: QraUkfState';
    s0p.Description = 'qraukf_init output (part 10)';
    assignin('base', 'qraukf_s0', s0p);

    if bdIsLoaded(mdl)
        close_system(mdl, 0);
    end
    if exist(fullfile(port, [mdl '.slx']), 'file')
        delete(fullfile(port, [mdl '.slx']));
    end
    new_system(mdl);
    load_system(mdl);

    % ---------------- boundary and state loop (all stages) ----------------
    add_block('simulink/Sources/In1', [mdl '/u_raw'], ...
              'OutDataTypeStr', 'double', 'PortDimensions', '22', ...
              'Position', [30 100 60 130]);

    add_block('simulink/User-Defined Functions/MATLAB Function', ...
              [mdl '/U_UNPACK'], 'Position', [100 90 200 140]);
    set_param([mdl '/U_UNPACK'], 'ContentPreviewEnabled', 'off');

    add_block('simulink/User-Defined Functions/MATLAB Function', ...
              [mdl '/QRAUKF_STEP'], 'Position', [560 80 720 160]);
    set_param([mdl '/QRAUKF_STEP'], 'ContentPreviewEnabled', 'off');

    add_block('simulink/Discrete/Unit Delay', [mdl '/s_prev'], ...
              'InitialCondition', 'qraukf_s0', ...
              'SampleTime', num2str(opt.Dt), ...
              'Position', [760 220 840 260]);

    add_block('simulink/Sinks/Out1', [mdl '/y'], 'Position', [900 90 930 110]);
    add_block('simulink/Sinks/Out1', [mdl '/s_next'], 'Position', [900 230 930 250]);

    % ---------------- charts ---------------------------------------------
    % Both charts must be typed explicitly.  The state port feeds a Unit Delay
    % that feeds it back, so inference is circular and silently degrades to
    % "double (assumed)" -- which is exactly what produced
    %   Property 'q' is not recognized as valid ... "s.q"
    % for every bus field.  v gets an explicit width so v(2) is legal for codegen.
    unpack = sfroot().find('-isa', 'Stateflow.EMChart', 'Path', [mdl '/U_UNPACK']);
    unpack.Script = fileread(fullfile(here, 'qraukf_unpack.m'));
    type_ports(unpack, struct('u', 'QraUkfInput'));

    chart = sfroot().find('-isa', 'Stateflow.EMChart', 'Path', [mdl '/QRAUKF_STEP']);
    chart.Script = stage_script(port, stage);
    type_ports(chart, ...
        struct('u', 'QraUkfInput', 's_in', 'QraUkfState', ...
               'y', 'QraUkfOutput', 's', 'QraUkfState'), ...
        struct('v', '[28 1]'));

    % ---------------- stage blocks ---------------------------------------
    nExt = 0;
    if stage >= 1
        add_weights_blocks(mdl);
        nExt = 1;
    end

    % ---------------- wiring ---------------------------------------------
    add_line(mdl, 'u_raw/1',    'U_UNPACK/1',    'autorouting', 'on');
    add_line(mdl, 'U_UNPACK/1', 'QRAUKF_STEP/1', 'autorouting', 'on');
    add_line(mdl, 's_prev/1',   'QRAUKF_STEP/2', 'autorouting', 'on');

    if nExt > 0
        add_line(mdl, 'UkfWeights/1', 'QRAUKF_STEP/3', 'autorouting', 'on');
    end

    add_line(mdl, 'QRAUKF_STEP/1', 'y/1',      'autorouting', 'on');
    add_line(mdl, 'QRAUKF_STEP/2', 's_prev/1', 'autorouting', 'on');
    add_line(mdl, 'QRAUKF_STEP/2', 's_next/1', 'autorouting', 'on');

    % ---------------- config ---------------------------------------------
    set_param(mdl, ...
        'SolverType', 'Fixed-step', ...
        'Solver', 'FixedStepDiscrete', ...
        'FixedStep', num2str(opt.Dt), ...
        'StartTime', '0', ...
        'StopTime', '0', ...
        'SaveTime', 'on', 'TimeSaveName', 'tout', ...
        'SaveOutput', 'on', 'OutputSaveName', 'yout', ...
        'SaveFormat', 'Dataset', ...
        'SaveState', 'off', ...
        'ReturnWorkspaceOutputs', 'on');

    % Compile here: a chart that is not codegen-clean must fail at build time.
    try
        set_param(mdl, 'SimulationCommand', 'update');
    catch e
        fprintf(2, 'stage %d compile error:\n%s\n', stage, e.message);
        for k = 1:numel(e.cause)
            fprintf(2, '  cause: %s\n', e.cause{k}.message);
        end
        error('qraukf:build:failed', 'stage %d does not compile', stage);
    end

    file = fullfile(port, [mdl '.slx']);
    save_system(mdl, file);
    fprintf('built %s (stage %d, dt = %g s)\n', file, stage, opt.Dt);
end

% ---------------------------------------------------------------------------
function type_ports(chart, types, sizes)
% Give each MATLAB Function port its bus type, and optionally an explicit size.
% An empty type string leaves the port to inherit (the numeric trace row).
    if nargin < 3
        sizes = struct();
    end
    d = chart.find('-isa', 'Stateflow.Data');
    for k = 1:numel(d)
        nm = d(k).Name;
        if isfield(types, nm) && ~isempty(types.(nm))
            d(k).DataType = ['Bus: ' types.(nm)];
        end
        if isfield(sizes, nm) && ~isempty(sizes.(nm))
            % R2026b: Stateflow.Data has no Size property; the dimension lives
            % on the Props.Array sub-object (verified by introspection).
            d(k).Props.Array.Size = sizes.(nm);
        end
    end
end

% ---------------------------------------------------------------------------
function src = stage_script(port, stage)
% The orchestrator verbatim, with two edits:
%   1. the entry signature takes the externalised vector v
%   2. the scaled-UKF weight block (cpp:196-206) is replaced by an unpack
    src = fileread(fullfile(port, 'parts', 'part9_orch.m'));

    src = strrep(src, 'function [y, s] = part9_orch(u, s)', ...
        ['function [y, s] = qraukf_step(u, s_in, v)', newline, ...
         's = s_in;', newline, ...
         'lambda = v(1);', newline, ...
         'c = v(2);', newline, ...
         'wM = v(3:15);', newline, ...
         'wC = v(16:28);']);

    old = [ ...
        '% ---- scaled-UKF weights (cpp:196-206) -----------------------------------', newline, ...
        'lambda = s.params.alpha * s.params.alpha * (kN + s.params.kappa) - kN;', newline, ...
        'c = kN + lambda;', newline, ...
        'if ~(c > 1e-12)', newline, ...
        '    return;', newline, ...
        'end', newline, ...
        'wM = zeros(kSP, 1);', newline, ...
        'wC = zeros(kSP, 1);', newline, ...
        'wM(1) = lambda / c;', newline, ...
        'wC(1) = wM(1) + (1.0 - s.params.alpha * s.params.alpha + s.params.beta);', newline, ...
        'for i = 2:kSP', newline, ...
        '    wM(i) = 1.0 / (2.0 * c);', newline, ...
        '    wC(i) = wM(i);', newline, ...
        'end'];

    new = [ ...
        '% ---- scaled-UKF weights: externalised (stage 1) -------------------------', newline, ...
        '% lambda, c, wM, wC arrive on v from the UkfWeights base-block subsystem.', newline, ...
        'if ~(c > 1e-12)', newline, ...
        '    return;', newline, ...
        'end'];

    if isempty(strfind(src, old)) %#ok<STREMP>
        error('qraukf:stage1:pattern', ...
              'weights block not found verbatim; part9_orch.m changed shape');
    end
    src = strrep(src, old, new);
end

% ---------------------------------------------------------------------------
function add_weights_blocks(mdl)
% UkfWeights: scaled-UKF weights (cpp:196-206) as base blocks only.
%
%   lambda = alpha^2 * (kN + kappa) - kN
%   c      = kN + lambda
%   wM(1)  = lambda / c
%   wC(1)  = wM(1) + (1 - alpha^2 + beta)
%   wM(2:) = wC(2:) = 1 / (2c)
%
% Output is one 28x1 vector [lambda, c, wM(13), wC(13)] so the top level needs
% a single wire into the chart.

    b = [mdl '/UkfWeights'];
    add_block('simulink/Ports & Subsystems/Subsystem', b, 'Position', [140 400 520 700]);

    cst = @(n, v, pos) add_block('simulink/Sources/Constant', [b '/' n], ...
                                 'Value', v, 'Position', pos);
    op  = @(lib, n, pos, varargin) add_block(lib, [b '/' n], 'Position', pos, varargin{:});

    cst('alpha', 'qraukf_par.alpha', [30 30 60 60]);
    cst('beta',  'qraukf_par.beta',  [30 80 60 110]);
    cst('kappa', 'qraukf_par.kappa', [30 130 60 160]);
    cst('kN',    '6',                [30 180 60 210]);
    cst('one',   '1',                [30 230 60 260]);
    cst('two',   '2',                [30 280 60 310]);

    op('simulink/Math Operations/Product', 'alpha2', [110 30 140 60], 'Inputs', '**');
    op('simulink/Math Operations/Sum',     'kN_kappa', [110 130 140 160], 'Inputs', '++');
    op('simulink/Math Operations/Product', 'lam_mul', [180 30 210 60]);
    op('simulink/Math Operations/Sum',     'lambda', [250 30 280 60], 'Inputs', '+-');
    op('simulink/Math Operations/Sum',     'c', [320 30 350 60], 'Inputs', '++');
    op('simulink/Math Operations/Product', 'wM1', [390 30 420 60], 'Inputs', '*/');

    % wC(1) = wM(1) + (1 - alpha^2 + beta)
    op('simulink/Math Operations/Sum', 'one_m_alpha2', [320 110 350 140], 'Inputs', '+-');
    op('simulink/Math Operations/Sum', 'base_beta',    [390 110 420 140], 'Inputs', '++');
    op('simulink/Math Operations/Sum', 'wC1',          [460 30 490 60],  'Inputs', '++');

    % tail = 1 / (2c), replicated 12x
    op('simulink/Math Operations/Product', 'two_c', [320 220 350 250], 'Inputs', '**');
    op('simulink/Math Operations/Product', 'inv_2c', [390 220 420 250], 'Inputs', '*/');
    add_block('simulink/Math Operations/Gain', [b '/rep12'], ...
              'Gain', 'ones(12,1)', 'Position', [460 220 490 250]);

    % [lambda, c, wM(1), wM(2:13), wC(1), wC(2:13)] -> 28x1
    add_block('simulink/Signal Routing/Vector Concatenate', [b '/pack'], ...
              'NumInputs', '6', 'Position', [540 30 580 250]);

    add_block('simulink/Sinks/Out1', [b '/v'], 'Position', [620 130 650 150]);

    w = @(s, d) add_line(b, s, d, 'autorouting', 'on');
    w('alpha/1', 'alpha2/1');  w('alpha/1', 'alpha2/2');
    w('kN/1', 'kN_kappa/1');   w('kappa/1', 'kN_kappa/2');
    w('alpha2/1', 'lam_mul/1'); w('kN_kappa/1', 'lam_mul/2');
    w('lam_mul/1', 'lambda/1'); w('kN/1', 'lambda/2');
    w('kN/1', 'c/1');           w('lambda/1', 'c/2');
    w('lambda/1', 'wM1/1');     w('c/1', 'wM1/2');
    w('one/1', 'one_m_alpha2/1'); w('alpha2/1', 'one_m_alpha2/2');
    w('one_m_alpha2/1', 'base_beta/1'); w('beta/1', 'base_beta/2');
    w('wM1/1', 'wC1/1');        w('base_beta/1', 'wC1/2');
    w('c/1', 'two_c/1');        w('two/1', 'two_c/2');
    w('one/1', 'inv_2c/1');     w('two_c/1', 'inv_2c/2');
    w('inv_2c/1', 'rep12/1');
    w('lambda/1', 'pack/1');    w('c/1', 'pack/2');
    w('wM1/1', 'pack/3');       w('rep12/1', 'pack/4');
    w('wC1/1', 'pack/5');       w('rep12/1', 'pack/6');
    w('pack/1', 'v/1');
end