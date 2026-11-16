function build_qraukf_model(varargin)
%BUILD_QRAUKF_MODEL  Build qraukf_port.slx from the part files (base blocks only).
%
%   build_qraukf_model                % dt = 0.1
%   build_qraukf_model('Dt', 0.1)
%   build_qraukf_model('Save', false) % leave the model open, do not write .slx
%
% The model is a block-diagram trace of the C++ kernel, not a rewrite:
%
%   u_raw --> [U_UNPACK] --> u --+
%                                |
%                                v
%   y <--y-- [QRAUKF_STEP] --s--> [Unit Delay] --s_prev--+
%                    ^                                   |
%                    +-----------------------------------+
%
%   u_raw : one recorded trace row, plain double [1 22] (golden CSV minus the
%           step index).  The input bus has to be assembled in the diagram: a
%           root Inport typed with a Simulink.Bus object cannot be fed from the
%           workspace (see matlab/qraukf_unpack.m for the loader restriction).
%   U_UNPACK : qraukf_unpack.m -- the 22 numbers to the QraUkfInput bus.
%   QRAUKF_STEP : a single MATLAB Function block whose script is
%           parts/part9_orch.m verbatim (function renamed to qraukf_step): the
%           orchestrator, with the quaternion primitives, the sigma builder, the
%           PSD clamp and the disturbance feedforward inlined as local functions.
%           That is the same code qraukf_parity.m proves equivalent to the
%           kernel, so the .slx adds wiring, not behaviour.
%
% The state cannot live inside the chart because a MATLAB Function block has no
% persistent state in a base-block model; the Unit Delay carries it, initialised
% from qraukf_s0 (a Simulink.Parameter of type Bus: QraUkfState built by
% part10_init).
%
% Requires the bus objects: qraukf_buses() is called here and assigns them to
% the base workspace, where Simulink resolves them.

    p = inputParser;
    p.addParameter('Dt', 0.1, @(x) isscalar(x) && x > 0);
    p.addParameter('Name', 'qraukf_port', @(x) ischar(x) || isstring(x));
    p.addParameter('Save', true, @(x) islogical(x) || isnumeric(x));
    p.addParameter('Update', true, @(x) islogical(x) || isnumeric(x));
    p.addParameter('Params', [], @(x) isstruct(x) || isempty(x));
    p.parse(varargin{:});
    opt = p.Results;

    here = fileparts(mfilename('fullpath'));
    port = fileparts(here);
    mdl  = char(opt.Name);
    addpath(fullfile(port, 'parts'));

    % ---- bus objects in the base workspace --------------------------------
    qraukf_buses();

    % ---- parameters and the initial state ---------------------------------
    if isempty(opt.Params)
        [par, ~, ~, ~] = part0_bus();
    else
        par = opt.Params;
    end
    % enabled travels with the state (it is part of QraUkfParams inside the state
    % bus), so it is NOT forced here: the "disabled" golden scenario is a real
    % branch of the kernel and the model has to reproduce it like any other.
    assignin('base', 'qraukf_par', par);

    s0 = qraukf_initial_state(par, opt.Dt);
    s0p = Simulink.Parameter(s0);
    s0p.DataType = 'Bus: QraUkfState';
    s0p.Description = 'qraukf_init output (part 10)';
    assignin('base', 'qraukf_s0', s0p);

    % ---- fresh model -------------------------------------------------------
    if bdIsLoaded(mdl)
        close_system(mdl, 0);
    end
    if exist(fullfile(pwd, [mdl '.slx']), 'file')
        delete(fullfile(pwd, [mdl '.slx']));
    end
    new_system(mdl);
    load_system(mdl);

    add_block('simulink/Sources/In1', [mdl '/u_raw'], ...
              'OutDataTypeStr', 'double', 'PortDimensions', '22', ...
              'Position', [30 100 60 130]);

    add_block('simulink/User-Defined Functions/MATLAB Function', ...
              [mdl '/U_UNPACK'], 'Position', [100 90 200 140]);
    set_param([mdl '/U_UNPACK'], 'ContentPreviewEnabled', 'off');

    add_block('simulink/User-Defined Functions/MATLAB Function', ...
              [mdl '/QRAUKF_STEP'], 'Position', [240 80 400 160]);
    set_param([mdl '/QRAUKF_STEP'], 'ContentPreviewEnabled', 'off');

    add_block('simulink/Discrete/Unit Delay', [mdl '/s_prev'], ...
              'InitialCondition', 'qraukf_s0', ...
              'SampleTime', num2str(opt.Dt), ...
              'Position', [140 220 220 260]);

    add_block('simulink/Sinks/Out1', [mdl '/y'], 'Position', [380 90 410 110]);
    add_block('simulink/Sinks/Out1', [mdl '/s_next'], ...
              'Position', [380 230 410 250]);

    % ---- the chart body: part9_orch verbatim -------------------------------
    % Set before wiring: the script's signature is what defines the ports.
    src = fileread(fullfile(port, 'parts', 'part9_orch.m'));
    src = strrep(src, 'part9_orch', 'qraukf_step');
    src = strrep(src, '% Part 9 — qraukf_step orchestrator', ...
                      '% Part 9 — qraukf_step orchestrator (model entry)');
    % The chart reads its incoming state and writes the next one; give the two
    % different names in the generated copy so the block never has to alias an
    % input port with an output port.  The body is unchanged.
    src = strrep(src, 'function [y, s] = qraukf_step(u, s)', ...
                      sprintf('function [y, s] = qraukf_step(u, s_in)\ns = s_in;'));
    chart = sfroot().find('-isa', 'Stateflow.EMChart', 'Path', [mdl '/QRAUKF_STEP']);
    if isempty(chart)
        error('qraukf:build:noChart', 'MATLAB Function block chart not found');
    end
    chart.Script = src;
    % Declare every port's bus type on the chart itself.  Letting Simulink infer
    % them is not possible here: the state output feeds the Unit Delay that feeds
    % the state input, so inference is circular and the chart falls back to
    % "double (assumed)" for the state port.  Typing the chart data breaks the
    % cycle at the source, and the Unit Delay then simply inherits it.
    type_chart_ports(chart, struct('u', 'QraUkfInput', 'y', 'QraUkfOutput', ...
                                   's_in', 'QraUkfState', 's', 'QraUkfState'));

    % ---- the input bus: trace row -> QraUkfInput ---------------------------
    unpack = sfroot().find('-isa', 'Stateflow.EMChart', 'Path', [mdl '/U_UNPACK']);
    if isempty(unpack)
        error('qraukf:build:noChart', 'U_UNPACK chart not found');
    end
    unpack.Script = fileread(fullfile(here, 'qraukf_unpack.m'));
    type_chart_ports(unpack, struct('r', '', 'u', 'QraUkfInput'));

    % ---- wiring ------------------------------------------------------------
    add_line(mdl, 'u_raw/1',        'U_UNPACK/1',    'autorouting', 'on');
    add_line(mdl, 'U_UNPACK/1',     'QRAUKF_STEP/1', 'autorouting', 'on');
    add_line(mdl, 'QRAUKF_STEP/2',  's_prev/1',      'autorouting', 'on');
    add_line(mdl, 's_prev/1',       'QRAUKF_STEP/2', 'autorouting', 'on');
    add_line(mdl, 'QRAUKF_STEP/1',  'y/1',           'autorouting', 'on');
    add_line(mdl, 'QRAUKF_STEP/2',  's_next/1',      'autorouting', 'on');

    % ---- model configuration ----------------------------------------------
    set_param(mdl, ...
        'SolverType', 'Fixed-step', ...
        'Solver', 'FixedStepDiscrete', ...
        'FixedStep', num2str(opt.Dt), ...
        'StartTime', '0', ...
        'StopTime', '0', ...
        'SaveTime', 'on', ...
        'TimeSaveName', 'tout', ...
        'SaveOutput', 'on', ...
        'OutputSaveName', 'yout', ...
        'SaveFormat', 'Dataset', ...
        'SaveState', 'off', ...
        'ReturnWorkspaceOutputs', 'on');

    % ---- compile once so a broken chart fails here, not in the harness -----
    if opt.Update
        set_param(mdl, 'SimulationCommand', 'update');
    end

    if opt.Save
        file = fullfile(port, [mdl '.slx']);
        save_system(mdl, file);
        fprintf('built %s (dt = %g s, %d bus objects)\n', file, opt.Dt, 4);
    end
end

% ---------------------------------------------------------------------------
function type_chart_ports(chart, types)
% Give each MATLAB Function block port its Simulink.Bus type.  The chart is the
% only place the type can be declared without a circular dependency.  An empty
% type string leaves the port to inherit (e.g. the numeric trace row).
    d = chart.find('-isa', 'Stateflow.Data');
    for k = 1:numel(d)
        nm = d(k).Name;
        if isfield(types, nm) && ~isempty(types.(nm))
            d(k).DataType = ['Bus: ' types.(nm)];
        end
    end
end
