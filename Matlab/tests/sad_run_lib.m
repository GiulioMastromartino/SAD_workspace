function [out, Y, t, mdl] = sad_run_lib(name, varargin)
%SAD_RUN_LIB  Put a masked library block in a model and simulate it.
%
%   [out, Y, t, mdl] = sad_run_lib('m', 'StopTime', 20)
%   [out, Y, t, mdl] = sad_run_lib('m', 'Block', 'sun', ...
%                                  'InputSeries', {t, {u1}}, 'StopTime', 2)
%
% The model is built from scratch: one library block, one source per input
% port, one Outport per output port, the dt the block itself asks for,
% fixed-step discrete.  Tests use this instead of hand-wiring so that they
% exercise the block a user actually drags in, including its mask.
%
% Options:
%   Block           'acs'        key from lib/sad_block_kinds.m
%   StopTime        20
%   StartTime       0            (for operating-point restarts)
%   Params          struct()     mask parameter overrides, e.g. struct('w0','[0 0 0]')
%   Inputs          []           one constant vector held on all inputs; [] = zeros
%   InputSeries     {}           {t, {u1, u2, ...}}: time vector plus one Nxw
%                                matrix per input port, fed by From Workspace.
%   KeepModel       false
%   Mode            'normal'     or 'accelerator' / 'rapid-accelerator'
%   FastRestart     false
%   SaveFinalState  false        -> out.xFinal (operating point)
%   LoadState       ''           name of a base-workspace operating point
%
% Returned: the SimulationOutput, the outputs as one matrix in port order,
% the sample times, and the model name.

    p = inputParser;
    p.addParameter('Block', 'acs', @(x) ischar(x) || isstring(x));
    p.addParameter('StopTime', 20, @(x) isnumeric(x) && isscalar(x));
    p.addParameter('StartTime', 0, @(x) isnumeric(x) && isscalar(x));
    p.addParameter('Params', struct(), @isstruct);
    p.addParameter('Inputs', [], @isnumeric);
    p.addParameter('InputSeries', {}, @iscell);
    p.addParameter('KeepModel', false, @(x) islogical(x) || isnumeric(x));
    p.addParameter('Mode', 'normal', @(x) ischar(x) || isstring(x));
    p.addParameter('FastRestart', false, @(x) islogical(x) || isnumeric(x));
    p.addParameter('SaveFinalState', false, @(x) islogical(x) || isnumeric(x));
    p.addParameter('LoadState', '', @(x) ischar(x) || isstring(x));
    p.parse(varargin{:});
    o = p.Results;

    root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
    addpath(fullfile(root, 'Matlab', 'bin'));
    addpath(fullfile(root, 'Matlab', 'lib'));

    K = sad_block_kinds();
    i = find(strcmp({K.key}, o.Block), 1);
    if isempty(i)
        error('sad:runLib:block', 'unknown block key ''%s''', o.Block);
    end
    blockName = K(i).name;

    [ins, outs] = sad_block_ports(root, o.Block);
    inW  = cell2mat(ins(:, 2))';
    outW = cell2mat(outs(:, 2))';

    series = {};
    if ~isempty(o.InputSeries)
        if numel(o.InputSeries) ~= 2 || ~iscell(o.InputSeries{2})
            error('sad:runLib:series', ...
                  'InputSeries must be {t, {u1, u2, ...}}');
        end
        series = o.InputSeries{2};
        if numel(series) ~= numel(inW)
            error('sad:runLib:series', ...
                  'InputSeries has %d ports, the block has %d', ...
                  numel(series), numel(inW));
        end
    end

    if isempty(o.Inputs)
        o.Inputs = zeros(1, sum(inW));
    end
    if isempty(series) && numel(o.Inputs) ~= sum(inW)
        error('sad:runLib:inputs', 'Inputs has %d elements, the ports need %d', ...
              numel(o.Inputs), sum(inW));
    end

    if bdIsLoaded(name); close_system(name, 0); end
    new_system(name);
    load_system(name);
    if ~o.KeepModel
        cleanup = onCleanup(@() close_system(name, 0)); %#ok<NASGU>
    end

    blk = [name '/' blockName];
    add_block(['sad_lib/' blockName], blk, 'Position', [300 100 400 500]);

    f = fieldnames(o.Params);
    for i = 1:numel(f)
        set_param(blk, f{i}, o.Params.(f{i}));
    end

    dt = str2double(get_param(blk, 'dt'));

    off = 0;
    for i = 1:numel(inW)
        w = inW(i);
        if isempty(series)
            v = o.Inputs(off + (1:w));
            off = off + w;
            add_block('simulink/Sources/Constant', sprintf('%s/u%d', name, i), ...
                      'Value', mat2str(v(:), 17), ...
                      'Position', [60 100 + 80 * i 140 130 + 80 * i]);
        else
            mat = series{i};
            if size(mat, 2) ~= w
                error('sad:runLib:series', ...
                      'InputSeries{%d} is %dx%d, port %d needs width %d', ...
                      i, size(mat, 1), size(mat, 2), i, w);
            end
            var = sprintf('sadU%d', i);
            assignin('base', var, ...
                     struct('time', o.InputSeries{1}(:), ...
                            'signals', struct('values', mat)));
            add_block('simulink/Sources/From Workspace', ...
                      sprintf('%s/u%d', name, i), ...
                      'VariableName', var, ...
                      'SampleTime', sprintf('%.17g', dt), ...
                      'Interpolate', 'off', ...
                      'OutputAfterFinalValue', 'Setting to zero', ...
                      'Position', [60 100 + 80 * i 140 130 + 80 * i]);
        end
        add_line(name, sprintf('u%d/1', i), sprintf('%s/%d', blockName, i), ...
                 'autorouting', 'on');
    end

    for i = 1:numel(outW)
        add_block('simulink/Sinks/Out1', sprintf('%s/y%d', name, i), ...
                  'Port', num2str(i), ...
                  'Position', [500 40 + 35 * i 530 55 + 35 * i]);
        add_line(name, sprintf('%s/%d', blockName, i), sprintf('y%d/1', i), ...
                 'autorouting', 'on');
    end

    if ~(dt > 0)
        % Leave the solver at the nominal step so that the *block* reports the
        % bad sample time (its own message, from sad_sl_config_validate),
        % instead of Simulink rejecting a zero FixedStep first.
        dt = 0.1;
    end

    set_param(name, 'SolverType', 'Fixed-step', ...
                    'Solver', 'FixedStepDiscrete', ...
                    'FixedStep', sprintf('%.17g', dt), ...
                    'StartTime', sprintf('%.17g', o.StartTime), ...
                    'StopTime', sprintf('%.17g', o.StopTime), ...
                    'SaveOutput', 'on', ...
                    'SaveFormat', 'StructureWithTime', ...
                    'ReturnWorkspaceOutputs', 'on');

    if o.SaveFinalState
        set_param(name, 'SaveFinalState', 'on', ...
                        'FinalStateName', 'xFinal', ...
                        'SaveCompleteFinalSimState', 'on');
    end
    if ~isempty(o.LoadState)
        set_param(name, 'LoadInitialState', 'on', 'InitialState', o.LoadState);
    end
    if ~strcmpi(o.Mode, 'normal')
        set_param(name, 'SimulationMode', o.Mode);
    end
    if o.FastRestart
        set_param(name, 'FastRestart', 'on');
    end

    tic;
    out = sim(name);
    dtWall = toc; %#ok<NASGU>

    t = out.yout.time;
    Y = zeros(numel(t), sum(outW));
    off = 0;
    for i = 1:numel(outW)
        w = outW(i);
        Y(:, off + (1:w)) = out.yout.signals(i).values;
        off = off + w;
    end

    mdl = name;
end
