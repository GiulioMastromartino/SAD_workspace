function [Y, t, elapsed] = sad_run_block(mdl, paramExpr, inWidths, outWidths, ...
                                         stopTime, dt, keepModel, inputValue)
%SAD_RUN_BLOCK  Build a throwaway model around the SAD block and simulate it.
%
%   [Y, t, elapsed] = sad_run_block(mdl, paramExpr, inWidths, outWidths, ...
%                                   stopTime, dt, keepModel, inputValue)
%
% The model is rebuilt from scratch on every call: one S-Function block, one
% Constant per input port, one Outport per output port, fixed-step discrete.
% That keeps the tests independent of any .slx checked into the repository.
%
%   mdl         model name (replaced if loaded)
%   paramExpr   S-function parameter expression, e.g. '' or 'my_cfg'
%   inWidths    row vector of input port widths
%   outWidths   row vector of output port widths
%   stopTime    seconds
%   dt          fixed step
%   keepModel   leave the model open (for inspection after a failure)
%   inputValue  optional flat vector split across the input ports
%
% Returns the concatenated outputs in port order, the sample times, and the
% wall-clock time of sim().

    if nargin < 8 || isempty(inputValue)
        inputValue = zeros(1, sum(inWidths));
    end
    if numel(inputValue) ~= sum(inWidths)
        error('sad:runBlock:input', ...
              'inputValue has %d elements, the ports need %d', ...
              numel(inputValue), sum(inWidths));
    end

    if bdIsLoaded(mdl); close_system(mdl, 0); end
    new_system(mdl);
    load_system(mdl);
    if keepModel
        cleanup = onCleanup(@() fprintf('  model kept open: %s\n', mdl)); %#ok<NASGU>
    else
        cleanup = onCleanup(@() close_system(mdl, 0)); %#ok<NASGU>
    end

    blk = [mdl '/SAD'];
    add_block('simulink/User-Defined Functions/S-Function', blk, ...
              'FunctionName', 'sfun_sad_block', ...
              'Parameters', paramExpr, ...
              'Position', [200 100 300 400]);

    off = 0;
    for i = 1:numel(inWidths)
        w = inWidths(i);
        v = inputValue(off + (1:w));
        off = off + w;
        add_block('simulink/Sources/Constant', sprintf('%s/u%d', mdl, i), ...
                  'Value', mat2str(v(:), 17), ...
                  'Position', [40 100 + 60*i 100 130 + 60*i]);
        add_line(mdl, sprintf('u%d/1', i), sprintf('SAD/%d', i), 'autorouting', 'on');
    end

    for i = 1:numel(outWidths)
        add_block('simulink/Sinks/Out1', sprintf('%s/y%d', mdl, i), ...
                  'Port', num2str(i), ...
                  'Position', [420 100 + 25*i 450 115 + 25*i]);
        add_line(mdl, sprintf('SAD/%d', i), sprintf('y%d/1', i), 'autorouting', 'on');
    end

    set_param(mdl, 'SolverType', 'Fixed-step', ...
                   'Solver', 'FixedStepDiscrete', ...
                   'FixedStep', sprintf('%.17g', dt), ...
                   'StopTime', sprintf('%.17g', stopTime), ...
                   'SaveOutput', 'on', ...
                   'SaveFormat', 'StructureWithTime', ...
                   'ReturnWorkspaceOutputs', 'on');

    tic;
    out = sim(mdl);
    elapsed = toc;

    t = out.yout.time;
    Y = zeros(numel(t), sum(outWidths));
    off = 0;
    for i = 1:numel(outWidths)
        w = outWidths(i);
        Y(:, off + (1:w)) = out.yout.signals(i).values;
        off = off + w;
    end
end
