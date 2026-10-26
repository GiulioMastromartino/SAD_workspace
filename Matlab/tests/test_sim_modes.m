function test_sim_modes(varargin)
%TEST_SIM_MODES  P4 gate: Accelerator and Fast Restart.
%
%   test_sim_modes
%
% Two modes a user will try, with opposite outcomes:
%
%   Accelerator (and Rapid Accelerator) generate C code for the model.  A
%   non-inlined S-function may take part, but Simulink then requires its block
%   parameters to be one- or two-dimensional numeric or char arrays; the SAD
%   block takes a struct.  So the mode is *refused* -- and the test asserts the
%   refusal is a clear error, never a silently different result.  Speed is not
%   the reason to reach for Accelerator here: the kernel simulates the full
%   two-orbit mission in 0.3 s of solver time.
%
%   Fast Restart compiles once and re-runs, using the same SimState mechanism
%   the round-trip test covers.  It must work, and produce identical numbers.

    root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
    addpath(fullfile(root, 'Matlab', 'bin'));
    addpath(fullfile(root, 'Matlab', 'lib'));
    addpath(fullfile(root, 'Matlab', 'tests'));

    fprintf('\n=== P4: simulation modes ===\n');

    [~, Yn, tn] = sad_run_lib('mode_normal', 'StopTime', 5);

    % ---- Accelerator: documented refusal ---------------------------------
    msg = '';
    try
        sad_run_lib('mode_acc', 'StopTime', 0.5, 'Mode', 'accelerator');
    catch err
        msg = err.message;
    end
    if isempty(msg)
        error('sad:testModes:acc', ...
              ['Accelerator accepted the struct parameter. That is not what ABI 3 ' ...
               'documents: update this test and the documentation if it now works.']);
    end
    if isempty(strfind(msg, 'parameter')) %#ok<STREMP>
        error('sad:testModes:accMessage', ...
              'Accelerator failed with an unhelpful message:\n%s', msg);
    end
    fprintf('[1] Accelerator\n');
    fprintf('    refused   : %s\n', first_line(msg));
    fprintf('    reason    : a struct block parameter cannot be code-generated\n');

    % ---- Fast Restart: two runs, identical to Normal ----------------------
    [out1, Y1, t1, mdl] = sad_run_lib('mode_restart', 'StopTime', 5, ...
                                      'FastRestart', true, 'KeepModel', true);
    out2 = sim(mdl);
    Y2 = unpack(out2);
    set_param(mdl, 'FastRestart', 'off');   % a Fast Restart model cannot be closed
    close_system(mdl, 0);

    if ~isequal(Y1, Yn)
        error('sad:testModes:restart1', 'the first Fast Restart run differs from Normal');
    end
    if ~isequal(Y2, Yn)
        error('sad:testModes:restart2', 'the second Fast Restart run differs from Normal');
    end
    if numel(t1) ~= numel(tn)
        error('sad:testModes:restartSamples', 'Fast Restart changed the sample count');
    end

    fprintf('[2] Fast Restart\n');
    fprintf('    first run : %d samples, bit-identical to Normal\n', numel(t1));
    fprintf('    second run: bit-identical again (state reset by the kernel)\n');

    fprintf('\nPASS: Accelerator refuses loudly; Fast Restart is exact.\n\n');
end

% ---------------------------------------------------------------------------
function Y = unpack(out)
% Outputs of a model built by sad_run_lib, in flat port order.
    root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
    [~, outs] = sad_block_ports(root);
    w = cell2mat(outs(:, 2))';
    Y = zeros(numel(out.yout.time), sum(w));
    off = 0;
    for i = 1:numel(w)
        Y(:, off + (1:w(i))) = out.yout.signals(i).values;
        off = off + w(i);
    end
end

function s = first_line(msg)
    parts = strsplit(strtrim(msg), newline);
    s = strtrim(parts{1});
    if numel(s) > 72; s = [s(1:69) '...']; end
end
