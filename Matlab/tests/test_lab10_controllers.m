function results = test_lab10_controllers(referenceDir)
%TEST_LAB10_CONTROLLERS Compare the C++ blocks to the original Lab 10 models.
% Run sad_build and make_library first. referenceDir contains task_1 and task_2.
% Compare controller outputs at the controller sample hits in the same model.

    if nargin < 1
        referenceDir = fullfile(getenv('HOME'), 'Downloads', 'SAD-2', 'codes', ...
                               'Lab_10_Spacecraft_Attitude_Dyn');
    end
    matlabDir = fileparts(fileparts(mfilename('fullpath')));
    addpath(matlabDir);
    sad_setup('Quiet', true);
    load_system('sad_lib');

    cases = {
        'task_1', 'detumbling', 'gain_id', 1, 'Detumbling, uniform gain';
        'task_1', 'detumbling', 'gain_id', 2, 'Detumbling, inertia-scaled gain';
        'task_2', 'pointing',   'ref_id',  1, 'Pointing, nadir';
        'task_2', 'pointing',   'ref_id',  2, 'Pointing, OCTL tracking';
    };
    runs = cell(1, size(cases, 1));
    for k = 1:size(cases, 1)
        ref = fullfile(referenceDir, cases{k, 1});
        model = cases{k, 2};
        script = fullfile(ref, sprintf('caller_task%d_%s.m', 1 + strcmp(model, 'pointing'), model));
        assert(~bdIsLoaded(model), 'Close the open %s model before running the test.', model);
        vars = caller_parameters(script, cases{k, 3}, cases{k, 4});
        load_system(fullfile(ref, [model '.slx']));
        closeModel = onCleanup(@() close_system(model, 0));
        runs{k} = compare_controllers(model, vars, cases{k, 5});
        clear closeModel
    end
    results = [runs{:}];
end

function vars = caller_parameters(script, selector, value)
    % Keep the original initialization and local functions. Omit plotting,
    % simulation and workspace clearing from the caller.
    source = fileread(script);
    simStart = regexp(source, '(?m)^%% 2\. Esecuzione del modello Simulink', 'once');
    funcs = regexp(source, '(?m)^%% Funzioni locali', 'once');
    assert(~isempty(simStart) && ~isempty(funcs), 'Unexpected Lab 10 caller layout.');
    init = regexprep(source(1:simStart-1), '(?m)^clear; clc; close all;\s*', '');
    init = regexprep(init, ['(?m)^' selector '\s*=\s*\d+;'], ...
                     sprintf('%s = %d;', selector, value), 'once');

    folder = tempname;
    mkdir(folder);
    cleanup = onCleanup(@() rmdir(folder, 's')); %#ok<NASGU>
    file = fullfile(folder, 'lab10_init.m');
    fid = fopen(file, 'w');
    assert(fid >= 0, 'Unable to write the temporary Lab 10 initialization script.');
    fprintf(fid, '%s\n%s', init, source(funcs:end));
    fclose(fid);
    vars = run_init(file);
end

function labVars = run_init(labInitFile)
    run(labInitFile);
    labNames = who;
    labNames(strcmp(labNames, 'labInitFile')) = [];
    labVars = struct();
    for labIdx = 1:numel(labNames)
        labVars.(labNames{labIdx}) = eval(labNames{labIdx});
    end
end

function result = compare_controllers(model, vars, label)
    system = [model '/Control_System'];
    control = [system '/Control'];
    cpp = [system '/SAD parity controller'];
    isPointing = strcmp(model, 'pointing');
    if isPointing
        dt = vars.ctrl.Ts;
        add_block('sad_lib/SAD Lab 10 Pointing', cpp, ...
            'dt', num2str(dt, 17), ...
            'lab_point_k1', num2str(vars.ctrl.k1, 17), ...
            'lab_point_k2', num2str(vars.ctrl.k2, 17), ...
            'lab_point_inertia', mat2str(vars.Iv, 17));
        err = [system '/Attitude_error'];
        att = get_param(err, 'PortHandles');
        law = get_param(control, 'PortHandles');
        mode = get_param([system '/mode'], 'PortHandles');
        sources = [input_source(att.Inport(1)), input_source(law.Inport(1)), ...
                   input_source(att.Inport(3)), input_source(law.Inport(5)), ...
                   input_source(law.Inport(6)), input_source(mode.Inport(2))];
        expected = [mode.Outport(1), att.Outport([1 3])];
        names = {'torque', 'quaternion', 'rate'};
    else
        dt = vars.act.Ts;
        % Expose the original Sum output without changing the control loop.
        sumPort = get_param([control '/Sum'], 'PortHandles');
        add_block('simulink/Sinks/Out1', [control '/rate error'], 'Port', '2');
        rate = get_param([control '/rate error'], 'PortHandles');
        add_line(control, sumPort.Outport(1), rate.Inport(1), 'autorouting', 'on');
        original = get_param(control, 'PortHandles');
        add_block('simulink/Sources/Constant', [system '/SAD reference rate'], ...
                  'Value', 'omega_d');
        ref = get_param([system '/SAD reference rate'], 'PortHandles');
        sources = [input_source(original.Inport(1)), ref.Outport(1)];
        expected = original.Outport;
        names = {'torque', 'rate'};
        if vars.gain_id == 2
            vars.use_gyro = 0;
            vars.use_act = 0;
        end
        add_block('sad_lib/SAD Lab 10 Detumbling', cpp, ...
            'dt', num2str(dt, 17), 'lab_detumble_K', mat2str(diag(vars.K).', 17));
    end

    if (isPointing && vars.ref_id == 2) || (~isPointing && vars.gain_id == 2)
        set_param(cpp, 'codec', 'binary');
    end

    ports = get_param(cpp, 'PortHandles');
    for j = 1:numel(sources)
        add_line(system, sources(j), ports.Inport(j), 'autorouting', 'on');
    end
    for j = 1:numel(names)
        log_sample(system, expected(j), ['lab_ref_' names{j}], dt);
        log_sample(system, ports.Outport(j), ['lab_cpp_' names{j}], dt);
    end
    if isPointing
        log_sample(system, sources(6), 'lab_mode', dt);
    end

    simIn = Simulink.SimulationInput(model);
    fields = fieldnames(vars);
    for j = 1:numel(fields)
        simIn = simIn.setVariable(fields{j}, vars.(fields{j}));
    end
    simIn = simIn.setModelParameter(vars.sim_opts{:}, ...
        'StartTime', '0', 'StopTime', num2str(vars.tf, 17), 'ReturnWorkspaceOutputs', 'on');
    fprintf('\nRunning %s for %.3f s\n', label, vars.tf);
    out = sim(simIn);

    result = struct('caseName', label, 'samples', 0, 'torque', NaN, ...
                    'quaternion', NaN, 'rate', NaN);
    for j = 1:numel(names)
        name = names{j};
        ref = out.get(['lab_ref_' name]);
        actual = out.get(['lab_cpp_' name]);
        assert(isequal(ref.Time, actual.Time) && ...
               numel(ref.Time) == floor(vars.tf/dt + 1e-8) + 1, ...
               '%s %s did not cover the expected sample times.', label, name);
        r = sample_rows(ref);
        a = sample_rows(actual);
        assert(isequal(size(r), size(a)), '%s %s dimension mismatch.', label, name);
        delta = abs(a - r);
        result.samples = numel(ref.Time);
        result.(name) = max(delta, [], 'all');
        fprintf('  %s max absolute error %.17g (%d samples)\n', ...
                name, result.(name), result.samples);
        assert(all(isfinite(delta), 'all') && result.(name) <= 1e-7, ...
               '%s %s exceeds absolute tolerance 1e-7.', label, name);
    end
    if isPointing
        modeLog = out.get('lab_mode');
        fprintf('  mode samples: %d damping, %d pointing\n', ...
                nnz(modeLog.Data <= 0.5), nnz(modeLog.Data > 0.5));
    end
end

function rows = sample_rows(ts)
    if ts.IsTimeFirst
        rows = reshape(ts.Data, numel(ts.Time), []);
    else
        rows = reshape(ts.Data, [], numel(ts.Time)).';
    end
end

function src = input_source(in)
    src = get_param(get_param(in, 'Line'), 'SrcPortHandle');
end

function log_sample(system, src, name, dt)
    holdBlock = [system '/' name ' sample'];
    sink = [system '/' name];
    add_block('simulink/Discrete/Zero-Order Hold', holdBlock, 'SampleTime', num2str(dt, 17));
    add_block('simulink/Sinks/To Workspace', sink, 'VariableName', name, 'SaveFormat', 'Timeseries');
    h = get_param(holdBlock, 'PortHandles');
    w = get_param(sink, 'PortHandles');
    add_line(system, src, h.Inport(1), 'autorouting', 'on');
    add_line(system, h.Outport(1), w.Inport(1), 'autorouting', 'on');
end
