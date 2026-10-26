function make_demo(varargin)
%MAKE_DEMO  Generate examples/sad_demo.slx: the SAD block, wired and runnable.
%
%   make_demo                    % build and save the model, do not run
%   make_demo('Run', true)       % build, save, simulate and plot
%   make_demo('StopTime', 11600) % full mission instead of the 120 s preview
%   make_demo('Open', true)      % leave the model open on screen (GUI only)
%
% The model contains exactly what a user needs to start from:
%
%   - one library block, `SAD Plant + ACS`, from lib/sad_lib.slx, with its mask
%     at the validated preset; double-click it to change any field
%   - four Constant blocks feeding the perturbation ports with zeros
%   - the outputs as named Outports, so they can be logged or wired on
%   - two Scopes on the two mission metrics: attitude error and sun-cone angle
%
% It is generated rather than checked in so that it can never drift from the
% ABI: re-running this script after a contract change produces a model that
% matches the block, or fails loudly.
%
% Run Matlab/build/sad_build.m and Matlab/lib/make_library.m first.

    root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
    p = inputParser;
    p.addParameter('Run', false, @(x) islogical(x) || isnumeric(x));
    p.addParameter('Open', false, @(x) islogical(x) || isnumeric(x));
    p.addParameter('StopTime', 120, @(x) isnumeric(x) && isscalar(x) && x > 0);
    p.addParameter('FileName', fullfile(root, 'Matlab', 'examples', 'sad_demo.slx'), ...
                   @(x) ischar(x) || isstring(x));
    p.parse(varargin{:});
    opt = p.Results;

    binDir = fullfile(root, 'Matlab', 'bin');
    libDir = fullfile(root, 'Matlab', 'lib');
    addpath(binDir);
    addpath(libDir);
    if ~exist(fullfile(binDir, ['sfun_sad_block.' mexext]), 'file')
        error('sad:demo:notBuilt', ...
              'sfun_sad_block.%s is missing.\nRun sad_build first (cd Matlab/build).', ...
              mexext);
    end
    if ~exist(fullfile(libDir, 'sad_lib.slx'), 'file')
        error('sad:demo:noLib', ...
              'sad_lib.slx is missing.\nRun make_library first (cd Matlab/lib).');
    end

    % Build under a scratch name and rename by saving: creating a model with the
    % same name as an existing .slx on the path would warn about shadowing.
    file = char(opt.FileName);
    [~, mdlName] = fileparts(file);
    if bdIsLoaded(mdlName); close_system(mdlName, 0); end
    mdl = [mdlName '_build'];
    if bdIsLoaded(mdl); close_system(mdl, 0); end
    new_system(mdl);

    % ---- the block -------------------------------------------------------
    blk = [mdl '/SAD Plant + ACS'];
    add_block('sad_lib/SAD Plant + ACS', blk, 'Position', [330 100 450 520]);

    % ---- inputs: perturbations at zero, one Constant per port ------------
    ins = {'F_ext_b',  3, 120;
           'T_ext_b',  3, 200;
           'q_cmd',    4, 280;
           'q_cmd_en', 1, 360};
    for i = 1:size(ins, 1)
        name = ins{i, 1};
        add_block('simulink/Sources/Constant', [mdl '/' name], ...
                  'Value', sprintf('zeros(%d,1)', ins{i, 2}), ...
                  'Position', [140 ins{i, 3} 230 ins{i, 3} + 30]);
        add_line(mdl, [name '/1'], sprintf('SAD Plant + ACS/%d', i), 'autorouting', 'on');
    end

    % ---- outputs: one named Outport per port -----------------------------
    % Names and widths are the port table in contract/BLOCKS.md §6.1.
    outs = {'t',           1;
            'r',           3;
            'v',           3;
            'q',           4;
            'w',           3;
            'fuel_kg',     1;
            'phase',       1;
            'sun_ang_deg', 1;
            'att_err_deg', 1;
            'tau_mag',     1;
            'tau_cmd_b',   3;
            'thr',        12;
            'est_q_hat',   4;
            'est_err_deg', 1};
    y = 60;
    for i = 1:size(outs, 1)
        add_block('simulink/Sinks/Out1', [mdl '/' outs{i, 1}], ...
                  'Port', num2str(i), ...
                  'Position', [540 y 570 y + 20]);
        add_line(mdl, sprintf('SAD Plant + ACS/%d', i), [outs{i, 1} '/1'], ...
                 'autorouting', 'on');
        y = y + 40;
    end

    % ---- two scopes on the metrics that matter ---------------------------
    % (branch from the S-function output: an Outport has no output port to tap)
    add_block('simulink/Sinks/Scope', [mdl '/attitude error'], ...
              'Position', [700 380 730 420]);
    add_line(mdl, 'SAD Plant + ACS/9', 'attitude error/1', 'autorouting', 'on');

    add_block('simulink/Sinks/Scope', [mdl '/sun cone angle'], ...
              'Position', [700 460 730 500]);
    add_line(mdl, 'SAD Plant + ACS/8', 'sun cone angle/1', 'autorouting', 'on');

    % ---- solver: one fixed step, same as the kernel ----------------------
    set_param(mdl, 'SolverType', 'Fixed-step', ...
                   'Solver', 'FixedStepDiscrete', ...
                   'FixedStep', '0.1', ...
                   'StopTime', sprintf('%.10g', opt.StopTime), ...
                   'SaveOutput', 'on', ...
                   'SaveFormat', 'StructureWithTime', ...
                   'ReturnWorkspaceOutputs', 'on');

    % ---- a note for whoever opens the model ------------------------------
    note = Simulink.Annotation([mdl '/note']);
    note.Text = sprintf(['SAD Plant + ACS  (sfun_sad_block, ABI 3)\n' ...
        'Double-click the block to edit the configuration (validated preset).\n' ...
        'Feed perturbing force/torque or command a quaternion on the 4 inputs.\n' ...
        'Opening the model puts Matlab/bin and Matlab/lib on the path;\n' ...
        'regenerate it with Matlab/examples/make_demo.m if the repo moves.']);
    note.Position = [330 550];

    % The model has to run for someone who just double-clicks the .slx, so it
    % adds its own folders on load -- but never shadows a path that already
    % resolves the block (another build, or a later install step).  Both are
    % needed: without bin the S-function is missing, without lib the linked
    % library block cannot load.
    set_param(mdl, 'PreLoadFcn', sprintf( ...
        ['if isempty(which(''sfun_sad_block'')), addpath(''%s''); end; ' ...
         'if isempty(which(''sad_lib'')), addpath(''%s''); end'], ...
        strrep(binDir, '''', ''''''), strrep(libDir, '''', '''''')));

    set_param(mdl, 'Description', ...
        'Generated by Matlab/examples/make_demo.m; do not edit by hand.');

    % ---- save -------------------------------------------------------------
    outdir = fileparts(file);
    if ~exist(outdir, 'dir'); mkdir(outdir); end
    save_system(mdl, file);   % renames the in-memory model to the file name
    mdl = mdlName;
    fprintf('wrote %s\n', file);
    fprintf('  block     : SAD Plant + ACS  (sfun_sad_block, validated preset)\n');
    fprintf('  stop time : %g s at 0.1 s  (%d steps)\n', opt.StopTime, round(opt.StopTime/0.1));
    fprintf('  inputs    : F_ext_b, T_ext_b, q_cmd, q_cmd_en  (all zero)\n');
    fprintf(['  outputs   : t r v q w fuel_kg phase sun_ang_deg att_err_deg ' ...
             'tau_mag tau_cmd_b thr est_q_hat est_err_deg\n']);

    if opt.Open
        open_system(mdl);
    end

    if ~opt.Run
        if ~opt.Open
            close_system(mdl, 0);
        end
        fprintf('\nOpen it with:  open_system(''%s'')\n', file);
        return;
    end

    % ---- run and report ---------------------------------------------------
    tic;
    out = sim(mdl);
    elapsed = toc;

    % Ports are vectors, so column k of the harness output is not port k:
    % build the column map from the widths once.
    Y = [];
    col = zeros(size(outs, 1), 1);
    for i = 1:size(outs, 1)
        col(i) = size(Y, 2) + 1;
        Y = [Y, out.yout.signals(i).values]; %#ok<AGROW>
    end
    t = out.yout.time;

    c = @(name) col(strcmp(outs(:, 1), name));
    phase = Y(:, c('phase'));
    fuel  = Y(:, c('fuel_kg'));
    cone  = Y(:, c('sun_ang_deg'));
    att   = Y(:, c('att_err_deg'));

    fprintf('\nran in %.2f s\n', elapsed);
    fprintf('  t        : %.3f .. %.3f s\n', t(1), t(end));
    fprintf('  phase    : %g -> %g   (0 detumble, 1 slew, 2 track)\n', ...
            phase(1), phase(end));
    fprintf('  fuel     : %.6f g\n', fuel(end) * 1e3);
    fprintf('  cone     : start %.2f deg -> final %.4f deg  (tracking limit 15)\n', ...
            cone(1), cone(end));
    fprintf('  att err  : max %.3f deg, final %.4f deg\n', max(att), att(end));

    if any(phase < 0)
        fprintf(2, '  WARNING: the run latched a fault (phase = -1)\n');
    end

    figure('Name', 'SAD demo');
    subplot(2, 1, 1);
    plot(t, att); grid on;
    xlabel('t [s]'); ylabel('attitude error [deg]');
    title('SAD Plant + ACS — attitude error to the active reference');
    subplot(2, 1, 2);
    plot(t, cone); grid on; hold on;
    yline(15, 'r--', 'limit');
    xlabel('t [s]'); ylabel('body +X to sun [deg]');
    title('Sun-cone angle');

    if ~opt.Open
        close_system(mdl, 0);
    end
end
