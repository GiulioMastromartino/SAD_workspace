function make_loop(varargin)
%MAKE_LOOP  Generate examples/sad_loop.slx: the Tier B blocks wired into the
%           mission loop, step for step identical to `SAD Plant + ACS`.
%
%   make_loop                 % build and save the model
%   make_loop('Run', true)    % build, save, simulate and plot
%   make_loop('Open', true)   % leave the model open on screen (GUI only)
%
% The model is the decomposed form of the single-simulation block:
%
%   Sun --> Sequencer --> Controller --> Thruster --> Plant --+
%    ^          ^                                       |     |
%    |          +---------------- q, w -----------------+     |
%    +------------- roll reference (body +Y) <---------------+ 
%
% plus the star tracker on the plant attitude and, downstream of it, the IMU
% and the attitude filter of EST-001 (all three telemetry only: the validated
% controller uses the true attitude, exactly like the kernel).  The filter
% takes the gyro's measured rate, not the truth rate: the IMU is its own
% block, as it is in the kernel.
%
% Timing is the kernel's: every component is a direct-feedthrough block, so at
% time t the plant publishes its state at t and the components publish the
% commands that act during [t, t + dt).  The plant is the only state block; it
% breaks the loop, so there is no algebraic loop.
%
% The sun roll reference is the kernel's rule: the body +Y axis expressed in
% the inertial frame (second row of the body-from-inertial DCM).  The three Fcn
% blocks below evaluate that formula; replace them with a Constant if you want
% a fixed roll reference instead.
%
% StopTime is 120 s, the same preview window as the demo model: the mission
% reaches track at t = 4.8 s and spends 99.7 % of its propellant by t = 120 s,
% so the default run shows every phase and the whole cost in 0.3 s of wall
% time.  The full two-orbit mission is one option away and matches the ACS
% block just as closely:
%
%   make_loop('StopTime', 11600)
%
% That run logs 116 001 samples and takes ~29 s with the six-block loop
% (eval/commit is the cost; the single ACS block does it in 0.4 s).
%
% Run Matlab/build/sad_build.m and Matlab/lib/make_library.m first.

    root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
    p = inputParser;
    p.addParameter('Run', false, @(x) islogical(x) || isnumeric(x));
    p.addParameter('Open', false, @(x) islogical(x) || isnumeric(x));
    p.addParameter('StopTime', 120, @(x) isnumeric(x) && isscalar(x) && x > 0);
    p.addParameter('FileName', fullfile(root, 'Matlab', 'examples', 'sad_loop.slx'), ...
                   @(x) ischar(x) || isstring(x));
    p.addParameter('Codec', 'text', ...
                   @(x) any(strcmpi(char(x), {'text', 'binary'})));
    p.parse(varargin{:});
    opt = p.Results;

    binDir = fullfile(root, 'Matlab', 'bin');
    libDir = fullfile(root, 'Matlab', 'lib');
    addpath(binDir);
    addpath(libDir);
    if ~exist(fullfile(binDir, ['sfun_sad_block.' mexext]), 'file')
        error('sad:loop:notBuilt', ...
              'sfun_sad_block.%s is missing.\nRun sad_build first (cd Matlab/build).', ...
              mexext);
    end
    if ~exist(fullfile(libDir, 'sad_lib.slx'), 'file')
        error('sad:loop:noLib', ...
              'sad_lib.slx is missing.\nRun make_library first (cd Matlab/lib).');
    end

    file = char(opt.FileName);
    [~, mdlName] = fileparts(file);
    if bdIsLoaded(mdlName); close_system(mdlName, 0); end
    mdl = [mdlName '_build'];
    if bdIsLoaded(mdl); close_system(mdl, 0); end
    new_system(mdl);

    % ---- the component blocks -------------------------------------------
    % The instance names are the library names: the block icon already prints
    % the name, and a matching label below the block avoids the cryptic
    % Seq/Ctrl/Thr abbreviations when the model is read by someone else.
    add_block('sad_lib/SAD Sun',        [mdl '/SAD Sun'], ...
              'Position', [160  60 310 200]);
    add_block('sad_lib/SAD Sequencer',  [mdl '/SAD Sequencer'], ...
              'Position', [380  60 530 260]);
    add_block('sad_lib/SAD Controller (quat PD)', [mdl '/SAD Controller'], ...
              'Position', [560  60 710 260]);
    add_block('sad_lib/SAD Thruster Set', [mdl '/SAD Thruster Set'], ...
              'Position', [740  60 890 260]);
    add_block('sad_lib/SAD Orbit Hold', [mdl '/SAD Orbit Hold'], ...
              'Position', [740 560 890 700]);
    add_block('sad_lib/SAD Plant',      [mdl '/SAD Plant'], ...
              'Position', [960  60 1110 260]);
    add_block('sad_lib/SAD Star Tracker', [mdl '/SAD Star Tracker'], ...
              'Position', [960 340 1110 460]);
    % The gyro, as its own component: truth rate in, measured rate and the
    % injected bias out.  The filter takes the *measured* rate, so the two
    % blocks together are exactly what the kernel's internal gyro did.
    add_block('sad_lib/SAD IMU', [mdl '/SAD IMU'], ...
              'Position', [780 420 900 520]);
    % The star-tracker attitude filter of EST-001.  Its inputs are the tracker
    % measurement, the measured rate (SAD IMU), and the controller's torque
    % command; the production rate source uses the gyro, so the torque port is
    % wired but unused -- it is there so the actuator / hybrid sources of
    % EST-001 section 7 can be tried without re-wiring the model.  It feeds
    % nothing back: the controller stays on the true attitude, so the loop is
    % the kernel's and the estimate is telemetry.
    add_block('sad_lib/SAD Attitude Filter', [mdl '/SAD Attitude Filter'], ...
              'Position', [960 500 1110 640]);

    % ---- the state codec -------------------------------------------------
    % The codec is a mask parameter (see lib/make_library.m): 'text' is the
    % shipped SimState blob, 'binary' a fixed-size snapshot with the same
    % numbers.  Only the five feedthrough components have an eval/commit path;
    % the plant ignores the setting, so it is applied to all six for a model
    % that reads uniformly in the block dialogs.
    if strcmpi(opt.Codec, 'binary')
        names = {'SAD Sun', 'SAD Sequencer', 'SAD Controller', ...
                 'SAD Thruster Set', 'SAD Plant', 'SAD Star Tracker', ...
                 'SAD Orbit Hold', 'SAD Attitude Filter', 'SAD IMU'};
        for i = 1:numel(names)
            set_param([mdl '/' names{i}], 'codec', 'binary');
        end
    end

    % ---- time and the fixed zero perturbations --------------------------
    add_block('simulink/Sources/Clock', [mdl '/clock'], 'Position', [60 400 90 420]);

    add_block('simulink/Sources/Constant', [mdl '/F_des'], ...
              'Value', 'zeros(3,1)', 'Position', [640 300 700 320]);
    add_block('simulink/Sources/Constant', [mdl '/F_ext'], ...
              'Value', 'zeros(3,1)', 'Position', [840 300 900 320]);
    add_block('simulink/Sources/Constant', [mdl '/T_ext'], ...
              'Value', 'zeros(3,1)', 'Position', [840 350 900 370]);
    add_block('simulink/Math Operations/Sum', [mdl '/SumF'], ...
              'Inputs', '++', 'Position', [930 250 950 290]);
    add_block('simulink/Math Operations/Sum', [mdl '/SumT'], ...
              'Inputs', '++', 'Position', [930 320 950 360]);
    % The commanded body force of the in-flight orbit hold is summed with the
    % user's F_des *before* the allocator, exactly as the kernel does it
    % (force_cmd_b goes into thruster_allocate_l1, together with the torque).
    % Summing it at the plant instead would fire the jets for free: the
    % allocator would never see it, so no propellant would be charged and no
    % thrust limit would apply.
    add_block('simulink/Math Operations/Sum', [mdl '/SumF_des'], ...
              'Inputs', '++', 'Position', [640 320 660 360]);

    % ---- the kernel's sun roll reference: body +Y in inertial -----------
    % Row 2 of the body-from-inertial DCM, written out so no toolbox is needed.
    add_block('simulink/User-Defined Functions/Fcn', [mdl '/roll_x'], ...
              'Expr', '2*(u(1)*u(2)-u(4)*u(3))', 'Position', [720 400 760 430]);
    add_block('simulink/User-Defined Functions/Fcn', [mdl '/roll_y'], ...
              'Expr', '1-2*(u(1)*u(1)+u(3)*u(3))', 'Position', [720 450 760 480]);
    add_block('simulink/User-Defined Functions/Fcn', [mdl '/roll_z'], ...
              'Expr', '2*(u(2)*u(3)+u(4)*u(1))', 'Position', [720 500 760 530]);
    add_block('simulink/Signal Routing/Mux', [mdl '/roll_ref'], ...
              'Inputs', '3', 'Position', [800 420 805 510]);

    % ---- the loop --------------------------------------------------------
    add_line(mdl, 'clock/1', 'SAD Sun/1', 'autorouting', 'on');
    add_line(mdl, 'clock/1', 'SAD Sequencer/4', 'autorouting', 'on');
    add_line(mdl, 'SAD Plant/3', 'SAD Sequencer/1', 'autorouting', 'on');
    add_line(mdl, 'SAD Plant/4', 'SAD Sequencer/2', 'autorouting', 'on');
    add_line(mdl, 'SAD Sun/2', 'SAD Sequencer/3', 'autorouting', 'on');
    add_line(mdl, 'SAD Sequencer/1', 'SAD Controller/3', 'autorouting', 'on');
    add_line(mdl, 'SAD Sequencer/2', 'SAD Controller/4', 'autorouting', 'on');
    add_line(mdl, 'SAD Plant/3', 'SAD Controller/1', 'autorouting', 'on');
    add_line(mdl, 'SAD Plant/4', 'SAD Controller/2', 'autorouting', 'on');
    add_line(mdl, 'SAD Controller/1', 'SAD Thruster Set/2', 'autorouting', 'on');
    add_line(mdl, 'F_des/1', 'SumF_des/1', 'autorouting', 'on');
    add_line(mdl, 'SumF_des/1', 'SAD Thruster Set/1', 'autorouting', 'on');
    add_line(mdl, 'SAD Thruster Set/1', 'SumF/1', 'autorouting', 'on');
    add_line(mdl, 'F_ext/1', 'SumF/2', 'autorouting', 'on');
    % the in-flight orbit radius hold (REQ-001 option b): the plant state in,
    % the commanded body force out, summed into the thruster's desired force
    % so the allocator charges the propellant for it, as the kernel does
    add_line(mdl, 'SAD Plant/1', 'SAD Orbit Hold/1', 'autorouting', 'on');
    add_line(mdl, 'SAD Plant/2', 'SAD Orbit Hold/2', 'autorouting', 'on');
    add_line(mdl, 'SAD Plant/3', 'SAD Orbit Hold/3', 'autorouting', 'on');
    add_line(mdl, 'SAD Orbit Hold/1', 'SumF_des/2', 'autorouting', 'on');
    add_line(mdl, 'SAD Thruster Set/2', 'SumT/1', 'autorouting', 'on');
    add_line(mdl, 'T_ext/1', 'SumT/2', 'autorouting', 'on');
    add_line(mdl, 'SumF/1', 'SAD Plant/1', 'autorouting', 'on');
    add_line(mdl, 'SumT/1', 'SAD Plant/2', 'autorouting', 'on');
    add_line(mdl, 'SAD Plant/3', 'SAD Star Tracker/1', 'autorouting', 'on');
    add_line(mdl, 'SAD Plant/4', 'SAD Star Tracker/2', 'autorouting', 'on');
    % the truth geometry the catalogue sensor (star_tracker_model = 2) needs:
    % the orbit position for the Earth-limb clearance and the Sun for its
    % exclusion cone.  Models 0 and 1 ignore both.
    add_line(mdl, 'SAD Plant/1', 'SAD Star Tracker/3', 'autorouting', 'on');
    add_line(mdl, 'SAD Sun/1',   'SAD Star Tracker/4', 'autorouting', 'on');
    % the attitude filter: tracker measurement in, measured rate in (from the
    % IMU block), torque command in (used only by the actuator rate source),
    % estimate out
    add_line(mdl, 'SAD Star Tracker/1', 'SAD Attitude Filter/1', 'autorouting', 'on');
    add_line(mdl, 'SAD Star Tracker/2', 'SAD Attitude Filter/2', 'autorouting', 'on');
    add_line(mdl, 'SAD Plant/4', 'SAD IMU/1', 'autorouting', 'on');
    add_line(mdl, 'SAD IMU/1', 'SAD Attitude Filter/3', 'autorouting', 'on');
    add_line(mdl, 'SAD Controller/1', 'SAD Attitude Filter/4', 'autorouting', 'on');

    add_line(mdl, 'SAD Plant/3', 'roll_x/1', 'autorouting', 'on');
    add_line(mdl, 'SAD Plant/3', 'roll_y/1', 'autorouting', 'on');
    add_line(mdl, 'SAD Plant/3', 'roll_z/1', 'autorouting', 'on');
    add_line(mdl, 'roll_x/1', 'roll_ref/1', 'autorouting', 'on');
    add_line(mdl, 'roll_y/1', 'roll_ref/2', 'autorouting', 'on');
    add_line(mdl, 'roll_z/1', 'roll_ref/3', 'autorouting', 'on');
    add_line(mdl, 'roll_ref/1', 'SAD Sun/2', 'autorouting', 'on');

    % ---- outputs: one named Outport per port -----------------------------
    outs = {'t',         'clock', 1;
            'r',         'SAD Plant', 1;
            'v',         'SAD Plant', 2;
            'q',         'SAD Plant', 3;
            'w',         'SAD Plant', 4;
            'fuel_kg',   'SAD Thruster Set', 4;
            'phase',     'SAD Sequencer', 3;
            'q_des',     'SAD Sequencer', 1;
            'mode',      'SAD Sequencer', 2;
            'tau',       'SAD Controller', 1;
            'F_b',       'SAD Thruster Set', 1;
            'T_b',       'SAD Thruster Set', 2;
            'thr',       'SAD Thruster Set', 3;
            'q_meas',    'SAD Star Tracker', 1;
            'valid',     'SAD Star Tracker', 2;
            'sun_n',     'SAD Sun', 1;
            'q_sun',     'SAD Sun', 2;
            'f_hold',    'SAD Orbit Hold', 1;
            'rad_err',   'SAD Orbit Hold', 2;
            'a_err',     'SAD Orbit Hold', 3;
            'q_hat',     'SAD Attitude Filter', 1;
            'est_valid', 'SAD Attitude Filter', 2;
            'bias_hat',  'SAD Attitude Filter', 3;
            'omega_hat', 'SAD Attitude Filter', 4;
            'omega_meas', 'SAD IMU', 1;
            'gyro_bias',  'SAD IMU', 2};
    y = 40;
    for i = 1:size(outs, 1)
        add_block('simulink/Sinks/Out1', [mdl '/' outs{i, 1}], ...
                  'Port', num2str(i), ...
                  'Position', [1200 y 1230 y + 20]);
        add_line(mdl, sprintf('%s/%d', outs{i, 2}, outs{i, 3}), ...
                 [outs{i, 1} '/1'], 'autorouting', 'on');
        y = y + 36;
    end

    % ---- progress scopes --------------------------------------------------
    add_block('simulink/Sinks/Scope', [mdl '/scope_phase'], ...
              'Position', [1200 700 1230 730]);
    add_line(mdl, 'SAD Sequencer/3', 'scope_phase/1', 'autorouting', 'on');

    % ---- solver: the kernel's fixed step ---------------------------------
    set_param(mdl, 'SolverType', 'Fixed-step', ...
                   'Solver', 'FixedStepDiscrete', ...
                   'FixedStep', '0.1', ...
                   'StopTime', sprintf('%.10g', opt.StopTime), ...
                   'SaveOutput', 'on', ...
                   'SaveFormat', 'StructureWithTime', ...
                   'ReturnWorkspaceOutputs', 'on');

    % ---- a note for whoever opens the model ------------------------------
    note = Simulink.Annotation([mdl '/note']);
    note.Text = sprintf(['SAD Tier B loop  (sfun_sad_block, ABI 7)\n' ...
        'Same step order as SAD Plant + ACS: sun, sequencer, controller,\n' ...
        'thrusters, plant.  Components evaluate y(t) = f(u(t), state).\n' ...
        'At time t the plant shows its state at t; the commands show the\n' ...
        'step that acts during [t, t+dt) (fuel includes that step).\n' ...
        'The star tracker, the IMU and the attitude filter are telemetry\n' ...
        'only: the controller uses truth, as in the validated kernel.\n' ...
        'Sun roll = body +Y (three Fcn blocks).\n' ...
        'Codec: %s (%s).'], opt.Codec, codec_note(opt.Codec));
    note.Position = [160 540];

    set_param(mdl, 'PreLoadFcn', sprintf( ...
        ['if isempty(which(''sfun_sad_block'')), addpath(''%s''); end; ' ...
         'if isempty(which(''sad_lib'')), addpath(''%s''); end'], ...
        strrep(binDir, '''', ''''''), strrep(libDir, '''', '''''')));

    set_param(mdl, 'Description', sprintf( ...
        'Generated by Matlab/examples/make_loop.m (codec = %s); do not edit by hand.', ...
        opt.Codec));

    outdir = fileparts(file);
    if ~exist(outdir, 'dir'); mkdir(outdir); end
    save_system(mdl, file);
    mdl = mdlName;
    fprintf('wrote %s\n', file);
    fprintf(['  blocks    : SAD Sun, SAD Sequencer, SAD Controller, ' ...
             'SAD Thruster Set, SAD Plant, SAD Star Tracker, SAD Orbit Hold, ' ...
             'SAD Attitude Filter, SAD IMU\n']);
    fprintf('  step      : %g s at 0.1 s  (%d steps)\n', opt.StopTime, round(opt.StopTime/0.1));
    fprintf(['  outputs   : t r v q w fuel_kg phase q_des mode tau F_b T_b thr ' ...
             'q_meas valid sun_n q_sun f_hold rad_err a_err q_hat est_valid ' ...
             'bias_hat omega_hat omega_meas gyro_bias\n']);
    fprintf('  codec     : %s\n', opt.Codec);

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

    Y = [];
    col = zeros(size(outs, 1), 2);   % [first column, width]
    for i = 1:size(outs, 1)
        v = out.yout.signals(i).values;
        col(i, :) = [size(Y, 2) + 1, size(v, 2)];
        Y = [Y, v]; %#ok<AGROW>
    end
    t = out.yout.time;
    c = @(name) col(find(strcmp(outs(:, 1), name), 1), 1) : ...
                sum(col(find(strcmp(outs(:, 1), name), 1), :)) - 1;

    phase = Y(:, c('phase'));
    fuel  = Y(:, c('fuel_kg'));
    w     = Y(:, c('w'));
    q     = Y(:, c('q'));
    sun_n = Y(:, c('sun_n'));

    % body +X in inertial, then the cone angle to the sun
    qx = q(:,1); qy = q(:,2); qz = q(:,3); qw = q(:,4);
    bx = [1 - 2*(qy.^2 + qz.^2), 2*(qx.*qy + qw.*qz), 2*(qx.*qz - qw.*qy)];
    cone = acos(max(-1, min(1, sum(bx .* sun_n, 2)))) * 180/pi;

    fprintf('\nran in %.2f s\n', elapsed);
    fprintf('  t        : %.3f .. %.3f s\n', t(1), t(end));
    fprintf('  phase    : %g -> %g   (0 detumble, 1 slew, 2 track)\n', ...
            phase(1), phase(end));
    fprintf('  fuel     : %.6f g\n', fuel(end) * 1e3);
    fprintf('  cone     : start %.2f deg -> final %.4f deg  (tracking limit 15)\n', ...
            cone(1), cone(end));
    fprintf('  |w|      : start %.4f -> final %.3e rad/s\n', ...
            norm(w(1,:)), norm(w(end,:)));

    % the attitude filter: angle between the truth and the estimate
    qh = Y(:, c('q_hat'));
    d  = abs(sum(q .* qh, 2));            % |<q, q_hat>|, both unit
    err_deg = 2 * acos(min(1, d)) * 180/pi;
    fprintf('  est err  : mean %.4f deg  max %.4f deg\n', ...
            mean(err_deg), max(err_deg));

    if any(phase < 0)
        fprintf(2, '  WARNING: the run latched a fault (phase = -1)\n');
    end

    figure('Name', 'SAD loop');
    subplot(2, 1, 1);
    plot(t, cone); grid on;
    xlabel('t [s]'); ylabel('sun cone angle [deg]');
    title('SAD Tier B loop — body +X to the sun');
    subplot(2, 1, 2);
    plot(t, phase); grid on;
    xlabel('t [s]'); ylabel('phase');
    title('mission phase  0 detumble / 1 slew / 2 track');
end

% ---------------------------------------------------------------------------
function s = codec_note(codec)
    if strcmpi(codec, 'binary')
        s = 'fixed-size snapshot, same numbers';
    else
        s = 'shipped text blob';
    end
end
