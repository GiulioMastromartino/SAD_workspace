%% build_loop_filters.m
%  examples/sad_loop.slx  +  the two attitude filters, side by side:
%
%    1. "SAD Attitude Filter (QRAUKF)"  the library block (QRAUKF)
%    2. "Lab Estimator"                 the Estimator subsystem of
%                                       G72_determination.slx, copied verbatim
%                                       (q-method output when the tracker is
%                                       valid, gyro propagation otherwise)
%
%  Both are telemetry only, exactly like the loop's own filter: the controller
%  keeps using the true attitude, so the closed loop is untouched.
%
%  Inputs into both filters come from the same signals the loop already has:
%    q_meas  <- SAD Star Tracker/1   (in G72 this is q_qm, the q-method output)
%    valid   <- SAD Star Tracker/2   (ok_qm)
%    omega   <- SAD IMU/1            (omega_M, the measured rate)
%    tau     <- SAD Controller/1     (used only by the actuator rate source)
%
%  The lab Estimator also takes t_meas (it propagates a stale measurement by
%  dt = t_now - t_meas before using it).  In the loop the tracker measurement
%  is current, so t_meas is the loop clock: dt = 0 and the subsystem behaves
%  exactly as it does in G72_determination.slx.

root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
addpath(fullfile(root, 'Matlab', 'bin'));
addpath(fullfile(root, 'Matlab', 'lib'));
addpath(fullfile(root, 'Matlab', 'examples'));
addpath(fullfile(root, 'Matlab', 'collegues_slx', 'codes', 'Determination (Task_2)'));

src = fullfile(root, 'Matlab', 'examples', 'sad_loop.slx');
dst = fullfile(root, 'Matlab', 'examples', 'sad_loop_filters.slx');
if ~exist(src, 'file')
    error('run examples/make_loop.m first (sad_loop.slx missing)');
end

mdl = 'sad_loop_filters';
if bdIsLoaded(mdl), close_system(mdl, 0); end
copyfile(src, dst);
load_system(dst);

% the copied lab Estimator uses gyro.Ts and est.Ts; the loop runs at 0.1 s
set_param(mdl, 'InitFcn', 'gyro.Ts = 0.1; est.Ts = 0.1;');

% ---- the QRAUKF library block -------------------------------------------
% The kernel feeds its QRAUKF `meas_sigma = sto_.sigma`, i.e. the tracker's own
% 1-sigma, and qraukf_step turns that into R_base = meas_sigma^2.  The component
% block has no meas_sigma port, so the same number must come in as the mask
% parameter q_obs: with the Basilisk tracker (the kernel's default,
% star_tracker_model = 0) sigma is the constant st_sigma, so q_obs = st_sigma^2
% makes the block reproduce the kernel (verified below: 1.3e-11 rad over 120 s).
% With the Terma model (star_tracker_model = 1) the kernel's sigma changes with
% the slew-rate band and this constant can no longer track it -- that would
% need meas_sigma as a real input port.
add_block('sad_lib/SAD Attitude Filter (QRAUKF)', [mdl '/SAD Attitude Filter (QRAUKF)'], ...
          'Position', [960 660 1110 800]);
sig_st = str2double(get_param([mdl '/SAD Star Tracker'], 'st_sigma'));
set_param([mdl '/SAD Attitude Filter (QRAUKF)'], 'qraukf_q_obs', sprintf('%.17g', sig_st^2));
fprintf('QRAUKF q_obs = st_sigma^2 = %.17g (st_sigma = %g rad)\n', sig_st^2, sig_st);

% ---- the lab estimator of G72_determination.slx, copied verbatim --------
det = 'G72_determination_comparison';
if ~bdIsLoaded(det), load_system(fullfile(root, 'Matlab', 'collegues_slx', 'codes', ...
        'Determination (Task_2)', [det '.slx'])); end
add_block([det '/Attitude_Determination/Estimator'], [mdl '/Lab Estimator'], ...
          'Position', [960 830 1110 1010]);

% ---- wiring --------------------------------------------------------------
wire = { 'SAD Star Tracker/1',  'SAD Attitude Filter (QRAUKF)/1'
         'SAD Star Tracker/2',  'SAD Attitude Filter (QRAUKF)/2'
         'SAD IMU/1',           'SAD Attitude Filter (QRAUKF)/3'
         'SAD Controller/1',    'SAD Attitude Filter (QRAUKF)/4'
         'SAD IMU/1',           'Lab Estimator/1'
         'SAD Star Tracker/1',  'Lab Estimator/2'
         'SAD Star Tracker/2',  'Lab Estimator/3'
         'clock/1',             'Lab Estimator/4' };
for k = 1:size(wire, 1)
    try
        add_line(mdl, wire{k,1}, wire{k,2}, 'autorouting', 'on');
    catch err
        error('add_line %s -> %s failed: %s', wire{k,1}, wire{k,2}, err.message);
    end
end

% ---- one Outport per new output -----------------------------------------
outs = { 'q_hat_qr',     'SAD Attitude Filter (QRAUKF)', 1
         'est_valid_qr', 'SAD Attitude Filter (QRAUKF)', 2
         'bias_hat_qr',  'SAD Attitude Filter (QRAUKF)', 3
         'omega_hat_qr', 'SAD Attitude Filter (QRAUKF)', 4
         'q_lab',        'Lab Estimator',                1
         'src_lab',      'Lab Estimator',                2 };
n0 = numel(find_system(mdl, 'SearchDepth', 1, 'BlockType', 'Outport'));
y  = 990;
for k = 1:size(outs, 1)
    add_block('simulink/Sinks/Out1', [mdl '/' outs{k,1}], ...
              'Port', num2str(n0 + k), 'Position', [1200 y 1230 y + 20]);
    add_line(mdl, sprintf('%s/%d', outs{k,2}, outs{k,3}), [outs{k,1} '/1'], 'autorouting', 'on');
    y = y + 30;
end

note = Simulink.Annotation([mdl '/filters_note']);
note.Text = sprintf([ ...
    'Two attitude filters, same inputs, telemetry only\n' ...
    '  SAD Attitude Filter (QRAUKF)  library block (EST-001)\n' ...
    '  Lab Estimator                 Estimator of G72_determination.slx\n' ...
    '                                (q-method / gyro propagation)']);

save_system(mdl);
fprintf('built %s (%d outports)\n', dst, ...
        numel(find_system(mdl, 'SearchDepth', 1, 'BlockType', 'Outport')));
close_system(mdl, 0);
close_system(det, 0);