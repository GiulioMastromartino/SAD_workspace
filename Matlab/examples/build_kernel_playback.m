%% build_kernel_playback.m
%  G72_determination_kernelplayback.slx : the colleagues' Simulink sensor
%  model driven by the C++ kernel mission, with both filters on the same log.
%
%  What it does
%    1. runs examples/sad_loop.slx (the kernel mission, bit-identical to
%       SAD Plant + ACS) and records the truth: t, q, w, r, sun_n at 0.1 s;
%    2. copies G72_determination_comparison.slx and replaces its "Real world"
%       block with a From Workspace playback of that truth, so the only sensor
%       in the model is the colleagues' Simulink implementation
%       (G72_sensors.slx: STIM277H gyro chain + catalogue star sensor);
%    3. keeps the q_method -> Estimator chain and the QRAUKF block, both fed
%       by that one measurement stream, and keeps A_BN_k as the truth log.
%
%  The sensor mounting is the CMA-ES optimum (cant 53.8 deg, azim 135.9 deg):
%  with the lab mounting the boresight sits inside the Earth disk for this
%  mission (4.9 % geometric duty), see g72_sensor_params.m.

root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
addpath(fullfile(root, 'Matlab'));
addpath(fullfile(root, 'Matlab', 'bin'));
addpath(fullfile(root, 'Matlab', 'lib'));
addpath(fullfile(root, 'Matlab', 'examples'));
addpath(fullfile(root, 'Matlab', 'tests'));
sad_setup('Quiet', true);

% the canonical mission (SSO 97.5 deg, 528 km, RAAN 83.9), dumped from the
% C++ kernel by Python/SAD_Project/optimization (kernel_log.mat)
src = fullfile(root, 'Matlab', 'collegues_slx', 'codes', 'Determination (Task_2)', ...
               'G72_determination_comparison.slx');
dst = fullfile(root, 'Matlab', 'examples', 'G72_determination_kernelplayback.slx');
mdl = 'G72_determination_kernelplayback';

%% 1. the kernel truth
S = load(fullfile(root, 'Matlab', 'examples', 'kernel_log.mat'));
t_log = S.t_log(:);  q_log = S.q_log;  w_log = S.w_log;
r_log = S.r_log;     sun_log = S.sun_log;
T = floor(t_log(end));
fprintf('truth: %d samples, %.1f s (canonical SSO mission)\n', numel(t_log), t_log(end));

%% 2. the playback model
if bdIsLoaded(mdl), close_system(mdl, 0); end
copyfile(src, dst);
load_system(dst);

delete_block([mdl '/Real world']);          % takes its lines with it
% the truth no longer comes from inside the model: it is kernel_log.mat, so
% the A_BN_k logger (ZOH + To Workspace2) goes with the plant
for b_ = {'Zero-Order Hold', 'To Workspace2'}
    if getSimulinkBlockHandle([mdl '/' b_{1}]) > 0
        delete_block([mdl '/' b_{1}]);
    end
end

% --- the playback sources -------------------------------------------------
add_block('simulink/Sources/From Workspace', [mdl '/in_omega'], ...
          'VariableName', 'pb_omega', 'Position', [120 300 200 330]);
add_block('simulink/Sources/From Workspace', [mdl '/in_q'], ...
          'VariableName', 'pb_q', 'Position', [120 360 200 390]);
add_block('simulink/Sources/From Workspace', [mdl '/in_sun'], ...
          'VariableName', 'pb_sun', 'Position', [120 420 200 450]);
add_block('simulink/Sources/From Workspace', [mdl '/in_r'], ...
          'VariableName', 'pb_r', 'Position', [120 480 200 510]);

% --- q -> A_BN (the sensors want the matrix; the log has the quaternion) --
add_block('simulink/User-Defined Functions/MATLAB Function', [mdl '/q2A'], ...
          'Position', [250 355 330 395]);
sf = sfroot();
ch = sf.find('-isa', 'Stateflow.EMChart', 'Path', [mdl '/q2A']);
assert(~isempty(ch), 'q2A chart not found');
ch.Script = sprintf([ ...
    'function A = fcn(q)\n' ...
    '%%#codegen\n' ...
    'x = q(1); y = q(2); z = q(3); w = q(4);\n' ...
    'A = [1-2*(y*y+z*z), 2*(x*y+z*w),   2*(x*z-y*w);\n' ...
    '     2*(x*y-z*w),   1-2*(x*x+z*z), 2*(y*z+x*w);\n' ...
    '     2*(x*z+y*w),   2*(y*z-x*w),   1-2*(x*x+y*y)];\n' ...
    'end']);

% --- free the sensor inputs: deleting the plant leaves the branch lines that
% --- used to feed them (they have no source any more)
ph = get_param([mdl '/Sensors'], 'PortHandles');
for i = 1:4
    l = get_param(ph.Inport(i), 'Line');
    if l > 0, delete_line(l); end
end

% --- wire: sensors in 1..4 = omega_B, A_BN, S_N, r_N ----------------------
add_line(mdl, 'in_omega/1', 'Sensors/1', 'autorouting', 'on');
add_line(mdl, 'q2A/1',      'Sensors/2', 'autorouting', 'on');
add_line(mdl, 'in_sun/1',   'Sensors/3', 'autorouting', 'on');
add_line(mdl, 'in_r/1',     'Sensors/4', 'autorouting', 'on');
add_line(mdl, 'in_q/1',     'q2A/1',     'autorouting', 'on');


%% 3. parameters, solver, callbacks
set_param(mdl, 'PreLoadFcn', sprintf([ ...
    'addpath(''%s''); addpath(''%s''); addpath(''%s''); addpath(''%s''); ' ...
    'sad_setup(''Quiet'',true);'], fullfile(root, 'Matlab'), ...
    fullfile(root, 'Matlab', 'bin'), fullfile(root, 'Matlab', 'lib'), ...
    fullfile(root, 'Matlab', 'examples')));
set_param(mdl, 'InitFcn', '[gyro, st] = g72_sensor_params(); est.Ts = gyro.Ts;');
set_param(mdl, 'SolverType', 'Fixed-step', 'Solver', 'FixedStepDiscrete', ...
               'FixedStep', '0.1', 'StopTime', num2str(T), ...
               'SaveOutput', 'on', 'SaveFormat', 'StructureWithTime', ...
               'ReturnWorkspaceOutputs', 'on');

% ---- the QRAUKF parameters: the tune of this same mounting --------------
% results_opt/qraukf_result_imu_mount25x25.json is the CMA-ES run that found
% the mounting in st.A_SB, so the filter and the geometry come from one
% coherent optimum (25 generations, popsize 25, N=25, all five disturbances).
json = fullfile(root, 'Python', 'SAD_Project', 'results_opt', ...
                'qraukf_result_imu_mount25x25.json');
J = jsondecode(fileread(json));
blk = [mdl '/Attitude_Determination/SAD Attitude Filter (QRAUKF)'];
mask = struct('gamma', 'qraukf_gamma', 'alpha', 'qraukf_alpha', ...
              'q_obs', 'qraukf_q_obs', 'q_gyro', 'qraukf_q_gyro', ...
              'q_bias', 'qraukf_q_bias', 'rho', 'qraukf_rho', ...
              'delta', 'qraukf_huber_delta');
fns = fieldnames(mask);
fprintf('QRAUKF from %s:\n', 'qraukf_result_imu_mount25x25.json');
for i = 1:numel(fns)
    v = J.params.(fns{i});
    set_param(blk, mask.(fns{i}), sprintf('%.17g', v));
    fprintf('  %-14s %12.6g  -> %s\n', fns{i}, v, mask.(fns{i}));
end
fprintf('  mounting      %12.4f / %.4f deg  (the sensor A_SB above)\n', ...
        J.params.st_cant_deg, J.params.st_azim_deg);

save_system(mdl);
close_system(mdl, 0);
fprintf('built %s\n', dst);