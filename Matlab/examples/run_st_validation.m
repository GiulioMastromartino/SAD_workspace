function stats = run_st_validation(varargin)
%RUN_ST_VALIDATION  Difference between the two star-sensor models.
%
%   stats = run_st_validation
%   stats = run_st_validation('StopTime', 300)
%   stats = run_st_validation('Plot', true)
%
% Runs examples/sad_loop_stValidation.slx and reports, per axis, the
% difference between the colleague's `Star_Sensor` subsystem and the library
% `SAD Star Tracker` block.  Both are fed the same truth attitude and body rate
% at the loop's 0.1 s sample time, and the difference is the output of the
% `SAD Quaternion Error` block:
%
%     dq = q_sensor - q_tracker      ZYX = [yaw pitch roll], arcseconds
%
% The model logs it as `dq_arcsec` (a timeseries) and displays it on the
% "dq [arcsec]" scope.  Each component is also on its own output port, so a
% per-axis scope is one wire away.
%
% The numbers are a characterisation, not a pass/fail gate: the two models have
% independent bias and noise (and the tracker holds its last measurement when
% it is invalid), so there is no single tolerance to assert against.
%
% The `S_b` / `R_b` inputs of the sensor are unit stand-ins placed outside the
% sensor's sun and Earth exclusion cones; wire body-frame sun / nadir there to
% exercise that branch.

    p = inputParser;
    p.addParameter('StopTime', 120, @(x) isnumeric(x) && isscalar(x));
    p.addParameter('Plot', usejava('desktop'), @(x) islogical(x) || isnumeric(x));
    p.parse(varargin{:});
    o = p.Results;

    root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
    addpath(fullfile(root, 'Matlab', 'bin'));
    addpath(fullfile(root, 'Matlab', 'lib'));

    mdl  = 'sad_loop_stValidation';
    file = fullfile(root, 'Matlab', 'examples', [mdl '.slx']);
    if ~exist(file, 'file')
        error('sad:validate:noModel', ...
              '%s is missing. It is the sad_loop model with the Star_Sensor harness.', file);
    end

    load_system(file);
    cleanup = onCleanup(@() close_system(mdl, 0)); %#ok<NASGU>
    set_param(mdl, 'StopTime', num2str(o.StopTime));

    out = sim(mdl);
    if isprop(out, 'dq_arcsec')
        d = out.dq_arcsec;
    else
        d = evalin('base', 'dq_arcsec');
    end

    t = d.Time(:);
    D = d.Data;
    if size(D, 2) ~= 3
        D = reshape(D, numel(t), 3);
    end
    names = {'yaw', 'pitch', 'roll'};

    stats = struct();
    stats.t          = t;
    stats.dq_arcsec  = D;
    stats.axis       = names;
    stats.mean       = mean(D, 1);
    stats.rms        = sqrt(mean(D .^ 2, 1));
    stats.max_abs    = max(abs(D), [], 1);

    fprintf('\nStar-sensor validation: %s, %.1f s, %d samples at %.3f s\n', ...
            mdl, t(end), numel(t), median(diff(t)));
    fprintf('  dq = q_sensor - q_tracker   [arcsec]\n');
    fprintf('  %-6s %10s %10s %10s\n', 'axis', 'mean', 'rms', 'max|x|');
    for i = 1:3
        fprintf('  %-6s %10.2f %10.2f %10.2f\n', ...
                names{i}, stats.mean(i), stats.rms(i), stats.max_abs(i));
    end
    fprintf('\n');

    if o.Plot
        figure('Name', 'Star-sensor difference', 'Color', 'w');
        plot(t, D, 'LineWidth', 1.1);
        grid on;
        xlabel('time [s]');
        ylabel('difference [arcsec]');
        title('Star\_Sensor - SAD Star Tracker (ZYX)');
        legend(names, 'Location', 'best');
    end
end