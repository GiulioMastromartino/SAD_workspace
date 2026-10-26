function run_mission(varargin)
%RUN_MISSION  Full validated mission through the Simulink block.
%
%   run_mission                 % 11 600 s at 0.1 s = 116 000 steps
%   run_mission('KeepModel', true)
%
% This is the long gate: the whole detumble -> slew -> track scenario, at the
% production sample time, compared against tests/golden/mission_dt0p1.csv
% (written by the offline kernel and decimated to one row per 10 s).
%
% It is deliberately *not* part of smoke_simulink: it takes minutes, not
% seconds, so it belongs to the milestone check, not to the edit-run loop.

    root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
    addpath(fullfile(root, 'Matlab', 'bin'));
    addpath(fullfile(root, 'Matlab', 'tests'));

    p = inputParser;
    % 116 000 steps of a chaotic-ish nonlinear system: a 1-ULP difference per
    % step is amplified along the trajectory, so the honest gate is "same
    % physics", not bit-identity.  Measured: 8e-12.
    p.addParameter('RelTol', 1e-9, @(x) isnumeric(x) && isscalar(x));
    p.addParameter('KeepModel', false, @islogical);
    p.parse(varargin{:});
    opt = p.Results;

    dt = 0.1;
    decim = 100;                 % the golden file stores one row per 10 s
    goldenFile = fullfile(root, 'Matlab', 'tests', 'golden', 'mission_dt0p1.csv');
    raw = strsplit(fileread(goldenFile), newline);
    names = string(strsplit(raw{1}, ','));
    golden = readmatrix(goldenFile);

    stopTime = (size(golden, 1) - 1) * decim * dt;

    fprintf('\n=== SAD full mission in Simulink ===\n');
    fprintf('  stop time  : %g s (%d steps of %g s)\n', stopTime, round(stopTime/dt), dt);

    [Y, t, elapsed] = sad_run_block('sad_mission', '', [3 3 4 1], ...
                                    [1 3 3 4 3 1 1 1 1 1 3 12], ...
                                    stopTime, dt, opt.KeepModel);

    Ys = Y(1:decim:end, :);
    if size(Ys, 1) ~= size(golden, 1)
        error('sad:mission:rows', ...
              'decimated run has %d rows, golden has %d', size(Ys, 1), size(golden, 1));
    end

    d = abs(Ys - golden);
    scale = max(max(abs(golden), [], 1), 1);
    colRel = max(d ./ scale, [], 1);
    [rel, relCol] = max(colRel);
    [worst, col] = max(max(d, [], 1));

    fprintf('  wall time  : %.1f s (%.3f ms per step)\n', elapsed, 1000*elapsed/size(Y,1));
    fprintf('  samples    : %d, compared %d decimated rows\n', size(Y, 1), size(Ys, 1));
    fprintf('  worst diff : %s, %g absolute = %g relative\n', ...
            names(col), worst, worst / scale(col));
    fprintf('  worst rel  : %s, %g relative\n', names(relCol), rel);

    fuel = Y(end, 15);
    phase = Y(end, 16);
    fprintf('  final      : t = %.6f s, fuel = %.6f g, phase = %g\n', ...
            Y(end, 1), fuel * 1e3, phase);
    fprintf('  golden     : fuel = %.6f g, track max = %.6f deg, settle = %.2f/%.2f s\n', ...
            0.00043559411364522401 * 1e3, 0.88305240978629795, 2.0, 4.9);

    if rel > opt.RelTol
        error('sad:mission:mismatch', ...
              'full mission deviates from the golden trace by %g relative', rel);
    end
    if any(Y(:, 16) < 0)
        error('sad:mission:fault', 'the mission latched a fault (phase = -1)');
    end

    fprintf('PASS: the full mission runs in Simulink and matches the kernel.\n\n');
end
