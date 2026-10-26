function test_demo(varargin)
%TEST_DEMO  P3/P4 gate: the double-click experience.
%
%   test_demo
%
% The promise of examples/sad_demo.slx is that a user who never reads this
% repository can open it and press Run.  That needs two things that no other
% test covers:
%
%   1. opening the file puts Matlab/bin and Matlab/lib on the path by itself
%      (PreLoadFcn), starting from a session where neither is on the path;
%   2. the model that ships in examples/ really is the validated preset: its
%      results at t = 120 s match the kernel golden trace.
%
% The test removes the two folders from the path first, so the check is not
% vacuous when it runs inside run_all.

    root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
    bin = fullfile(root, 'Matlab', 'bin');
    lib = fullfile(root, 'Matlab', 'lib');
    file = fullfile(root, 'Matlab', 'examples', 'sad_demo.slx');

    if ~exist(file, 'file')
        error('sad:testDemo:missing', ...
              'examples/sad_demo.slx is missing. Run examples/make_demo.m first.');
    end

    fprintf('\n=== P3/P4: the demo model ===\n');

    rmpath_if_present(bin);
    rmpath_if_present(lib);

    open_system(file);        % the PreLoadFcn runs here
    cleanup = onCleanup(@() close_system('sad_demo', 0)); %#ok<NASGU>

    p = strsplit(path, pathsep);
    if ~any(strcmp(p, bin)) || ~any(strcmp(p, lib))
        error('sad:testDemo:path', ...
              'opening the demo did not add both folders to the path:\n  bin on path: %d\n  lib on path: %d', ...
              any(strcmp(p, bin)), any(strcmp(p, lib)));
    end

    out = sim('sad_demo');
    [~, outs] = sad_block_ports(root);
    w = cell2mat(outs(:, 2))';
    Y = zeros(numel(out.yout.time), sum(w));
    off = 0;
    for i = 1:numel(w)
        Y(:, off + (1:w(i))) = out.yout.signals(i).values;
        off = off + w(i);
    end

    if size(Y, 1) ~= 1201
        error('sad:testDemo:samples', ...
              'the demo produced %d samples for 120 s, expected 1201', size(Y, 1));
    end
    if abs(Y(end, 1) - 120) > 1e-9
        error('sad:testDemo:endTime', 'the demo ends at t = %g s, expected 120', Y(end, 1));
    end
    if Y(end, 16) ~= 2
        error('sad:testDemo:phase', 'the demo ends in phase %g, expected 2 (track)', ...
              Y(end, 16));
    end

    % Kernel golden trace, row t = 120 s (tests/golden/mission_dt0p1.csv).
    golden = struct('fuel', 0.00051219160896918991, 'att', 0.00031493555286051141);
    rel = @(a, b) abs(a - b) / max(abs(b), 1);
    if rel(Y(end, 15), golden.fuel) > 1e-9
        error('sad:testDemo:fuel', ...
              'fuel at 120 s is %.12g kg, golden says %.12g kg', Y(end, 15), golden.fuel);
    end
    if rel(Y(end, 18), golden.att) > 1e-9
        error('sad:testDemo:att', ...
              'attitude error at 120 s is %.12g deg, golden says %.12g deg', ...
              Y(end, 18), golden.att);
    end

    fprintf('    path      : bin and lib added by the model''s PreLoadFcn\n');
    fprintf('    run       : 1201 samples, t = 0..120 s, phase 0 -> 2\n');
    fprintf('    fuel      : %.9f g  (golden %.9f g)\n', ...
            Y(end, 15) * 1e3, golden.fuel * 1e3);
    fprintf('    att err   : %.6f deg  (golden %.6f deg)\n', Y(end, 18), golden.att);
    fprintf('\nPASS: double-click, press Run, get the validated mission.\n\n');
end

% ---------------------------------------------------------------------------
function rmpath_if_present(dirPath)
    p = strsplit(path, pathsep);
    if any(strcmp(p, dirPath))
        rmpath(dirPath);
    end
end
