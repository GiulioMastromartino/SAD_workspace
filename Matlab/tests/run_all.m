function run_all(varargin)
%RUN_ALL  Run every MATLAB-side gate, in dependency order.
%
%   run_all                    % ~2 minutes
%   run_all('Mission', true)   % also the full 11 600 s mission (P2 gate)
%
% Each gate is a function in this folder; the native gates (ABI, kernel, Python)
% are separate and much faster, see tests/run_everything.sh.
%
% A failure in one gate does not hide the others: every gate runs, the summary
% lists what passed and what did not, and the function throws at the end so
% `matlab -batch run_all` exits non-zero.

    p = inputParser;
    p.addParameter('Mission', false, @(x) islogical(x) || isnumeric(x));
    p.parse(varargin{:});

    root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
    addpath(fullfile(root, 'Matlab', 'bin'));
    addpath(fullfile(root, 'Matlab', 'lib'));
    addpath(fullfile(root, 'Matlab', 'tests'));

    gates = { ...
        'P2  S-function vs golden',   @smoke_simulink; ...
        'P3  masked library block',   @test_library; ...
        'P3  demo model, path, trace', @test_demo; ...
        'P5  Tier B blocks',          @test_tierb; ...
        'P6  Tier B loop == ACS',     @test_loop; ...
        'P6  binary codec loop',      @test_binary_loop; ...
        'P7  Monte-Carlo model',      @test_mc; ...
        'P4  failure modes',          @test_negative; ...
        'P4  SimState round trip',    @test_simstate; ...
        'P4  simulation modes',       @test_sim_modes};

    if p.Results.Mission
        gates(end + 1, :) = {'P2  full mission', @run_mission};
    end

    n = size(gates, 1);
    ok = false(n, 1);
    msg = cell(n, 1);

    t0 = tic;
    for i = 1:n
        try
            gates{i, 2}();
            ok(i) = true;
        catch err
            msg{i} = err.message;
        end
    end
    elapsed = toc(t0);

    fprintf('\n===================== summary =====================\n');
    for i = 1:n
        if ok(i)
            fprintf('  PASS  %-28s\n', gates{i, 1});
        else
            fprintf('  FAIL  %-28s\n', gates{i, 1});
        end
    end
    fprintf('  %d of %d gates passed in %.1f s\n', sum(ok), n, elapsed);
    fprintf('===================================================\n');

    if ~all(ok)
        for i = find(~ok)'
            fprintf(2, '\n--- %s ---\n%s\n', gates{i, 1}, msg{i});
        end
        error('sad:runAll:failed', '%d of %d gates failed', sum(~ok), n);
    end
end
