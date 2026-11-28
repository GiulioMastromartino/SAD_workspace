function report = qraukf_parity(varargin)
%QRAUKF_PARITY  Parity gate for the Simulink QRAUKF port.
%
%   qraukf_parity
%   qraukf_parity('Scenarios', {'imu_adapt'}, 'Verbose', true)
%   qraukf_parity('TolVec', 1e-8, 'TolMat', 1e-10, 'TolStep', 1e-13)
%
% Replays the C++ kernel's golden trace (golden/build_golden.sh) through the
% MATLAB port and compares, step by step:
%
%   part 10  qraukf_init             vs  <scenario>_init.csv
%   part  9  qraukf_step (composed)  vs  <scenario>_out.csv / _state.csv
%   part 11  qraukf_nees / _att      vs  the nees columns of _state.csv
%
% Parts 1-8 and 12-14 are exercised transitively by the composed step.
%
% WHAT IS GATED, AND WHY NOTHING MORE
% -----------------------------------
% Four groups, because one tolerance cannot serve them all:
%
%   exact   flags and counters.  A different 0/1 means different control flow,
%           so these must match bit for bit.
%   step1   the first step of every scenario, at 1e-13 relative.  With no
%           recursion upstream this is the "same arithmetic, different library"
%           claim: Eigen's chol/inverse/eig and MATLAB's differ only by
%           summation order.
%   vec     quaternion, bias, rate, R diagonal, NIS, innovations, nominal rate:
%           relative to the column scale over the scenario.  1e-8 covers the
%           recursive amplification of the library difference over 300 steps.
%   mat     P (6x6) and S (3x3): Frobenius-norm relative error per step.  The
%           off-diagonal entries live 7-9 orders below the diagonal, so a
%           per-entry test there measures rounding, not the port.
%   nees    quadratic forms against the true state: |d| <= tol*max(1,|ref|),
%           because a NEES is a ratio and is unbounded near a zero error.
%
% Returns a struct array, one row per scenario.

    here   = fileparts(mfilename('fullpath'));
    port   = fileparts(here);
    parts  = fullfile(port, 'parts');
    golden = fullfile(port, 'golden', 'out');

    p = inputParser;
    p.addParameter('TolVec',  1e-8,  @(x) isscalar(x) && x >= 0);
    p.addParameter('TolMat',  1e-10, @(x) isscalar(x) && x >= 0);
    p.addParameter('TolStep', 1e-13, @(x) isscalar(x) && x >= 0);
    p.addParameter('TolNees', 1e-7,  @(x) isscalar(x) && x >= 0);
    p.addParameter('Scenarios', {}, @(x) iscell(x) || isstring(x));
    p.addParameter('Verbose', true, @(x) islogical(x) || isnumeric(x));
    p.parse(varargin{:});
    opt = p.Results;

    addpath(parts);
    addpath(golden);       % generated <scenario>_params.m

    if ~exist(golden, 'dir') || isempty(dir(fullfile(golden, '*_params.m')))
        error('qraukf:parity:noGolden', ...
              'Golden trace missing. Run golden/build_golden.sh first.');
    end

    names = opt.Scenarios;
    if isempty(names)
        d = dir(fullfile(golden, '*_params.m'));
        names = cell(1, numel(d));
        for i = 1:numel(d)
            names{i} = regexprep(d(i).name, '_params\.m$', '');
        end
        names = sort(names);
    end

    if opt.Verbose
        fprintf('\n=== QRAUKF port parity gate ===\n');
        fprintf('    golden : %s\n', golden);
        fprintf('    tol    : step1 %.0e | vec %.0e | mat %.0e | nees %.0e\n', ...
                opt.TolStep, opt.TolVec, opt.TolMat, opt.TolNees);
    end

    report = struct('name', {}, 'steps', {}, 'step1', {}, 'vec', {}, ...
                    'mat', {}, 'nees', {}, 'ok', {});

    for i = 1:numel(names)
        report(end + 1) = run_scenario(names{i}, golden, opt); %#ok<AGROW>
    end

    ok = all([report.ok]);
    if opt.Verbose
        fprintf('\n%-17s %6s %10s %10s %10s %10s  %s\n', ...
                'scenario', 'steps', 'step1', 'vec', 'mat', 'nees', '');
        for i = 1:numel(report)
            r = report(i);
            fprintf('%-17s %6d %10.2e %10.2e %10.2e %10.2e  %s\n', ...
                    r.name, r.steps, r.step1, r.vec, r.mat, r.nees, ...
                    ternary(r.ok, 'PASS', 'FAIL'));
        end
        if ok
            fprintf(['\nPASS: the MATLAB port reproduces the C++ kernel.\n' ...
                     '      (step 1 to 1e-13; recursion to 1e-8 vector / ' ...
                     '1e-10 Frobenius)\n\n']);
        else
            fprintf(2, '\nFAIL: at least one scenario deviates.\n\n');
        end
    end
    if ~ok
        error('qraukf:parity:mismatch', ...
              'QRAUKF port deviates from the golden kernel trace');
    end
end

% ---------------------------------------------------------------------------
function out = ternary(c, a, b)
    if c, out = a; else, out = b; end
end

% ---------------------------------------------------------------------------
function r = run_scenario(name, golden, opt)
    p = feval([name '_params']);

    in    = readmatrix(fullfile(golden, [name '_in.csv']),    'NumHeaderLines', 1);
    refY  = readmatrix(fullfile(golden, [name '_out.csv']),   'NumHeaderLines', 1);
    refS  = readmatrix(fullfile(golden, [name '_state.csv']), 'NumHeaderLines', 1);
    refI  = readmatrix(fullfile(golden, [name '_init.csv']),  'NumHeaderLines', 1);
    truth = readmatrix(fullfile(golden, [name '_truth.csv']), 'NumHeaderLines', 1);

    n = size(in, 1);
    assert(size(refY, 1) == n && size(refS, 1) == n && size(truth, 1) == n, ...
           'qraukf:parity:length', '%s: trace lengths disagree', name);

    [iExactY, iVecY] = split_out();
    [iExactS, iVecS] = split_state();

    r.name = name;
    r.steps = n;
    r.ok = true;
    r.step1 = 0; r.vec = 0; r.mat = 0; r.nees = 0;

    % ---- part 10: init ----------------------------------------------------
    s = struct();
    [s, ~] = part10_init(make_input(in(1, :)), s, p, 'init');
    v0 = pack_state(s, -1, -1);
    r = compare_vec(r, 'init', v0(iVecS), refI(iVecS), opt.TolStep);
    r = compare_exact(r, 'init', v0(iExactS), refI(iExactS));
    r = compare_mat(r, 'init', s.P, reshape(refI(1, 11:91), 9, 9), opt.TolStep);

    % ---- parts 9 + 11: the step loop -------------------------------------
    gotY = zeros(n, numel(iVecY));
    gotS = zeros(n, numel(iVecS));
    for k = 1:n
        [y, s] = part9_orch(make_input(in(k, :)), s);
        vy = pack_output(y);
        [nees, nees_att] = part11_nees(s, truth(k, 1:4).', truth(k, 5:7).');
        vs = pack_state(s, nees, nees_att);

        gotY(k, :) = vy(iVecY);
        gotS(k, :) = vs(iVecS);

        r = compare_exact(r, sprintf('step %d out', k), vy(iExactY), refY(k, iExactY));
        r = compare_exact(r, sprintf('step %d state', k), vs(iExactS), refS(k, iExactS));
        r = compare_mat(r, sprintf('step %d S', k), y.S, reshape(refY(k, 28:36), 3, 3), opt.TolMat);
        r = compare_mat(r, sprintf('step %d P', k), s.P, reshape(refS(k, 11:91), 9, 9), opt.TolMat);

        if k == 1
            r = compare_vec(r, 'step1 out', gotY(1, :), refY(1, iVecY), opt.TolStep);
            r = compare_vec(r, 'step1 state', gotS(1, :), refS(1, iVecS), opt.TolStep);
        end

        d_nees = abs(nees - refS(k, 107)) / max(1, abs(refS(k, 107)));
        d_natt = abs(nees_att - refS(k, 108)) / max(1, abs(refS(k, 108)));
        if ~s.nees_valid
            % No posterior yet (or p.enabled = false): the kernel returns NaN,
            % and the generator writes the -1 sentinel for it.
            if refS(k, 106) ~= 0 || refS(k, 107) ~= -1
                r = fail(r, sprintf('step %d: no posterior, expected -1', k));
            end
        elseif any(~isfinite([nees, nees_att]))
            r = fail(r, sprintf('step %d NEES not finite', k));
        else
            r.nees = max([r.nees, d_nees, d_natt]);
            if max(d_nees, d_natt) > opt.TolNees
                r = fail(r, sprintf('step %d NEES d=%.3e (ref %.6g)', ...
                                    k, max(d_nees, d_natt), refS(k, 107)));
            end
        end
    end

    r.vec = max(r.vec, col_rel(gotY, refY(:, iVecY)));
    r.vec = max(r.vec, col_rel(gotS, refS(:, iVecS)));
    if r.vec > opt.TolVec
        r = fail(r, sprintf('vector fields deviate by %.3e', r.vec));
    end
end

% ---------------------------------------------------------------------------
function d = col_rel(got, ref)
% Largest error relative to the column scale of the reference.
    if isempty(got), d = 0; return; end
    sc = max(abs(ref), [], 1);
    sc(sc == 0) = 1;
    d = max(max(abs(got - ref) ./ sc));
    d = max(d, 0);
end

function r = compare_exact(r, where, got, ref)
    bad = got(:) ~= ref(:);
    if any(bad)
        j = find(bad, 1);
        r = fail(r, sprintf('%s: flag %d is %g, expected %g in %s', ...
                            where, j, got(j), ref(j), class(ref)));
    end
end

function r = compare_vec(r, where, got, ref, tol)
    if isempty(got), return; end
    sc = max(abs(ref(:)), [], 1);
    sc(sc == 0) = 1;
    d = max(abs(got(:) - ref(:)) ./ sc);
    r.step1 = max(r.step1, d);
    if d > tol
        [m, j] = max(abs(got(:) - ref(:)) ./ sc);
        r = fail(r, sprintf('%s: d=%.3e at %d (got %.17g ref %.17g)', ...
                            where, m, j, got(j), ref(j)));
    end
end

function r = compare_mat(r, where, got, ref, tol)
    nr = norm(ref, 'fro');
    if nr == 0, nr = 1; end
    d = norm(got - ref, 'fro') / nr;
    r.mat = max(r.mat, d);
    if d > tol
        r = fail(r, sprintf('%s: Frobenius rel error %.3e', where, d));
    end
end

function r = fail(r, msg)
    r.ok = false;
    fprintf(2, '    MISMATCH %s\n', msg);
end

% ---------------------------------------------------------------------------
% Column layouts.  Every trace column is in exactly one of the three groups.
function [iExact, iVec] = split_out()
    all  = 1:37;
    iExact = [14 15 16 17 18 19 21];   % updated rejected downweighted
                                       % coasting coast_steps jae_fault
                                       % innov_valid
    iVec = setdiff(all, iExact);       % q, bias, st_bias, omega, jae_beta,
                                       % innov, r_diag, S, nis
    iVec = setdiff(iVec, 28:36);       % S handled by compare_mat
end

function [iExact, iVec] = split_state()
    all = 1:108;
    iExact = [96 98 99 100 101 102 106]; % coast_steps last_downweighted
                                         % initialized counters nees_valid
    iVec = setdiff(all, iExact);
    iVec = setdiff(iVec, 11:91);       % P handled by compare_mat
    iVec = setdiff(iVec, [107 108]);   % NEES handled separately
end

% ---------------------------------------------------------------------------
function u = make_input(row)
    u.omega_meas          = row(2:4).';
    u.q_meas              = row(5:8).';
    u.q_valid             = logical(row(9));
    u.torque_cmd          = row(10:12).';
    u.dt                  = row(13);
    u.st_rate             = row(14);
    u.sun_dir_b           = row(15:17).';
    u.sun_exclusion_deg   = row(18);
    u.meas_sigma          = row(19);
    u.r_orbit_i           = row(20:22).';
    u.disturbance_enabled = logical(row(23));
end

function v = pack_output(y)
    v = [y.q_hat(:).', y.bias_hat(:).', y.st_bias_hat(:).', y.omega_hat(:).', ...
         y.updated, y.rejected, y.downweighted, y.coasting, ...
         y.coast_steps, y.jae_fault, y.jae_beta, ...
         y.innov_valid, y.innov(:).', y.r_diag(:).', ...
         reshape(y.S, 1, 9), y.nis];
end

function v = pack_state(s, nees, nees_att)
    v = [s.q(:).', s.bias(:).', s.st_bias(:).', reshape(s.P, 1, 81), ...
         s.r_diag(:).', s.q_factor, s.coast_steps, ...
         s.last_nis, s.last_downweighted, s.initialized, ...
         s.measurements_used, s.measurements_rejected, s.reject_streak, ...
         s.omega_nom(:).', s.nees_valid, nees, nees_att];
end
