function r = qraukf_model_parity(name, varargin)
%QRAUKF_MODEL_PARITY  Run qraukf_port.slx against one golden scenario.
%
%   qraukf_model_parity('imu_adapt')
%   qraukf_model_parity('imu_adapt', 'Rebuild', true)
%
% Builds (or reuses) the model, feeds the scenario's recorded trace row by row
% into the numeric u_raw inport (U_UNPACK builds the QraUkfInput bus inside the
% diagram), simulates, and compares the y outport with
% golden/out/<name>_out.csv and the s_next outport (the state *after* the step)
% with _state.csv.
%
% This is the gate the part tests cannot provide: it proves the *wiring* -- input
% bus, MATLAB Function block, Unit Delay state loop, logged output buses --
% reproduces the same trace as the block-level harness (qraukf_parity.m).
%
% Returns r with .ok, the two deviation measures .vec/.mat, and the traces
% .yMat/.sMat beside the golden .refY/.refS for post-mortem inspection.
% 'NoFail' returns a failing r instead of throwing, for diagnostic scripts.

    p = inputParser;
    p.addParameter('Rebuild', false, @(x) islogical(x) || isnumeric(x));
    p.addParameter('TolVec', 1e-8, @(x) isscalar(x));
    p.addParameter('TolMat', 1e-10, @(x) isscalar(x));
    p.addParameter('NoFail', false, @(x) islogical(x) || isnumeric(x));
    p.parse(varargin{:});
    opt = p.Results;

    here   = fileparts(mfilename('fullpath'));
    port   = fileparts(here);
    parts  = fullfile(port, 'parts');
    golden = fullfile(port, 'golden', 'out');
    mdl    = 'qraukf_port';

    addpath(parts);
    addpath(golden);

    par = feval([name '_params']);
    if ~isfield(par, 'rate_source'), par.rate_source = 0; end

    in    = readmatrix(fullfile(golden, [name '_in.csv']),    'NumHeaderLines', 1);
    refY  = readmatrix(fullfile(golden, [name '_out.csv']),   'NumHeaderLines', 1);
    refS  = readmatrix(fullfile(golden, [name '_state.csv']), 'NumHeaderLines', 1);
    n     = size(in, 1);
    dt    = in(1, 13);

    slx = fullfile(port, [mdl '.slx']);
    if opt.Rebuild || ~exist(slx, 'file') || ~bdIsLoaded(mdl)
        build_qraukf_model('Dt', dt, 'Params', par, 'Save', true);
    else
        qraukf_buses();
        assignin('base', 'qraukf_par', par);
        load_system(slx);   % full path: the harness does not add the port folder
        set_param(mdl, 'FixedStep', num2str(dt), 'StopTime', '0');
    end

    % The state the filter starts from is scenario-dependent (q0, the initial
    % covariances, the whole tuning struct travel inside the state bus), so it is
    % re-created here for every run.  That is what lets one built model replay
    % all nine traces instead of one model per scenario.
    s0 = Simulink.Parameter(qraukf_initial_state(par, dt));
    s0.DataType = 'Bus: QraUkfState';
    assignin('base', 'qraukf_s0', s0);

    % ---- the trace as a plain numeric external input ----------------------
    % The model boundary is a [1 22] row (the golden CSV without its step
    % index); U_UNPACK assembles the QraUkfInput bus inside the diagram.  A
    % bus-typed root Inport cannot be fed from the workspace in this release.
    % A Dataset of one timeseries is the unambiguous way to hand a matrix
    % signal to a root Inport; the legacy "structure with time" layout rejects
    % the [n 1 22] shape a [1 22] port would need.
    ts = timeseries(in(:, 2:23), (0:n-1).' * dt);
    ds = Simulink.SimulationData.Dataset;
    ds = ds.addElement(ts, 'u_raw');
    assignin('base', 'qraukf_in', ds);

    set_param(mdl, 'LoadExternalInput', 'on', 'ExternalInput', 'qraukf_in');
    set_param(mdl, 'StopTime', num2str((n - 1) * dt));

    out = sim(mdl);
    % Dataset logging of a bus outport stores one timeseries per bus element, so
    % rebuild a per-sample struct array from the leaves before packing.  Element
    % names come from the port block, so address them by index.
    yv = trace_to_samples(out.yout.getElement(1).Values, n);
    sv = trace_to_samples(out.yout.getElement(2).Values, n);
    if ~isfield(yv, 'q_hat')
        error('qraukf:model:outorder', ...
              'outport 1 does not carry the QraUkfOutput bus');
    end

    % ---- compare ---------------------------------------------------------
    yMat = zeros(n, 37);
    sMat = zeros(n, 108);
    for k = 1:n
        yMat(k, :) = pack_output(yv(k));
        sMat(k, :) = pack_state(sv(k));
    end

    r.name = name;
    r.steps = n;
    r.vec = 0; r.mat = 0; r.ok = true;
    % the traces, for inspection / post-mortem scripts
    r.yMat = yMat; r.sMat = sMat; r.refY = refY; r.refS = refS;

    % everything except S/P (matrices) and the flags (must be exact)
    [iExactY, iVecY] = split_out();
    [iExactS, iVecS] = split_state();

    r = cmp_exact(r, yMat(:, iExactY), refY(:, iExactY), 'y flags');
    r = cmp_exact(r, sMat(:, iExactS), refS(:, iExactS), 's flags');
    r.vec = max(r.vec, col_rel(yMat(:, iVecY), refY(:, iVecY)));
    r.vec = max(r.vec, col_rel(sMat(:, iVecS), refS(:, iVecS)));

    for k = 1:n
        S = reshape(yMat(k, 28:36), 3, 3);
        P = reshape(sMat(k, 11:91), 9, 9);
        r.mat = max(r.mat, frob(S, reshape(refY(k, 28:36), 3, 3)));
        r.mat = max(r.mat, frob(P, reshape(refS(k, 11:91), 9, 9)));
    end

    if r.vec > opt.TolVec
        r.ok = false;
        fprintf(2, '  vector fields deviate by %.3e\n', r.vec);
    end
    if r.mat > opt.TolMat
        r.ok = false;
        fprintf(2, '  covariance blocks deviate by %.3e (Frobenius)\n', r.mat);
    end

    fprintf('\n%-14s %4d steps  vec %.2e  mat %.2e  %s\n', ...
            name, n, r.vec, r.mat, ternary(r.ok, 'PASS', 'FAIL'));
    if ~r.ok && ~opt.NoFail
        error('qraukf:model:mismatch', 'model deviates from the golden trace');
    end
end

% ---------------------------------------------------------------------------
function sa = trace_to_samples(v, n)
%TRACE_TO_SAMPLES  Bus logged as struct-of-timeseries -> n-by-1 struct array.
%
%   Dataset logging stores a bus signal as a struct whose fields are
%   timeseries.  The comparison code wants one struct per sample, so unstack
%   the leaves.  Nested buses (state.params) are skipped: the harness compares
%   the algorithmic fields, and the tuning struct is identical by construction.
    if ~isstruct(v) || ~isfield(v, 'q_hat')
        f = fieldnames(v);
        if ~any(cellfun(@(c) isa(v.(c), 'timeseries'), f))
            error('qraukf:model:logformat', ...
                  'unexpected Dataset logging layout (fields: %s)', ...
                  strjoin(f, ', '));
        end
    end
    leaves = {};
    f = fieldnames(v);
    for i = 1:numel(f)
        if isa(v.(f{i}), 'timeseries')
            leaves{end+1} = f{i}; %#ok<AGROW>
        end
    end
    tmpl = struct();
    for i = 1:numel(leaves)
        tmpl.(leaves{i}) = [];
    end
    sa = repmat(tmpl, n, 1);
    for i = 1:numel(leaves)
        % Dataset logging keeps each sample of a [p 1] or [p q] bus element as
        % one column/row of the timeseries Data, so the sample axis is whichever
        % dimension equals the number of samples.
        d = v.(leaves{i}).Data;
        per = numel(d) / n;
        if per ~= round(per) || per < 1
            error('qraukf:model:samples', ...
                  'signal %s has %d values, golden has %d samples', ...
                  leaves{i}, numel(d), n);
        end
        if ndims(d) > 2
            % [p 1 n]: the sample axis is the last one
            d = reshape(d, per, n).';
        elseif size(d, 1) == n
            d = reshape(d, n, per);
        elseif size(d, 2) == n
            d = reshape(d.', n, per);
        else
            error('qraukf:model:samples', ...
                  'signal %s is %s; cannot find %d samples', ...
                  leaves{i}, mat2str(size(d)), n);
        end
        for k = 1:n
            sa(k).(leaves{i}) = d(k, :).';
        end
    end
end

% ---------------------------------------------------------------------------
function out = ternary(c, a, b)
    if c, out = a; else, out = b; end
end

function d = col_rel(got, ref)
    sc = max(abs(ref), [], 1);
    sc(sc == 0) = 1;
    d = max(max(abs(got - ref) ./ sc));
    if isempty(d), d = 0; end
end

function d = frob(got, ref)
    nr = norm(ref, 'fro');
    if nr == 0, nr = 1; end
    d = norm(got - ref, 'fro') / nr;
end

function r = cmp_exact(r, got, ref, where)
    bad = got(:) ~= ref(:);
    if any(bad)
        j = find(bad, 1);
        r.ok = false;
        fprintf(2, '  %s: mismatch at %d (%.17g vs %.17g)\n', ...
                where, j, got(j), ref(j));
    end
end

function [iExact, iVec] = split_out()
    iExact = [14 15 16 17 18 19 21];
    iVec = setdiff(1:37, [iExact, 28:36]);
end

function [iExact, iVec] = split_state()
    iExact = [96 98 99 100 101 102 106];
    iVec = setdiff(1:108, [iExact, 11:91, 107 108]);
end

% ---------------------------------------------------------------------------
function v = pack_output(y)
    v = [y.q_hat(:).', y.bias_hat(:).', y.st_bias_hat(:).', y.omega_hat(:).', ...
         y.updated, y.rejected, y.downweighted, y.coasting, ...
         y.coast_steps, y.jae_fault, y.jae_beta, ...
         y.innov_valid, y.innov(:).', y.r_diag(:).', ...
         reshape(y.S, 1, 9), y.nis];
end

function v = pack_state(s)
    v = [s.q(:).', s.bias(:).', s.st_bias(:).', reshape(s.P, 1, 81), ...
         s.r_diag(:).', s.q_factor, s.coast_steps, ...
         s.last_nis, s.last_downweighted, s.initialized, ...
         s.measurements_used, s.measurements_rejected, s.reject_streak, ...
         s.omega_nom(:).', s.nees_valid, -1, -1];
end
