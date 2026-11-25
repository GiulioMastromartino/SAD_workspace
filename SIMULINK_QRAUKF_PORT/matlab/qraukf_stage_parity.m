function qraukf_stage_parity(stage, varargin)
%QRAUKF_STAGE_PARITY  Replay every golden scenario through a staged model.
%
%   qraukf_stage_parity(1)
%
% Same gate as qraukf_model_parity_all, but the model name is
% qraukf_port_stage<N>, so stages can be checked without overwriting the
% known-good qraukf_port.slx baseline.

    p = inputParser;
    p.addRequired('stage', @(x) isscalar(x) && x >= 1);
    p.addParameter('TolVec', 1e-8, @(x) isscalar(x));
    p.addParameter('TolMat', 1e-10, @(x) isscalar(x));
    p.addParameter('Cases', {}, @(x) iscell(x) || isempty(x));
    p.parse(stage, varargin{:});
    opt = p.Results;

    here  = fileparts(mfilename('fullpath'));
    port  = fileparts(here);
    parts = fullfile(port, 'parts');
    gold  = fullfile(port, 'golden', 'out');
    mdl   = sprintf('qraukf_port_stage%d', stage);

    addpath(parts);
    addpath(gold);

    cases = {'imu_adapt', 'actuator_fixed', 'hybrid_gated', 'reject_storm', ...
             'disturbance_ff', 'jae_open', 'disabled', 'tight_gate', 'huber_band'};
    if ~isempty(opt.Cases)
        cases = opt.Cases;
    end

    fprintf('\n=== stage %d parity gate (%s) ===\n', stage, mdl);
    allok = true;

    for k = 1:numel(cases)
        name = cases{k};
        try
            r = run_one(mdl, name, gold, opt);
            allok = allok && r.ok;
        catch e
            fprintf(2, '%-16s ERROR %s\n', name, e.message);
            allok = false;
        end
    end

    if allok
        fprintf('PASS: stage %d reproduces every golden trace.\n', stage);
    else
        fprintf(2, 'FAIL: stage %d deviates.\n', stage);
    end
end

% ---------------------------------------------------------------------------
function r = run_one(mdl, name, gold, opt)
    qraukf_buses();

    par = feval([name '_params']);
    if ~isfield(par, 'rate_source'), par.rate_source = 0; end
    % The UkfWeights constants read qraukf_par.<field> from the base workspace,
    % so the scenario's tuning struct must be published before every run.
    assignin('base', 'qraukf_par', par);

    in   = readmatrix(fullfile(gold, [name '_in.csv']),    'NumHeaderLines', 1);
    refY = readmatrix(fullfile(gold, [name '_out.csv']),   'NumHeaderLines', 1);
    refS = readmatrix(fullfile(gold, [name '_state.csv']), 'NumHeaderLines', 1);
    n    = size(in, 1);
    dt   = in(1, 13);

    if ~bdIsLoaded(mdl)
        load_system(fullfile(fileparts(fileparts(mfilename('fullpath'))), [mdl '.slx']));
    end

    s0 = Simulink.Parameter(qraukf_initial_state(par, dt));
    s0.DataType = 'Bus: QraUkfState';
    assignin('base', 'qraukf_s0', s0);

    ts = timeseries(in(:, 2:23), (0:n-1).' * dt);
    ds = Simulink.SimulationData.Dataset;
    ds = ds.addElement(ts, 'u_raw');
    assignin('base', 'qraukf_in', ds);

    set_param(mdl, 'LoadExternalInput', 'on', 'ExternalInput', 'qraukf_in', ...
                   'FixedStep', num2str(dt), 'StopTime', num2str((n - 1) * dt));

    out = sim(mdl);

    yv = trace_to_samples(out.yout.getElement(1).Values, n);
    sv = trace_to_samples(out.yout.getElement(2).Values, n);

    yMat = zeros(n, 34);
    sMat = zeros(n, 60);
    for k = 1:n
        yMat(k, :) = pack_output(yv(k));
        sMat(k, :) = pack_state(sv(k));
    end

    [iExactY, iVecY] = split_out();
    [iExactS, iVecS] = split_state();

    r.name = name;
    r.ok   = true;
    r.vec  = max(col_rel(yMat(:, iVecY), refY(:, iVecY)), ...
                 col_rel(sMat(:, iVecS), refS(:, iVecS)));

    gotY = yMat(:, iExactY);
    refY2 = refY(:, iExactY);
    gotS = sMat(:, iExactS);
    refS2 = refS(:, iExactS);
    bad = [gotY(:) ~= refY2(:); gotS(:) ~= refS2(:)];
    if any(bad)
        r.ok = false;
        fprintf(2, '  %s: %d exact-flag mismatches\n', name, sum(bad));
    end

    r.mat = 0;
    for k = 1:n
        r.mat = max(r.mat, frob(reshape(yMat(k, 25:33), 3, 3), ...
                                reshape(refY(k, 25:33), 3, 3)));
        r.mat = max(r.mat, frob(reshape(sMat(k, 8:43), 6, 6), ...
                                reshape(refS(k, 8:43), 6, 6)));
    end

    if r.vec > opt.TolVec, r.ok = false; end
    if r.mat > opt.TolMat, r.ok = false; end

    fprintf('%-16s %4d steps  vec %.2e  mat %.2e  %s\n', ...
            name, n, r.vec, r.mat, ternary(r.ok, 'PASS', 'FAIL'));
end

% ---------------------------------------------------------------------------
function sa = trace_to_samples(v, n)
    leaves = {};
    f = fieldnames(v);
    for i = 1:numel(f)
        if isa(v.(f{i}), 'timeseries')
            leaves{end+1} = f{i}; %#ok<AGROW>
        end
    end
    tmpl = struct();
    for i = 1:numel(leaves), tmpl.(leaves{i}) = []; end
    sa = repmat(tmpl, n, 1);
    for i = 1:numel(leaves)
        d = v.(leaves{i}).Data;
        per = numel(d) / n;
        if ndims(d) > 2
            d = reshape(d, per, n).';
        elseif size(d, 1) == n
            d = reshape(d, n, per);
        elseif size(d, 2) == n
            d = reshape(d.', n, per);
        end
        for k = 1:n
            sa(k).(leaves{i}) = d(k, :).';
        end
    end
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

function out = ternary(c, a, b)
    if c, out = a; else, out = b; end
end

function [iExact, iVec] = split_out()
    iExact = [11 12 13 14 15 16 18];
    iVec = setdiff(1:34, [iExact, 25:33]);
end

function [iExact, iVec] = split_state()
    iExact = [48 50 51 52 53 54 58];
    iVec = setdiff(1:60, [iExact, 8:43, 59 60]);
end

function v = pack_output(y)
    v = [y.q_hat(:).', y.bias_hat(:).', y.omega_hat(:).', ...
         y.updated, y.rejected, y.downweighted, y.coasting, ...
         y.coast_steps, y.jae_fault, y.jae_beta, ...
         y.innov_valid, y.innov(:).', y.r_diag(:).', ...
         reshape(y.S, 1, 9), y.nis];
end

function v = pack_state(s)
    v = [s.q(:).', s.bias(:).', reshape(s.P, 1, 36), ...
         s.r_diag(:).', s.q_factor, s.coast_steps, ...
         s.last_nis, s.last_downweighted, s.initialized, ...
         s.measurements_used, s.measurements_rejected, s.reject_streak, ...
         s.omega_nom(:).', s.nees_valid, -1, -1];
end