function r = qraukf_speed(name, varargin)
%QRAUKF_SPEED  Wall-clock cost per step: the parts, the .slx, the C++ kernel.
%
%   qraukf_speed                       % imu_adapt
%   qraukf_speed('actuator_fixed')
%
% Three numbers for the same work (one filter step on the same recorded
% trajectory), so they can be compared directly:
%
%   parts   parts/part9_orch.m called in a loop, interpreted  -- what the
%           MATLAB Function block runs, without any Simulink machinery
%   model   qraukf_port.slx simulated, measured as the marginal cost of n extra
%           steps (two run lengths, so compile/setup is subtracted)
%   cpp     the real kernel, from golden/out/kernel_bench.csv
%           (golden/build_golden.sh with BENCH=1)
%
% This is a sanity measurement, not a gate: wall-clock numbers depend on the
% machine, and interpreting MATLAB means the numbers only settle once the JIT is
% warm, so both paths are measured in steady state (a warm-up pass of the same
% length precedes every timed pass).  The parity gates decide correctness.

    here   = fileparts(mfilename('fullpath'));
    port   = fileparts(here);
    parts  = fullfile(port, 'parts');
    golden = fullfile(port, 'golden', 'out');
    mdl    = 'qraukf_port';
    addpath(here); addpath(parts); addpath(golden);

    if nargin < 1 || isempty(name), name = 'imu_adapt'; end

    p = inputParser;
    p.addParameter('Repeat', 1, @(x) isscalar(x) && x >= 1);
    p.parse(varargin{:});
    opt = p.Results;

    par = feval([name '_params']);
    if ~isfield(par, 'rate_source'), par.rate_source = 0; end
    in  = readmatrix(fullfile(golden, [name '_in.csv']), 'NumHeaderLines', 1);
    n   = size(in, 1);
    dt  = in(1, 13);

    % ---- parts, interpreted -------------------------------------------------
    u = unpack_rows(in(:, 2:23));
    per_parts = time_parts(u, par, n, opt.Repeat);

    % ---- the model ---------------------------------------------------------
    per_model = time_model(port, mdl, u, n, dt, name, opt.Repeat);

    % ---- the C++ kernel ----------------------------------------------------
    cpp = read_cpp(golden, name);

    fprintf('\n%-14s  %d steps @ dt = %g s\n', name, n, dt);
    fprintf('  parts (interpreted)  %10.2f us/step\n', per_parts);
    fprintf('  model (sim)          %10.2f us/step\n', per_model);
    if isnan(cpp)
        fprintf('  cpp kernel           %10s   (run: BENCH=1 golden/build_golden.sh)\n', '-');
        fprintf('  model / parts        %10.1fx\n', per_model / per_parts);
    else
        fprintf('  cpp kernel           %10.2f us/step\n', cpp);
        fprintf('  model / cpp          %10.1fx\n', per_model / cpp);
        fprintf('  parts / cpp          %10.1fx\n', per_parts / cpp);
    end

    r.name = name;
    r.steps = n;
    r.us_parts = per_parts;
    r.us_model = per_model;
    r.us_cpp = cpp;
end

% ---------------------------------------------------------------------------
function per = time_parts(u, par, n, repeat)
    % Interpreting MATLAB means measuring the JIT's steady state: the first
    % loop over part9_orch is several times slower than every later one, so one
    % untimed warm-up pass of the same length precedes the timed pass, and the
    % timed pass is exactly what gets reported.
    [s0, ~] = part10_init(u(1), struct(), par, 'init');
    s = s0;
    m = max(n * repeat, 2000);
    for k = 1:m
        [~, s] = part9_orch(u(1 + mod(k - 1, n)), s);   % warm up, untimed
    end
    t0 = tic;
    for k = 1:m
        [~, s] = part9_orch(u(1 + mod(k - 1, n)), s);
    end
    per = toc(t0) / m * 1e6;
end

% ---------------------------------------------------------------------------
function per = time_model(port, mdl, u, n, dt, name, repeat)
    slx = fullfile(port, [mdl '.slx']);
    if exist(slx, 'file') ~= 2 || ~bdIsLoaded(mdl)
        build_qraukf_model('Dt', dt, 'Params', feval([name '_params']), ...
                           'Save', true);
    end
    par = feval([name '_params']);
    if ~isfield(par, 'rate_source'), par.rate_source = 0; end
    s0 = Simulink.Parameter(qraukf_initial_state(par, dt));
    s0.DataType = 'Bus: QraUkfState';
    assignin('base', 'qraukf_s0', s0);
    set_param(mdl, 'FixedStep', num2str(dt));

    % A dataset must exist before the first sim, because ExternalInput already
    % points at it in the saved model.
    c = max(n * repeat, 2000);
    prepare(mdl, u, 10 * c, dt);           % untimed: input prepared once
    set_param(mdl, 'LoadExternalInput', 'on', 'ExternalInput', 'qraukf_in');
    sim_to(mdl, c, dt);                    % compile + warm up, discarded

    % Two run lengths an order of magnitude apart, both warm: the slope is the
    % per-step cost, and the ~0.2 s that a sim() call costs regardless of length
    % cancels out.  (A one-step baseline is too short to resolve it.)
    t1 = best_of(@() sim_to(mdl, c, dt), 2);
    t2 = best_of(@() sim_to(mdl, 10 * c, dt), 2);
    per = (t2 - t1) / (9 * c) * 1e6;
    if ~isfinite(per) || per <= 0, per = t2 / (10 * c) * 1e6; end
    set_param(mdl, 'StopTime', '0');
end

% ---------------------------------------------------------------------------
function t = best_of(fn, n)
    t = Inf;
    for k = 1:n
        t0 = tic; fn(); t = min(t, toc(t0));
    end
end

% ---------------------------------------------------------------------------
function sim_to(mdl, count, dt)
    set_param(mdl, 'StopTime', num2str((count - 1) * dt));
    sim(mdl);
end

% ---------------------------------------------------------------------------
function prepare(mdl, u, count, dt)
    % The recorded trajectory repeated as needed: the cost per step is what
    % matters here, not the trajectory's content.
    n = numel(u);
    idx = 1 + mod((0:count - 1).', n);
    rows = zeros(count, 22);
    for k = 1:count
        r = idx(k);
        rows(k, :) = [u(r).omega_meas.', u(r).q_meas.', double(u(r).q_valid), ...
                      u(r).torque_cmd.', u(r).dt, u(r).st_rate, ...
                      u(r).sun_dir_b.', u(r).sun_exclusion_deg, ...
                      u(r).meas_sigma, u(r).r_orbit_i.', ...
                      double(u(r).disturbance_enabled)];
    end
    ts = timeseries(rows, (0:count - 1).' * dt);
    ds = Simulink.SimulationData.Dataset;
    ds = ds.addElement(ts, 'u_raw');
    assignin('base', 'qraukf_in', ds);
    set_param(mdl, 'StopTime', '0');
end

% ---------------------------------------------------------------------------
function u = unpack_rows(rows)
    n = size(rows, 1);
    u = repmat(make_u(rows(1, :)), n, 1);
    for k = 2:n
        u(k) = make_u(rows(k, :));
    end
end

function u = make_u(r)
    % Same mapping as matlab/qraukf_unpack.m (the model's U_UNPACK block).
    u.omega_meas          = [r(1); r(2); r(3)];
    u.q_meas              = [r(4); r(5); r(6); r(7)];
    u.q_valid             = r(8) ~= 0;
    u.torque_cmd          = [r(9); r(10); r(11)];
    u.dt                  = r(12);
    u.st_rate             = r(13);
    u.sun_dir_b           = [r(14); r(15); r(16)];
    u.sun_exclusion_deg   = r(17);
    u.meas_sigma          = r(18);
    u.r_orbit_i           = [r(19); r(20); r(21)];
    u.disturbance_enabled = r(22) ~= 0;
end

function us = read_cpp(golden, name)
    us = NaN;
    f = fullfile(golden, 'kernel_bench.csv');
    if exist(f, 'file') ~= 2, return; end
    t = readtable(f, 'TextType', 'string');
    hit = t.scenario == name;
    if any(hit), us = t.us_per_step(find(hit, 1)); end
end
