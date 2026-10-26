function out = run_mc(varargin)
%RUN_MC  Monte-Carlo campaign on examples/sad_mc_loop.slx.
%
%   out = run_mc                       % 50 runs, the preset envelopes, seed 42
%   out = run_mc('Runs', 50, 'Seed', 42)
%   out = run_mc('FileName', 'other.slx')
%
% Every run is a full mission simulation of the Tier B loop, started from a
% different point of the dispersion ensemble:
%
%   * the initial orbital state (r0, v0) comes from the sad_dispersion
%     helper, i.e. the *same* law the batch uses: a white Gaussian with
%     sigma = envelope/3, truncated at 3 sigma, so the envelope is the
%     3-sigma value and no draw ever leaves it.  There is one
%     implementation (cpp/simulation/sad_dispersion.cpp), so the Simulink
%     campaign and the batch campaign are the same ensemble.
%   * the attitude and the body rate (q0, w0) come from the same draw.
%
% The contract keeps the dispersion out of the block -- the block takes
% explicit initial conditions -- so the driver sets them per run.
%
% The report holds, per run: the radius error (the REQ-001 box), the pointing
% error, the propellant, the settle times and the phase reached.
%
% The 50-run campaign is the *headline* number, but the per-run initial
% conditions are also written to a MAT file, so a run can be replayed exactly
% (see 'SaveFile').

    root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
    p = inputParser;
    p.addParameter('Runs', 50, @(x) isnumeric(x) && isscalar(x) && x > 0);
    p.addParameter('Seed', 42, @(x) isnumeric(x) && isscalar(x));
    % The mission horizon: the settle budget plus two orbital periods.  The
    % radius requirement is stated over the track phase, so a shorter run
    % would not test it (the radius error oscillates over the orbit).
    p.addParameter('StopTime', 11880.6836, ...
                   @(x) isnumeric(x) && isscalar(x) && x > 0);
    p.addParameter('EnvelopeR', 700, @(x) isnumeric(x) && isscalar(x));   % [m]
    p.addParameter('EnvelopeV', 0.35, @(x) isnumeric(x) && isscalar(x));  % [m/s]
    % The nominal spacecraft properties: the ones the batch disperses.
    p.addParameter('Mass', 8, @(x) isnumeric(x) && isscalar(x) && x > 0); % [kg]
    p.addParameter('IX', 8/12*(0.2^2 + 0.3^2), @(x) isnumeric(x) && isscalar(x));
    p.addParameter('IY', 8/12*(0.1^2 + 0.3^2), @(x) isnumeric(x) && isscalar(x));
    p.addParameter('IZ', 8/12*(0.1^2 + 0.2^2), @(x) isnumeric(x) && isscalar(x));
    p.addParameter('Tmax', 0.5*ones(1, 12), @(x) isnumeric(x) && numel(x) == 12);
    p.addParameter('StSigma', 1e-4, @(x) isnumeric(x) && isscalar(x));   % [rad]
    p.addParameter('FileName', fullfile(root, 'Matlab', 'examples', 'sad_mc_loop.slx'), ...
                   @(x) ischar(x) || isstring(x));
    p.addParameter('SaveFile', fullfile(root, 'Matlab', 'examples', 'mc_results.mat'), ...
                   @(x) ischar(x) || isstring(x));
    p.addParameter('Verbose', true, @(x) islogical(x) || isnumeric(x));
    p.parse(varargin{:});
    o = p.Results;

    if ~exist(o.FileName, 'file')
        error('sad:mc:missing', ...
              'The model is missing. Run examples/make_mc_loop.m first.');
    end

    addpath(fullfile(root, 'Matlab', 'bin'));
    addpath(fullfile(root, 'Matlab', 'lib'));

    [~, mdl] = fileparts(o.FileName);
    load_system(o.FileName);
    cleanup = onCleanup(@() close_system(mdl, 0)); %#ok<NASGU>

    % A fixed-step discrete solver at the block's sample time, and the outputs
    % saved: the same settings the other model gates use.
    set_param(mdl, 'SolverType', 'Fixed-step', ...
                   'Solver', 'FixedStepDiscrete', ...
                   'FixedStep', '0.1', ...
                   'SaveOutput', 'on', ...
                   'SaveFormat', 'StructureWithTime', ...
                   'ReturnWorkspaceOutputs', 'on');

    plant     = [mdl '/SAD Plant'];
    thruster  = [mdl '/SAD Thruster Set'];
    tracker   = [mdl '/SAD Star Tracker'];

    n = o.Runs;
    rad_err   = zeros(1, n);      % max |r| - R_orbit over the track phase [m]
    cone_deg  = zeros(1, n);      % the final sun cone angle [deg]
    fuel_kg   = zeros(1, n);      % the propellant spent [kg]
    detumble  = zeros(1, n);      % the detumble settle time [s]
    slew      = zeros(1, n);      % the slew settle time [s]
    reached   = false(1, n);      % the track phase was reached
    failed    = false(1, n);      % the run latched a fault (phase < 0)

    ic = struct('r0', {}, 'v0', {}, 'q0', {}, 'w0', {});

    t0 = tic;
    for k = 1:n
        d = sad_dispersion(o.Seed, k - 1, o.EnvelopeR, o.EnvelopeV);
        % The whole dispersed initial condition, exactly as the batch draws it:
        % the injection state, the attitude, and the spacecraft properties.
        set_param(plant, 'r0', mat2str(d.r0, 17));
        set_param(plant, 'v0', mat2str(d.v0, 17));
        set_param(plant, 'q0', mat2str(d.q0, 17));
        set_param(plant, 'w0', mat2str(d.w0, 17));
        set_param(plant, 'mass', num2str(o.Mass * d.mass_mult, 17));
        I = diag([o.IX, o.IY, o.IZ]) * diag(d.inertia_mult);
        set_param(plant, 'inertia', mat2str(I, 17));
        % The thruster limits and the tracker noise: same draw, same order.
        tmax0 = o.Tmax;
        tmax = tmax0;
        for i = 1:numel(tmax0)
            tmax(i) = tmax0(i) * d.tmax_mult(i);
        end
        set_param(thruster, 'thr_tmax', mat2str(tmax, 17));
        set_param(tracker, 'st_sigma', num2str(o.StSigma * d.st_sigma_mult, 17));
        set_param(tracker, 'seed', num2str(o.Seed + (k - 1), 17));

        simOut = sim(mdl, 'StopTime', num2str(o.StopTime));
        Y = mc_signals(simOut);

        ic(k).r0 = d.r0;
        ic(k).v0 = d.v0;
        ic(k).q0 = d.q0;
        ic(k).w0 = d.w0;

        % The radius error: |r| - R_orbit, over the track phase only, which
        % is where REQ-001 is stated.
        t    = Y.t;
        r    = Y.r;
        ph   = Y.phase;
        R    = 6978137;
        rad  = sqrt(sum(r.^2, 2)) - R;
        track = ph >= 2;
        if any(track)
            rad_err(k) = max(abs(rad(track)));
        else
            rad_err(k) = max(abs(rad));
        end

        % The pointing error: the angle between body +X and the sun.
        q = Y.q; sun = Y.sun_n;
        qx = q(:,1); qy = q(:,2); qz = q(:,3); qw = q(:,4);
        bx = [1 - 2*(qy.^2 + qz.^2), 2*(qx.*qy + qw.*qz), 2*(qx.*qz - qw.*qy)];
        cone = acos(max(-1, min(1, sum(bx .* sun, 2)))) * 180/pi;
        cone_deg(k) = cone(end);

        fuel_kg(k)  = Y.fuel_kg(end);
        reached(k)  = (Y.phase(end) >= 2);
        failed(k)   = any(Y.phase < 0);
        detumble(k) = mc_settle_time(t, ph, 1);
        slew(k)     = mc_settle_time(t, ph, 2);
    end
    wall = toc(t0);

    out = struct();
    out.runs       = n;
    out.seed       = o.Seed;
    out.envelope_r = o.EnvelopeR;
    out.envelope_v = o.EnvelopeV;
    out.wall_s     = wall;
    out.rad_err_m  = rad_err;
    out.cone_deg   = cone_deg;
    out.fuel_kg    = fuel_kg;
    out.detumble_s = detumble;
    out.slew_s     = slew;
    out.reached    = reached;
    out.failed     = failed;
    out.ic         = ic;

    % The summary the requirement is stated against.
    out.rad_max_km = max(rad_err) / 1000;
    out.violations  = sum(rad_err > 5000);
    out.fuel_max_g  = max(fuel_kg) * 1e3;

    if o.Verbose
        fprintf('\nMonte-Carlo campaign: %d runs, seed %d, %.1f s wall\n', ...
                n, o.Seed, wall);
        fprintf('  radius error   : mean %.4f km  max %.4f km  (limit 5 km)\n', ...
                mean(rad_err) / 1000, out.rad_max_km);
        fprintf('  violations     : %d / %d\n', out.violations, n);
        fprintf('  pointing error : mean %.4f deg  max %.4f\n', ...
                mean(cone_deg), max(cone_deg));
        fprintf('  propellant     : mean %.4f g    max %.4f\n', ...
                mean(fuel_kg) * 1e3, out.fuel_max_g);
        fprintf('  reached track  : %d/%d   faults: %d\n', ...
                sum(reached), n, sum(failed));
        fprintf('  detumble       : mean %.3f s    slew: mean %.3f s\n', ...
                mean(detumble), mean(slew));
    end

    if ~isempty(o.SaveFile)
        save(o.SaveFile, 'out');
        if o.Verbose
            fprintf('  saved          : %s\n', o.SaveFile);
        end
    end
end

% ---------------------------------------------------------------------------
function Y = mc_signals(simOut)
% The model's outputs, as named matrices.  The block's own names are the
% keys, so a change of the output order cannot silently mislabel a column.
    Y = struct();
    for i = 1:numel(simOut.yout.signals)
        sig = simOut.yout.signals(i);
        nm  = sig.blockName;
        nm  = nm(strfind(nm, '/') + 1 : end);
        Y.(nm) = sig.values;
    end
    if ~isfield(Y, 'phase')
        error('sad:mc:noOutput', 'the model produced no phase output.');
    end
    Y.t = simOut.yout.time;
end

% ---------------------------------------------------------------------------
function ts = mc_settle_time(t, ph, target)
% The first time the mission is in phase `target` (1 = slew, 2 = track).
    idx = find(ph >= target, 1);
    if isempty(idx)
        ts = NaN;
    else
        ts = t(idx);
    end
end
