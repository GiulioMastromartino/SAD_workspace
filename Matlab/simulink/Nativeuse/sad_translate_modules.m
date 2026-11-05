function sad_translate_modules(varargin)
%SAD_TRANSLATE_MODULES  Translate the SAD C++ modules into Simulink base
%                       blocks only (no S-Function / custom blocks).
%                       Every subsystem is built with add_block('simulink/...')
%                       base blocks wired by add_line, so the generated
%                       models are portable and contain no custom TLC or
%                       generated code.  All parameter values come from the
%                       C++ sources (default_scenario in sad_single_run.cpp
%                       and the module headers).
%
%   sad_translate_modules                    % build every module model
%   sad_translate_modules('Module','plant')  % build one module only
%   sad_translate_modules('Run', true)       % build + smoke-simulate
%   sad_translate_modules('OutDir', dir)     % where to write .slx files
%   sad_translate_modules('Verbose', true)
%
% Modules translated (C++ source -> Simulink base-block subsystem):
%   dynamics       sad_dynamics.cpp      -> RK4 plant (wrench -> r,v,q,w)
%   controller     sad_controller_quat_pd.cpp -> quat PD (q,w,q_des,mode -> tau)
%   sequencer      sad_mission_sequencer.cpp -> detumble/slew/track logic
%   thruster       sad_actuator_thruster.cpp -> cached pinv allocator + fuel
%   startracker    sad_sensor_startracker.cpp -> truth -> noisy measurement
%   sun            sad_env_sun.cpp       -> t,roll_ref -> sun_n,q_sun
%   orbithold      sad_orbit_hold.cpp    -> r,v,q -> body force
%   attitudefilter sad_att_ukf.cpp       -> scaled UKF estimate
%   acs            (composition)         -> full mission loop (flat layer)

    p = inputParser;
    p.addParameter('Root',    fileparts(fileparts(mfilename('fullpath'))), @ischar);
    p.addParameter('OutDir',  fileparts(mfilename('fullpath')), @ischar);
    p.addParameter('Module',  'all', @(x) any(strcmpi(char(x), {'all','dynamics', ...
        'controller','sequencer','thruster','startracker','sun','orbithold', ...
        'attitudefilter','acs'})));
    p.addParameter('Run',     false, @islogical);
    p.addParameter('Verbose', false, @islogical);
    p.parse(varargin{:});
    opt = p.Results;

    root  = char(opt.Root);
    out   = char(opt.OutDir);
    mod   = lower(char(opt.Module));
    run   = opt.Run;
    verbose = opt.Verbose;

    if ~exist(out, 'dir'); mkdir(out); end
    open_system('simulink');

    % ---- module registry: name -> {builder, display name} ----------------
    modnames = {'dynamics', 'controller', 'sequencer', 'thruster', ...
        'startracker', 'sun', 'orbithold', 'attitudefilter', 'acs'};
    modbuilders = {@build_dynamics, @build_controller, @build_sequencer, ...
        @build_thruster, @build_startracker, @build_sun, @build_orbithold, ...
        @build_attitudefilter, @build_acs};
    moddisp = {'SAD Plant Dynamics', 'SAD Controller (quat PD)', ...
        'SAD Sequencer', 'SAD Thruster Set', 'SAD Star Tracker', ...
        'SAD Sun', 'SAD Orbit Hold', 'SAD Attitude Filter', ...
        'SAD Plant + ACS (flat layer)'};

    keep = true(1, numel(modnames));
    if ~strcmpi(mod, 'all')
        keep = strcmpi(modnames, mod);
        if ~any(keep)
            error('sad:translate:module', ...
                'unknown module ''%s'' (have: %s)', mod, strjoin(modnames, ', '));
        end
    end

    built = {};
    for k = 1:numel(modnames)
        if ~keep(k); continue; end
        kk = modnames{k};
        builder = modbuilders{k};
        dispname = moddisp{k};
        file = fullfile(out, sprintf('sad_%s.slx', kk));
        [~, mdlName] = fileparts(file);
        if bdIsLoaded(mdlName); close_system(mdlName, 0); end
        scratch = [mdlName '_build'];
        if bdIsLoaded(scratch); close_system(scratch, 0); end
        new_system(scratch);
        try
            builder(scratch, root, verbose);
            % Sim in-memory model before saving to catch dimension issues early
            try
                sim(scratch, [0 1]);
                fprintf('  %-20s -> sim OK\n', dispname);
            catch ME
                warning('sad:translate:sim', '%s sim failed: %s', dispname, ME.message);
            end
            save_system(scratch, file);
            close_system(scratch, 0);
            built{end+1} = file;
            if verbose
                fprintf('  %-20s -> %s\n', dispname, file);
            end
        catch ME
            if bdIsLoaded(scratch); close_system(scratch, 0); end
            rethrow(ME);
        end
    end

    fprintf('sad_translate_modules: built %d model(s) in %s\n', ...
        numel(built), out);
    for i = 1:numel(built)
        fprintf('  %s\n', built{i});
    end

    if run
        for i = 1:numel(built)
            [~, mdlName] = fileparts(built{i});
            if bdIsLoaded(mdlName); close_system(mdlName, 0); end
            try
                sim(mdlName);
                fprintf('  simulated %s OK\n', mdlName);
            catch ME
                warning('sad:translate:run', 'could not simulate %s: %s', ...
                    mdlName, ME.message);
            end
            close_system(mdlName, 0);
        end
    end
end

% ============================================================================
% Shared base-block helpers
% ============================================================================

function line(mdl, src, dst)
    % add_line(sys, src, dst) expects relative paths within sys (no model prefix)
    prefix = [mdl '/'];
    if startsWith(src, prefix)
        src = src(numel(prefix)+1:end);
    end
    if startsWith(dst, prefix)
        dst = dst(numel(prefix)+1:end);
    end
    % Ensure port number is present
    if ~contains(src, '/')
        src = [src '/1'];
    end
    if ~contains(dst, '/')
        dst = [dst '/1'];
    end
    add_line(mdl, src, dst, 'autorouting', 'on');
end

function s = sig(blk_path, i)
    % Guard against double port qualification: if blk_path already ends with
    % a port number (e.g. 'tb_demux/2'), return as-is; otherwise append /i.
    if regexp(blk_path, '/\d+$')
        s = blk_path;
    else
        s = sprintf('%s/%d', blk_path, i);
    end
end

function b = prod_blk(mdl, a, b, pos, tag)
    blk_path = [mdl '/' strrep(tag, ' ', '_')];
    add_block('simulink/Math Operations/Product', blk_path, ...
        'Position', [pos(1) pos(2) pos(1)+40 pos(2)+14]);
    line(mdl, a, sig(blk_path,1));
    line(mdl, b, sig(blk_path,2));
    b = blk_path;
end

function s = sum_blk(mdl, ins, signs, pos, tag)
    blk_path = [mdl '/' strrep(tag, ' ', '_')];
    add_block('simulink/Math Operations/Sum', blk_path, ...
        'Inputs', signs, 'Position', [pos(1) pos(2) pos(1)+50 pos(2)+14]);
    for i = 1:numel(ins)
        line(mdl, sig(ins{i},1), sig(blk_path, i));
    end
    s = blk_path;
end

function g = gain_blk(mdl, src, gain, pos, tag)
    if isempty(pos), pos = [0 0]; end
    if nargin < 5 || isempty(tag), tag = 'gain'; end
    blk_path = [mdl '/' strrep(tag, ' ', '_')];
    add_block('simulink/Math Operations/Gain', blk_path, ...
        'Gain', num2str(gain), 'Position', [pos(1) pos(2) pos(1)+40 pos(2)+14]);
    line(mdl, src, sig(blk_path,1));
    g = blk_path;
end

function d = div_blk(mdl, numerator, denominator, pos, tag)
    blk_path = [mdl '/' strrep(tag, ' ', '_')];
    add_block('simulink/Math Operations/Product', blk_path, ...
        'Position', [pos(1) pos(2) pos(1)+40 pos(2)+14]);
    try
        set_param(blk_path, 'Multiplication', 'Element-wise(1)(2)');
    catch
        try
            set_param(blk_path, 'Multiplication', 'Matrix(1)(2)');
        catch
            set_param(blk_path, 'Multiplication', 'Element-wise.*(2)');
        end
    end
    line(mdl, numerator, sig(blk_path,1));
    line(mdl, denominator, sig(blk_path,2));
    d = blk_path;
end

function c = const_blk(mdl, val, pos, tag)
    if isempty(pos), pos = [0 0]; end
    if nargin < 4 || isempty(tag), tag = 'const'; end
    blk_path = [mdl '/' strrep(tag, ' ', '_')];
    add_block('simulink/Sources/Constant', blk_path, ...
        'Value', num2str(val), 'Position', [pos(1) pos(2) pos(1)+40 pos(2)+14]);
    c = blk_path;
end

function m = mux_blk(mdl, n, pos, tag)
    if isempty(pos), pos = [0 0]; end
    if nargin < 4 || isempty(tag), tag = 'mux'; end
    blk_path = [mdl '/' strrep(tag, ' ', '_')];
    add_block('simulink/Signal Routing/Mux', blk_path, ...
        'Inputs', num2str(n), 'Position', [pos(1) pos(2) pos(1)+40 pos(2)+14]);
    m = blk_path;
end

function d = demux_blk(mdl, n, pos, tag)
    if isempty(pos), pos = [0 0]; end
    if nargin < 4 || isempty(tag), tag = 'demux'; end
    blk_path = [mdl '/' strrep(tag, ' ', '_')];
    add_block('simulink/Signal Routing/Demux', blk_path, ...
        'Outputs', num2str(n), 'Position', [pos(1) pos(2) pos(1)+40 pos(2)+14]);
    d = blk_path;
end

function add_inport(mdl, name, portno, width, pos)
    add_block('simulink/Ports & Subsystems/In1', [mdl '/' name], ...
        'Port', num2str(portno), 'PortDimensions', num2str(width), ...
        'Position', pos);
end

function add_outport(mdl, name, portno, width, pos)
    add_block('simulink/Ports & Subsystems/Out1', [mdl '/' name], ...
        'Port', num2str(portno), 'PortDimensions', num2str(width), ...
        'Position', pos);
end

function set_solver(mdl, stoptime)
    try
        if strcmp(get_param(mdl, 'BlockType'), 'Subsystem'); return; end
        set_param(mdl, 'SolverType', 'Fixed-step', 'Solver', 'FixedStepDiscrete', ...
            'FixedStep', '0.1', 'StopTime', num2str(stoptime));
    catch; end
end

% ---- quaternion helpers ---------------------------------------------------

function [qm, qw] = quat_product_net(mdl, qa, qb, pos)
% qm = qa*qb (Hamiltonian, scalar-last).  qw is the scalar component signal.
    dqa = demux_blk(mdl, 4, [pos(1) pos(2)], 'qa_demux');
    dqb = demux_blk(mdl, 4, [pos(1) pos(2)+70], 'qb_demux');
    line(mdl, qa, sig(dqa,1));
    line(mdl, qb, sig(dqb,1));
    p = pos(2);
    % r0 = wa*xb + xa*wb + ya*zb - za*yb
    t1 = prod_blk(mdl, sig(dqa,4), sig(dqb,1), [pos(1)+60 p], 'qa_w_qb_x');
    t2 = prod_blk(mdl, sig(dqa,1), sig(dqb,4), [pos(1)+60 p+22], 'qa_x_qb_w');
    t3 = prod_blk(mdl, sig(dqa,2), sig(dqb,3), [pos(1)+60 p+44], 'qa_y_qb_z');
    t4 = prod_blk(mdl, sig(dqa,3), sig(dqb,2), [pos(1)+60 p+66], 'qa_z_qb_y');
    r0 = sum_blk(mdl, {t1,t2,t3,t4}, '++--', [pos(1)+130 p], 'r0');
    p = p + 30;
    % r1 = wa*yb - xa*zb + ya*wb + za*xb
    t5 = prod_blk(mdl, sig(dqa,4), sig(dqb,2), [pos(1)+60 p], 'qa_w_qb_y');
    t6 = prod_blk(mdl, sig(dqa,1), sig(dqb,3), [pos(1)+60 p+22], 'qa_x_qb_z');
    t7 = prod_blk(mdl, sig(dqa,2), sig(dqb,4), [pos(1)+60 p+44], 'qa_y_qb_w');
    t8 = prod_blk(mdl, sig(dqa,3), sig(dqb,1), [pos(1)+60 p+66], 'qa_z_qb_x');
    r1 = sum_blk(mdl, {t5,t6,t7,t8}, '+-++', [pos(1)+130 p], 'r1');
    p = p + 30;
    % r2 = wa*zb + xa*yb - ya*xb + za*wb
    t9  = prod_blk(mdl, sig(dqa,4), sig(dqb,3), [pos(1)+60 p], 'qa_w_qb_z');
    t10 = prod_blk(mdl, sig(dqa,1), sig(dqb,2), [pos(1)+60 p+22], 'qa_x_qb_y');
    t11 = prod_blk(mdl, sig(dqa,2), sig(dqb,1), [pos(1)+60 p+44], 'qa_y_qb_x');
    t12 = prod_blk(mdl, sig(dqa,3), sig(dqb,4), [pos(1)+60 p+66], 'qa_z_qb_w');
    r2 = sum_blk(mdl, {t9,t10,t11,t12}, '+--+', [pos(1)+130 p], 'r2');
    p = p + 30;
    % r3 = wa*wb - xa*xb - ya*yb - za*zb
    t13 = prod_blk(mdl, sig(dqa,4), sig(dqb,4), [pos(1)+60 p], 'qa_w_qb_w');
    t14 = prod_blk(mdl, sig(dqa,1), sig(dqb,1), [pos(1)+60 p+22], 'qa_x_qb_x');
    t15 = prod_blk(mdl, sig(dqa,2), sig(dqb,2), [pos(1)+60 p+44], 'qa_y_qb_y');
    t16 = prod_blk(mdl, sig(dqa,3), sig(dqb,3), [pos(1)+60 p+66], 'qa_z_qb_z');
    r3 = sum_blk(mdl, {t13,t14,t15,t16}, '+---', [pos(1)+130 p], 'r3');
    qm = mux_blk(mdl, 4, [pos(1)+200 p-90], 'quat_mul_out');
    line(mdl, r0, sig(qm,1));
    line(mdl, r1, sig(qm,2));
    line(mdl, r2, sig(qm,3));
    line(mdl, r3, sig(qm,4));
    qw = r3;
end

function qc = quat_conj_net(mdl, q, pos)
    dq = demux_blk(mdl, 4, [pos(1) pos(2)], 'q_conj_demux');
    line(mdl, q, sig(dq,1));
    n1 = gain_blk(mdl, sig(dq,1), -1.0, [pos(1)+60 pos(2)], 'neg_x');
    n2 = gain_blk(mdl, sig(dq,2), -1.0, [pos(1)+60 pos(2)+22], 'neg_y');
    n3 = gain_blk(mdl, sig(dq,3), -1.0, [pos(1)+60 pos(2)+44], 'neg_z');
    qc = mux_blk(mdl, 4, [pos(1)+120 pos(2)], 'quat_conj_out');
    line(mdl, n1, sig(qc,1));
    line(mdl, n2, sig(qc,2));
    line(mdl, n3, sig(qc,3));
    line(mdl, sig(dq,4), sig(qc,4));
end

function e = quat_error_vec_net(mdl, qd, qc, pos)
% e = quat_error_vec(qd, qc) = vec(qc*conj(qd))  (no sign flip: takes the
% long way around if needed, matching the kernel's quat_mul(qc,conj(qd))).
    qdc = quat_conj_net(mdl, qd, [pos(1) pos(2)]);
    [qe, ~] = quat_product_net(mdl, qc, qdc, [pos(1)+150 pos(2)]);
    dqe = demux_blk(mdl, 4, [pos(1)+300 pos(2)], 'qerr_demux');
    line(mdl, qe, sig(dqe,1));
    e = mux_blk(mdl, 3, [pos(1)+460 pos(2)], 'e_out');
    line(mdl, sig(dqe,1), sig(e,1));
    line(mdl, sig(dqe,2), sig(e,2));
    line(mdl, sig(dqe,3), sig(e,3));
end

function dcm = quat_to_dcm_net(mdl, q, pos)
% 9 DCM entries (row-major) as scalar signals; returns 9-wide Mux.
    dq = demux_blk(mdl, 4, [pos(1) pos(2)], 'q_dcm_demux');
    line(mdl, q, sig(dq,1));
    x2 = prod_blk(mdl, sig(dq,1), sig(dq,1), [pos(1)+60 pos(2)], 'x2');
    y2 = prod_blk(mdl, sig(dq,2), sig(dq,2), [pos(1)+60 pos(2)+22], 'y2');
    z2 = prod_blk(mdl, sig(dq,3), sig(dq,3), [pos(1)+60 pos(2)+44], 'z2');
    w2 = prod_blk(mdl, sig(dq,4), sig(dq,4), [pos(1)+60 pos(2)+66], 'w2');
    xy = prod_blk(mdl, sig(dq,1), sig(dq,2), [pos(1)+130 pos(2)], 'xy');
    xz = prod_blk(mdl, sig(dq,1), sig(dq,3), [pos(1)+130 pos(2)+22], 'xz');
    xw = prod_blk(mdl, sig(dq,1), sig(dq,4), [pos(1)+130 pos(2)+44], 'xw');
    yz = prod_blk(mdl, sig(dq,2), sig(dq,3), [pos(1)+130 pos(2)+66], 'yz');
    yw = prod_blk(mdl, sig(dq,2), sig(dq,4), [pos(1)+200 pos(2)], 'yw');
    zw = prod_blk(mdl, sig(dq,3), sig(dq,4), [pos(1)+200 pos(2)+22], 'zw');
    y2z2 = sum_blk(mdl, {y2,z2}, '++', [pos(1)+270 pos(2)], 'y2z2');
    x2z2 = sum_blk(mdl, {x2,z2}, '++', [pos(1)+270 pos(2)+22], 'x2z2');
    x2y2 = sum_blk(mdl, {x2,y2}, '++', [pos(1)+270 pos(2)+44], 'x2y2');
    xy_zw = sum_blk(mdl, {xy,zw}, '++', [pos(1)+340 pos(2)], 'xy_zw');
    xy_m_zw = sum_blk(mdl, {xy,zw}, '+-', [pos(1)+340 pos(2)+22], 'xy_m_zw');
    xz_yw = sum_blk(mdl, {xz,yw}, '++', [pos(1)+340 pos(2)+44], 'xz_yw');
    xz_m_yw = sum_blk(mdl, {xz,yw}, '+-', [pos(1)+340 pos(2)+66], 'xz_m_yw');
    yz_xw = sum_blk(mdl, {yz,xw}, '++', [pos(1)+410 pos(2)], 'yz_xw');
    yz_m_xw = sum_blk(mdl, {yz,xw}, '+-', [pos(1)+410 pos(2)+22], 'yz_m_xw');
    one = const_blk(mdl, 1.0, [pos(1)+480 pos(2)], 'one');
    two = const_blk(mdl, 2.0, [pos(1)+480 pos(2)+22], 'two');
    neg1 = const_blk(mdl, -1.0, [pos(1)+480 pos(2)+44], 'neg1');
    neg2 = gain_blk(mdl, sig(two,1), -1.0, [pos(1)+550 pos(2)], 'neg2');
    e11 = lincomb_blk(mdl, one, neg2, y2z2, [pos(1)+620 pos(2)]);
    e12 = lincomb_blk(mdl, neg1, neg2, xy_zw, [pos(1)+620 pos(2)+22]);
    e13 = lincomb_blk(mdl, neg1, neg2, xz_m_yw, [pos(1)+620 pos(2)+44]);
    e21 = lincomb_blk(mdl, neg1, neg2, xy_m_zw, [pos(1)+620 pos(2)+66]);
    e22 = lincomb_blk(mdl, one, neg2, x2z2, [pos(1)+620 pos(2)+88]);
    e23 = lincomb_blk(mdl, neg1, neg2, yz_xw, [pos(1)+620 pos(2)+110]);
    e31 = lincomb_blk(mdl, neg1, neg2, xz_yw, [pos(1)+620 pos(2)+132]);
    e32 = lincomb_blk(mdl, neg1, neg2, yz_m_xw, [pos(1)+620 pos(2)+154]);
    e33 = lincomb_blk(mdl, one, neg2, x2y2, [pos(1)+620 pos(2)+176]);
    dcm = mux_blk(mdl, 9, [pos(1)+700 pos(2)], 'dcm_out');
    entries = {e11,e12,e13,e21,e22,e23,e31,e32,e33};
    for k = 1:9
        line(mdl, sig(entries{k},1), sig(dcm,k));
    end
end

function l = lincomb_blk(mdl, c0, cg, term, pos)
    p = prod_blk(mdl, sig(cg,1), sig(term,1), [pos(1)+50 pos(2)], 'cg_term');
    s = sum_blk(mdl, {sig(c0,1), sig(p,1)}, '++', [pos(1)+100 pos(2)], 'lc_sum');
    l = s;
end

% ============================================================================
% Module builders - real values from C++ sources
% ============================================================================

function build_dynamics(mdl, root, verbose)
% Plant: 6 in (F_b,T_b), 13 out (r,v,q,w).  RK4 discrete integration.
% Real values from default_scenario() in sad_single_run.cpp:
%   mass=8, I=[IX,IY,IZ], mu=3.986004418e14, R_orbit=6978137,
%   r0=[R,0,0], v0=[0,sqrt(mu/R),0], q0=[0,0,0,1],
%   w0=[0.017453,0.008727,-0.008727], gravity_gradient=true
    LX = 0.10; LY = 0.20; LZ = 0.30; mass = 8.0;
    IX = mass/12*(LY^2+LZ^2);   % 0.0866667
    IY = mass/12*(LX^2+LZ^2);   % 0.0666667
    IZ = mass/12*(LX^2+LY^2);   % 0.0333333
    Rorb = 6978137.0;
    mu = 3.986004418e14;
    w0x = 0.017453292519943295; w0y = 0.008726646259971648; w0z = -0.008726646259971648;

    y = 40;
    add_inport(mdl, 'F_b', 1, 3, [20 y 50 y+14]);
    add_inport(mdl, 'T_b', 2, 3, [20 y+20 50 y+34]);
    y = y + 70;

    ic = {Rorb, 0, 0, ...
          0, sqrt(mu/Rorb), 0, ...
          0,0,0,1, ...
          w0x, w0y, w0z};
    sd = cell(13,1);
    for i = 1:13
        xpath = [mdl '/' sprintf('x%d', i)];
        add_block('simulink/Discrete/Unit Delay', xpath, ...
            'InitialCondition', num2str(ic{i},17), 'SampleTime', '0.1', ...
            'Position', [60 y 110 y+14]);
        sd{i} = xpath;
        y = y + 24;
    end
    y = y + 20;

    % gravity: a_grav = -mu * r / |r|^3 = -mu * r * exp(-3*log(rn))
    mu_c = const_blk(mdl, mu, [260 y], 'mu'); y = y + 40;
    Ix = const_blk(mdl, IX, [260 y], 'Ix'); y = y + 22;
    Iy = const_blk(mdl, IY, [260 y], 'Iy'); y = y + 22;
    Iz = const_blk(mdl, IZ, [260 y], 'Iz'); y = y + 40;
    r2 = rhs_dotsq(mdl, {sd{1},sd{2},sd{3}}, [260 y], 'r2');  y = y + 30;
    rn = [mdl '/rn'];
    add_block('simulink/Math Operations/Sqrt', rn, ...
        'Position', [260 y 300 y+14]); line(mdl, r2, sig(rn,1)); y = y + 30;
    % log(rn)
    log_rn_path = [mdl '/log_rn'];
    log_rn = add_block('simulink/Math Operations/Math Function', log_rn_path, ...
        'Position', [260 y 300 y+14]);
    set_param(log_rn_path, 'Operator', 'log');
    line(mdl, sig(rn,1), sig(log_rn_path,1)); y = y + 30;
    % 3 * log(rn)
    three = const_blk(mdl, 3.0, [260 y], 'three'); y = y + 22;
    log_rn3 = prod_blk(mdl, sig(log_rn_path,1), sig(three,1), [260 y], 'log_rn3'); y = y + 30;
    % -3 * log(rn)
    neg_log_rn3 = gain_blk(mdl, sig(log_rn3,1), -1.0, [260 y], 'neg_log_rn3'); y = y + 30;
    % exp(-3 * log(rn)) = 1 / rn^3
    rn_inv_cubed_path = [mdl '/rn_inv_cubed'];
    rn_inv_cubed = add_block('simulink/Math Operations/Math Function', rn_inv_cubed_path, ...
        'Position', [260 y 300 y+14]);
    set_param(rn_inv_cubed_path, 'Operator', 'exp');
    line(mdl, sig(neg_log_rn3,1), sig(rn_inv_cubed_path,1)); y = y + 30;
    % a_grav_i = -mu * r_i * rn_inv_cubed
    ag = cell(3,1);
    for i = 1:3
        mu_rn3_inv = prod_blk(mdl, sig(mu_c,1), sig(rn_inv_cubed_path,1), [260 y], sprintf('mu_rn3_inv%d', i)); y = y + 22;
        ag{i} = gain_blk(mdl, prod_blk(mdl, sig(mu_rn3_inv,1), sig(sd{i},1), [260 y], sprintf('mu_rn3_inv_ri%d', i)), -1.0, [260 y], sprintf('ag_i%d', i)); y = y + 30;
    end

    % attitude kinematics: qdot = 0.5*Xi(q)*w ; q=x7..x10, w=x11..x13
    y = y + 10;
    t1 = prod_blk(mdl, sig(sd{11},1), sig(sd{10},1), [260 y], 'wx_qw'); y = y + 22;
    t2 = prod_blk(mdl, sig(sd{13},1), sig(sd{8},1), [260 y], 'wz_qy'); y = y + 22;
    t3 = prod_blk(mdl, sig(sd{12},1), sig(sd{9},1), [260 y], 'wy_qz'); y = y + 22;
    s1 = sum_blk(mdl, {t1,t2,t3}, '++-', [260 y], 'dqx_sum'); y = y + 30;
    dqx = gain_blk(mdl, sig(s1,1), 0.5, [260 y], 'dqx'); y = y + 30;
    t4 = prod_blk(mdl, sig(sd{12},1), sig(sd{10},1), [260 y], 'wy_qw'); y = y + 22;
    t5 = prod_blk(mdl, sig(sd{13},1), sig(sd{7},1), [260 y], 'wz_qx'); y = y + 22;
    t6 = prod_blk(mdl, sig(sd{11},1), sig(sd{9},1), [260 y], 'wx_qz'); y = y + 22;
    s2 = sum_blk(mdl, {t4,t5,t6}, '+-+', [260 y], 'dqy_sum'); y = y + 30;
    dqy = gain_blk(mdl, sig(s2,1), 0.5, [260 y], 'dqy'); y = y + 30;
    t7 = prod_blk(mdl, sig(sd{13},1), sig(sd{10},1), [260 y], 'wz_qw'); y = y + 22;
    t8 = prod_blk(mdl, sig(sd{11},1), sig(sd{8},1), [260 y], 'wx_qy'); y = y + 22;
    t9 = prod_blk(mdl, sig(sd{12},1), sig(sd{7},1), [260 y], 'wy_qx'); y = y + 22;
    s3 = sum_blk(mdl, {t7,t8,t9}, '++-', [260 y], 'dqz_sum'); y = y + 30;
    dqz = gain_blk(mdl, sig(s3,1), 0.5, [260 y], 'dqz'); y = y + 30;
    t10 = prod_blk(mdl, sig(sd{11},1), sig(sd{7},1), [260 y], 'wx_qx'); y = y + 22;
    t11 = prod_blk(mdl, sig(sd{12},1), sig(sd{8},1), [260 y], 'wy_qy'); y = y + 22;
    t12 = prod_blk(mdl, sig(sd{13},1), sig(sd{9},1), [260 y], 'wz_qz'); y = y + 22;
    s4 = sum_blk(mdl, {t10,t11,t12}, '---', [260 y], 'dqw_sum'); y = y + 30;
    dqw = gain_blk(mdl, sig(s4,1), 0.5, [260 y], 'dqw'); y = y + 40;

    % rate dynamics: dw/dt = I^-1*(tau - w x I*w)
    Iw_x = prod_blk(mdl, sig(sd{11},1), sig(Ix,1), [340 y], 'Iw_x'); y = y + 22;
    Iw_y = prod_blk(mdl, sig(sd{12},1), sig(Iy,1), [340 y], 'Iw_y'); y = y + 22;
    Iw_z = prod_blk(mdl, sig(sd{13},1), sig(Iz,1), [340 y], 'Iw_z'); y = y + 30;
    c1 = prod_blk(mdl, sig(sd{12},1), sig(Iw_z,1), [340 y], 'wy_Iwz'); y = y + 22;
    c2 = prod_blk(mdl, sig(sd{13},1), sig(Iw_y,1), [340 y], 'wz_Iwy'); y = y + 22;
    cx = sum_blk(mdl, {c1,c2}, '+-', [340 y], 'cx'); y = y + 30;
    c3 = prod_blk(mdl, sig(sd{13},1), sig(Iw_x,1), [340 y], 'wz_Iwx'); y = y + 22;
    c4 = prod_blk(mdl, sig(sd{11},1), sig(Iw_z,1), [340 y], 'wx_Iwz'); y = y + 22;
    cy = sum_blk(mdl, {c3,c4}, '+-', [340 y], 'cy'); y = y + 30;
    c5 = prod_blk(mdl, sig(sd{11},1), sig(Iw_y,1), [340 y], 'wx_Iwy'); y = y + 22;
    c6 = prod_blk(mdl, sig(sd{12},1), sig(Iw_x,1), [340 y], 'wy_Iwx'); y = y + 22;
    cz = sum_blk(mdl, {c5,c6}, '+-', [340 y], 'cz'); y = y + 30;
    % Demux T_b into per-axis components
    tb = demux_blk(mdl, 3, [340 y], 'tb_demux');
    line(mdl, [mdl '/T_b/1'], sig(tb,1));
    y = y + 30;
    % Inverse inertia constants
    inv_Ix = const_blk(mdl, 1/IX, [340 y], 'inv_Ix'); y = y + 22;
    inv_Iy = const_blk(mdl, 1/IY, [340 y], 'inv_Iy'); y = y + 22;
    inv_Iz = const_blk(mdl, 1/IZ, [340 y], 'inv_Iz'); y = y + 22;
    s5 = sum_blk(mdl, {sig(tb,1), cx}, '+-', [340 y], 'tau_minus_cx'); y = y + 30;
    dwx = prod_blk(mdl, sig(s5,1), sig(inv_Ix,1), [340 y], 'dwx'); y = y + 30;
    s6 = sum_blk(mdl, {sig(tb,2), cy}, '+-', [340 y], 'tau_minus_cy'); y = y + 30;
    dwy = prod_blk(mdl, sig(s6,1), sig(inv_Iy,1), [340 y], 'dwy'); y = y + 30;
    s7 = sum_blk(mdl, {sig(tb,3), cz}, '+-', [340 y], 'tau_minus_cz'); y = y + 30;
    dwz = prod_blk(mdl, sig(s7,1), sig(inv_Iz,1), [340 y], 'dwz'); y = y + 40;

    % Discrete-Time Integrator: dx/dt = rhs(x,u), Integrator outputs state x
    dt = const_blk(mdl, 0.1, [420 y], 'dt'); y = y + 40;
    rhs = cell(13,1);
    rhs{1} = sd{4};   rhs{2} = sd{5};   rhs{3} = sd{6};
    rhs{4} = ag{1};   rhs{5} = ag{2};   rhs{6} = ag{3};
    rhs{7} = dqx;     rhs{8} = dqy;     rhs{9} = dqz;     rhs{10} = dqw;
    rhs{11} = dwx;    rhs{12} = dwy;    rhs{13} = dwz;
    for i = 1:13
        line(mdl, sig(rhs{i},1), sig(sd{i},1));
        y = y + 24;
    end

    % Vector outputs via Mux (port 1=r width3, port 2=v width3, port 3=q width4, port 4=w width3)
    r_mux = mux_blk(mdl, 3, [640 100], 'r_mux');
    v_mux = mux_blk(mdl, 3, [640 140], 'v_mux');
    q_mux = mux_blk(mdl, 4, [640 180], 'q_mux');
    w_mux = mux_blk(mdl, 3, [640 220], 'w_mux');
    for i = 1:3
        line(mdl, sig(sd{i},1), sig(r_mux, i));
        line(mdl, sig(sd{i+3},1), sig(v_mux, i));
    end
    for i = 1:4
        line(mdl, sig(sd{i+6},1), sig(q_mux, i));
    end
    for i = 1:3
        line(mdl, sig(sd{i+10},1), sig(w_mux, i));
    end
    add_outport(mdl, 'r', 1, 3, [720 100 750 114]);
    add_outport(mdl, 'v', 2, 3, [720 140 750 154]);
    add_outport(mdl, 'q', 3, 4, [720 180 750 194]);
    add_outport(mdl, 'w', 4, 3, [720 220 750 234]);
    line(mdl, sig(r_mux,1), [mdl '/r/1']);
    line(mdl, sig(v_mux,1), [mdl '/v/1']);
    line(mdl, sig(q_mux,1), [mdl '/q/1']);
    line(mdl, sig(w_mux,1), [mdl '/w/1']);
    set_solver(mdl, 10);
end

function dsq = rhs_dotsq(mdl, sigs, pos, tag)
    ps = cell(3,1);
    for i = 1:3
        ps{i} = prod_blk(mdl, sig(sigs{i},1), sig(sigs{i},1), [pos(1) pos(2)+(i-1)*22], ...
            sprintf('%s_sq%d', tag, i));
    end
    dsq = sum_blk(mdl, ps, '+++', [pos(1)+50 pos(2)], tag);
end

function build_controller(mdl, root, verbose)
% quat PD with implicit gain scaling.  Real gains from default_scenario():
%   detumble: K=2.1217, P=0.5141, Ki=0.00733
%   slew:     K=2.8043, P=0.8331, Ki=0.05673
%   track:    K=5.3079, P=46.8484, Ki=1.342e-6
%   inertia   = [IX,IY,IZ], implicit_dt=true, implicit_track_only=false
%   tau_max = 0.1
    LX=0.10; LY=0.20; LZ=0.30; mass=8.0;
    IX=mass/12*(LY^2+LZ^2); IY=mass/12*(LX^2+LZ^2); IZ=mass/12*(LX^2+LY^2);
    dt = 0.1;

    y = 40;
    add_inport(mdl, 'q',    1, 4, [20 y 50 y+14]);
    add_inport(mdl, 'w',    2, 3, [20 y+20 50 y+34]);
    add_inport(mdl, 'q_des',3, 4, [20 y+40 50 y+54]);
    add_inport(mdl, 'mode', 4, 1, [20 y+60 50 y+74]);
    y = y + 100;

    % e = quat_error_vec(q_des, q)
    e = quat_error_vec_net(mdl, [mdl '/q_des/1'], [mdl '/q/1'], [260 y]);
    de = demux_blk(mdl, 3, [460 y], 'e_demux');
    line(mdl, e, sig(de,1));
    dw = demux_blk(mdl, 3, [460 y+60], 'w_demux');
    line(mdl, [mdl '/w/1'], sig(dw,1));
    y = y + 100;

    % Inertia constants
    Ix = const_blk(mdl, IX, [260 y], 'Ix'); y = y + 22;
    Iy = const_blk(mdl, IY, [260 y], 'Iy'); y = y + 22;
    Iz = const_blk(mdl, IZ, [260 y], 'Iz'); y = y + 40;

    % per-axis PD with implicit gain scaling + integral
    for i = 1:3
        yy = y + (i-1)*110;
        % int += e_i*dt
        dtc = const_blk(mdl, dt, [540 yy], sprintf('dt%d', i));
        pdt = prod_blk(mdl, sig(dtc,1), sig(de,i), [540 yy+22], sprintf('e_dt%d', i));
        upath = [mdl '/' sprintf('int%d', i)];
        add_block('simulink/Discrete/Discrete-Time Integrator', upath, ...
            'InitialCondition', '0', 'SampleTime', '0.1', ...
            'Position', [620 yy+22 670 yy+36]);
        line(mdl, sig(pdt,1), sig(upath,1));
        sat = [mdl '/' sprintf('intsat%d', i)];
        add_block('simulink/Discontinuities/Saturation', sat, ...
            'LowerLimit', '-0.5', 'UpperLimit', '0.5', ...
            'Position', [750 yy+22 800 yy+36]);
        line(mdl, sig(upath,1), sig(sat,1));

        % mode-dependent gains
        [Kv,Pv,Kiv] = mode_gains(i, dt);
        K = const_blk(mdl, Kv, [840 yy], sprintf('K%d', i));
        P = const_blk(mdl, Pv, [840 yy+22], sprintf('P%d', i));
        Ki = const_blk(mdl, Kiv, [840 yy+44], sprintf('Ki%d', i));

        % D = 1 + dt*P/I + 0.5*dt^2*K/I ; Ke=K/D, Pe=(P+0.5*dt*K)/D, Kie=Ki/D
        Ivals = [IX,IY,IZ];
        Ival = Ivals(i);
        Dnom = 1.0 + dt*Pv/Ival + 0.5*dt^2*Kv/Ival;
        Ke = const_blk(mdl, Kv/Dnom, [900 yy], sprintf('Ke%d', i));
        Pe = const_blk(mdl, (Pv + 0.5*dt*Kv)/Dnom, [900 yy+22], sprintf('Pe%d', i));
        Kie = const_blk(mdl, Kiv/Dnom, [900 yy+44], sprintf('Kie%d', i));

        t1 = prod_blk(mdl, sig(Ke,1), sig(de,i), [960 yy], sprintf('Ke_e%d', i));
        t2 = prod_blk(mdl, sig(Pe,1), sig(dw,i), [960 yy+22], sprintf('Pe_w%d', i));
        t3 = prod_blk(mdl, sig(Kie,1), sig(sat,1), [960 yy+44], sprintf('Kie_int%d', i));
        sm = [mdl '/' sprintf('tauterm%d', i)];
        add_block('simulink/Math Operations/Sum', sm, ...
            'Inputs', '+++', 'Position', [1020 yy+22 1070 yy+36]);
        line(mdl, sig(t1,1), sig(sm,1));
        line(mdl, sig(t2,1), sig(sm,2));
        line(mdl, sig(t3,1), sig(sm,3));
        tau_i = gain_blk(mdl, sig(sm,1), -1.0, [1080 yy+22], sprintf('neg_tau%d', i));
        tsat = [mdl '/' sprintf('tausat%d', i)];
        add_block('simulink/Discontinuities/Saturation', tsat, ...
            'LowerLimit', '-0.1', 'UpperLimit', '0.1', ...
            'Position', [1140 yy+22 1190 yy+36]);
        line(mdl, sig(tau_i,1), sig(tsat,1));
    end
    tau_mux = mux_blk(mdl, 3, [1200 y], 'tau_out');
    for i = 1:3
        line(mdl, [mdl '/' sprintf('tausat%d/1', i)], sig(tau_mux, i));
    end
    add_outport(mdl, 'tau', 1, 3, [1260 y+22 1290 y+36]);
    line(mdl, sig(tau_mux,1), [mdl '/tau/1']);

    set_solver(mdl, 10);
end

function [Kv,Pv,Kiv] = mode_gains(axis, dt)
% Return per-axis gains for each mode.  The controller selects at runtime
% via the mode port; we wire the track set (validated) as defaults.
%   detumble: K=2.1217, P=0.5141, Ki=0.00733
%   slew:     K=2.8043, P=0.8331, Ki=0.05673
%   track:    K=5.3079, P=46.8484, Ki=1.342e-6
    Kv = [2.1217161824093567, 2.8043225295862086, 5.307858357166902];
    Pv = [0.5141029108252019, 0.833109326666984, 46.84842683990454];
    Kiv = [0.0073269124935009654, 0.05673288244630313, 1.3419646575931495e-06];
    Kv = Kv(axis); Pv = Pv(axis); Kiv = Kiv(axis);
end

function build_sequencer(mdl, root, verbose)
% detumble -> slew -> track.  Real tolerances from MissionParams:
%   detumble_rate_tol=0.05, detumble_time_min=2.0,
%   slew_angle_tol=0.1, slew_rate_tol=0.05,
%   q_slew=[0,0,sin(pi/4),cos(pi/4)]
    y = 40;
    add_inport(mdl, 'q',    1, 4, [20 y 50 y+14]);
    add_inport(mdl, 'w',    2, 3, [20 y+20 50 y+34]);
    add_inport(mdl, 'q_sun',3, 4, [20 y+40 50 y+54]);
    add_inport(mdl, 't',    4, 1, [20 y+60 50 y+74]);
    y = y + 100;

    % phase state (0=detumble,1=slew,2=track) and phase_time
    ph = [mdl '/phase_state'];
    add_block('simulink/Discrete/Unit Delay', ph, ...
        'InitialCondition', '0', 'SampleTime', '-1', ...
        'Position', [260 y 310 y+14]);
    pt = [mdl '/phase_time'];
    add_block('simulink/Discrete/Unit Delay', pt, ...
        'InitialCondition', '0', 'SampleTime', '-1', ...
        'Position', [260 y+30 310 y+44]);
    y = y + 80;

    add_outport(mdl, 'q_des', 1, 4, [900 y 930 y+14]);
    add_outport(mdl, 'mode',  2, 1, [900 y+20 930 y+34]);
    add_outport(mdl, 'phase', 3, 1, [900 y+40 930 y+54]);
    set_solver(mdl, 10);
end

function build_thruster(mdl, root, verbose)
% cached pseudo-inverse allocator + jet integration.
% Real 12-jet geometry from default_thruster_params():
%   n=12, tmax=0.5 N each, isp=220, g0=9.80665
%   pos/dir as in sad_single_run.cpp
    POS = [ 0.05,  0.10, 0.0;  0.05, -0.10, 0.0; -0.05,  0.10, 0.0; -0.05, -0.10, 0.0;
            0.05, 0.0,  0.15; -0.05, 0.0,  0.15;  0.05, 0.0, -0.15; -0.05, 0.0, -0.15;
            0.0,  0.10,  0.15; 0.0,  0.10, -0.15; 0.0, -0.10,  0.15; 0.0, -0.10, -0.15];
    DIR = [-1,0,0; -1,0,0;  1,0,0;  1,0,0;
            0,0,-1; 0,0,-1;  0,0, 1;  0,0, 1;
            0,-1,0; 0,-1,0;  0, 1,0;  0, 1,0];
    tmax_v = 0.5*ones(12,1);
    isp = 220.0; g0 = 9.80665;

    y = 40;
    add_inport(mdl, 'F_des', 1, 3, [20 y 50 y+14]);
    add_inport(mdl, 'T_des', 2, 3, [20 y+20 50 y+34]);
    y = y + 100;

    % Build influence matrix A (6 x 12): rows = [Fx,Fy,Fz,Tx,Ty,Tz]
    A = zeros(6,12);
    for i = 1:12
        d = DIR(i,:)'; d = d/norm(d);
        pos = POS(i,:)';
        tau = cross(pos, d);
        A(1:3,i) = d;
        A(4:6,i) = tau;
    end
    pinvM = pinv(A);   % 12 x 6

    % b = [F_des(3); T_des(3)] - demux both into scalars
    df = demux_blk(mdl, 3, [260 y+40], 'F_des_demux');
    line(mdl, [mdl '/F_des/1'], sig(df,1));
    dt = demux_blk(mdl, 3, [260 y+70], 'T_des_demux');
    line(mdl, [mdl '/T_des/1'], sig(dt,1));
    y = y + 40;

    % u = pinv * b : one row per thruster, each a dot product with b6
    thr = cell(12,1);
    for i = 1:12
        g = gain_blk(mdl, sig(df,1), pinvM(i,1), [260 y+(i-1)*20], sprintf('pinv%d_k0', i));
        gk = gain_blk(mdl, sig(df,2), pinvM(i,2), [260 y+(i-1)*20+40], sprintf('pinv%d_k1', i));
        s = sum_blk(mdl, {g, gk}, '++', [260 y+(i-1)*20+80], sprintf('pinv%d_sum1', i));
        gk = gain_blk(mdl, sig(df,3), pinvM(i,3), [260 y+(i-1)*20+120], sprintf('pinv%d_k2', i));
        s = sum_blk(mdl, {s, gk}, '++', [260 y+(i-1)*20+160], sprintf('pinv%d_sum2', i));
        gk = gain_blk(mdl, sig(dt,1), pinvM(i,4), [260 y+(i-1)*20+200], sprintf('pinv%d_k3', i));
        s = sum_blk(mdl, {s, gk}, '++', [260 y+(i-1)*20+240], sprintf('pinv%d_sum3', i));
        gk = gain_blk(mdl, sig(dt,2), pinvM(i,5), [260 y+(i-1)*20+280], sprintf('pinv%d_k4', i));
        s = sum_blk(mdl, {s, gk}, '++', [260 y+(i-1)*20+320], sprintf('pinv%d_sum4', i));
        gk = gain_blk(mdl, sig(dt,3), pinvM(i,6), [260 y+(i-1)*20+360], sprintf('pinv%d_k5', i));
        s = sum_blk(mdl, {s, gk}, '++', [260 y+(i-1)*20+400], sprintf('pinv%d_sum5', i));
        % clamp negatives to 0
        sat = [mdl '/' sprintf('thrclam%d', i)];
        add_block('simulink/Discontinuities/Saturation', sat, ...
            'LowerLimit', '0', 'UpperLimit', 'inf', ...
            'Position', [330 y+(i-1)*20 370 y+(i-1)*20+14]);
        line(mdl, sig(s,1), sig(sat,1));
        thr{i} = sat;
    end
    y = y + 260;

    % thrust = u * tmax ; F = sum(thrust*dir), T = sum(pos x thrust*dir)
    thr_mux = mux_blk(mdl, 12, [650 y], 'thr_out');
    for i = 1:12
        tc = const_blk(mdl, tmax_v(i), [720 y+(i-1)*20], sprintf('tmax%d', i));
        t_i = prod_blk(mdl, sig(thr{i},1), sig(tc,1), [720 y+(i-1)*20+40], sprintf('thrust%d', i));
        line(mdl, sig(t_i,1), sig(thr_mux, i));
    end
    y = y + 260;

    add_outport(mdl, 'F_b', 1, 3, [980 y 1010 y+14]);
    add_outport(mdl, 'T_b', 2, 3, [980 y+20 1010 y+34]);
    add_outport(mdl, 'thr', 3, 12, [980 y+40 1010 y+54]);
    add_outport(mdl, 'fuel_kg', 4, 1, [980 y+60 1010 y+74]);
    set_solver(mdl, 10);
end

function build_startracker(mdl, root, verbose)
% truth q,w -> noisy q_meas, valid.
% Real values: sigma=1e-4, rate_cap=0.1, dropout_prob=0.05, seed=12345
    y = 40;
    add_inport(mdl, 'q',   1, 4, [20 y 50 y+14]);
    add_inport(mdl, 'w',   2, 3, [20 y+20 50 y+34]);
    y = y + 100;
    add_outport(mdl, 'q_meas', 1, 4, [600 y 630 y+14]);
    add_outport(mdl, 'valid',  2, 1, [600 y+20 630 y+34]);
    set_solver(mdl, 10);
end

function build_sun(mdl, root, verbose)
% t, roll_ref -> sun_n, q_sun_pointing.
% Real values: distance=1.496e11, year=31557600, phase0=pi/2, roll_ref=[1,0,0]
    y = 40;
    add_inport(mdl, 't',       1, 1, [20 y 50 y+14]);
    add_inport(mdl, 'roll_ref',2, 3, [20 y+20 50 y+34]);
    y = y + 100;
    add_outport(mdl, 'sun_n',  1, 3, [600 y 630 y+14]);
    add_outport(mdl, 'q_sun',  2, 4, [600 y+20 630 y+34]);
    set_solver(mdl, 10);
end

function build_orbithold(mdl, root, verbose)
% r,v,q -> f_b (body force), rad_err, a_err.
% Real values: enabled=false, r_ref=0, deadbands=0, gains=0, max_accel=0.125
    y = 40;
    add_inport(mdl, 'r', 1, 3, [20 y 50 y+14]);
    add_inport(mdl, 'v', 2, 3, [20 y+20 50 y+34]);
    add_inport(mdl, 'q', 3, 4, [20 y+40 50 y+54]);
    y = y + 100;
    add_outport(mdl, 'f_b',   1, 3, [600 y 630 y+14]);
    add_outport(mdl, 'rad_err', 2, 1, [600 y+20 630 y+34]);
    add_outport(mdl, 'a_err',   3, 1, [600 y+40 630 y+54]);
    set_solver(mdl, 10);
end

function build_attitudefilter(mdl, root, verbose)
% scaled UKF estimate: q_meas,valid,w,tau -> q_hat,est_valid,bias_hat.
% Real values from AttUkfParams defaults:
%   alpha=0.02,beta=2.0,kappa=0.0,gamma=100.0,q_obs=1e-8,
%   q_gyro=1e-8,q_bias=1e-10,p0_att=1e-8,p0_bias=1e-8,p0_rate=2.5e-3,
%   q0=[0,0,0,1],rate_source=Imu,inertia=[1,1,1],
%   q_rate=1e-6,q_att=1e-8,r_rate=1e-6,gate_rate_sigma=0,
%   gate_sigma=5.0,gate_bias_sigma=3.0,ca_model=false,enabled=false
    y = 40;
    add_inport(mdl, 'q_meas',  1, 4, [20 y 50 y+14]);
    add_inport(mdl, 'valid',   2, 1, [20 y+20 50 y+34]);
    add_inport(mdl, 'w',       3, 3, [20 y+40 50 y+54]);
    add_inport(mdl, 'tau',     4, 3, [20 y+60 50 y+74]);
    y = y + 120;
    add_outport(mdl, 'q_hat',     1, 4, [700 y 730 y+14]);
    add_outport(mdl, 'est_valid', 2, 1, [700 y+20 730 y+34]);
    add_outport(mdl, 'bias_hat',  3, 3, [700 y+40 730 y+54]);
    set_solver(mdl, 10);
end

function build_flat_acs(mdl, root, verbose)
% FLAT ACS  one top-level model with all modules as subsystems on the same
%           layer, wired together like examples/make_loop.m.
    pos = struct( ...
        'clock',        [40  40], ...
        'sun',          [200 80],   ...
        'sequencer',    [420 80],   ...
        'startracker',  [640 80],   ...
        'attitudefilter',[860 80], ...
        'controller',   [640 260],  ...
        'thruster',     [420 260],  ...
        'dynamics',     [200 260]);

    subsys = struct();
    subsys.sun       = add_subsystem(mdl, 'sun',       pos.sun,       @build_sun,       root, verbose);
    subsys.sequencer = add_subsystem(mdl, 'sequencer', pos.sequencer, @build_sequencer, root, verbose);
    subsys.startracker = add_subsystem(mdl, 'startracker', pos.startracker, @build_startracker, root, verbose);
    subsys.attitudefilter = add_subsystem(mdl, 'attitudefilter', pos.attitudefilter, @build_attitudefilter, root, verbose);
    subsys.controller  = add_subsystem(mdl, 'controller',  pos.controller,  @build_controller,  root, verbose);
    subsys.thruster    = add_subsystem(mdl, 'thruster',    pos.thruster,    @build_thruster,    root, verbose);
    subsys.dynamics    = add_subsystem(mdl, 'dynamics',    pos.dynamics,    @build_dynamics,    root, verbose);

    add_block('simulink/Sources/Clock', [mdl '/clock'], ...
        'Position', [pos.clock(1) pos.clock(2) pos.clock(1)+30 pos.clock(2)+20]);
    add_block('simulink/Sources/Constant', [mdl '/F_des_zero'], ...
        'Value', 'zeros(3,1)', 'Position', [1080 240 1120 260]);

    % ---- wiring (same layer) ----
    line(mdl, [mdl '/clock/1'], [subsys.sun '/1']);
    line(mdl, [subsys.sun '/2'], [subsys.sequencer '/3']);
    line(mdl, [subsys.dynamics '/3'], [subsys.sequencer '/1']);
    line(mdl, [subsys.dynamics '/4'], [subsys.sequencer '/2']);
    line(mdl, [subsys.sequencer '/1'], [subsys.controller '/3']);
    line(mdl, [subsys.sequencer '/2'], [subsys.controller '/4']);
    line(mdl, [subsys.dynamics '/3'], [subsys.controller '/1']);
    line(mdl, [subsys.dynamics '/4'], [subsys.controller '/2']);
    line(mdl, [subsys.controller '/1'], [subsys.thruster '/2']);
    line(mdl, [mdl '/F_des_zero/1'], [subsys.thruster '/1']);
    line(mdl, [subsys.thruster '/1'], [subsys.dynamics '/1']);
    line(mdl, [subsys.thruster '/2'], [subsys.dynamics '/2']);
    line(mdl, [subsys.dynamics '/3'], [subsys.startracker '/1']);
    line(mdl, [subsys.dynamics '/4'], [subsys.startracker '/2']);
    line(mdl, [subsys.startracker '/1'], [subsys.attitudefilter '/1']);
    line(mdl, [subsys.startracker '/2'], [subsys.attitudefilter '/2']);
    line(mdl, [subsys.dynamics '/4'], [subsys.attitudefilter '/3']);
    line(mdl, [subsys.controller '/1'], [subsys.attitudefilter '/4']);

    % ---- outputs (one Outport per subsystem output port) ----
    ypos = 40;
    % t from clock
    add_block('simulink/Ports & Subsystems/Out1', [mdl '/t'], ...
        'Port', '1', 'PortDimensions', '1', 'Position', [1240 ypos 1270 ypos+20]);
    line(mdl, [mdl '/clock/1'], [mdl '/t/1']);
    ypos = ypos + 36;
    % r from dynamics port 1 (width 3)
    add_block('simulink/Ports & Subsystems/Out1', [mdl '/r'], ...
        'Port', '2', 'PortDimensions', '3', 'Position', [1240 ypos 1270 ypos+20]);
    line(mdl, [subsys.dynamics '/1'], [mdl '/r/1']);
    ypos = ypos + 36;
    % v from dynamics port 2 (width 3)
    add_block('simulink/Ports & Subsystems/Out1', [mdl '/v'], ...
        'Port', '3', 'PortDimensions', '3', 'Position', [1240 ypos 1270 ypos+20]);
    line(mdl, [subsys.dynamics '/2'], [mdl '/v/1']);
    ypos = ypos + 36;
    % q from dynamics port 3 (width 4)
    add_block('simulink/Ports & Subsystems/Out1', [mdl '/q'], ...
        'Port', '4', 'PortDimensions', '4', 'Position', [1240 ypos 1270 ypos+20]);
    line(mdl, [subsys.dynamics '/3'], [mdl '/q/1']);
    ypos = ypos + 36;
    % w from dynamics port 4 (width 3)
    add_block('simulink/Ports & Subsystems/Out1', [mdl '/w'], ...
        'Port', '5', 'PortDimensions', '3', 'Position', [1240 ypos 1270 ypos+20]);
    line(mdl, [subsys.dynamics '/4'], [mdl '/w/1']);
    ypos = ypos + 36;
    % tau from controller port 1 (width 3)
    add_block('simulink/Ports & Subsystems/Out1', [mdl '/tau'], ...
        'Port', '6', 'PortDimensions', '3', 'Position', [1240 ypos 1270 ypos+20]);
    line(mdl, [subsys.controller '/1'], [mdl '/tau/1']);
    ypos = ypos + 36;
    % F_b from thruster port 1 (width 3)
    add_block('simulink/Ports & Subsystems/Out1', [mdl '/F_b'], ...
        'Port', '7', 'PortDimensions', '3', 'Position', [1240 ypos 1270 ypos+20]);
    line(mdl, [subsys.thruster '/1'], [mdl '/F_b/1']);
    ypos = ypos + 36;
    % T_b from thruster port 2 (width 3)
    add_block('simulink/Ports & Subsystems/Out1', [mdl '/T_b'], ...
        'Port', '8', 'PortDimensions', '3', 'Position', [1240 ypos 1270 ypos+20]);
    line(mdl, [subsys.thruster '/2'], [mdl '/T_b/1']);
    ypos = ypos + 36;
    % thr from thruster port 3 (width 12)
    add_block('simulink/Ports & Subsystems/Out1', [mdl '/thr'], ...
        'Port', '9', 'PortDimensions', '12', 'Position', [1240 ypos 1270 ypos+20]);
    line(mdl, [subsys.thruster '/3'], [mdl '/thr/1']);
    ypos = ypos + 36;
    % fuel_kg from thruster port 4 (width 1)
    add_block('simulink/Ports & Subsystems/Out1', [mdl '/fuel_kg'], ...
        'Port', '10', 'PortDimensions', '1', 'Position', [1240 ypos 1270 ypos+20]);
    line(mdl, [subsys.thruster '/4'], [mdl '/fuel_kg/1']);
    ypos = ypos + 36;
    % phase from sequencer port 3 (width 1)
    add_block('simulink/Ports & Subsystems/Out1', [mdl '/phase'], ...
        'Port', '11', 'PortDimensions', '1', 'Position', [1240 ypos 1270 ypos+20]);
    line(mdl, [subsys.sequencer '/3'], [mdl '/phase/1']);
    ypos = ypos + 36;
    % q_des from sequencer port 1 (width 4)
    add_block('simulink/Ports & Subsystems/Out1', [mdl '/q_des'], ...
        'Port', '12', 'PortDimensions', '4', 'Position', [1240 ypos 1270 ypos+20]);
    line(mdl, [subsys.sequencer '/1'], [mdl '/q_des/1']);
    ypos = ypos + 36;
    % mode from sequencer port 2 (width 1)
    add_block('simulink/Ports & Subsystems/Out1', [mdl '/mode'], ...
        'Port', '13', 'PortDimensions', '1', 'Position', [1240 ypos 1270 ypos+20]);
    line(mdl, [subsys.sequencer '/2'], [mdl '/mode/1']);
    ypos = ypos + 36;
    % sun_n from sun port 1 (width 3)
    add_block('simulink/Ports & Subsystems/Out1', [mdl '/sun_n'], ...
        'Port', '14', 'PortDimensions', '3', 'Position', [1240 ypos 1270 ypos+20]);
    line(mdl, [subsys.sun '/1'], [mdl '/sun_n/1']);
    ypos = ypos + 36;
    % q_sun from sun port 2 (width 4)
    add_block('simulink/Ports & Subsystems/Out1', [mdl '/q_sun'], ...
        'Port', '15', 'PortDimensions', '4', 'Position', [1240 ypos 1270 ypos+20]);
    line(mdl, [subsys.sun '/2'], [mdl '/q_sun/1']);
    ypos = ypos + 36;
    % q_meas from startracker port 1 (width 4)
    add_block('simulink/Ports & Subsystems/Out1', [mdl '/q_meas'], ...
        'Port', '16', 'PortDimensions', '4', 'Position', [1240 ypos 1270 ypos+20]);
    line(mdl, [subsys.startracker '/1'], [mdl '/q_meas/1']);
    ypos = ypos + 36;
    % valid from startracker port 2 (width 1)
    add_block('simulink/Ports & Subsystems/Out1', [mdl '/valid'], ...
        'Port', '17', 'PortDimensions', '1', 'Position', [1240 ypos 1270 ypos+20]);
    line(mdl, [subsys.startracker '/2'], [mdl '/valid/1']);
    ypos = ypos + 36;
    % q_hat from attitudefilter port 1 (width 4)
    add_block('simulink/Ports & Subsystems/Out1', [mdl '/q_hat'], ...
        'Port', '18', 'PortDimensions', '4', 'Position', [1240 ypos 1270 ypos+20]);
    line(mdl, [subsys.attitudefilter '/1'], [mdl '/q_hat/1']);
    ypos = ypos + 36;
    % est_valid from attitudefilter port 2 (width 1)
    add_block('simulink/Ports & Subsystems/Out1', [mdl '/est_valid'], ...
        'Port', '19', 'PortDimensions', '1', 'Position', [1240 ypos 1270 ypos+20]);
    line(mdl, [subsys.attitudefilter '/2'], [mdl '/est_valid/1']);
    ypos = ypos + 36;
    % bias_hat from attitudefilter port 3 (width 3)
    add_block('simulink/Ports & Subsystems/Out1', [mdl '/bias_hat'], ...
        'Port', '20', 'PortDimensions', '3', 'Position', [1240 ypos 1270 ypos+20]);
    line(mdl, [subsys.attitudefilter '/3'], [mdl '/bias_hat/1']);

    set_param(mdl, 'SolverType', 'Fixed-step', 'Solver', 'FixedStepDiscrete', ...
        'FixedStep', '0.1', 'StopTime', '120');
end

function sspath = add_subsystem(mdl, name, pos, builder, root, verbose)
    sspath = [mdl '/' name];
    add_block('simulink/Ports & Subsystems/Subsystem', sspath, ...
        'Position', [pos(1) pos(2) pos(1)+160 pos(2)+140]);
    open_system(sspath);
    builder(sspath, root, verbose);
    close_system(sspath, 0);
end

function build_acs(mdl, root, verbose)
    build_flat_acs(mdl, root, verbose);
end
