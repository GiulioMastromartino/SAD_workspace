function qraukf_parity_detail(name)
% Per-field divergence table for one golden scenario (diagnostic aid).
    here = fileparts(mfilename('fullpath'));
    port = fileparts(here);
    addpath(fullfile(port, 'parts'));
    addpath(fullfile(port, 'golden', 'out'));
    g = fullfile(port, 'golden', 'out');

    p = feval([name '_params']);
    in    = readmatrix(fullfile(g, [name '_in.csv']), 'NumHeaderLines', 1);
    refY  = readmatrix(fullfile(g, [name '_out.csv']), 'NumHeaderLines', 1);
    refS  = readmatrix(fullfile(g, [name '_state.csv']), 'NumHeaderLines', 1);
    truth = readmatrix(fullfile(g, [name '_truth.csv']), 'NumHeaderLines', 1);

    n = size(in, 1);
    gotY = zeros(size(refY));
    gotS = zeros(size(refS));

    u0 = mk(in(1, :));
    s = struct();
    [s, ~] = part10_init(u0, s, p, 'init');
    for k = 1:n
        [y, s] = part9_orch(mk(in(k, :)), s);
        gotY(k, :) = pk_y(y);
        [ne, na] = part11_nees(s, truth(k, 1:4).', truth(k, 5:7).');
        gotS(k, :) = pk_s(s, ne, na);
    end

    fprintf('\n%-24s %12s %12s %10s\n', 'field', 'max|d|', 'max|ref|', 'max rel');
    show('OUT', gotY, refY, ny());
    show('STATE', gotS, refS, ns());
end

function show(tag, got, ref, names)
    d = abs(got - ref);
    sc = max(abs(ref), [], 1);
    sc(sc == 0) = 1;
    rel = max(d, [], 1) ./ sc;
    [~, order] = sort(rel, 'descend');
    fprintf('\n-- %s (worst 12 of %d) --\n', tag, numel(names));
    for i = order(1:min(12, numel(names)))
        [m, row] = max(d(:, i));
        fprintf('%-24s %12.4e %12.4e %10.2e  @%d\n', names{i}, m, sc(i), rel(i), row);
    end
end

function u = mk(r)
    u.omega_meas = r(2:4).'; u.q_meas = r(5:8).'; u.q_valid = logical(r(9));
    u.torque_cmd = r(10:12).'; u.dt = r(13); u.st_rate = r(14);
    u.sun_dir_b = r(15:17).'; u.sun_exclusion_deg = r(18); u.meas_sigma = r(19);
    u.r_orbit_i = r(20:22).'; u.disturbance_enabled = logical(r(23));
end

function v = pk_y(y)
    v = [y.q_hat(:).', y.bias_hat(:).', y.omega_hat(:).', ...
         y.updated, y.rejected, y.downweighted, y.coasting, y.coast_steps, ...
         y.jae_fault, y.jae_beta, y.innov_valid, y.innov(:).', ...
         y.r_diag(:).', reshape(y.S, 1, 9), y.nis];
end

function v = pk_s(s, ne, na)
    v = [s.q(:).', s.bias(:).', reshape(s.P, 1, 36), s.r_diag(:).', ...
         s.q_factor, s.coast_steps, s.last_nis, s.last_downweighted, ...
         s.initialized, s.measurements_used, s.measurements_rejected, ...
         s.reject_streak, s.omega_nom(:).', s.nees_valid, ne, na];
end

function n = ny()
    n = {'q_hat_1','q_hat_2','q_hat_3','q_hat_4','bias_1','bias_2','bias_3', ...
         'omega_1','omega_2','omega_3','updated','rejected','downweighted', ...
         'coasting','coast_steps','jae_fault','jae_beta','innov_valid', ...
         'innov_1','innov_2','innov_3','r_diag_1','r_diag_2','r_diag_3', ...
         'S_11','S_12','S_13','S_21','S_22','S_23','S_31','S_32','S_33','nis'};
end

function n = ns()
    n = {'q_1','q_2','q_3','q_4','bias_1','bias_2','bias_3'};
    for r = 1:6
        for c = 1:6
            n{end + 1} = sprintf('P_%d%d', r, c);
        end
    end
    n = [n, {'r_diag_1','r_diag_2','r_diag_3','q_factor','coast_steps', ...
             'last_nis','last_downweighted','initialized','measurements_used', ...
             'measurements_rejected','reject_streak','omega_nom_1','omega_nom_2', ...
             'omega_nom_3','nees_valid','nees','nees_att'}];
end
