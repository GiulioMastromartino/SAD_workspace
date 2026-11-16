function pass = part0_bus_test()
% part0_bus_test — verify Part 0 bus layout matches sad_qraukf.h:46-211.
%
% Checks field names, field counts, field classes/sizes, and C++ in-class
% default values for QraUkfParams, QraUkfState, QraUkfInput, QraUkfOutput.
%
% C++ type -> MATLAB (bus) type expected here:
%   Vec3 -> double(3,1), Vec4 -> double(4,1), Mat6 -> double(6,6),
%   Mat3 -> double(3,3), bool -> logical, double -> double,
%   long long -> double, int -> double, RateSource -> double.

fprintf('=== Part 0 bus scaffolding test ===\n');
fail = 0;

[params, state, input, output] = part0_bus();

fail = fail + checkStruct('QraUkfParams', params, ...
    {'alpha','beta','kappa','gamma','q_obs','q_gyro','q_bias','q_rate','q_att', ...
     'p0_att','p0_bias','p0_rate','q0','rate_source','inertia','r_rate', ...
     'gate_rate_sigma','gate_sigma','gate_bias_sigma','huber_delta','adapt', ...
     'rho','r_min','r_max','q_factor_min','q_factor_max','coast_inflate', ...
     'coast_cap','jae_fault_detect','jae_chi2_threshold','ca_model','enabled', ...
     'disturbance_feedforward','inertia_error_pct'}, ...
    {'double','double','double','double','double','double','double','double','double', ...
     'double','double','double','vec4','double','vec3','double','double','double', ...
     'double','double','logical','double','double','double','double','double','double', ...
     'double','double','logical','double','logical','logical','logical','double'}, ...
    {'q0',[4 1],'inertia',[3 1]});

fail = fail + checkStruct('QraUkfState', state, ...
    {'params','q','bias','P','initialized','omega_prev','have_prev','omega_nom', ...
     'r_diag','q_factor','coast_steps','last_nis','last_nis_valid', ...
     'last_downweighted','last_innov','last_r_diag','last_S','nees_q', ...
     'nees_slow','nees_omega_nom','nees_P','nees_valid','measurements_used', ...
     'measurements_rejected','reject_streak','reset_after'}, ...
    {'struct','vec4','vec3','mat6','logical','vec3','logical','vec3', ...
     'vec3','double','double','double','logical','logical','vec3','vec3','mat3', ...
     'vec4','vec3','vec3','mat6','logical','double','double','double','double'}, ...
    {'q',[4 1],'bias',[3 1],'P',[6 6],'omega_prev',[3 1],'omega_nom',[3 1], ...
     'r_diag',[3 1],'last_innov',[3 1],'last_r_diag',[3 1],'last_S',[3 3], ...
     'nees_q',[4 1],'nees_slow',[3 1],'nees_omega_nom',[3 1],'nees_P',[6 6]});

fail = fail + checkStruct('QraUkfInput', input, ...
    {'omega_meas','q_meas','q_valid','torque_cmd','dt','st_rate','sun_dir_b', ...
     'sun_exclusion_deg','meas_sigma','r_orbit_i','disturbance_enabled'}, ...
    {'vec3','vec4','logical','vec3','double','double','vec3','double','double', ...
     'vec3','logical'}, ...
    {'omega_meas',[3 1],'q_meas',[4 1],'torque_cmd',[3 1],'sun_dir_b',[3 1], ...
     'r_orbit_i',[3 1]});

fail = fail + checkStruct('QraUkfOutput', output, ...
    {'q_hat','bias_hat','omega_hat','updated','rejected','downweighted','coasting', ...
     'coast_steps','jae_fault','jae_beta','innov_valid','innov','r_diag','S','nis'}, ...
    {'vec4','vec3','vec3','logical','logical','logical','logical','double','logical', ...
     'double','logical','vec3','vec3','mat3','double'}, ...
    {'q_hat',[4 1],'bias_hat',[3 1],'omega_hat',[3 1],'innov',[3 1], ...
     'r_diag',[3 1],'S',[3 3]});

% --- C++ in-class default spot checks ------------------------------------
expParams.q0 = [0; 0; 0; 1]; expParams.rate_source = 0; expParams.inertia = [1; 1; 1];
expParams.p0_rate = 2.5e-3; expParams.coast_cap = 50;
expParams.adapt = true; expParams.enabled = false; expParams.inertia_error_pct = 0.07;
for f = fieldnames(expParams)'
    f = f{1};
    if ~isequal(params.(f), expParams.(f))
        fprintf('  FAIL: QraUkfParams.%s default mismatch\n', f);
        fail = fail + 1;
    end
end

if ~isequal(state.q, [0; 0; 0; 1]) || ~isequal(state.P, eye(6)) ...
        || ~isequal(state.r_diag, [1e-8; 1e-8; 1e-8]) ...
        || ~isequal(state.coast_steps, 0) ...
        || ~isequal(state.measurements_used, 0) ...
        || ~isequal(state.reset_after, 10)
    fprintf('  FAIL: QraUkfState defaults mismatch\n');
    fail = fail + 1;
end
if ~isequal(input.q_meas, [0; 0; 0; 1]) || ~isequal(input.dt, 0.1) ...
        || ~isequal(input.sun_exclusion_deg, 26.0) || ~isequal(input.q_valid, false)
    fprintf('  FAIL: QraUkfInput defaults mismatch\n');
    fail = fail + 1;
end
if ~isequal(output.q_hat, [0; 0; 0; 1]) || ~isequal(output.coast_steps, 0) ...
        || ~isequal(output.S, zeros(3)) || ~isequal(output.updated, false)
    fprintf('  FAIL: QraUkfOutput defaults mismatch\n');
    fail = fail + 1;
end

% --- pack/unpack round trip preserves fields -----------------------------
[pr, sr, ur, yr] = part0_bus(params, state, input, output);
rt = {params, pr; state, sr; input, ur; output, yr};
rnames = {'QraUkfParams', 'QraUkfState', 'QraUkfInput', 'QraUkfOutput'};
for i = 1:4
    a = rt{i, 1};
    b = rt{i, 2};
    if ~isequal(fieldnames(a), fieldnames(b)) || ~isequal(a, b)
        fprintf('  FAIL: %s round-trip mismatch\n', rnames{i});
        fail = fail + 1;
    end
end

if fail == 0
    fprintf('Part 0: ALL CHECKS PASSED\n');
    pass = true;
else
    fprintf('Part 0: %d CHECK(S) FAILED\n', fail);
    pass = false;
end
end

function n = checkStruct(name, actual, expNames, expClasses, expSizes)
% checkStruct — compare actual bus struct against expected layout.
% expSizes: cell {fieldname, [rows cols]} pairs (flattened) for vector/matrix fields.
n = 0;
actNames = fieldnames(actual);
expSizesMap = containers.Map;
for k = 1:2:length(expSizes)
    expSizesMap(char(expSizes{k})) = expSizes{k+1};
end

% field count
if numel(actNames) ~= numel(expNames)
    fprintf('  FAIL [%s]: field count %d != expected %d\n', ...
        name, numel(actNames), numel(expNames));
    n = n + 1;
end

% field name set
actSet = setlower(actNames);
expSet = setlower(expNames);
if ~isequal(actSet, expSet)
    missing = setdiff(expSet, actSet); extra = setdiff(actSet, expSet);
    fprintf('  FAIL [%s]: field names differ\n    missing: %s\n    extra: %s\n', ...
        name, strjoin(missing, ', '), strjoin(extra, ', '));
    n = n + 1;
end

% per-field class/size
for k = 1:numel(expNames)
    f = char(expNames{k}); cls = char(expClasses{k});
    if ~isfield(actual, f)
        continue;  /* already counted */
    end
    v = actual.(f);
    actCls = class(v);
    okCls = strcmp(actCls, cls);
    if ~okCls
        fprintf('  FAIL [%s].%s: class %s != expected %s\n', name, f, actCls, cls);
        n = n + 1;
    end
    if expSizesMap.isKey(f)
        sz = size(v); expSz = expSizesMap(f);
        if ~isequal(sz, expSz)
            fprintf('  FAIL [%s].%s: size [%d %d] != expected [%d %d]\n', ...
                name, f, sz(1), sz(2), expSz(1), expSz(2));
            n = n + 1;
        end
    end
end
end

function s = setlower(c)
s = cellfun(@lower, c, 'UniformOutput', false);
s = sort(s);
end
