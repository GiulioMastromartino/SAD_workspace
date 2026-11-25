function [gyro, st] = g72_sensor_params(mount)
%G72_SENSOR_PARAMS  Workspace structs of the colleagues' Simulink sensor model.
%
%   [gyro, st] = g72_sensor_params()          % optimised mounting (default)
%   [gyro, st] = g72_sensor_params('lab')     % the lab mounting, z_S = [1 0 1]/sqrt(2)
%   [gyro, st] = g72_sensor_params([cant azim])
%
% Every number below is copied verbatim from
% Matlab/collegues_slx/codes/Determination (Task_2)/caller_G72_determination_comparison.m
% (lines 219-304 of the version in the repository), with err_id = 4 (all
% sensor errors on) and seed_id = 1 (fixed seed).  The only deliberate change
% is st.A_SB: the mounting is taken from the star-tracker optimisation
% (results_opt/qraukf_result_imu_mount25x25.json), because with the lab
% mounting the boresight sits inside the Earth disk for this mission.
%
% The angles are the ones the C++ kernel now tunes:
%   cant  angle between the boresight z_S and body +Z          [deg]
%   azim  azimuth of the boresight about body +Z, from body +X  [deg]
% and A_SB = [x_S; y_S; z_S] with x_S = z_body x b / |...|, as in
% cpp/sensors/sad_sensor_catalogue_startracker.cpp (cant 45, azim 0 gives the
% lab matrix exactly).

    if nargin < 1 || isempty(mount)
        mount = 'optimum';
    end
    switch class(mount)
        case 'char'
            if strcmpi(mount, 'lab')
                cant = 45.0; azim = 0.0;
            else
                cant = 53.5; azim = 145.0;   % cost-sweep optimum (duty knee + frame accuracy)
            end
        otherwise
            cant = mount(1); azim = mount(2);
    end

    % ---- [Lab 9] sensors: error switches and constants -------------------
    sw_rand = 1;                     % err_id = 4: random errors on
    sw_sys  = 1;                     % err_id = 4: systematic errors on
    d2r  = pi/180;
    as2r = d2r/3600;                 % arcsec -> rad
    R_eq = 6378.137e3;               % equatorial radius, as in the caller

    % Il catalogo e' il cielo: sempre lo stesso, indipendente da seed_id
    rng(2027, 'twister');
    cat_N = randn(3, 1500);
    cat_N = cat_N./vecnorm(cat_N);
    seed_base = 72;
    rng(seed_base, 'twister');       % seed_id = 1

    % ---- [Lab 8] gyro: STIM277H datasheet, Lab 8 model --------------------
    gyro_ds.f      = 10;
    gyro_ds.ARW    = 0.15;
    gyro_ds.RRW    = 0.3;
    gyro_ds.b0_max = 10;
    gyro_ds.th_max = 1e-3;
    gyro_ds.SF_max = 500;
    gyro_ds.FSR    = 400;
    gyro_ds.res    = 0.22;

    gyro.Ts     = 1/gyro_ds.f;
    gyro.b0     = sw_sys*(2*rand(3,1) - 1)*gyro_ds.b0_max*d2r/3600;
    gyro.th_eps = sw_sys*(2*rand(3,1) - 1)*gyro_ds.th_max;
    gyro.SF     = sw_sys*(2*rand(3,1) - 1)*gyro_ds.SF_max*1e-6;
    gyro.A_eps  = eye(3) - skew(gyro.th_eps);
    gyro.G      = eye(3) + diag(gyro.SF);
    gyro.GA     = gyro.G*gyro.A_eps;
    gyro.ARW    = gyro_ds.ARW*d2r/60;
    gyro.RRW    = gyro_ds.RRW*d2r/3600/60;
    gyro.var_n  = sw_rand*gyro.ARW^2/gyro.Ts;
    gyro.var_u  = sw_rand*gyro.RRW^2/gyro.Ts;
    gyro.seed_n = randi(2^31 - 2, 1, 3);
    gyro.seed_u = randi(2^31 - 2, 1, 3);
    gyro.FSR    = gyro_ds.FSR*d2r;
    gyro.LSB    = gyro_ds.res*d2r/3600;

    % ---- [Lab 9] star sensor: Terma T1 datasheet --------------------------
    st_ds.f          = 5;
    st_ds.FOV        = 20;
    st_ds.w_lim      = [0.5 1.5 3];
    st_ds.sig_t3     = [1.7 5 18];
    st_ds.bias       = 10;
    st_ds.excl_sun   = 30;
    st_ds.excl_earth = 30;
    st_ds.t_acq      = 10;
    st_ds.N_cat      = size(cat_N, 2);
    st_ds.n_max      = 20;
    st_ds.n_min      = 3;

    st.Ts       = 1/st_ds.f;
    st.fov_half = deg2rad(st_ds.FOV/2);
    st.cat      = cat_N;
    st.n_max    = st_ds.n_max;
    st.n_min    = st_ds.n_min;
    % ---- the one deliberate change: the mounting --------------------------
    b_ST        = [sind(cant)*cosd(azim); sind(cant)*sind(azim); cosd(cant)];
    x_S         = cross([0;0;1], b_ST);  x_S = x_S/norm(x_S);   % z_body x boresight
    y_S         = cross(b_ST, x_S);
    st.A_SB     = [x_S.'; y_S.'; b_ST.'];
    st.mount    = [cant azim];
    % ----------------------------------------------------------------------
    st.R_E      = R_eq;
    st.w_max    = st_ds.w_lim(end);
    st.excl_sun   = deg2rad(st_ds.excl_sun);
    st.excl_earth = deg2rad(st_ds.excl_earth);
    st.k_acq    = round(st_ds.t_acq/st.Ts);
    N_avg       = st_ds.N_cat*(1 - cos(st.fov_half))/2;
    k_N         = sqrt(N_avg);
    st.w_bp     = [0 st_ds.w_lim(1:2)];
    st.sig_tab  = sw_rand*st_ds.sig_t3/3*as2r*k_N;
    st.th_b     = sw_sys*(2*rand(3,1) - 1)*st_ds.bias*as2r;
    st.A_eps    = st.A_SB.'*(eye(3) - skew(st.th_b))*st.A_SB;
    st.seed     = randi(2^31 - 2, 3*st.n_max, 1);
end

% ---------------------------------------------------------------------------
function S = skew(w)
S = [  0    -w(3)   w(2);
      w(3)   0    -w(1);
     -w(2)  w(1)    0  ];
end