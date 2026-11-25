%% Caller script - Progetto Gruppo 72, Lab 9 Task 1: modello dei sensori
%  Modello: G72_sensors.slx (copia di Kin_Dyn_Env/G72_kin_dyn_env.slx con il subsystem Sensors)
%     Real_World (continuo): Environment, dinamica e cinematica, invariati.
%     Sensors   (discreto):  Gyro         STIM277H, subsystem del Lab 8 (lab slide 5):
%                                         omega_M = G A_eps omega_B + n + b + b0,  n = sigma_n zeta_n,  b_dot = sigma_b zeta_b
%                            Star_Sensor  Terma T1, sensore di direzioni (lab 8, p. 3; lecture 10, pp. 46-50):
%                                         O_M = A_eps A_BN S_m + sigma_t(|w|) Z,   S_m = stelle del catalogo nel FOV
%                                         catalogo e validita' nella MATLAB Function star_sensor_T1.m, errori a blocchi
%  Legenda dei commenti:
%     [Kin_Dyn_Env]  dati e codice ripresi senza modifiche dal caller del modello di progetto
%     [Lab 8]        modello del gyro ripreso dal Lab 8 (cambiano solo i dati: STIM277H al posto di STIM300)
%     [Lab 9]        dati e codice nuovi di questo task
clear; clc; close all;

%% 1. Parametri del modello (letti da Simulink dal workspace)

% ===================== [Lab 9] selettori dei sensori =====================
% Errori attivi nei sensori:
%   1 = nessuno (misura ideale campionata: verifica dei collegamenti)
%   2 = solo errori casuali     (gyro: ARW, RRW;                         star sensor: rumore temporale)
%   3 = solo errori sistematici (gyro: bias, misalignment, scale factor; star sensor: bias)
%   4 = tutti
err_id = 4;

% Seed: 1 = fisso (risultati ripetibili),  2 = nuovo a ogni simulazione (analisi statistica)
% (lecture 10, p. 16: seed diversi per ogni sorgente e modificabili a ogni simulazione)
seed_id = 1;

% ===================== [Kin_Dyn_Env] selettori e parametri del Real_World =====================
% Disturbi attivi nella dinamica:
%   1 = nessuno (verifica di dinamica e cinematica, moto libero)
%   2 = solo gradiente di gravita'
%   3 = gradiente + campo magnetico (i due disturbi scelti per il progetto)
%   4 = tutti: gradiente, magnetico, SRP, drag (confronto)
case_id = 3;

% Condizioni iniziali d'assetto:
%   1 = allineato al LVLH (nadir pointing nominale), omega_BL = 0
%   2 = dopo il rilascio: allineato al LVLH, omega0 = [3; -2; 4] deg/s
%   3 = fisso in N, omega0 = 0
%   4 = LVLH ruotato di 5 deg su ogni asse, omega_BL = 0 (stabilita' del gradiente)
ic_id = 1;

% Scelta del solver:
%   1 = ode113, passo variabile, tolleranze strette
%   2 = ode45,  passo variabile, tolleranze strette
%   3 = ode4,   passo fisso
solver_id = 1;

% Modello del campo magnetico usato nel modello Simulink:
%   1 = dipolo (blocco b_N del Lab 7)
%   2 = armoniche sferiche IGRF 2020 fino all'ordine mag_order (MATLAB Function b_N_sh)
mag_id    = 1;

% 1 = dipolo, 4 = mappe delle note, 13 = modello completo
mag_order = 4;                 

% Parametri del dipolo (solo per mag_id = 1):
%   1 = IGRF 2020: inclinazione 9.41 deg, longitudine del polo -72.7 deg, fase legata a GMST(t0)
%   2 = slide del corso: inclinazione 11.5 deg, fase nulla (come nel Lab 7)
dip_id = 2;

% Densita' atmosferica a 550 km:
%   1 = tabella delle slide (profilo medio)
%   2 = tabella x 10 (alta attivita' solare)
dens_id = 1;

max_step   = 1;                % [s]

% Costanti
mu_E    = 398600.4418e9;       % parametro gravitazionale terrestre [m^3/s^2]
R_eq    = 6378.137e3;          % raggio equatoriale [m] (orbita, J2, eclisse)
J2      = 1.08262668e-3;       % armonica zonale J2 [-]
w_E     = 2*pi/86164.0905;     % velocita' di rotazione terrestre [rad/s]
T_sun   = 365.25*86400;        % periodo dell'orbita terrestre [s] (Lab 7)
n_sun   = 2*pi/T_sun;          % moto medio del Sole [rad/s]
eps_sun = deg2rad(23.45);      % obliquita' dell'eclittica [rad]
r_sun   = 1.495978707e11;      % 1 AU [m]
F_e     = 1358;                % intensita' della radiazione solare [W/m^2]
c_light = 299792458;           % velocita' della luce [m/s]
P_srp   = F_e/c_light;         % pressione di radiazione [N/m^2]
Om_sun  = 2*pi/(365.2421897*86400);   % moto medio apparente del Sole, anno tropico [rad/s]

% Epoca: equinozio di marzo 2027 (longitudine eclittica del Sole nulla a t = 0)
epoch   = [2027 3 20 20 25 0];  % [anno mese giorno ora min s] UTC
GMST0   = gmst(jd_from_date(epoch));   % [rad]

% Orbita: SSO dawn-dusk
h_orb  = 550e3;                % quota [m]
a      = R_eq + h_orb;         % semiasse maggiore [m]
e      = 0;                    % eccentricita' [-]
p      = a*(1 - e^2);          % semilatus rectum [m]
n      = sqrt(mu_E/a^3);       % moto medio [rad/s]
T_orb  = 2*pi/n;               % periodo [s]
incl   = acos(-Om_sun/(1.5*n*J2*(R_eq/p)^2));   % inclinazione sun-synchronous [rad]
LTAN   = 6;                    % ora locale del nodo ascendente [h]
S_N0   = sun_dir(0, n_sun, eps_sun);
RAAN   = mod(atan2(S_N0(2), S_N0(1)) + deg2rad(15*(LTAN - 12)), 2*pi);   % [rad]
om_p   = 0;                    % argomento del perigeo [rad]
theta0 = 0;                    % anomalia vera iniziale [rad] (nodo ascendente)
A_PN   = R3(om_p)*R1(incl)*R3(RAAN);   % dal riferimento N al piano orbitale (sostituisce R1_i del Lab 7)
k_v    = sqrt(mu_E/p);         % v_N = k_v A_PN' [-sin th; e + cos th; 0] [m/s]
thd0   = n*(1 + e*cos(theta0))^2/(1 - e^2)^(3/2);

% Satellite: 6U, assi corpo lungo i lati 366 x 226.3 x 100 mm
m_sc  = 10;                                % massa [kg]
L_sc  = [0.366 0.2263 0.100];              % dimensioni lungo x_B, y_B, z_B [m]
Iv    = m_sc/12*[L_sc(2)^2 + L_sc(3)^2, L_sc(1)^2 + L_sc(3)^2, L_sc(1)^2 + L_sc(2)^2];
I     = diag(Iv);                          % [kg m^2]
I_inv = inv(I);
e_x   = [1; 0; 0];
K_yaw   = (Iv(3) - Iv(2))/Iv(1);           % slide 07, pp. 12-14
K_roll  = (Iv(3) - Iv(1))/Iv(2);
K_pitch = (Iv(2) - Iv(1))/Iv(3);

% Facce: [N_B, r_F [m], A [m^2], rho_s, rho_d]
A_x = L_sc(2)*L_sc(3);  A_y = L_sc(1)*L_sc(3);  A_z = L_sc(1)*L_sc(2);
faces = [ 1  0  0    L_sc(1)/2  0          0          A_x  0.5  0.1;
         -1  0  0   -L_sc(1)/2  0          0          A_x  0.5  0.1;
          0  1  0    0          L_sc(2)/2  0          A_y  0.5  0.1;
          0 -1  0    0         -L_sc(2)/2  0          A_y  0.5  0.1;
          0  0  1    0          0          L_sc(3)/2  A_z  0.5  0.1;
          0  0 -1    0          0         -L_sc(3)/2  A_z  0.5  0.1];
N_B   = faces(:,1:3);
R_F   = faces(:,4:6);
A_f   = faces(:,7);
rho_s = faces(:,8);
rho_d = faces(:,9);
r_CM  = [0.02; 0; 0];                      % offset del centro di massa [m]
R     = R_F - r_CM.';                      % posizione dei centri delle facce rispetto al CM [m]
R_T   = R.';
RxN_T = cross(R, N_B, 2).';
N_B_T = N_B.';
k1    = P_srp*A_f.*(1 - rho_s);
k2    = 2*P_srp*A_f.*rho_s;
k3    = 2/3*P_srp*A_f.*rho_d;

% Gradiente di gravita'
mu_gg = 3*mu_E;

% Campo magnetico: coefficienti IGRF 2020.0 (IGRF-13), n = 1..13; per n <= 3 coincidono con la tabella del Lab 7
[G_igrf, H_igrf] = igrf2020();                   % [nT], riga n = 1..13, colonna m + 1 (m = 0..13)
R_ref  = 6371.2e3;                               % raggio di riferimento IGRF [m] (note part 1, p. 71)
S_g    = gauss_norm(13);                         % fattori S_n,m di Schmidt -> Gauss (note part 1, p. 72)
G_g    = S_g.*G_igrf*1e-9;                       % coefficienti normalizzati alla Gauss [T]
H_g    = S_g.*H_igrf*1e-9;                       % [T]
alpha_G0 = GMST0;                                % ascensione retta di Greenwich a t0 [rad]
mag_desc = {'dipolo', sprintf('IGRF ordine %d', mag_order)};
% Dipolo: primo termine dello sviluppo
g10 = G_igrf(1,1);  g11 = G_igrf(1,2);  h11 = H_igrf(1,2);   % [nT]
H0     = sqrt(g10^2 + g11^2 + h11^2);            % [nT]
k_mag  = R_ref^3*H0*1e-9;                        % [T m^3] (con R_ref: il dipolo coincide con l'ordine 1)
m_sign = -1;                                     % momento di dipolo verso sud
switch dip_id
    case 1
        m_tilt   = acos(-g10/H0);                % 9.41 deg
        lon_pole = atan2(-h11, -g11);            % polo geomagnetico boreale, -72.7 deg
        m_phase0 = GMST0 + lon_pole;             % [rad]
    case 2
        m_tilt   = deg2rad(11.5);
        m_phase0 = 0;
end
j_B = [0.01; 0.05; 0.01];                        % dipolo residuo [A m^2] (Lab 7)

% Drag
alt_tab = (400:10:700)*1e3;                      % slide 09, p. 3 [m]
rho_tab = [2.72e-15 2.25e-15 1.86e-15 1.54e-15 1.28e-15 1.07e-15 8.89e-16 7.43e-16 6.22e-16 5.22e-16 ...
           4.39e-16 3.71e-16 3.13e-16 2.66e-16 2.26e-16 1.93e-16 1.65e-16 1.41e-16 1.22e-16 1.05e-16 ...
           9.14e-17 7.96e-17 6.97e-17 6.12e-17 5.41e-17 4.79e-17 4.27e-17 3.82e-17 3.44e-17 3.10e-17 ...
           2.82e-17]*1e3;                        % [kg/m^3]
dens_fac = [1 10];
rho_atm  = dens_fac(dens_id)*exp(interp1(alt_tab, log(rho_tab), h_orb));   % [kg/m^3]
C_D      = 2.2;
k_drag   = 0.5*rho_atm*C_D*A_f;                  % [kg/m]
w_E_vec  = [0; 0; w_E];

% Interruttori dei disturbi nella dinamica e coppia di controllo
sw_cases = [0 0 0 0;
            1 0 0 0;
            1 1 0 0;
            1 1 1 1];
sw_gg   = sw_cases(case_id,1);
sw_mag  = sw_cases(case_id,2);
sw_srp  = sw_cases(case_id,3);
sw_drag = sw_cases(case_id,4);
M_c     = zeros(3,1);                            % [N m] (porta per il controllo, nulla in revisione)

% Condizioni iniziali
A_LN0 = R3(theta0)*A_PN;
switch ic_id
    case 1
        A0 = A_LN0;  omega0 = [0; 0; thd0];
    case 2
        A0 = A_LN0;  omega0 = deg2rad([3; -2; 4]);
    case 3
        A0 = eye(3); omega0 = zeros(3,1);
    case 4
        A_pert = R1(deg2rad(5))*R2(deg2rad(5))*R3(deg2rad(5));
        A0 = A_pert*A_LN0;  omega0 = A_pert*[0; 0; thd0];
end
q0 = A2q(A0);

% Sensori e target (solo post-processing della geometria)

% ===================== [Lab 9] sensori: interruttori degli errori =====================
sw_rand = double(ismember(err_id, [2 4]));      % errori casuali
sw_sys  = double(ismember(err_id, [3 4]));      % errori sistematici
d2r  = pi/180;
as2r = d2r/3600;                                % arcsec -> rad

% Il catalogo e' il cielo: sempre lo stesso, indipendente da seed_id
rng(2027, 'twister');
cat_N = randn(3, 1500);
cat_N = cat_N./vecnorm(cat_N);                  % versori uniformi sulla sfera (catalogo sintetico)
seed_base = 72;
if seed_id == 1
    rng(seed_base, 'twister');
else
    rng('shuffle', 'twister');
end

% ===================== [Lab 8] gyro: dati da datasheet (STIM277H) =====================
% Fonte: Safran Sensonor STIM277H datasheet TS1672 rev. 2, tab. 6-1..6-3 (G72_project_specifications, tab. 3).
gyro_ds.f      = 10;     % [Hz]  scelta: frequenza dell'ADCS (lecture 10, p. 67: gyro 5-1000 Hz);
                         %       lo STIM277H arriva a 2000 campioni/s
gyro_ds.ARW    = 0.15;   % [deg/sqrt(h)]     angular random walk
gyro_ds.RRW    = 0.3;    % [deg/h/sqrt(h)]   NON nel datasheet: assunto come nel Lab 8 (bias instability 0.3 deg/h
                         %                   su un tempo di correlazione di 1 h)
gyro_ds.b0_max = 10;     % [deg/h]           bias over temperature gradients (run-to-run 4 deg/h)
gyro_ds.th_max = 1e-3;   % [rad]             misalignment 1 mrad
gyro_ds.SF_max = 500;    % [ppm]             scale factor accuracy +/- 500 ppm
gyro_ds.FSR    = 400;    % [deg/s]           input range +/- 400 deg/s
gyro_ds.res    = 0.22;   % [deg/h]           resolution (LSB)

% ===================== [Lab 8] gyro: parametri dei blocchi Simulink (SI) =====================
gyro.Ts     = 1/gyro_ds.f;                                        % sample time [s]
gyro.b0     = sw_sys*(2*rand(3,1) - 1)*gyro_ds.b0_max*d2r/3600;   % bias statico, uniforme (lecture 10, p. 10) [rad/s]
gyro.th_eps = sw_sys*(2*rand(3,1) - 1)*gyro_ds.th_max;            % angoli di misalignment [rad]
gyro.SF     = sw_sys*(2*rand(3,1) - 1)*gyro_ds.SF_max*1e-6;       % scale factor [-]
gyro.A_eps  = eye(3) - skew(gyro.th_eps);                         % A_eps = I - [theta_eps^]  (lab 8, p. 3)
gyro.G      = eye(3) + diag(gyro.SF);                             % G = I + SF               (lecture 10, p. 63)
gyro.GA     = gyro.G*gyro.A_eps;                                  % Gain matriciale
gyro.ARW    = gyro_ds.ARW*d2r/60;                                 % [rad/sqrt(s)]  (sqrt(h) = 60 sqrt(s))
gyro.RRW    = gyro_ds.RRW*d2r/3600/60;                            % [rad/s/sqrt(s)]
gyro.var_n  = sw_rand*gyro.ARW^2/gyro.Ts;                         % sigma_n = ARW/sqrt(Ts), come nel Lab 8
gyro.var_u  = sw_rand*gyro.RRW^2/gyro.Ts;                         % ingresso dell'integratore del bias
gyro.seed_n = randi(2^31 - 2, 1, 3);
gyro.seed_u = randi(2^31 - 2, 1, 3);
gyro.FSR    = gyro_ds.FSR*d2r;                                    % Saturation [rad/s]
gyro.LSB    = gyro_ds.res*d2r/3600;                               % Quantizer [rad/s]

% ===================== [Lab 9] star sensor: dati da datasheet (Terma T1) =====================
% Fonte: Terma T1 datasheet (G72_project_specifications, tab. 2). Valori cross-boresight se non indicato.
st_ds.f          = 5;            % [Hz]   scelta: lecture 10, pp. 47 e 67 (< 5 Hz); il T1 arriva a 10 Hz
st_ds.FOV        = 20;           % [deg]  campo di vista circolare
st_ds.w_lim      = [0.5 1.5 3];  % [deg/s] slew rate: piena prestazione / degradata / massimo operativo
st_ds.sig_t3     = [1.7 5 18];   % [arcsec] rumore temporale 3 sigma nelle tre fasce (+30 C)
st_ds.bias       = 10;           % [arcsec] bias massimo
st_ds.excl_sun   = 30;           % [deg]  angolo di esclusione Sole (baffle 30 deg)
st_ds.excl_earth = 30;           % [deg]  clearance dal lembo: NON nel datasheet, assunta pari al Sole (specifiche, sez. 2.1)
st_ds.t_acq      = 10;           % [s]    acquisizione lost-in-space (tipico < 10 s)
st_ds.N_cat      = size(cat_N, 2);   % [-] stelle del catalogo sintetico (scelta)
st_ds.n_max      = 20;           % [-]    stelle massime per immagine (note part 2, p. 22: "typically 20")
st_ds.n_min      = 3;            % [-]    tre direzioni non complanari (lecture 10, p. 50)
% NON modellati (da chiedere al professore): errori spaziali del datasheet, 2.1-2.4 arcsec (FOV) e
% 1.3 arcsec (pixel), 3 sigma, cioe' l'errore di lettura della mappa stellare (centroiding).

% ===================== [Lab 9] star sensor: struct st =====================
% Parametri della MATLAB Function (catalogo e validita')
st.Ts       = 1/st_ds.f;                                  % sample time di ZOH e Random Number [s]
st.fov_half = deg2rad(st_ds.FOV/2);                       % semiapertura del FOV [rad]
st.cat      = cat_N;                                      % catalogo, assi N
st.n_max    = st_ds.n_max;
st.n_min    = st_ds.n_min;
b_ST        = [1; 0; 1]/sqrt(2);                          % boresight in assi corpo (specifiche, sez. 3)
st.A_SB     = [0 1 0; -1/sqrt(2) 0 1/sqrt(2); b_ST.'];    % z_S = boresight, x_S = y_B, y_S = z_S x x_S
st.R_E      = R_eq;
st.w_max    = st_ds.w_lim(end);                           % [deg/s]
st.excl_sun   = deg2rad(st_ds.excl_sun);
st.excl_earth = deg2rad(st_ds.excl_earth);
st.k_acq    = round(st_ds.t_acq/st.Ts);                   % immagini buone consecutive per l'acquisizione
% Parametri dei blocchi di misura
N_avg       = st_ds.N_cat*(1 - cos(st.fov_half))/2;       % stelle attese nel FOV (calotta sferica)
k_N         = sqrt(N_avg);                                % sigma_star = sigma_att sqrt(N)
st.w_bp     = [0 st_ds.w_lim(1:2)];                       % breakpoint della 1-D Lookup Table [deg/s]
st.sig_tab  = sw_rand*st_ds.sig_t3/3*as2r*k_N;            % rumore per stella, 1 sigma, nelle tre fasce [rad]
st.th_b     = sw_sys*(2*rand(3,1) - 1)*st_ds.bias*as2r;   % bias nel frame del sensore, uniforme (lecture 10, p. 10) [rad]
st.A_eps    = st.A_SB.'*(eye(3) - skew(st.th_b))*st.A_SB; % bias in assi corpo: A_eps = A_BS (I - [th_b^]) A_SB
st.seed     = randi(2^31 - 2, 3*st.n_max, 1);             % seed del Random Number (3 n_max canali)
sig_star    = st_ds.sig_t3(1)/3*as2r*k_N;                 % rumore per stella con |w| < 0.5 deg/s [rad]

% ===================== [Lab 9] simulazione =====================
n_orbits   = 1;
fixed_step = gyro.Ts;          % passo fisso: sottomultiplo di gyro.Ts e st.Ts
t0 = 0;  tf = n_orbits*T_orb;
case_desc   = {'moto libero', 'solo gradiente', 'gradiente + magnetico', 'tutti i disturbi'};
ic_desc     = {'LVLH', 'dopo il rilascio', 'fisso in N', 'LVLH + 5 deg'};
seed_desc   = {'fisso', 'nuovo'};
err_desc    = {'senza errori', 'solo casuali', 'solo sistematici', 'tutti gli errori'};
solver_desc = {'ode113', 'ode45', sprintf('ode4, passo %g s', fixed_step)};
switch solver_id
    case 1
        sim_opts = {'SolverType', 'Variable-step', 'Solver', 'ode113', ...
                    'RelTol', '1e-10', 'AbsTol', '1e-13', 'MaxStep', num2str(max_step)};
    case 2
        sim_opts = {'SolverType', 'Variable-step', 'Solver', 'ode45', ...
                    'RelTol', '1e-10', 'AbsTol', '1e-13', 'MaxStep', num2str(max_step)};
    case 3
        sim_opts = {'SolverType', 'Fixed-step', 'Solver', 'ode4', ...
                    'FixedStep', num2str(fixed_step)};
end

model_name = 'G72_sensors';    % <-- nome del modello nella cartella Project/Sensors
% Workspace:  tutto il Real_World di Kin_Dyn_Env, gyro.* (Gyro) e st (Star_Sensor)
% To Workspace obbligatori (Save format "Timeseries"):
%   "omega"     omega_B vera (Real_World),                       sample time -1
%   "omega_S"   misura ideale del gyro (uscita dello ZOH),       sample time gyro.Ts
%   "omega_M"   misura del gyro (uscita del Quantizer),          sample time gyro.Ts
%   "O_id"      A_BN S_m, direzioni ideali in assi corpo         sample time st.Ts
%   "O_M"       direzioni misurate (uscita del Sum)              sample time st.Ts
%   "S_m", "n_st", "st_valid", "st_w", "st_ang"   uscite della MATLAB Function, sample time st.Ts
req = {'omega', 'omega_S', 'omega_M', 'O_id', 'O_M', 'S_m', 'n_st', 'st_valid', 'st_w', 'st_ang'};

case_lbl = {sprintf('G72 sensori  |  %s  |  IC %d: %s  |  %s  |  %s', case_desc{case_id}, ic_id, ...
            ic_desc{ic_id}, err_desc{err_id}, solver_desc{solver_id}), ...
            sprintf('Gyro STIM277H a %g Hz  |  Star sensor Terma T1 a %g Hz  |  seed %s', ...
            gyro_ds.f, st_ds.f, seed_desc{seed_id})};
fig_tag  = sprintf('case %d, IC %d, err %d, seed %d', case_id, ic_id, err_id, seed_id);

%% 2. Esecuzione del modello Simulink
out = sim(model_name, 'StartTime', num2str(t0), 'StopTime', num2str(tf, 12), ...
          sim_opts{:}, 'CaptureErrors', 'on');
if ~isempty(out.ErrorMessage)
    if isempty(out.who)
        error('La simulazione non e'' partita: %s', out.ErrorMessage);
    end
    warning('Simulazione interrotta: %s', out.ErrorMessage);
end
miss = req(~ismember(req, out.who));
if ~isempty(miss)
    error('Mancano questi To Workspace nel modello: %s', strjoin(miss, ', '));
end

%% 3. Recupero dei risultati
t       = out.omega.Time;
omega   = get_vec(out.omega, 3);           % vera
t_g     = out.omega_M.Time;
omega_S = get_vec(out.omega_S, 3);         % gyro: ideale campionata
omega_M = get_vec(out.omega_M, 3);         % gyro: misura
t_s     = out.O_M.Time;
O_M     = out.O_M.Data;                    % star sensor: 3 x n_max x Ns
O_id    = out.O_id.Data;
n_st    = squeeze(out.n_st.Data);
valid   = squeeze(out.st_valid.Data) > 0.5;
w_st    = squeeze(out.st_w.Data);          % |omega| [deg/s]
ang     = get_vec(out.st_ang, 2);          % [Sole, lembo] [deg]
assert(size(omega_S,1) == numel(t_g), 'omega_S e omega_M devono avere sample time gyro.Ts');
assert(size(O_M,3) == numel(t_s) && numel(valid) == numel(t_s), 'uscite del Star_Sensor: sample time st.Ts');
fprintf('Tempo finale raggiunto: %.1f s su %.1f s;  campioni gyro %d, star sensor %d\n', ...
        t(end), tf, numel(t_g), numel(t_s));
ax_lbl = {'x', 'y', 'z'};

%% TASK 1.1 - Sensor definition: type, position, accuracy
fprintf('\nTASK 1.1 - Sensori (%s)\n', err_desc{err_id});
fprintf('Gyro STIM277H: assi corpo, f = %g Hz, sigma_n = %.3e rad/s, LSB = %.3e rad/s, FSR = %.1f deg/s\n', ...
        gyro_ds.f, sqrt(gyro.ARW^2/gyro.Ts), gyro.LSB, gyro_ds.FSR);
fprintf('   b0 = [%+.2f %+.2f %+.2f] deg/h,  th_eps = [%+.2f %+.2f %+.2f] mrad,  SF = [%+.0f %+.0f %+.0f] ppm\n', ...
        gyro.b0/d2r*3600, gyro.th_eps*1e3, gyro.SF*1e6);
fprintf('Star sensor T1: boresight [%.3f %.3f %.3f] in B, FOV %g deg, %g Hz\n', b_ST, st_ds.FOV, st_ds.f);
fprintf('   catalogo %d stelle -> N_avg = %.1f nel FOV\n', st_ds.N_cat, N_avg);
fprintf('   rumore per stella (1 sigma) nelle fasce < %g / %g / %g deg/s: %.2f / %.2f / %.2f arcsec\n', ...
        st_ds.w_lim, st_ds.sig_t3/3*k_N);
fprintf('   bias nel frame del sensore: [%+.1f %+.1f %+.1f] arcsec\n', st.th_b/as2r);

%% TASK 1.2 - Ideal vs real measures
% Gyro: misura e misura ideale campionata
figure('Name', ['Gyro - ' fig_tag], 'Color', 'w');
for k = 1:3
    subplot(3,1,k);
    stairs(t_g/T_orb, omega_M(:,k), 'LineWidth', 1); hold on; grid on;
    stairs(t_g/T_orb, omega_S(:,k), '--', 'LineWidth', 1.5);
    ylabel(['\omega_' ax_lbl{k} ' [rad/s]']);
    if k == 1
        title('Gyro: measured vs ideal');
        legend('\omega_M (STIM277H)', '\omega_S (ideal, ZOH)', 'Location', 'eastoutside');
    end
end
xlabel('Time [orbits]');
case_title(case_lbl);

% Star sensor: condizioni di validita'
i_on = find(valid, 1);
fprintf('\nTASK 1.2 - Star sensor: valido per il %.1f%% del tempo', 100*mean(valid));
if isempty(i_on)
    fprintf(' (mai valido)\n');
else
    fprintf(', prima misura valida a t = %.1f s (acquisizione %g s)\n', t_s(i_on), st_ds.t_acq);
end
fprintf('   |w| max %.3f deg/s,  Sole min %.1f deg,  lembo min %.1f deg,  stelle nel FOV %d-%d (media %.1f, attesa %.1f)\n', ...
        max(w_st), min(ang(:,1)), min(ang(:,2)), min(n_st), max(n_st), mean(n_st), N_avg);

figure('Name', ['Star sensor validity - ' fig_tag], 'Color', 'w');
subplot(4,1,1);
semilogy(t_s/T_orb, w_st, 'LineWidth', 1.2); hold on; grid on;
yline(st_ds.w_lim, 'k--', {'0.5', '1.5', 'max'});
ylabel('|\omega| [deg/s]');  title('Star sensor: validity conditions');
subplot(4,1,2);
plot(t_s/T_orb, ang, 'LineWidth', 1.2); hold on; grid on;
yline(st_ds.excl_sun, 'k--', 'exclusion');
ylabel('angle [deg]');  legend('boresight-Sun', 'boresight-Earth limb', 'Location', 'eastoutside');
subplot(4,1,3);
stairs(t_s/T_orb, n_st, 'LineWidth', 1); hold on; grid on;
yline(st_ds.n_min, 'k--', 'n_{min}');
ylabel('stars in FOV');
subplot(4,1,4);
stairs(t_s/T_orb, double(valid), 'LineWidth', 1.2); grid on; ylim([-0.1 1.1]);
ylabel('valid');  xlabel('Time [orbits]');
case_title(case_lbl);

%% TASK 1.3 - Measurement errors
% Gyro: errore e = omega_M - omega_S. Media attesa: b0 + (G A_eps - I) omega;  std attesa: sigma_n (ARW)
e_g    = omega_M - omega_S;
mu_exp = gyro.b0.' + mean(omega_S, 1)*(gyro.GA - eye(3)).';
fprintf('\nTASK 1.3 - Gyro: errore e = omega_M - omega_S [rad/s]\n');
fprintf('%-5s %13s %13s %12s %12s\n', 'asse', 'media e', 'attesa', 'std e', 'sigma_n');
for k = 1:3
    fprintf('%-5s %+13.3e %+13.3e %12.3e %12.3e\n', ax_lbl{k}, mean(e_g(:,k)), mu_exp(k), ...
            std(e_g(:,k)), sqrt(gyro.var_n));
end

% Star sensor, solo misure valide e colonne 1..n_st:
%   e_n  = O_M - A_eps O_id   rumore: media 0, std sigma_t per componente
%   dang = angolo tra O_M e O_id (bias + rumore)
[e_n, dang, ts_err] = deal([]);
for k = find(valid).'
    j   = 1:n_st(k);
    Oid = O_id(:,j,k);
    OM  = O_M(:,j,k);
    e_n    = [e_n, OM - st.A_eps*Oid];                                        %#ok<AGROW>
    dang   = [dang, acos(min(1, sum(OM./vecnorm(OM).*Oid, 1)))/as2r];         %#ok<AGROW> [arcsec]
    ts_err = [ts_err, t_s(k)*ones(1, numel(j))];                              %#ok<AGROW>
end
if isempty(e_n)
    fprintf('\nTASK 1.3 - Star sensor: nessuna misura valida, errori non calcolati\n');
else
    slow = interp1(t_s, w_st, ts_err) < st_ds.w_lim(1);
    e_as = e_n(:,slow)/as2r;                                                  % [arcsec]
    fprintf('\nTASK 1.3 - Star sensor: rumore e_n = O_M - A_eps O_id [arcsec], |w| < 0.5 deg/s\n');
    fprintf('%-5s %10s %10s %10s\n', 'asse', 'media', 'std', 'attesa');
    for k = 1:3
        fprintf('%-5s %+10.2f %10.2f %10.2f\n', ax_lbl{k}, mean(e_as(k,:)), std(e_as(k,:)), ...
                sw_rand*sig_star/as2r);
    end
    fprintf('   errore angolare per stella: media %.2f, max %.2f arcsec;  |th_b| = %.2f arcsec\n', ...
            mean(dang), max(dang), norm(st.th_b)/as2r);

    figure('Name', ['Star sensor errors - ' fig_tag], 'Color', 'w');
    subplot(2,1,1);
    semilogy(ts_err/T_orb, max(dang, 1e-6), '.', 'MarkerSize', 2); grid on;
    xlabel('Time [orbits]');  ylabel('|error| [arcsec]');
    title('Star sensor: angular error of each star  |\angle(O_M, O_{id})|');
    subplot(2,1,2);
    histogram(e_as(:), 80, 'Normalization', 'pdf'); hold on; grid on;
    sg = max(sw_rand*sig_star/as2r, eps);
    xg = linspace(-4, 4, 200)*sg;
    plot(xg, exp(-xg.^2/(2*sg^2))/(sqrt(2*pi)*sg), 'LineWidth', 1.5);
    xlabel('noise component of O_M - A_\epsilon O_{id} [arcsec]');  ylabel('pdf');
    legend('simulated (x, y, z)', 'expected N(0, \sigma_t)', 'Location', 'best');
    case_title(case_lbl);
end

%% Funzioni locali
% ===================== [Kin_Dyn_Env] =====================
function A = R1(x)
A = [1 0 0; 0 cos(x) sin(x); 0 -sin(x) cos(x)];
end

function A = R2(x)
A = [cos(x) 0 -sin(x); 0 1 0; sin(x) 0 cos(x)];
end

function A = R3(x)
A = [cos(x) sin(x) 0; -sin(x) cos(x) 0; 0 0 1];
end

function S = sun_dir(t, n_sun, eps_sun)
S = [cos(n_sun*t); sin(n_sun*t)*cos(eps_sun); sin(n_sun*t)*sin(eps_sun)];
end

function q = A2q(A)
% quaternione dalla DCM: si parte dalla componente piu' grande (slide 05, pp. 12-13)
d = [1 + A(1,1) - A(2,2) - A(3,3); 1 - A(1,1) + A(2,2) - A(3,3); 1 - A(1,1) - A(2,2) + A(3,3); 1 + trace(A)];
[~, k] = max(d);
q = zeros(4,1);
q(k) = 0.5*sqrt(d(k));
switch k
    case 1
        q(2) = (A(1,2) + A(2,1))/(4*q(1));  q(3) = (A(1,3) + A(3,1))/(4*q(1));  q(4) = (A(2,3) - A(3,2))/(4*q(1));
    case 2
        q(1) = (A(1,2) + A(2,1))/(4*q(2));  q(3) = (A(2,3) + A(3,2))/(4*q(2));  q(4) = (A(3,1) - A(1,3))/(4*q(2));
    case 3
        q(1) = (A(1,3) + A(3,1))/(4*q(3));  q(2) = (A(2,3) + A(3,2))/(4*q(3));  q(4) = (A(1,2) - A(2,1))/(4*q(3));
    case 4
        q(1) = (A(2,3) - A(3,2))/(4*q(4));  q(2) = (A(3,1) - A(1,3))/(4*q(4));  q(3) = (A(1,2) - A(2,1))/(4*q(4));
end
if q(4) < 0, q = -q; end
end

function S = skew(w)
S = [  0    -w(3)   w(2);
      w(3)   0    -w(1);
     -w(2)  w(1)    0  ];
end

function jd = jd_from_date(d)
% giorno giuliano da [anno mese giorno ora min s] UTC (Vallado, alg. 14)
y = d(1);  mo = d(2);  dd = d(3);
jd = 367*y - floor(7*(y + floor((mo + 9)/12))/4) + floor(275*mo/9) + dd + 1721013.5 ...
     + ((d(6)/60 + d(5))/60 + d(4))/24;
end

function g = gmst(jd)
% Greenwich mean sidereal time [rad] (Vallado, eq. 3-47)
T = (jd - 2451545.0)/36525;
g = 67310.54841 + (876600*3600 + 8640184.812866)*T + 0.093104*T^2 - 6.2e-6*T^3;   % [s]
g = mod(g, 86400)/240;                     % [deg]
g = deg2rad(mod(g, 360));
end

function [G, H] = igrf2020()
% Coefficienti di Gauss IGRF 2020.0 (IGRF-13), Schmidt semi-normalizzati [nT]
% Fonte: IAGA, https://www.ngdc.noaa.gov/IAGA/vmod/coeffs/igrf13coeffs.txt
% Riga n = 1..13, colonna m + 1 (m = 0..13)
G = [
       -29404.8   -1450.9       0.0       0.0       0.0       0.0       0.0       0.0       0.0       0.0       0.0       0.0       0.0       0.0;
        -2499.6    2982.0    1677.0       0.0       0.0       0.0       0.0       0.0       0.0       0.0       0.0       0.0       0.0       0.0;
         1363.2   -2381.2    1236.2     525.7       0.0       0.0       0.0       0.0       0.0       0.0       0.0       0.0       0.0       0.0;
          903.0     809.5      86.3    -309.4      48.0       0.0       0.0       0.0       0.0       0.0       0.0       0.0       0.0       0.0;
         -234.3     363.2     187.8    -140.7    -151.2      13.5       0.0       0.0       0.0       0.0       0.0       0.0       0.0       0.0;
           66.0      65.5      72.9    -121.5     -36.2      13.5     -64.7       0.0       0.0       0.0       0.0       0.0       0.0       0.0;
           80.6     -76.7      -8.2      56.5      15.8       6.4      -7.2       9.8       0.0       0.0       0.0       0.0       0.0       0.0;
           23.7       9.7     -17.6      -0.5     -21.1      15.3      13.7     -16.5      -0.3       0.0       0.0       0.0       0.0       0.0;
            5.0       8.4       2.9      -1.5      -1.1     -13.2       1.1       8.8      -9.3     -11.9       0.0       0.0       0.0       0.0;
           -1.9      -6.2      -0.1       1.7      -0.9       0.7      -0.9       1.9       1.4      -2.4      -3.8       0.0       0.0       0.0;
            3.0      -1.4      -2.5       2.3      -0.9       0.3      -0.7      -0.1       1.4      -0.6       0.2       3.1       0.0       0.0;
           -2.0      -0.1       0.5       1.3      -1.2       0.7       0.3       0.5      -0.3      -0.5       0.1      -1.1      -0.3       0.0;
            0.1      -0.9       0.5       0.7      -0.3       0.8       0.0       0.8       0.0       0.4       0.1       0.5      -0.5      -0.4];
H = [
            0.0    4652.5       0.0       0.0       0.0       0.0       0.0       0.0       0.0       0.0       0.0       0.0       0.0       0.0;
            0.0   -2991.6    -734.6       0.0       0.0       0.0       0.0       0.0       0.0       0.0       0.0       0.0       0.0       0.0;
            0.0     -82.1     241.9    -543.4       0.0       0.0       0.0       0.0       0.0       0.0       0.0       0.0       0.0       0.0;
            0.0     281.9    -158.4     199.7    -349.7       0.0       0.0       0.0       0.0       0.0       0.0       0.0       0.0       0.0;
            0.0      47.7     208.3    -121.2      32.3      98.9       0.0       0.0       0.0       0.0       0.0       0.0       0.0       0.0;
            0.0     -19.1      25.1      52.8     -64.5       8.9      68.1       0.0       0.0       0.0       0.0       0.0       0.0       0.0;
            0.0     -51.5     -16.9       2.2      23.5      -2.2     -27.2      -1.8       0.0       0.0       0.0       0.0       0.0       0.0;
            0.0       8.4     -15.3      12.8     -11.7      14.9       3.6      -6.9       2.8       0.0       0.0       0.0       0.0       0.0;
            0.0     -23.4      11.0       9.8      -5.1      -6.3       7.8       0.4      -1.4       9.6       0.0       0.0       0.0       0.0;
            0.0       3.4      -0.2       3.6       4.8      -8.6      -0.1      -4.3      -3.4      -0.1      -8.8       0.0       0.0       0.0;
            0.0       0.0       2.5      -0.6      -0.4       0.6      -0.2      -1.7      -1.6      -3.0      -2.0      -2.6       0.0       0.0;
            0.0      -1.2       0.5       1.4      -1.8       0.1       0.8      -0.2       0.6       0.2      -0.9       0.0       0.5       0.0;
            0.0      -0.9       0.6       1.4      -0.4      -1.3      -0.1       0.3      -0.1       0.5       0.5      -0.4      -0.4      -0.6];
end

function S = gauss_norm(N)
% fattori S_n,m per passare dai coefficienti di Schmidt a quelli di Gauss (note part 1, p. 72)
% S(n, m+1), n = 1..N
S0 = zeros(N+1, N+1);  S0(1,1) = 1;
for n = 1:N
    S0(n+1,1) = S0(n,1)*(2*n - 1)/n;
    for m = 1:n
        S0(n+1,m+1) = S0(n+1,m)*sqrt(((m == 1) + 1)*(n - m + 1)/(n + m));
    end
end
S = S0(2:end, :);
end

function case_title(case_lbl)
% intestazione generale della figura: riduce l'altezza degli assi per lasciare spazio sopra
ax = findobj(gcf, 'Type', 'axes');
for j = 1:numel(ax)
    ax(j).Position(4) = 0.88*ax(j).Position(4);
end
sgtitle(case_lbl, 'FontSize', 9);
end

function X = get_vec(ts, m)
% segnale vettoriale m x 1 -> matrice N x m
X = squeeze(ts.Data);
if size(X,1) == m && size(X,2) ~= m, X = X.'; end
end
