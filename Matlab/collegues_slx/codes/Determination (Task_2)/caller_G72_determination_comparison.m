%% Caller script - Progetto Gruppo 72, Lab 9 Task 2: attitude determination
%  Modello: G72_determination_comparison.slx (G72_determination.slx + il blocco "SAD Attitude Filter (QRAUKF)"
%           in parallelo all'Estimator del corso, per confrontare i due filtri)
%     Real_World (continuo): invariato.   Sensors (discreto): Gyro e Star_Sensor del Task 1, invariati.
%     Attitude_Determination (discreto, "CPU" della lab slide 3), a blocchi Simulink:
%        q_method        (st.Ts)    B = sum s_i v_i' (pesi uguali),  K = [S - sig I, Z; Z', sig]  (lecture 11, pp. 11-13)
%                                   q = autovettore di lambda_max: MATLAB Function eig_max
%        pseudo_inverse  (st.Ts)    A = O S'(S S')^-1 (lecture 11, p. 3), 1 passo di ortonormalizzazione (Lab 4, p. 3), MATLAB Function A2q
%        Estimator       (gyro.Ts)  q-method se misura nuova e valida, altrimenti q_k+1 = norm(q_k + Ts/2 Omega(omega_M) q_k)
%                                   (lecture 06, p. 6): Switch + Unit Delay, OMEGA_matrix e q_normalization del Real World
%                                   la misura arriva con un passo gyro di ritardo: prima dell'uso viene propagata di
%                                   dt = t_now - t_meas con la stessa cinematica (q_meas = norm(q_qm + dt/2 Omega q_qm))
%        SAD Attitude Filter (QRAUKF) (gyro.Ts)  secondo filtro, in parallelo (blocco della libreria sad_lib):
%                                   QRAUKF (EST-001 del progetto) con q_meas, valid, omega_M e tau = 0
%                                   (in questo modello non c'e' controllo).  Uscite q_hat, est_valid, bias_hat, omega_hat.
%                                   Il blocco fonde la misura ALL'ISTANTE in cui e' stata presa (EST-001, sez. 4.1):
%                                   q_meas va preso direttamente dal q_method (non dal Rate Transition, che lo
%                                   consegna un passo dopo) e valid e' un impulso di un campione per frame dello
%                                   star sensor, non il livello di ok_qm (altrimenti la stessa misura, tenuta,
%                                   viene fusa due volte).
%     Il Task 2.3 confronta i due filtri: errore d'assetto di ciascuno e differenza fra le due stime.
%  Legenda dei commenti:
%     [Kin_Dyn_Env]    dati e codice ripresi senza modifiche dal caller del modello di progetto
%     [Lab 8]          modello del gyro ripreso dal Lab 8 (dati STIM277H)
%     [Lab 9]          modello dei sensori del Task 1 (caller_G72_sensors.m), invariato
%     [Lab 9 - Task 2] dati e codice nuovi di questo task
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

% ===================== [Lab 9 - Task 2] stima d'assetto =====================
% Algoritmo di attitude determination (lecture 11): q-method (pp. 11-13); per confronto anche il metodo
% algebrico con pseudo-inversa (lecture 10 p. 50, lecture 11 p. 3), seguito dall'ortonormalizzazione del Lab 4.
% Stima: q-method quando lo star sensor e' valido, altrimenti propagazione con il gyro
%        q_dot = 1/2 Omega(omega_M) q  (lecture 06; lecture 12 p. 8), a passo est.Ts.
% Selettore della stima usata a valle (controllo, Lab 10):
%   1 = metodo del corso (q-method + propagazione con il gyro)
%   2 = SAD Attitude Filter (QRAUKF, EST-001) - blocco in parallelo al metodo del corso
% Nel modello girano sempre entrambi gli stimatori: est_id sceglie solo quale delle due stime
% e' quella "a bordo" (titoli e statistiche del Task 2.2); il confronto e' nel Task 2.3.
est_id = 1;
est.Ts     = gyro.Ts;                          % passo dello stimatore (CPU) = passo del gyro [s]
if ~ismember(est_id, [1 2])
    error('est_id = %d non valido: 1 = q-method + gyro, 2 = QRAUKF', est_id);
end

% ===================== [Lab 9] simulazione =====================
n_orbits   = 1;
fixed_step = gyro.Ts;          % passo fisso: sottomultiplo di gyro.Ts e st.Ts
t0 = 0;  tf = n_orbits*T_orb;
case_desc   = {'moto libero', 'solo gradiente', 'gradiente + magnetico', 'tutti i disturbi'};
ic_desc     = {'LVLH', 'dopo il rilascio', 'fisso in N', 'LVLH + 5 deg'};
seed_desc   = {'fisso', 'nuovo'};
err_desc    = {'senza errori', 'solo casuali', 'solo sistematici', 'tutti gli errori'};
est_desc    = {'q-method + gyro', 'QRAUKF'};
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

model_name = 'G72_determination_comparison';   % <-- G72_determination.slx + "SAD Attitude Filter (QRAUKF)" in parallelo
% Il blocco QRAUKF e' un link alla libreria sad_lib.slx e gira su un MEX:
% Matlab/lib e Matlab/bin devono essere nel path (sad_setup).
sad_matlab = fileparts(fileparts(fileparts(fileparts(mfilename('fullpath')))));
if exist(fullfile(sad_matlab, 'sad_setup.m'), 'file') ~= 2
    error(['sad_setup.m non trovato in %s: senza Matlab/bin e Matlab/lib il blocco ' ...
           'QRAUKF non si carica'], sad_matlab);
end
addpath(sad_matlab);
sad_setup('Quiet', true);

% Workspace:  Real_World (Kin_Dyn_Env), gyro.* (Gyro), st (Star_Sensor), est (Attitude_Determination)
% To Workspace obbligatori (Save format "Timeseries"):
%   [Task 1]  "omega_M" (Gyro, gyro.Ts), "n_st", "st_valid" (Star_Sensor, st.Ts)
%   [Task 2]  "q_qm", "q_pi", "ok_qm"  uscite del blocco q_method,                        sample time st.Ts
%             "q_est", "est_src"       uscite dell'Estimator (q-method + gyro),            sample time gyro.Ts
%             "q_ukf", "ok_ukf", "b_ukf", "w_ukf"  uscite del blocco QRAUKF,               sample time gyro.Ts
%             "A_BN_k"                 A_BN vera campionata (solo verifica, NON va a bordo), sample time gyro.Ts
req = {'omega_M', 'n_st', 'st_valid', 'q_qm', 'q_pi', 'ok_qm', 'q_est', 'est_src', ...
       'q_ukf', 'ok_ukf', 'b_ukf', 'w_ukf', 'A_BN_k'};

case_lbl = {sprintf('G72 attitude determination  |  %s  |  IC %d: %s  |  %s  |  %s', case_desc{case_id}, ...
            ic_id, ic_desc{ic_id}, err_desc{err_id}, solver_desc{solver_id}), ...
            sprintf('Stima: %s  |  gyro STIM277H %g Hz, star sensor T1 %g Hz  |  seed %s', ...
            est_desc{est_id}, gyro_ds.f, st_ds.f, seed_desc{seed_id})};
fig_tag  = sprintf('case %d, IC %d, err %d, seed %d', case_id, ic_id, err_id, seed_id);

%% 2. Esecuzione del modello Simulink
% Il blocco QRAUKF e' discreto, con il passo fisso cfg.dt = 0.1 s del preset (non e' un
% parametro della maschera): deve coincidere con il passo del gyro.
load_system(model_name);
blk_ukf = [model_name '/Attitude_Determination/SAD Attitude Filter (QRAUKF)'];
if getSimulinkBlockHandle(blk_ukf) <= 0
    error('Blocco "%s" non trovato: il modello non e'' quello di confronto?', blk_ukf);
end
if abs(gyro.Ts - 0.1) > 1e-12
    error(['Il blocco QRAUKF gira a dt = 0.1 s (cfg.dt del preset, non modificabile dalla ' ...
           'maschera) ma gyro.Ts = %g s: porta gyro_ds.f a 10 Hz'], gyro.Ts);
end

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
% Star sensor e q-method (st.Ts)
t_s   = out.q_qm.Time;
q_qm  = get_vec(out.q_qm, 4);
q_pi  = get_vec(out.q_pi, 4);
ok_qm = squeeze(out.ok_qm.Data) > 0.5;
n_st  = squeeze(out.n_st.Data);
% Stima e verita' (gyro.Ts)
t_e     = out.q_est.Time;
q_est   = get_vec(out.q_est, 4);
est_src = squeeze(out.est_src.Data);       % 0 = non inizializzata, 1 = star sensor, 2 = gyro
% Secondo filtro: SAD Attitude Filter (QRAUKF), stesso passo del gyro
t_u      = out.q_ukf.Time;
q_ukf    = get_vec(out.q_ukf, 4);
ok_ukf   = squeeze(out.ok_ukf.Data) > 0.5;  % 0 = filtro non ancora inizializzato
b_ukf    = get_vec(out.b_ukf, 3);           % bias del gyro stimato [rad/s]
w_ukf    = get_vec(out.w_ukf, 3);           % omega stimata, corretta del bias [rad/s]
A_true  = out.A_BN_k.Data;                  % 3 x 3 x Ne
assert(size(A_true,3) == numel(t_e), '"A_BN_k" e "q_est" devono avere sample time gyro.Ts');
assert(size(q_qm,1) == numel(t_s) && numel(ok_qm) == numel(t_s), 'uscite del q_method: sample time st.Ts');
assert(numel(t_u) == numel(t_e) && max(abs(t_u - t_e)) < 1e-9, ...
       '"q_ukf" e "q_est" devono avere lo stesso sample time (gyro.Ts)');
assert(size(b_ukf,1) == numel(t_u) && size(w_ukf,1) == numel(t_u), ...
       '"b_ukf" e "w_ukf" devono avere sample time gyro.Ts');
fprintf('Tempo finale raggiunto: %.1f s su %.1f s;  campioni stima %d, star sensor %d\n', ...
        t_e(end), tf, numel(t_e), numel(t_s));

% Verita' agli istanti dello star sensor (st.Ts e' multiplo di gyro.Ts)
[~, i_s] = ismember(round(t_s/gyro.Ts), round(t_e/gyro.Ts));
assert(all(i_s > 0), 'gli istanti dello star sensor devono coincidere con istanti del gyro');

% Errori d'assetto: E = A_est A_true' = I - [dth^]  ->  dth in assi corpo, poi nel frame del sensore
err_s = @(q, k) att_err(q2A(q), A_true(:,:,k), st.A_SB);
[th_qm, dB_qm, dS_qm] = deal(nan(numel(t_s),1), nan(numel(t_s),3), nan(numel(t_s),3));
[th_pi, dS_pi]        = deal(nan(numel(t_s),1), nan(numel(t_s),3));
for k = find(ok_qm).'
    [th_qm(k), dB_qm(k,:), dS_qm(k,:)] = err_s(q_qm(k,:).', i_s(k));
    [th_pi(k), ~,          dS_pi(k,:)] = err_s(q_pi(k,:).', i_s(k));
end
th_est = nan(numel(t_e),1);
for k = find(est_src > 0).'
    th_est(k) = att_err(q2A(q_est(k,:).'), A_true(:,:,k), st.A_SB);
end
% Errore del secondo filtro (solo dopo l'inizializzazione: prima q_hat e' il q0 del blocco)
th_ukf = nan(numel(t_u),1);
for k = find(ok_ukf).'
    th_ukf(k) = att_err(q2A(q_ukf(k,:).'), A_true(:,:,k), st.A_SB);
end
as = 3600*180/pi;                            % rad -> arcsec

%% TASK 2.1 - Attitude determination algorithm: q-method vs pseudo-inverse
% Errore d'atteso (solo misure valide): bias (|th_b|) + rumore sigma_t/sqrt(n_st) cross-boresight,
% circa 7 volte di piu' attorno al boresight (asse z_S).
fprintf('\nTASK 2.1 - Attitude determination: %d misure valide su %d (%.1f%%)\n', ...
        nnz(ok_qm), numel(ok_qm), 100*mean(ok_qm));
if any(ok_qm)
    fprintf('Errore d''assetto [arcsec]       media     std      max\n');
    fprintf('  q-method                     %7.2f %8.2f %8.2f\n', mean(th_qm(ok_qm))*as, std(th_qm(ok_qm))*as, max(th_qm(ok_qm))*as);
    fprintf('  pseudo-inversa + ortonorm.   %7.2f %8.2f %8.2f\n', mean(th_pi(ok_qm))*as, std(th_pi(ok_qm))*as, max(th_pi(ok_qm))*as);
    fprintf('q-method, componenti nel frame del sensore [arcsec]:   x_S      y_S      z_S (boresight)\n');
    fprintf('  media                                              %+7.2f  %+7.2f  %+7.2f\n', mean(dS_qm(ok_qm,:))*as);
    fprintf('  std                                                %7.2f  %7.2f  %7.2f\n', std(dS_qm(ok_qm,:))*as);
    fprintf('  attesa: bias [%+.2f %+.2f %+.2f], std cross %.2f, around ~%.1f\n', st.th_b*as, ...
            sw_rand*sig_star/sqrt(mean(n_st(ok_qm)))*as, 7*sw_rand*sig_star/sqrt(mean(n_st(ok_qm)))*as);

    figure('Name', ['Attitude determination - ' fig_tag], 'Color', 'w');
    subplot(2,1,1);
    semilogy(t_s(ok_qm)/T_orb, max(th_qm(ok_qm)*as, 1e-6), '.', 'MarkerSize', 3); hold on; grid on;
    semilogy(t_s(ok_qm)/T_orb, max(th_pi(ok_qm)*as, 1e-6), '.', 'MarkerSize', 3);
    ylabel('|attitude error| [arcsec]');
    title('Attitude determination error (valid star sensor measurements)');
    legend('q-method', 'pseudo-inverse + orthonormalization', 'Location', 'best');
    subplot(2,1,2);
    plot(t_s(ok_qm)/T_orb, abs(dS_qm(ok_qm,:))*as, '.', 'MarkerSize', 3); grid on;
    xlabel('Time [orbits]');  ylabel('|error| [arcsec]');
    title('q-method error components in sensor frame');
    legend('x_S', 'y_S', 'z_S (boresight)', 'Location', 'best');
    case_title(case_lbl);
end

%% TASK 2.2 - Attitude estimation: q-method + gyro propagation, compared with kinematics
% Stima selezionata da est_id; il confronto fra le due curve e' nel Task 2.3.
if est_id == 1
    th_sel  = th_est;  est_lbl = est_desc{1};
else
    th_sel  = th_ukf;  est_lbl = est_desc{2};
end
gap  = est_src == 2;                          % istanti propagati con il gyro
fprintf('\nTASK 2.2 - Stima (%s): star sensor %.1f%%, gyro %.1f%%, non inizializzata %.1f%% del tempo\n', ...
        est_lbl, 100*mean(est_src == 1), 100*mean(gap), 100*mean(est_src == 0));
fprintf('Errore d''assetto della stima [deg]:  con star sensor max %.4f,  con gyro max %.4f\n', ...
        max([th_sel(est_src == 1 & ~isnan(th_sel)); 0])*180/pi, ...
        max([th_sel(gap & ~isnan(th_sel)); 0])*180/pi);
% Intervallo piu' lungo senza star sensor e confronto con la deriva del bias: |b0| t e' un limite superiore
% (vale se il corpo non ruota; ruotando, le componenti del bias trasversali alla rotazione si compensano in parte)
d   = diff([0; gap; 0]);  i_on = find(d == 1);  i_off = find(d == -1) - 1;
if ~isempty(i_on)
    [~, j] = max(i_off - i_on);
    T_gap  = t_e(i_off(j)) - t_e(i_on(j));
    fprintf('Intervallo piu'' lungo con il gyro: %.0f s, errore max %.3f, finale %.3f deg (limite |b0| t = %.3f deg)\n', ...
            T_gap, max(th_sel(i_on(j):i_off(j)), [], 'omitnan')*180/pi, ...
            th_sel(i_off(j))*180/pi, norm(gyro.b0)*T_gap*180/pi);
end

figure('Name', ['Attitude estimation - ' fig_tag], 'Color', 'w');
subplot(2,1,1);
semilogy(t_e/T_orb, max(th_sel*180/pi, 1e-8), 'LineWidth', 1); grid on;
ylabel('|attitude error| [deg]');
title(['Attitude estimation error: ' est_lbl ' vs kinematics']);
subplot(2,1,2);
stairs(t_e/T_orb, est_src, 'LineWidth', 1.2); grid on; ylim([-0.2 2.2]);
yticks(0:2); yticklabels({'none', 'star sensor', 'gyro'});
xlabel('Time [orbits]');  ylabel('source');
case_title(case_lbl);

%% TASK 2.3 - Confronto fra i due filtri: q-method + gyro vs QRAUKF
% "Errore fra i filtri" = angolo della rotazione relativa fra le due stime (q_ukf rispetto a q_est).
% Solo dove entrambi sono inizializzati: il QRAUKF parte alla prima misura valida (ok_ukf).
ok_cmp  = ok_ukf & ~isnan(th_est);
th_diff = nan(numel(t_e),1);
for k = find(ok_cmp).'
    th_diff(k) = att_err(q2A(q_ukf(k,:).'), q2A(q_est(k,:).'), st.A_SB);
end

% Disponibilita' dello star sensor sul passo del gyro (livello, non impulso):
% serve solo a evidenziare nel grafico gli intervalli in cui nessun filtro ha misure.
okg = interp1(t_s, double(ok_qm), t_e, 'previous', 0) > 0.5;
inv = ~okg;                                   % intervalli senza star sensor
dg  = diff([0; inv; 0]);  g_on = find(dg == 1);  g_off = find(dg == -1) - 1;
[~, g_max] = max(g_off - g_on);
fprintf('\nTASK 2.3 - Confronto fra i filtri: %d campioni su %d (%.1f%% del tempo)\n', ...
        nnz(ok_cmp), numel(t_e), 100*mean(ok_cmp));
fprintf('Star sensor valido %.1f%% del tempo; intervallo piu'' lungo senza misure %.0f s (%.0f%% di un''orbita)\n', ...
        100*mean(okg), t_e(g_off(g_max)) - t_e(g_on(g_max)), ...
        100*(t_e(g_off(g_max)) - t_e(g_on(g_max)))/T_orb);
fprintf('Errore d''assetto rispetto alla verita'' [arcsec]    media     std      max     mediana\n');
fprintf('  q-method + gyro                        %8.2f %8.2f %8.2f %10.2f\n', ...
        mean(th_est(ok_cmp))*as, std(th_est(ok_cmp))*as, max(th_est(ok_cmp))*as, median(th_est(ok_cmp))*as);
fprintf('  QRAUKF                                 %8.2f %8.2f %8.2f %10.2f\n', ...
        mean(th_ukf(ok_cmp))*as, std(th_ukf(ok_cmp))*as, max(th_ukf(ok_cmp))*as, median(th_ukf(ok_cmp))*as);
fprintf('Differenza fra le due stime [arcsec]     %8.2f %8.2f %8.2f %10.2f\n', ...
        mean(th_diff(ok_cmp))*as, std(th_diff(ok_cmp))*as, max(th_diff(ok_cmp))*as, median(th_diff(ok_cmp))*as);
% Stessi numeri solo con lo star sensor valido: e' il regime di progetto del filtro.
both = ok_cmp & okg;
fprintf('Solo con star sensor valido (%.1f%% del tempo):  media  q-method %6.2f  QRAUKF %6.2f  |  mediana %6.2f / %6.2f arcsec\n', ...
        100*mean(both), mean(th_est(both))*as, mean(th_ukf(both))*as, median(th_est(both))*as, median(th_ukf(both))*as);

figure('Name', ['Filter comparison - ' fig_tag], 'Color', 'w');
subplot(3,1,1);
semilogy(t_e/T_orb, max(th_est*180/pi, 1e-8), 'LineWidth', 1); hold on; grid on;
semilogy(t_e/T_orb, max(th_ukf*180/pi, 1e-8), 'LineWidth', 1);
shade_invalid(t_e/T_orb, ~okg);
ylabel('|attitude error| [deg]');
title('Attitude error vs kinematics (grey = no star sensor): q-method + gyro vs QRAUKF');
legend(est_desc{1}, est_desc{2}, 'Location', 'best');
subplot(3,1,2);
semilogy(t_e/T_orb, max(th_diff*as, 1e-3), 'LineWidth', 1); grid on; hold on;
shade_invalid(t_e/T_orb, ~okg);
ylabel('|difference| [arcsec]');
title('Difference between the two estimates (angle between q_{est} and q_{ukf})');
subplot(3,1,3);
h      = plot(t_e/T_orb, b_ukf*as, 'LineWidth', 1); hold on; grid on;
h_true = plot(t_e([1 end])/T_orb, [gyro.b0(1) gyro.b0(1)]*as, '--k', 'LineWidth', 1);
plot(t_e([1 end])/T_orb, [gyro.b0(2) gyro.b0(2)]*as, '--k', 'LineWidth', 1);
plot(t_e([1 end])/T_orb, [gyro.b0(3) gyro.b0(3)]*as, '--k', 'LineWidth', 1);
xlabel('Time [orbits]');  ylabel('gyro bias [arcsec/s]');
title('QRAUKF: estimated gyro bias (solid) vs true bias (dashed)');
legend([h; h_true], {'b_x', 'b_y', 'b_z', 'true'}, 'Location', 'best');
case_title(case_lbl);

%% Funzioni locali
% ===================== [Lab 9 - Task 2] =====================
function shade_invalid(tn, mask)
% sfondo grigio sugli intervalli in cui lo star sensor non da' misure
% (mask = true dove non c'e' misura). Va chiamata dopo il plot: i rettangoli
% vengono mandati in fondo, sotto le curve.
d  = diff([0; mask(:); 0]);  i1 = find(d == 1);  i2 = find(d == -1) - 1;
yl = ylim;
for j = 1:numel(i1)
    hp = patch([tn(i1(j)) tn(i2(j)) tn(i2(j)) tn(i1(j))], ...
               [yl(1) yl(1) yl(2) yl(2)], [0.86 0.86 0.86], ...
               'EdgeColor', 'none', 'HandleVisibility', 'off');
    uistack(hp, 'bottom');
end
ylim(yl);
end

function A = q2A(q)
% DCM dal quaternione, parte scalare q4 (slide 05, p. 11)
qv = q(1:3);  q4 = q(4);
A = (q4^2 - qv.'*qv)*eye(3) + 2*(qv*qv.') - 2*q4*skew(qv);
end

function [th, dB, dS] = att_err(A_est, A_true, A_SB)
% errore d'assetto: E = A_est A_true' = I - [dth^] (piccoli angoli)
% th = angolo della rotazione E [rad], dB = dth in assi corpo, dS = dth nel frame del sensore
E  = A_est*A_true.';
th = atan2(norm(E - E.', 'fro')/(2*sqrt(2)), (trace(E) - 1)/2);
dB = 0.5*[E(2,3) - E(3,2), E(3,1) - E(1,3), E(1,2) - E(2,1)];
dS = (A_SB*dB.').';
end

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
