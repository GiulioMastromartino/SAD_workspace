%% Caller script - Progetto Gruppo 72: Environment, Kinematics, Dynamics (revisione intermedia)
%  Missione: CubeSat 6U per comunicazione ottica (riferimento TBIRD), SSO dawn-dusk a 550 km,
%  target stazione ottica di terra (OCTL, Table Mountain). Parametri e fonti: G72_project_specifications.pdf
%
%  Modello (Real_World del Lab 8 adattato):
%     orbita:      theta_dot = n (1 + e cos th)^2 / (1 - e^2)^(3/2),   r = p / (1 + e cos th)
%                  A_LN = R3(theta) A_PN,   A_PN = R3(om_p) R1(i) R3(RAAN),   r_N = r A_PN' [cos th; sin th; 0]
%                  v_N  = sqrt(mu/p) A_PN' [-sin th; e + cos th; 0]
%     Sole:        S_N = [cos(n_sun t); sin(n_sun t) cos eps; sin(n_sun t) sin eps]   (t = 0 all'equinozio)
%     cinematica:  q_dot = 1/2 Omega(omega) q,   q = [q1 q2 q3 q4], q4 scalare (slide 05-06)
%                  A_BN = (q4^2 - qv'qv) I + 2 qv qv' - 2 q4 [qv^]
%     dinamica:    I omega_dot = I omega x omega + sw_gg M_gg + sw_mag M_mag + sw_srp M_srp + sw_drag M_drag + M_c
%     M_gg   = 3 mu / r^3  c x (I c),      c = A_BL e_x
%     M_mag  = j_B x b_B,  b_N scelto con mag_id:
%              1) dipolo: b_N = k_mag / r^3 [3 (m.r) r - m],  m = m_sign [s cos(w_E t + m_phase0); s sin(.); cos(tilt)]
%              2) armoniche sferiche IGRF fino all'ordine mag_order (note part 1, pp. 71-74), MATLAB Function
%                 b_N = b_N_sh(r_N, t), stesso codice della funzione locale b_sh in fondo allo script
%     M_srp  = sum_i r_i x F_i   (Lab 7, Task 2)
%     M_drag = v_B x (R_T w),   w_i = k_drag_i max(N_i . v_B, 0),   v_B = A_BN (v_N - w_E_vec x r_N)
%  Le quattro coppie sono sempre calcolate ed esportate; gli interruttori sw_* agiscono solo sulla somma
%  che entra nelle equazioni di Eulero.
clear; clc; close all;

%% 1. Parametri del modello (letti da Simulink dal workspace)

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
mag_id    = 2;

% 1 = dipolo, 4 = mappe delle note, 13 = modello completo
mag_order = 4;                 

% Parametri del dipolo (solo per mag_id = 1):
%   1 = IGRF 2020: inclinazione 9.41 deg, longitudine del polo -72.7 deg, fase legata a GMST(t0)
%   2 = slide del corso: inclinazione 11.5 deg, fase nulla (come nel Lab 7)
dip_id = 1;

% Disegno della geometria del satellite (sezione R.6):
%   1 = un solo istante (t0): assi corpo, boresight dello star tracker, Sole, nadir, coni di esclusione
%   2 = quattro istanti (0, 1/4, 1/2, 3/4 di orbita): evoluzione dell'assetto
geom_id = 1;

% Densita' atmosferica a 550 km:
%   1 = tabella delle slide (profilo medio)
%   2 = tabella x 10 (alta attivita' solare)
dens_id = 1;

n_orbits   = 1;                % orbite simulate (consegna: almeno una)
max_step   = 1;                % [s]
fixed_step = 1;                % [s]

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
b_ST    = [1; 0; 1]/sqrt(2);     % boresight dello star tracker in assi corpo
ST_excl = deg2rad(30);           % angolo di esclusione Sole (baffle 30 deg, Terma T1); stesso valore per la Terra
gs_lat  = deg2rad(34.38);  gs_lon = deg2rad(-117.68);  gs_alt = 2.29e3;   % OCTL, Table Mountain

t0 = 0;  tf = n_orbits*T_orb;
case_desc   = {'moto libero', 'solo gradiente', 'gradiente + magnetico', 'tutti i disturbi'};
ic_desc     = {'LVLH', 'dopo il rilascio', 'fisso in N', 'LVLH + 5 deg'};
solver_desc = {'ode113', 'ode45', sprintf('ode4, passo %g s', fixed_step)};
tq_names    = {'gradiente di gravita''', 'magnetico', 'SRP', 'drag'};
sw_vec      = [sw_gg sw_mag sw_srp sw_drag];

model_name = 'G72_kin_dyn_env';            % <-- nome del modello nella cartella Project/Kin_Dyn_Env
% Workspace:    I, I_inv, omega0, q0, a, e, n, theta0, A_PN, k_v, e_x, mu_gg, n_sun, eps_sun, r_sun,
%               N_B, k1, k2, k3, R_T, RxN_T, N_B_T, k_mag, w_E, m_tilt, m_sign, m_phase0, j_B,
%               mag_id, mag_order, G_g, H_g, R_ref, alpha_G0   (selettore del campo e MATLAB Function b_N_sh)
%               k_drag, w_E_vec, sw_gg, sw_mag, sw_srp, sw_drag, M_c
% To Workspace obbligatori: "omega", "q_BN", "A_BN", "A_LN", "A_BL", "omega_BL", "theta", "theta_dot",
%               "r_N", "r_B", "S_N", "S_B", "b_N", "b_B", "M_gg", "M_mag", "M_srp"
% To Workspace facoltativi (drag): "v_N", "M_drag"
%               Save format "Timeseries", sample time -1 per tutti (stessa base temporale)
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
req = {'omega', 'q_BN', 'A_BN', 'A_LN', 'A_BL', 'omega_BL', 'theta', 'theta_dot', ...
       'r_N', 'r_B', 'S_N', 'S_B', 'b_N', 'b_B', 'M_gg', 'M_mag', 'M_srp'};

% Stime dei massimi (slide 09, p. 18)
r_ref = a*(1 - e);
est = [3*mu_E/(2*r_ref^3)*(max(Iv) - min(Iv)), ...
       norm(j_B)*2*k_mag/r_ref^3, ...
       P_srp*max(A_f)*(1 + 0.5 + 0.1)*norm(r_CM), ...
       0.5*rho_atm*(mu_E/r_ref)*max(A_f)*C_D*norm(r_CM)];

case_lbl = {sprintf('G72  |  %s  |  IC %d: %s  |  campo: %s  |  densita'' x%d  |  %s', ...
            case_desc{case_id}, ic_id, ic_desc{ic_id}, mag_desc{mag_id}, dens_fac(dens_id), solver_desc{solver_id}), ...
            sprintf('SSO dawn-dusk: h = %.0f km, i = %.2f deg, RAAN = %.1f deg, LTAN %02d:00  |  %d orbita/e', ...
            h_orb/1e3, rad2deg(incl), rad2deg(RAAN), LTAN, n_orbits)};
fig_tag  = sprintf('case %d, IC %d, solver %d', case_id, ic_id, solver_id);

fprintf('Progetto G72 - %s, IC %d (%s), solver %s\n', case_desc{case_id}, ic_id, ic_desc{ic_id}, solver_desc{solver_id});
fprintf('Orbita: a = %.3f km, e = %g, i = %.3f deg, RAAN = %.2f deg, T = %.1f s (%.2f min)\n', ...
        a/1e3, e, rad2deg(incl), rad2deg(RAAN), T_orb, T_orb/60);
fprintf('Epoca: %04d-%02d-%02d %02d:%02d UTC, GMST0 = %.2f deg\n', epoch(1:5), rad2deg(GMST0));
fprintf('Inerzia: diag(%.4f, %.4f, %.4f) kg m^2\n', Iv);
fprintf('K_yaw = %.3f, K_roll = %.3f, K_pitch = %.3f  ->  regione 1 (Lagrange): %s\n', K_yaw, K_roll, K_pitch, ...
        yesno(Iv(3) > Iv(2) && Iv(2) > Iv(1) && 1 + 3*K_roll + K_yaw*K_roll > 4*sqrt(K_yaw*K_roll)));
fprintf('Campo magnetico nel modello: %s;  dipolo: inclinazione %.2f deg, fase iniziale %.2f deg\n', ...
        mag_desc{mag_id}, rad2deg(m_tilt), rad2deg(mod(m_phase0, 2*pi)));
fprintf('Densita'' a %.0f km: %.3e kg/m^3\n', h_orb/1e3, rho_atm);
fprintf('Disturbi nella dinamica: gg %d, mag %d, srp %d, drag %d\n', sw_vec);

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
has_drag = all(ismember({'v_N', 'M_drag'}, out.who));
if ~has_drag
    fprintf('\nDrag non presente nel modello ("v_N", "M_drag"): parti relative saltate\n');
    if sw_drag
        warning('case_id = 4 richiede il drag nel modello: il confronto con il riferimento non sara'' coerente');
    end
end

%% 3. Recupero dei risultati
t        = out.omega.Time;
omega    = get_vec(out.omega, 3);
q        = get_vec(out.q_BN, 4);
A_BN     = get_mat(out.A_BN);
A_LN     = get_mat(out.A_LN);
A_BL     = get_mat(out.A_BL);
omega_BL = get_vec(out.omega_BL, 3);
theta    = squeeze(out.theta.Data);
r_N      = get_vec(out.r_N, 3);
r_B      = get_vec(out.r_B, 3);
S_N      = get_vec(out.S_N, 3);
S_B      = get_vec(out.S_B, 3);
b_N      = get_vec(out.b_N, 3);
b_B      = get_vec(out.b_B, 3);
M_all    = {get_vec(out.M_gg, 3), get_vec(out.M_mag, 3), get_vec(out.M_srp, 3)};
N        = numel(t);
if has_drag
    v_N = get_vec(out.v_N, 3);
    M_all{4} = get_vec(out.M_drag, 3);
else
    v_N = zeros(N,3);
    M_all{4} = zeros(N,3);
end
t_orb = t/T_orb;
assert(size(q,1) == N && size(A_BN,3) == N && size(A_LN,3) == N && size(A_BL,3) == N && ...
       numel(theta) == N && size(r_N,1) == N && size(S_B,1) == N && size(b_B,1) == N && ...
       all(cellfun(@(x) size(x,1), M_all) == N), ...
       'I To Workspace non hanno la stessa base temporale: impostare sample time -1 su tutti');
fprintf('\nTempo finale raggiunto: %.1f s su %.1f s, %d campioni\n', t(end), tf, N);

r     = vecnorm(r_N, 2, 2);
S_Nh  = S_N./vecnorm(S_N, 2, 2);
S_Bh  = S_B./vecnorm(S_B, 2, 2);
M_dyn = sw_gg*M_all{1} + sw_mag*M_all{2} + sw_srp*M_all{3} + sw_drag*M_all{4} + M_c.';
nrm   = cellfun(@(x) vecnorm(x, 2, 2), M_all, 'UniformOutput', false);

%% R.1 - Orbit and Sun geometry
h_N    = squeeze(A_LN(3,:,:)).';                          % z_L = normale all'orbita in N
beta   = asind(sum(h_N.*S_Nh, 2));                        % [deg]
rS     = sum(r_N.*S_Nh, 2);
shadow = rS < 0 & vecnorm(r_N - rS.*S_Nh, 2, 2) < R_eq;   % ombra cilindrica
[th_u, i_u] = unique(theta - theta0);
T_sim  = interp1(th_u, t(i_u), 2*pi, 'linear', 'extrap');   % istante in cui theta avanza di 2 pi
lat = asind(r_N(:,3)./r);
lon = wrap180(atan2d(r_N(:,2), r_N(:,1)) - rad2deg(GMST0 + w_E*t));
R_gs = zeros(N,3);
for k = 1:N
    lst = gs_lon + GMST0 + w_E*t(k);
    R_gs(k,:) = (R_eq + gs_alt)*[cos(gs_lat)*cos(lst), cos(gs_lat)*sin(lst), sin(gs_lat)];
end
rho_gs = r_N - R_gs;
elev   = asind(sum(rho_gs.*R_gs, 2)./(vecnorm(rho_gs, 2, 2).*vecnorm(R_gs, 2, 2)));

fprintf('\nR.1 - Orbit and Sun geometry\n');
fprintf('Max |r - p/(1 + e cos th)|:     %.3e m\n', max(abs(r - p./(1 + e*cos(theta)))));
fprintf('Periodo da theta:              %.3f s  (atteso %.3f s)\n', T_sim, T_orb);
fprintf('beta(t0) = %.2f deg (atteso -82.4 deg),  beta in [%.2f, %.2f] deg\n', beta(1), min(beta), max(beta));
fprintf('Soglia di eclisse beta* = %.2f deg,  frazione del tempo in ombra: %.1f %%\n', ...
        asind(R_eq/a), 100*mean(shadow));
fprintf('Stazione OCTL: elevazione massima %.1f deg, tempo con elevazione > 0 deg: %.0f s, > 20 deg: %.0f s\n', ...
        max(elev), trapz(t, double(elev > 0)), trapz(t, double(elev > 20)));
if any(shadow)
    warning('Il satellite entra in ombra: il modello SRP non considera l''eclisse');
end

figure('Name', ['Orbit 3D - ' fig_tag], 'Color', 'w');
[Xs, Ys, Zs] = sphere(40);
c_orb = [0 0.447 0.741];
k_arr = round(linspace(1, N - 1, 7));  k_arr = k_arr(1:end-1);   % punti in cui disegnare il verso del moto
hp = gobjects(8,1);
hp(1) = surf(R_eq*Xs/1e3, R_eq*Ys/1e3, R_eq*Zs/1e3, 'FaceColor', [0.6 0.75 0.95], 'EdgeColor', 'none', 'FaceAlpha', 0.5);
hold on; axis equal; grid on;
hp(2) = plot3(r_N(:,1)/1e3, r_N(:,2)/1e3, r_N(:,3)/1e3, 'Color', c_orb, 'LineWidth', 1.8);
d_arr = r_N(k_arr+1,:) - r_N(k_arr,:);  d_arr = 0.35*a/1e3*d_arr./vecnorm(d_arr, 2, 2);
hp(3) = quiver3(r_N(k_arr,1)/1e3, r_N(k_arr,2)/1e3, r_N(k_arr,3)/1e3, d_arr(:,1), d_arr(:,2), d_arr(:,3), 0, ...
                'Color', c_orb, 'LineWidth', 1.8, 'MaxHeadSize', 1.5);
hp(4) = plot3(r_N(1,1)/1e3, r_N(1,2)/1e3, r_N(1,3)/1e3, 'ko', 'MarkerFaceColor', 'k');
Ls = 1.4*a/1e3;
hp(5) = quiver3(0, 0, 0, Ls*S_Nh(1,1), Ls*S_Nh(1,2), Ls*S_Nh(1,3), 0, 'Color', [0.9 0.6 0], 'LineWidth', 2);
hp(6) = quiver3(0, 0, 0, Ls*h_N(1,1), Ls*h_N(1,2), Ls*h_N(1,3), 0, 'Color', [0.5 0.5 0.5], 'LineWidth', 2);
hp(7) = plot3(R_gs(:,1)/1e3, R_gs(:,2)/1e3, R_gs(:,3)/1e3, 'r', 'LineWidth', 1.5);   % la stazione ruota con la Terra
hp(8) = plot3(R_gs(1,1)/1e3, R_gs(1,2)/1e3, R_gs(1,3)/1e3, 'rp', 'MarkerSize', 12, 'MarkerFaceColor', 'r');
xlabel('x_N [km]'); ylabel('y_N [km]'); zlabel('z_N [km]');
legend(hp, {'Earth', 'orbit', 'direction of motion', 'start (ascending node)', 'Sun direction S_N(0)', ...
       'orbit normal h', 'OCTL path (Earth rotation)', 'OCTL at t_0'}, 'Location', 'eastoutside');
title(sprintf('Dawn-dusk SSO in the inertial frame  (\\beta = %.1f deg)', beta(1)));
view(135, 20);
case_title(case_lbl);

figure('Name', ['Ground track and geometry - ' fig_tag], 'Color', 'w');
subplot(3,1,1);
lon_p = lon;  lon_p([false; abs(diff(lon)) > 180]) = NaN;   % interrompe la linea al salto -180/+180
hg = gobjects(5,1);
hg(1) = plot(lon_p, lat, 'Color', c_orb, 'LineWidth', 1.5); hold on; grid on;
k_ok  = k_arr(abs(lon(k_arr+1) - lon(k_arr)) < 180);          % frecce lontano dal salto di longitudine
d_gt  = [lon(k_ok+1) - lon(k_ok), lat(k_ok+1) - lat(k_ok)];
d_gt  = 12*d_gt./vecnorm(d_gt, 2, 2);                          % frecce lunghe 12 deg
hg(2) = quiver(lon(k_ok), lat(k_ok), d_gt(:,1), d_gt(:,2), 0, 'Color', c_orb, 'LineWidth', 1.5, 'MaxHeadSize', 1);
hg(3) = plot(lon(1), lat(1), 'ko', 'MarkerFaceColor', 'k');
hg(4) = plot(lon(end), lat(end), 'ks', 'MarkerFaceColor', 'w');
hg(5) = plot(rad2deg(gs_lon), rad2deg(gs_lat), 'rp', 'MarkerSize', 12, 'MarkerFaceColor', 'r');
xlim([-180 180]); ylim([-90 90]);
xlabel('longitude [deg]'); ylabel('latitude [deg]');
legend(hg, {'ground track', 'direction of motion', 'start', sprintf('end (%d orbit/s)', n_orbits), 'OCTL'}, ...
       'Location', 'eastoutside');
title(sprintf('Ground track (westward shift of %.1f deg per orbit due to Earth rotation)', rad2deg(w_E*T_orb)));
subplot(3,1,2);
plot(t_orb, beta, 'LineWidth', 1.5); grid on;
ylabel('[deg]'); title('Sun angle \beta from the orbital plane');
subplot(3,1,3);
plot(t_orb, elev, 'LineWidth', 1.5); grid on;
xlabel('Time [orbits]'); ylabel('[deg]'); title('Elevation of the spacecraft seen from OCTL');
case_title(case_lbl);

%% R.2 - Validation of dynamics and kinematics
err_qn   = abs(vecnorm(q, 2, 2) - 1);
err_orth = zeros(N,1);  err_qA = zeros(N,1);  h_N_sc = zeros(N,3);  tau_N = zeros(N,3);
for k = 1:N
    Ak = A_BN(:,:,k);
    err_orth(k)   = norm(Ak*Ak.' - eye(3), 'fro');
    err_qA(k)     = norm(Ak - q2A(q(k,:).'), 'fro');
    h_N_sc(k,:)   = (Ak.'*I*omega(k,:).').';
    tau_N(k,:)    = (Ak.'*M_dyn(k,:).').';
end
E_kin  = 0.5*sum((omega*I).*omega, 2);
err_E  = abs(E_kin - E_kin(1))/E_kin(1);
err_hb = vecnorm(h_N_sc - h_N_sc(1,:) - cumtrapz(t, tau_N), 2, 2);

% Riferimento indipendente: due corpi + Eulero + quaternioni con ode113
r0  = A_PN.'*(p/(1 + e*cos(theta0)))*[cos(theta0); sin(theta0); 0];
v0  = A_PN.'*k_v*[-sin(theta0); e + cos(theta0); 0];
prm = struct('I', I, 'mu', mu_E, 'mu_gg', mu_gg, 'n_sun', n_sun, 'eps_sun', eps_sun, 'N_B', N_B, ...
             'R', R, 'k1', k1, 'k2', k2, 'k3', k3, 'k_mag', k_mag, 'w_E', w_E, 'm_tilt', m_tilt, ...
             'm_sign', m_sign, 'm_phase0', m_phase0, 'j_B', j_B, 'k_drag', k_drag, 'sw', sw_vec, 'M_c', M_c, ...
             'mag_id', mag_id, 'G_g', G_g, 'H_g', H_g, 'mag_order', mag_order, 'R_ref', R_ref, 'alpha_G0', alpha_G0);
opts = odeset('RelTol', 1e-12, 'AbsTol', [1e-4*ones(3,1); 1e-7*ones(3,1); 1e-14*ones(3,1); 1e-13*ones(4,1)]);
sol  = ode113(@(tt, y) ref_dynamics(tt, y, prm), [t0 t(end)], [r0; v0; omega0; q0], opts);
Yref = deval(sol, t);
err_wref = vecnorm(omega - Yref(7:9,:).', 2, 2);
err_Aref = zeros(N,1);
for k = 1:N
    err_Aref(k) = rot_angle(A_BN(:,:,k)*q2A(Yref(10:13,k)).');
end
err_rref = vecnorm(r_N - Yref(1:3,:).', 2, 2);

fprintf('\nR.2 - Validation of dynamics and kinematics\n');
fprintf('Max | ||q|| - 1 |:                  %.3e\n', max(err_qn));
fprintf('Max ||A_BN A_BN^T - I||_F:          %.3e\n', max(err_orth));
fprintf('Max ||A_BN - A(q)||_F:              %.3e  (convenzione q4 scalare)\n', max(err_qA));
if case_id == 1
    fprintf('Max |E - E0|/E0:                    %.3e  (moto libero)\n', max(err_E));
end
fprintf('Max ||h_N - h_N0 - int tau_N dt||:  %.3e N m s  (||h_N0|| = %.3e)\n', max(err_hb), norm(h_N_sc(1,:)));
fprintf('Max ||r_N - r_ref||:                %.3e m\n', max(err_rref));
fprintf('Max ||omega - omega_ref||:          %.3e rad/s  (riferimento ode113)\n', max(err_wref));
fprintf('Max angolo fra A_BN e A_ref:        %.3e deg\n', rad2deg(max(err_Aref)));

figure('Name', ['Validation - ' fig_tag], 'Color', 'w');
subplot(2,1,1);
E1 = {err_qn, err_orth, err_qA};
semilogy(t_orb, nz(E1{1}), t_orb, nz(E1{2}), t_orb, nz(E1{3}), 'LineWidth', 1.3);
grid on; ylabel('[-]');  ylim(log_limits(E1));
legend('| ||q|| - 1 |', '||A A^T - I||_F', '||A_{BN} - A(q)||_F', 'Location', 'eastoutside');
title('Quaternion normality and DCM orthonormality');
subplot(2,1,2);
w_max = max(vecnorm(omega, 2, 2));
if case_id == 1
    E2 = {err_E, err_hb/norm(h_N_sc(1,:)), err_wref/w_max};
    semilogy(t_orb, nz(E2{1}), t_orb, nz(E2{2}), t_orb, nz(E2{3}), 'LineWidth', 1.3);
    legend('|E - E_0| / E_0', 'momentum balance', '\omega vs reference', 'Location', 'eastoutside');
    title('Torque-free motion: conservation and reference solution (relative errors)');
else
    E2 = {err_hb/norm(h_N_sc(1,:)), err_wref/w_max};
    semilogy(t_orb, nz(E2{1}), t_orb, nz(E2{2}), 'LineWidth', 1.3);
    legend('momentum balance', '\omega vs reference', 'Location', 'eastoutside');
    title('||h_N - h_{N0} - \int\tau_N dt|| / ||h_{N0}||  and  ||\omega - \omega_{ref}|| / max||\omega||');
end
grid on; xlabel('Time [orbits]'); ylabel('[-]');  ylim(log_limits(E2));
case_title(case_lbl);

%% R.3 - Attitude with respect to LVLH (uncontrolled)
alpha = zeros(N,3);  off_nadir = zeros(N,1);
for k = 1:N
    Ak = A_BL(:,:,k);
    alpha(k,:) = [atan2d(-Ak(3,2), Ak(3,3)), asind(max(-1, min(1, Ak(3,1)))), atan2d(-Ak(2,1), Ak(1,1))];
    off_nadir(k) = acosd(max(-1, min(1, Ak(1,1))));    % angolo fra x_B e x_L (payload su -x_B)
end
alpha(:,[1 3]) = rad2deg(unwrap(deg2rad(alpha(:,[1 3]))));   % yaw e pitch continui oltre +-180 deg (atan2)
fprintf('\nR.3 - Attitude with respect to LVLH (uncontrolled)\n');
for th_lim = [1 10]
    k_lim = find(off_nadir > th_lim, 1);
    if isempty(k_lim)
        fprintf('Errore di puntamento sempre sotto %g deg\n', th_lim);
    else
        fprintf('Errore di puntamento oltre %2g deg dopo %.0f s (%.3f orbite)\n', th_lim, t(k_lim), t_orb(k_lim));
    end
end
fprintf('Max |alpha_x| (yaw) %.3f deg, |alpha_y| (roll) %.3f deg, |alpha_z| (pitch) %.3f deg\n', max(abs(alpha)));
fprintf('Max angolo del payload dal nadir: %.3f deg,  max ||omega_BL||: %.3e rad/s\n', ...
        max(off_nadir), max(vecnorm(omega_BL, 2, 2)));
fprintf('Errore di puntamento senza controllo a fine simulazione: %.3f deg\n', off_nadir(end));

figure('Name', ['Attitude in LVLH - ' fig_tag], 'Color', 'w');
subplot(3,1,1);
plot(t_orb, alpha, 'LineWidth', 1.4); grid on;
ylabel('[deg]'); legend('\alpha_x (yaw)', '\alpha_y (roll)', '\alpha_z (pitch)', 'Location', 'eastoutside');
title('Attitude of B with respect to LVLH (sequence 123, slide 07)');
subplot(3,1,2);
plot(t_orb, omega_BL, 'LineWidth', 1.4); grid on;
ylabel('[rad/s]'); legend('\omega_{BL,x}', '\omega_{BL,y}', '\omega_{BL,z}', 'Location', 'eastoutside');
title('Angular velocity relative to LVLH');
subplot(3,1,3);
plot(t_orb, off_nadir, 'LineWidth', 1.4); grid on;
xlabel('Time [orbits]'); ylabel('[deg]'); title('Payload pointing error from nadir (uncontrolled)');
case_title(case_lbl);

%% R.4 - Disturbance torques
st = zeros(4,3);
for j = 1:4
    st(j,:) = [max(nrm{j}), trapz(t, nrm{j})/(t(end) - t(1)), sqrt(trapz(t, nrm{j}.^2)/(t(end) - t(1)))];
end
n_tq = 3 + has_drag;
[~, ord] = sort(st(1:n_tq,2), 'descend');
fprintf('\nR.4 - Disturbance torques [N m]  (calcolate tutte, applicate: gg %d, mag %d, srp %d, drag %d)\n', sw_vec);
fprintf('%-24s %12s %12s %12s %12s\n', 'coppia', 'max', 'media', 'RMS', 'stima max');
for j = 1:n_tq
    fprintf('%-24s %12.3e %12.3e %12.3e %12.3e\n', tq_names{j}, st(j,:), est(j));
end
fprintf('Classifica per valore medio: %s\n', strjoin(tq_names(ord), ' > '));
fprintf('I due disturbi principali: %s e %s\n', tq_names{ord(1)}, tq_names{ord(2)});

figure('Name', ['Disturbance torques - ' fig_tag], 'Color', 'w');
subplot(2,1,1);
semilogy(t_orb, nrm{1}, t_orb, nrm{2}, t_orb, nrm{3}, 'LineWidth', 1.4); hold on; grid on;
lg = {'||M_{gg}||', '||M_{mag}||', '||M_{srp}||'};
if has_drag
    semilogy(t_orb, nrm{4}, 'LineWidth', 1.4);
    lg{end+1} = '||M_{drag}||';
end
semilogy(t_orb, norm(j_B)*vecnorm(b_N, 2, 2), '--', 'Color', [0.85 0.33 0.1], 'LineWidth', 1);   % limite superiore
lg{end+1} = '||j_B|| ||b|| (max magnetic)';
ylim(log_limits(nrm(1:n_tq)));
% riferimenti geografici: passaggi all'equatore e punti di massima latitudine (piu' vicini ai poli)
k_eq = find(diff(sign(lat)) ~= 0);
k_np = find(islocalmax(lat) & lat > 60);
k_sp = find(islocalmin(lat) & lat < -60);
for k = k_eq.',  xline(t_orb(k), '--', 'EQ', 'Color', [0.4 0.4 0.4], 'HandleVisibility', 'off', 'LabelVerticalAlignment', 'bottom'); end
for k = k_np.',  xline(t_orb(k), ':',  'N',  'Color', [0.4 0.4 0.4], 'LineWidth', 1.2, 'HandleVisibility', 'off'); end
for k = k_sp.',  xline(t_orb(k), ':',  'S',  'Color', [0.4 0.4 0.4], 'LineWidth', 1.2, 'HandleVisibility', 'off'); end
xlabel('Time [orbits]'); ylabel('[N m]'); legend(lg, 'Location', 'eastoutside');
title('Magnitude of the disturbance torques (log scale)  -  EQ: equator crossing, N/S: closest to the poles');
subplot(2,1,2);
log_bars(categorical(tq_names(1:n_tq), tq_names(1:n_tq)), st(1:n_tq,1:2));
ylabel('[N m]'); legend('max', 'time average', 'Location', 'eastoutside');
title('Maximum and average magnitude of each disturbance');
case_title(case_lbl);

%% R.5 - Magnetic field: dipole vs higher-order IGRF
b_mag = vecnorm(b_N, 2, 2);
n_pol = m_sign*[sin(m_tilt)*cos(w_E*t + m_phase0), sin(m_tilt)*sin(w_E*t + m_phase0), cos(m_tilt)*ones(N,1)];
lat_m = asind(-sum(n_pol.*(r_N./r), 2));             % latitudine geomagnetica [deg]
% Confronto lungo la stessa traiettoria: dipolo, ordine mag_order, ordine 13 (riferimento)
b_dp = zeros(N,3);  b_k = zeros(N,3);  b_13 = zeros(N,3);
for k = 1:N
    b_dp(k,:) = b_dip(r_N(k,:).', t(k), k_mag, m_sign, m_tilt, m_phase0).';
    b_k(k,:)  = b_sh(r_N(k,:).', t(k), G_g, H_g, mag_order, R_ref, alpha_G0, w_E).';
    b_13(k,:) = b_sh(r_N(k,:).', t(k), G_g, H_g, 13, R_ref, alpha_G0, w_E).';
end
rel_err = @(b) vecnorm(b - b_13, 2, 2)./vecnorm(b_13, 2, 2);
ang_err = @(b) acosd(max(-1, min(1, sum(b.*b_13, 2)./(vecnorm(b, 2, 2).*vecnorm(b_13, 2, 2)))));
fprintf('\nR.5 - Magnetic field (modello nel Simulink: %s)\n', mag_desc{mag_id});
fprintf('||b|| simulato in [%.2f, %.2f] uT,  limiti del dipolo [%.2f, %.2f] uT\n', 1e6*min(b_mag), ...
        1e6*max(b_mag), 1e6*k_mag/a^3, 2e6*k_mag/a^3);
fprintf('Rispetto a IGRF ordine 13:  dipolo       errore vettoriale medio %.1f %%, max %.1f %%, angolo max %.1f deg\n', ...
        100*mean(rel_err(b_dp)), 100*max(rel_err(b_dp)), max(ang_err(b_dp)));
fprintf('                            ordine %2d    errore vettoriale medio %.1f %%, max %.1f %%, angolo max %.1f deg\n', ...
        mag_order, 100*mean(rel_err(b_k)), 100*max(rel_err(b_k)), max(ang_err(b_k)));
fprintf('Latitudine geomagnetica in [%.1f, %.1f] deg\n', min(lat_m), max(lat_m));

figure('Name', ['Magnetic field - ' fig_tag], 'Color', 'w');
subplot(3,1,1);
plot(t_orb, 1e6*vecnorm(b_dp, 2, 2), t_orb, 1e6*vecnorm(b_k, 2, 2), t_orb, 1e6*vecnorm(b_13, 2, 2), '--', ...
     'LineWidth', 1.4); grid on;
ylabel('[\muT]'); legend('dipole', sprintf('IGRF order %d', mag_order), 'IGRF order 13', 'Location', 'eastoutside');
title('Magnitude of the geomagnetic field along the orbit');
subplot(3,1,2);
plot(t_orb, 100*rel_err(b_dp), t_orb, 100*rel_err(b_k), 'LineWidth', 1.4); grid on;
ylabel('[%]'); legend('dipole', sprintf('order %d', mag_order), 'Location', 'eastoutside');
title('Vector error with respect to IGRF order 13');
subplot(3,1,3);
plot(t_orb, b_B*1e6, 'LineWidth', 1.4); grid on;
xlabel('Time [orbits]'); ylabel('[\muT]'); legend('b_{B,x}', 'b_{B,y}', 'b_{B,z}', 'Location', 'eastoutside');
title(sprintf('Simulated magnetic field in body axes (%s)', mag_desc{mag_id}));
case_title(case_lbl);

%% R.6 - Star tracker geometry
rho_E    = asind(R_eq./r);                              % raggio angolare della Terra [deg]
ang_sun  = acosd(max(-1, min(1, S_Bh*b_ST)));           % boresight - Sole [deg]
ang_ec   = acosd(max(-1, min(1, (-r_B./r)*b_ST)));      % boresight - centro della Terra [deg]
ang_limb = ang_ec - rho_E;                              % boresight - limb [deg]
ST_ok    = ang_sun > rad2deg(ST_excl) & ang_limb > rad2deg(ST_excl);
fprintf('\nR.6 - Star tracker geometry\n');
fprintf('Min angolo boresight-Sole: %.1f deg,  min angolo boresight-limb: %.1f deg  (esclusione %.0f deg)\n', ...
        min(ang_sun), min(ang_limb), rad2deg(ST_excl));
fprintf('Star tracker utilizzabile per il %.1f %% del tempo (solo geometria)\n', 100*mean(ST_ok));

figure('Name', ['Sensor geometry - ' fig_tag], 'Color', 'w');
plot(t_orb, ang_sun, t_orb, ang_limb, 'LineWidth', 1.5); hold on; grid on;
yline(rad2deg(ST_excl), 'k--', 'exclusion');
xlabel('Time [orbits]'); ylabel('[deg]'); legend('boresight - Sun', 'boresight - Earth limb', 'Location', 'eastoutside');
title('Star tracker boresight clearance (Terma T1, b_{ST} = (x_B + z_B)/\surd2)');
case_title(case_lbl);

% Geometria del satellite in una figura dedicata (assi grandi)
figure('Name', ['Spacecraft geometry - ' fig_tag], 'Color', 'w');
if geom_id == 1
    t_snap = 0;
    pos = {[0.02 0.04 0.70 0.84]};
else
    t_snap = [0 0.25 0.5 0.75]*T_orb;
    pos = {[0.00 0.47 0.38 0.42], [0.36 0.47 0.38 0.42], [0.00 0.02 0.38 0.42], [0.36 0.02 0.38 0.42]};
end
for j = 1:numel(t_snap)
    [~, k] = min(abs(t - t_snap(j)));
    axes('Position', pos{j});
    S_Lk = A_LN(:,:,k)*S_Nh(k,:).';                     % Sole in assi LVLH
    draw_geometry(A_BL(:,:,k), S_Lk, rho_E(k), b_ST, ST_excl, L_sc, j == 1);
    title(sprintf('t = %.2f orbits', t_orb(k)));
end
sgtitle(case_lbl, 'FontSize', 9);

%% R.7 - Model checks: each torque against its formula
err = zeros(N,5);
for k = 1:N
    Ak = A_BN(:,:,k);
    c  = r_B(k,:).'/r(k);
    if mag_id == 1
        bN = b_dp(k,:).';
    else
        bN = b_k(k,:).';
    end
    err(k,1) = norm(M_all{1}(k,:).' - mu_gg/r(k)^3*cross(c, I*c));
    err(k,2) = norm(b_N(k,:).' - bN);
    err(k,3) = norm(M_all{2}(k,:).' - cross(j_B, Ak*bN));
    err(k,4) = norm(M_all{3}(k,:).' - srp_model(S_Bh(k,:).', N_B, R, k1, k2, k3));
    if has_drag
        vB = Ak*(v_N(k,:).' - cross(w_E_vec, r_N(k,:).'));
        err(k,5) = norm(M_all{4}(k,:).' - drag_model(vB, N_B, R, k_drag));
    end
end
fprintf('\nR.7 - Model checks\n');
fprintf('Max ||M_gg   - 3mu/r^3 c x Ic||:     %.3e N m\n', max(err(:,1)));
fprintf('Max ||b_N    - %-20s||: %.3e T\n', mag_desc{mag_id}, max(err(:,2)));
fprintf('Max ||M_mag  - j_B x A b_N||:        %.3e N m\n', max(err(:,3)));
fprintf('Max ||M_srp  - sum r_i x F_i||:      %.3e N m\n', max(err(:,4)));
if has_drag
    fprintf('Max ||M_drag - v_B x sum w_i r_i||:  %.3e N m\n', max(err(:,5)));
end

figure('Name', ['Model checks - ' fig_tag], 'Color', 'w');
semilogy(t_orb, nz(err(:,[1 3 4])), 'LineWidth', 1.3); hold on; grid on;
ylim(log_limits(num2cell(err(:,[1 3 4 5]), 1)));
lg = {'||M_{gg} - formula||', '||M_{mag} - formula||', '||M_{srp} - formula||'};
if has_drag
    semilogy(t_orb, nz(err(:,5)), 'LineWidth', 1.3);
    lg{end+1} = '||M_{drag} - formula||';
end
xlabel('Time [orbits]'); ylabel('[N m]'); legend(lg, 'Location', 'eastoutside');
title('Each disturbance torque against its formula');
case_title(case_lbl);

%% Riepilogo per la revisione
fprintf('\n================ RIEPILOGO ================\n');
fprintf('Orbita SSO dawn-dusk: h = %.0f km, i = %.2f deg, RAAN = %.1f deg, T = %.1f min, beta0 = %.1f deg, ombra %.1f %%\n', ...
        h_orb/1e3, rad2deg(incl), rad2deg(RAAN), T_orb/60, beta(1), 100*mean(shadow));
fprintf('Disturbi (max): gg %.2e, mag %.2e, srp %.2e, drag %.2e N m\n', st(:,1));
fprintf('Errori numerici: | ||q|| - 1 | %.1e,  ||omega - omega_ref|| %.1e rad/s,  angolo vs riferimento %.1e deg\n', ...
        max(err_qn), max(err_wref), rad2deg(max(err_Aref)));
fprintf('Puntamento senza controllo: max %.2f deg dal nadir\n', max(off_nadir));
fprintf('Star tracker: margine min dal Sole %.1f deg, dal limb %.1f deg\n', ...
        min(ang_sun) - rad2deg(ST_excl), min(ang_limb) - rad2deg(ST_excl));

%% Funzioni locali
function b = b_dip(rN, t, k_mag, m_sign, m_tilt, m_phase0)
% campo del dipolo inclinato (slide 08, p. 10; note part 1, p. 74) [T]
w_E = 2*pi/86164.0905;
m  = m_sign*[sin(m_tilt)*cos(w_E*t + m_phase0); sin(m_tilt)*sin(w_E*t + m_phase0); cos(m_tilt)];
rn = norm(rN);  rh = rN/rn;
b  = k_mag/rn^3*(3*(m.'*rh)*rh - m);
end

function b_N = b_sh(r_N, t, G_g, H_g, N, R_ref, alpha_G0, w_E)
% Campo IGRF con sviluppo in armoniche sferiche fino all'ordine N (note part 1, pp. 72-74)
% G_g, H_g: coefficienti gia' normalizzati alla Gauss [T], riga n, colonna m + 1
% Stesso codice da usare nel MATLAB Function b_N_sh del modello Simulink
r     = norm(r_N);
dec   = asin(r_N(3)/r);                       % declinazione
ra    = atan2(r_N(2), r_N(1));                % ascensione retta
theta = pi/2 - dec;                           % colatitudine
phi   = ra - (alpha_G0 + w_E*t);              % longitudine Est da Greenwich
ct = cos(theta);  st = max(sin(theta), 1e-9); % protezione ai poli (B_phi contiene 1/sin(theta))
P  = zeros(14, 14);  dP = zeros(14, 14);      % P(n+1, m+1) = P_n,m(theta), Gauss; dimensione fissa (ordine max 13)
P(1,1) = 1;
Br = 0;  Bt = 0;  Bp = 0;
for n = 1:N
    for m = 0:n
        if n == m
            P(n+1,m+1)  = st*P(n,m);
            dP(n+1,m+1) = st*dP(n,m) + ct*P(n,m);
        else
            if n == 1
                K = 0;  P2 = 0;  dP2 = 0;
            else
                K  = ((n-1)^2 - m^2)/((2*n-1)*(2*n-3));
                P2 = P(n-1,m+1);  dP2 = dP(n-1,m+1);
            end
            P(n+1,m+1)  = ct*P(n,m+1) - K*P2;
            dP(n+1,m+1) = ct*dP(n,m+1) - st*P(n,m+1) - K*dP2;
        end
    end
    f = (R_ref/r)^(n+2);
    for m = 0:n
        cm = cos(m*phi);  sm = sin(m*phi);
        gh = G_g(n,m+1)*cm + H_g(n,m+1)*sm;
        Br = Br + f*(n+1)*gh*P(n+1,m+1);
        Bt = Bt - f*gh*dP(n+1,m+1);
        Bp = Bp - f*m*(-G_g(n,m+1)*sm + H_g(n,m+1)*cm)*P(n+1,m+1)/st;
    end
end
b_N = [(Br*cos(dec) + Bt*sin(dec))*cos(ra) - Bp*sin(ra);
       (Br*cos(dec) + Bt*sin(dec))*sin(ra) + Bp*cos(ra);
        Br*sin(dec) - Bt*cos(dec)];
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

function A = q2A(q)
% DCM dal quaternione, parte scalare q4 (slide 05, p. 11)
qv = q(1:3);  q4 = q(4);
A = (q4^2 - qv.'*qv)*eye(3) + 2*(qv*qv.') - 2*q4*skew(qv);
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

function Om = Omega_mat(w)
% matrice della cinematica dei quaternioni (slide 06, p. 6)
Om = [  0     w(3) -w(2)  w(1);
      -w(3)   0     w(1)  w(2);
       w(2) -w(1)   0     w(3);
      -w(1) -w(2) -w(3)   0  ];
end

function th = rot_angle(A)
% angolo della rotazione rappresentata da A [rad]
th = atan2(norm(A - A.', 'fro')/(2*sqrt(2)), (trace(A) - 1)/2);
end

function [T, F] = srp_model(S, N_B, R, k1, k2, k3)
% coppia e forza SRP faccia per faccia (Lab 7, Task 2), S versore del Sole in assi corpo
c  = max(N_B*S, 0);
a  = k1.*c;
b  = (k2.*c + k3).*c;
Fi = -(a*S.' + b.*N_B);
F  = sum(Fi, 1).';
T  = sum(cross(R, Fi, 2), 1).';
end

function [T, F] = drag_model(vB, N_B, R, k_drag)
% drag faccia per faccia (slide 09): F_i = -1/2 rho C_D A_i (n_i.v)+ v, v velocita' relativa in assi corpo
w = k_drag.*max(N_B*vB, 0);
F = -sum(w)*vB;
T = cross(vB, R.'*w);
end

function dy = ref_dynamics(t, y, s)
% due corpi + Eulero con i disturbi attivi + cinematica dei quaternioni
r  = y(1:3);  v = y(4:6);  w = y(7:9);  q = y(10:13);
A  = q2A(q);
rn = norm(r);  rh = r/rn;
c  = A*rh;
M  = s.sw(1)*s.mu_gg/rn^3*cross(c, s.I*c);
if s.mag_id == 1
    bN = b_dip(r, t, s.k_mag, s.m_sign, s.m_tilt, s.m_phase0);
else
    bN = b_sh(r, t, s.G_g, s.H_g, s.mag_order, s.R_ref, s.alpha_G0, s.w_E);
end
M  = M + s.sw(2)*cross(s.j_B, A*bN);
if s.sw(3)
    S = A*sun_dir(t, s.n_sun, s.eps_sun);
    M = M + srp_model(S/norm(S), s.N_B, s.R, s.k1, s.k2, s.k3);
end
if s.sw(4)
    vB = A*(v - cross([0; 0; s.w_E], r));
    M  = M + drag_model(vB, s.N_B, s.R, s.k_drag);
end
dw = s.I \ (cross(s.I*w, w) + M + s.M_c);
dq = 0.5*Omega_mat(w)*q;
dy = [v; -s.mu*r/rn^3; dw; dq];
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

function x = wrap180(x)
x = mod(x + 180, 360) - 180;
end

function s = yesno(b)
if b, s = 'si'; else, s = 'no'; end
end

function log_bars(lbl, Y)
% barre in scala logaritmica: la base parte sotto il valore minimo
v  = Y(Y > 0);
lo = 10^floor(log10(min(v)) - 0.5);  hi = 10^ceil(log10(max(v)));
b  = bar(lbl, Y);  set(gca, 'YScale', 'log');  ylim([lo hi]);
set(b, 'BaseValue', lo);  grid on;
end

function draw_geometry(A_BL, S_L, rho_E, b_ST, ST_excl, L_sc, show_legend)
% Satellite, assi corpo, boresight, Sole e nadir nella terna LVLH (x_L zenit, y_L moto, z_L normale)
% A_BL: assetto; S_L: Sole in LVLH; rho_E: raggio angolare della Terra [deg]
C   = A_BL.';                                   % colonne = assi corpo espressi in LVLH
La  = 0.45;                                     % lunghezza delle frecce [m]
hold on;
% terna LVLH di riferimento (grigio tratteggiato)
lbl_L = {'x_L zenith', 'y_L motion', 'z_L orbit normal'};
for i = 1:3
    e = zeros(3,1);  e(i) = 1;
    plot3([0 1.15*La*e(1)], [0 1.15*La*e(2)], [0 1.15*La*e(3)], '--', 'Color', [0.6 0.6 0.6], ...
          'HandleVisibility', 'off');
    text(1.2*La*e(1), 1.2*La*e(2), 1.2*La*e(3), lbl_L{i}, 'Color', [0.5 0.5 0.5], 'FontSize', 8);
end
% satellite: parallelepipedo 6U, faccia -z_B (celle solari) in blu scuro
sg = [-1 -1 -1; 1 -1 -1; 1 1 -1; -1 1 -1; -1 -1 1; 1 -1 1; 1 1 1; -1 1 1];
V  = (C*(sg.*L_sc/2).').';
F  = [1 2 3 4; 5 6 7 8; 1 2 6 5; 4 3 7 8; 1 4 8 5; 2 3 7 6];
FC = repmat([0.85 0.85 0.85], 6, 1);  FC(1,:) = [0.15 0.25 0.55];
h(1) = patch('Vertices', V, 'Faces', F, 'FaceVertexCData', FC, 'FaceColor', 'flat', ...
             'EdgeColor', 'k', 'FaceAlpha', 0.9);
% assi corpo
col = [0.85 0.1 0.1; 0.1 0.6 0.1; 0.1 0.3 0.9];
nm  = {'x_B', 'y_B', 'z_B'};
for i = 1:3
    h(1+i) = quiver3(0, 0, 0, La*C(1,i), La*C(2,i), La*C(3,i), 0, 'Color', col(i,:), 'LineWidth', 2, ...
                     'MaxHeadSize', 0.4);
    text(1.08*La*C(1,i), 1.08*La*C(2,i), 1.08*La*C(3,i), nm{i}, 'Color', col(i,:), 'FontWeight', 'bold');
end
% boresight dello star tracker e cono di esclusione
b_L  = C*b_ST;
h(5) = quiver3(0, 0, 0, La*b_L(1), La*b_L(2), La*b_L(3), 0, 'Color', [0.7 0 0.7], 'LineWidth', 2, ...
               'MaxHeadSize', 0.4);
h(6) = cone_surf(b_L, ST_excl, 0.9*La, [0.7 0 0.7], 0.15);
% Sole
h(7) = quiver3(0, 0, 0, 1.3*La*S_L(1), 1.3*La*S_L(2), 1.3*La*S_L(3), 0, 'Color', [0.95 0.65 0], ...
               'LineWidth', 2.5, 'MaxHeadSize', 0.4);
% nadir (payload in assetto nominale) e disco terrestre visto dal satellite
h(8) = quiver3(0, 0, 0, -La, 0, 0, 0, 'Color', 'k', 'LineWidth', 2, 'MaxHeadSize', 0.4);
h(9) = cone_surf([-1; 0; 0], deg2rad(rho_E), 0.9*La, [0.2 0.5 0.9], 0.12);
axis equal; axis off; axis vis3d;
lim = 0.6*[-1 1];  xlim(lim); ylim(lim); zlim(lim);
view([0.35 -1 0.45]); camup([1 0 0]);
if show_legend
    lgd = legend(h, {'6U (-z_B face: solar cells)', 'x_B', 'y_B', 'z_B', 'star tracker boresight', ...
           'exclusion cone (30 deg)', 'Sun direction', 'nadir', sprintf('Earth disk (%.0f deg)', rho_E)}, ...
           'FontSize', 9);
    lgd.Position(1:2) = [0.76 0.35];                % legenda a destra, fuori dagli assi
end
end

function h = cone_surf(ax, half_angle, len, col, alpha_f)
% cono con vertice nell'origine, asse ax e semiapertura half_angle [rad]
ax = ax(:)/norm(ax);
u  = cross(ax, [1; 0; 0]);  if norm(u) < 1e-6, u = cross(ax, [0; 1; 0]); end
u  = u/norm(u);  v = cross(ax, u);
ph = linspace(0, 2*pi, 40);
rim = len*(cos(half_angle)*ax + sin(half_angle)*(u*cos(ph) + v*sin(ph)));
X = [zeros(1, 40); rim(1,:)];  Y = [zeros(1, 40); rim(2,:)];  Z = [zeros(1, 40); rim(3,:)];
h = surf(X, Y, Z, 'FaceColor', col, 'EdgeColor', 'none', 'FaceAlpha', alpha_f);
end

function x = nz(x)
% valori nulli (zero esatto) -> NaN: in scala log non schiacciano l'asse
x(x <= 0) = NaN;
end

function lim = log_limits(X)
% limiti in scala log dal 1 percentile al massimo dei valori positivi, arrotondati alle decadi
lo = inf;  hi = 0;
for j = 1:numel(X)
    v = sort(X{j}(X{j} > 0));
    if isempty(v), continue; end
    lo = min(lo, v(max(1, ceil(0.01*numel(v)))));
    hi = max(hi, v(end));
end
if ~isfinite(lo), lim = [1e-12 1]; return; end
lim = 10.^[floor(log10(lo)), ceil(log10(hi))];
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

function M = get_mat(ts)
M = ts.Data;
if ismatrix(M) && size(M,2) == 9 && size(M,1) ~= 3
    M = reshape(M.', 3, 3, []);
end
end
