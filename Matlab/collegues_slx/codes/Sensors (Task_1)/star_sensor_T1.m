function [S_m, n_st, valid, w_deg, ang] = star_sensor_T1(A_BN, w_B, S_N, r_N, st)
%#codegen
% Star sensor Terma T1 - catalogo e validita' (Lab 9, Task 1).
% Chiamata dal MATLAB Function block "Catalogue_Validity" nel subsystem Star_Sensor del modello
% G72_sensors, a tempo discreto (sample time st.Ts, dato dagli ZOH a monte).
% La funzione NON aggiunge errori: bias e rumore sono blocchi Simulink a valle.
%
% Ingressi (campionati):  A_BN [3x3], w_B [3x1 rad/s], S_N direzione del Sole [3x1], r_N [3x1 m]
% Parametro:              st (struct del workspace, scope "Parameter")
% Uscite:   S_m   [3 x n_max]  stelle del catalogo nel FOV, assi N (colonne oltre n_st nulle)
%           n_st               numero di stelle nel FOV
%           valid              1 = misura valida
%           w_deg              |omega| [deg/s] (ingresso della Lookup Table del rumore)
%           ang   [2 x 1]      angolo boresight-Sole e boresight-lembo terrestre [deg]

persistent k_ok
if isempty(k_ok)
    k_ok = 0;                            % immagini buone consecutive (acquisizione lost-in-space)
end

% 1) Boresight in N: terza riga di A_SN = A_SB A_BN
A_SN = st.A_SB*A_BN;
b_N  = A_SN(3,:).';

% 2) Stelle del catalogo nel FOV (cono di semiapertura FOV/2 attorno al boresight)
nm   = st.n_max;
S_m  = zeros(3, nm);
n_st = 0;
cosF = cos(st.fov_half);
for i = 1:size(st.cat, 2)
    if b_N.'*st.cat(:,i) > cosF && n_st < nm
        n_st = n_st + 1;
        S_m(:,n_st) = st.cat(:,i);
    end
end

% 3) Grandezze che decidono se il sensore puo' lavorare
w_deg   = norm(w_B)*180/pi;
c_sun   = b_N.'*S_N/norm(S_N);
ang_sun = acos(min(1, max(-1, c_sun)));                      % boresight-Sole [rad]
r       = norm(r_N);
c_nad   = -b_N.'*r_N/r;
ang_lim = acos(min(1, max(-1, c_nad))) - asin(st.R_E/r);     % boresight-lembo terrestre [rad]
ang     = [ang_sun; ang_lim]*180/pi;

% 4) Validita' e tempo di acquisizione
ok_now = (w_deg < st.w_max) && (ang_sun > st.excl_sun) && (ang_lim > st.excl_earth) && (n_st >= st.n_min);
if ok_now
    k_ok = k_ok + 1;
else
    k_ok = 0;
end
valid = double(k_ok >= st.k_acq);
end
