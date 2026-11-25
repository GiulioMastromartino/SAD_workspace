% decompose_qraukf_all.m — Add all base-block decomposition levels
%
% Run this to add all decomposition levels to qraukf_port_blocks.slx

function decompose_qraukf_all()
    here  = fileparts(mfilename('fullpath'));
    port  = fileparts(here);
    mdl   = 'qraukf_port_blocks';
    slx   = fullfile(port, [mdl '.slx']);

    addpath(fullfile(port, 'parts'));
    qraukf_buses();

    if bdIsLoaded(mdl)
        close_system(mdl, 0);
    end
    load_system(slx);

    add_weights(mdl);
    add_radapt(mdl);
    add_coast(mdl);
    add_ratesrc(mdl);
    add_terma(mdl);
    add_nomrate(mdl);

    save_system(mdl, slx);
    fprintf('All decomposition levels added. Saved to %s\n', slx);
    close_system(mdl, 0);
end

% ---------------------------------------------------------------------------
function add_weights(mdl)
    if getSimulinkBlockHandle([mdl '/UkfWeights']) ~= 0
        return;
    end
    add_block('simulink/Ports & Subsystems/Subsystem', [mdl '/UkfWeights'], ...
              'Position', [50 50 450 250]);
    add_block('simulink/Sources/Constant', [mdl '/UkfWeights/alpha'], ...
              'Value', 'qraukf_par.alpha', 'Position', [20 20 50 50]);
    add_block('simulink/Sources/Constant', [mdl '/UkfWeights/beta'], ...
              'Value', 'qraukf_par.beta', 'Position', [20 70 50 100]);
    add_block('simulink/Sources/Constant', [mdl '/UkfWeights/kappa'], ...
              'Value', 'qraukf_par.kappa', 'Position', [20 120 50 150]);
    add_block('simulink/Sources/Constant', [mdl '/UkfWeights/kN'], ...
              'Value', '6', 'Position', [20 170 50 200]);
    add_block('simulink/Math Operations/Product', [mdl '/UkfWeights/alpha2'], ...
              'Inputs', '**', 'Position', [80 20 110 50]);
    add_block('simulink/Math Operations/Sum', [mdl '/UkfWeights/kN_kappa'], ...
              'Inputs', '++', 'Position', [80 70 110 100]);
    add_block('simulink/Math Operations/Product', [mdl '/UkfWeights/lambda_mul'], ...
              'Position', [140 20 170 50]);
    add_block('simulink/Math Operations/Sum', [mdl '/UkfWeights/lambda'], ...
              'Inputs', '+-', 'Position', [200 20 230 50]);
    add_block('simulink/Math Operations/Sum', [mdl '/UkfWeights/c'], ...
              'Inputs', '++', 'Position', [260 20 290 50]);
    add_block('simulink/Math Operations/Product', [mdl '/UkfWeights/wM1'], ...
              'Inputs', '*/', 'Position', [320 20 350 50]);
    add_block('simulink/Math Operations/Sum', [mdl '/UkfWeights/wC1_base'], ...
              'Inputs', '+-', 'Position', [260 70 290 100]);
    add_block('simulink/Math Operations/Sum', [mdl '/UkfWeights/wC1'], ...
              'Inputs', '++', 'Position', [380 20 410 50]);
    add_block('simulink/Math Operations/Product', [mdl '/UkfWeights/2c'], ...
              'Inputs', '**', 'Position', [260 120 290 150]);
    add_block('simulink/Math Operations/Product', [mdl '/UkfWeights/wMi'], ...
              'Inputs', '*/', 'Position', [380 120 410 150]);

    add_line([mdl '/UkfWeights'], 'alpha/1', 'alpha2/1', 'autorouting', 'on');
    add_line([mdl '/UkfWeights'], 'alpha/1', 'alpha2/2', 'autorouting', 'on');
    add_line([mdl '/UkfWeights'], 'kN/1', 'kN_kappa/1', 'autorouting', 'on');
    add_line([mdl '/UkfWeights'], 'kappa/1', 'kN_kappa/2', 'autorouting', 'on');
    add_line([mdl '/UkfWeights'], 'alpha2/1', 'lambda_mul/1', 'autorouting', 'on');
    add_line([mdl '/UkfWeights'], 'kN_kappa/1', 'lambda_mul/2', 'autorouting', 'on');
    add_line([mdl '/UkfWeights'], 'lambda_mul/1', 'lambda/1', 'autorouting', 'on');
    add_line([mdl '/UkfWeights'], 'kN/1', 'lambda/2', 'autorouting', 'on');
    add_line([mdl '/UkfWeights'], 'kN/1', 'c/1', 'autorouting', 'on');
    add_line([mdl '/UkfWeights'], 'lambda/1', 'c/2', 'autorouting', 'on');
    add_line([mdl '/UkfWeights'], 'lambda/1', 'wM1/1', 'autorouting', 'on');
    add_line([mdl '/UkfWeights'], 'c/1', 'wM1/2', 'autorouting', 'on');
    add_line([mdl '/UkfWeights'], 'alpha2/1', 'wC1_base/1', 'autorouting', 'on');
    add_line([mdl '/UkfWeights'], 'beta/1', 'wC1_base/2', 'autorouting', 'on');
    add_line([mdl '/UkfWeights'], 'wM1/1', 'wC1/1', 'autorouting', 'on');
    add_line([mdl '/UkfWeights'], 'wC1_base/1', 'wC1/2', 'autorouting', 'on');
    add_line([mdl '/UkfWeights'], 'c/1', '2c/1', 'autorouting', 'on');
    add_line([mdl '/UkfWeights'], 'c/1', '2c/2', 'autorouting', 'on');
    add_line([mdl '/UkfWeights'], '2c/1', 'wMi/1', 'autorouting', 'on');
    add_line([mdl '/UkfWeights'], '2c/1', 'wMi/2', 'autorouting', 'on');

    fprintf('  UkfWeights added\n');
end

% ---------------------------------------------------------------------------
function add_radapt(mdl)
    if getSimulinkBlockHandle([mdl '/RAdapt']) ~= 0
        return;
    end
    add_block('simulink/Ports & Subsystems/Subsystem', [mdl '/RAdapt'], ...
              'Position', [50 300 450 500]);
    add_block('simulink/Sources/Constant', [mdl '/RAdapt/rho'], ...
              'Value', 'qraukf_par.rho', 'Position', [20 20 50 50]);
    add_block('simulink/Sources/Constant', [mdl '/RAdapt/one_minus_rho'], ...
              'Value', '1 - qraukf_par.rho', 'Position', [20 70 50 100]);
    add_block('simulink/Sources/Constant', [mdl '/RAdapt/r_min'], ...
              'Value', 'qraukf_par.r_min', 'Position', [20 120 50 150]);
    add_block('simulink/Sources/Constant', [mdl '/RAdapt/r_max'], ...
              'Value', 'qraukf_par.r_max', 'Position', [20 170 50 200]);
    add_block('simulink/Math Operations/Product', [mdl '/RAdapt/one_minus_rho_rdiag'], ...
              'Position', [80 20 110 50]);
    add_block('simulink/Math Operations/Product', [mdl '/RAdapt/innov_sq'], ...
              'Position', [80 70 110 100]);
    add_block('simulink/Math Operations/Sum', [mdl '/RAdapt/rho_term'], ...
              'Inputs', '++', 'Position', [140 70 170 100]);
    add_block('simulink/Math Operations/Product', [mdl '/RAdapt/rho_scaled'], ...
              'Position', [200 70 230 100]);
    add_block('simulink/Math Operations/Sum', [mdl '/RAdapt/ewma'], ...
              'Inputs', '++', 'Position', [260 20 290 100]);
    add_block('simulink/Signal Routing/MinMax', [mdl '/RAdapt/clamp_min'], ...
              'Inputs', '2', 'Position', [320 20 350 50]);
    add_block('simulink/Signal Routing/MinMax', [mdl '/RAdapt/clamp_max'], ...
              'Inputs', '2', 'Position', [380 20 410 50]);

    add_line([mdl '/RAdapt'], 'one_minus_rho/1', 'one_minus_rho_rdiag/1', 'autorouting', 'on');
    add_line([mdl '/RAdapt'], 'r_min/1', 'clamp_min/1', 'autorouting', 'on');
    add_line([mdl '/RAdapt'], 'ewma/1', 'clamp_min/2', 'autorouting', 'on');
    add_line([mdl '/RAdapt'], 'clamp_min/1', 'clamp_max/1', 'autorouting', 'on');
    add_line([mdl '/RAdapt'], 'r_max/1', 'clamp_max/2', 'autorouting', 'on');

    fprintf('  RAdaptation added\n');
end

% ---------------------------------------------------------------------------
function add_coast(mdl)
    if getSimulinkBlockHandle([mdl '/DropoutCoast']) ~= 0
        return;
    end
    add_block('simulink/Ports & Subsystems/Subsystem', [mdl '/DropoutCoast'], ...
              'Position', [50 550 450 750]);
    add_block('simulink/Sources/Constant', [mdl '/DropoutCoast/coast_inflate'], ...
              'Value', 'qraukf_par.coast_inflate', 'Position', [20 20 50 50]);
    add_block('simulink/Sources/Constant', [mdl '/DropoutCoast/cap'], ...
              'Value', 'qraukf_par.coast_cap', 'Position', [20 70 50 100]);
    add_block('simulink/Math Operations/Product', [mdl '/DropoutCoast/P_inflated'], ...
              'Inputs', '**', 'Position', [80 20 110 50]);
    add_block('simulink/Math Operations/Sum', [mdl '/DropoutCoast/step_plus1'], ...
              'Inputs', '++', 'Position', [80 70 110 100]);
    add_block('simulink/Signal Routing/MinMax', [mdl '/DropoutCoast/step_cap'], ...
              'Inputs', '2', 'Position', [140 70 170 100]);
    add_block('simulink/Signal Routing/Switch', [mdl '/DropoutCoast/coasting'], ...
              'Position', [200 20 230 50]);

    fprintf('  DropoutCoast added\n');
end

% ---------------------------------------------------------------------------
function add_ratesrc(mdl)
    if getSimulinkBlockHandle([mdl '/RateSourceSwitch']) ~= 0
        return;
    end
    add_block('simulink/Signal Routing/Switch', [mdl '/RateSourceSwitch'], ...
              'Position', [50 800 250 900]);
    fprintf('  RateSourceSwitch added\n');
end

% ---------------------------------------------------------------------------
function add_terma(mdl)
    if getSimulinkBlockHandle([mdl '/TermaT1']) ~= 0
        return;
    end
    add_block('simulink/Ports & Subsystems/Subsystem', [mdl '/TermaT1'], ...
              'Position', [50 950 450 1150]);
    add_block('simulink/Sources/Constant', [mdl '/TermaT1/exclusion_cos'], ...
              'Value', 'cos(qraukf_par.sun_exclusion_deg * pi/180)', 'Position', [20 20 50 50]);
    add_block('simulink/Signal Routing/Switch', [mdl '/TermaT1/sun_check'], ...
              'Position', [80 20 110 50]);
    add_block('simulink/Sources/Constant', [mdl '/TermaT1/band1_threshold'], ...
              'Value', '0.00872665', 'Position', [20 70 50 100]);
    add_block('simulink/Sources/Constant', [mdl '/TermaT1/band2_threshold'], ...
              'Value', '0.0261799', 'Position', [20 120 50 150]);
    add_block('simulink/Sources/Constant', [mdl '/TermaT1/band1_sigma'], ...
              'Value', '2.8e-6', 'Position', [20 170 50 200]);
    add_block('simulink/Sources/Constant', [mdl '/TermaT1/band2_sigma'], ...
              'Value', '8.1e-6', 'Position', [20 220 50 250]);
    add_block('simulink/Sources/Constant', [mdl '/TermaT1/band3_sigma'], ...
              'Value', '2.9e-5', 'Position', [20 270 50 300]);
    add_block('simulink/Signal Routing/Switch', [mdl '/TermaT1/rate_band1'], ...
              'Position', [80 70 110 100]);
    add_block('simulink/Signal Routing/Switch', [mdl '/TermaT1/rate_band2'], ...
              'Position', [140 70 170 100]);
    fprintf('  TermaT1 added\n');
end

% ---------------------------------------------------------------------------
function add_nomrate(mdl)
    if getSimulinkBlockHandle([mdl '/NomRate']) ~= 0
        return;
    end
    add_block('simulink/Ports & Subsystems/Subsystem', [mdl '/NomRate'], ...
              'Position', [50 1200 450 1400]);
    add_block('simulink/Sources/Constant', [mdl '/NomRate/I'], ...
              'Value', 'qraukf_par.inertia', 'Position', [20 20 50 50]);
    add_block('simulink/Math Operations/Product', [mdl '/NomRate/I_omega'], ...
              'Position', [80 20 110 50]);
    add_block('simulink/Math Operations/Cross Product', [mdl '/NomRate/gyro'], ...
              'Position', [140 20 170 50]);
    add_block('simulink/Math Operations/Sum', [mdl '/NomRate/torque_net'], ...
              'Inputs', '+-', 'Position', [200 20 230 50]);
    add_block('simulink/Math Operations/Product', [mdl '/NomRate/omega_dot'], ...
              'Position', [260 20 290 50]);
    add_block('simulink/Continuous/Integrator', [mdl '/NomRate/omega_nom'], ...
              'Position', [320 20 350 50]);
    fprintf('  NominalRateModel added\n');
end