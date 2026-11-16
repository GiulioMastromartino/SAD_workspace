function r = qraukf_model_parity_all(varargin)
%QRAUKF_MODEL_PARITY_ALL  Run every golden scenario through qraukf_port.slx.
%
%   qraukf_model_parity_all
%   qraukf_model_parity_all('Rebuild', true)   % rebuild once, then reuse
%
% The first scenario builds the model; the rest reuse it, changing only the
% sample time and the external input, exactly like qraukf_parity.m does for the
% block-level gate.

    cases = {'imu_adapt', 'actuator_fixed', 'hybrid_gated', 'reject_storm', ...
             'disturbance_ff', 'jae_open', 'disabled', 'tight_gate', ...
             'huber_band'};

    p = inputParser;
    p.addParameter('Rebuild', false, @(x) islogical(x) || isnumeric(x));
    p.parse(varargin{:});
    opt = p.Results;

    fprintf('\n=== qraukf_port.slx parity gate ===\n');
    ok = true;
    r = struct('name', cases, 'ok', true);
    for k = 1:numel(cases)
        try
            qraukf_model_parity(cases{k}, 'Rebuild', opt.Rebuild && k == 1);
        catch e
            fprintf(2, '%s FAILED: %s\n', cases{k}, e.message);
            ok = false;
            r(k).ok = false;
        end
    end

    if ok
        fprintf('\nPASS: the Simulink model reproduces every golden trace.\n');
    else
        fprintf(2, '\nFAIL: at least one scenario deviates.\n');
        error('qraukf:model:mismatch', 'model parity gate failed');
    end
end
