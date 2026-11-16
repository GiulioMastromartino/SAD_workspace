function [coasting, coast_steps_out, P_out] = part7_coast(q_valid_eff, initialized, coast_steps, coast_cap, coast_inflate, P)
%#codegen
%
% Part 7 — Dropout coast
% Traces: sad_qraukf.cpp:491-502
%
% if !q_valid_eff && initialized:
%   coast_steps = min(coast_steps + 1, max(coast_cap, 1))
%   if coast_steps <= max(coast_cap, 1) && coast_inflate > 1:
%     P.topLeft(3,3) *= coast_inflate
%     P.bottomRight(3,3) *= coast_inflate
%     coasting = true
%   else
%     coast_steps = 0
% else if q_valid_eff:
%   coast_steps = 0
%
% Inputs: q_valid_eff(bool), initialized(bool), coast_steps(int), coast_cap(double),
%         coast_inflate(double), P(6x6)
% Outputs: coasting(bool), coast_steps_out(int), P_out(6x6)

    cap = max(coast_cap, 1.0);
    coasting = false;

    if ~q_valid_eff && initialized
        coast_steps = min(coast_steps + 1, cap);
        if coast_steps <= cap && coast_inflate > 1.0
            P(1:3, 1:3) = P(1:3, 1:3) * coast_inflate;
            P(4:6, 4:6) = P(4:6, 4:6) * coast_inflate;
            P = 0.5 * (P + P.');
            coasting = true;
        else
            coast_steps = 0;
        end
    elseif q_valid_eff
        coast_steps = 0;
    end

    coast_steps_out = coast_steps;
    P_out = P;
end
