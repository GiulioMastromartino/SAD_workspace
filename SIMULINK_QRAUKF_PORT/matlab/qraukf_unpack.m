function u = qraukf_unpack(r)
%#codegen
%QRAUKF_UNPACK  One recorded trace row -> QraUkfInput bus.
%
%   r is the golden CSV row without the leading step index, i.e. columns 2..23
%   of golden/out/<scenario>_in.csv, so 22 numbers in this order:
%
%     1-3   omega_meas [rad/s]          12    dt            [s]
%     4-7   q_meas (w,x,y,z)            13    st_rate       [rad/s^2]
%     8     q_valid                     14-16 sun_dir_b
%     9-11  torque_cmd [N m]            17    sun_exclusion_deg
%                                       18    meas_sigma
%                                       19-21 r_orbit_i
%                                       22    disturbance_enabled
%
% Why the model takes a numeric row instead of a bus Inport: a root Inport
% typed with a Simulink.Bus object cannot be fed from the MATLAB workspace in
% this release -- the external-input loader rejects the struct array that a bus
% needs ("the values field ... must be a built-in numeric, logical, ... type").
% Keeping the boundary numeric and assembling the bus in the diagram also makes
% the CSV layout explicit, which is what the harness replays.
%
% Fields are assigned in QraUkfInput element order: a MATLAB Function block
% requires the struct fields to be created in the order the bus declares them.
% The vectors are built as columns to match the bus dimensions [3 1] / [4 1].

u.omega_meas          = [r(1); r(2); r(3)];
u.q_meas              = [r(4); r(5); r(6); r(7)];
u.q_valid             = r(8) ~= 0.0;
u.torque_cmd          = [r(9); r(10); r(11)];
u.dt                  = r(12);
u.st_rate             = r(13);
u.sun_dir_b           = [r(14); r(15); r(16)];
u.sun_exclusion_deg   = r(17);
u.meas_sigma          = r(18);
u.r_orbit_i           = [r(19); r(20); r(21)];
u.disturbance_enabled = r(22) ~= 0.0;
end
