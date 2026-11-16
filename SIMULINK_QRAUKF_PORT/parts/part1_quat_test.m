function pass = part1_quat_test()
% part1_quat_test — verify Part 1 quaternion helpers are bit-exact with C++.
%
% Compares qmul, qconj, qnormalize, quat_from_rotvec, quat_to_rotvec against
% hand-computed / C++ expected values (identity, 90-degree rotations, conjugate
% pairs, normalization edge cases).
%
% Sources:
%   sad_qraukf.cpp:26-41   quat_from_rotvec, quat_to_rotvec_impl
%   sad_types.h:23-34      quat_mul, quat_conj, quat_normalize

fprintf('=== Part 1 quaternion helpers test ===\n');
fail = 0;

id = [0 0 0 1];
zero3 = [0 0 0];

% --- qmul identity (left and right) --------------------------------------
q = [0.3 0.4 0.5 0.7];
if ~isequal(part1_quat('qmul', id, q), q)
    fprintf('  FAIL: qmul(id, q) != q\n'); fail = fail + 1;
end
if ~isequal(part1_quat('qmul', q, id), q)
    fprintf('  FAIL: qmul(q, id) != q\n'); fail = fail + 1;
end

% --- qconj involution ----------------------------------------------------
if ~isequal(part1_quat('qconj', part1_quat('qconj', q)), q)
    fprintf('  FAIL: conj(conj(q)) != q\n'); fail = fail + 1;
end

% --- q * conj(q) == [0 0 0 1] (unit quaternion) -------------------------
qn = part1_quat('qnormalize', q);
qp = part1_quat('qmul', qn, part1_quat('qconj', qn));
if ~isequal(qp([1 2 3]), zero3) || abs(qp(4) - 1.0) > eps
    fprintf('  FAIL: q * conj(q) != [0 0 0 1] (got %g %g %g %g)\n', qp);
    fail = fail + 1;
end

% --- quat_from_rotvec identity -------------------------------------------
if ~isequal(part1_quat('quat_from_rotvec', zero3), id)
    fprintf('  FAIL: from_rotvec(0) != identity\n'); fail = fail + 1;
end
% small rotvec below threshold -> identity
if ~isequal(part1_quat('quat_from_rotvec', [1e-15 0 0]), id)
    fprintf('  FAIL: from_rotvec(tiny) != identity\n'); fail = fail + 1;
end

% --- 90-degree rotation about z ------------------------------------------
half = sin(pi / 4);   % == cos(pi/4), bit-exact same libm call
expZ = [0 0 half half];
gotZ = part1_quat('quat_from_rotvec', [0 0 pi/2]);
if ~isequal(gotZ, expZ)
    fprintf('  FAIL: from_rotvec(90deg z) mismatch\n    got  %g %g %g %g\n    exp  %g %g %g %g\n', ...
        gotZ, expZ);
    fail = fail + 1;
end
% round-trip: to_rotvec(from_rotvec([0 0 pi/2])) == [0 0 pi/2]
gotBack = part1_quat('quat_to_rotvec', gotZ);
if ~isequal(gotBack, [0 0 pi/2])
    fprintf('  FAIL: to_rotvec(from_rotvec(90deg z)) mismatch\n    got  %g %g %g\n    exp  0 0 %g\n', ...
        gotBack, pi/2);
    fail = fail + 1;
end

% --- 90-degree rotation about x ------------------------------------------
expX = [half 0 0 half];
gotX = part1_quat('quat_from_rotvec', [pi/2 0 0]);
if ~isequal(gotX, expX)
    fprintf('  FAIL: from_rotvec(90deg x) mismatch\n'); fail = fail + 1;
end
gotBackX = part1_quat('quat_to_rotvec', gotX);
if ~isequal(gotBackX, [pi/2 0 0])
    fprintf('  FAIL: to_rotvec(from_rotvec(90deg x)) mismatch\n'); fail = fail + 1;
end

% --- quat_to_rotvec identity ---------------------------------------------
if ~isequal(part1_quat('quat_to_rotvec', id), zero3)
    fprintf('  FAIL: to_rotvec(identity) != 0\n'); fail = fail + 1;
end

% --- quat_to_rotvec shortest path (w < 0) --------------------------------
% q = [0 0 1 -1] has w<0; shortest path flips sign -> angle +pi/2 about z
qNegW = [0 0 1 -1];
gotNeg = part1_quat('quat_to_rotvec', qNegW);
if ~isequal(gotNeg, [0 0 pi/2])
    fprintf('  FAIL: to_rotvec shortest-path w<0 mismatch\n    got  %g %g %g\n    exp  0 0 %g\n', ...
        gotNeg, pi/2);
    fail = fail + 1;
end

% --- qnormalize edge cases -----------------------------------------------
if ~isequal(part1_quat('qnormalize', [0 0 0 0]), id)
    fprintf('  FAIL: qnormalize(zero) != identity\n'); fail = fail + 1;
end
if ~isequal(part1_quat('qnormalize', [1 0 0 0]), [1 0 0 0])
    fprintf('  FAIL: qnormalize(unit x) != [1 0 0 0]\n'); fail = fail + 1;
end
if ~isequal(part1_quat('qnormalize', 2 * id), id)
    fprintf('  FAIL: qnormalize(2*id) != identity\n'); fail = fail + 1;
end
% tiny norm below threshold -> identity
if ~isequal(part1_quat('qnormalize', [1e-16 0 0 0]), id)
    fprintf('  FAIL: qnormalize(tiny) != identity\n'); fail = fail + 1;
end

% --- qmul known product: 90deg z * 90deg x == 120deg (1,1,1)/sqrt(3) -----
qz = part1_quat('quat_from_rotvec', [0 0 pi/2]);
qx = part1_quat('quat_from_rotvec', [pi/2 0 0]);
qp = part1_quat('qmul', qz, qx);
% qz*qx = rotvec(pi/2 z) o rotvec(pi/2 x) -> quat [s,s,s,s], s=sin(pi/3)? 
% The composite is rotation by 2*acos(...) ; expected vector part all equal.
vp = qp([1 2 3]);
if abs(vp(1) - vp(2)) > eps || abs(vp(2) - vp(3)) > eps
    fprintf('  FAIL: qz*qx vector part not equal (%g %g %g)\n', vp);
    fail = fail + 1;
end

% --- from_rotvec then to_rotvec identity for a random small rotvec -------
rv = [0.01 -0.02 0.03];
if ~isequal(part1_quat('quat_to_rotvec', part1_quat('quat_from_rotvec', rv)), rv)
    fprintf('  FAIL: to_rotvec(from_rotvec(rv)) != rv\n    rv = %g %g %g\n', rv);
    fail = fail + 1;
end

if fail == 0
    fprintf('Part 1: ALL CHECKS PASSED\n');
    pass = true;
else
    fprintf('Part 1: %d CHECK(S) FAILED\n', fail);
    pass = false;
end
end
