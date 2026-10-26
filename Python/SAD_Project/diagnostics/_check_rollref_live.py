"""Decisive check: is the embedded (Heyoka) track roll reference frozen or live?

Source facts:
  * sad_mission_batch.cpp:254 computes `frozen_roll` and :270 passes it as
    init.roll_ref.
  * sad_dynamics_heyoka_track.cpp:63 builds the reference from R10,R11,R12
    (the CURRENT body +Y axis in inertial) -- a live, state-dependent
    reference.  reset() writes init.roll_ref into params[0..2], but
    build_system() only reads params[3..22] -> params[0..2] are dead.

This script (a) uses the real C++ sun_pointing_quaternion binding to build the
closed-loop reference, (b) ports the embedded construction, and (c) compares
them over a wide set of attitudes.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'python'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import numpy as np
import sad_py

rng = np.random.default_rng(0)

def quat_to_dcm(q):
    return np.array(sad_py.quat_to_dcm(list(q))).reshape(3, 3)

def dcm_to_quat(R):
    """Port of sad::dcm_to_quat (sad_types.h:53-73)."""
    S = R.T
    tr = S[0, 0] + S[1, 1] + S[2, 2]
    if tr > 0:
        s = 2*np.sqrt(tr+1); q = np.array([(S[2,1]-S[1,2])/s, (S[0,2]-S[2,0])/s, (S[1,0]-S[0,1])/s, 0.25*s])
    elif S[0, 0] > S[1, 1] and S[0, 0] > S[2, 2]:
        s = 2*np.sqrt(1+S[0,0]-S[1,1]-S[2,2]); q = np.array([0.25*s, (S[0,1]+S[1,0])/s, (S[0,2]+S[2,0])/s, (S[2,1]-S[1,2])/s])
    elif S[1, 1] > S[2, 2]:
        s = 2*np.sqrt(1+S[1,1]-S[0,0]-S[2,2]); q = np.array([(S[0,1]+S[1,0])/s, 0.25*s, (S[1,2]+S[2,1])/s, (S[0,2]-S[2,0])/s])
    else:
        s = 2*np.sqrt(1+S[2,2]-S[0,0]-S[1,1]); q = np.array([(S[0,2]+S[2,0])/s, (S[1,2]+S[2,1])/s, 0.25*s, (S[1,0]-S[0,1])/s])
    return qnorm(q)

def qnorm(q):
    q = np.asarray(q, float); return q/np.linalg.norm(q)

def qmul(a, b):
    return np.array(sad_py.quat_mul(list(a), list(b)))

def qerr_deg(q1, q2):
    e = qmul(q1, np.array([-q2[0], -q2[1], -q2[2], q2[3]]))
    return np.degrees(2*np.arctan2(np.linalg.norm(e[:3]), abs(e[3])))

def closed_ref(q, sun):
    """Exactly what sad_single_run.cpp:457 + sad_env_sun.cpp do."""
    R = quat_to_dcm(q)
    roll_ref = R.T @ np.array([0.0, 1.0, 0.0])     # body frame (transposed!)
    return np.array(sad_py.sun_pointing_quaternion(list(sun), list(roll_ref)))

def embedded_ref(q, sun):
    """Port of sad_dynamics_heyoka_track.cpp:61-95 (live reference)."""
    R = quat_to_dcm(q)
    sx, sy, sz = sun
    rrx, rry, rrz = R[1, :]                          # body +Y in inertial
    dotr = rrx*sx + rry*sy + rrz*sz
    rxp, ryp, rzp = rrx-dotr*sx, rry-dotr*sy, rrz-dotr*sz
    rpn = np.sqrt(rxp*rxp+ryp*ryp+rzp*rzp+1e-24)
    rxu, ryu, rzu = rxp/rpn, ryp/rpn, rzp/rpn
    uzx, uzy, uzz = sy*rzu-sz*ryu, sz*rxu-sx*rzu, sx*ryu-sy*rxu
    zpn = np.sqrt(uzx*uzx+uzy*uzy+uzz*uzz+1e-24)
    uzx, uzy, uzz = uzx/zpn, uzy/zpn, uzz/zpn
    yx, yy, yz = uzy*sz-uzz*sy, uzz*sx-uzx*sz, uzx*sy-uzy*sx
    T = np.array([[sx, sy, sz], [yx, yy, yz], [uzx, uzy, uzz]])
    return dcm_to_quat(T)

print('=== do the two reference constructions agree? (random attitudes) ===')
diffs = []
for _ in range(2000):
    q = rng.normal(size=4); q = qnorm(q)
    sun = rng.normal(size=3); sun /= np.linalg.norm(sun)
    c = closed_ref(q, sun)
    e = embedded_ref(q, sun)
    diffs.append(qerr_deg(c, e))
diffs = np.array(diffs)
print(f'  angle(closed_ref, embedded_ref): mean {diffs.mean():.4f} deg, '
      f'median {np.median(diffs):.4f} deg, p95 {np.percentile(diffs,95):.4f} deg, '
      f'max {diffs.max():.4f} deg')
print(f'  fraction within 0.5 deg: {np.mean(diffs < 0.5)*100:.1f}%')

print()
print('=== sun-pointing attitudes (what the track phase actually sees) ===')
YEAR = 365.25*86400.0

def attitude_pointing_at(sun, roll_deg):
    """DCM with row0 = sun, body +Y rolled about the sun axis."""
    x = sun/np.linalg.norm(sun)
    tmp = np.array([0.0, 0.0, 1.0])
    if abs(np.dot(tmp, x)) > 0.9:
        tmp = np.array([0.0, 1.0, 0.0])
    r = tmp - np.dot(tmp, x)*x; r /= np.linalg.norm(r)
    z = np.cross(x, r); z /= np.linalg.norm(z)
    y = np.cross(z, x)
    M = np.vstack([x, y, z])
    cr, sr = np.cos(np.radians(roll_deg)), np.sin(np.radians(roll_deg))
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    return Rx @ M

for t in (500.0, 5000.0):
    ang = 2*np.pi*t/YEAR + 0.5*np.pi
    sun = np.array([np.cos(ang), np.sin(ang), 0.0])
    for roll in (0, 30, 90, 180):
        R = attitude_pointing_at(sun, roll)
        q = dcm_to_quat(R)
        c = closed_ref(q, sun); e = embedded_ref(q, sun)
        print(f'  t={t:6.0f} roll={roll:4.0f}: |closed-emb| = {qerr_deg(c,e):9.5f} deg   '
              f'|closed-att| = {qerr_deg(c,q):8.3f} deg   |emb-att| = {qerr_deg(e,q):8.3f} deg')
