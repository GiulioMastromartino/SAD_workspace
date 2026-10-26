"""Why does the CORRECT pair allocator (thruster_mode 2) fail the detumble
phase while the broken clamp allocator (mode 0) passes?

The project gains were tuned against the half-authority plant produced by the
mode-0 clamp bug.  This script simulates the detumble phase in Python with the
same controller, integrator (RK4, dt=0.1) and both allocators, and finds the
authority threshold at which each one goes unstable.
"""
import numpy as np

# ---- geometry / inertia (core/config.py) ----
MASS = 8.0
LX, LY, LZ = 0.10, 0.20, 0.30
I = np.array([MASS/12*(LY**2+LZ**2), MASS/12*(LX**2+LZ**2), MASS/12*(LX**2+LY**2)])
INVI = 1.0/I
POS = np.array([[0.05,0.10,0],[0.05,-0.10,0],[-0.05,0.10,0],[-0.05,-0.10,0],
                [0.05,0,0.15],[-0.05,0,0.15],[0.05,0,-0.15],[-0.05,0,-0.15],
                [0,0.10,0.15],[0,0.10,-0.15],[0,-0.10,0.15],[0,-0.10,-0.15]])
DIR = np.array([[-1,0,0],[-1,0,0],[1,0,0],[1,0,0],[0,0,-1],[0,0,-1],[0,0,1],[0,0,1],
                [0,-1,0],[0,-1,0],[0,1,0],[0,1,0]], float)
TAU = np.cross(POS, DIR)
TMAX = np.full(12, 0.5)
A = np.vstack([DIR.T, TAU.T])          # 6x12
AP = np.linalg.pinv(A)

K, P, KI = 5.339150251994063, 0.8828143280025442, 0.027321708852311766
TAU_MAX = 0.1
DT = 0.1

def qmul(a, b):
    ax,ay,az,aw = a; bx,by,bz,bw = b
    return np.array([aw*bx+ax*bw+ay*bz-az*by,
                     aw*by-ax*bz+ay*bw+az*bx,
                     aw*bz+ax*by-ay*bx+az*bw,
                     aw*bw-ax*bx-ay*by-az*bz])

def qnorm(q):
    q = np.asarray(q, float); return q/np.linalg.norm(q)

def err_vec(qd, qc):
    qe = qmul(qc, np.array([-qd[0],-qd[1],-qd[2],qd[3]]))
    if qe[3] < 0: qe = -qe
    return qe[:3]

def alloc_mode0(tau):
    b = np.zeros(6); b[3:6] = tau
    u = AP @ b
    u = np.clip(u, 0.0, None)
    s = 1.0
    for i in range(12):
        if u[i] > 1e-12 and u[i] > TMAX[i]:
            s = min(s, TMAX[i]/u[i])
    if s < 1.0: u = u*s
    return np.clip(u, 0.0, TMAX)

def alloc_mode2(tau):
    u = np.zeros(12)
    eps = 1e-6
    spec = [((0,3),(1,2),0.20,2), ((4,7),(5,6),0.10,1), ((8,11),(9,10),0.30,0)]
    for pos_i, neg_i, span, col in spec:
        t = tau[col]
        s = np.sqrt(t*t + eps*eps)
        fpos = (s + t)/(2.0*span)
        fneg = (s - t)/(2.0*span)
        for i in pos_i: u[i] = fpos
        for i in neg_i: u[i] = fneg
    return np.clip(u, 0.0, TMAX)

def rhs(q, w, tau):
    Iw = I*w
    wdot = INVI*(tau - np.cross(w, Iw))
    qdot = 0.5*qmul(q, np.array([w[0],w[1],w[2],0.0]))
    return qdot, wdot

def simulate(mode, tau_max=TAU_MAX, nsteps=600, q0=None, w0=None, verbose=False):
    q = qnorm(q0 if q0 is not None else np.array([0.02,0.01,-0.03,0.999]))
    w = np.array(w0 if w0 is not None else [0.017+0.005, 0.0087, -0.0087], float)
    z = np.zeros(3)
    qd = np.array([0.,0.,0.,1.])
    hist = []
    for k in range(nsteps):
        e = err_vec(qd, q)
        z = np.clip(z + e*DT, -0.5, 0.5)
        tau = -K*e - P*w - KI*z
        tau = np.clip(tau, -tau_max, tau_max)
        u = alloc_mode0(tau) if mode == 0 else alloc_mode2(tau)
        Tb = (u[:,None]*TAU).sum(axis=0)
        # RK4 on (q,w) with the torque held constant over the step
        k1q,k1w = rhs(q,w,Tb)
        k2q,k2w = rhs(qnorm(q+0.5*DT*k1q), w+0.5*DT*k1w, Tb)
        k3q,k3w = rhs(qnorm(q+0.5*DT*k2q), w+0.5*DT*k2w, Tb)
        k4q,k4w = rhs(qnorm(q+DT*k3q), w+DT*k3w, Tb)
        q = qnorm(q + (DT/6)*(k1q+2*k2q+2*k3q+k4q))
        w = w + (DT/6)*(k1w+2*k2w+2*k3w+k4w)
        hist.append((k*DT, np.linalg.norm(w), np.linalg.norm(err_vec(qd,q))))
        if not np.all(np.isfinite(w)): break
    return hist

print('detumble phase, dt=0.1, explicit PD (no implicit scaling in detumble),')
print('gains detumble_K=5.339 detumble_P=0.883 detumble_Ki=0.0273')
print()
print(f'{"mode":>5} {"tau_max":>8} {"|w| after 1 s":>15} {"after 5 s":>12} {"after 20 s":>12} {"verdict":>12}')
for mode in (0, 2):
    for tm in (0.1, 0.05, 0.04, 0.03, 0.02, 0.01):
        h = simulate(mode, tau_max=tm, nsteps=600)
        w1 = h[9][1]; w5 = h[49][1]; w20 = h[199][1]
        ok = 'converges' if w20 < 0.05 else 'DIVERGES'
        print(f'{mode:>5} {tm:>8.3f} {w1:15.5f} {w5:12.5f} {w20:12.5f} {ok:>12}')
    print()

print('rate trace, mode 2 vs mode 0 at tau_max = 0.1:')
for mode in (0, 2):
    h = simulate(mode, tau_max=0.1, nsteps=400)
    tr = ' '.join(f'{h[i][1]:.3f}' for i in range(0, 40, 4))
    print(f'  mode {mode}: {tr} ...')
