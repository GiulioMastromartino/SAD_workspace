#!/usr/bin/env python3
"""Phase 1 (Phase-3 preview): naive absolute fp32 open-loop propagation.

20 pilot samples, reference commands from sample 0, each sample's own
mass/inertia/tmax.  Integrates the absolute 13-state plant in fp32 and fp64
with identical commands and compares.  This is an upper bound on the hybrid
error (no deviation coordinates); it tells us whether fp32 absolute is already
below MC variability for the target metrics.

Outputs phase1_abs_fp32.json.
"""
import sys, os, json, glob
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
POS = np.array([
    [0.05, 0.10, 0.0], [0.05, -0.10, 0.0], [-0.05, 0.10, 0.0], [-0.05, -0.10, 0.0],
    [0.05, 0.0, 0.15], [-0.05, 0.0, 0.15], [0.05, 0.0, -0.15], [-0.05, 0.0, -0.15],
    [0.0, 0.10, 0.15], [0.0, 0.10, -0.15], [0.0, -0.10, 0.15], [0.0, -0.10, -0.15],
])
DIR = np.array([
    [-1, 0, 0], [-1, 0, 0], [1, 0, 0], [1, 0, 0],
    [0, 0, -1], [0, 0, -1], [0, 0, 1], [0, 0, 1],
    [0, -1, 0], [0, -1, 0], [0, 1, 0], [0, 1, 0],
], float)
MU = 3.986004418e14
R_ORBIT = 6906137.0


def qnorm(q):
    return q / np.linalg.norm(q, axis=-1, keepdims=True)


def qmul(a, b):
    x1, y1, z1, w1 = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    x2, y2, z2, w2 = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return np.stack([
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2,
        w1*w2 - x1*x2 - y1*y2 - z1*z2,
    ], axis=-1)


def qdcm(q):
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    R = np.zeros(q.shape[:-1] + (3, 3), dtype=q.dtype)
    R[..., 0, 0] = 1 - 2*(y*y + z*z)
    R[..., 0, 1] = 2*(x*y + z*w)
    R[..., 0, 2] = 2*(x*z - y*w)
    R[..., 1, 0] = 2*(x*y - z*w)
    R[..., 1, 1] = 1 - 2*(x*x + z*z)
    R[..., 1, 2] = 2*(y*z + x*w)
    R[..., 2, 0] = 2*(x*z + y*w)
    R[..., 2, 1] = 2*(y*z - x*w)
    R[..., 2, 2] = 1 - 2*(x*x + y*y)
    return R


def qderiv(q, w):
    x, y, z, qw = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    wx, wy, wz = w[..., 0], w[..., 1], w[..., 2]
    return 0.5 * np.stack([
        qw*wx + y*wz - z*wy,
        qw*wy - x*wz + z*wx,
        qw*wz + x*wy - y*wx,
        -x*wx - y*wy - z*wz,
    ], axis=-1)


def rhs(x, Fb, Tb, mass, inertia, inv, dtype):
    r, v, q, w = x[:, 0:3], x[:, 3:6], x[:, 6:10], x[:, 10:13]
    q = qnorm(q)
    Rn = np.sqrt(r[:, 0]*r[:, 0] + r[:, 1]*r[:, 1] + r[:, 2]*r[:, 2])
    Rn = np.maximum(Rn, dtype(1e3))
    Rn3 = Rn * Rn * Rn
    a_grav = -MU * r / Rn3[:, None]
    Rbi = qdcm(q)
    Fi = np.einsum('nji,nj->ni', Rbi, Fb)          # Rib @ Fb
    ai = Fi / mass[:, None] + a_grav
    rb = np.einsum('nij,nj->ni', Rbi, r)
    Ir = inertia * rb
    Rn5 = Rn3 * Rn * Rn
    invR5 = dtype(1.0) / Rn5
    tgg = (dtype(3.0) * MU * invR5)[:, None] * np.cross(rb, Ir)
    Iw = inertia * w
    wdot = inv * (Tb + tgg - np.cross(w, Iw))
    return np.concatenate([v, ai, qderiv(q, w), wdot], axis=1)


def rk4(x, Fb, Tb, h, mass, inertia, inv, dtype):
    h = dtype(h)
    k1 = rhs(x, Fb, Tb, mass, inertia, inv, dtype)
    k2 = rhs(x + dtype(0.5)*h*k1, Fb, Tb, mass, inertia, inv, dtype)
    k3 = rhs(x + dtype(0.5)*h*k2, Fb, Tb, mass, inertia, inv, dtype)
    k4 = rhs(x + h*k3, Fb, Tb, mass, inertia, inv, dtype)
    y = x + (h/dtype(6.0))*(k1 + 2*k2 + 2*k3 + k4)
    y[:, 6:10] = qnorm(y[:, 6:10])
    return y


def integrate(seed_files, thr, t, dtype, orbital_only=False):
    n = len(seed_files)
    z0 = [np.load(f) for f in seed_files]
    zref = z0[0]
    if orbital_only:
        qref = zref['q'][0].astype(dtype)
        wref = zref['w'][0].astype(dtype)
        x = np.stack([np.concatenate([z['r'][0], z['v'][0], qref, wref]) for z in z0]).astype(dtype)
    else:
        x = np.stack([np.concatenate([z['r'][0], z['v'][0], z['q'][0], z['w'][0]]) for z in z0]).astype(dtype)
    if orbital_only:
        mass = np.full(n, float(zref['mass'][0]), dtype=dtype)
        inertia = np.tile(zref['inertia'].astype(dtype), (n, 1))
        tmax = np.tile(zref['tmax'].astype(dtype), (n, 1))
    else:
        mass = np.array([float(z['mass'][0]) for z in z0], dtype=dtype)
        inertia = np.stack([z['inertia'] for z in z0]).astype(dtype)
        tmax = np.stack([z['tmax'] for z in z0]).astype(dtype)
    inv = (dtype(1.0) / inertia)
    # reference commands, broadcast over samples
    u = thr.astype(dtype)                                  # (steps,12)
    point_dir = np.load(seed_files[0])['point_raw_dir'].astype(dtype)
    point_vis = np.load(seed_files[0])['point_vis'] > 0.5
    nsteps = len(t)
    box = np.zeros(n, dtype=dtype)
    orb_sum = np.zeros(n, dtype=dtype)
    orb_n = 0
    pt_sq = np.zeros(n, dtype=dtype)
    pt_n = np.zeros(n, dtype=dtype)
    track0 = int(np.searchsorted(t, 6.9))
    for i in range(nsteps - 1):
        dt = t[i+1] - t[i]
        j = min(i + 1, nsteps - 1)
        uu = u[j]                                          # (12,)
        Fj = (tmax * uu[None, :])[:, :, None] * DIR.astype(dtype)[None, :, :]  # (n,12,3)
        Fb = Fj.sum(axis=1)                                                       # (n,3)
        Tb = np.cross(POS.astype(dtype)[None, :, :], Fj).sum(axis=1)              # (n,3)
        nsub = 10 if abs(dt - 0.1) < 1e-9 else 1
        h = dt / nsub
        for _ in range(nsub):
            x = rk4(x, Fb, Tb, h, mass, inertia, inv, dtype)
        if i + 1 >= track0:
            rn = np.linalg.norm(x[:, 0:3], axis=1)
            e = np.abs(rn - dtype(R_ORBIT))
            box = np.maximum(box, e)
            orb_sum += e
            orb_n += 1
            q = qnorm(x[:, 6:10])
            Rbi = qdcm(q)
            body_x = Rbi[:, 0, :]                          # Rbi^T @ e_x = first row
            d = point_dir[j]
            cosang = np.clip(np.sum(body_x * d, axis=1), -1, 1)
            ang = np.arccos(cosang)
            m = point_vis[j]
            pt_sq[m] += ang[m] ** 2
            pt_n[m] += 1
    final_rate = np.linalg.norm(x[:, 10:13], axis=1)
    orbit = orb_sum / max(orb_n, 1)
    point = np.sqrt(pt_sq / np.maximum(pt_n, 1))
    return {"final_rate": final_rate, "box": box, "orbit": orbit, "point": point,
            "final_state": x}


def main():
    files = sorted(glob.glob(os.path.join(HERE, "data", "pilot_*.npz")))[:21]
    ref = np.load(files[0])
    t = ref['t']
    thr = ref['thr']
    out = {"n_samples": len(files) - 1, "reference": os.path.basename(files[0]),
           "orbital_only": True}
    res = {}
    for dtype, name in ((np.float64, "fp64"), (np.float32, "fp32")):
        res[name] = integrate(files[1:], thr, t, dtype, orbital_only=True)
        print(name, "done")
    pilot = json.load(open(os.path.join(HERE, "phase1_pilot.json")))
    sig = {}
    for k in ("final_rate", "box_max", "orbit_err", "point_ang_rms"):
        a = np.array([r[k] for r in pilot["rows"]], float)
        sig[k] = float(a.std(ddof=1))
    # proxy errors, paired across samples
    out["proxy"] = {}
    for name, pkey in (("final_rate", "final_rate"), ("box", "box_max"),
                       ("orbit", "orbit_err"), ("point", "point_ang_rms")):
        a = np.asarray(res["fp32"][name], float)
        b = np.asarray(res["fp64"][name], float)
        d = a - b
        out["proxy"][name] = {
            "sigma_pilot": sig[pkey], "bias": float(d.mean()),
            "std_diff": float(d.std(ddof=1)), "rms_diff": float(np.sqrt((d**2).mean())),
            "max_abs": float(np.max(np.abs(d))),
            "r": float(d.std(ddof=1) / sig[pkey]) if sig[pkey] else None,
            "fp64_mean": float(b.mean()), "fp32_mean": float(a.mean()),
        }
    # final state errors
    dr = np.linalg.norm(res["fp32"]["final_state"][:, 0:3] - res["fp64"]["final_state"][:, 0:3], axis=1)
    dv = np.linalg.norm(res["fp32"]["final_state"][:, 3:6] - res["fp64"]["final_state"][:, 3:6], axis=1)
    qa = qnorm(res["fp32"]["final_state"][:, 6:10]); qb = qnorm(res["fp64"]["final_state"][:, 6:10])
    dth = 2*np.arccos(np.clip(np.abs(np.sum(qa*qb, axis=1)), -1, 1))
    dw = np.linalg.norm(res["fp32"]["final_state"][:, 10:13] - res["fp64"]["final_state"][:, 10:13], axis=1)
    out["final_state"] = {"dr_m": {"max": float(dr.max()), "rms": float(np.sqrt((dr**2).mean()))},
                          "dv_mps": {"max": float(dv.max()), "rms": float(np.sqrt((dv**2).mean()))},
                          "dtheta_rad": {"max": float(dth.max()), "rms": float(np.sqrt((dth**2).mean()))},
                          "domega_rad_s": {"max": float(dw.max()), "rms": float(np.sqrt((dw**2).mean()))}}
    json.dump(out, open(os.path.join(HERE, "phase1_abs_fp32.json"), "w"), indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()