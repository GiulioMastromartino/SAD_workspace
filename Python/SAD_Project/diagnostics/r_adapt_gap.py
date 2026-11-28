"""The R-adaptation gap, measured on the mission (not the est-kernel replay).

The kernel's windowed estimator is

    R_hat = var_window(z) - mean_window(diag(P_zz)),

with ``z`` the innovation and ``P_zz = H P H'`` the predicted attitude variance.
It returns R only if the filter is consistent, i.e. if

    var(z) = mean(diag(P_zz)) + R.

The ratio ``P_zz / R`` is therefore the whole story: a relative error eps in the
process model enters R_hat as ``eps * P_zz / R``, and if ``P_zz > var(z)`` the
estimate is negative no matter how long the window is.  This script measures
that ratio on the flight mission, sweeps the process-noise scale that sets it,
and reports where (if anywhere) the estimator becomes usable.

    python -m SAD_Project.diagnostics.r_adapt_gap
    python -m SAD_Project.diagnostics.r_adapt_gap --gammas 463,100,30,10,3,1
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'python'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'Python'))

import SAD_Project.optimization.bank_optimizer as BB
import SAD_Project.optimization.bank_params as BP
import sad_py

AS = 3600.0 * 180.0 / np.pi   # rad -> arcsec
DEG2AS = 3600.0               # the histories in degrees -> arcsec
K_WIN = 256


def theta(path):
    J = json.load(open(path))
    names, _, _ = BP.space(4)
    return np.array([J['params'][n] for n in names], float), J


def run(th, seed, gamma=None, two_head=False, adapt=False, bank_n=1):
    bp = BB._bp(th, 4, True)
    bp.est_bank_n = bank_n
    bp.track_dt = 0.2
    bp.ctrl_use_est = True
    bp.record_history = True
    bp.record_filter_diag = True
    bp.qraukf_adapt = bool(adapt)
    if gamma is not None:
        # the published filter is member 0 in the direct path
        bp.qraukf_gamma = float(gamma)
    if two_head:
        bp.st_secondary = 2
        bp.st2_mount_cant_deg = 100.0
        bp.st2_mount_azim_deg = 180.0
    return sad_py.run_mission_batch(1, seed, bp)


def track_masks(r):
    """Estimator-error mask and filter-diagnostic mask, both in track."""
    t = np.array(r['hist_t'], float)
    w = np.array(r['hist_w'], float).reshape(len(t), 3)
    wn = np.linalg.norm(w, axis=1) * 180.0 / np.pi
    e = np.array(r['hist_est_err_deg'], float) * DEG2AS
    v = np.array(r['hist_st_valid'], float).ravel() > 0.5
    quiet = np.isfinite(e) & v & (wn < 0.16)

    tf = np.array(r['hist_filt_t'], float)
    wf = np.interp(tf, t, wn)
    z = np.array(r['hist_filt_innov'], float).reshape(-1, 3)
    R = np.array(r['hist_filt_r'], float).reshape(-1, 3)
    S = np.array(r['hist_filt_S'], float).reshape(-1, 3, 3)
    okf = np.all(np.isfinite(z), axis=1) & (wf < 0.16)
    return e, quiet, z, R, S, okf, tf


def gap_metrics(z, R, S):
    """The windowed estimator's inputs and its answer."""
    diagS = np.einsum('nii->ni', S)
    pzz = diagS - R
    Rm = R.mean(axis=0)
    varz = z.var(axis=0)
    mp = pzz.mean(axis=0)
    r_hat = varz - mp
    # the kernel's windowed form, window by window
    ratios, pos = [], 0
    n = len(z)
    for s0 in range(0, n - K_WIN + 1, K_WIN):
        zw = z[s0:s0 + K_WIN]
        m = zw.mean(axis=0)
        v = ((zw - m) ** 2).mean(axis=0)
        pw = pzz[s0:s0 + K_WIN].mean(axis=0)
        rr = (v - pw) / Rm
        ratios.append(rr)
        pos += int(np.all(rr > 0.0))
    ratios = np.array(ratios) if ratios else np.zeros((0, 3))
    # raw NIS from the published S
    nis = np.array([float(zi @ np.linalg.solve(Si, zi))
                    for zi, Si in zip(z[:4000], S[:4000])])
    return dict(
        p_over_r=(mp / Rm).tolist(),
        consistency=(varz / (mp + Rm)).tolist(),
        r_hat_over_r=(r_hat / Rm).tolist(),
        win_med=np.median(ratios, axis=0).tolist() if len(ratios) else [np.nan]*3,
        win_pos_frac=float(pos / max(len(ratios), 1)),
        nis_mean=float(np.mean(nis)) if len(nis) else np.nan,
        r_arcsec=float(np.sqrt(Rm[0]) * AS),
    )


def main():
    here = os.path.dirname(__file__)
    ap = argparse.ArgumentParser()
    ap.add_argument('--flight', default=os.path.join(here, '..', 'results_opt',
                                                     'bank_current.json'))
    ap.add_argument('--seed', type=int, default=600000)
    ap.add_argument('--gammas', default='', help='comma list; empty = flight gamma')
    ap.add_argument('--two-head', action='store_true')
    ap.add_argument('--adapt', action='store_true',
                    help='also run the best gamma with adaptation on')
    ap.add_argument('--json', default=os.path.join(here, '..', 'results_opt',
                                                   'r_adapt_gap.json'))
    a = ap.parse_args()
    th, J = theta(a.flight)

    g0 = float(J['params']['m0_gamma'])
    gammas = [None] if not a.gammas else [float(x) for x in a.gammas.split(',')]

    print('flight gamma = %.1f, q_gyro = %.2e, R = sigma^2 (the sensor\'s own)'
          % (g0, float(J['params']['m0_q_gyro'])))
    print('%-9s %8s %7s %7s %9s %10s %8s' %
          ('gamma', 'quiet', 'NIS', 'P/R', 'var/(P+R)', 'Rhat/R', 'usable'))
    out = {'gamma0': g0, 'cases': {}}
    for g in gammas:
        r = run(th, a.seed, gamma=g if g is not None else None,
                two_head=a.two_head)
        e, quiet, z, R, S, okf, tf = track_masks(r)
        m = gap_metrics(z[okf], R[okf], S[okf])
        tag = 'flight' if g is None else '%.1f' % g
        print('%-9s %7.1f" %7.2f %7.2f %9.3f %10s %7.0f%%' %
              (tag, float(np.median(e[quiet])), m['nis_mean'],
               float(np.mean(m['p_over_r'])), float(np.mean(m['consistency'])),
               np.array2string(np.array(m['win_med']), precision=2),
               100 * m['win_pos_frac']))
        out['cases'][tag] = dict(m, gamma=float(g if g is not None else g0),
                                 quiet_p50=float(np.median(e[quiet])),
                                 quiet_rms=float(np.sqrt(np.mean(e[quiet] ** 2))),
                                 track_rms=float(np.sqrt(np.mean(e[np.isfinite(e) & (np.array(r['hist_st_valid'], float).ravel() > 0.5)] ** 2))))
        if a.adapt and g is not None:
            ra = run(th, a.seed, gamma=g, two_head=a.two_head, adapt=True)
            ea, quieta, za, Ra, Sa, okfa, _ = track_masks(ra)
            ma = gap_metrics(za[okfa], Ra[okfa], Sa[okfa])
            out['cases'][tag + '_adapt'] = dict(
                ma, gamma=float(g), quiet_p50=float(np.median(ea[quieta])))
            print('  adapted  %7.1f" %7.2f %7.2f   (R used %.1f" -> %.1f")' % (
                float(np.median(ea[quieta])), ma['nis_mean'],
                float(np.mean(ma['p_over_r'])), m['r_arcsec'], ma['r_arcsec']))
    json.dump(out, open(a.json, 'w'), indent=1)
    print('\nwrote %s' % a.json)


if __name__ == '__main__':
    main()