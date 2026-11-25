"""Performance audit of the production estimator: where the 0.26 deg lives.

One run with the production configuration (one head, catalogue tracker, 1 s
cadence, bank of 4, blend 1 deg/s), decomposed by *regime* rather than by an
arbitrary rate band:

  quiet       last frame valid and |w| in the tracker's low band
  slewing     last frame valid but |w| above the low band (a commanded hand-over)
  tracker gap no valid frame for > 2 s (acquisition, dropout, exclusion)
  acquisition the first 120 s of the track phase

For each: the sample count, the error RMS, and its share of the total squared
error; plus the tracker's own frame error and the valid fraction, so the
mechanism of each contribution is identifiable.

    python -m SAD_Project.optimization.performance_audit [--secondary]
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'python'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'Python'))

import SAD_Project.optimization.bank_optimizer as B
import SAD_Project.optimization.bank_params as BP
import sad_py


def main():
    here = os.path.dirname(__file__)
    ap = argparse.ArgumentParser()
    ap.add_argument('--result', default=os.path.join(here, '..', 'results_opt',
                                                     'bank_current.json'))
    ap.add_argument('--secondary', action='store_true',
                    help='fuse the second head (testing)')
    ap.add_argument('--dt', type=float, default=1.0)
    ap.add_argument('--seed', type=int, default=4242)
    ap.add_argument('--out', default=os.path.join(here, '..', 'results_opt',
                                                  'fig_performance_audit.png'))
    a = ap.parse_args()

    J = json.load(open(a.result))
    names, _, _ = BP.space(4)
    th = np.array([J['params'][n] for n in names], float)
    bp = B._bp(th, 4, True)
    bp.track_dt = float(a.dt)
    if a.secondary:
        bp.st_secondary = 2
        bp.st2_mount_cant_deg = 100.0
        bp.st2_mount_azim_deg = 180.0
    bp.record_history = True
    r = sad_py.run_mission_batch(1, a.seed, bp)

    t = np.array(r['hist_t'])
    e = np.array(r['hist_est_err_deg'], float) * 3600.0
    st = np.array(r['hist_st_err_deg'], float) * 3600.0
    valid = np.array(r['hist_st_valid'], float).ravel() > 0.5
    w = np.array(r['hist_w']).reshape(len(t), 3)
    wn = np.linalg.norm(w, axis=1) * 180.0 / np.pi
    ok = np.isfinite(e)
    w_lo = float(J['params'].get('w_lo', 0.16)) if not a.secondary else 0.16

    # regime masks
    gap = ~valid
    # a "gap" is a run of invalid samples longer than 2 s
    gap_long = np.zeros_like(gap)
    edges = np.flatnonzero(np.diff(np.r_[0, gap.astype(np.int8), 0]))
    for s, e2 in zip(edges[::2], edges[1::2]):
        if t[min(e2, len(t) - 1)] - t[s] > 2.0:
            gap_long[s:e2] = True
    track0 = t[np.flatnonzero(ok)[0]] if ok.any() else 0.0
    acq = ok & (t < track0 + 120.0)
    quiet = ok & valid & (wn < w_lo)
    slew = ok & valid & (wn >= w_lo) & ~acq
    gapm = ok & gap_long & ~acq
    other = ok & ~(acq | quiet | slew | gapm)

    total = float(np.sum(e[ok] ** 2))
    print('%s: dt %.1f s, %d samples, mission rms %.4f deg (%.0f")'
          % (os.path.basename(a.result), a.dt, ok.sum(),
             np.sqrt(np.mean(e[ok] ** 2)) / 3600.0, np.sqrt(np.mean(e[ok] ** 2))))
    print('%-14s %8s %8s %9s %9s %9s' %
          ('regime', 'samples', 'share%', 'rms["]', 'median["]', 'valid%'))
    rows = [('acquisition', acq), ('quiet', quiet), ('slewing', slew),
            ('tracker gap', gapm), ('other', other)]
    shares = {}
    for lbl, m in rows:
        if m.sum() == 0:
            print('%-14s %8d %8s %9s %9s %9s' % (lbl, 0, '-', '-', '-', '-'))
            continue
        sh = 100.0 * np.sum(e[m] ** 2) / total
        shares[lbl] = sh
        print('%-14s %8d %8.1f %9.0f %9.0f %9.0f'
              % (lbl, m.sum(), sh, np.sqrt(np.mean(e[m] ** 2)),
                 np.median(e[m]), 100.0 * valid[m].mean()))

    # the longest gap and the worst 200 s windows
    dur = [(t[min(e2, len(t) - 1)] - t[s], t[s]) for s, e2 in
           zip(edges[::2], edges[1::2]) if t[min(e2, len(t) - 1)] - t[s] > 2.0]
    dur.sort(reverse=True)
    print('\nlongest tracker gaps: ' +
          ', '.join('%.0f s @ %.0f' % d for d in dur[:4]))

    bins = []
    step = 200.0
    for a0 in np.arange(t[0], t[-1] - step, step):
        m = ok & (t >= a0) & (t < a0 + step)
        if m.sum() > 5:
            bins.append((np.sqrt(np.mean(e[m] ** 2)), a0))
    bins.sort(reverse=True)
    print('worst 200 s windows: ' +
          ', '.join('%.0f" @ %.0f' % b for b in bins[:6]))
    print('quiet share %.1f %% of the variance, gap share %.1f %%, slew share %.1f %%'
          % (shares.get('quiet', 0), shares.get('tracker gap', 0), shares.get('slewing', 0)))

    # ---- figure: error against time with the regimes shaded ---------------
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 1, figsize=(13.6, 7.6), sharex=True,
                           gridspec_kw=dict(height_ratios=[2.2, 1.0]),
                           constrained_layout=True)
    ax[0].plot(t, np.where(ok, e, np.nan), lw=0.8, color='#c2302b', label='estimate error')
    ax[0].plot(t, np.where(np.isfinite(st), st, np.nan), '.', ms=2, color='#9fb0c0',
               alpha=0.5, label='one frame error')
    for lbl, m, col in (('tracker gap', gapm, '#f4b942'), ('slewing', slew, '#7fb3d5')):
        ax[0].fill_between(t, 1e-3, 1e5, where=m, color=col, alpha=0.25, lw=0,
                           label='%s (%.0f %% of variance)' % (lbl, shares.get(lbl, 0)))
    ax[0].set_yscale('log'); ax[0].set_ylim(3, 2e5)
    ax[0].set_ylabel('attitude error [arcsec] (log)')
    ax[0].legend(loc='upper left', fontsize=8, ncol=2)
    ax[0].grid(alpha=0.25, which='both')
    ax[0].set_title('Production estimator: where the error is', fontsize=11)
    ax[1].plot(t, wn, lw=0.7, color='#444444')
    ax[1].axhline(w_lo, ls=':', color='#1e7f4f', label='bank low band (%.2f deg/s)' % w_lo)
    ax[1].axhline(3.0, ls='--', color='#c2302b', label="tracker rate gate (3 deg/s)")
    ax[1].set_yscale('log'); ax[1].set_ylabel('body rate [deg/s]')
    ax[1].set_xlabel('mission time [s]')
    ax[1].legend(fontsize=8); ax[1].grid(alpha=0.25, which='both')
    fig.savefig(a.out, dpi=140)
    print('wrote %s' % a.out)


if __name__ == '__main__':
    main()