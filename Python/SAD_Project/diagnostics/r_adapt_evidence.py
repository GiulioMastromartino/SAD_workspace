"""All the data behind the R-adaptation verdict, per run, in one file.

What is measured, and why:

  suite "r_sweep"    the fixed-NOISE R curve.  ``st_sigma_report_scale`` changes
                     only the sigma the filter is told about; the generated
                     noise is untouched.  This is the experiment the earlier
                     ``st_sigma_static`` sweep only appeared to do (that one
                     also scaled the sensor's noise).
  suite "modes"      adapt off / continuous / adapt-then-freeze, at the correct
                     reported sigma (noise x1) and at a 2x misreport (noise x2).
  suite "synthetic"  the kernel on a joint two-head feed with the true and the
                     reported sigma crossed, to separate the ESTIMATOR from the
                     closed loop.

Per run the CSV carries: the reported sigma, the R the filter used (mean and
last 20 % of the track), the actual per-axis frame noise (std of the frame error
vector about its mean: the bias is removed), the differential observable
``std(z1-z2)/sqrt(2)``, the quiet band (p50/p90), the track/settle RMS, the raw
NIS mean and the 3-dof NIS from the recorded innovation/block (a calibration
read-out that is comparable across cases), and the bias-difference error.

Outputs (results_opt/):
  r_adapt_evidence.csv    one row per mission run
  r_adapt_evidence.json   the same, grouped by suite/case
  r_adapt_evidence.md     data dictionary + the summary tables
  fig_r_adapt_curve.png   quiet / track / NIS vs the reported sigma
  fig_r_adapt_modes.png   off vs continuous vs freeze, at noise x1 and x2
  fig_r_adapt_observable.png  measured differential noise vs the actual noise

    python -m SAD_Project.diagnostics.r_adapt_evidence --seeds 6
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'python'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'Python'))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import SAD_Project.optimization.bank_optimizer as B
import SAD_Project.optimization.bank_params as BP
import sad_py

AS = 3600.0 * 180.0 / np.pi     # rad -> arcsec
D2A = 3600.0                    # deg -> arcsec
HERE = os.path.dirname(os.path.realpath(__file__))
RES = os.path.join(HERE, '..', 'results_opt')
FIELDS = ['suite', 'case', 'seed', 'noise_scale', 'report_scale', 'adapt',
          'freeze', 'r_reported_as', 'r_used_as', 'r_last20_as',
          'true_frame_sigma_as', 'var_d_over_sqrt2_as', 'quiet_p50_as',
          'quiet_p90_as', 'track_rms_as', 'settle_rms_as', 'nis_mean',
          'nis_diff_per_dof', 'nis_common_per_dof',
          'pt_quiet_p50_as', 'bias_diff_as']


def theta(path):
    J = json.load(open(path))
    names, _, _ = BP.space(4)
    return np.array([J['params'][n] for n in names], float)


def _pt_quiet(r, wn):
    """Pointing p50 over the quiet (in-cone) samples, arcsec."""
    pt = np.array(r['hist_point_raw_ang_deg'], float) * D2A
    m = np.isfinite(pt) & (pt <= 3600.0) & (wn < 0.16)
    return float(np.median(pt[m])) if m.any() else np.nan


def run_mission(th, seed, noise_scale=1.0, report_scale=1.0, adapt=False,
                freeze=0, ctrl_est=True):
    bp = B._bp(th, 4, True)
    bp.est_bank_n = 1
    bp.track_dt = 0.2
    bp.ctrl_use_est = bool(ctrl_est)
    bp.record_history = True
    bp.record_filter_diag = True
    bp.st_secondary = 2
    bp.st2_mount_cant_deg = 100.0
    bp.st2_mount_azim_deg = 180.0
    bp.st_bias_max = 0.0
    bp.qraukf_n_st_heads = 2
    bp.qraukf_adapt = bool(adapt)
    bp.qraukf_adapt_freeze = int(freeze)
    bp.st_noise_scale = float(noise_scale)
    bp.st_sigma_report_scale = float(report_scale)
    r = sad_py.run_mission_batch(1, int(seed), bp)

    t = np.array(r['hist_t'], float)
    e = np.array(r['hist_est_err_deg'], float) * D2A
    w = np.array(r['hist_w'], float).reshape(len(t), 3)
    wn = np.linalg.norm(w, axis=1) * 180.0 / np.pi
    v = np.array(r['hist_st_valid'], float).ravel() > 0.5
    q = np.isfinite(e) & v & (wn < 0.16)

    tf = np.array(r['hist_filt_t'], float)
    wf = np.interp(tf, t, wn)
    R = np.array(r['hist_filt_r'], float).reshape(-1, 3)
    z1 = np.array(r['hist_filt_innov'], float).reshape(-1, 3)
    S1 = np.array(r['hist_filt_S'], float).reshape(-1, 3, 3)
    ok2 = (np.all(np.isfinite(R), axis=1) & (wf < 0.16))
    z2 = np.array(r['hist_filt_innov2'], float).reshape(-1, 3)
    okd = (np.all(np.isfinite(z1), axis=1) & np.all(np.isfinite(z2), axis=1)
           & (wf < 0.16))
    ok3 = ok2 & np.all(np.isfinite(z1), axis=1)

    # The design point runs the joint 6-d update, so the raw NIS mean is a
    # 6-dof statistic: NIS/6 = 1 when calibrated.  (The stored 3x3 block is the
    # [1,1] block of the joint S, not a marginal, so z1' S1^-1 z1 is not a
    # chi-square and is not used.)

    ev = np.array(r['hist_st_err_vec'], float).reshape(len(t), 3) * D2A
    sig_true = float(np.sqrt((ev[v].std(axis=0) ** 2).mean()))

    r_used = float(np.sqrt(R[ok2].mean()) * AS)
    late = ok2 & (tf > 0.8 * tf.max())
    r_last = float(np.sqrt(R[late].mean()) * AS) if late.any() else np.nan
    d = (z1 - z2)[okd] if okd.any() else np.zeros((0, 3))
    var_d = (float(np.sqrt(d.var(axis=0) / 2).mean()) * AS) if len(d) else np.nan

    return dict(
        r_reported_as=float(np.sqrt(np.nanmean(R[ok2])) * AS),
        r_used_as=r_used, r_last20_as=r_last,
        true_frame_sigma_as=sig_true, var_d_over_sqrt2_as=var_d,
        quiet_p50_as=float(np.median(e[q])),
        quiet_p90_as=float(np.percentile(e[q], 90)),
        track_rms_as=float(np.array(r['est_att_rms_track'], float)[0] * D2A),
        settle_rms_as=float(np.array(r['est_att_rms_settle'], float)[0] * D2A),
        nis_mean=float(np.array(r['est_nis_mean'], float)[0]),
        nis_diff_per_dof=float(np.array(r['est_nis_diff_per_dof'], float)[0]),
        nis_common_per_dof=float(np.array(r['est_nis_common_per_dof'], float)[0]),
        pt_quiet_p50_as=_pt_quiet(r, wn),
        bias_diff_as=float(np.array(r['est_st_bias_diff_err_rms'], float)[0] * AS),
    )


def synthetic(true_arc, reported_arc, n=1500):
    sig_t, sig_r = true_arc / AS, reported_arc / AS
    p = sad_py.QraUkfParams()
    p.enabled = True
    p.alpha, p.beta, p.kappa = 0.05, 2.0, 0.0
    p.gamma = 30.0
    p.q_obs = 0.0
    p.q_gyro, p.q_bias = 1e-8, 1e-10
    p.p0_att, p.p0_bias = 1e-8, 1e-8
    p.p0_st = (10.0 / AS) ** 2
    p.n_st_heads = 2
    p.adapt = True
    p.rho = 0.05
    p.gate_sigma = p.gate_bias_sigma = 0.0
    p.huber_delta = 0.0
    p.rate_source = sad_py.QraRateSource.Imu
    st = sad_py.QraUkfState()
    sad_py.qraukf_init(st, p)
    st.reset_after = 10
    rng = np.random.default_rng(3)
    q = np.array([0.0, 0.0, 0.0, 1.0])

    def q_of(r):
        a = np.linalg.norm(r)
        if a < 1e-14:
            return np.array([0.0, 0.0, 0.0, 1.0])
        s = np.sin(0.5 * a) / a
        return np.array([r[0] * s, r[1] * s, r[2] * s, np.cos(0.5 * a)])

    def qmul(a, b):
        return np.array([
            a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
            a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
            a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
            a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2]])

    for _ in range(n):
        inp = sad_py.QraUkfInput()
        inp.q_meas = qmul(q, q_of(rng.normal(0.0, sig_t, 3)))
        inp.meas_sigma = sig_r
        inp.q_meas2 = qmul(q, q_of(rng.normal(0.0, sig_t, 3)))
        inp.meas_sigma2 = sig_r
        inp.q_valid = True
        inp.q_valid2 = True
        inp.st_head, inp.st_head2 = 0, 1
        inp.dt = 0.0
        o = sad_py.QraUkfOutput()
        sad_py.qraukf_step(inp, st, o, 0.0)
    return float(np.sqrt(np.array(st.r_diag)[0]) * AS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--vector', default=os.path.join(
        RES, 'bank_result_bank4_twohead_v2.json'))
    ap.add_argument('--seeds', type=int, default=6)
    ap.add_argument('--seed', type=int, default=600000)
    a = ap.parse_args()
    th = theta(a.vector)
    seeds = [a.seed + k for k in range(a.seeds)]
    rows = []

    cases = []
    for sc in (0.3, 0.5, 0.7, 1.0, 1.5, 2.0):
        cases.append(('r_sweep', 'report x%.1f' % sc, dict(report_scale=sc)))
    for ns in (1.0, 2.0):
        for tag, kw in (('adapt off', dict(adapt=False)),
                        ('adapt on', dict(adapt=True, freeze=10 ** 9)),
                        ('freeze@100', dict(adapt=True, freeze=100)),
                        ('freeze@500', dict(adapt=True, freeze=500)),
                        ('freeze@2000', dict(adapt=True, freeze=2000))):
            cases.append(('modes', 'noise x%.0f %s' % (ns, tag),
                          dict(noise_scale=ns, **kw)))

    for ns in (1.0, 2.0):
        cases.append(('truth_loop', 'noise x%.0f truth loop' % ns,
                      dict(noise_scale=ns, ctrl_est=False)))
    for suite, case, kw in cases:
        for sd in seeds:
            m = run_mission(th, sd, **kw)
            rows.append(dict(suite=suite, case=case, seed=sd,
                             noise_scale=kw.get('noise_scale', 1.0),
                             report_scale=kw.get('report_scale', 1.0),
                             adapt=int(bool(kw.get('adapt', False))),
                             freeze=int(kw.get('freeze', 0)), **m))

    for true in (9.0, 18.0):
        for rep in (9.0, 18.0):
            rows.append(dict(suite='synthetic',
                             case='true %.0f report %.0f' % (true, rep),
                             seed=0, noise_scale=1.0, report_scale=1.0,
                             adapt=1, freeze=0, r_reported_as=rep,
                             r_used_as=synthetic(true, rep),
                             r_last20_as=np.nan, true_frame_sigma_as=true,
                             var_d_over_sqrt2_as=np.nan,
                             quiet_p50_as=np.nan, quiet_p90_as=np.nan,
                             track_rms_as=np.nan, settle_rms_as=np.nan,
                             nis_mean=np.nan, nis_diff_per_dof=np.nan,
                             nis_common_per_dof=np.nan, pt_quiet_p50_as=np.nan,
                             bias_diff_as=np.nan))

    csv_path = os.path.join(RES, 'r_adapt_evidence.csv')
    with open(csv_path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: ('' if r[k] is None else r[k]) for k in FIELDS})
    json.dump(rows, open(os.path.join(RES, 'r_adapt_evidence.json'), 'w'),
              indent=1)

    # ---- summary tables ----
    def med(suite, case, key):
        v = [r[key] for r in rows if r['suite'] == suite and r['case'] == case]
        v = [x for x in v if x == x]
        return float(np.median(v)) if v else float('nan')

    md = ['# R-adaptation evidence',
          '',
          'Per-run data: `r_adapt_evidence.csv` (columns: ' +
          ', '.join('`%s`' % f for f in FIELDS) + ').',
          '',
          'Units: arcsec for the angle columns, degrees for nothing; '
          '`nis_diff_per_dof` / `nis_common_per_dof` are the two modes of the joint '
          'update, each /3: diff tests R (independent of P), common tests P. '
          '1 = calibrated.  `pt_quiet_p50_as` is the pointing (in-cone, quiet).',
          '',
          '## Fixed-noise R curve (the report scale changes only what the '
          'filter is told; the noise stays at the sensor value)',
          '',
          '| case | R used | true noise | quiet p50 | track rms | NIS diff/3 | NIS comm/3 |',
          '| --- | --- | --- | --- | --- | --- | --- |']
    for sc in (0.3, 0.5, 0.7, 1.0, 1.5, 2.0):
        c = 'report x%.1f' % sc
        md.append('| %s | %.1f | %.1f | %.1f | %.0f | %.2f | %.2f |' % (
            c, med('r_sweep', c, 'r_used_as'),
            med('r_sweep', c, 'true_frame_sigma_as'),
            med('r_sweep', c, 'quiet_p50_as'),
            med('r_sweep', c, 'track_rms_as'),
            med('r_sweep', c, 'nis_diff_per_dof'),
            med('r_sweep', c, 'nis_common_per_dof')))
    md += ['', '## Adaptation modes', '',
           '| case | R used | quiet p50 | track rms | NIS diff/3 | NIS comm/3 | var(d)/sqrt2 |',
           '| --- | --- | --- | --- | --- | --- | --- |']
    for ns in (1.0, 2.0):
        for tag in ('adapt off', 'adapt on', 'freeze@100', 'freeze@500', 'freeze@2000'):
            c = 'noise x%.0f %s' % (ns, tag)
            md.append('| %s | %.1f | %.1f | %.0f | %.2f | %.2f | %.1f |' % (
                c, med('modes', c, 'r_used_as'),
                med('modes', c, 'quiet_p50_as'),
                med('modes', c, 'track_rms_as'),
                med('modes', c, 'nis_diff_per_dof'),
                med('modes', c, 'nis_common_per_dof'),
                med('modes', c, 'var_d_over_sqrt2_as')))
    md += ['', '## Synthetic estimator check', '',
           '| case | R used |', '| --- | --- |']
    for true in (9.0, 18.0):
        for rep in (9.0, 18.0):
            c = 'true %.0f report %.0f' % (true, rep)
            md.append('| %s | %.2f |' % (c, med('synthetic', c, 'r_used_as')))
    open(os.path.join(RES, 'r_adapt_evidence.md'), 'w').write('\n'.join(md) + '\n')

    # ---- plots ----
    fig, axs = plt.subplots(1, 3, figsize=(12.0, 3.6))
    for ax, key, lab in zip(axs, ('quiet_p50_as', 'track_rms_as', 'nis_diff_per_dof'),
                            ('quiet p50 [arcsec]', 'track rms [arcsec]',
                             'NIS diff / 3')):
        xm, ym = [], []
        for sc in (0.3, 0.5, 0.7, 1.0, 1.5, 2.0):
            c = 'report x%.1f' % sc
            vals = [r for r in rows
                    if r['suite'] == 'r_sweep' and r['case'] == c]
            x0 = float(np.median([r['r_reported_as'] for r in vals]))
            ax.scatter([x0] * len(vals), [r[key] for r in vals],
                       s=10, alpha=0.45, label='per seed' if not xm else None)
            xm.append(x0)
            ym.append(float(np.median([r[key] for r in vals])))
        ax.plot(xm, ym, 'k-o', ms=3, lw=1, label='median')
        ax.set_xlabel('reported sigma [arcsec]')
        ax.set_title(lab, fontsize=9.5)
        ax.grid(alpha=0.25)
    axs[0].legend(fontsize=7)
    fig.suptitle('Fixed-noise R curve (sensor noise unchanged)', fontsize=10.5)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(os.path.join(RES, 'fig_r_adapt_curve.png'), dpi=150)
    plt.close(fig)

    fig, axs = plt.subplots(1, 3, figsize=(12.0, 3.6))
    tags = ('adapt off', 'adapt on', 'freeze@100', 'freeze@500', 'freeze@2000')
    for ax, key, lab in zip(axs, ('quiet_p50_as', 'track_rms_as', 'nis_diff_per_dof'),
                            ('quiet p50 [arcsec]', 'track rms [arcsec]',
                             'NIS diff / 3')):
        for i, ns in enumerate((1.0, 2.0)):
            data = []
            for tag in tags:
                c = 'noise x%.0f %s' % (ns, tag)
                data.append([r[key] for r in rows
                             if r['suite'] == 'modes' and r['case'] == c])
            pos = np.arange(len(tags)) + (i - 0.5) * 0.35
            ax.boxplot(data, positions=pos, widths=0.3,
                       showfliers=False)
            ax.plot(pos, [np.median(d) for d in data], 'k.', ms=4)
            ax.set_xticks(np.arange(len(tags)))
            ax.set_xticklabels(tags, fontsize=7, rotation=20)
            ax.set_title(lab + ('  (noise x1 / x2)' ), fontsize=9.5)
            ax.grid(alpha=0.25)
    fig.suptitle('Adaptation modes: x1 (left of each pair) and x2 (right)',
                 fontsize=10.5)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(os.path.join(RES, 'fig_r_adapt_modes.png'), dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    for ns, col in ((1.0, 'tab:blue'), (2.0, 'tab:orange')):
        c = 'noise x%.0f adapt off' % ns
        xs = [r['true_frame_sigma_as'] for r in rows
              if r['suite'] == 'modes' and r['case'] == c]
        ys = [r['var_d_over_sqrt2_as'] for r in rows
              if r['suite'] == 'modes' and r['case'] == c]
        ax.scatter(xs, ys, s=18, alpha=0.7, color=col,
                   label='noise x%.0f (adapt off)' % ns)
    lim = [0, 45]
    ax.plot(lim, lim, 'k--', lw=0.8, label='identity')
    ax.set_xlabel('actual per-axis frame noise [arcsec]')
    ax.set_ylabel(r'$\mathrm{std}(z_1-z_2)/\sqrt{2}$ [arcsec]')
    ax.set_title('The differential observable is unbiased', fontsize=10)
    ax.legend(fontsize=7.5)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(RES, 'fig_r_adapt_observable.png'), dpi=150)
    plt.close(fig)

    print('wrote %s' % csv_path)
    for p in ('r_adapt_evidence.json', 'r_adapt_evidence.md',
              'fig_r_adapt_curve.png', 'fig_r_adapt_modes.png',
              'fig_r_adapt_observable.png'):
        print('wrote %s' % os.path.join(RES, p))
    print('\n'.join(md[:40]))


if __name__ == '__main__':
    main()