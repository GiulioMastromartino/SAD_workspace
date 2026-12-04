"""Rate-source variants x loop closure: IMU / no-IMU (actuator) / hybrid.

The QRAUKF can take its rate from the gyro (``est_variant = 1``), from the
torque model with no gyro at all (``2``, "no IMU"), or from the hybrid that
measures the rate error against the model (``3``).  Each variant is run with the
pointing loop open (control on the truth, the production setting) and closed
(control on the estimate), for the one-head production sensor set.

    python -m SAD_Project.optimization.variant_comparison [--fused]

Metrics: the attitude estimate (rms, worst, bias), its consistency (NIS/NEES
95 % coverage) and, when the loop is closed, the pointing to the commanded
target.  Two seeds; the missions are deterministic given the seed.
"""
import argparse
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'python'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'Python'))

import SAD_Project.optimization.bank_optimizer as B
import SAD_Project.optimization.bank_params as BP
import SAD_Project.optimization.qraukf_params as QP
import sad_py

VARIANTS = [(1, 'IMU', 'imu'), (2, 'no IMU (actuator)', 'actuator'),
            (3, 'hybrid', 'hybrid')]
LOOPS = [(False, 'open (truth)'), (True, 'closed (estimate)')]


def variant_params(bp, name):
    """Apply the variant's own tuned QRAUKF vector (single filter)."""
    names, _, _ = QP.space(name)
    theta = QP.tuned_theta(name)
    p = dict(zip(names, theta))
    bp.est_bank_n = 1
    bp.est_qraukf = True
    bp.qraukf_alpha = float(p['alpha'])
    bp.qraukf_gamma = float(p['gamma'])
    bp.qraukf_q_obs = float(p['q_obs'])
    for src, dst in (('q_gyro', 'qraukf_q_gyro'), ('q_bias', 'qraukf_q_bias'),
                     ('rho', 'qraukf_rho'), ('delta', 'qraukf_huber_delta'),
                     ('q_rate', 'qraukf_q_rate'), ('q_att', 'qraukf_q_att'),
                     ('r_rate', 'qraukf_r_rate')):
        if src in p:
            setattr(bp, dst, float(p[src]))
    return bp


def run(th, variant, closed, fused, seeds, name):
    rows = []
    for sd in seeds:
        bp = B._bp(th, 4, True)
        variant_params(bp, name)
        bp.est_variant = int(variant)
        bp.ctrl_use_est = bool(closed)
        if fused:
            bp.st_secondary = 2
            bp.st2_mount_cant_deg = 100.0
            bp.st2_mount_azim_deg = 180.0
        r = sad_py.run_mission_batch(1, int(sd), bp)
        def g(k):
            a = np.asarray(r.get(k, []), float)
            a = a[np.isfinite(a)]
            return float(np.mean(a)) if a.size else float('nan')
        rows.append(dict(est=g('est_att_rms'), est_max=g('est_att_max'), bias=g('est_bias_rms'),
                         nis=g('est_nis_mean'), nees_cov=g('est_nees_att_cover95'),
                         p_rms=g('point_ang_rms'), p_max=g('point_ang_max'),
                         raw_rms=g('point_raw_rms_deg'),
                         settle=g('slew_settle'), fuel=g('fuel_used')))
    return {k: float(np.mean([x[k] for x in rows])) for k in rows[0]}


def main():
    here = os.path.dirname(__file__)
    ap = argparse.ArgumentParser()
    ap.add_argument('--result', default=os.path.join(here, '..', 'results_opt',
                                                     'bank_current.json'))
    ap.add_argument('--seeds', nargs='+', type=int, default=[4242, 91])
    ap.add_argument('--fused', action='store_true', help='second head fused (testing)')
    ap.add_argument('--out', default=os.path.join(here, '..', 'results_opt',
                                                  'fig_variants.png'))
    a = ap.parse_args()

    J = json.load(open(a.result))
    names, _, _ = BP.space(4)
    th = np.array([J['params'][n] for n in names], float)

    print('%-18s %-17s %8s %8s %9s %6s %6s %9s %9s'
          % ('rate source', 'loop', 'est_rms', 'est_max', 'bias_err', 'NIS', 'cov95',
             'point_rms', 'point_max'))
    data = {}
    for v, vname, name in VARIANTS:
        for closed, cname in LOOPS:
            d = run(th, v, closed, a.fused, a.seeds, name)
            data[(v, closed)] = d
            print('%-18s %-17s %8.4f %8.2f %9.2e %6.2f %6.2f %9.3f %9.2f'
                  % (vname, cname, d['est'], d['est_max'], d['bias'], d['nis'],
                     d['nees_cov'], d['p_rms'], d['p_max']))

    x = np.arange(len(VARIANTS))
    w = 0.38
    fig, axs = plt.subplots(1, 3, figsize=(17.0, 5.2), constrained_layout=True)

    # estimator rms, both loop states
    for k, (closed, cname) in enumerate(LOOPS):
        vals = [data[(v, closed)]['est'] for v, _, _ in VARIANTS]
        bars = axs[0].bar(x + (k - 0.5) * w, vals, w,
                          color='#c2302b' if not closed else '#1e7f4f',
                          label='loop %s' % cname)
        for b, v in zip(bars, vals):
            axs[0].annotate('%.3f' % v, (b.get_x() + b.get_width() / 2, v), xytext=(0, 3),
                            textcoords='offset points', ha='center', fontsize=8)
    axs[0].set_xticks(x); axs[0].set_xticklabels([n for _, n, _ in VARIANTS], fontsize=9)
    axs[0].set_yscale('log')
    axs[0].set_ylim(0.03, 5.0e2)
    axs[0].set_ylabel('attitude estimate RMS [deg] (log)')
    axs[0].set_title('Estimate error by rate source', fontsize=10.5)
    axs[0].legend(fontsize=8.5); axs[0].grid(axis='y', alpha=0.25)

    # worst transient + bias
    for k, (closed, cname) in enumerate(LOOPS):
        vals = [data[(v, closed)]['est_max'] for v, _, _ in VARIANTS]
        axs[1].bar(x + (k - 0.5) * w, vals, w,
                   color='#c2302b' if not closed else '#1e7f4f', alpha=0.9)
    axs[1].set_xticks(x); axs[1].set_xticklabels([n for _, n, _ in VARIANTS], fontsize=9)
    axs[1].set_yscale('log')
    axs[1].set_ylim(0.5, 1.0e3)
    axs[1].set_ylabel('worst estimate error [deg] (log)')
    axs[1].set_title('Worst transient (the retargets)', fontsize=10.5)
    axs[1].grid(axis='y', alpha=0.25)

    # pointing, closed loop only (open loop is sensor-independent)
    vals = [data[(v, True)]['p_rms'] for v, _, _ in VARIANTS]
    bars = axs[2].bar(x, [v if np.isfinite(v) else 0.0 for v in vals], 0.5,
                      color=['#4a6d8c' if np.isfinite(v) else '#cccccc' for v in vals])
    for b, v in zip(bars, vals):
        axs[2].annotate('%.3f' % v if np.isfinite(v) else 'n/a\n(filter diverged)',
                        (b.get_x() + b.get_width() / 2, max(v, 0.0) if np.isfinite(v) else 0.02),
                        xytext=(0, 3), textcoords='offset points', ha='center', fontsize=8)
    axs[2].set_ylim(0, max([v for v in vals if np.isfinite(v)] + [0.1]) * 1.35)
    axs[2].set_xticks(x); axs[2].set_xticklabels([n for _, n, _ in VARIANTS], fontsize=9)
    axs[2].set_ylabel('pointing RMS (closed loop) [deg]')
    axs[2].set_title('Pointing when the loop uses the estimate', fontsize=10.5)
    axs[2].grid(axis='y', alpha=0.25)

    fig.suptitle('Rate-source variants, loop open vs closed%s'
                 % (' — second head fused (testing)' if a.fused else ' — one head'),
                 fontsize=12)
    fig.savefig(a.out, dpi=145)
    print('wrote %s' % a.out)


if __name__ == '__main__':
    main()