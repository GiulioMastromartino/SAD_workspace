"""Thruster sizing: the 0.5 N block against mN-class micro-thrusters.

The 0.5 N jets are sized by the detumble and by nothing else.  Measured demand in
the track phase is 3--8 mN m at p99.9 and a few uN m at the median, so with a
0.15 N m authority every pulse is coarse against what the control law asks for
and the allocator effectively quantises: duty 0.18 %, impulse bit 50 mN s.

Three presets share the 12-jet geometry (rank 6, three 2-command blocks), so only
the impulse bit and the authority change.  Each is flown with the ACS cap set to
what that set can actually deliver (Ty is the weak axis: arm 0.05 m on a 0.10 m
body):

    preset  thrust   authority Tx/Ty/Tz [mN m]   impulse bit [mN s]
      0     0.500 N      150 / 50 / 100                 500
      1     0.050 N       15 /  5 /  10                  50
      2     0.020 N        6 /  2 /   4                  20

    python -m SAD_Project.optimization.thruster_preset_study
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
import sad_py

# preset -> (label, thrust [N], ACS cap [N m] = the Ty authority, colour)
PRESETS = [(0, '0.5 N  (current)', 0.500, 0.050, '#c2302b'),
           (1, '50 mN micro',      0.050, 0.005, '#1e7f4f'),
           (2, '20 mN micro',      0.020, 0.002, '#4a6d8c')]


def theta(path):
    J = json.load(open(path))
    names, _, _ = BP.space(4)
    return np.array([J['params'][n] for n in names], float)


def run(th, preset, cap, seed):
    bp = B._bp(th, 4, True)
    bp.thruster_preset = int(preset)
    bp.tau_max = float(cap)
    bp.record_history = True
    return sad_py.run_mission_batch(1, seed, bp)


def metrics(r):
    t = np.array(r['hist_t'])
    thr = np.array(r['hist_thr'], float).reshape(len(t), 12)
    dt = np.gradient(t)
    e = np.array(r['hist_est_err_deg'], float) * 3600.0
    w = np.array(r['hist_w']).reshape(len(t), 3)
    wn = np.linalg.norm(w, axis=1) * 180.0 / np.pi
    quiet = np.isfinite(e) & (wn < 0.16)
    rw = np.array(r['hist_point_raw_ang_deg'], float)
    vis = np.array(r['hist_point_vis'], float) > 0.5
    m = vis & np.isfinite(rw)
    tau = np.array(r['hist_tau_cmd'], float).reshape(len(t), 3)
    return dict(
        track=3600.0 * float(r['est_att_rms_track'][0]),
        quiet_med=float(np.median(e[quiet])) if quiet.any() else np.nan,
        inpass=float(np.sqrt(np.mean(rw[m] ** 2))) if m.any() else np.nan,
        fuel=1e3 * float(r['fuel_used'][0]),
        duty=100.0 * float(np.mean(thr.sum(axis=1) / dt)),
        settle=float(r['slew_settle'][0]),
        tau_p999=float(np.percentile(np.abs(tau), 99.9)),
        tau_max=float(np.abs(tau).max()),
        sat=100.0 * float(np.mean(np.abs(tau) >= 0.999 * np.max(np.abs(tau)))),
    )


def main():
    here = os.path.dirname(__file__)
    ap = argparse.ArgumentParser()
    ap.add_argument('--vector', default=os.path.join(here, '..', 'results_opt',
                                                     'bank_current.json'))
    ap.add_argument('--n', type=int, default=8)
    ap.add_argument('--seed', type=int, default=960000)
    a = ap.parse_args()

    th = theta(a.vector)
    rows = []
    demand = []
    fig, axs = plt.subplots(1, 2, figsize=(12.6, 4.4),
                            gridspec_kw=dict(width_ratios=[1.0, 1.35]))
    for preset, lbl, thrust, cap, col in PRESETS:
        acc = []
        for k in range(a.n):
            acc.append(metrics(run(th, preset, cap, a.seed + k)))
        row = {k: float(np.nanmean([x[k] for x in acc])) for k in acc[0]}
        row.update(preset=preset, label=lbl, thrust=thrust, cap=cap)
        rows.append(row)
        # the *demand* is independent of the set: fly the current block with no
        # clipping and use its command to size the micro sets
        r = run(th, 0, 0.150, a.seed)
        t = np.array(r['hist_t'])
        tau = np.array(r['hist_tau_cmd'], float).reshape(len(t), 3)
        demand.append(np.abs(tau[t > 600, 1]) * 1e3)      # |tau_y| [mN m]
        print('%-16s thrust %6.3f N  cap %5.1f mN m | est %6.0f"  quiet %5.0f"  '
              'in-pass %.3f deg | fuel %6.3f mg  duty %5.2f %%  settle %5.1f s | '
              'tau p99.9 %5.1f mN m'
              % (lbl, thrust, 1e3 * cap, row['track'], row['quiet_med'],
                 row['inpass'], row['fuel'], row['duty'], row['settle'],
                 1e3 * row['tau_p999']))

    axs[0].bar(range(len(rows)), [r['track'] for r in rows],
               color=[r['cap'] and '#c2302b' or '#c2302b' for r in rows])
    for i, r in enumerate(rows):
        axs[0].annotate('%.0f"' % r['track'], (i, r['track']), ha='center',
                        va='bottom', fontsize=9)
    axs[0].set_xticks(range(len(rows)))
    axs[0].set_xticklabels([r['label'] for r in rows], fontsize=9)
    axs[0].set_ylabel('track-phase estimate rms ["]')
    axs[0].set_title('a — estimate vs thruster size', fontsize=10.5)
    axs[0].grid(axis='y', alpha=0.22)

    d = np.sort(np.concatenate(demand))
    axs[1].semilogx(np.maximum(d, 1e-6), 100.0 * np.arange(len(d)) / len(d),
                    lw=1.2, color='#333333')
    for preset, lbl, thrust, cap, col in PRESETS:
        axs[1].axvline(1e3 * cap, color=col, ls='--', lw=1.1,
                       label='%s authority (%.0f mN m)' % (lbl, 1e3 * cap))
    axs[1].set_xlabel('|tau_y| demanded [mN m] (log)')
    axs[1].set_ylabel('fraction of track samples below [%]')
    axs[1].set_title('b — demand distribution against each set\'s authority',
                     fontsize=10.5)
    axs[1].set_xlim(1e-6, 1e2)
    axs[1].grid(alpha=0.22, which='both')
    axs[1].legend(fontsize=8.5, loc='upper left')

    fig.suptitle('Thruster sizing: 0.5 N block against mN-class micro-thrusters',
                 fontsize=11.5)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    out = os.path.join(here, '..', 'results_opt', 'fig_thruster_presets.png')
    fig.savefig(out, dpi=150, bbox_inches='tight')
    json.dump(rows, open(os.path.join(here, '..', 'results_opt',
                                      'thruster_presets.json'), 'w'), indent=1)
    print('wrote %s' % out)


if __name__ == '__main__':
    main()